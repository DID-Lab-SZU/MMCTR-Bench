"""AntM2C click histories grouped by user and timestamp."""

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from types import MappingProxyType
from typing import Any, Deque, Dict, Iterable, List, Mapping, Tuple

from mmctr.core import ContractError


@dataclass(frozen=True)
class Interaction:
    """One versioned event whose identity disambiguates repeated item interactions."""

    event_id: str
    user_id: Any
    item_index: int
    timestamp: datetime
    label: float
    split: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.event_id:
            raise ContractError("event_id is required")
        if not isinstance(self.timestamp, datetime):
            raise ContractError("timestamp must be a datetime")
        if self.item_index <= 0:
            raise ContractError("item_index must be greater than the padding ID")
        if float(self.label) not in {0.0, 1.0}:
            raise ContractError("interaction label must be binary")
        if self.split not in {"train", "val", "test"}:
            raise ContractError("interaction split must be train, val, or test")
        object.__setattr__(self, "label", float(self.label))
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))


@dataclass(frozen=True)
class InteractionHistory:
    interaction: Interaction
    history_item_indices: Tuple[int, ...]
    history_length: int


class ClickHistory:
    """Scan ordered events for one user. All events at a timestamp see the same prefix."""

    def __init__(self, length: int) -> None:
        self.clicks: Deque[int] = deque(maxlen=length)
        self.timestamp: Any = None
        self.prefix: Tuple[int, ...] = ()

    def observe(self, timestamp: Any, clicked_item: int) -> Tuple[int, ...]:
        if timestamp != self.timestamp:
            self.prefix = tuple(self.clicks)
            self.timestamp = timestamp
        if clicked_item:
            self.clicks.append(clicked_item)
        return self.prefix


def build_histories(
    interactions: Iterable[Interaction],
    sequence_length: int,
    padding_id: int = 0,
    positive_label: float = 1.0,
) -> List[InteractionHistory]:
    """Sort once, then scan once to attach strictly earlier positive events."""

    if sequence_length <= 0:
        raise ContractError("sequence_length must be positive")
    records = list(interactions)
    event_ids = [record.event_id for record in records]
    if len(event_ids) != len(set(event_ids)):
        raise ContractError("event_id values must be unique")
    # The stable event ID is the final tie-breaker for equal-timestamp repeats.
    records.sort(key=lambda record: (str(record.user_id), record.timestamp, record.event_id))

    histories: Dict[Any, ClickHistory] = {}
    output: List[InteractionHistory] = []
    for record in records:
        if record.user_id not in histories:
            histories[record.user_id] = ClickHistory(sequence_length)
        history = histories[record.user_id]
        clicked = record.item_index if record.label == float(positive_label) else 0
        values = history.observe(record.timestamp, clicked)
        padding = (padding_id,) * (sequence_length - len(values))
        output.append(
            InteractionHistory(
                interaction=record,
                history_item_indices=padding + values,
                history_length=len(values),
            )
        )
    return output


def assert_no_future_leakage(
    records: Iterable[InteractionHistory], padding_id: int = 0, positive_label: float = 1.0
) -> None:
    """Check each history against earlier clicks in a complete ordered event stream."""

    histories: Dict[Any, ClickHistory] = {}

    last_key_by_user: Dict[Any, Tuple[datetime, str]] = {}
    for record in records:
        interaction = record.interaction
        current_key = interaction.timestamp, interaction.event_id
        previous_key = last_key_by_user.get(interaction.user_id)
        if previous_key is not None and current_key < previous_key:
            raise ContractError("history records are not in stable temporal order")
        last_key_by_user[interaction.user_id] = current_key
        width = len(record.history_item_indices)
        if interaction.user_id not in histories:
            histories[interaction.user_id] = ClickHistory(width)
        history = histories[interaction.user_id]
        if not width or history.clicks.maxlen != width:
            raise ContractError("inconsistent history width")
        clicked = interaction.item_index if interaction.label == positive_label else 0
        prefix = history.observe(interaction.timestamp, clicked)
        expected = (padding_id,) * (width - len(prefix)) + prefix
        if record.history_length != len(prefix) or record.history_item_indices != expected:
            raise ContractError("history must contain only earlier clicks with left padding")


__all__ = ["Interaction", "InteractionHistory", "assert_no_future_leakage", "build_histories"]
