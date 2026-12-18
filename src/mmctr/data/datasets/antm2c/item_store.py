"""Deterministic AntM2C item indexing for raw event replay."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

from mmctr.core import ContractError


@dataclass(frozen=True)
class ItemIndex:
    """Bidirectional original-item to contiguous-index mapping with padding row zero."""

    by_original_id: Mapping[Any, int]
    by_index: Tuple[Optional[Any], ...]
    padding_id: int = 0
    oov_id: Optional[int] = None

    def __post_init__(self) -> None:
        mapping = dict(self.by_original_id)
        if self.padding_id != 0:
            raise ContractError("AntM2C item index currently requires padding ID 0")
        if not self.by_index or self.by_index[0] is not None:
            raise ContractError("item index row zero must be reserved for padding")
        expected = set(range(1, len(self.by_index)))
        if set(mapping.values()) != expected:
            raise ContractError("item indices must be contiguous and start at 1")
        for original_id, index in mapping.items():
            if self.by_index[index] != original_id:
                raise ContractError("item index forward and reverse mappings disagree")
        object.__setattr__(self, "by_original_id", MappingProxyType(mapping))

    @property
    def item_count(self) -> int:
        return len(self.by_index) - 1

    def encode(self, original_id: Any) -> int:
        try:
            return self.by_original_id[original_id]
        except KeyError as error:
            if self.oov_id is not None:
                return self.oov_id
            raise ContractError("unknown original item ID: {!r}".format(original_id)) from error

    def encode_many(self, original_ids: Iterable[Any]) -> Tuple[int, ...]:
        return tuple(self.encode(original_id) for original_id in original_ids)

    def decode(self, index: int) -> Optional[Any]:
        if index < 0 or index >= len(self.by_index):
            raise ContractError("item index is out of range: {}".format(index))
        return self.by_index[index]


def build_item_index(original_ids: Iterable[Any]) -> ItemIndex:
    """Assign indices by stable first appearance in the versioned event stream."""

    mapping: Dict[Any, int] = {}
    reverse = [None]
    for original_id in original_ids:
        if original_id is None:
            raise ContractError("original item IDs cannot be null")
        if original_id not in mapping:
            mapping[original_id] = len(reverse)
            reverse.append(original_id)
    return ItemIndex(mapping, tuple(reverse))


__all__ = ["ItemIndex", "build_item_index"]
