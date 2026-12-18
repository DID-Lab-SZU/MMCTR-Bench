"""AntM2C dataset contract."""

from .schema import (
    ANTM2C_FIELDS,
    AntM2CProtocol,
    FeatureOwner,
    FieldSpec,
    OwnershipAudit,
    audit_item_candidate,
    field_spec,
)
from .history import Interaction, InteractionHistory, assert_no_future_leakage, build_histories
from .item_store import ItemIndex, build_item_index
from .raw import (
    RAW_REQUIRED_FIELDS,
    RawEvent,
    RawReplay,
    iter_raw_events,
    replay_raw_events,
    split_for_timestamp,
)
from .encoders import (
    BatchEncoder,
    BertPoolerEncoder,
    CheckpointIdentity,
    ChineseClipImageEncoder,
    fingerprint_checkpoint,
    load_tar_images,
)


__all__ = [
    "ANTM2C_FIELDS",
    "AntM2CProtocol",
    "BatchEncoder",
    "BertPoolerEncoder",
    "CheckpointIdentity",
    "ChineseClipImageEncoder",
    "FeatureOwner",
    "FieldSpec",
    "Interaction",
    "InteractionHistory",
    "ItemIndex",
    "OwnershipAudit",
    "RAW_REQUIRED_FIELDS",
    "RawEvent",
    "RawReplay",
    "audit_item_candidate",
    "assert_no_future_leakage",
    "build_histories",
    "build_item_index",
    "field_spec",
    "fingerprint_checkpoint",
    "load_tar_images",
    "iter_raw_events",
    "replay_raw_events",
    "split_for_timestamp",
]
