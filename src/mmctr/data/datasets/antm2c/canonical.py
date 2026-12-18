"""Write, verify and load AntM2C training shards."""

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any, Dict, Iterator, Mapping, Set

import numpy as np
import torch

from mmctr.core import Batch, ContractError
from mmctr.data.datasets.arrays import load_manifest, save_manifest, sha256_file
from mmctr.data.manifest import DatasetManifest, SplitStatistics

from .schema import ANTM2C_FIELDS, FeatureOwner


CANONICAL_SCHEMA_VERSION = 1
CANONICAL_STORAGE_FORMAT = "sharded-named-npy"
CONTEXT_FIELDS = {
    name: field.encoded_name
    for name, field in ANTM2C_FIELDS.items()
    if field.owner == FeatureOwner.INTERACTION_CONTEXT
}


def _atomic_json(path: Path, values: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(values, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(str(temporary), str(path))


def _write_shard(
    stage: Path,
    split: str,
    shard_index: int,
    arrays: Mapping[str, np.ndarray],
) -> Mapping[str, Any]:
    """Write and hash all arrays in a shard, then publish its directory atomically."""

    relative = Path("splits") / split / "shard-{:06d}".format(shard_index)
    target = stage / relative
    temporary = target.with_name(target.name + ".tmp")
    if temporary.exists():
        shutil.rmtree(str(temporary))
    temporary.mkdir(parents=True)
    files: Dict[str, Any] = {}
    for name, values in arrays.items():
        path = temporary / (name + ".npy")
        with path.open("wb") as stream:
            np.save(stream, values, allow_pickle=False)
        files[name] = {
            "sha256": sha256_file(path),
            "shape": list(values.shape),
            "dtype": str(values.dtype),
            "bytes": path.stat().st_size,
        }
    details = {
        "path": relative.as_posix(),
        "samples": int(arrays["labels"].shape[0]),
        "files": files,
    }
    _atomic_json(temporary / "shard.json", details)
    os.replace(str(temporary), str(target))
    return details


def _aggregate_digest(values: Any) -> str:
    payload = json.dumps(values, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _finalize_manifest(stage: Path, state: Mapping[str, Any]) -> DatasetManifest:
    split_statistics: Dict[str, SplitStatistics] = {}
    domains: Dict[str, Dict[str, int]] = {}
    for split in ("train", "val", "test"):
        users: Set[int] = set()
        items: Set[int] = set()
        positives = 0
        samples = 0
        domain_counts: Dict[str, int] = {}
        for shard in state["shards"][split]:
            root = stage / shard["path"]
            user_values = np.load(root / "user_index.npy", mmap_mode="r")
            item_values = np.load(root / "item_index.npy", mmap_mode="r")
            label_values = np.load(root / "labels.npy", mmap_mode="r")
            domain_values = np.load(root / "domain.npy", mmap_mode="r").reshape(-1)
            users.update(int(value) for value in np.unique(user_values))
            items.update(int(value) for value in np.unique(item_values))
            positives += int(np.asarray(label_values).sum())
            samples += len(label_values)
            unique_domains, counts = np.unique(domain_values, return_counts=True)
            for domain, count in zip(unique_domains, counts):
                key = str(float(domain))
                domain_counts[key] = domain_counts.get(key, 0) + int(count)
        split_statistics[split] = SplitStatistics(
            samples=samples,
            positives=positives,
            users=len(users),
            items=len(items),
            sha256=_aggregate_digest(state["shards"][split]),
        )
        domains[split] = domain_counts

    item_feature_sha256 = {
        name: sha256_file(stage / "items" / "features" / (name + ".npy"))
        for name in ("text", "image")
    }
    layout = state["layout"]
    manifest = DatasetManifest(
        name="antm2c",
        storage_format=CANONICAL_STORAGE_FORMAT,
        sequence_length=int(layout["sequence_length"]),
        padding_id=0,
        id_offsets={"user": 0, "item": int(layout["minimum_item_id"]) - 1},
        feature_dimensions={
            "id": 1,
            "text": int(layout["text_dimension"]),
            "image": int(layout["image_dimension"]),
            **{name: int(layout["text_dimension"]) for name in CONTEXT_FIELDS.values()},
            "domain": 1,
        },
        splits=split_statistics,
        source_fingerprint=str(state["source_fingerprint"]),
        metadata={
            **state["source_metadata"],
            "output_shard_sha256": _aggregate_digest(state["shards"]),
            "item_feature_sha256": item_feature_sha256,
            "domain_counts": domains,
            "context_features": list(CONTEXT_FIELDS.values()),
        },
    )
    save_manifest(manifest, stage / "manifest.json")
    layout_payload = {
        "schema_version": CANONICAL_SCHEMA_VERSION,
        "storage_format": CANONICAL_STORAGE_FORMAT,
        "splits": state["shards"],
        "item_features": {
            "text": {
                "path": "items/features/text.npy",
                "sha256": item_feature_sha256["text"],
            },
            "image": {
                "path": "items/features/image.npy",
                "sha256": item_feature_sha256["image"],
            },
        },
    }
    _atomic_json(stage / "layout.json", layout_payload)
    _atomic_json(stage / "conversion_audit.json", state)
    return manifest


def verify_canonical_dataset(input_dir: Path) -> DatasetManifest:
    """Verify every published item/shard array against its versioned layout metadata."""

    root = Path(input_dir)
    manifest = load_manifest(root / "manifest.json")
    _check_layout(root, manifest, verify_contents=True)
    return manifest


def _check_layout(root: Path, manifest: DatasetManifest, *, verify_contents: bool) -> None:
    """Check shard sizes on reuse, reserving full array reads for explicit verification."""
    layout_path = root / "layout.json"
    if not layout_path.is_file():
        raise ContractError("incomplete dataset, missing {}".format(layout_path))
    layout = json.loads(layout_path.read_text(encoding="utf-8"))
    if (
        manifest.name != "antm2c"
        or manifest.storage_format != CANONICAL_STORAGE_FORMAT
        or layout.get("schema_version") != CANONICAL_SCHEMA_VERSION
        or layout.get("storage_format") != CANONICAL_STORAGE_FORMAT
    ):
        raise ContractError("canonical AntM2C manifest and layout are incompatible")
    manifest_item_hashes = manifest.metadata.get("item_feature_sha256")
    if not isinstance(manifest_item_hashes, Mapping) or set(manifest_item_hashes) != set(
        layout["item_features"]
    ):
        raise ContractError("canonical AntM2C manifest is missing item feature hashes")
    for name, details in layout["item_features"].items():
        path = root / details["path"]
        expected = manifest_item_hashes[name]
        if (
            not isinstance(expected, str)
            or details.get("sha256") != expected
            or not path.is_file()
            or (verify_contents and sha256_file(path) != expected)
        ):
            raise ContractError("canonical AntM2C item feature hash mismatch: {}".format(path))
    if _aggregate_digest(layout["splits"]) != manifest.metadata["output_shard_sha256"]:
        raise ContractError("canonical AntM2C output shard metadata hash mismatch")
    for split in ("train", "val", "test"):
        samples = 0
        for shard in layout["splits"][split]:
            shard_root = root / shard["path"]
            if not shard_root.is_dir():
                raise ContractError("canonical AntM2C shard directory is missing")
            for name, details in shard["files"].items():
                path = shard_root / (name + ".npy")
                if not path.is_file() or path.stat().st_size != int(details["bytes"]):
                    raise ContractError(
                        "canonical AntM2C shard file size mismatch: {}".format(path)
                    )
                if not verify_contents:
                    continue
                if sha256_file(path) != details["sha256"]:
                    raise ContractError("canonical AntM2C shard hash mismatch: {}".format(path))
                values = np.load(path, mmap_mode="r", allow_pickle=False)
                if list(values.shape) != details["shape"] or str(values.dtype) != details["dtype"]:
                    raise ContractError("canonical AntM2C shard array metadata mismatch")
            samples += int(shard["samples"])
        if samples != manifest.splits[split].samples:
            raise ContractError("canonical AntM2C split sample count does not match manifest")


class AntM2CCanonicalLoader:
    """Stream batches from AntM2C interaction shards and shared item features."""

    dataset_name = "antm2c"

    def __init__(self, data_config: Mapping[str, Any], batch_size: int) -> None:
        if isinstance(batch_size, bool) or int(batch_size) <= 0:
            raise ContractError("batch_size must be a positive integer")
        try:
            self.root = Path(data_config["data_dir"])
        except KeyError as error:
            raise ContractError("canonical AntM2C config requires data_dir") from error
        self.batch_size = int(batch_size)
        self.manifest = load_manifest(self.root / "manifest.json")
        if self.manifest.name != self.dataset_name:
            raise ContractError("dataset manifest name does not match AntM2C loader")
        if self.manifest.storage_format != CANONICAL_STORAGE_FORMAT:
            raise ContractError("unsupported canonical AntM2C storage format")
        self.layout = json.loads((self.root / "layout.json").read_text(encoding="utf-8"))
        if self.layout.get("storage_format") != CANONICAL_STORAGE_FORMAT:
            raise ContractError("AntM2C layout format does not match manifest")
        self._modalities = {
            name: np.load(self.root / details["path"], mmap_mode="r")
            for name, details in self.layout["item_features"].items()
        }
        expected_rows = None
        for name, values in self._modalities.items():
            dimension = self.manifest.feature_dimensions[name]
            if values.ndim != 2 or values.shape[1] != dimension:
                raise ContractError("AntM2C item feature {!r} has an invalid shape".format(name))
            if expected_rows is not None and values.shape[0] != expected_rows:
                raise ContractError("AntM2C item feature stores have different row counts")
            expected_rows = values.shape[0]
            if bool(np.any(values[0] != 0)):
                raise ContractError("AntM2C item feature padding row must be zero")

    @staticmethod
    def _split_name(split: str) -> str:
        value = "val" if str(split).lower() == "validation" else str(split).lower()
        if value not in {"train", "val", "test"}:
            raise ContractError("split must be one of train, val, or test")
        return value

    @staticmethod
    def _tensor(values: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
        return torch.as_tensor(np.array(values, copy=True), dtype=dtype)

    def iter_batches(self, split: str) -> Iterator[Batch]:
        """Stream split shards into canonical batches with item and context features."""

        canonical_split = self._split_name(split)
        item_offset = int(self.manifest.id_offsets["item"])
        batch_index = 0
        for shard in self.layout["splits"][canonical_split]:
            root = self.root / shard["path"]
            arrays = {
                name: np.load(root / (name + ".npy"), mmap_mode="r")
                for name in (
                    "event_id",
                    "user_index",
                    "item_index",
                    "history_item_index",
                    "labels",
                    "domain",
                )
            }
            contexts = {
                name: np.load(root / (name + ".npy"), mmap_mode="r")
                for name in CONTEXT_FIELDS.values()
            }
            sample_count = len(arrays["labels"])
            if any(
                len(values) != sample_count
                for values in list(arrays.values()) + list(contexts.values())
            ):
                raise ContractError("AntM2C shard arrays have inconsistent sample counts")
            for start in range(0, sample_count, self.batch_size):
                stop = min(start + self.batch_size, sample_count)
                item_rows = np.asarray(arrays["item_index"][start:stop], dtype=np.int64)
                history_rows = np.asarray(arrays["history_item_index"][start:stop], dtype=np.int64)
                item_ids = np.where(item_rows == 0, 0, item_rows + item_offset)
                history_ids = np.where(history_rows == 0, 0, history_rows + item_offset)
                context_features = {
                    name: self._tensor(values[start:stop], torch.float32)
                    for name, values in contexts.items()
                }
                context_features["domain"] = self._tensor(
                    arrays["domain"][start:stop], torch.float32
                )
                context_features["text"] = torch.cat(
                    [context_features[name] for name in CONTEXT_FIELDS.values()], dim=-1
                )
                item_features: Dict[str, torch.Tensor] = {
                    "id": self._tensor(item_ids[:, None], torch.long)
                }
                history_features: Dict[str, torch.Tensor] = {
                    "id": self._tensor(history_ids, torch.long)
                }
                for name, values in self._modalities.items():
                    item_features[name] = self._tensor(values[item_rows], torch.float32)
                    history_features[name] = self._tensor(values[history_rows], torch.float32)
                yield Batch(
                    user_features={
                        "id": self._tensor(arrays["user_index"][start:stop, None], torch.long)
                    },
                    item_features=item_features,
                    history_features=history_features,
                    history_mask=history_features["id"].ne(self.manifest.padding_id),
                    labels=self._tensor(arrays["labels"][start:stop], torch.float32),
                    context_features=context_features,
                    metadata={
                        "dataset": self.dataset_name,
                        "dataset_fingerprint": self.manifest.fingerprint,
                        "split": canonical_split,
                        "batch_index": batch_index,
                        "event_id": self._tensor(arrays["event_id"][start:stop], torch.long),
                        "domain": self._tensor(
                            arrays["domain"][start:stop].reshape(-1), torch.float32
                        ),
                    },
                )
                batch_index += 1

    def get_multi_modal(self) -> Mapping[str, np.ndarray]:
        return dict(self._modalities)


__all__ = [
    "CANONICAL_SCHEMA_VERSION",
    "CANONICAL_STORAGE_FORMAT",
    "AntM2CCanonicalLoader",
    "verify_canonical_dataset",
]
