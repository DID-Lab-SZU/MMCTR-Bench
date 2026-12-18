"""Build training shards from the original AntM2C CSV parts and image archive."""

import io
import json
import logging
import tarfile
import warnings
from array import array
from contextlib import ExitStack
from itertools import islice
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from mmctr.core import ContractError
from mmctr.data.datasets.arrays import existing_dataset, publish_dataset, sha256_file
from mmctr.data.manifest import DatasetManifest

from .canonical import (
    CONTEXT_FIELDS,
    _aggregate_digest,
    _atomic_json,
    _check_layout,
    _finalize_manifest,
    _write_shard,
)
from .encoders import (
    BatchEncoder,
    BertPoolerEncoder,
    ChineseClipImageEncoder,
    fingerprint_checkpoint,
)
from .history import ClickHistory
from .raw import iter_raw_events
from .schema import TRAIN_CUTOFF, VALIDATION_CUTOFF, field_spec

logger = logging.getLogger(__name__)
SPLITS = ("train", "val", "test")
INDEX_FILES = ("items.json", "history.npy", *(split + ".jsonl" for split in SPLITS))
HISTORY_LENGTH = 5
TEXT_DIM = field_spec("item_title").encoded_dim
IMAGE_DIM = field_spec("image").encoded_dim


def _histories(keys: array) -> np.ndarray:
    """Sort compact integer keys, then scatter click prefixes back to source row order."""
    users, times, clicks = np.frombuffer(keys, dtype=np.int64).reshape(-1, 3).T
    result = np.zeros((len(users), HISTORY_LENGTH), dtype=np.int32)
    previous = None
    history = ClickHistory(HISTORY_LENGTH)
    # lexsort is stable, so earlier ties enter subsequent histories in part/row order.
    for index in np.lexsort((times, users)):
        if previous is not None and users[index] != previous:
            history = ClickHistory(HISTORY_LENGTH)
        previous = users[index]
        prefix = history.observe(times[index], clicks[index])
        if prefix:
            result[index, -len(prefix) :] = prefix
    return result


def _index_events(parts: Sequence[Path], work: Path) -> Dict[str, Any]:
    """Spool only the needed fields. Neither the full CSVs nor all texts live in RAM."""
    users: Dict[str, int] = {}
    items: Dict[str, int] = {}
    titles: Dict[str, str] = {}
    keys = array("q")
    counts = dict.fromkeys(SPLITS, 0)
    missing = dict.fromkeys(CONTEXT_FIELDS.values(), 0)
    with ExitStack() as stack:
        files = {
            split: stack.enter_context((work / (split + ".jsonl")).open("w", encoding="utf-8"))
            for split in SPLITS
        }
        for part_index, part in enumerate(parts):
            logger.info("Indexing %s", part.name)
            for row, event in enumerate(iter_raw_events([part])):
                user = users.setdefault(event.user_id, len(users) + 1)
                original = event.original_item_id
                item = items.setdefault(original, len(items) + 1)
                title = event.fields["item_title"].strip()
                if title:
                    titles.setdefault(original, title)
                try:
                    scene = int(event.fields["scene"])
                except ValueError as error:
                    raise ContractError("invalid scene at {}".format(event.event_id)) from error
                timestamp = event.timestamp.isoformat(sep=" ")
                seconds = int((event.timestamp - TRAIN_CUTOFF).total_seconds())
                context = {}
                for field, name in CONTEXT_FIELDS.items():
                    value = timestamp if field == "log_time" else event.fields[field].strip()
                    context[name] = value
                    missing[name] += int(not value)
                record = dict(
                    index=len(keys) // 3,
                    event_id=[part_index, row],
                    user_index=user,
                    item_index=item,
                    labels=event.label,
                    domain=scene,
                    timestamp=seconds,
                    **context,
                )
                keys.extend((user, seconds, item if event.label else 0))
                files[event.split].write(json.dumps(record, ensure_ascii=False) + "\n")
                counts[event.split] += 1
    if not all(counts.values()):
        raise ContractError("AntM2C requires nonempty train, val and test splits")
    np.save(work / "history.npy", _histories(keys), allow_pickle=False)
    # Original identifiers and titles stay in the temporary workspace.
    _atomic_json(
        work / "items.json", {"ids": list(items), "titles": [titles.get(i, "") for i in items]}
    )
    return dict(
        users=len(users),
        items=len(items),
        counts=counts,
        missing_context=missing,
        missing_titles=len(items) - len(titles),
    )


def _encode(encoder: BatchEncoder, values: Sequence[Any], width: int) -> np.ndarray:
    result = np.asarray(encoder.encode(values), dtype=np.float32)
    if result.shape != (len(values), width) or not np.isfinite(result).all():
        raise ContractError("encoder returned invalid AntM2C features")
    return result


def _text_features(texts: List[str], encoder: BatchEncoder, batch_size: int) -> np.ndarray:
    # Repeated strings in a shard need only one forward pass.
    unique = list(dict.fromkeys(texts))
    indices = {value: i for i, value in enumerate(unique)}
    result = np.empty((len(unique), TEXT_DIM), dtype=np.float32)
    for start in range(0, len(unique), batch_size):
        batch = unique[start : start + batch_size]
        result[start : start + len(batch)] = _encode(encoder, batch, TEXT_DIM)
    return result[[indices[value] for value in texts]]


def _image_features(archive: Path, ids: List[str], encoder: BatchEncoder, batch_size: int) -> tuple:
    """Decode one batch at a time, never extracting archive paths onto disk."""
    from PIL import Image

    remaining = {original: i for i, original in enumerate(ids, 1)}
    matched = False
    features = np.zeros((len(ids) + 1, IMAGE_DIM), dtype=np.float32)
    rows: List[int] = []
    images: List[Any] = []

    def flush() -> None:
        features[rows] = _encode(encoder, images, IMAGE_DIM)
        rows.clear()
        images.clear()

    with tarfile.open(archive, mode="r|gz") as stream:
        for member in stream:
            path = Path(member.name)
            if not member.isfile() or path.suffix.lower() != ".png" or path.stem not in remaining:
                continue
            matched = True
            source = stream.extractfile(member)
            if source is None:
                raise ContractError("unreadable image in AntM2C archive")
            with source:
                payload = source.read()
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=UserWarning, module=r"PIL\.")
                    with Image.open(io.BytesIO(payload)) as image:
                        rgb = image.convert("RGB")
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
                # Keep the zero row unless a later entry for this item decodes successfully.
                continue
            images.append(rgb)
            rows.append(remaining.pop(path.stem))
            if len(rows) == batch_size:
                flush()
    if images:
        flush()
    if not matched:
        raise ContractError("no PNG in the AntM2C archive matches a raw item ID")
    return features, len(remaining)


def _item_features(
    work: Path,
    stage: Path,
    archive: Path,
    clip_dir: Path,
    bert: BatchEncoder,
    device: str,
    batch_size: int,
) -> int:
    root = stage / "items/features"
    root.mkdir(parents=True, exist_ok=True)
    checkpoint = work / "features.json"
    if checkpoint.exists():
        saved = json.loads(checkpoint.read_text())
        for name, digest in saved["hashes"].items():
            if sha256_file(root / name) != digest:
                raise ContractError("item feature checksum changed while resuming")
        return int(saved["missing_images"])
    items = json.loads((work / "items.json").read_text(encoding="utf-8"))
    logger.info("Encoding %d item titles", len(items["ids"]))
    titles = _text_features(items["titles"], bert, batch_size)
    np.save(root / "text.npy", np.pad(titles, ((1, 0), (0, 0))))
    logger.info("Encoding item images from %s", archive.name)
    images, missing = _image_features(
        archive, items["ids"], ChineseClipImageEncoder(clip_dir, device), batch_size
    )
    np.save(root / "image.npy", images)
    hashes = {name: sha256_file(root / name) for name in ("text.npy", "image.npy")}
    _atomic_json(checkpoint, dict(hashes=hashes, missing_images=missing))
    return missing


def _interaction_arrays(
    rows: List[Dict[str, Any]], histories: np.ndarray, bert: BatchEncoder, batch_size: int
) -> Dict[str, np.ndarray]:
    arrays = {
        key: np.asarray([row[key] for row in rows], dtype=np.int64)
        for key in ("event_id", "user_index", "item_index", "timestamp")
    }
    arrays["labels"] = np.asarray([row["labels"] for row in rows], dtype=np.float32)
    arrays["domain"] = np.asarray([row["domain"] for row in rows], dtype=np.float32)[:, None]
    arrays["history_item_index"] = histories[[row["index"] for row in rows]].astype(np.int64)
    for name in CONTEXT_FIELDS.values():
        arrays[name] = _text_features([row[name] for row in rows], bert, batch_size)
    return arrays


def _encode_split(
    work: Path,
    stage: Path,
    split: str,
    count: int,
    histories: np.ndarray,
    bert: BatchEncoder,
    batch_size: int,
    shard_size: int,
    seed: int,
) -> List[Mapping]:
    shards: List[Mapping] = []
    random = np.random.RandomState(seed)
    with (work / (split + ".jsonl")).open(encoding="utf-8") as stream:
        for number, start in enumerate(range(0, count, shard_size)):
            size = min(shard_size, count - start)
            lines = list(islice(stream, size))
            if len(lines) != size:
                raise ContractError("incomplete AntM2C event spool")
            if split == "train":
                random.shuffle(lines)
            folder = stage / "splits" / split / "shard-{:06d}".format(number)
            if folder.exists():
                shard = json.loads((folder / "shard.json").read_text())
                if (
                    shard["path"] != folder.relative_to(stage).as_posix()
                    or shard["samples"] != size
                    or any(
                        sha256_file(folder / (key + ".npy")) != meta["sha256"]
                        for key, meta in shard["files"].items()
                    )
                ):
                    raise ContractError("AntM2C shard changed while resuming")
            else:
                logger.info("Encoding %s rows %d–%d of %d", split, start + 1, start + size, count)
                arrays = _interaction_arrays(
                    [json.loads(line) for line in lines], histories, bert, batch_size
                )
                shard = _write_shard(stage, split, number, arrays)
            shards.append(shard)
    if split == "train":
        random.shuffle(shards)
    return shards


def prepare_antm2c(
    raw_dir: Path,
    output_dir: Path,
    *,
    bert_dir: Optional[Path] = None,
    clip_dir: Optional[Path] = None,
    device: str = "cpu",
    batch_size: int = 32,
    shard_size: int = 8192,
    seed: int = 2025,
) -> DatasetManifest:
    """Build or resume a raw AntM2C dataset. Incompatible existing data raises ContractError."""
    if batch_size <= 0 or shard_size <= 0 or not 0 <= seed < 2**32:
        raise ContractError("positive batch and shard sizes and a uint32 seed are required")
    raw, output = Path(raw_dir), Path(output_dir)
    parts = [raw / "data" / f"antm2c_10m_part{i}" for i in range(3)]
    archive = raw / "AntM2C_image.tar.gz"
    bert_dir = Path(bert_dir) if bert_dir else raw / "bert"
    clip_dir = Path(clip_dir) if clip_dir else raw / "clip"
    for path in parts + [archive]:
        if not path.is_file():
            raise ContractError("missing AntM2C input: {}".format(path))
    existing = existing_dataset(output, "antm2c")
    if existing and existing.metadata.get("source") != "raw":
        raise ContractError(
            "existing AntM2C data uses a different source, choose a fresh output directory"
        )
    logger.info("Hashing raw parts, images and checkpoints")
    recipe = dict(
        source="raw",
        preprocessing_version=1,
        event_id="[part index, zero-based data row]",
        timestamp_unit="seconds since train_end",
        train_end=TRAIN_CUTOFF.isoformat(),
        validation_end=VALIDATION_CUTOFF.isoformat(),
        history="strictly earlier clicks, stable part/row order, left zero padding",
        sequence_length=HISTORY_LENGTH,
        id_mapping="first appearance, user and item IDs start at one before offset",
        train_shuffle="within shard then shard order",
        seed=seed,
        batch_size=batch_size,
        shard_size=shard_size,
        bert_sha256=fingerprint_checkpoint(bert_dir).sha256,
        chinese_clip_sha256=fingerprint_checkpoint(clip_dir).sha256,
        source_sha256={p.name: sha256_file(p) for p in parts + [archive]},
    )
    fingerprint = _aggregate_digest(recipe)
    if existing:
        if existing.source_fingerprint != fingerprint:
            raise ContractError(
                "existing AntM2C dataset was built with different inputs or settings"
            )
        _check_layout(output, existing, verify_contents=False)
        return existing

    work = output.with_name(output.name + ".raw.incomplete")
    stage = work / "dataset"
    marker = work / "inputs.json"
    if work.exists():
        if not marker.is_file() or json.loads(marker.read_text()) != recipe:
            raise ContractError("unfinished AntM2C build uses different inputs or settings")
    else:
        work.mkdir(parents=True)
        _atomic_json(marker, recipe)
    index_file = work / "index.json"
    if not index_file.is_file():
        stats = _index_events(parts, work)
        hashes = {name: sha256_file(work / name) for name in INDEX_FILES}
        _atomic_json(index_file, dict(stats=stats, hashes=hashes))
    else:
        index = json.loads(index_file.read_text())
        for name in INDEX_FILES:
            path = work / name
            if not path.is_file() or sha256_file(path) != index["hashes"][name]:
                raise ContractError("AntM2C index changed while resuming: {}".format(name))
        stats = index["stats"]
    histories = np.load(work / "history.npy", mmap_mode="r")
    bert = BertPoolerEncoder(bert_dir, device)
    missing = _item_features(work, stage, archive, clip_dir, bert, device, batch_size)
    shards = {
        split: _encode_split(
            work,
            stage,
            split,
            stats["counts"][split],
            histories,
            bert,
            batch_size,
            shard_size,
            seed,
        )
        for split in SPLITS
    }
    state = dict(
        source_fingerprint=fingerprint,
        source_metadata=dict(
            **recipe,
            **stats,
            missing_images=missing,
            max_encoded_id=stats["users"] + stats["items"],
        ),
        layout=dict(
            sequence_length=HISTORY_LENGTH,
            minimum_item_id=stats["users"] + 1,
            text_dimension=TEXT_DIM,
            image_dimension=IMAGE_DIM,
        ),
        shards=shards,
    )
    manifest = _finalize_manifest(stage, state)
    _check_layout(stage, manifest, verify_contents=False)
    publish_dataset(stage, output)
    for name in INDEX_FILES + ("inputs.json", "features.json", "index.json"):
        (work / name).unlink()
    if not any(work.iterdir()):
        work.rmdir()
    return manifest
