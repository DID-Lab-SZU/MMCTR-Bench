"""Train-vocabulary categorical IDs and fixed numeric buckets, without dense model inputs."""

import shutil
import tempfile
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set

import numpy as np

from mmctr.core import ContractError
from mmctr.data.datasets.arrays import existing_dataset, publish_dataset, save_manifest, sha256_file
from mmctr.data.manifest import DatasetManifest

from .enrichment import (
    ARTICLE_DIM,
    ARTICLE_GROUPS,
    ARTICLE_NUMERIC,
    CONTEXT_NAMES,
    CROSS_NAMES,
    PROFILE_NAMES,
    rows,
)
from .preprocessing import validate_ebnerd

BAG_WIDTH = 16
ARTICLE_CATS = [n for n, _ in ARTICLE_GROUPS]
CONTEXT_CATS = ["device_type", "gender", "postcode", "hour", "weekday"]
CAT_NAMES = ARTICLE_CATS + ["history_" + n for n in ARTICLE_CATS] + CONTEXT_CATS
CONTEXT_KEEP = [0, 1, 2, 7, 8, 9]
NUM_NAMES = (
    ["item_" + n for n in ARTICLE_NUMERIC]
    + PROFILE_NAMES[ARTICLE_DIM:]
    + [CONTEXT_NAMES[28 + i] for i in CONTEXT_KEEP]
    + CROSS_NAMES
)
# Input values use fixed clipping and log scales from the attribute stage.
# Binning those values is equivalent to fixed non-uniform boundaries in original units.
EDGES = [0.0, 0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0]


def tokens(value):
    values = value if isinstance(value, (list, tuple)) else [value]
    return sorted(set(str(v) for v in values if v is not None))


def categorical_bag(value, vocabulary, missing, unknown, width=BAG_WIDTH):
    """Encode a categorical field as a fixed-width bag of vocabulary IDs."""

    result = np.zeros(width, dtype=np.int64)
    values = tokens(value)
    if not values:
        result[0] = missing
    else:
        # Reserve separate field IDs for unknown values, missing values and padding.
        mapped = list(dict.fromkeys(vocabulary.get(v, unknown) for v in values))
        result[: min(len(mapped), width)] = mapped[:width]
    return result


def numeric_values(dense):
    # Attribute layout: article 228, profile 240, context 38, interactions 11.
    profile_start = ARTICLE_DIM
    context_start = ARTICLE_DIM + len(PROFILE_NAMES)
    return np.concatenate(
        [
            dense[:, ARTICLE_DIM - len(ARTICLE_NUMERIC) : ARTICLE_DIM],
            dense[:, profile_start + ARTICLE_DIM : context_start],
            dense[:, [context_start + 28 + i for i in CONTEXT_KEEP]],
            dense[:, -len(CROSS_NAMES) :],
        ],
        axis=1,
    )


def numeric_ids(values, offsets):
    """Map numeric bins into their field-specific ID ranges."""

    if not np.isfinite(values).all():
        raise ContractError("non-finite numeric feature before bucketization")
    return np.searchsorted(np.asarray(EDGES), values, side="right") + np.asarray(offsets)


def _load_history_categories(raw_path: Path, articles):
    """Count article categories in each user's fixed upstream history."""
    histories = {}
    profile_categories = {}
    for source_split in ("train", "validation"):
        history = {
            int(row["user_id"]): row
            for row in rows(raw_path / "ebnerd_small" / source_split / "history.parquet")
        }
        histories[source_split] = history
        user_categories: Dict[int, Dict[str, List[str]]] = {}
        for user_id, history_row in history.items():
            counters: Dict[str, Counter] = {name: Counter() for name in ARTICLE_CATS}
            for article_id in history_row["article_id_fixed"]:
                article = articles.get(int(article_id), {})
                for name in ARTICLE_CATS:
                    counters[name].update(tokens(article.get(name)))
            user_categories[user_id] = {}
            for name, counts in counters.items():
                # Sort by descending frequency, then lexically for tied counts.
                ranked_values = sorted(counts.items(), key=lambda entry: (-entry[1], entry[0]))
                user_categories[user_id][name] = [value for value, _ in ranked_values[:BAG_WIDTH]]
        profile_categories[source_split] = user_categories
    return histories, profile_categories


def _fit_category_vocabularies(
    source_path: Path,
    raw_path: Path,
    articles,
    original_item_ids,
    item_offset: int,
    histories,
    profile_categories,
):
    """Collect category values from local training rows and their prior histories."""
    selected_items = set(
        original_item_ids[
            np.unique(np.load(source_path / "splits/train/item_ids.npy")) - item_offset + 1
        ].tolist()
    )
    original_user_ids = np.load(source_path / "mappings/original_user_ids.npy")
    train_encoded_users = np.unique(np.load(source_path / "splits/train/user_ids.npy"))
    # The user mapping has a padding entry at position zero.
    selected_users = set(original_user_ids[train_encoded_users].tolist())
    for user_id, history_row in histories["train"].items():
        if user_id in selected_users:
            selected_items.update(history_row["article_id_fixed"])
    vocab_values: Dict[str, Set[str]] = {name: set() for name in CAT_NAMES}
    for article_id in selected_items:
        for name in ARTICLE_CATS:
            vocab_values[name].update(tokens(articles.get(int(article_id), {}).get(name)))
    for user_id in selected_users:
        for name in ARTICLE_CATS:
            vocab_values["history_" + name].update(profile_categories["train"][user_id][name])
    train_impressions = set(
        np.unique(np.load(source_path / "splits/train/impression_ids.npy")).tolist()
    )
    for row in rows(raw_path / "ebnerd_small/train/behaviors.parquet"):
        if int(row["impression_id"]) in train_impressions:
            row.update(hour=row["impression_time"].hour, weekday=row["impression_time"].weekday())
            for name in CONTEXT_CATS:
                vocab_values[name].update(tokens(row.get(name)))
    return vocab_values


def _allocate_feature_ids(vocab_values, next_feature_id: int):
    """Give each field a disjoint ID range after the existing user/item IDs."""
    fields = []
    vocabularies = {}
    for name in CAT_NAMES:
        values = sorted(vocab_values[name])
        mapping = {value: next_feature_id + 2 + index for index, value in enumerate(values)}
        fields.append(
            {
                "name": name,
                "kind": "categorical",
                "start": next_feature_id,
                "missing": next_feature_id,
                "unknown": next_feature_id + 1,
                "end": next_feature_id + 1 + len(values),
                "width": BAG_WIDTH,
            }
        )
        vocabularies[name] = mapping
        next_feature_id += 2 + len(values)
    numeric_offsets = []
    for name in NUM_NAMES:
        numeric_offsets.append(next_feature_id)
        fields.append(
            {
                "name": name,
                "kind": "bucket",
                "start": next_feature_id,
                "end": next_feature_id + len(EDGES),
                "width": 1,
            }
        )
        next_feature_id += len(EDGES) + 1

    return fields, vocabularies, numeric_offsets, next_feature_id


def prepare_id_features(source_dir: Path, raw_dir: Path, output_dir: Path) -> DatasetManifest:
    """Fit training vocabularies and publish categorical arrays with fixed numeric buckets."""
    source_path = Path(source_dir).resolve()
    raw_path = Path(raw_dir).resolve()
    output_path = Path(output_dir).resolve()
    if (
        source_path == output_path
        or source_path in output_path.parents
        or output_path in source_path.parents
    ):
        raise ContractError("ID feature source/output must be separate")
    parent = validate_ebnerd(source_path)
    if not parent.metadata.get("structured_features") or "id_features" in parent.metadata:
        raise ContractError("ID conversion requires the enriched attribute dataset")
    for name, digest in parent.metadata["source_sha256"].items():
        if sha256_file(raw_path / name) != digest:
            raise ContractError("raw source hash mismatch: " + name)
    if existing_dataset(output_path, "ebnerd") is not None:
        result = validate_ebnerd(output_path)
        if result.metadata.get("id_features", {}).get("parent_fingerprint") != parent.fingerprint:
            raise ContractError("ID output has a different parent")
        return result
    articles = {
        int(row["article_id"]): row for row in rows(raw_path / "ebnerd_small/articles.parquet")
    }
    original_item_ids = np.load(source_path / "item_features/original_item_ids.npy")
    histories, profile_categories = _load_history_categories(raw_path, articles)
    vocab_values = _fit_category_vocabularies(
        source_path,
        raw_path,
        articles,
        original_item_ids,
        parent.id_offsets["item"],
        histories,
        profile_categories,
    )
    fields, vocabularies, numeric_offsets, next_feature_id = _allocate_feature_ids(
        vocab_values, parent.metadata["max_encoded_id"] + 1
    )

    def encode(name, value):
        field = fields[CAT_NAMES.index(name)]
        return categorical_bag(value, vocabularies[name], field["missing"], field["unknown"])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=str(output_path.parent), prefix=".ebnerd-ids-"
    ) as temporary_dir:
        staging_dir = Path(temporary_dir) / "dataset"
        shutil.copytree(source_path, staging_dir)
        categorical_dir = staging_dir / "categorical"
        categorical_dir.mkdir()
        article_rows = []
        for article_id in original_item_ids:
            article = articles.get(int(article_id), {})
            encoded_fields = [encode(name, article.get(name)) for name in ARTICLE_CATS]
            article_rows.append(np.stack(encoded_fields))
        article_ids = np.stack(article_rows)
        del article_rows
        article_ids[0] = 0
        np.save(categorical_dir / "articles.npy", article_ids)
        for source_split, splits in (("train", ("train", "val")), ("validation", ("test",))):
            profile_rows = []
            for user_id in sorted(histories[source_split]):
                categories = profile_categories[source_split][user_id]
                encoded_fields = [
                    encode("history_" + name, categories[name]) for name in ARTICLE_CATS
                ]
                profile_rows.append(np.stack(encoded_fields))
            profile_ids = np.stack(profile_rows)
            del profile_rows
            np.save(categorical_dir / (source_split + "_profiles.npy"), profile_ids)
            for split in splits:
                impression_ids = np.unique(
                    np.load(source_path / "splits" / split / "impression_ids.npy")
                )
                impression_indices = {
                    int(value): index for index, value in enumerate(impression_ids)
                }
                context_ids = np.zeros(
                    (len(impression_ids), len(CONTEXT_CATS), BAG_WIDTH), dtype=np.int64
                )
                for row in rows(raw_path / "ebnerd_small" / source_split / "behaviors.parquet"):
                    impression_id = int(row["impression_id"])
                    if impression_id in impression_indices:
                        row.update(
                            hour=row["impression_time"].hour,
                            weekday=row["impression_time"].weekday(),
                        )
                        context_ids[impression_indices[impression_id]] = np.stack(
                            [encode(field_name, row.get(field_name)) for field_name in CONTEXT_CATS]
                        )
                np.save(categorical_dir / (split + "_context.npy"), context_ids)
        metadata = dict(parent.metadata)
        metadata["base_max_encoded_id"] = metadata["max_encoded_id"]
        metadata["max_encoded_id"] = next_feature_id - 1
        metadata["id_features"] = {
            "protocol": "field-buckets-shared-embedding",
            "fields": fields,
            "vocabularies": vocabularies,
            "numeric_edges": EDGES,
            "numeric_offsets": numeric_offsets,
            "parent_fingerprint": parent.fingerprint,
            "extra_fields": len(fields),
            "fit_scope": "local training candidates, training users' prior fixed history and training impressions",
            "bag_policy": "unique lexical candidate tokens, top-frequency history tokens; cap 16; masked mean embedding",
            "embedding": "same global table and latent_dim as user_id and item_id",
        }
        metadata["output_sha256"] = {
            array_path.relative_to(staging_dir).as_posix(): sha256_file(array_path)
            for array_path in sorted(staging_dir.rglob("*.npy"))
        }
        payload = parent.to_dict(include_fingerprint=False)
        payload.update(metadata=metadata)
        manifest = DatasetManifest(**payload)
        save_manifest(manifest, staging_dir / "manifest.json")
        publish_dataset(staging_dir, output_path)
    return manifest
