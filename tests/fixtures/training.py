"""Synthetic TikTok data and isolated model configs for training tests."""

import json
import shutil

import numpy as np
import pytest
import yaml

from mmctr.config import load_yaml_mapping
from mmctr.data.datasets.tiktok import prepare_tiktok
from mmctr.training.entrypoint import PROJECT_ROOT


@pytest.fixture(autouse=True)
def isolated_project_config(tmp_path, monkeypatch):
    """Use small training settings without modifying repository configs."""
    from mmctr.training import entrypoint

    root = tmp_path / "project"
    shutil.copytree(PROJECT_ROOT / "configs", root / "configs")
    # Keep the training budget small for synthetic data.
    for path in (root / "configs/models").rglob("*.yaml"):
        payload = load_yaml_mapping(path)
        payload["training"].update(max_epochs=1, early_stop_patience=1, batch_size=4)
        path.write_text(yaml.safe_dump(payload))
    monkeypatch.setattr(entrypoint, "PROJECT_ROOT", root)
    return root


def prepare_fixture(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    for split, values in {
        "train": {"0": [0, 1], "1": [1, 2]},
        "val": {"0": [2], "1": [3], "2": [3]},
        "test": {"0": [3], "1": [4], "2": [4]},
    }.items():
        (raw / (split + ".json")).write_text(json.dumps(values))
    for name, width in (("text", 3), ("image", 2), ("audio", 1)):
        values = np.random.RandomState(width).normal(size=(9, width)).astype(np.float32)
        values[0] = 0
        np.save(raw / (name + "_feat.npy"), values)
    root = tmp_path / "canonical"
    manifest = prepare_tiktok(raw, root, sequence_length=2, negative_ratio=1)
    config = load_yaml_mapping(PROJECT_ROOT / "configs/datasets/catalog.yaml")["tiktok"]
    config.update(
        data_dir=str(root),
        fingerprint=manifest.fingerprint,
        seq_len=2,
        id_offsets=dict(manifest.id_offsets),
        id_feature_num=int(np.load(root / "item_features/item_ids.npy").max()),
        mm_dims={"text": 3, "image": 2, "audio": 1},
        mm_seq_dims={"text": 3, "image": 2, "audio": 1},
    )
    catalog = tmp_path / "datasets.yaml"
    catalog.write_text(
        yaml.safe_dump({"tiktok": {k: v for k, v in config.items() if k != "fingerprint"}})
    )
    return root, catalog, config
