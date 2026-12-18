import json
from pathlib import Path

import pytest

from mmctr.config import ConfigValidationError, load_dataset_catalog, resolve_dataset_config
from mmctr.core import ContractError
from tests.fixtures.manifests import write_manifest


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def test_environment_overrides_catalog_path(tmp_path):
    data = tmp_path / "external"
    data.mkdir()
    original = {"name": "antm2c", "data_dir": "data/processed/antm2c"}
    resolved = resolve_dataset_config(
        "antm2c", original, REPOSITORY_ROOT, environ={"MMCTR_ANTM2C_DATA_DIR": str(data)}
    )
    assert resolved["data_dir"] == str(data)
    assert original["data_dir"] == "data/processed/antm2c"


def test_relative_and_missing_environment_directories_are_rejected(tmp_path):
    config = {"name": "antm2c", "data_dir": "data/processed/antm2c"}
    for value, message in (
        ("relative/path", "must be absolute"),
        (str(tmp_path / "missing"), "directory does not exist"),
    ):
        with pytest.raises(ConfigValidationError, match=message):
            resolve_dataset_config(
                "antm2c", config, REPOSITORY_ROOT, environ={"MMCTR_ANTM2C_DATA_DIR": value}
            )


def test_default_path_is_project_relative_and_input_is_not_mutated(tmp_path):
    config = {"name": "antm2c", "data_dir": "data/processed/antm2c", "mm_dims": {"text": 768}}
    resolved = resolve_dataset_config("antm2c", config, tmp_path, environ={})
    assert resolved["data_dir"] == str(tmp_path / "data/processed/antm2c")
    resolved["mm_dims"]["text"] = 1
    assert config["mm_dims"]["text"] == 768
    assert config["data_dir"] == "data/processed/antm2c"


def test_catalog_identity_follows_resolved_data_directory(tmp_path):
    data = tmp_path / "external"
    original = write_manifest(tmp_path / "dataset", name="antm2c")
    external = write_manifest(data, name="antm2c", sequence_length=5)
    path = tmp_path / "datasets.yaml"
    path.write_text("antm2c:\n  name: antm2c\n  data_dir: dataset\n")
    catalog = load_dataset_catalog(path, "antm2c", tmp_path, environ={})
    assert catalog["antm2c"]["data_dir"] == str(tmp_path / "dataset")
    assert catalog["antm2c"]["fingerprint"] == original.fingerprint
    catalog = load_dataset_catalog(
        path, "antm2c", tmp_path, environ={"MMCTR_ANTM2C_DATA_DIR": str(data)}
    )
    assert catalog["antm2c"]["data_dir"] == str(data)
    assert catalog["antm2c"]["fingerprint"] == external.fingerprint
    assert "version" not in catalog["antm2c"]


def test_training_and_pretraining_use_the_same_environment_path(tmp_path, monkeypatch):
    from mmctr.quantization.preparation import load_pretraining_config

    manifest = write_manifest(tmp_path)
    monkeypatch.setenv("MMCTR_TIKTOK_DATA_DIR", str(tmp_path))
    catalog = load_dataset_catalog(
        REPOSITORY_ROOT / "configs/datasets/catalog.yaml", "tiktok", REPOSITORY_ROOT
    )
    for quantizer in ("rq", "psrq"):
        _, data, _ = load_pretraining_config(REPOSITORY_ROOT, "tiktok", quantizer)
        assert data["data_dir"] == catalog["tiktok"]["data_dir"] == str(tmp_path)
        assert data["fingerprint"] == manifest.fingerprint


@pytest.mark.parametrize("field", ["fingerprint"])
def test_explicit_catalog_identity_must_match_manifest(tmp_path, field):
    manifest = write_manifest(tmp_path / "dataset")
    path = tmp_path / "datasets.yaml"
    base = "tiktok:\n  name: tiktok\n  data_dir: dataset\n  {}: {{}}\n".format(field)
    path.write_text(base.format(getattr(manifest, field)))
    assert load_dataset_catalog(path, "tiktok", tmp_path)["tiktok"][field] == getattr(
        manifest, field
    )
    path.write_text(base.format("obsolete"))
    with pytest.raises(ConfigValidationError, match=field + " does not match manifest"):
        load_dataset_catalog(path, "tiktok", tmp_path)


@pytest.mark.parametrize("damage", ["missing", "corrupt", "wrong_dataset"])
def test_invalid_manifest_is_rejected_before_runtime_setup(tmp_path, damage):
    manifest = write_manifest(
        tmp_path / "dataset", name="antm2c" if damage == "wrong_dataset" else "tiktok"
    )
    path = tmp_path / "datasets.yaml"
    path.write_text("tiktok:\n  name: tiktok\n  data_dir: dataset\n")
    manifest_path = tmp_path / "dataset/manifest.json"
    if damage == "missing":
        manifest_path.unlink()
        expected, message = FileNotFoundError, "manifest.json"
    elif damage == "corrupt":
        payload = manifest.to_dict()
        payload["sequence_length"] = 7
        manifest_path.write_text(json.dumps(payload))
        expected, message = ContractError, "fingerprint does not match"
    else:
        expected, message = ConfigValidationError, "manifest name does not match"
    with pytest.raises(expected, match=message):
        load_dataset_catalog(path, "tiktok", tmp_path)


def test_manifest_dimensions_replace_duplicate_catalog_values(tmp_path):
    write_manifest(
        tmp_path / "dataset",
        name="antm2c",
        sequence_length=7,
        feature_dimensions={"id": 1, "image": 3, "text": 2, "query_text": 2, "bill_text": 4},
        metadata={"context_features": ["query_text", "bill_text"]},
        id_offsets={"user": 0, "item": 12},
    )
    path = tmp_path / "catalog.yaml"
    path.write_text(
        "antm2c:\n  name: antm2c\n  data_dir: dataset\n"
        "  seq_len: 99\n  mm_dims: {text: 99}\n  use_mm_features: [id, text]\n"
    )
    data = load_dataset_catalog(path, "antm2c", tmp_path)["antm2c"]
    assert data["seq_len"] == 7
    assert data["mm_dims"] == {"id": 0, "image": 3, "text": 2}
    assert data["user_features_dim"] == {"id": 0, "text": 6}
    assert data["id_offsets"] == {"user": 0, "item": 12}
    assert data["use_mm_features"] == ["id", "text"]
