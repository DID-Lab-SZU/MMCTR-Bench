"""Model defaults load independently and retain their data identity."""

import pytest
import yaml

from mmctr.config import load_model_config


def model_file(directory, dataset="tiktok", model="dnn", lr=0.001):
    path = directory / dataset / (model + ".yaml")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(
            {
                "model": {"dropout": 0.1},
                "training": {
                    "lr": lr,
                    "l2": 0.0,
                    "batch_size": 4,
                    "optim": "adam",
                    "max_epochs": 2,
                    "early_stop_patience": 1,
                },
                "data_fingerprint": dataset + "-sha",
            }
        )
    )
    return path


def test_model_defaults_are_independent_and_loading_does_not_write(tmp_path):
    paths = [
        model_file(tmp_path),
        model_file(tmp_path, model="din", lr=0.002),
        model_file(tmp_path, dataset="antm2c", lr=0.003),
    ]
    before = {p: p.read_bytes() for p in paths}
    config = load_model_config(tmp_path, "tiktok", "dnn")
    config["training"]["lr"] = 0.5
    assert load_model_config(tmp_path, "tiktok", "dnn")["training"]["lr"] == 0.001
    assert load_model_config(tmp_path, "tiktok", "din")["training"]["lr"] == 0.002
    assert load_model_config(tmp_path, "antm2c", "dnn")["training"]["lr"] == 0.003
    assert {p: p.read_bytes() for p in paths} == before
    with pytest.raises(FileNotFoundError):
        load_model_config(tmp_path, "microlens", "dnn")


def test_stale_data_and_runtime_overrides_are_rejected(tmp_path):
    path = model_file(tmp_path)
    with pytest.raises(ValueError, match="data_fingerprint mismatch"):
        load_model_config(tmp_path, "tiktok", "dnn", "new-sha")
    payload = yaml.safe_load(path.read_text())
    payload["training"]["seed"] = 2025
    path.write_text(yaml.safe_dump(payload))
    with pytest.raises(ValueError, match="unsupported model training"):
        load_model_config(tmp_path, "tiktok", "dnn", "tiktok-sha")


def test_names_cannot_escape_config_directory(tmp_path):
    with pytest.raises(ValueError, match="invalid model config name"):
        load_model_config(tmp_path, "tiktok", "../escape")


def test_psrq_pretraining_parameters_load_separately(tmp_path):
    path = model_file(tmp_path, model="psrq")
    payload = yaml.safe_load(path.read_text())
    payload["pretraining"] = dict(payload["training"], lr=0.003, max_epochs=30)
    path.write_text(yaml.safe_dump(payload))
    config = load_model_config(tmp_path, "tiktok", "psrq")
    assert config["training"]["lr"] == 0.001
    assert config["pretraining"]["lr"] == 0.003
    assert config["pretraining"]["max_epochs"] == 30


def test_minimal_model_file_needs_only_parameters(tmp_path):
    path = model_file(tmp_path)
    path.write_text("model: {dropout: 0.1}\ntraining: {lr: 0.001}\n")
    config = load_model_config(tmp_path, "tiktok", "dnn")
    assert config["selection"] == {}
    assert config["model"] == {"dropout": 0.1}
