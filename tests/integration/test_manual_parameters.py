"""Train once with model defaults or explicit parameter overrides."""

import json

import pytest
import yaml

from mmctr.cli.app import main
from mmctr.config import load_yaml_mapping
from mmctr.training.entrypoint import PROJECT_ROOT
from tests.fixtures.training import isolated_project_config, prepare_fixture

__all__ = ["isolated_project_config"]


@pytest.mark.parametrize("model_name", ["qarm", "psrq"])
def test_quantized_manual_overrides_reach_dataset_config_and_keep_artifacts_frozen(
    model_name, tmp_path, monkeypatch
):
    import torch

    from mmctr.training import entrypoint
    from mmctr.quantization import (
        PSRQPretrainer,
        ResidualQuantizer,
        psrq_artifact_path,
        rq_artifact_path,
    )
    from mmctr.config import TrainingConfig, load_dataset_catalog, resolve_training_config

    torch.set_num_threads(1)
    _, catalog, _ = prepare_fixture(tmp_path)
    artifacts = tmp_path / "quantizers"
    original_load = resolve_training_config

    def local_training(*args, **kwargs):
        config = original_load(*args, **kwargs).to_dict()
        config["quantization_artifact_dir"] = str(artifacts)
        return TrainingConfig.from_mapping(config, PROJECT_ROOT)

    monkeypatch.setattr(entrypoint, "resolve_training_config", local_training)
    data = load_dataset_catalog(catalog, "tiktok", PROJECT_ROOT)["tiktok"]
    pretrain = {
        "projection_dim": 8,
        "psrq_dims": [6],
        "n_levels": 2,
        "codebook_size": 3,
        "dropout": 0.0,
        "batch_norm": True,
    }
    if model_name == "qarm":
        for name, dimension in data["mm_dims"].items():
            if name == "id":
                continue
            quantizer = ResidualQuantizer(n_levels=2, codebook_size=3, dimension=dimension)
            quantizer.set_codebooks(torch.randn(2, 3, dimension))
            quantizer.save(rq_artifact_path(artifacts, "tiktok", name))
    else:
        quantizer = PSRQPretrainer(pretrain, data)
        for module in quantizer.modules():
            if hasattr(module, "initted"):
                module.initted.fill_(True)
        quantizer.save(psrq_artifact_path(artifacts, "tiktok"))
    trainer = entrypoint.Trainer(
        dataset_name="tiktok",
        model_name=model_name,
        dataset_config_path=str(catalog),
        cuda=-1,
        output_root=str(tmp_path / "runs"),
        save_checkpoints=False,
        model_overrides={
            **pretrain,
            "latent_dim": 4,
            "mlp_dims": [8],
            "dropout": 0.3,
            "cross_num": 5,
        },
        training_overrides={"max_epochs": 1, "early_stop_patience": 1, "batch_size": 4},
    )
    assert trainer.model.dropout == 0.3
    assert trainer.model_config["dropout"] == 0.3
    assert "tiktok" not in trainer.model_config
    if model_name == "qarm":
        assert trainer.model.cross_layers == 5
    else:
        assert trainer.model.quantizer.dropout == 0.0
        assert trainer.model.quantizer.training is False
        assert all(
            not parameter.requires_grad for parameter in trainer.model.quantizer.parameters()
        )
    assert trainer.run(evaluate_test=False).status == "completed"


@pytest.mark.parametrize("parameter_source", ["defaults", "config", "flags"])
@pytest.mark.parametrize("validation_only", [False, True])
def test_train_cli_uses_manual_parameters_without_rewriting_config(
    tmp_path, isolated_project_config, parameter_source, validation_only
):
    _, catalog, _ = prepare_fixture(tmp_path)
    directory = isolated_project_config / "configs/models"
    target = directory / "tiktok/dnn.yaml"
    saved = load_yaml_mapping(target)
    saved["model"].update(
        latent_dim=4, projection_dim=4, mlp_dims=[8], dropout=0.2, batch_norm=False
    )
    saved["training"].update(lr=0.003, l2=0.001)
    target.write_text(yaml.safe_dump(saved))
    before = {p: p.read_bytes() for p in directory.rglob("*.yaml")}
    output = tmp_path / "runs"
    arguments = [
        "train",
        "--dataset-name",
        "tiktok",
        "--model-name",
        "dnn",
        "--dataset-config",
        str(catalog),
        "--model-config-dir",
        str(directory),
        "--cuda",
        "-1",
        "--num-threads",
        "1",
        "--no-checkpoints",
        "--seed",
        "2029",
        "--output-root",
        str(output),
    ]
    config = tmp_path / "manual.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "model": {"mlp_dims": [6], "dropout": 0.4},
                "training": {"lr": 0.002, "batch_size": 8, "max_epochs": 2},
            }
        )
    )
    config_bytes = config.read_bytes()
    if parameter_source != "defaults":
        arguments += ["--config", str(config)]
    if parameter_source == "flags":
        arguments += [
            "--lr",
            "0.0002",
            "--l2",
            "0",
            "--dropout",
            "0",
            "--batch-size",
            "4",
            "--max-epochs",
            "1",
            "--early-stop-patience",
            "1",
            "--optim",
            "adamw",
        ]
    if validation_only:
        arguments.append("--validation-only")
    assert main(arguments) == 0
    runs = list(output.rglob("resolved_config.yaml"))
    assert len(runs) == 1
    resolved = load_yaml_mapping(runs[0])
    expected_model = {**saved["model"], "model_name": "dnn"}
    expected_training = dict(saved["training"])
    if parameter_source == "config":
        expected_model.update(mlp_dims=[6], dropout=0.4)
        expected_training.update(lr=0.002, batch_size=8, max_epochs=2)
    if parameter_source == "flags":
        expected_model.update(mlp_dims=[6], dropout=0.0)
        expected_training.update(
            lr=0.0002, l2=0.0, batch_size=4, max_epochs=1, early_stop_patience=1, optim="adamw"
        )
    assert resolved["model"] == expected_model
    for key, value in expected_training.items():
        assert resolved["train"][key] == value
    assert resolved["train"]["seed"] == 2029
    metrics = [
        json.loads(line) for line in (runs[0].parent / "metrics.jsonl").read_text().splitlines()
    ]
    assert sum(row["split"] == "test" for row in metrics) == (0 if validation_only else 1)
    assert any(row["split"] == "val" for row in metrics)
    assert json.loads((runs[0].parent / "run_metadata.json").read_text())["status"] == "completed"
    assert {p: p.read_bytes() for p in directory.rglob("*.yaml")} == before
    assert config.read_bytes() == config_bytes
    assert not list(output.rglob("trial_history.json"))


@pytest.mark.parametrize(
    "model_name", ["dcn", "lmf", "diff_msin", "marn", "dmf", "simcen", "make", "em3", "gmmf"]
)
def test_manual_model_parameters_train_with_native_optimizers(model_name, tmp_path):
    import torch
    from mmctr.training.entrypoint import Trainer

    torch.set_num_threads(1)
    _, catalog, _ = prepare_fixture(tmp_path)
    model = {"latent_dim": 4, "projection_dim": 8, "mlp_dims": [8], "batch_norm": False}
    if model_name == "simcen":
        model.pop("mlp_dims")
        model["hidden_unit"] = [24]
    if model_name == "gmmf":
        model.update(lr_disc=0.002, lr_gen=0.003)
    trainer = Trainer(
        dataset_name="tiktok",
        model_name=model_name,
        dataset_config_path=str(catalog),
        cuda=-1,
        output_root=str(tmp_path / "runs"),
        save_checkpoints=False,
        model_overrides=model,
        training_overrides={
            "lr": 0.0002,
            "l2": 0.0,
            "max_epochs": 1,
            "early_stop_patience": 1,
            "batch_size": 4,
        },
    )
    if model_name == "gmmf":
        groups = {group["phase"]: group for group in trainer.engine.optimizer.param_groups}
        assert groups["main"]["lr"] == 0.0002
        assert groups["discriminator"]["lr"] == 0.002
        assert groups["generator"]["lr"] == 0.003
    assert all(group["weight_decay"] == 0 for group in trainer.engine.optimizer.param_groups)
    result = trainer.run(evaluate_test=False)
    assert result.status == "completed"
    assert "test_auc" not in result.metrics


@pytest.mark.parametrize(
    "option,value",
    [
        ("--lr", "0"),
        ("--lr", "nan"),
        ("--l2", "-0.1"),
        ("--l2", "inf"),
        ("--dropout", "1"),
        ("--batch-size", "0"),
        ("--optim", "unknown"),
    ],
)
def test_invalid_manual_parameters_fail_before_training(option, value, tmp_path):
    output = tmp_path / "runs"
    with pytest.raises(SystemExit) as error:
        main(["train", "--output-root", str(output), option, value])
    assert error.value.code == 2
    assert not output.exists()


@pytest.mark.parametrize("content", ["[]", "model: []", "candidates: [{}]", "training: {seed: 3}"])
def test_invalid_override_file_does_not_start_training(content, tmp_path, monkeypatch):
    from mmctr.training import entrypoint

    def unexpected(*args, **kwargs):
        raise AssertionError("invalid overrides reached training")

    monkeypatch.setattr(entrypoint, "Trainer", unexpected)
    path = tmp_path / "invalid.yaml"
    path.write_text(content)
    with pytest.raises(SystemExit) as error:
        main(["train", "--config", str(path)])
    assert error.value.code == 2
    assert path.read_text() == content


def test_module_training_entrypoint_forwards_manual_parameters(tmp_path, monkeypatch):
    from unittest.mock import Mock
    from mmctr.training import entrypoint

    trainer = Mock()
    monkeypatch.setattr(entrypoint, "Trainer", trainer)
    config = tmp_path / "manual.yaml"
    config.write_text("model: {dropout: 0.4, alpha: 0.2}\ntraining: {lr: 0.01}\n")
    assert (
        entrypoint.main(
            ["--config", str(config), "--lr", "0.001", "--dropout", "0", "--validation-only"]
        )
        == 0
    )
    assert trainer.call_args.kwargs["model_overrides"] == {"dropout": 0.0, "alpha": 0.2}
    assert trainer.call_args.kwargs["training_overrides"] == {"lr": 0.001}
    trainer.return_value.run.assert_called_once_with(evaluate_test=False)
