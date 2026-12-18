"""Synthetic end-to-end execution of the four separate analysis entry points."""

import csv
import importlib
import json
from dataclasses import replace

import pytest
import yaml

from tests.fixtures.training import isolated_project_config, prepare_fixture

__all__ = ["isolated_project_config"]


@pytest.mark.parametrize(
    "family,extra",
    [
        ("alignment", ["--method", "cosine", "--weight", "0.007"]),
        ("fusion", ["--method", "maf"]),
        ("cold_start", []),
        ("robustness", ["--probability", "0.3"]),
    ],
)
def test_parameter_overrides_reach_each_experiment(family, extra, tmp_path, monkeypatch):
    from mmctr.config.overrides import parameter_overrides

    module = importlib.import_module("mmctr.analysis." + family + ".run")
    received = []
    monkeypatch.setattr(
        module, "execute", lambda args, *a, **kw: received.append(parameter_overrides(args))
    )
    base = ["--model", "dmf", *extra]
    assert module.main(base) == 0
    assert received.pop() == {}

    config = tmp_path / "overrides.yaml"
    content = yaml.safe_dump(
        {
            "model": {"dropout": 0.3, "mlp_dims": [32, 16]},
            "training": {"lr": 0.01, "l2": 0.01, "max_epochs": 7},
        }
    )
    config.write_text(content)
    assert (
        module.main(
            [
                *base,
                "--config",
                str(config),
                "--lr",
                "1e-4",
                "--l2",
                "0",
                "--dropout",
                "0",
                "--batch-size",
                "16",
            ]
        )
        == 0
    )
    overrides = received.pop()
    assert overrides == {
        "model": {"dropout": 0.0, "mlp_dims": [32, 16]},
        "training": {"lr": 0.0001, "l2": 0.0, "max_epochs": 7, "batch_size": 16},
    }
    assert config.read_text() == content


@pytest.mark.parametrize(
    "option,value",
    [
        ("--lr", "0"),
        ("--lr", "nan"),
        ("--l2", "-0.1"),
        ("--l2", "inf"),
        ("--dropout", "1"),
        ("--dropout", "-0.1"),
        ("--batch-size", "0"),
        ("--max-epochs", "1.5"),
        ("--early-stop-patience", "0"),
        ("--lr", "invalid"),
    ],
)
def test_invalid_parameters_fail_before_creating_output(option, value, tmp_path):
    from mmctr.analysis.cold_start.run import main

    output = tmp_path / "results"
    with pytest.raises(SystemExit) as error:
        main(["--model", "dnn", "--output-root", str(output), option, value])
    assert error.value.code == 2
    assert not output.exists()


@pytest.mark.parametrize(
    "family,extra",
    [
        ("alignment", ["--method", "cosine", "--weight", "0.007"]),
        ("fusion", ["--method", "maf"]),
        ("robustness", ["--probability", "0.3"]),
    ],
)
def test_single_model_final_test_only_after_selection(family, extra, tmp_path, monkeypatch):
    from mmctr.training.entrypoint import Trainer

    _, catalog, _ = prepare_fixture(tmp_path)
    config = tmp_path / "fixed.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "model": {
                    "latent_dim": 4,
                    "projection_dim": 8,
                    "mlp_dims": [8],
                    "dropout": 0.4,
                    "batch_norm": False,
                },
                "training": {
                    "lr": 0.01,
                    "l2": 0.1,
                    "max_epochs": 2,
                    "early_stop_patience": 2,
                    "batch_size": 8,
                    "optim": "adam",
                },
            }
        )
    )
    output_root = tmp_path / "results"
    calls = []
    original = Trainer.run

    def train(self, evaluate_test=True):
        assert evaluate_test is False
        assert self.model_config["dropout"] == 0.0
        for key, value in {
            "lr": 0.0002,
            "l2": 0.0,
            "batch_size": 4,
            "max_epochs": 1,
            "early_stop_patience": 1,
        }.items():
            assert self.train_config[key] == value
        import torch

        assert isinstance(self.engine.optimizer, torch.optim.Adam)
        for group in self.engine.optimizer.param_groups:
            assert group["lr"] == 0.0002
            assert group["weight_decay"] == 0.0
        calls.append(self.model_name)
        return original(self, evaluate_test=False)

    monkeypatch.setattr(Trainer, "run", train)
    from mmctr.training.engine import TrainingEngine

    original_eval = TrainingEngine.evaluate

    def evaluate(self, loader, split, epoch=0):
        if split == "test":
            metadata_path = self.checkpoints.directory.parent / "run_metadata.json"
            metadata = json.loads(metadata_path.read_text())
            assert metadata["stage"] == "final_test"
            if "selection_path" in metadata:
                from pathlib import Path

                assert Path(metadata["selection_path"]).is_file()
            else:
                assert metadata["selection"]["best_epoch"] == epoch
        return original_eval(self, loader, split, epoch)

    monkeypatch.setattr(TrainingEngine, "evaluate", evaluate)
    module = importlib.import_module("mmctr.analysis." + family + ".run")
    assert (
        module.main(
            [
                "--model",
                "dmf" if family == "alignment" else "dnn_mm",
                "--dataset",
                "tiktok",
                "--dataset-config",
                str(catalog),
                "--config",
                str(config),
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
                "--cuda",
                "-1",
                "--output-root",
                str(output_root),
                *extra,
            ]
        )
        == 0
    )
    assert len(set(calls)) == 1
    assert len(calls) == 2
    reports = list(output_root.rglob("result.json"))
    assert len(reports) == 1
    report = json.loads(reports[0].read_text())
    assert (reports[0].parent / "result.csv").exists()
    assert report["protocol"]["family"] == family
    assert report["protocol"]["fixed_overrides"]["training"]["lr"] == 0.0002
    assert not list(output_root.rglob("*.pt"))
    assert report["comparison"]["auc_drop"] == -report["comparison"]["auc_delta"]
    assert len(list(output_root.rglob("final_test_result.json"))) == 0
    assert len(list(output_root.rglob("trial_history.json"))) == 0
    assert len(list(output_root.rglob("frozen_selection.json"))) == 0
    for arm in ("treatment", "control"):
        assert report[arm]["selection"]
    assert not list(output_root.rglob("runs/training"))


@pytest.mark.parametrize("dataset", ["tiktok", "microlens"])
def test_cold_start_cli_rejects_excluded_datasets(dataset, tmp_path):
    from mmctr.analysis.cold_start.run import main

    output = tmp_path / "results"
    with pytest.raises(SystemExit) as error:
        main(["--model", "dnn", "--dataset", dataset, "--output-root", str(output)])
    assert error.value.code == 2
    assert not output.exists()


def _fixed_args(tmp_path):
    from mmctr.analysis.common import parser_for

    _, catalog, _ = prepare_fixture(tmp_path)
    config = tmp_path / "fixed.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "model": {
                    "latent_dim": 4,
                    "projection_dim": 8,
                    "mlp_dims": [8],
                    "dropout": 0.0,
                    "batch_norm": False,
                },
                "training": {"max_epochs": 1, "early_stop_patience": 5, "batch_size": 4},
            }
        )
    )
    return parser_for("test").parse_args(
        [
            "--model",
            "dnn",
            "--dataset",
            "tiktok",
            "--dataset-config",
            str(catalog),
            "--config",
            str(config),
            "--cuda",
            "-1",
            "--output-root",
            str(tmp_path / "results"),
        ]
    )


def test_fixed_settings_keep_each_seed_and_independent_control(tmp_path):
    from mmctr.analysis.common import execute

    args = _fixed_args(tmp_path)
    roots = []
    for seed in (17, 29):
        args.seed = seed
        root = execute(args, "fixed", {})
        roots.append(root)
        report = json.loads((root / "result.json").read_text())
        assert report["protocol"]["seed"] == seed
        for arm in ("treatment", "control"):
            assert report[arm]["selection"]["seed"] == seed
        assert report["treatment"]["run_dir"] != report["control"]["run_dir"]
        assert report["treatment"]["metrics"] == report["control"]["metrics"]
    assert roots[0] != roots[1]
    assert len(list((tmp_path / "results").rglob("result.json"))) == 2


def test_unpaired_analysis_writes_population_results(tmp_path):
    import torch

    from mmctr.analysis.common import execute
    from mmctr.analysis.comparison import compare_auc

    args = _fixed_args(tmp_path)
    populations = {}
    evaluations = []

    def evaluate(trainer, epoch):
        assert not torch.is_grad_enabled()
        metadata = json.loads((trainer.run_context.root_dir / "run_metadata.json").read_text())
        assert metadata["stage"] == "final_test"
        assert metadata["selection"]["best_epoch"] == epoch
        result = trainer.evaluate_final(epoch)
        evaluations.append(trainer.run_context.run_id)
        for name, auc in (("all", result.metrics["test_auc"]), ("empty", None)):
            populations[name] = {
                "population": {"auc_evaluable": auc is not None},
                "comparison": compare_auc(auc, result.metrics["test_auc"]),
                "test_log_loss": result.metrics["test_loss"] if auc is not None else None,
            }
        return replace(result, metadata={"populations": populations})

    root = execute(args, "populations", {}, final_evaluator=evaluate, paired=False)
    report = json.loads((root / "result.json").read_text())
    assert len(evaluations) == 1
    assert report["control"] is None
    assert "comparison" not in report
    assert not (root / "control").exists()
    assert report["treatment"]["metadata"]["populations"] == populations
    assert json.loads((root / "status.json").read_text()) == {"status": "completed"}
    with (root / "result.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["setting"] for row in rows] == ["all", "empty"]
    assert float(rows[0]["auc_delta"]) == 0
    assert float(rows[0]["test_log_loss"]) == populations["all"]["test_log_loss"]
    assert rows[1]["auc_delta"] == rows[1]["test_log_loss"] == ""


@pytest.mark.parametrize("stage", ["attach", "evaluate"])
def test_fixed_analysis_records_failures_at_run_and_experiment_level(tmp_path, stage):
    from mmctr.analysis.common import execute

    args = _fixed_args(tmp_path)

    def fail(*args):
        raise RuntimeError("injected failure")

    with pytest.raises(RuntimeError, match="injected failure"):
        execute(
            args,
            "fixed",
            {},
            attach=fail if stage == "attach" else None,
            final_evaluator=fail if stage == "evaluate" else None,
        )
    root = tmp_path / "results"
    status = json.loads(next(root.rglob("status.json")).read_text())
    metadata = json.loads(next(root.rglob("run_metadata.json")).read_text())
    assert status["status"] == metadata["status"] == "failed"
    assert "injected failure" in status["error"]
    assert not list(root.rglob("result.json"))


@pytest.mark.parametrize("extra", [[], ["--weight", "nan"], ["--weight", "-0.1"]])
def test_alignment_requires_one_valid_manual_weight(extra, tmp_path):
    from mmctr.analysis.alignment.run import main

    output = tmp_path / "results"
    with pytest.raises(SystemExit) as error:
        main(["--model", "dmf", "--method", "cosine", "--output-root", str(output), *extra])
    assert error.value.code == 2
    assert not output.exists()
