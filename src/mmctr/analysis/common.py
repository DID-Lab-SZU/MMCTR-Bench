"""Shared arguments, training and result files for analysis experiments."""

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
from typing import TYPE_CHECKING, Any, Callable, Dict, Mapping, Optional, Sequence

from mmctr.core import ContractError
from mmctr.config.overrides import add_parameter_arguments, parameter_overrides
from .comparison import compare_auc

if TYPE_CHECKING:
    from mmctr.core import RunResult
    from mmctr.training.entrypoint import Trainer

Intervention = Callable[["Trainer", Dict[str, Any]], Optional[Mapping[str, Any]]]
FinalEvaluator = Callable[["Trainer", int], "RunResult"]

DATASETS = ("antm2c", "microlens", "tiktok", "ebnerd")
MASK_RATES = (0.1, 0.3, 0.5, 0.7)


def parser_for(description: str, *, datasets: Sequence[str] = DATASETS) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model", "--model-name", dest="model", required=True, type=str.lower)
    parser.add_argument(
        "--dataset", "--dataset-name", dest="dataset", choices=datasets, default="antm2c"
    )
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--cuda", type=int, default=0, help="GPU index; -1 selects CPU")
    parser.add_argument("--num-threads", type=int, default=1)
    parser.add_argument("--dataset-config", help="optional dataset catalog YAML")
    parser.add_argument(
        "--model-config-dir", type=Path, help="parameter root (default: configs/models)"
    )
    add_parameter_arguments(parser)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/analysis"))
    parser.add_argument("--run-id", help="optional unique experiment directory name")
    return parser


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    from mmctr.utils.run_context import _atomic_write_text

    _atomic_write_text(path, json.dumps(payload, indent=2, allow_nan=False))


def _train_and_evaluate(
    trainer: "Trainer",
    setting: Dict[str, Any],
    *,
    seed: int,
    data_fingerprint: str,
    evaluator: Optional[FinalEvaluator],
) -> Dict[str, Any]:
    """Record the validation-selected epoch before running the final test."""
    import torch

    try:
        fitted = trainer.run(evaluate_test=False)
        epoch = int(fitted.metrics["best_epoch"])
        selection = {
            "setting": setting,
            "seed": seed,
            "run_id": trainer.run_context.run_id,
            "data_fingerprint": data_fingerprint,
            "best_epoch": epoch,
            "validation_auc": fitted.metrics["val_auc"],
            "validation_log_loss": fitted.metrics["val_log_loss"],
        }
        trainer.run_context.update_metadata(
            {"status": "running", "stage": "final_test", "selection": selection}
        )
        with torch.no_grad():
            result = evaluator(trainer, epoch) if evaluator else trainer.evaluate_final(epoch)
        trainer.run_context.finalize("completed", summary={**fitted.metrics, **result.metrics})
        return {
            "metrics": dict(result.metrics),
            "metadata": dict(result.metadata),
            "run_dir": str(trainer.run_context.root_dir),
            "selection": selection,
        }
    except BaseException as error:
        trainer.run_context.finalize("failed", error=repr(error))
        raise


def _run_arm(
    args: argparse.Namespace,
    root: Path,
    name: str,
    setting: Dict[str, Any],
    protocol: Dict[str, Any],
    intervention: Optional[Intervention] = None,
    evaluator: Optional[FinalEvaluator] = None,
) -> Dict[str, Any]:
    from mmctr.training.entrypoint import Trainer
    from mmctr.utils.helper import setup_seed

    overrides = protocol["fixed_overrides"]
    trainer = Trainer(
        dataset_name=args.dataset,
        model_name=protocol["model"],
        seed=args.seed,
        cuda=args.cuda,
        save_checkpoints=False,
        model_config_dir=args.model_config_dir,
        dataset_config_path=args.dataset_config,
        output_root=str(root),
        run_parent=root / name,
        model_overrides=overrides.get("model"),
        training_overrides=overrides.get("training"),
    )
    try:
        if trainer.data_config[args.dataset]["fingerprint"] != protocol["data_fingerprint"]:
            raise ContractError("analysis data changed after the protocol was recorded")
        setup_seed(args.seed)
        detail = intervention(trainer, setting) if intervention else {}
        trainer.run_context.write_resolved_config(
            {
                "model": trainer.model_config,
                "data": trainer.data_config[args.dataset],
                "train": trainer.train_config,
                "analysis": {
                    **protocol,
                    "arm": name,
                    "setting": setting,
                    "adaptation": detail,
                },
                "run": trainer.run_context.runtime_config(),
            }
        )
    except BaseException as error:
        trainer.run_context.finalize("failed", error=repr(error))
        raise

    report = _train_and_evaluate(
        trainer,
        setting,
        seed=args.seed,
        data_fingerprint=protocol["data_fingerprint"],
        evaluator=evaluator,
    )
    return {"adaptation": dict(detail or {}), **report}


def _write_results(
    root: Path,
    protocol: Dict[str, Any],
    treatment: Dict[str, Any],
    control: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    report = {"protocol": protocol, "treatment": treatment, "control": control}
    rows = []
    if control is not None:
        comparison = compare_auc(treatment["metrics"]["test_auc"], control["metrics"]["test_auc"])
        report["comparison"] = comparison
        rows.append({"setting": "selected", **treatment["metrics"], **comparison})
    else:
        for regime, value in treatment["metadata"].get("populations", {}).items():
            rows.append(
                {
                    "setting": regime,
                    **value["population"],
                    **value["comparison"],
                    "test_log_loss": value.get("test_log_loss"),
                }
            )
    _write_json(root / "result.json", report)
    if rows:
        with (root / "result.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return report


def execute(
    args: argparse.Namespace,
    family: str,
    setting: Dict[str, Any],
    attach: Optional[Intervention] = None,
    final_evaluator: Optional[FinalEvaluator] = None,
    *,
    paired: bool = True,
) -> Path:
    """Train each experiment arm and evaluate validation-selected weights on test."""
    from mmctr.models.common.registry import model_spec

    model_name = model_spec(args.model).name
    overrides = parameter_overrides(args)
    if not isinstance(setting, dict):
        raise ContractError("analysis requires one setting mapping")
    protocol = {
        "version": "paper-analysis-v1",
        "family": family,
        "model": model_name,
        "dataset": args.dataset,
        "seed": args.seed,
        "settings": [setting],
        "fixed_overrides": overrides,
        "model_config_dir": str(args.model_config_dir)
        if args.model_config_dir
        else "configs/models",
        "selection": "validation_auc",
        "native_control": paired,
        "search": "fixed_configuration",
    }
    from mmctr.cli.app import _configure_threads

    _configure_threads(args.num_threads)
    from mmctr.config import load_dataset_catalog
    from mmctr.training import entrypoint

    catalog = load_dataset_catalog(
        args.dataset_config or entrypoint.PROJECT_ROOT / "configs/datasets/catalog.yaml",
        args.dataset,
        entrypoint.PROJECT_ROOT,
    )
    run_id = (
        args.run_id or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:8]
    )
    if Path(run_id).name != run_id or run_id in (".", ".."):
        raise ContractError("run-id must be a single directory name")
    root = args.output_root.resolve() / family / args.dataset / model_name / run_id
    root.mkdir(parents=True, exist_ok=False)
    source_root = Path(__file__).parent
    protocol["source_hashes"] = {
        str(p.relative_to(source_root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(source_root.rglob("*.py"))
    }
    protocol["data_fingerprint"] = catalog[args.dataset]["fingerprint"]
    _write_json(root / "protocol.json", protocol)
    _write_json(root / "status.json", {"status": "running"})

    try:
        # Train treatment and control independently.
        treatment = _run_arm(args, root, "treatment", setting, protocol, attach, final_evaluator)
        control = _run_arm(args, root, "control", {}, protocol) if paired else None
        report = _write_results(root, protocol, treatment, control)
        _write_json(root / "status.json", {"status": "completed"})
        print(
            json.dumps(
                {
                    "result": str(root / "result.json"),
                    "csv": str(root / "result.csv"),
                    "comparison": report.get("comparison"),
                },
                indent=2,
            )
        )
        return root
    except BaseException as error:
        _write_json(root / "status.json", {"status": "failed", "error": repr(error)})
        raise
