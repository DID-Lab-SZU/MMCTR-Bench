"""MMCTR commands; training dependencies load only when needed."""

import argparse
import json
import os
from pathlib import Path
from typing import Optional, Sequence

from mmctr import __version__
from mmctr.config.overrides import add_parameter_arguments, parameter_overrides

THREAD_ENVIRONMENT_KEYS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def _configure_threads(num_threads: int) -> None:
    if num_threads < 1:
        raise ValueError("num_threads must be >= 1")
    value = str(num_threads)
    for key in THREAD_ENVIRONMENT_KEYS:
        os.environ[key] = value


def _run_train(arguments: argparse.Namespace) -> int:
    """Set thread limits before importing the training libraries."""

    overrides = parameter_overrides(arguments)
    if arguments.num_threads is not None:
        _configure_threads(arguments.num_threads)
    from mmctr.training.entrypoint import Trainer

    trainer = Trainer(
        dataset_name=arguments.dataset_name,
        model_name=arguments.model_name,
        cuda=arguments.cuda,
        output_root=arguments.output_root,
        seed=arguments.seed,
        save_checkpoints=not arguments.no_checkpoints,
        validate_model_data=arguments.strict_data_match,
        dataset_config_path=arguments.dataset_config,
        model_config_dir=arguments.model_config_dir,
        model_overrides=overrides.get("model"),
        training_overrides=overrides.get("training"),
    )
    if arguments.validation_only:
        trainer.run(evaluate_test=False)
    else:
        trainer.run()
    return 0


def _run_efficiency(arguments: argparse.Namespace) -> int:
    """Measure one model's training and inference step efficiency."""
    _configure_threads(arguments.num_threads)
    from mmctr.analysis.efficiency_cli import run_efficiency

    return run_efficiency(arguments)


def _validate_config(arguments: argparse.Namespace) -> int:
    from mmctr.config import load_training_config

    config = load_training_config(arguments.config, project_root=arguments.project_root)
    print(json.dumps(config.to_dict(), ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _list_models(_arguments: argparse.Namespace) -> int:
    from mmctr.models import available_models

    print("\n".join(available_models()))
    return 0


def _list_datasets(_arguments: argparse.Namespace) -> int:
    from mmctr.data import available_datasets

    print("\n".join(available_datasets()))
    return 0


def _list_quantizers(_arguments: argparse.Namespace) -> int:
    from mmctr.quantization import available_quantizers

    print("\n".join(available_quantizers()))
    return 0


def add_train_arguments(parser: argparse.ArgumentParser) -> None:
    """Use the same options and training handler for both module entry points."""
    parser.add_argument("--dataset-name", "--dataset_name", default="antm2c")
    parser.add_argument(
        "--dataset-config", default=None, help="Explicit dataset catalog YAML for this run"
    )
    parser.add_argument("--model-name", "--model_name", default="dnn")
    parser.add_argument("--cuda", type=int, default=None)
    parser.add_argument("--output-root", "--output_root", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--model-config-dir", type=Path, help="parameter root (default: configs/models)"
    )
    parser.add_argument(
        "--validation-only",
        action="store_true",
        help="fit/select on validation without evaluating test",
    )
    parser.add_argument(
        "--no-checkpoints",
        action="store_true",
        help="keep validation-selected weights in memory; write no pt files",
    )
    parser.add_argument(
        "--strict-data-match",
        action="store_true",
        help="check the dataset fingerprint if specified in a custom model YAML",
    )
    parser.add_argument("--num-threads", type=int, default=8)
    add_parameter_arguments(parser)
    parser.set_defaults(handler=_run_train)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mmctr", description="MMCTR-Bench command line")
    parser.add_argument("--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="run an isolated training task")
    add_train_arguments(train)

    efficiency = subparsers.add_parser(
        "efficiency", help="measure model training and inference efficiency"
    )
    efficiency.add_argument("--dataset-name", default="antm2c")
    efficiency.add_argument("--dataset-config", type=Path)
    efficiency.add_argument("--model-name", default="dnn")
    efficiency.add_argument("--model-config-dir", type=Path)
    efficiency.add_argument("--cuda", type=int, default=0, help="CUDA index or -1 for CPU")
    efficiency.add_argument(
        "--mode", choices=("training", "inference", "both"), default="both"
    )
    efficiency.add_argument("--inference-split", choices=("train", "val", "test"), default="test")
    efficiency.add_argument("--batch-size", type=int)
    efficiency.add_argument("--warmup-steps", type=int, default=10)
    efficiency.add_argument("--measured-steps", type=int, default=100)
    efficiency.add_argument("--num-threads", type=int, default=1)
    efficiency.add_argument("--seed", type=int, default=2025)
    efficiency.add_argument("--output", type=Path, help="report directory")
    efficiency.set_defaults(handler=_run_efficiency)

    validate = subparsers.add_parser(
        "validate-config", help="validate and resolve a training YAML file"
    )
    validate.add_argument("--config", type=Path, required=True)
    validate.add_argument("--project-root", type=Path, default=None)
    validate.set_defaults(handler=_validate_config)

    models = subparsers.add_parser("list-models", help="list registered model names")
    models.set_defaults(handler=_list_models)

    quantizers = subparsers.add_parser(
        "list-quantizers", help="list registered quantization premodels"
    )
    quantizers.set_defaults(handler=_list_quantizers)

    datasets = subparsers.add_parser("list-datasets", help="list registered dataset names")
    datasets.set_defaults(handler=_list_datasets)

    return parser


def dispatch(parser: argparse.ArgumentParser, argv: Optional[Sequence[str]]) -> int:
    """Parse command-line arguments and dispatch to the selected command handler."""
    arguments = parser.parse_args(argv)
    try:
        return int(arguments.handler(arguments))
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    return 2


def main(argv: Optional[Sequence[str]] = None) -> int:
    return dispatch(build_parser(), argv)
