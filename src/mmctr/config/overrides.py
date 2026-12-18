"""Manual model and training overrides shared by command-line entry points."""

import argparse
import math
from pathlib import Path
from typing import Any, Dict


def nonnegative_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("must be finite and >= 0")
    return number


def _learning_rate(value: str) -> float:
    number = nonnegative_float(value)
    if number == 0:
        raise argparse.ArgumentTypeError("must be > 0")
    return number


def _dropout(value: str) -> float:
    number = nonnegative_float(value)
    if number >= 1:
        raise argparse.ArgumentTypeError("must be < 1")
    return number


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return number


def add_parameter_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config", type=Path, help="YAML overrides with model and/or training mappings"
    )
    parameters = parser.add_argument_group(
        "parameter overrides", "Override --config and model YAML"
    )
    parameters.add_argument("--lr", type=_learning_rate, help="learning rate")
    parameters.add_argument("--l2", type=nonnegative_float, help="optimizer weight decay")
    parameters.add_argument("--optim", choices=("adam", "adamw", "sgd"), help="optimizer")
    parameters.add_argument("--dropout", type=_dropout, help="CTR model dropout probability")
    parameters.add_argument("--batch-size", type=_positive_int, help="examples per batch")
    parameters.add_argument("--max-epochs", type=_positive_int, help="maximum training epochs")
    parameters.add_argument(
        "--early-stop-patience", type=_positive_int, help="epochs without validation improvement"
    )


def parameter_overrides(args: argparse.Namespace) -> Dict[str, Any]:
    from .loading import load_yaml_mapping
    from .models import MODEL_TRAINING_KEYS

    data = load_yaml_mapping(args.config) if args.config else {}
    if set(data) - {"model", "training"} or any(not isinstance(v, dict) for v in data.values()):
        raise ValueError("--config accepts only model/training mappings")
    unknown = set(data.get("training", {})) - MODEL_TRAINING_KEYS
    if unknown:
        raise ValueError("unsupported training overrides: {}".format(sorted(unknown)))
    if "model_name" in data.get("model", {}):
        raise ValueError("model_name cannot be a model override")
    for key in ("lr", "l2", "optim", "batch_size", "max_epochs", "early_stop_patience"):
        value = getattr(args, key, None)
        if value is not None:
            data.setdefault("training", {})[key] = value
    if args.dropout is not None:
        data.setdefault("model", {})["dropout"] = args.dropout
    return data
