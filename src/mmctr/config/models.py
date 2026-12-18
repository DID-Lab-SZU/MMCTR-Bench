"""Load per-dataset model and training parameters."""

import re
from pathlib import Path
from typing import Any, Dict, Optional


from .loading import load_yaml_mapping
from .schema import ConfigValidationError

MODEL_TRAINING_KEYS = frozenset(
    {"lr", "l2", "batch_size", "optim", "max_epochs", "early_stop_patience"}
)


def model_config_path(directory: Path, dataset: str, model: str) -> Path:
    """Use canonical names as path components, without allowing directory traversal."""

    for name in (dataset, model):
        if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
            raise ConfigValidationError(["invalid model config name: {!r}".format(name)])
    return Path(directory).expanduser().resolve() / dataset / (model + ".yaml")


def load_model_config(
    directory: Path, dataset: str, model: str, data_fingerprint: Optional[str] = None
) -> Dict[str, Any]:
    """Load parameters; check their data identity when a fingerprint is supplied."""

    path = model_config_path(directory, dataset, model)
    payload = load_yaml_mapping(path)
    for key, expected in (
        ("schema_version", 1),
        ("dataset", dataset),
        ("model_name", model),
    ):
        if key in payload and payload[key] != expected:
            raise ConfigValidationError(["model config {} mismatch: {}".format(key, path)])
    if (
        data_fingerprint is not None
        and payload.get("data_fingerprint") is not None
        and payload["data_fingerprint"] != data_fingerprint
    ):
        raise ConfigValidationError(["model config data_fingerprint mismatch: {}".format(path)])
    payload.setdefault("selection", {})
    for key in ("model", "training", "selection"):
        if not isinstance(payload.get(key), dict):
            raise ConfigValidationError(["model config {} must be a mapping".format(key)])
    if "model_name" in payload["model"]:
        raise ConfigValidationError(["model_name cannot be a model override"])
    unknown = set(payload["training"]) - MODEL_TRAINING_KEYS
    if unknown:
        raise ConfigValidationError(["unsupported model training keys: {}".format(sorted(unknown))])
    if "pretraining" in payload:
        values = payload["pretraining"]
        required = MODEL_TRAINING_KEYS - {"early_stop_patience"}
        if not isinstance(values, dict) or not required <= set(values) <= MODEL_TRAINING_KEYS:
            raise ConfigValidationError(
                ["pretraining requires lr, l2, batch_size, optim and max_epochs"]
            )
    return payload
