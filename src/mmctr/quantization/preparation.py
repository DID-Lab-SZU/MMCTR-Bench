"""Shared configuration preparation for RQ and PSRQ fitting."""

from pathlib import Path
from typing import Any, Dict, Tuple

from mmctr.config import (
    ConfigValidationError,
    load_dataset_catalog,
    load_model_config,
    runtime_defaults,
)
from mmctr.config.runtime import RQConfig
from mmctr.utils import helper


def load_pretraining_config(
    project_root: Path, dataset: str, quantizer: str
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Load the fitting parameters and feature catalog for one quantizer."""
    parameters = load_model_config(project_root / "configs/models", dataset, quantizer)
    settings = parameters["pretraining" if quantizer == "psrq" else "training"]
    if quantizer == "rq":
        training = RQConfig.from_mapping(settings, project_root).to_dict()
    else:
        batch_size = settings.get("batch_size")
        if type(batch_size) is not int or batch_size <= 0:
            raise ConfigValidationError(["PSRQ batch_size must be a positive integer"])
        if type(settings["max_epochs"]) is not int or settings["max_epochs"] <= 0:
            raise ConfigValidationError(["PSRQ max_epochs must be a positive integer"])
        if settings["lr"] <= 0 or settings["l2"] < 0:
            raise ConfigValidationError(["PSRQ requires positive lr and nonnegative l2"])
        training = {**runtime_defaults(project_root), **settings}
    data = load_dataset_catalog(
        project_root / "configs/datasets/catalog.yaml", dataset, project_root=project_root
    )[dataset]
    helper.setup_seed(training["seed"])
    return training, data, parameters["model"]
