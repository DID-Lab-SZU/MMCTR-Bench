"""Run defaults independent of dataset/model optimization parameters."""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Mapping

from .schema import ConfigValidationError, PathLike, TrainingConfig


def runtime_defaults(project_root: PathLike) -> Dict[str, Any]:
    """Resolve conventional runtime locations; callers can override run arguments."""
    root = Path(project_root).expanduser().resolve()
    return {
        "quantization_artifact_dir": str(root / "outputs/quantization/artifacts"),
        "output_root": str(root / "outputs"),
        "cuda": 1,
        "seed": 2025,
    }


def resolve_training_config(
    parameters: Mapping[str, Any], project_root: PathLike
) -> TrainingConfig:
    """Require model-owned hyperparameters and add only runtime defaults."""
    return TrainingConfig.from_mapping(
        {**runtime_defaults(project_root), **parameters}, project_root
    )


@dataclass(frozen=True)
class RQConfig:
    """KMeans reads the feature table in batches and uses its own stopping criterion."""

    batch_size: int
    quantization_artifact_dir: str
    seed: int

    @classmethod
    def from_mapping(cls, settings: Mapping[str, Any], project_root: PathLike) -> "RQConfig":
        batch_size = settings.get("batch_size")
        if type(batch_size) is not int or batch_size <= 0:
            raise ConfigValidationError(["RQ batch_size must be a positive integer"])
        defaults = runtime_defaults(project_root)
        return cls(batch_size, defaults["quantization_artifact_dir"], defaults["seed"])

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
