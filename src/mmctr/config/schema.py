"""Typed configuration schemas for runtime-critical settings."""

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Dict, List, Mapping, Union, cast


PathLike = Union[str, Path]


class ConfigValidationError(ValueError):
    """Raised when one or more configuration constraints are violated."""

    def __init__(self, issues: List[str]):
        self.issues = tuple(issues)
        super().__init__("invalid configuration: " + "; ".join(self.issues))


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _resolve_path(value: Any, key: str, project_root: Path, issues: List[str]) -> Path:
    if not isinstance(value, (str, Path)) or not str(value).strip():
        issues.append("{} must be a non-empty path".format(key))
        return project_root
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = project_root / path
    return path.resolve()


@dataclass(frozen=True)
class TrainingConfig:
    """Training parameters with absolute runtime paths."""

    max_epochs: int
    lr: float
    l2: float
    batch_size: int
    optim: str
    early_stop_patience: int
    quantization_artifact_dir: Path
    output_root: Path
    cuda: int
    seed: int

    @classmethod
    def from_mapping(
        cls,
        values: Mapping[str, Any],
        project_root: PathLike,
    ) -> "TrainingConfig":
        """Validate training fields, collect errors and resolve filesystem paths."""

        if not isinstance(values, Mapping):
            raise ConfigValidationError(["training config must be a mapping"])

        expected = {item.name for item in fields(cls)}
        actual = set(values)
        issues = []
        missing = sorted(expected - actual)
        unknown = sorted(actual - expected)
        if missing:
            issues.append("missing keys: {}".format(", ".join(missing)))
        if unknown:
            issues.append("unknown keys: {}".format(", ".join(unknown)))

        def integer(key: str, minimum: int) -> int:
            value = values.get(key)
            if not _is_int(value):
                issues.append("{} must be an integer >= {}".format(key, minimum))
                return minimum
            integer_value = cast(int, value)
            if integer_value < minimum:
                issues.append("{} must be an integer >= {}".format(key, minimum))
                return minimum
            return integer_value

        def number(key: str, minimum: float, strict: bool = False) -> float:
            value = values.get(key)
            if not _is_number(value):
                operator = ">" if strict else ">="
                issues.append("{} must be a number {} {}".format(key, operator, minimum))
                return minimum
            number_value = float(cast(Union[int, float], value))
            invalid = number_value <= minimum if strict else number_value < minimum
            if invalid:
                operator = ">" if strict else ">="
                issues.append("{} must be a number {} {}".format(key, operator, minimum))
                return minimum
            return number_value

        max_epochs = integer("max_epochs", 1)
        early_stop_patience = integer("early_stop_patience", 1)
        batch_size = integer("batch_size", 1)
        seed = integer("seed", 0)
        cuda = integer("cuda", -1)
        lr = number("lr", 0.0, strict=True)
        l2 = number("l2", 0.0)

        optim_value = values.get("optim")
        if not isinstance(optim_value, str) or optim_value.lower() not in {"sgd", "adam", "adamw"}:
            issues.append("optim must be one of: sgd, adam, adamw")
            optim = "adamw"
        else:
            optim = optim_value.lower()

        root = Path(project_root).expanduser().resolve()
        quantization_artifact_dir = _resolve_path(
            values.get("quantization_artifact_dir"),
            "quantization_artifact_dir",
            root,
            issues,
        )
        output_root = _resolve_path(values.get("output_root"), "output_root", root, issues)

        if issues:
            raise ConfigValidationError(issues)
        return cls(
            max_epochs=max_epochs,
            lr=lr,
            l2=l2,
            batch_size=batch_size,
            optim=optim,
            early_stop_patience=early_stop_patience,
            quantization_artifact_dir=quantization_artifact_dir,
            output_root=output_root,
            cuda=cuda,
            seed=seed,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            key: str(value) if isinstance(value, Path) else value
            for key, value in asdict(self).items()
        }
