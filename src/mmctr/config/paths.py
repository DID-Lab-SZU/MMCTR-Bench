"""Resolve dataset catalog paths and direct environment overrides."""

import os
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

from .loading import load_yaml_mapping
from .schema import ConfigValidationError


PathLike = Union[str, Path]
DATASETS = ("antm2c", "ebnerd", "microlens", "tiktok")
DATASET_ENVIRONMENT_KEYS = {name: "MMCTR_{}_DATA_DIR".format(name.upper()) for name in DATASETS}


def resolve_dataset_config(
    dataset_name: str,
    dataset_config: Mapping[str, Any],
    project_root: PathLike,
    environ: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Return a copy with one unambiguous absolute dataset directory."""

    name = dataset_name.lower()
    if name not in DATASETS:
        raise ConfigValidationError(["unknown dataset: {}".format(name)])
    if not isinstance(dataset_config, Mapping):
        raise ConfigValidationError(["dataset config must be a mapping"])
    configured_name = dataset_config.get("name")
    if configured_name != name:
        raise ConfigValidationError(
            ["dataset config name {!r} does not match {!r}".format(configured_name, name)]
        )

    resolved = deepcopy(dict(dataset_config))
    environment = os.environ if environ is None else environ
    override = environment.get(DATASET_ENVIRONMENT_KEYS[name])
    raw_data_dir = override or resolved.get("data_dir")
    if not isinstance(raw_data_dir, (str, Path)) or not str(raw_data_dir).strip():
        raise ConfigValidationError(["data_dir must be a non-empty path"])
    data_dir = Path(raw_data_dir).expanduser()
    if override:
        if not data_dir.is_absolute():
            raise ConfigValidationError(["dataset environment path must be absolute"])
        if not data_dir.is_dir():
            raise ConfigValidationError(["dataset environment directory does not exist"])
    elif not data_dir.is_absolute():
        data_dir = Path(project_root).expanduser().resolve() / data_dir
    resolved["data_dir"] = str(data_dir.resolve())
    return resolved


def load_dataset_catalog(
    config_path: PathLike,
    dataset_name: str,
    project_root: PathLike,
    environ: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Resolve the selected dataset's directory and verified manifest identity."""

    from mmctr.data.datasets.arrays import load_manifest

    catalog = load_yaml_mapping(config_path)
    name = dataset_name.lower()
    if name not in catalog:
        raise ConfigValidationError(
            ["dataset {!r} is missing from {}".format(name, Path(config_path).resolve())]
        )
    catalog[name] = resolve_dataset_config(
        name,
        catalog[name],
        project_root=project_root,
        environ=environ,
    )
    data = catalog[name]
    manifest = load_manifest(Path(data["data_dir"]) / "manifest.json")
    if manifest.name != name:
        raise ConfigValidationError(["dataset manifest name does not match {!r}".format(name)])
    if "fingerprint" in data and data["fingerprint"] != manifest.fingerprint:
        raise ConfigValidationError(["dataset fingerprint does not match manifest"])
    metadata = manifest.metadata
    dimensions = manifest.feature_dimensions
    context_names = metadata.get("context_features", [])
    item_dimensions = {
        "id": 0,
        **{
            key: value
            for key, value in dimensions.items()
            if key not in {"id", "domain", *context_names}
        },
    }
    data.update(
        fingerprint=manifest.fingerprint,
        storage_format=manifest.storage_format,
        padding_id=manifest.padding_id,
        id_offsets=dict(manifest.id_offsets),
        seq_len=manifest.sequence_length,
        mm_dims=item_dimensions,
        mm_seq_dims=dict(item_dimensions),
        user_features_dim={
            "id": 0,
            **({"text": sum(dimensions[key] for key in context_names)} if context_names else {}),
        },
        id_fields_num=2 + metadata.get("id_features", {}).get("extra_fields", 0),
    )
    if name == "antm2c" and "max_encoded_id" in metadata:
        data.update(
            id_feature_num=metadata["max_encoded_id"],
            min_item_id=manifest.id_offsets["item"] + 1,
            min_user_id=1,
        )
    if name == "ebnerd":
        fields = metadata.get("id_features", {})
        data.update(
            id_feature_num=metadata["max_encoded_id"],
            min_item_id=manifest.id_offsets["item"],
            min_user_id=1,
            extra_id_fields=fields.get("extra_fields", 0),
            id_field_widths=[item["width"] for item in fields.get("fields", [])],
        )
    return catalog
