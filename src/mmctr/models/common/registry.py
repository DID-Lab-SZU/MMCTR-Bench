"""Load model classes on demand by name."""

from typing import Any, Mapping

from mmctr.core.registry import ComponentRegistry, ComponentSpec


MODEL_REGISTRY = ComponentRegistry("model")
MODEL_REGISTRY.register_many(
    [
        ComponentSpec(
            "dnn",
            "mmctr.models.baseline.dnn",
            "DNN",
        ),
        ComponentSpec(
            "dnn_mm",
            "mmctr.models.mm_models.dnn_mm",
            "DNN_mm",
        ),
        ComponentSpec(
            "dnn_mm_seq",
            "mmctr.models.mm_models.dnn_mm_seq",
            "DNN_mm_seq",
            aliases=("dnn_seq",),
        ),
        ComponentSpec(
            "dcn",
            "mmctr.models.baseline.dcn",
            "DCN",
        ),
        ComponentSpec(
            "deepfm",
            "mmctr.models.baseline.deepfm",
            "DeepFM",
        ),
        ComponentSpec(
            "din",
            "mmctr.models.baseline.din",
            "DIN",
        ),
        ComponentSpec(
            "autoint",
            "mmctr.models.baseline.autoint",
            "AutoInt",
        ),
        ComponentSpec(
            "lmf",
            "mmctr.models.mm_models.lmf",
            "LMF",
        ),
        ComponentSpec(
            "diff_msin",
            "mmctr.models.mm_models.diff_msin",
            "Diff_MSIN",
        ),
        ComponentSpec(
            "marn",
            "mmctr.models.mm_models.marn",
            "MARN",
        ),
        ComponentSpec(
            "mtfn",
            "mmctr.models.mm_models.mtfn",
            "MTFN",
        ),
        ComponentSpec(
            "dmf",
            "mmctr.models.mm_models.dmf",
            "DMF",
        ),
        ComponentSpec(
            "simcen",
            "mmctr.models.mm_models.simcen",
            "SimCEN",
        ),
        ComponentSpec(
            "naml",
            "mmctr.models.mm_models.naml",
            "NAML",
        ),
        ComponentSpec(
            "make",
            "mmctr.models.mm_models.make",
            "MAKE",
        ),
        ComponentSpec(
            "em3",
            "mmctr.models.mm_models.em3",
            "EM3",
        ),
        ComponentSpec(
            "gmmf",
            "mmctr.models.mm_models.gmmf",
            "GMMF",
            metadata={
                "alternating_optimization": "gmmf_gan",
            },
        ),
        ComponentSpec(
            "qarm",
            "mmctr.models.mm_models.qarm",
            "QARM",
            metadata={
                "quantization_artifacts": "rq_per_modality",
            },
        ),
        ComponentSpec(
            "psrq",
            "mmctr.models.mm_models.psrq",
            "MCCA",
            aliases=("mcca",),
            metadata={
                "quantization_artifacts": "psrq",
            },
        ),
        ComponentSpec(
            "mb",
            "mmctr.models.mm_models.mb",
            "MB",
        ),
        ComponentSpec(
            "pamd",
            "mmctr.models.mm_models.pamd",
            "PAMD",
        ),
        ComponentSpec(
            "mmmlp",
            "mmctr.models.mm_models.mmmlp",
            "MMMLP",
        ),
        ComponentSpec(
            "m3srec",
            "mmctr.models.mm_models.m3srec",
            "M3SRec",
        ),
    ]
)


def available_models():
    return MODEL_REGISTRY.names()


def model_spec(name: str) -> ComponentSpec:
    return MODEL_REGISTRY.spec(name)


def resolve_model_class(name: str):
    return MODEL_REGISTRY.resolve(name)


def resolve_model_config(model_config, data_config):
    """Apply the dataset-scoped identity embedding width without changing other dimensions."""
    result = dict(model_config)
    dimension = data_config.get("id_embedding_dim")
    if dimension is not None:
        if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension <= 0:
            raise ValueError("id_embedding_dim must be a positive integer")
        result["latent_dim"] = dimension
        dataset = str(data_config.get("name", "")).lower()
        if isinstance(result.get(dataset), Mapping):
            result[dataset] = {**result[dataset], "latent_dim": dimension}
    return result


def create_model(name: str, *args: Any, **kwargs: Any):
    """Apply dataset-specific ID dimensions and instantiate the registered model."""

    data_config = kwargs.get("data_config", args[1] if len(args) > 1 else {})
    if data_config.get("structured_feature_dim"):
        raise ValueError(
            "models require categorical and bucketed ID fields, not structured_feature_dim"
        )
    if len(args) >= 2:
        args = (resolve_model_config(args[0], data_config), *args[1:])
    elif "model_config" in kwargs:
        kwargs["model_config"] = resolve_model_config(kwargs["model_config"], data_config)
    return MODEL_REGISTRY.create(name, *args, **kwargs)


def create_model_from_artifacts(
    name: str,
    model_config,
    data_config,
    artifact_root,
):
    """Compose a pure CTR model with validated pretrained quantization artifacts."""

    model_config = resolve_model_config(model_config, data_config)
    spec = model_spec(name)
    if "quantization_artifacts" not in spec.metadata:
        return create_model(name, model_config, data_config)
    from mmctr.quantization import load_model_quantization_dependencies

    dependencies = load_model_quantization_dependencies(
        spec.name, model_config, data_config, artifact_root
    )
    return create_model(name, model_config, data_config, **dependencies)


__all__ = [
    "MODEL_REGISTRY",
    "available_models",
    "create_model",
    "create_model_from_artifacts",
    "model_spec",
    "resolve_model_class",
]
