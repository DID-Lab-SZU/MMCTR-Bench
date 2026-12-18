"""Attach fusion replacements and model-specific adapters for diagnostic training."""

from dataclasses import replace
from typing import Any, Dict
import torch
from mmctr.core import ContractError
from mmctr.models.common.components.fusion import FusionOutput
from mmctr.training.optimizers import PhasedAdam, build_optimizer
from .operators import (
    LOCAL_FUSIONS,
    SEQUENCE_FUSIONS,
    build_diagnostic_fusion,
    PAPER_FUSIONS,
)

# Fusion module attributes replaced for each supported model.
NATIVE_SITES = {
    "dnn_mm": ("target_fusion", "history_fusion"),
    "dnn_mm_seq": ("target_fusion", "history_fusion"),
    "lmf": ("target_fusion", "history_fusion"),
    "mtfn": ("target_fusion", "history_fusion"),
    "make": ("modal_fusion",),
    "naml": ("modal_fusion",),
    "marn": ("private_fusion",),
    "em3": ("fq_former",),
    "diff_msin": ("src_fusion",),
    "m3srec": ("target_fusion", "history_fusion"),
    "mb": ("fusion",),
    "gmmf": ("prediction_fusion",),
    "simcen": ("prediction_fusion",),
}


class FusionReplacement(torch.nn.Module):
    """Adapt a diagnostic fusion operator to a model fusion site's interface and output width."""

    def __init__(self, method, names, dimension, output_dim, config, interface="mapping"):
        super().__init__()
        self.names, self.interface = tuple(names), interface
        self.operator = build_diagnostic_fusion(method, dimension, names, config)
        self.output_dim = output_dim
        self.adapter = (
            torch.nn.Identity()
            if self.operator.output_dim == output_dim
            else torch.nn.Linear(self.operator.output_dim, output_dim)
        )
        self.losses = []

    def forward(self, features, presence=None):
        if self.interface == "tokens":
            features = {name: features[:, i] for i, name in enumerate(self.names)}
        elif self.interface == "tuple":
            features = dict(zip(self.names, features))
        shape = features[self.names[0]].shape
        values = {n: features[n] for n in self.names}
        if presence is not None:
            values = {n: v * presence[n].unsqueeze(-1) for n, v in values.items()}
        flat = {n: v.reshape(-1, v.shape[-1]) for n, v in values.items()}
        result = self.operator(flat)
        fused = self.adapter(result.fused).reshape(*shape[:-1], self.output_dim)
        if self.training:
            self.losses.append(dict(result.auxiliary_losses))
        if self.interface in ("tokens", "tensor_mapping"):
            return fused
        if self.interface == "tuple":
            # Only reporting consumes these weights; no native computation uses them.
            weights = fused.new_full((shape[0], len(self.names)), 1 / len(self.names))
            return fused, weights
        return FusionOutput(fused)

    def forward_with_attention(self, features, presence=None):
        result = self(features, presence)
        shape = result.fused.shape[:-1] + (len(self.names),)
        # Zero attention weights mark unavailable diagnostic representations.
        return result, result.fused.new_zeros(shape)


class SequencePredictionFusion(torch.nn.Module):
    """Add target-conditioned history information to the native prediction features."""

    def __init__(self, method, names, dimension, output_dim, config):
        super().__init__()
        self.names = tuple(names)
        self.operator = build_diagnostic_fusion(method, dimension, names, config)
        self.projection = torch.nn.Linear(self.operator.output_dim, output_dim)

    def forward(self, prediction, target, history, mask):
        target = {name: target[name] for name in self.names}
        history = {name: history[name] for name in self.names}
        fused = self.operator(target, history, mask)
        correction = self.projection(fused.fused)
        return prediction + correction.masked_fill(~mask.any(dim=1, keepdim=True), 0)


class FusionModel(torch.nn.Module):
    def __init__(self, backbone, sites):
        super().__init__()
        self.backbone = backbone
        self.sites = sites

    def forward(self, batch):
        """Run the wrapped model and merge auxiliary losses collected at fusion sites."""

        for site in self.sites:
            getattr(self.backbone, site).losses.clear()
        output = self.backbone(batch)
        losses = dict(output.auxiliary_losses)
        for site in self.sites:
            layer = getattr(self.backbone, site)
            for i, terms in enumerate(layer.losses):
                for key, value in terms.items():
                    losses["fusion_{}_{}_{}".format(site, i, key)] = value
            layer.losses.clear()
        return replace(output, auxiliary_losses=losses)


def replace_local_fusion(model, name, method, operator_config):
    """Replace local fusion sites while preserving the backbone's trained parameters."""
    sites = NATIVE_SITES[name]
    for site in sites:
        old = getattr(model, site)
        names = (
            model.history_feature_names
            if site == "history_fusion" and hasattr(model, "history_feature_names")
            else model.feature_names
        )
        interface = "mapping"
        width = getattr(old, "output_dim", model.projection_dim)
        dimension = model.projection_dim
        if site == "prediction_fusion":
            names, dimension = old.features, old.input_dim
        elif name in ("em3", "m3srec"):
            interface = "tokens"
            names = getattr(model, "modal_names", names)
        elif name == "mb":
            interface, names = "tuple", model.modal_names
        elif name == "diff_msin":
            interface = "tensor_mapping"
            dimension = model.projection_dim
            width = dimension
        layer = FusionReplacement(method, names, dimension, width, operator_config, interface)
        setattr(model, site, layer)
    if name == "diff_msin" and method == "mtfn":
        from .numerical_stability import widen_batch_norm

        widen_batch_norm(model.dnn)
    return FusionModel(model, sites)


def attach(trainer, setting):
    """Attach the selected fusion replacement or model-specific adapter to the trainer."""

    model, name, method = trainer.model, trainer.model_name, setting["method"]
    if method not in PAPER_FUSIONS:
        raise ContractError("unknown fusion method: {}".format(method))
    if not hasattr(model, "feature_names") or len(model.feature_names) < 2:
        raise ContractError("fusion analysis requires a multimodal model")
    if name == "gmmf":
        optimizer = trainer.engine.optimizer
        if not isinstance(optimizer, PhasedAdam) or optimizer.state:
            raise ContractError("GMMF fusion must be attached before phased training starts")
    detail: Dict[str, Any]
    operator_config = setting.get("operator_config", {})
    if name in ("gmmf", "simcen") and method in SEQUENCE_FUSIONS:
        history_names = getattr(model, "history_feature_names", model.feature_names)
        names = tuple(n for n in model.feature_names if n in history_names)
        model.sequence_fusion = SequencePredictionFusion(
            method,
            names,
            model.projection_dim,
            model.prediction_fusion.output_dim,
            operator_config,
        )
        result = model
        detail = {
            "structure_policy": "native_features_with_sequence_fusion",
            "pure_fusion_ablation": False,
            "fusion_inputs": list(names),
            "native_training_phases_preserved": True,
        }
    elif method in LOCAL_FUSIONS and name in NATIVE_SITES:
        result = replace_local_fusion(model, name, method, operator_config)
        sites = result.sites
        detail = {
            "structure_policy": "native_module_replacement",
            "sites": list(sites),
            "pure_fusion_ablation": True,
            "downstream_dimensions": "unchanged via linear adapters",
        }
        if name in ("naml", "mb"):
            detail["attention_diagnostics"] = "unavailable for substituted NAML/MB fusion"
        if name in ("gmmf", "simcen"):
            detail["fusion_inputs"] = list(model.prediction_fusion.names)
            detail["native_training_phases_preserved"] = True
    else:
        from .adapters import build_fusion_study_model

        config = {**trainer.model_config, **operator_config}
        result = build_fusion_study_model(
            name,
            method,
            config,
            trainer.data_config[trainer.dataset_name],
            trainer.train_config["quantization_artifact_dir"],
        )
        detail = {
            "structure_policy": getattr(result, "structure_policy", "adapted_backbone"),
            "pure_fusion_ablation": False,
            "description": "The backbone is adapted for the selected fusion method.",
            "native_training_phases_preserved": False,
        }
        trainer.engine.alternating_phases = ()
    result.to(trainer.engine.device)
    trainer.model = trainer.engine.model = result
    if name == "gmmf":
        # Keep phase settings and callbacks; include fusion parameters in the main group.
        groups = model.optimization_parameter_groups()
        for group in trainer.engine.optimizer.param_groups:
            group["params"] = list(groups[group["phase"]])
    else:
        trainer.engine.optimizer = build_optimizer(
            result,
            trainer.train_config["optim"],
            trainer.train_config["lr"],
            trainer.train_config["l2"],
        )
    trainer.run_context.update_metadata({"fusion_adaptation": detail})
    return detail
