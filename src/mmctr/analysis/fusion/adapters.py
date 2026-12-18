"""Model-specific adaptations for fusion experiments."""

from typing import Mapping

import torch

from mmctr.core import Batch, ContractError, ModelOutput
from mmctr.models.common.base import HistoryCapability
from mmctr.models.common.layers import MultiLayerPerceptron
from mmctr.models.common.multimodal import _PooledMultimodalModel, _build_fusion
from mmctr.models.common.sequence import _SequenceMultimodalModel
from .operators import SEQUENCE_FUSIONS, build_diagnostic_fusion
from .sequence_adapters import projection


class AdaptedTensorFusion(_PooledMultimodalModel):
    """Keep the native candidate tensor fusion and encode history with DTA or DMF."""

    def __init__(self, model_name, method, config, data):
        super().__init__(config, data)
        self.history_capability = HistoryCapability.SEQUENCE_TOKENS
        self.structure_policy = "native_target_tensor_fusion_with_sequence_history"
        self.target_fusion = _build_fusion(
            model_name,
            self.feature_names,
            self.projection_dim,
            rank=int(config.get("rank", 5 if model_name == "lmf" else 20)),
            output_dim=int(config.get("fusion_dim", 16)),
        )
        self.names = tuple(n for n in self.feature_names if n in self.history_feature_names)
        self.history_fusion = build_diagnostic_fusion(
            method, self.projection_dim, self.names, config
        )
        width = self.target_fusion.output_dim
        self.history_projection = projection(self.history_fusion.output_dim, width)
        self.dnn, self.out_put = self.make_predictor(2 * width)

    def forward_batch(self, batch: Batch) -> ModelOutput:
        target = self.project_target(batch)
        history = self.project_history(batch)
        candidate = self.target_fusion(target).fused
        sequence = self.history_fusion(
            {n: target[n] for n in self.names},
            {n: history[n] for n in self.names},
            batch.history_mask,
        )
        interest = self.history_projection(sequence.fused)
        interest = interest.masked_fill(~batch.history_mask.any(1, keepdim=True), 0)
        logits = self.out_put(self.dnn(self.prediction_features(batch, candidate, interest)))
        return ModelOutput(logits, auxiliary_losses=sequence.auxiliary_losses)


class AdaptedDNNFusion(_SequenceMultimodalModel):
    def __init__(self, method, config, data):
        super().__init__(config, data)
        self.structure_policy = "sequence_fusion_with_user_features"
        self.target_fusion = build_diagnostic_fusion(
            method, self.projection_dim, self.feature_names, config
        )
        self.fusion_projection = projection(self.target_fusion.output_dim, self.projection_dim)
        predictor_dim = self.projection_dim * (1 + len(self.user_feature_names))
        self.dnn = MultiLayerPerceptron(
            predictor_dim, self.mlp_dims, self.dropout, batch_norm=self.batch_norm
        )
        self.output = MultiLayerPerceptron(
            self.mlp_dims[-1], [1], self.dropout, batch_norm=self.batch_norm, activation=None
        )

    def forward_batch(self, batch: Batch) -> ModelOutput:
        target, history = self.project_target(batch), self.project_history(batch)
        fused = self.target_fusion(target, history, batch.history_mask)
        values = [self.fusion_projection(fused.fused), self.project_user(batch)]
        logits = self.output(self.dnn(torch.cat(values, -1)))
        return ModelOutput(logits, auxiliary_losses=fused.auxiliary_losses)


class AdaptedSimilarityFusion(_SequenceMultimodalModel):
    """DMF/MAKE fusion substitutions that retain the similarity-tier branch."""

    def __init__(
        self, model_name: str, method: str, model_config: Mapping, data_config: Mapping
    ) -> None:
        from mmctr.models.common.similarity import SimilarityTiers
        from mmctr.models.mm_models.dmf import _DecoupledTargetAttention

        if model_name not in {"dmf", "make"}:
            raise ContractError("similarity fusion adapter only supports DMF and MAKE")
        super().__init__(model_config, data_config)
        self.study_model = model_name
        self.structure_policy = "adapted_preserve_similarity_tiers"
        self.sequence_fusion = method in SEQUENCE_FUSIONS
        self.non_id = tuple(n for n in self.feature_names if n != "id")
        names = (
            self.non_id if model_name == "dmf" and not self.sequence_fusion else self.feature_names
        )
        self.study_fusion = build_diagnostic_fusion(
            method, self.projection_dim, names, model_config
        )
        fusion_dim = self.study_fusion.output_dim
        tier_count = int(model_config.get("tier_num", 10))
        self.tiers = SimilarityTiers(tier_count, interpolate=model_name == "dmf")
        user_dim = self.projection_dim * len(self.user_feature_names)
        if model_name == "dmf":
            self.alpha = float(model_config.get("alpha", 0.5))
            if not 0 <= self.alpha <= 1:
                raise ContractError("DMF alpha must be in [0,1]")
            self.center_mlp = MultiLayerPerceptron(
                tier_count, self.mlp_dims, self.dropout, batch_norm=self.batch_norm
            )
            if self.sequence_fusion:
                self.interest_projection = (
                    torch.nn.Linear(fusion_dim, self.mlp_dims[-1])
                    if fusion_dim != self.mlp_dims[-1]
                    else torch.nn.Identity()
                )
            else:
                attention_dim = int(model_config.get("attention_dim", 128))
                self.attention = _DecoupledTargetAttention(
                    self.projection_dim,
                    attention_dim,
                    int(model_config.get("num_buckets", 35)),
                    self.dropout,
                    interpolate=True,
                )
                self.enhanced_mlp = MultiLayerPerceptron(
                    attention_dim, self.mlp_dims, self.dropout, batch_norm=self.batch_norm
                )
            self.target_id_to_head = bool(model_config.get("target_id_to_head", True))
            predictor_dim = (
                user_dim + self.mlp_dims[-1] + self.projection_dim * int(self.target_id_to_head)
            )
        else:
            self.interest_projection = projection(fusion_dim, self.projection_dim)
            predictor_dim = (
                user_dim + self.projection_dim * (1 + len(self.feature_names)) + tier_count
            )
        self.dnn = MultiLayerPerceptron(
            predictor_dim, self.mlp_dims, self.dropout, batch_norm=self.batch_norm
        )
        self.output = MultiLayerPerceptron(
            self.mlp_dims[-1], [1], self.dropout, batch_norm=self.batch_norm, activation=None
        )

    @staticmethod
    def _similarity(target, history, names):
        return torch.nn.functional.cosine_similarity(
            torch.cat([target[n] for n in names], -1).unsqueeze(1),
            torch.cat([history[n] for n in names], -1),
            dim=-1,
        )

    def forward_batch(self, batch: Batch) -> ModelOutput:
        target, history = self.project_target(batch), self.project_history(batch)
        user = self.project_user(batch)
        losses = {}
        if self.sequence_fusion:
            fused = self.study_fusion(target, history, batch.history_mask)
            interest = self.interest_projection(fused.fused)
            losses.update(fused.auxiliary_losses)
            names = self.non_id if self.study_model == "dmf" else self.feature_names
            similarities = self._similarity(target, history, names)
        else:
            names = self.non_id
            fused = self.study_fusion({n: target[n] for n in names})
            target_fused = fused.fused
            losses.update(fused.auxiliary_losses)
            history_fused = torch.stack(
                [
                    self.study_fusion({n: history[n][:, i] for n in names}).fused
                    for i in range(batch.history_mask.shape[1])
                ],
                1,
            )
            similarities = torch.nn.functional.cosine_similarity(
                target_fused.unsqueeze(1), history_fused, dim=-1
            )
            interest = self.enhanced_mlp(
                self.attention(target["id"], history["id"], similarities, batch.history_mask)
            )
        tiers = self.tiers(similarities, batch.history_mask)
        if self.study_model == "dmf":
            interest = self.alpha * interest + (1 - self.alpha) * self.center_mlp(tiers)
            values = [user, interest]
            if self.target_id_to_head:
                values.append(target["id"])
        else:
            values = [user, interest, *(target[n] for n in self.feature_names), tiers]
        return ModelOutput(
            self.output(self.dnn(torch.cat(values, -1))),
            auxiliary_losses=losses,
            representations={"similarity_tiers": tiers},
        )


class AdaptedAttentionFusion(_SequenceMultimodalModel):
    """Preserve NAML dot-product attention or EM3 content/ID contrastive learning."""

    def __init__(
        self, model_name: str, method: str, model_config: Mapping, data_config: Mapping
    ) -> None:
        if model_name not in {"naml", "em3"}:
            raise ContractError("attention fusion adapter only supports NAML and EM3")
        super().__init__(model_config, data_config)
        self.study_model = model_name
        self.structure_policy = "adapted_preserve_attention_or_cic"
        self.study_fusion = build_diagnostic_fusion(
            method, self.projection_dim, self.feature_names, model_config
        )
        width = self.study_fusion.output_dim
        user_width = self.projection_dim * len(self.user_feature_names)
        self.fusion_projection = (
            torch.nn.Linear(width, self.projection_dim)
            if width != self.projection_dim
            else torch.nn.Identity()
        )
        if model_name == "naml":
            self.user_linear = torch.nn.Linear(user_width, self.projection_dim)
        else:
            self.cic_temperature = float(model_config.get("cic_tau", 0.1))
            self.cic_weight = float(model_config.get("cic_weight", 0.1))
            if self.cic_temperature <= 0 or self.cic_weight < 0:
                raise ContractError("invalid EM3 contrastive configuration")
            self.content_fusion = build_diagnostic_fusion(
                "maf", self.projection_dim, self.feature_names, model_config
            )
            self.content_map = MultiLayerPerceptron(
                self.projection_dim, [self.projection_dim], self.dropout, batch_norm=self.batch_norm
            )
            self.dnn = MultiLayerPerceptron(
                user_width + 2 * self.projection_dim,
                self.mlp_dims,
                self.dropout,
                batch_norm=self.batch_norm,
            )
            self.output = MultiLayerPerceptron(
                self.mlp_dims[-1], [1], self.dropout, batch_norm=self.batch_norm, activation=None
            )

    def forward_batch(self, batch: Batch) -> ModelOutput:
        from mmctr.models.mm_models.em3 import EM3

        target, history = self.project_target(batch), self.project_history(batch)
        user = self.project_user(batch)
        fused = self.study_fusion(target, history, batch.history_mask)
        interest = self.fusion_projection(fused.fused)
        losses = dict(fused.auxiliary_losses)
        target_vector = (
            target["id"] if self.study_model == "naml" else self.content_fusion(target).fused
        )
        if self.study_model == "naml":
            logits = (target_vector * (self.user_linear(user) + interest)).sum(-1)
        else:
            content = self.content_map(target_vector)
            losses["em3_content_item_contrastive"] = self.cic_weight * EM3._content_item_loss(
                self, content, target["id"]
            )
            logits = self.output(self.dnn(torch.cat([user, interest, content], -1)))
        return ModelOutput(logits, auxiliary_losses=losses)


def build_fusion_study_model(
    model_name, method, model_config, data_config, quantization_artifact_dir=None
):
    """Build the fusion adaptation for the selected model and operator."""
    from .sequence_adapters import AdaptedM3Fusion, AdaptedMixerFusion
    from .trainer import NATIVE_SITES, replace_local_fusion
    from .operators import LOCAL_FUSIONS

    if model_name in NATIVE_SITES and method in LOCAL_FUSIONS:
        from mmctr.models import create_model

        model = create_model(model_name, model_config, data_config)
        return replace_local_fusion(model, model_name, method, model_config)

    if model_name in {"qarm", "psrq"}:
        from mmctr.models.common.registry import create_model_from_artifacts
        from .quantized_adapters import AdaptedQuantizedFusion

        if quantization_artifact_dir is None:
            raise ContractError("quantized fusion requires frozen dataset quantizer artifacts")
        backbone = create_model_from_artifacts(
            model_name, model_config, data_config, quantization_artifact_dir
        )
        return AdaptedQuantizedFusion(backbone, method, model_config)
    if model_name in {"lmf", "mtfn"} and method in SEQUENCE_FUSIONS:
        return AdaptedTensorFusion(model_name, method, model_config, data_config)
    if model_name in {"dnn_mm", "dnn_mm_seq"} and method in SEQUENCE_FUSIONS:
        return AdaptedDNNFusion(method, model_config, data_config)
    if model_name in {"dmf", "make"}:
        return AdaptedSimilarityFusion(model_name, method, model_config, data_config)
    if model_name in {"naml", "em3"}:
        return AdaptedAttentionFusion(model_name, method, model_config, data_config)
    if model_name in {"mb", "pamd"}:
        from .pooled_adapters import AdaptedMBFusion, AdaptedPAMDFusion

        cls = AdaptedMBFusion if model_name == "mb" else AdaptedPAMDFusion
        return cls(method, model_config, data_config)
    if model_name in {"marn", "diff_msin"}:
        from .expert_adapters import AdaptedMARNFusion, AdaptedDiffFusion

        cls = AdaptedMARNFusion if model_name == "marn" else AdaptedDiffFusion
        return cls(method, model_config, data_config)
    if model_name == "mmmlp":
        return AdaptedMixerFusion(method, model_config, data_config)
    if model_name == "m3srec":
        return AdaptedM3Fusion(method, model_config, data_config)
    raise ContractError("unsupported fusion adaptation for " + model_name)
