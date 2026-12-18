"""Multimodal tensor fusion network recommendation model."""

from typing import Mapping

from mmctr.core import Batch, ModelOutput
from mmctr.models.common.components import MTFNFusion
from mmctr.models.common.multimodal import _PooledMultimodalModel


class MTFN(_PooledMultimodalModel):
    """Fuse target and history modalities through factorized tensor interactions."""

    def __init__(self, model_config: Mapping, data_config: Mapping) -> None:
        super().__init__(model_config, data_config)
        rank = int(model_config.get("rank", 20))
        self.target_fusion = MTFNFusion(self.feature_names, self.projection_dim, rank)
        self.history_fusion = MTFNFusion(self.history_feature_names, self.projection_dim, rank)
        self.dnn, self.out_put = self.make_predictor(self.projection_dim * 2)

    def forward_batch(self, batch: Batch) -> ModelOutput:
        """Score factorized target fusion and the pooled fused history."""

        target = self.target_fusion(self.project_target(batch)).fused
        history_tokens = self.history_fusion(self.project_history(batch)).fused
        history = self.masked_pool(history_tokens, batch.history_mask)
        features = self.prediction_features(batch, target, history)
        return ModelOutput(self.out_put(self.dnn(features)))


__all__ = ["MTFN"]
