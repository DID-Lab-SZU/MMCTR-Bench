"""Shared projection and fusion support for pooled multimodal models."""

from typing import Dict, Mapping, Sequence, Tuple

import torch

from mmctr.core import Batch, ContractError
from mmctr.models.common.base import BaseSeqModel, HistoryCapability
from mmctr.models.common.layers import FeatureEmbedding, MultiLayerPerceptron
from mmctr.models.common.components import (
    ModalityFusion,
    NamedFeatureProjector,
    create_fusion,
    feature_presence,
)


def _build_fusion(
    method: str,
    features: Sequence[str],
    dimension: int,
    rank: int = 5,
    output_dim: int = 16,
) -> ModalityFusion:
    method = str(method).lower()
    if not features:
        raise ContractError("multimodal fusion requires at least one feature")
    if method in {"cat", "add", "mean", "maf"}:
        return create_fusion(method, features, dimension)
    if method == "lmf":
        return create_fusion(method, features, dimension, rank, output_dim)
    if method == "mtfn":
        return create_fusion(method, features, dimension, rank)
    raise ContractError(
        "simple canonical models support cat/add/mean/maf/lmf/mtfn fusion; got {!r}".format(method)
    )


class _PooledMultimodalModel(BaseSeqModel):
    def __init__(
        self, model_config: Mapping, data_config: Mapping, *, project_ids: bool = True
    ) -> None:
        super().__init__(HistoryCapability.POOLED_HISTORY)
        self.extra_id_fields = int(data_config.get("extra_id_fields", 0))
        self.id_field_widths = tuple(data_config.get("id_field_widths", ()))
        if len(self.id_field_widths) != self.extra_id_fields:
            raise ContractError("additional ID widths/count mismatch")
        self.latent_dim = int(model_config.get("latent_dim", 128))
        self.projection_dim = int(model_config.get("projection_dim", 128))
        self.mlp_dims = tuple(
            int(value) for value in model_config.get("mlp_dims", [1024, 512, 256])
        )
        self.dropout = float(model_config.get("dropout", 0.5))
        self.batch_norm = bool(model_config.get("batch_norm", False))
        self.feature_names = tuple(data_config.get("use_mm_features", ("id",)))
        self.history_feature_names = tuple(
            data_config.get("use_mm_seq_features", self.feature_names)
        )
        if "id" not in self.feature_names or "id" not in self.history_feature_names:
            raise ContractError("simple multimodal models require target and history ID features")
        target_dimensions = dict(data_config.get("mm_dims", {}))
        history_dimensions = dict(data_config.get("mm_seq_dims", target_dimensions))
        target_dimensions["id"] = self.latent_dim * (2 + self.extra_id_fields)
        history_dimensions["id"] = self.latent_dim
        target_names = tuple(n for n in self.feature_names if project_ids or n != "id")
        history_names = tuple(n for n in self.history_feature_names if project_ids or n != "id")
        self.target_projectors = (
            self._make_projectors(target_names, target_dimensions)
            if target_names
            else torch.nn.ModuleDict()
        )
        self.history_projectors = self._make_projectors(
            history_names or ("id",), history_dimensions
        )
        self.embedding = FeatureEmbedding(int(data_config["id_feature_num"]) + 1, self.latent_dim)
        context_names = tuple(name for name in data_config.get("user_features", ()) if name != "id")
        self.context_dim = len(context_names) * self.projection_dim
        self.context_projectors = (
            self._make_projectors(context_names, data_config.get("user_features_dim", {}))
            if context_names
            else None
        )

    def _make_projectors(
        self, names: Sequence[str], dimensions: Mapping[str, int]
    ) -> NamedFeatureProjector:
        missing = [name for name in names if name not in dimensions]
        if missing:
            raise ContractError("missing feature dimensions: {}".format(missing))
        return NamedFeatureProjector(
            {name: int(dimensions[name]) for name in names},
            self.projection_dim,
        )

    @staticmethod
    def _target_feature(batch: Batch, name: str) -> torch.Tensor:
        if name in batch.item_features:
            return batch.item_features[name]
        if name in batch.context_features:
            return batch.context_features[name]
        raise ContractError("target/context feature {!r} is missing".format(name))

    def project_target(self, batch: Batch) -> Dict[str, torch.Tensor]:
        """Project user/item ID fields and named target modalities to [B, D]."""

        if not self.target_projectors:
            return {}
        encoded = {}
        if "id" in self.target_projectors:
            try:
                target_embedding = torch.cat(
                    [
                        self.embed_user_fields(batch),
                        self.embedding(batch.item_features["id"]).flatten(start_dim=1),
                    ],
                    dim=1,
                )
            except KeyError as error:
                raise ContractError("pooled multimodal models require user/item IDs") from error
            encoded["id"] = target_embedding
        presence = {}
        for name in self.feature_names:
            if name == "id":
                continue
            values = self._target_feature(batch, name)
            encoded[name] = values
            presence[name] = feature_presence(values)
        return self.target_projectors(encoded, presence)

    def project_history(self, batch: Batch) -> Dict[str, torch.Tensor]:
        """Project each history modality to [B, L, D] and mask missing or padded values."""

        encoded: Dict[str, torch.Tensor] = {}
        presence: Dict[str, torch.Tensor] = {}
        for name in self.history_projectors.feature_names:
            try:
                values = batch.history_features[name]
            except KeyError as error:
                raise ContractError("history feature {!r} is missing".format(name)) from error
            if name == "id":
                values = self.embedding(values)
                presence[name] = batch.history_mask
            else:
                presence[name] = feature_presence(values) & batch.history_mask
            encoded[name] = values
        return self.history_projectors(encoded, presence)

    def prediction_features(self, batch: Batch, *features: torch.Tensor) -> torch.Tensor:
        """Append configured user context to the fused prediction features."""
        if self.context_projectors is not None:
            values = {}
            for name in self.context_projectors.feature_names:
                if name in batch.user_features:
                    values[name] = batch.user_features[name]
                elif name in batch.context_features:
                    values[name] = batch.context_features[name]
                else:
                    raise ContractError("user/context feature {!r} is missing".format(name))
            presence = {name: feature_presence(value) for name, value in values.items()}
            context = self.context_projectors(values, presence)
            features = (*features, *context.values())
        return torch.cat(features, dim=-1) if len(features) > 1 else features[0]

    def make_predictor(self, input_dim: int) -> Tuple[torch.nn.Module, torch.nn.Module]:
        hidden = MultiLayerPerceptron(
            input_dim + self.context_dim,
            self.mlp_dims,
            self.dropout,
            batch_norm=self.batch_norm,
            activation="relu",
        )
        output = MultiLayerPerceptron(
            self.mlp_dims[-1],
            [1],
            self.dropout,
            batch_norm=self.batch_norm,
            activation=None,
        )
        return hidden, output


__all__ = ["_PooledMultimodalModel", "_build_fusion"]
