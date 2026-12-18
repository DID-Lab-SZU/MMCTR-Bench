"""Pretraining objectives for the benchmark's fixed multimodal features."""

from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from mmctr.core import Batch
from mmctr.models.common.components import feature_presence
from mmctr.models.common.layers import MultiLayerPerceptron
from mmctr.models.common.sequence_utils import last_valid_token
from mmctr.models.mm_models.make import MAKE
from mmctr.models.mm_models.m3srec import M3SRec


def _contrast(
    query: Tensor, target: Tensor, ids: Tensor, valid: Tensor, temperature: float
) -> Optional[Tensor]:
    """InfoNCE with one candidate per distinct item, including repeated positives."""
    ids = ids[valid]
    unique, inverse, counts = torch.unique(ids, return_inverse=True, return_counts=True)
    if unique.numel() < 2:
        return None
    keys = target.new_zeros(len(unique), target.size(-1))
    keys.index_add_(0, inverse, target[valid])
    keys = F.normalize(keys / counts[:, None], dim=-1)
    scores = F.normalize(query[valid], dim=-1) @ keys.T
    return F.cross_entropy(scores / temperature, inverse)


def make_semantic_loss(model: MAKE, batch: Batch, temperature: float) -> Optional[Tensor]:
    """Use the last observed item as a query proxy for a clicked target in each modality."""
    losses = []
    ids = batch.item_features["id"].flatten()
    for name in model.feature_names:
        if name == "id":
            continue
        target = batch.item_features[name]
        history = batch.history_features[name]
        usable = batch.history_mask & feature_presence(history)
        valid = usable.any(1) & feature_presence(target) & batch.labels.eq(1)
        project = model.projectors[name]
        loss = _contrast(
            project(last_valid_token(history, usable)), project(target), ids, valid, temperature
        )
        if loss is not None:
            losses.append(loss)
    return torch.stack(losses).mean() if losses else None


class MAKEBehavior(nn.Module):
    """Train MAKE's content projections and DIN with a temporary click prediction head."""

    def __init__(self, model: MAKE):
        super().__init__()
        self.model = model
        self.head = nn.Sequential(
            MultiLayerPerceptron(model.modal_fusion.output_dim, model.mlp_dims, model.dropout),
            nn.Linear(model.mlp_dims[-1], 1),
        )

    def forward(self, batch: Batch) -> Optional[Tensor]:
        model = self.model
        # Reserve the downstream ID channels without learning an ID shortcut.
        target = model.project_target(batch)
        history = model.project_history(batch)
        target["id"] = torch.zeros_like(target["id"])
        history["id"] = torch.zeros_like(history["id"])
        names = [name for name in model.feature_names if name != "id"]
        mask = batch.history_mask & torch.stack(
            [feature_presence(batch.history_features[name]) for name in names]
        ).any(0)
        valid = mask.any(1) & torch.stack(
            [feature_presence(batch.item_features[name]) for name in names]
        ).any(0)
        if not valid.any():
            return None
        pooled = model.attention(
            model.modal_fusion(history).fused,
            mask & valid[:, None],
            model.modal_fusion(target).fused,
        )
        return F.binary_cross_entropy_with_logits(
            self.head(pooled[valid]).flatten(), batch.labels[valid]
        )


def m3srec_loss(model: M3SRec, batch: Batch, temperature: float) -> Optional[Tensor]:
    """Predict clicked items and recover the last history item's modalities from its prefix."""
    history = model.project_history(batch)
    mask = batch.history_mask
    if not mask.any():
        return None

    losses = []
    target = model.project_target(batch)
    target_vector = model.target_fusion(torch.stack([target[n] for n in model.modal_names], dim=1))
    clicked = mask.any(1) & batch.labels.eq(1)
    loss = _contrast(
        model._encode_history(history, mask),
        target_vector,
        batch.item_features["id"].flatten(),
        clicked,
        temperature,
    )
    if loss is not None:
        losses.append(loss)

    # Hide the same position in every modality before bidirectional attention.
    last = mask & mask.flip(1).long().cumsum(1).flip(1).eq(1)
    prefix = mask & ~last
    if prefix.any():
        context = model._encode_history(history, prefix)
        ids = batch.history_features["id"].masked_fill(~last, 0).sum(1)
        modalities = []
        for name in model.modal_names:
            valid = prefix.any(1)
            if name != "id":
                valid = valid & (last & feature_presence(batch.history_features[name])).any(1)
            key = last_valid_token(history[name], mask)
            loss = _contrast(context, key, ids, valid, temperature)
            if loss is not None:
                modalities.append(loss)
        if modalities:
            losses.append(torch.stack(modalities).mean())
    return torch.stack(losses).mean() if losses else None
