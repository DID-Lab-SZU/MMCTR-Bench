"""Shared similarity aggregation helpers for sequence models."""

from typing import Tuple

import torch

from mmctr.core import ContractError


def interpolation_bins(
    scores: torch.Tensor, count: int, minimum: float, maximum: float
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return adjacent bin indices and the weight of the upper bin."""
    position = (scores.clamp(minimum, maximum) - minimum) * ((count - 1) / (maximum - minimum))
    lower = position.long().clamp(0, max(0, count - 2))
    upper = (lower + 1).clamp_max(count - 1)
    return lower, upper, position - lower


class SimilarityTiers(torch.nn.Module):
    def __init__(
        self,
        tier_count: int,
        minimum: float = -1.0,
        maximum: float = 1.0,
        *,
        interpolate: bool = False,
    ) -> None:
        super().__init__()
        if tier_count <= 0 or minimum >= maximum:
            raise ContractError("similarity tiers require a positive count and valid range")
        self.tier_count = int(tier_count)
        self.minimum, self.maximum = minimum, maximum
        self.interpolate = interpolate
        self.register_buffer(
            "boundaries", torch.linspace(minimum, maximum, steps=self.tier_count + 1)
        )

    def forward(self, scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Count valid history scores in each similarity bin, returning [B, tier_count]."""

        counts = scores.new_zeros((scores.shape[0], self.tier_count))
        if self.interpolate:
            low, high, weight = interpolation_bins(
                scores, self.tier_count, self.minimum, self.maximum
            )
            counts.scatter_add_(1, low, (1 - weight) * mask)
            counts.scatter_add_(1, high, weight * mask)
            return counts
        indices = torch.bucketize(scores, self.boundaries, right=False)
        indices = torch.clamp(indices - 1, 0, self.tier_count - 1)
        counts.scatter_add_(1, indices, mask.to(dtype=scores.dtype))
        return counts


__all__ = ["SimilarityTiers", "interpolation_bins"]
