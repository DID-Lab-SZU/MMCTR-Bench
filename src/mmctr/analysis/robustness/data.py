"""Independent per-instance modality masking on train, validation and test."""

import math
from dataclasses import replace
from typing import Iterator, Optional, Sequence

import numpy as np
import torch

from mmctr.core import Batch, ContractError


class MissingModalityLoader:
    """Apply per-row content masks; training varies by epoch and evaluation uses fixed streams."""

    def __init__(
        self,
        source,
        probability: float,
        mask_seed: int = 2025,
        modalities: Optional[Sequence[str]] = None,
    ) -> None:
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ContractError("mask probability must be in [0, 1]")
        if not 0 <= mask_seed < 2**32:
            raise ContractError("mask seed must be in [0, 2**32)")
        if modalities is not None and (
            not modalities or "id" in modalities or len(set(modalities)) != len(modalities)
        ):
            raise ContractError("mask modalities must be unique non-ID feature names")
        self.source, self.probability, self.mask_seed = source, probability, mask_seed
        self.modalities = tuple(modalities) if modalities is not None else None
        self.epoch = -1

    def iter_batches(self, split: str) -> Iterator[Batch]:
        """Yield batches with sampled per-row content masks for the requested split."""

        split = "val" if split == "validation" else split
        if split not in ("train", "val", "test"):
            raise ContractError("unknown masking split")
        if split == "train":
            self.epoch += 1
        epoch = self.epoch if split == "train" else 0
        streams = {}
        for batch in self.source.iter_batches(split):
            available = (set(batch.item_features) | set(batch.history_features)) - {"id"}
            names = self.modalities or tuple(sorted(available))
            if set(names) - available:
                raise ContractError("requested masking modality is absent from the dataset")
            if self.probability == 0:
                yield batch
                continue
            masks = {}
            for name in names:
                if name not in streams:
                    import hashlib

                    # Derive one random stream from the seed, split, epoch and modality name.
                    key = "{}:{}:{}:{}".format(self.mask_seed, split, epoch, name)
                    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "little")
                    streams[name] = np.random.RandomState(seed)
                masks[name] = torch.as_tensor(
                    streams[name].random_sample(batch.batch_size) < self.probability,
                    device=batch.labels.device,
                )

            def masked(features):
                result = dict(features)
                for name in set(features) & set(masks):
                    result[name] = features[name].masked_fill(
                        masks[name].reshape((-1,) + (1,) * (features[name].ndim - 1)), 0
                    )
                return result

            yield replace(
                batch,
                user_features=masked(batch.user_features),
                context_features=masked(batch.context_features),
                item_features=masked(batch.item_features),
                history_features=masked(batch.history_features),
                metadata={
                    **batch.metadata,
                    "mask_protocol": "independent-instance-v1",
                    "mask_probability": self.probability,
                    "mask_seed": self.mask_seed,
                },
            )
