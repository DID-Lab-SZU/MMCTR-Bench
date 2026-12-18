"""Opt-in encoder pretraining for MAKE and M3SRec."""

import math
import os
import tempfile
from functools import partial
from itertools import islice
from pathlib import Path
from typing import Callable, Iterable, Optional, Union

import torch
from torch import Tensor, nn

from mmctr.core import Batch
from mmctr.data import DataLoaderProtocol
from mmctr.models.mm_models.make import MAKE
from mmctr.models.mm_models.m3srec import M3SRec

from .objectives import MAKEBehavior, make_semantic_loss, m3srec_loss

Model = Union[MAKE, M3SRec]


def _encoder(model: Model) -> nn.ModuleDict:
    """Select the modules shared with CTR, leaving the prediction head untouched."""
    if isinstance(model, MAKE):
        content = nn.ModuleDict({k: model.projectors[k] for k in model.feature_names if k != "id"})
        if not content:
            raise ValueError("MAKE requires at least one content modality")
        return nn.ModuleDict(
            dict(projectors=content, modal_fusion=model.modal_fusion, attention=model.attention)
        )
    if isinstance(model, M3SRec):
        names = (
            "embedding",
            "projectors",
            "position_embedding",
            "modality_embedding",
            "input_attention",
            "specific_experts",
            "cross_attention",
            "cross_experts",
            "history_fusion",
            "target_fusion",
        )
        return nn.ModuleDict({name: getattr(model, name) for name in names})
    raise TypeError("expected MAKE or M3SRec")


def _identity(model: Model, loader: DataLoaderProtocol) -> dict:
    return dict(
        model=type(model).__name__,
        dataset=loader.manifest.name,
        fingerprint=loader.manifest.fingerprint,
        modalities=list(model.modal_names if isinstance(model, M3SRec) else model.feature_names),
    )


def load_pretrained(model: Model, loader: DataLoaderProtocol, path: Path) -> None:
    """Load only compatible encoder weights before running the downstream trainer."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["identity"] != _identity(model, loader):
        raise ValueError("pretrained model, modalities or dataset do not match")
    _encoder(model).load_state_dict(payload["encoder"], strict=True)


def pretrain(
    model: Model,
    loader: DataLoaderProtocol,
    path: Path,
    *,
    epochs: int = 2,
    lr: float = 1e-4,
    temperature: float = 0.07,
    max_batches: Optional[int] = None,
) -> None:
    """Fit on train only, one epoch budget per stage, and save transferable weights."""
    if epochs < 1 or (max_batches is not None and max_batches < 1):
        raise ValueError("epochs and max_batches must be positive")
    if not all(math.isfinite(x) and x > 0 for x in (temperature, lr)):
        raise ValueError("temperature and lr must be finite and positive")
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    device = next(model.parameters()).device
    encoder = _encoder(model)
    model.train()

    def fit(
        stage: str,
        objective: Callable[[Batch], Optional[Tensor]],
        parameters: Iterable[nn.Parameter],
    ) -> None:
        optimizer = torch.optim.Adam(parameters, lr=lr)
        for epoch in range(epochs):
            total = 0.0
            updates = 0
            for batch in islice(loader.iter_batches("train"), max_batches):
                optimizer.zero_grad(set_to_none=True)
                loss = objective(batch.to(device))
                if loss is None:
                    continue
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite {stage} loss")
                loss.backward()
                optimizer.step()
                total += loss.item()
                updates += 1
            if not updates:
                raise ValueError(
                    f"{stage} found no usable train batches. Check histories and batch size."
                )
            print(f"{stage} epoch={epoch+1} updates={updates} loss={total/updates:.6f}", flush=True)

    if isinstance(model, MAKE):
        fit(
            "semantic",
            partial(make_semantic_loss, model, temperature=temperature),
            encoder["projectors"].parameters(),
        )
        behavior = MAKEBehavior(model).to(device)
        fit("behavior", behavior, behavior.parameters())
    else:
        fit("sequence", partial(m3srec_loss, model, temperature=temperature), encoder.parameters())

    weights = encoder.state_dict()
    if not all(torch.isfinite(v).all() for v in weights.values()):
        raise FloatingPointError("non-finite encoder weights")
    payload = dict(
        identity=_identity(model, loader),
        encoder=weights,
        epochs=epochs,
        # PyTorch 1.13's weights-only reader cannot decode pickled Python floats.
        lr=str(lr),
        temperature=str(temperature),
        max_batches=max_batches,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        torch.save(payload, tmp)
        tmp.flush()
        os.link(tmp.name, path)
