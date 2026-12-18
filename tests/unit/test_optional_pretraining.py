from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from mmctr.core import Batch
from mmctr.models import create_model
from mmctr.pretraining import load_pretrained, pretrain
from mmctr.pretraining.objectives import m3srec_loss, make_semantic_loss


def _model(name):
    return create_model(
        name,
        {"latent_dim": 8, "projection_dim": 8, "dropout": 0.0, "mlp_dims": [8]},
        {
            "id_feature_num": 16,
            "seq_len": 3,
            "use_mm_features": ["id", "text"],
            "mm_dims": {"text": 4},
        },
    )


@pytest.fixture
def batch():
    torch.manual_seed(7)
    ids = torch.tensor([[0, 4, 5], [6, 7, 0], [5, 6, 8], [0, 0, 0]])
    return Batch(
        user_features={"id": torch.arange(1, 5).unsqueeze(1)},
        item_features={"id": torch.tensor([[8], [9], [10], [11]]), "text": torch.randn(4, 4)},
        history_features={"id": ids, "text": torch.randn(4, 3, 4)},
        history_mask=ids.ne(0),
        labels=torch.tensor([1.0, 1.0, 0.0, 1.0]),
    )


@pytest.mark.parametrize("name", ["make", "m3srec"])
def test_train_only_and_explicit_encoder_transfer(batch, name, tmp_path):
    splits = []

    def batches(split):
        splits.append(split)
        yield batch

    loader = SimpleNamespace(
        manifest=SimpleNamespace(name="sample", fingerprint="a"), iter_batches=batches
    )
    path = tmp_path / "encoder.pt"
    model = _model(name)
    before = model.projectors["text"].weight.detach().clone()
    embedding = model.embedding.embedding.detach().clone()
    pretrain(model, loader, path, epochs=1)
    assert splits == ["train"] * (2 if name == "make" else 1)
    assert not torch.equal(before, model.projectors["text"].weight)
    if name == "make":
        assert torch.equal(embedding, model.embedding.embedding)
        assert model.attention.network[0].weight.grad is not None
    else:
        assert model.cross_experts[0].router.weight.grad is not None
    fresh = _model(name)
    head = fresh.dnn.layers[0].weight.detach().clone()
    assert not torch.equal(fresh.projectors["text"].weight, model.projectors["text"].weight)
    load_pretrained(fresh, loader, path)
    assert torch.equal(fresh.projectors["text"].weight, model.projectors["text"].weight)
    assert torch.equal(head, fresh.dnn.layers[0].weight)
    assert torch.isfinite(fresh(batch).logits).all()
    loader.manifest.fingerprint = "b"
    with pytest.raises(ValueError, match="do not match"):
        load_pretrained(fresh, loader, path)


def test_make_skips_missing_content_and_identical_candidates(batch):
    model = _model("make")
    assert make_semantic_loss(model, batch, 0.07) is not None
    for field in ("id", "text"):
        items = dict(batch.item_features)
        items[field] = (
            torch.ones_like(items[field]) if field == "id" else torch.zeros_like(items[field])
        )
        assert make_semantic_loss(model, replace(batch, item_features=items), 0.07) is None


def test_m3srec_prefix_excludes_last_item_and_ignores_negative_targets(batch):
    model = _model("m3srec")
    batch = replace(batch, labels=torch.zeros_like(batch.labels))
    masks = []
    handle = model.input_attention.register_forward_pre_hook(
        lambda module, args: masks.append(args[1])
    )
    loss = m3srec_loss(model, batch, 0.07)
    handle.remove()
    prefix = torch.tensor(
        [[False, True, False], [True, False, False], [True, True, False], [False] * 3]
    )
    assert torch.equal(masks[-1], ~prefix.repeat(1, 2))
    other = replace(
        batch, item_features={"id": batch.item_features["id"], "text": torch.randn(4, 4)}
    )
    assert loss is not None and torch.equal(loss, m3srec_loss(model, other, 0.07))
    empty = replace(batch, history_mask=torch.zeros_like(batch.history_mask))
    assert m3srec_loss(model, empty, 0.07) is None
