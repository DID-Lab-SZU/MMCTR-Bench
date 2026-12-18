from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from mmctr.analysis.alignment.features import alignment_features
from mmctr.analysis.alignment.run import attach as attach_alignment
from mmctr.analysis.fusion.adapters import build_fusion_study_model
from mmctr.models import create_model
from mmctr.models.common.components import LowRankFusion, MTFNFusion
from mmctr.models.common.similarity import SimilarityTiers
from tests.unit.test_diagnostic_protocols import batch


@pytest.fixture
def inputs():
    torch.manual_seed(73)
    sample = batch()
    mask = sample.history_mask.clone()
    mask[0] = False
    mask[1:4, :3] = False
    sample = replace(
        sample,
        history_mask=mask,
        item_features={
            "id": sample.item_features["id"],
            "text": torch.randn(16, 4),
            "image": torch.randn(16, 4),
        },
        history_features={
            "id": torch.randint(33, 64, mask.shape),
            "text": torch.randn(16, 5, 4),
            "image": torch.randn(16, 5, 4),
        },
    )
    config = dict(
        latent_dim=8,
        projection_dim=8,
        mlp_dims=[16, 8],
        dropout=0.0,
        attention_dim=8,
        simcen_hidden_units=[24],
        dmf_mlp_dims=[16, 8],
        rank=2,
        fusion_dim=8,
        T=2,
    )
    data = dict(
        id_feature_num=64,
        use_mm_features=["id", "image", "text"],
        mm_dims={"text": 4, "image": 4},
        user_features=["id"],
    )
    return config, data, sample


@pytest.mark.parametrize("method", ["maf", "lmf", "mtfn", "src", "fq-former", "simcen"])
def test_dmf_click_loss_trains_fusion_without_auxiliary_losses(inputs, method):
    config, data, sample = inputs
    model = build_fusion_study_model("dmf", method, config, data)
    output = model(sample)
    F.binary_cross_entropy_with_logits(output.logits, sample.labels).backward()
    grads = [p.grad for p in model.study_fusion.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)


@pytest.mark.parametrize("method", ["dta", "dmf"])
def test_sequence_fusion_keeps_tensor_models_distinct(inputs, method):
    config, data, sample = inputs
    logits = []
    for name, fusion_type in (("lmf", LowRankFusion), ("mtfn", MTFNFusion)):
        torch.manual_seed(2025)
        model = build_fusion_study_model(name, method, config, data)
        assert isinstance(model.target_fusion, fusion_type)
        output = model(sample)
        F.binary_cross_entropy_with_logits(output.logits, sample.labels).backward()
        logits.append(output.logits)
        for module in (model.target_fusion, model.history_fusion):
            assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
    assert not torch.allclose(*logits)


@pytest.mark.parametrize("alpha", [0.0, 1.0])
def test_dmf_each_interest_branch_trains_content_fusion(inputs, alpha):
    config, data, sample = inputs
    model = build_fusion_study_model("dmf", "maf", {**config, "alpha": alpha}, data)
    F.binary_cross_entropy_with_logits(model(sample).logits, sample.labels).backward()
    assert any(p.grad.abs().sum() > 0 for p in model.study_fusion.parameters())


@pytest.mark.parametrize("name", ["lmf", "mtfn", "mb", "pamd"])
@pytest.mark.parametrize("method", ["dta", "dmf"])
def test_sequence_fusion_preserves_user_context(inputs, name, method):
    config, data, sample = inputs
    data.update(user_features=["id", "text"], user_features_dim={"text": 10})
    context = torch.randn(sample.batch_size, 10, requires_grad=True)
    sample = replace(sample, context_features={"text": context})
    model = build_fusion_study_model(name, method, config, data).eval()
    F.binary_cross_entropy_with_logits(model(sample).logits, sample.labels).backward()
    assert context.grad is not None and context.grad.abs().sum() > 0


def test_similarity_tiers_distribute_valid_scores_only():
    scores = torch.tensor([[-1.0, -0.25, 1.0, 0.6]], requires_grad=True)
    mask = torch.tensor([[True, True, True, False]])
    hard = SimilarityTiers(3)(scores, mask)
    torch.testing.assert_close(hard, torch.tensor([[1.0, 1.0, 1.0]]))
    soft = SimilarityTiers(3, interpolate=True)(scores, mask)
    torch.testing.assert_close(soft, torch.tensor([[1.25, 0.75, 1.0]]))
    soft[0, 1].backward()
    assert scores.grad[0, 1] == 1
    assert scores.grad[0, 3] == 0


def test_dmf_adversarial_loss_updates_ctr_predictions(inputs):
    config, data, sample = inputs
    backbone = create_model("dmf", config, data)
    trainer = SimpleNamespace(
        model=backbone,
        dataset_name="fixture",
        data_config={"fixture": data},
        engine=SimpleNamespace(
            model=backbone, optimizer=torch.optim.Adam(backbone.parameters()), alternating_phases=()
        ),
    )
    attach_alignment(trainer, {"method": "adv", "weight": 0.1})
    model = trainer.model
    model.eval()
    before = model(sample).logits.detach()
    model.train()
    model(sample).auxiliary_losses["diagnostic_alignment"].backward()
    assert all(p.grad is None for p in model.alignment.parameters())
    assert all(p.grad.abs().sum() > 0 for p in model.extract.parameters())
    assert backbone.projectors["id"].weight.grad.abs().sum() > 0
    assert backbone.embedding.embedding.grad[sample.item_features["id"]].abs().sum() > 0
    trainer.engine.optimizer.step()
    model.eval()
    assert not torch.allclose(before, model(sample).logits)


@pytest.mark.parametrize("name", ["lmf", "mtfn", "mb", "pamd", "simcen", "dnn_mm", "dmf"])
def test_alignment_anchor_depends_only_on_candidate_id(inputs, name):
    config, data, sample = inputs
    model = create_model(name, config, data).eval()
    anchor = alignment_features(model, sample)["id"]
    users = replace(sample, user_features={"id": sample.user_features["id"].flip(0)})
    items = replace(
        sample, item_features={**sample.item_features, "id": sample.item_features["id"].flip(0)}
    )
    torch.testing.assert_close(alignment_features(model, users)["id"], anchor)
    assert not torch.allclose(anchor, anchor.flip(0))
    torch.testing.assert_close(alignment_features(model, items)["id"], anchor.flip(0))


@pytest.mark.parametrize("name", ["simcen", "mb"])
def test_native_multimodal_parameters_receive_gradients(inputs, name):
    config, data, batch = inputs
    model = create_model(name, {**config, "hidden_unit": [24, 12]}, data)
    output = model(batch)
    loss = F.binary_cross_entropy_with_logits(output.logits, batch.labels)
    (loss + sum(output.auxiliary_losses.values())).backward()
    assert not [k for k, p in model.named_parameters() if p.requires_grad and p.grad is None]


def test_marn_specific_loss_trains_private_features(inputs):
    config, data, batch = inputs
    model = create_model("marn", config, data)
    model(batch).auxiliary_losses["marn_specific_classifier"].backward()
    for layer in model.split.specific.values():
        assert layer.weight.grad.abs().sum() > 0
    assert model.split.invariant.weight.grad is None


def test_mb_id_only_history_fallback(inputs):
    config, data, batch = inputs
    model = create_model("mb", config, {**data, "use_mm_seq_features": ["id"]})
    model(batch).logits.sum().backward()
    assert model.history_projectors["id"].weight.grad is not None


def test_attention_pooling_loads_legacy_bias():
    from mmctr.models.common.components import AttentionPooling

    pooling = AttentionPooling(4)
    state = pooling.state_dict()
    state["bias"] = torch.randn(4)
    expected = state["projection.bias"] + state["bias"]
    pooling.load_state_dict(state)
    torch.testing.assert_close(pooling.projection.bias, expected)
    assert "bias" not in pooling.state_dict()


@pytest.mark.parametrize("name", ["mb", "simcen"])
def test_native_models_load_old_weights_with_unused_parameters(inputs, name):
    config, data, sample = inputs
    model = create_model(name, config, data).eval()
    old = model.state_dict()
    if name == "simcen":
        old["experts.layers.0.noise"] = torch.zeros(320)
        old["experts.layers.0.residual_projection.weight"] = torch.zeros(160, 48)
    else:
        for key, width in [("target_projectors", 16), ("history_projectors", 8)]:
            old[key + ".id.weight"] = torch.randn(8, width)
            old[key + ".id.bias"] = torch.randn(8)
    restored = create_model(name, config, data).eval()
    restored.load_state_dict(old)
    torch.testing.assert_close(restored(sample).logits, model(sample).logits)
