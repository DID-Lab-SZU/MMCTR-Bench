"""Scientific boundaries of the four independently runnable diagnostics."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from mmctr.analysis.robustness.data import MissingModalityLoader
from mmctr.analysis.cold_start.data import cold_selection
from tests.unit.test_diagnostic_protocols import Source


def test_few_shot_union_excludes_either_zero_endpoint():
    users = np.array([0, 1, 4, 5, 8, 1])
    items = np.array([2, 0, 5, 4, 9, 1])
    few = cold_selection(users, items, "union", "few")
    zero = cold_selection(users, items, "union", "zero")
    assert few.tolist() == [False, False, True, True, False, True]
    assert not np.any(few & zero)


def test_masks_are_independent_all_splits_deterministic_and_nonmutating():
    source = Source()
    loader = MissingModalityLoader(source, 0.5, 2025)
    for split in ("train", "val", "test"):
        result = next(loader.iter_batches(split))
        text = result.item_features["text"].eq(0).all(-1)
        image = result.item_features["image"].eq(0).all(-1)
        assert text.any() and (~text).any()
        assert not torch.equal(text, image)
        assert torch.equal(text, result.history_features["text"].eq(0).all(-1).all(-1))
        assert torch.equal(result.item_features["id"], source.batch.item_features["id"])
        assert torch.equal(result.history_mask, source.batch.history_mask)
        assert source.batch.item_features["text"].eq(1).all()
    a = next(loader.iter_batches("test"))
    b = next(loader.iter_batches("test"))
    assert torch.equal(a.item_features["text"], b.item_features["text"])
    assert not torch.equal(
        a.item_features["text"], next(loader.iter_batches("val")).item_features["text"]
    )
    a = next(loader.iter_batches("train"))
    b = next(loader.iter_batches("train"))
    assert not torch.equal(a.item_features["text"], b.item_features["text"])


def test_masks_do_not_depend_on_batch_partition():
    source = Source()

    class Chunked:
        def iter_batches(self, split):
            b = source.batch
            for start, end in ((0, 3), (3, 16)):
                yield replace(
                    b,
                    user_features={n: v[start:end] for n, v in b.user_features.items()},
                    item_features={n: v[start:end] for n, v in b.item_features.items()},
                    history_features={n: v[start:end] for n, v in b.history_features.items()},
                    labels=b.labels[start:end],
                    history_mask=b.history_mask[start:end],
                )

    expected = next(MissingModalityLoader(source, 0.5).iter_batches("test"))
    actual = list(MissingModalityLoader(Chunked(), 0.5).iter_batches("test"))
    assert torch.equal(
        expected.item_features["text"], torch.cat([b.item_features["text"] for b in actual])
    )


def test_dmf_auxiliary_projection_trains_without_changing_ctr_forward():
    from mmctr.analysis.alignment.run import attach
    from mmctr.models.common.registry import create_model
    from tests.unit.test_canonical_complex_sequence import configs, make_batch

    config, data = configs()
    data["mm_dims"] = data["mm_seq_dims"]
    model = create_model("dmf", config, data)
    model.eval()
    batch = make_batch()
    before = model(batch).logits.detach().clone()
    trainer = SimpleNamespace(
        model=model,
        dataset_name="fixture",
        data_config={"fixture": data},
        engine=SimpleNamespace(
            model=model, optimizer=torch.optim.Adam(model.parameters()), alternating_phases=()
        ),
    )
    detail = attach(trainer, {"method": "cosine", "weight": 0.01})
    trainer.model.eval()
    torch.testing.assert_close(trainer.model(batch).logits, before, rtol=0, atol=0)
    assert model.similarity_source == "frozen_features"
    assert detail["auxiliary_projections"] == ["text", "image"]
    trainer.model.train()
    loss = trainer.model(batch).auxiliary_losses["diagnostic_alignment"]
    loss.backward()
    params = list(trainer.model.extract.parameters())
    optimized = {id(p) for g in trainer.engine.optimizer.param_groups for p in g["params"]}
    assert all(id(p) in optimized and p.grad is not None for p in params)


@pytest.mark.parametrize(
    "model_name",
    [
        "dnn_mm",
        "dnn_mm_seq",
        "lmf",
        "mtfn",
        "make",
        "naml",
        "marn",
        "em3",
        "diff_msin",
        "m3srec",
        "mb",
        "dmf",
        "pamd",
        "mmmlp",
    ],
)
@pytest.mark.parametrize(
    "method", ["cat", "maf", "lmf", "mtfn", "fq-former", "src", "simcen", "dta", "dmf"]
)
def test_fusion_native_boundaries_and_explicit_adaptations(model_name, method):
    from mmctr.analysis.fusion.trainer import NATIVE_SITES, attach
    from mmctr.analysis.fusion.operators import LOCAL_FUSIONS
    from mmctr.models.common.registry import create_model
    from tests.unit.test_canonical_complex_sequence import make_batch

    torch.set_num_threads(1)
    config = {
        "latent_dim": 8,
        "projection_dim": 8,
        "mlp_dims": [16, 8],
        "dropout": 0.0,
        "batch_norm": model_name == "diff_msin" and method == "mtfn",
        "hidden_unit": [24],
        "num_heads": 2,
        "query_num": 2,
        "T": 2,
        "attention_dim": 8,
        "modal_fusion_method": "cat",
    }
    data = {
        "id_feature_num": 64,
        "use_mm_features": ["id", "text", "image"],
        "use_mm_seq_features": ["id", "text", "image"],
        "mm_dims": {"text": 3, "image": 2},
        "mm_seq_dims": {"text": 3, "image": 2},
        "user_features": ["id"],
        "user_features_dim": {},
        "seq_len": 2,
    }
    model = create_model(model_name, config, data)
    before = {n: p for n, p in model.named_parameters()}
    trainer = SimpleNamespace(
        model=model,
        model_name=model_name,
        model_config=config,
        dataset_name="fixture",
        data_config={"fixture": data},
        train_config={
            "optim": "adam",
            "lr": 0.001,
            "l2": 1e-5,
            "quantization_artifact_dir": "unused",
        },
        engine=SimpleNamespace(device=torch.device("cpu"), alternating_phases=()),
        run_context=SimpleNamespace(update_metadata=lambda values: None),
    )
    detail = attach(
        trainer,
        {
            "method": method,
            "operator_config": {
                "simcen_hidden_units": [24],
                "dmf_mlp_dims": [16, 8],
                "attention_dim": 8,
                "T": 2,
                "fq_num_heads": 2,
                "fq_layer_num": 1,
            },
        },
    )
    output = trainer.model(make_batch())
    loss = output.logits.square().mean() + sum(
        output.auxiliary_losses.values(), output.logits.new_zeros(())
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in trainer.model.parameters())
    if model_name in NATIVE_SITES and method in LOCAL_FUSIONS:
        assert detail["structure_policy"] == "native_module_replacement"
        assert trainer.model.backbone is model
        if (model_name, method) == ("diff_msin", "mtfn"):
            from mmctr.analysis.fusion.numerical_stability import WideBatchNorm1d

            assert any(isinstance(layer, WideBatchNorm1d) for layer in model.dnn.modules())
        after = dict(model.named_parameters())
        for key, parameter in before.items():
            if not any(key.startswith(site + ".") for site in NATIVE_SITES[model_name]):
                assert after[key] is parameter
    else:
        assert detail["pure_fusion_ablation"] is False
    trainer.model.eval()
    assert torch.isfinite(trainer.model(make_batch(all_padding=True)).logits).all()


@pytest.mark.parametrize("model_name", ["qarm", "psrq"])
@pytest.mark.parametrize(
    "method", ["cat", "maf", "lmf", "mtfn", "fq-former", "src", "simcen", "dta", "dmf"]
)
def test_quantized_fusion_and_alignment_keep_frozen_artifacts(model_name, method, tmp_path):
    from mmctr.analysis.fusion.trainer import attach
    from mmctr.analysis.alignment.features import alignment_features
    from mmctr.models.common.registry import create_model_from_artifacts
    from mmctr.quantization import rq_artifact_path, psrq_artifact_path
    from tests.unit.test_canonical_quantization import (
        configs,
        initialized_psrq,
        make_rq,
        make_batch,
    )

    config, data = configs()
    for name, dimension in data["mm_dims"].items():
        make_rq(dimension).save(
            rq_artifact_path(tmp_path, "fixture", name),
            metadata={"dataset": "fixture", "modality": name},
        )
    initialized_psrq().save(psrq_artifact_path(tmp_path, "fixture"))
    model = create_model_from_artifacts(model_name, config, data, tmp_path)
    encoded = alignment_features(model, make_batch())
    assert all(v.shape == (2, 4) for v in encoded.values())
    trainer = SimpleNamespace(
        model=model,
        model_name=model_name,
        model_config=config,
        dataset_name="fixture",
        data_config={"fixture": data},
        train_config={
            "optim": "adam",
            "lr": 0.001,
            "l2": 1e-5,
            "quantization_artifact_dir": tmp_path,
        },
        engine=SimpleNamespace(device=torch.device("cpu"), alternating_phases=()),
        run_context=SimpleNamespace(update_metadata=lambda value: None),
    )
    attach(
        trainer,
        {
            "method": method,
            "operator_config": {
                "fq_num_heads": 2,
                "simcen_hidden_units": [24],
                "dmf_mlp_dims": [8],
                "attention_dim": 4,
                "T": 2,
            },
        },
    )
    trainer.model.train()
    output = trainer.model(make_batch())
    loss = output.logits.square().mean() + sum(
        output.auxiliary_losses.values(), output.logits.new_zeros(())
    )
    loss.backward()
    assert torch.isfinite(loss)
    if model_name == "psrq":
        quantizer = trainer.model.backbone.quantizer
        assert not quantizer.training
        assert all(p.grad is None and not p.requires_grad for p in quantizer.parameters())
        assert trainer.model.direct_target_id
