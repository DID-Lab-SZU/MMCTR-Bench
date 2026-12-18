"""Fusion experiments retain the original representation and training objectives."""

from dataclasses import replace

import pytest
import torch

from mmctr.analysis.fusion.operators import PAPER_FUSIONS
from mmctr.analysis.fusion.trainer import attach
from mmctr.training.entrypoint import Trainer
from tests.fixtures.training import isolated_project_config, prepare_fixture

__all__ = ["isolated_project_config"]


@pytest.fixture
def make_trainer(tmp_path, isolated_project_config):
    torch.set_num_threads(1)
    _, catalog, _ = prepare_fixture(tmp_path)

    def create(model_name):
        return Trainer(
            dataset_name="tiktok",
            model_name=model_name,
            dataset_config_path=str(catalog),
            cuda=-1,
            seed=2025,
            output_root=str(tmp_path / "runs"),
            save_checkpoints=False,
            model_overrides={
                "latent_dim": 8,
                "projection_dim": 8,
                **({"hidden_unit": [30]} if model_name == "simcen" else {"mlp_dims": [16, 8]}),
                "dropout": 0.0,
                "batch_norm": False,
                "ego_batch_norm": False,
                "v1_batch_norm": False,
                "v2_batch_norm": False,
                "N": 1,
            },
            training_overrides={"lr": 0.003, "l2": 0.0002},
        )

    return create


@pytest.mark.parametrize("model_name", ["gmmf", "simcen"])
def test_cat_preserves_native_predictions_losses_and_gradients(make_trainer, model_name):
    trainer = make_trainer(model_name)
    batch = next(trainer.dataloader.iter_batches("train"))
    original = trainer.model
    original.train()
    expected = original(batch)
    (expected.logits.sum() + expected.auxiliary_loss()).backward()
    gradients = {
        name: parameter.grad.detach().clone()
        for name, parameter in original.named_parameters()
        if parameter.grad is not None
    }
    original.zero_grad()

    attach(trainer, {"method": "cat"})
    actual = trainer.model(batch)

    torch.testing.assert_close(actual.logits, expected.logits, rtol=0, atol=0)
    assert set(actual.auxiliary_losses) == set(expected.auxiliary_losses)
    for name, value in expected.auxiliary_losses.items():
        torch.testing.assert_close(actual.auxiliary_losses[name], value, rtol=0, atol=0)
    for name, value in expected.representations.items():
        torch.testing.assert_close(actual.representations[name], value, rtol=0, atol=0)
    (actual.logits.sum() + actual.auxiliary_loss()).backward()
    for name, parameter in original.named_parameters():
        if name in gradients:
            torch.testing.assert_close(parameter.grad, gradients[name], rtol=0, atol=0)


@pytest.mark.parametrize("method", ["maf", "dta", "dmf"])
def test_gmmf_fusion_keeps_phase_schedule_rates_and_parameter_updates(make_trainer, method):
    trainer = make_trainer("gmmf")
    original = trainer.model
    optimizer_options = [
        {key: value for key, value in group.items() if key != "params"}
        for group in trainer.engine.optimizer.param_groups
    ]
    attach(trainer, {"method": method, "operator_config": {"dmf_mlp_dims": [16, 8]}})
    assert [
        {key: value for key, value in group.items() if key != "params"}
        for group in trainer.engine.optimizer.param_groups
    ] == optimizer_options

    groups = original.optimization_parameter_groups()
    before = {
        phase: [parameter.detach().clone() for parameter in parameters]
        for phase, parameters in groups.items()
    }
    trainer.engine.train_epoch(trainer.dataloader.iter_batches("train"), epoch=0)
    for phase in ("generator", "discriminator"):
        assert all(torch.equal(old, new) for old, new in zip(before[phase], groups[phase]))
    assert any(not torch.equal(old, new) for old, new in zip(before["main"], groups["main"]))

    trainer.engine.train_epoch(trainer.dataloader.iter_batches("train"), epoch=1)
    for phase in ("generator", "discriminator"):
        assert any(not torch.equal(old, new) for old, new in zip(before[phase], groups[phase]))


@pytest.mark.parametrize("model_name", ["gmmf", "simcen"])
@pytest.mark.parametrize("method", PAPER_FUSIONS)
def test_fusion_retains_native_losses_and_trains_through_checkpoint_selection(
    make_trainer, model_name, method
):
    trainer = make_trainer(model_name)
    native = trainer.model
    batch = next(trainer.dataloader.iter_batches("train"))
    expected = native(batch)
    native_parameters = dict(native.named_parameters())
    detail = attach(
        trainer,
        {
            "method": method,
            "operator_config": {
                "rank": 2,
                "attention_dim": 8,
                "dmf_mlp_dims": [16, 8],
                "simcen_hidden_units": [24],
                "T": 2,
                "fq_num_heads": 2,
                "fq_layer_num": 1,
            },
        },
    )
    actual = trainer.model(batch)
    assert detail["native_training_phases_preserved"] is True
    for name, value in expected.auxiliary_losses.items():
        torch.testing.assert_close(actual.auxiliary_losses[name], value, rtol=0, atol=0)
    for name, value in expected.representations.items():
        torch.testing.assert_close(actual.representations[name], value, rtol=0, atol=0)
    if method == "simcen":
        assert set(actual.auxiliary_losses) > set(expected.auxiliary_losses)

    native_loss = sum(actual.auxiliary_losses[name] for name in expected.auxiliary_losses)
    gradients = torch.autograd.grad(
        native_loss, tuple(native_parameters.values()), allow_unused=True, retain_graph=True
    )
    assert any(gradient is not None and torch.count_nonzero(gradient) for gradient in gradients)
    (actual.logits.sum() + actual.auxiliary_loss()).backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in trainer.model.parameters())
    grouped = [p for group in trainer.engine.optimizer.param_groups for p in group["params"]]
    assert len(grouped) == len({id(p) for p in grouped})
    assert {id(p) for p in grouped} == {id(p) for p in trainer.model.parameters()}

    native_ids = {id(p) for p in native_parameters.values()}
    added = [p for p in trainer.model.parameters() if id(p) not in native_ids]
    before = [p.detach().clone() for p in added]
    fitted = trainer.run(evaluate_test=False)
    assert fitted.status == "completed"
    if added:
        assert any(not torch.equal(old, new) for old, new in zip(before, added))
    result = trainer.evaluate_final(int(fitted.metrics["best_epoch"]))
    assert result.status == "completed"
    assert 0 <= result.metrics["test_auc"] <= 1

    empty_history = replace(
        batch,
        history_features={
            name: torch.zeros_like(value) for name, value in batch.history_features.items()
        },
        history_mask=torch.zeros_like(batch.history_mask),
    )
    trainer.model.eval()
    with torch.no_grad():
        assert torch.isfinite(trainer.model(empty_history).logits).all()


@pytest.mark.parametrize("model_name", ["gmmf", "simcen"])
@pytest.mark.parametrize("method", ["dta", "dmf"])
def test_sequence_fusion_uses_masked_history_and_preserves_empty_history(
    make_trainer, model_name, method
):
    trainer = make_trainer(model_name)
    attach(trainer, {"method": method, "operator_config": {"dmf_mlp_dims": [16, 8]}})
    fusion = trainer.model.sequence_fusion
    fusion.eval()
    width = trainer.model.projection_dim
    target = {name: torch.randn(2, width) for name in fusion.names}
    history = {name: torch.randn(2, 3, width, requires_grad=True) for name in fusion.names}
    mask = torch.tensor([[True, False, True], [False, False, False]])
    prediction = torch.randn(2, trainer.model.prediction_fusion.output_dim)

    output = fusion(prediction, target, history, mask)
    torch.testing.assert_close(output[1], prediction[1], rtol=0, atol=0)
    modified = {
        name: value.detach().masked_fill(~mask.unsqueeze(-1), 1000)
        for name, value in history.items()
    }
    torch.testing.assert_close(fusion(prediction, target, modified, mask), output)
    output.sum().backward()
    gradients = history["id"].grad
    assert torch.count_nonzero(gradients[mask]) > 0
    assert torch.count_nonzero(gradients[~mask]) == 0
    with torch.no_grad():
        single = fusion(
            prediction[:1],
            {name: value[:1] for name, value in target.items()},
            {name: value[:1] for name, value in history.items()},
            mask[:1],
        )
    assert torch.isfinite(single).all()


@pytest.mark.parametrize("model_name", ["gmmf", "simcen"])
@pytest.mark.parametrize("method", ["dta", "dmf"])
def test_sequence_fusion_cli_accepts_model_operator_pair(monkeypatch, model_name, method):
    from mmctr.analysis.fusion import run

    calls = []
    monkeypatch.setattr(run, "execute", lambda *args: calls.append(args))
    assert run.main(["--model", model_name, "--method", method]) == 0
    assert calls[0][0].model == model_name
    assert calls[0][2]["method"] == method
