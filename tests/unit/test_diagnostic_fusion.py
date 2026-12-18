import pytest
import torch

from mmctr.analysis.fusion.operators import PAPER_FUSIONS, build_diagnostic_fusion


@pytest.mark.parametrize("method", PAPER_FUSIONS)
@pytest.mark.parametrize("modalities", [("id", "text", "image"), ("id", "text", "image", "audio")])
def test_nine_fusions_gradient_batch_rank_and_padding(method, modalities):
    torch.manual_seed(2025)
    config = {
        "simcen_hidden_units": [48, 48],
        "dmf_mlp_dims": [32, 16],
        "attention_dim": 16,
        "T": 2,
    }
    fusion = build_diagnostic_fusion(method, 16, modalities, config)
    target = {n: torch.randn(4, 16, requires_grad=True) for n in modalities}
    history = {n: torch.randn(4, 5, 16, requires_grad=True) for n in modalities}
    mask = torch.tensor(
        [[1, 1, 0, 0, 0], [0, 0, 0, 0, 0], [0, 1, 1, 1, 1], [1, 1, 1, 1, 1]], dtype=torch.bool
    )
    sequential = method in ("dta", "dmf")
    result = fusion(target, history, mask) if sequential else fusion(target)
    assert result.fused.shape == (4, fusion.output_dim)
    loss = result.fused.square().mean() + result.total_auxiliary_loss()
    assert torch.isfinite(loss)
    loss.backward()
    assert any(v.grad is not None and v.grad.abs().sum() > 0 for v in target.values())
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in fusion.parameters())
    fusion.eval()
    if sequential:
        expected = fusion(target, history, mask).fused
        altered = {
            n: torch.where(mask.unsqueeze(-1), v, torch.full_like(v, 1000))
            for n, v in history.items()
        }
        actual = fusion(target, altered, mask).fused
        assert torch.allclose(expected, actual, atol=1e-6, rtol=1e-5)
        single = fusion(
            {n: v[:1] for n, v in target.items()}, {n: v[:1] for n, v in history.items()}, mask[:1]
        )
    else:
        single = fusion({n: v[:1] for n, v in target.items()})
    assert single.fused.shape == (1, fusion.output_dim)
    assert torch.isfinite(single.fused).all()
