import unittest

import torch

from mmctr.core import ContractError
from mmctr.models.common.components.fusion import FusionOutput
from mmctr.models.common.components.fusion_registry import (
    create_fusion,
)


class FusionComponentTests(unittest.TestCase):
    def values(self, rank=2):
        shape = (2, 4) if rank == 2 else (2, 3, 4)
        count = int(torch.tensor(shape).prod().item())
        return {
            "id": torch.arange(1, 1 + count).reshape(shape).float().requires_grad_(),
            "text": torch.ones(shape, requires_grad=True),
            "image": torch.full(shape, 2.0, requires_grad=True),
        }

    def create(self, name):
        kwargs = {}
        if name == "lmf":
            kwargs.update(rank=2, output_dim=5)
        if name == "mtfn":
            kwargs.update(rank=2)
        return create_fusion(name, ("id", "text", "image"), 4, **kwargs)

    def test_all_registered_fusions_support_rank_two_and_three_backward(self):
        expected_dimensions = {
            "concatenate": 12,
            "sum": 4,
            "mean": 4,
            "maf": 4,
            "lmf": 5,
            "mtfn": 4,
            "view_attention": 4,
        }
        for name, output_dim in expected_dimensions.items():
            for rank in (2, 3):
                with self.subTest(name=name, rank=rank):
                    fusion = self.create(name)
                    values = self.values(rank)
                    result = fusion(values)
                    expected_prefix = (2,) if rank == 2 else (2, 3)
                    self.assertEqual(expected_prefix + (output_dim,), tuple(result.fused.shape))
                    self.assertEqual(output_dim, fusion.output_dim)
                    self.assertEqual({}, dict(result.auxiliary_losses))
                    result.fused.sum().backward()
                    parameters = tuple(fusion.parameters())
                    if parameters:
                        self.assertTrue(any(parameter.grad is not None for parameter in parameters))

    def test_presence_is_explicit_and_masks_maf_bias(self):
        fusion = self.create("maf")
        values = self.values()
        presence = {
            "id": torch.tensor([False, True]),
            "text": torch.tensor([False, False]),
            "image": torch.tensor([False, False]),
        }
        result = fusion(values, presence)
        self.assertTrue(torch.equal(result.fused[0], torch.zeros(4)))
        self.assertTrue(torch.isfinite(result.fused).all())

    def test_view_attention_responds_to_content_and_masks_missing_views(self):
        fusion = create_fusion("view_attention", ("id", "text", "image"), 2)
        with torch.no_grad():
            fusion.projection.weight.copy_(torch.eye(2))
            fusion.projection.bias.zero_()
            fusion.query.copy_(torch.tensor([1.0, 0.0]))
        values = {
            "id": torch.tensor([[0.0, 1.0], [0.0, 1.0]]),
            "text": torch.tensor([[1.0, 0.0], [1.0, 0.0]], requires_grad=True),
            "image": torch.full((2, 2), 1000.0, requires_grad=True),
        }
        presence = {
            "id": torch.tensor([True, False]),
            "text": torch.tensor([True, False]),
            "image": torch.tensor([False, False]),
        }
        output, weights = fusion.forward_with_attention(values, presence)
        expected = torch.softmax(torch.tensor([0.0, torch.tanh(torch.tensor(1.0))]), dim=0)
        torch.testing.assert_close(weights[0, :2], expected)
        torch.testing.assert_close(weights.sum(-1), torch.tensor([1.0, 0.0]))
        self.assertTrue(torch.equal(weights[:, 2], torch.zeros(2)))
        self.assertTrue(torch.equal(output.fused[1], torch.zeros(2)))
        torch.testing.assert_close(output.fused[0], torch.tensor([expected[1], expected[0]]))
        changed = {**values, "text": -values["text"]}
        _, changed_weights = fusion.forward_with_attention(changed, presence)
        self.assertLess(changed_weights[0, 1], weights[0, 1])
        output.fused.sum().backward()
        self.assertTrue(torch.isfinite(values["text"].grad).all())
        self.assertTrue(torch.equal(values["image"].grad, torch.zeros(2, 2)))

    def test_reduce_and_concat_have_exact_compatibility_semantics(self):
        values = self.values()
        concatenated = self.create("concatenate")(values).fused
        summed = self.create("sum")(values).fused
        averaged = self.create("mean")(values).fused
        self.assertTrue(
            torch.equal(concatenated, torch.cat([values[name] for name in values], dim=-1))
        )
        self.assertTrue(torch.equal(summed, torch.stack(tuple(values.values())).sum(0)))
        self.assertTrue(torch.equal(averaged, torch.stack(tuple(values.values())).mean(0)))

    def test_invalid_names_dtype_dimension_rank_and_presence_fail_at_boundary(self):
        fusion = self.create("sum")
        values = self.values()
        invalid_cases = [
            ({"id": values["id"], "text": values["text"]}, None, "exactly"),
            ({**values, "text": values["text"].long()}, None, "floating"),
            ({**values, "text": torch.ones(2, 5)}, None, "dimension"),
            ({**values, "text": torch.ones(2, 1, 1, 4)}, None, "rank"),
            (values, {"id": torch.ones(2, dtype=torch.bool)}, "presence"),
            (
                values,
                {name: torch.ones(3, dtype=torch.bool) for name in values},
                "prefix",
            ),
        ]
        for invalid_values, presence, message in invalid_cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ContractError, message):
                    fusion(invalid_values, presence)

    def test_fusion_output_requires_named_scalar_losses(self):
        fused = torch.ones(2, 4)
        output = FusionOutput(fused, {"alignment": torch.tensor(0.25)})
        self.assertAlmostEqual(0.25, output.total_auxiliary_loss().item())
        with self.assertRaisesRegex(ContractError, "scalar"):
            FusionOutput(fused, {"alignment": torch.ones(2)})


if __name__ == "__main__":
    unittest.main()
