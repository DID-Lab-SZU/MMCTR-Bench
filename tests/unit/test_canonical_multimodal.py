import unittest
from dataclasses import replace

import torch

from mmctr.core import Batch
from mmctr.models.common.registry import create_model


def make_batch():
    return Batch(
        user_features={"id": torch.tensor([[1], [2]])},
        item_features={
            "id": torch.tensor([[3], [4]]),
            "text": torch.tensor([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]]),
            "image": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        },
        history_features={
            "id": torch.tensor([[3, 0], [4, 3]]),
            "text": torch.tensor(
                [
                    [[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]],
                    [[3.0, 2.0, 1.0], [1.0, 2.0, 3.0]],
                ]
            ),
            "image": torch.tensor([[[1.0, 0.0], [0.0, 0.0]], [[0.0, 1.0], [1.0, 0.0]]]),
        },
        history_mask=torch.tensor([[True, False], [True, True]]),
        labels=torch.tensor([1.0, 0.0]),
    )


class CanonicalMultimodalTests(unittest.TestCase):
    def configs(self):
        model_config = {
            "latent_dim": 4,
            "projection_dim": 4,
            "mlp_dims": [8],
            "dropout": 0.0,
            "batch_norm": False,
            "rank": 2,
            "fusion_dim": 4,
        }
        data_config = {
            "id_feature_num": 32,
            "use_mm_features": ["id", "text", "image"],
            "use_mm_seq_features": ["id", "text", "image"],
            "mm_dims": {"text": 3, "image": 2},
            "mm_seq_dims": {"text": 3, "image": 2},
            "user_features": ["id"],
            "user_features_dim": {},
        }
        return model_config, data_config

    def test_simple_multimodal_models_forward_and_backward(self):
        for name in ("dnn_mm", "dnn_mm_seq", "lmf", "mtfn", "simcen"):
            with self.subTest(name=name):
                model_config, data_config = self.configs()
                if name == "dnn_mm":
                    model_config["modal_fusion_method"] = "cat"
                if name == "dnn_mm_seq":
                    model_config["modal_fusion_method"] = "add"
                if name == "simcen":
                    model_config.update(
                        {
                            "hidden_unit": [12, 12],
                            "ego_batch_norm": False,
                            "v1_batch_norm": False,
                            "v2_batch_norm": False,
                        }
                    )
                model = create_model(name, model_config, data_config)
                output = model(make_batch())
                self.assertEqual((2,), tuple(output.logits.shape))
                if name == "simcen":
                    self.assertIn("simcen_contrastive", output.auxiliary_losses)
                output.logits.sum().backward()
                self.assertTrue(any(value.grad is not None for value in model.parameters()))

    def test_pooled_models_use_all_five_context_fields_for_ctr(self):
        config, data = self.configs()
        config.update(mlp_dims=[32], hidden_unit=[24])
        data.update(user_features=["id", "text"], user_features_dim={"text": 3840})
        for name in ("mb", "lmf", "simcen", "mtfn", "pamd", "dnn_mm"):
            with self.subTest(name=name):
                torch.manual_seed(2025)
                model = create_model(name, config, data).eval()
                context = torch.randn(2, 3840, requires_grad=True)
                batch = replace(make_batch(), context_features={"text": context})
                logits = model(batch).logits
                torch.nn.functional.binary_cross_entropy_with_logits(
                    logits, batch.labels
                ).backward()
                self.assertIsNotNone(context.grad)
                for field in context.grad.chunk(5, dim=-1):
                    self.assertTrue(torch.isfinite(field).all())
                    self.assertGreater(field.abs().sum().item(), 0)
                empty = replace(batch, context_features={"text": torch.zeros_like(context)})
                self.assertFalse(torch.allclose(logits, model(empty).logits))


if __name__ == "__main__":
    unittest.main()
