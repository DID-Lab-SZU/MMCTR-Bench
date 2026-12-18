import pytest
import torch
from torch import nn

from mmctr.models import available_models, create_model
from tests.unit.test_canonical_quantization import configs, initialized_psrq, make_rq


@pytest.mark.parametrize("name", [name for name in available_models() if name != "naml"])
def test_scalar_ctr_head_is_linear(name):
    config, data = configs()
    config.update(hidden_unit=[24], num_heads=2, dropout=0.3, batch_norm=True)
    if name != "psrq":
        config["projection_dim"] = 8
    dependencies = {}
    if name == "qarm":
        dependencies["quantizers"] = {"image": make_rq(3), "text": make_rq(2)}
    elif name == "psrq":
        dependencies["quantizer"] = initialized_psrq()
        config.update(batch_norm=False, quantizer_dropout=0.0)

    model = create_model(name, config, data, **dependencies)
    head = model.output if hasattr(model, "output") else model.out_put
    assert isinstance(head, nn.Linear)
    assert head.out_features == 1
    values = torch.randn(1, head.in_features)
    torch.testing.assert_close(head(values), values @ head.weight.T + head.bias)


def test_hidden_layers_keep_normalization_activation_and_dropout():
    config, data = configs()
    config.update(mlp_dims=[16, 8], batch_norm=True, dropout=0.3)
    model = create_model("dnn", config, data)
    assert [type(layer) for layer in model.dnn.layers] == [
        nn.Linear,
        nn.BatchNorm1d,
        nn.ReLU,
        nn.Dropout,
    ] * 2
    assert [m.p for m in model.dnn.layers if isinstance(m, nn.Dropout)] == [0.3, 0.3]
