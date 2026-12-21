# SPDX-License-Identifier: Apache-2.0
"""ONNX export: each exporter writes one SubMRulebook per indice_key and one SubMConv per layer."""

from __future__ import annotations

from pathlib import Path

import onnx
import pytest
import torch
from jaxtyping import Float, Int32
from torch import Tensor, nn

from t4sparse.torch import SparseTensor, SubMConv3d

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

DOMAIN = "jp.tier4.t4sparse"
SPATIAL_SHAPE = [16, 64, 64]
POINTS = 500


class Net(nn.Module):
    """Two layers on one indice_key, a third on another."""

    def __init__(self) -> None:
        super().__init__()
        self.a = SubMConv3d(32, 32, 3, bias=False, indice_key="k")
        self.b = SubMConv3d(32, 32, 3, indice_key="k")
        self.c = SubMConv3d(32, 64, (1, 3, 3), indice_key="j")

    def forward(
        self, features: Float[Tensor, "points 32"], indices: Int32[Tensor, "points 4"]
    ) -> Float[Tensor, "points 64"]:
        x = SparseTensor(features, indices, SPATIAL_SHAPE, batch_size=1)
        x = self.a(x)
        x = x.replace_feature(torch.relu(x.features))
        x = self.b(x)
        x = self.c(x)
        return x.features


def example_inputs(device: str) -> tuple[Float[Tensor, "points 32"], Int32[Tensor, "points 4"]]:
    generator = torch.Generator().manual_seed(0)
    depth, height, width = SPATIAL_SHAPE
    cells = torch.randperm(depth * height * width, generator=generator)[:POINTS]
    batch = torch.zeros_like(cells)
    z = cells // (height * width)
    y = cells // width % height
    x = cells % width
    indices = torch.stack([batch, z, y, x], dim=1).int()
    features = torch.randn(POINTS, 32, generator=generator)
    return features.to(device), indices.to(device)


@pytest.fixture(params=["cpu", "cuda"])
def device(request: pytest.FixtureRequest) -> str:
    return request.param


@pytest.fixture(params=[False, True], ids=["torchscript", "dynamo"])
def dynamo(request: pytest.FixtureRequest) -> bool:
    return request.param


@pytest.fixture
def graph(tmp_path: Path, device: str, dynamo: bool) -> onnx.GraphProto:
    path = tmp_path / "net.onnx"
    model = Net().to(device).eval()
    torch.onnx.export(
        model, example_inputs(device), path, dynamo=dynamo, input_names=["features", "indices"]
    )
    return onnx.load(path).graph


def nodes(graph: onnx.GraphProto, op_type: str) -> list[onnx.NodeProto]:
    return [node for node in graph.node if node.op_type == op_type]


def attributes(node: onnx.NodeProto) -> dict[str, object]:
    return {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}


def test_one_rulebook_per_indice_key(graph: onnx.GraphProto) -> None:
    first, second = nodes(graph, "SubMRulebook")
    assert attributes(first) == {"kernel_size": [3, 3, 3], "spatial_shape": SPATIAL_SHAPE}
    assert attributes(second) == {"kernel_size": [1, 3, 3], "spatial_shape": SPATIAL_SHAPE}
    for rulebook in (first, second):
        assert rulebook.domain == DOMAIN
        assert list(rulebook.input) == ["indices"]
        assert len(rulebook.output) == 4


def test_one_conv_per_layer(graph: onnx.GraphProto) -> None:
    first, second = nodes(graph, "SubMRulebook")
    conv_a, conv_b, conv_c = nodes(graph, "SubMConv")
    for conv, rulebook in ((conv_a, first), (conv_b, first), (conv_c, second)):
        assert conv.domain == DOMAIN
        assert len(conv.input) == 7
        assert list(conv.input[2:6]) == list(rulebook.output)
        assert attributes(conv) == {"activation": b"none", "act_alpha": 0.0}


def test_nothing_else_is_exported(graph: onnx.GraphProto) -> None:
    zero_bias = {"Constant", "ConstantOfShape"}  # the first layer has no bias
    expected = {"SubMRulebook", "SubMConv", "Relu"} | zero_bias
    assert {node.op_type for node in graph.node} <= expected


class OneLayer(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = SubMConv3d(in_channels, out_channels, 3)

    def forward(
        self, features: Float[Tensor, "points c_in"], indices: Int32[Tensor, "points 4"]
    ) -> Float[Tensor, "points c_out"]:
        return self.conv(SparseTensor(features, indices, SPATIAL_SHAPE, batch_size=1)).features


@pytest.mark.parametrize("in_channels, out_channels", [(4, 32), (32, 48)])
def test_channel_counts_without_a_kernel_are_refused(
    tmp_path: Path, device: str, dynamo: bool, in_channels: int, out_channels: int
) -> None:
    model = OneLayer(in_channels, out_channels).to(device).eval()
    features, indices = example_inputs(device)
    inputs = (features[:, :in_channels], indices)
    with pytest.raises(Exception, match="Channel counts have to be multiples of 32"):
        torch.onnx.export(model, inputs, tmp_path / "net.onnx", dynamo=dynamo)
