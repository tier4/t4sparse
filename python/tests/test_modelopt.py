# SPDX-License-Identifier: Apache-2.0
"""ModelOpt quantizes a SubMConv3d model; its fused export runs on TensorRT as the model does.

The TensorRT test is skipped without ``trtexec`` on the PATH and the plugin library:

    T4SPARSE_TRT_PLUGINS=build/libt4sparse_trt_plugins.so pytest python/tests/test_modelopt.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import onnx
import pytest
import torch
from jaxtyping import Float, Int32
from onnx import TensorProto, helper, numpy_helper
from torch import Tensor, nn

mtq = pytest.importorskip("modelopt.torch.quantization")

# Private in ModelOpt 0.48, but what the dynamo exporter needs for its quantizers.
from modelopt.torch.quantization._dynamo_onnx import (  # noqa: E402
    _get_dynamo_onnx_translation_table,
)

from t4sparse.onnx import fuse  # noqa: E402
from t4sparse.torch import SparseTensor, SubMConv3d  # noqa: E402
from t4sparse.torch.modelopt import QuantSubMConv3d, register_quant_modules  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

PLUGINS = os.environ.get("T4SPARSE_TRT_PLUGINS")
C = 64
POINTS = 4000

Features = Float[Tensor, "points 32"]
Indices = Int32[Tensor, "points 4"]
Output = Float[Tensor, "points 64"]


class Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a = SubMConv3d(32, C, 3, bias=False, indice_key="k")
        self.bn = nn.BatchNorm1d(C)
        self.b = SubMConv3d(C, C, 3, indice_key="k")

    def forward(self, features: Features, indices: Indices) -> Output:
        x = SparseTensor(features, indices, [16, 64, 64], batch_size=1)
        x = self.a(x)
        x = x.replace_feature(torch.relu(self.bn(x.features)))
        return self.b(x).features


def model_and_inputs(
    config: dict[str, object] | None = None,
) -> tuple[nn.Module, tuple[Features, Indices]]:
    """The model, quantized and calibrated with ``config`` unless it is ``None``."""
    torch.manual_seed(0)
    cells = torch.randperm(16 * 64 * 64)[:POINTS]
    indices = torch.stack([torch.zeros_like(cells), cells // 4096, cells // 64 % 64, cells % 64], 1)
    inputs = (torch.randn(POINTS, 32).cuda(), indices.int().cuda())
    model = Net().cuda().eval()
    with torch.no_grad():  # statistics a trained layer would have
        model.bn.weight.normal_()
        model.bn.running_mean.normal_(0, 0.1)
        model.bn.running_var.uniform_(0.5, 2)
    if config is not None:
        register_quant_modules()
        model = mtq.quantize(model, config, lambda m: run(m, inputs))
    return model, inputs


def run(model: nn.Module, inputs: tuple[Features, Indices]) -> Output:
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        return model(*inputs)


def export_and_fuse(
    model: nn.Module, inputs: tuple[Features, Indices], path: Path, dynamo: bool
) -> onnx.ModelProto:
    names = {"input_names": ["features", "indices"], "output_names": ["out"]}
    if dynamo:
        torch.onnx.export(
            model,
            inputs,
            path,
            dynamo=True,
            opset_version=23,
            custom_translation_table=_get_dynamo_onnx_translation_table(),
            **names,
        )
    else:
        torch.onnx.export(model, inputs, path, dynamo=False, opset_version=20, **names)
    return fuse(onnx.load(path))


def type_for_strong_typing(model: onnx.ModelProto) -> onnx.ModelProto:
    """Give the fused graph the types a strongly typed fp16 build takes from it.

    The features become fp16 on entry and the output fp32 on exit. Every float constant
    becomes fp16 except SubMConv's bias, which the plugin takes in fp32.
    """
    graph = model.graph
    biases = {node.input[6] for node in graph.node if node.op_type == "SubMConv"}
    for tensor in graph.initializer:
        if tensor.data_type == TensorProto.FLOAT and tensor.name not in biases:
            half = numpy_helper.to_array(tensor).astype(np.float16)
            tensor.CopyFrom(numpy_helper.from_array(half, tensor.name))
    for node in graph.node:
        node.input[:] = ["features_fp16" if name == "features" else name for name in node.input]
        node.output[:] = ["out_fp16" if name == "out" else name for name in node.output]
    graph.node.insert(
        0, helper.make_node("Cast", ["features"], ["features_fp16"], to=TensorProto.FLOAT16)
    )
    graph.node.append(helper.make_node("Cast", ["out_fp16"], ["out"], to=TensorProto.FLOAT))
    del graph.value_info[:]
    return model


@pytest.fixture(params=[False, True], ids=["torchscript", "dynamo"])
def dynamo(request: pytest.FixtureRequest) -> bool:
    return request.param


def test_registration_is_explicit_and_repeatable() -> None:
    registry = mtq.nn.QuantModuleRegistry
    if SubMConv3d in registry:  # by an earlier test; importing the module registers nothing
        registry.unregister(SubMConv3d)
    assert SubMConv3d not in registry

    register_quant_modules()
    register_quant_modules()
    model, _ = model_and_inputs(mtq.INT8_DEFAULT_CFG)
    assert isinstance(model.a, QuantSubMConv3d) and isinstance(model.b, QuantSubMConv3d)


def test_weights_are_calibrated_per_output_channel() -> None:
    model, _ = model_and_inputs(mtq.INT8_DEFAULT_CFG)
    for layer in (model.a, model.b):
        amax = layer.weight_quantizer.amax.flatten()
        torch.testing.assert_close(amax, layer.weight.abs().amax(dim=(1, 2, 3, 4)))


def test_an_enabled_output_quantizer_is_calibrated() -> None:
    config = {
        **mtq.INT8_DEFAULT_CFG,
        "quant_cfg": [
            *mtq.INT8_DEFAULT_CFG["quant_cfg"],
            {"quantizer_name": "*output_quantizer", "cfg": {"num_bits": 8, "axis": None}},
        ],
    }
    model, _ = model_and_inputs(config)
    for layer in (model.a, model.b):
        assert layer.output_quantizer.is_enabled and layer.output_quantizer.amax is not None


def test_a_training_step_reaches_both_weights() -> None:
    model, (features, indices) = model_and_inputs(mtq.INT8_DEFAULT_CFG)
    model.train()
    with torch.autocast("cuda", dtype=torch.float16):
        loss = model(features, indices).float().square().mean()
    loss.backward()
    for layer in (model.a, model.b):
        assert torch.isfinite(layer.weight.grad).all() and layer.weight.grad.abs().sum() > 0


def test_every_layer_is_fused_to_8_bit(tmp_path: Path, dynamo: bool) -> None:
    model, inputs = model_and_inputs(mtq.INT8_DEFAULT_CFG)
    fused = export_and_fuse(model, inputs, tmp_path / "net.onnx", dynamo)
    types = {t.name: t.data_type for t in fused.graph.initializer}
    convs = [n for n in fused.graph.node if n.op_type == "SubMConv"]
    assert len(convs) == 2
    for conv in convs:
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in conv.attribute}
        assert types[conv.input[1]] == onnx.TensorProto.INT8
        assert len(attrs["input_scale"]) == 1 and len(attrs["weight_scale"]) == C
    assert "BatchNormalization" not in {n.op_type for n in fused.graph.node}


@pytest.mark.skipif(shutil.which("trtexec") is None, reason="trtexec is not on the PATH")
@pytest.mark.skipif(not PLUGINS, reason="T4SPARSE_TRT_PLUGINS is not set")
@pytest.mark.parametrize(
    "quantized, tolerance", [(False, 1e-3), (True, 1e-2)], ids=["float", "int8"]
)
def test_tensorrt_matches_the_model(
    tmp_path: Path, dynamo: bool, quantized: bool, tolerance: float
) -> None:
    model, inputs = model_and_inputs(mtq.INT8_DEFAULT_CFG if quantized else None)
    want = run(model, inputs).float().cpu().numpy()

    fused = export_and_fuse(model, inputs, tmp_path / "net.onnx", dynamo)
    onnx.save(type_for_strong_typing(fused), tmp_path / "fused.onnx")
    for name, tensor in zip(("features", "indices"), inputs):
        tensor.cpu().numpy().tofile(tmp_path / f"{name}.bin")
    subprocess.run(
        [
            "trtexec",
            f"--onnx={tmp_path / 'fused.onnx'}",
            f"--dynamicPlugins={PLUGINS}",
            "--stronglyTyped",
            "--iterations=1",
            "--duration=0",
            "--warmUp=0",
            f"--loadInputs=features:{tmp_path / 'features.bin'},indices:{tmp_path / 'indices.bin'}",
            f"--exportOutput={tmp_path / 'out.json'}",
        ],
        check=True,
        capture_output=True,
    )
    got = np.array(json.loads((tmp_path / "out.json").read_text())[0]["values"]).reshape(want.shape)
    assert np.linalg.norm(got - want) / np.linalg.norm(want) < tolerance
