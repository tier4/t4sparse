# SPDX-License-Identifier: Apache-2.0
"""t4sparse.onnx.fuse: the fused graph computes what the Q/DQ graph computes.

Both graphs run on ONNX's reference evaluator. ``SubMConv`` below is the node as
src/trt/subm_contract.hpp defines it, with a 1x1x1 kernel so that no rulebook is
involved.
"""

from __future__ import annotations

import ml_dtypes
import numpy as np
import onnx
import pytest
from jaxtyping import Float, Int32, Shaped
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator
from onnx.reference.op_run import OpRun

from t4sparse.onnx import fuse

DOMAIN = "jp.tier4.t4sparse"
INT8, E4M3 = np.dtype(np.int8), np.dtype(ml_dtypes.float8_e4m3fn)
N, C_IN, C_OUT = 64, 8, 16
INPUT_SCALE, OUTPUT_SCALE = 0.02, 0.05

Features = Float[np.ndarray, "points c_in"]
Output = Float[np.ndarray, "points c_out"]
Rulebook = Int32[np.ndarray, "..."]


class SubMConv(OpRun):
    op_domain = DOMAIN

    def _run(
        self,
        features: Shaped[np.ndarray, "points c_in"],
        weights: Shaped[np.ndarray, "c_out 1 1 1 c_in"],
        pairs: Rulebook,
        point_mask: Rulebook,
        mask_argsort: Rulebook,
        tile_mask: Rulebook,
        bias: Float[np.ndarray, " c_out"],
        activation: str = "none",
        act_alpha: float = 0.0,
        input_scale: tuple[float, ...] = (),
        weight_scale: tuple[float, ...] = (),
        output_scale: tuple[float, ...] = (),
    ) -> tuple[Output]:
        weights = weights.reshape(len(bias), -1).astype(np.float64)
        acc = features.astype(np.float64) @ weights.T
        if len(input_scale):
            acc *= input_scale[0] * np.asarray(weight_scale)
        out = acc + bias
        if activation == "relu":
            out = np.maximum(out, 0)
        if activation == "leaky_relu":
            out = np.where(out > 0, out, act_alpha * out)
        assert not len(output_scale), "no kernel writes an 8-bit output"
        return (out.astype(np.float16 if len(input_scale) else features.dtype),)


def run(model: onnx.ModelProto, features: Features) -> Output:
    return ReferenceEvaluator(model, new_ops=[SubMConv]).run(None, {"features": features})[0]


class Builder:
    """Nodes and initializers of a graph; each method returns the tensor it adds."""

    def __init__(self) -> None:
        self.nodes: list[onnx.NodeProto] = []
        self.initializers: list[onnx.TensorProto] = []

    def constant(self, name: str, value: Shaped[np.ndarray, "..."]) -> str:
        self.initializers.append(numpy_helper.from_array(np.asarray(value), name))
        return name

    def node(self, op_type: str, inputs: list[str], output: str, **attrs: str | float | int) -> str:
        self.nodes.append(helper.make_node(op_type, inputs, [output], name=output, **attrs))
        return output

    def quantize_dequantize(
        self,
        tensor: str,
        scale: float | Float[np.ndarray, " channels"],
        dtype: np.dtype,
        zero_point: int = 0,
        axis: int | None = None,
    ) -> str:
        """tensor -> Q -> DQ, as a quantization tool writes it."""
        scale = np.asarray(scale, np.float32)
        zero_point = np.full(scale.shape, zero_point).astype(dtype)
        constants = [
            self.constant(tensor + "_scale", scale),
            self.constant(tensor + "_zero", zero_point),
        ]
        attrs = {} if axis is None else {"axis": axis}
        q = self.node("QuantizeLinear", [tensor, *constants], tensor + "_q", **attrs)
        return self.node("DequantizeLinear", [q, *constants], tensor + "_dq", **attrs)

    def model(self) -> onnx.ModelProto:
        g = helper.make_graph(
            self.nodes,
            "g",
            [helper.make_tensor_value_info("features", TensorProto.FLOAT, [N, C_IN])],
            [helper.make_tensor_value_info("out", TensorProto.FLOAT, None)],
            self.initializers,
        )
        opsets = [helper.make_opsetid("", 21), helper.make_opsetid(DOMAIN, 1)]
        return helper.make_model(g, opset_imports=opsets)


def graph(
    dtype: np.dtype = INT8,
    quantized: bool = True,
    batch_norm: bool = True,
    activation: str | None = "Relu",
    output_quantizer: bool = True,
    zero_point: int = 0,
    input_scale: float | list[float] = INPUT_SCALE,
) -> onnx.ModelProto:
    """features -> [Q -> DQ] -> SubMConv -> [BatchNormalization] -> [activation] -> [Q -> DQ]"""
    rng = np.random.default_rng(0)
    b = Builder()
    weights = rng.normal(0, 0.1, (C_OUT, 1, 1, 1, C_IN)).astype(np.float32)
    x, w = "features", b.constant("weights", weights)
    if quantized:
        per_channel = np.abs(weights).max(axis=(1, 2, 3, 4)) / (127 if dtype == INT8 else 448)
        x = b.quantize_dequantize(x, input_scale, dtype, zero_point)
        w = b.quantize_dequantize(w, per_channel, dtype, axis=0)
    rulebook = b.constant("rulebook", np.zeros(1, np.int32))
    bias = b.constant("bias", rng.normal(0, 0.2, C_OUT).astype(np.float32))
    x = b.node(
        "SubMConv",
        [x, w, *[rulebook] * 4, bias],
        "conv",
        domain=DOMAIN,
        activation="none",
        act_alpha=0.0,
    )
    if batch_norm:
        statistics = [
            b.constant(name, value.astype(np.float32))
            for name, value in (
                ("gamma", rng.normal(0, 1, C_OUT)),  # negative for some channels
                ("beta", rng.normal(0, 0.1, C_OUT)),
                ("mean", rng.normal(0, 0.1, C_OUT)),
                ("var", rng.uniform(0.5, 2, C_OUT)),
            )
        ]
        x = b.node("BatchNormalization", [x, *statistics], "bn")
    if activation:
        x = b.node(activation, [x], "act", **({"alpha": 0.1} if activation == "LeakyRelu" else {}))
    if output_quantizer:
        x = b.quantize_dequantize(x, OUTPUT_SCALE, dtype)
    b.node("Identity", [x], "out")
    return b.model()


def fused(model: onnx.ModelProto) -> onnx.ModelProto:
    copy = onnx.ModelProto()
    copy.CopyFrom(model)
    return fuse(copy)


def conv_of(model: onnx.ModelProto) -> tuple[onnx.NodeProto, dict[str, object]]:
    node = next(n for n in model.graph.node if n.op_type == "SubMConv")
    return node, {a.name: helper.get_attribute_value(a) for a in node.attribute}


def op_types(model: onnx.ModelProto) -> list[str]:
    return [n.op_type for n in model.graph.node]


def features(seed: int = 1) -> Features:
    return np.random.default_rng(seed).normal(0, 1, (N, C_IN)).astype(np.float32)


@pytest.mark.parametrize("dtype", [INT8, E4M3], ids=["int8", "e4m3"])
@pytest.mark.parametrize("activation", ["Relu", "LeakyRelu", None])
def test_quantized_node(dtype: np.dtype, activation: str | None) -> None:
    model = graph(dtype, activation=activation)
    fused_model = fused(model)
    # The node reads the quantized features; the output quantizer is TensorRT's.
    assert op_types(fused_model) == [
        "QuantizeLinear",
        "SubMConv",
        "QuantizeLinear",
        "DequantizeLinear",
        "Identity",
    ]

    node, attrs = conv_of(fused_model)
    initializers = {t.name: numpy_helper.to_array(t) for t in fused_model.graph.initializer}
    assert node.input[0] == "features_q"
    assert initializers[node.input[1]].dtype == dtype
    assert attrs["input_scale"] == pytest.approx([INPUT_SCALE])
    assert len(attrs["weight_scale"]) == C_OUT and min(attrs["weight_scale"]) > 0
    assert attrs["output_scale"] == []
    names = {"Relu": b"relu", "LeakyRelu": b"leaky_relu", None: b"none"}
    assert attrs["activation"] == names[activation]

    want, got = run(model, features()), run(fused_model, features())
    # The node's output is fp16, so a value on a rounding boundary may land one step away.
    assert np.abs(want - got).max() <= OUTPUT_SCALE * (1.001 if dtype == INT8 else 32)
    assert np.mean(want != got) < 0.01


def test_float_node_fuses_batch_norm_and_activation() -> None:
    model = graph(quantized=False, activation="LeakyRelu", output_quantizer=False)
    fused_model = fused(model)
    assert op_types(fused_model) == ["SubMConv", "Identity"]
    attrs = conv_of(fused_model)[1]
    assert attrs["activation"] == b"leaky_relu" and attrs["act_alpha"] == pytest.approx(0.1)
    assert [attrs[s] for s in ("input_scale", "weight_scale", "output_scale")] == [[], [], []]
    np.testing.assert_allclose(
        run(fused_model, features()), run(model, features()), rtol=1e-5, atol=1e-6
    )


@pytest.mark.parametrize(
    "change, reason",
    [
        (dict(zero_point=3), "non-zero zero point"),
        (dict(dtype=np.dtype(np.uint8)), "uint8 features"),
        (dict(input_scale=[INPUT_SCALE] * C_IN), f"{C_IN} scales"),
    ],
)
def test_what_the_node_cannot_express_stays_in_float(
    change: dict[str, object], reason: str
) -> None:
    model = graph(**{"batch_norm": False, "output_quantizer": False, **change})
    with pytest.warns(UserWarning, match=reason):
        fused_model = fused(model)
    assert op_types(fused_model).count("DequantizeLinear") == 2
    assert conv_of(fused_model)[1]["input_scale"] == []
    np.testing.assert_allclose(
        run(fused_model, features()), run(model, features()), rtol=1e-5, atol=1e-6
    )


def test_nodes_outside_the_fusion_stay_as_they_are() -> None:
    model = graph(output_quantizer=False)
    b = Builder()  # a dead branch with an attribute at its default and an empty input
    statistics = [b.constant(name, np.ones(C_IN, np.float32)) for name in ("g", "b", "m", "v")]
    x = b.node("BatchNormalization", ["features", *statistics], "unread_bn", training_mode=0)
    b.node("Clip", [x, "", b.constant("max", np.float32(6))], "unread_clip")
    model.graph.node.extend(b.nodes)
    model.graph.initializer.extend(b.initializers)
    fused_model = fused(model)
    nodes = {node.name: node for node in fused_model.graph.node}
    assert [nodes[node.name] for node in b.nodes] == b.nodes
    assert {t.name for t in b.initializers} <= {t.name for t in fused_model.graph.initializer}
    assert "DequantizeLinear" not in op_types(fused_model)


def test_weights_beyond_float16_warn() -> None:
    model = graph(quantized=False, activation=None, output_quantizer=False)
    statistics = {"gamma": np.full(C_OUT, 1e4), "mean": np.zeros(C_OUT), "var": np.zeros(C_OUT)}
    for tensor in model.graph.initializer:
        if tensor.name in statistics:
            tensor.CopyFrom(
                numpy_helper.from_array(statistics[tensor.name].astype(np.float32), tensor.name)
            )
    with pytest.warns(UserWarning, match="the folded weights reach .* beyond float16"):
        fused_model = fused(model)
    assert op_types(fused_model) == ["SubMConv", "Identity"]


def test_new_initializers_take_no_existing_name() -> None:
    model = graph(batch_norm=False, output_quantizer=False)
    model.graph.node.append(helper.make_node("Identity", ["features"], ["conv_weights"]))
    model.graph.output.append(
        helper.make_tensor_value_info("conv_weights", TensorProto.FLOAT, None)
    )
    fused_model = fused(model)
    graph_proto = fused_model.graph
    names = [output for node in graph_proto.node for output in node.output]
    names += [t.name for t in graph_proto.initializer] + [i.name for i in graph_proto.input]
    assert len(names) == len(set(names))


def test_a_second_reader_keeps_the_batch_norm() -> None:
    model = graph(quantized=False, output_quantizer=False)
    model.graph.node.append(helper.make_node("Identity", ["conv"], ["tap"]))
    model.graph.output.append(helper.make_tensor_value_info("tap", TensorProto.FLOAT, None))
    assert "BatchNormalization" in op_types(fused(model))


def test_a_computed_bias_becomes_an_initializer() -> None:
    model = graph(quantized=False, batch_norm=False, activation=None, output_quantizer=False)
    node, _ = conv_of(model)
    model.graph.initializer.append(numpy_helper.from_array(np.array([C_OUT], np.int64), "shape"))
    model.graph.node.insert(0, helper.make_node("ConstantOfShape", ["shape"], ["zeros"]))
    node.input[6] = "zeros"
    fused_model = fused(model)
    assert op_types(fused_model) == ["SubMConv", "Identity"]
    assert conv_of(fused_model)[0].input[6] in {t.name for t in fused_model.graph.initializer}
