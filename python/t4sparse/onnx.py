# SPDX-License-Identifier: Apache-2.0
"""Fuse a quantized ONNX graph into SubMConv.

A quantization tool marks a quantized convolution the standard way: a
DequantizeLinear on the features, another on the weights, and the convolution
itself still in float.

    x -> Q -> DQ -> SubMConv -> BatchNormalization -> Relu -> ...
         W -> Q -> DQ ---^

TensorRT turns that pattern into an 8-bit layer for its own convolution, but not
for a plugin, so :func:`fuse` does it for SubMConv:

    x -> Q -> SubMConv -> ...        input_scale, weight_scale, activation and
              W (8-bit) --^          the folded bias on the node

It only moves what the graph already computes onto the node. A convolution whose
quantizers the node cannot express stays in float, with its Q and DQ in place.
The output stays a float: a Q behind the node is left for TensorRT.

    python -m t4sparse.onnx model.onnx fused.onnx
"""

from __future__ import annotations

import sys
import warnings
from os import PathLike
from pathlib import Path
from typing import NamedTuple

import ml_dtypes
import numpy as np
import onnx
import onnx_ir as ir
from jaxtyping import Float, Shaped
from onnx.reference import ReferenceEvaluator

CONV = "SubMConv"
FEATURES, WEIGHTS, BIAS = 0, 1, 6
SCALES = ("input_scale", "weight_scale", "output_scale")
EIGHT_BIT = (np.dtype(np.int8), np.dtype(ml_dtypes.float8_e4m3fn))
FLOAT16_MAX = float(np.finfo(np.float16).max)

Array = Shaped[np.ndarray, "..."]
Weights = Shaped[np.ndarray, "c_out k0 k1 k2 c_in"]
PerChannel = Float[np.ndarray, " c_out"]


def fuse(model: onnx.ModelProto) -> onnx.ModelProto:
    """Fuse into every SubMConv of a model.

    Each node goes through these steps, in this order:

    1. A bias that nodes compute becomes an initializer.
    2. DequantizeLinear on the features and on the weights become 8-bit operands
       and scale attributes.
    3. A following BatchNormalization goes into the weights and the bias.
    4. A following Relu or LeakyRelu becomes the activation attribute.
    5. Scale attributes that are still absent are written empty.

    Args:
        model: The model; changed in place.

    Returns:
        The same model.
    """
    graph = ir.from_proto(model)
    for conv in [node for node in graph.graph if node.op_type == CONV]:
        _make_bias_an_initializer(conv)
        _absorb_operand_dequantizers(conv)
        _fuse_batch_norm(conv)
        _fuse_activation(conv)
        _write_absent_scales(conv)
    model.CopyFrom(ir.to_proto(graph))
    return model


def fuse_file(path: str | PathLike[str], output: str | PathLike[str] | None = None) -> Path:
    """Fuse into every SubMConv of the model in a file.

    Args:
        path: The ONNX file to read.
        output: Where to write the fused model; ``path`` itself when omitted.

    Returns:
        The path written.
    """
    output = Path(output or path)
    onnx.save(fuse(onnx.load(path)), output)
    return output


def _make_bias_an_initializer(conv: ir.Node) -> None:
    """Exporters write a zero bias as a node, and some tools a bias as DQ(int32)."""
    if conv.inputs[BIAS].const_value is None:
        bias = _evaluate_constant(conv.inputs[BIAS])
        if bias is not None:
            _replace_input(conv, BIAS, _add_initializer(conv, "bias", bias))


def _absorb_operand_dequantizers(conv: ir.Node) -> None:
    """Make the node read its quantized operands directly.

    DQ(q_x, s_x) on the features and DQ(q_w, s_w) on the weights become the
    node's operands: the features are ``q_x``, the weights are ``q_w``, and the
    scales are attributes. Warns and leaves the node in float when it cannot
    express the two dequantizers.
    """
    features = _find_dequantizer(conv.inputs[FEATURES])
    weights = _find_dequantizer(conv.inputs[WEIGHTS])
    if features is None and weights is None:
        return

    quantized_weights = _evaluate_constant(weights.quantized) if weights else None
    reason = _check_absorbable(features, weights, quantized_weights)
    if reason:
        name = conv.name or conv.outputs[0].name
        warnings.warn(f"{name} stays in float: {reason}", stacklevel=3)
        return

    c_out = len(quantized_weights)
    _replace_input(conv, FEATURES, features.quantized)
    _replace_input(conv, WEIGHTS, _add_initializer(conv, "weights", quantized_weights))
    _set_floats(conv, "input_scale", features.scale.reshape(1))
    _set_floats(conv, "weight_scale", np.broadcast_to(weights.scale.reshape(-1), c_out))


def _fuse_batch_norm(conv: ir.Node) -> None:
    """Fuse a BatchNormalization that is the only reader of the node's output.

    The layer computes ``gain * conv + shift`` per output channel: the gain goes
    into the weights and the shift into the bias. Warns when a folded weight is
    beyond float16's range, which a float16 build overflows.
    """
    bn = _find_only_consumer(conv.outputs[0], "BatchNormalization")
    if bn is None:
        return
    weights = _evaluate_constant(conv.inputs[WEIGHTS])
    bias = _evaluate_constant(conv.inputs[BIAS])
    statistics = [_evaluate_constant(value) for value in bn.inputs[1:]]
    if any(constant is None for constant in (weights, bias, *statistics)):
        return

    gamma, beta, mean, variance = (s.astype(np.float64) for s in statistics)
    epsilon = bn.attributes.get_float("epsilon", 1e-5)
    gain = gamma / np.sqrt(variance + epsilon)
    shift = beta - mean * gain

    weights = _scale_output_channels(conv, weights, gain)
    if weights is None:
        return
    bias = (bias * gain + shift).astype(bias.dtype)
    largest = float(np.max(np.abs(weights.astype(np.float32))))
    if largest > FLOAT16_MAX:
        name = conv.name or conv.outputs[0].name
        warnings.warn(
            f"{name}: the folded weights reach {largest:.4g}, beyond float16's "
            f"largest value {FLOAT16_MAX:g}",
            stacklevel=3,
        )
    _replace_input(conv, WEIGHTS, _add_initializer(conv, "weights", weights))
    _replace_input(conv, BIAS, _add_initializer(conv, "bias", bias))
    _fuse_into(conv, bn)


def _scale_output_channels(conv: ir.Node, weights: Weights, gain: PerChannel) -> Weights | None:
    """Multiply each output channel of a convolution by a gain.

    A float node takes the gain in its weights. An 8-bit node takes it in
    ``weight_scale``, which keeps the 8-bit weights as calibrated; a scale is
    positive, so a negative gain also flips the sign of its channel.

    Returns:
        The new weights, or None when the node cannot take the gain.
    """
    gain_per_weight = gain.reshape(-1, 1, 1, 1, 1)
    weight_scale = conv.attributes.get_floats("weight_scale", [])
    if not weight_scale:
        return (weights * gain_per_weight).astype(weights.dtype)

    if not np.all(np.isfinite(gain) & (gain != 0)):
        return None
    negated_channels = weights[gain < 0]
    if weights.dtype == np.int8 and np.any(negated_channels == -128):
        return None  # -(-128) is not an int8
    _set_floats(conv, "weight_scale", np.asarray(weight_scale) * np.abs(gain))
    return np.where(gain_per_weight < 0, -weights, weights).astype(weights.dtype)


def _fuse_activation(conv: ir.Node) -> None:
    """Fuse a Relu or LeakyRelu that is the only reader of the node's output."""
    if conv.attributes.get_string("activation", "none") != "none":
        return
    relu = _find_only_consumer(conv.outputs[0], "Relu")
    leaky_relu = _find_only_consumer(conv.outputs[0], "LeakyRelu")
    if relu is not None:
        conv.attributes["activation"] = ir.AttrString("activation", "relu")
        _fuse_into(conv, relu)
    elif leaky_relu is not None:
        alpha = leaky_relu.attributes.get_float("alpha", 0.01)
        conv.attributes["activation"] = ir.AttrString("activation", "leaky_relu")
        conv.attributes["act_alpha"] = ir.AttrFloat32("act_alpha", alpha)
        _fuse_into(conv, leaky_relu)


def _write_absent_scales(conv: ir.Node) -> None:
    """The ONNX parser warns about an absent attribute and not about an empty one."""
    for name in SCALES:
        if name not in conv.attributes:
            _set_floats(conv, name, [])


class _Dequantizer(NamedTuple):
    """One DequantizeLinear node: what it dequantizes and its constants."""

    quantized: ir.Value
    scale: Float[np.ndarray, "..."] | None  # None when not constant
    zero_point: Array | None  # None when not constant
    axis: int
    dtype: np.dtype | None  # of ``quantized``; None when unknown


def _find_dequantizer(value: ir.Value) -> _Dequantizer | None:
    """The DequantizeLinear that produces a value, or None when another kind of node does."""
    node = value.producer()
    if node is None or node.op_type != "DequantizeLinear":
        return None
    quantized, scale = node.inputs[0], _evaluate_constant(node.inputs[1])
    has_zero_point = len(node.inputs) > 2 and node.inputs[2] is not None
    return _Dequantizer(
        quantized=quantized,
        scale=None if scale is None else scale.astype(np.float32),
        zero_point=_evaluate_constant(node.inputs[2]) if has_zero_point else np.zeros(1),
        axis=node.attributes.get_int("axis", 1),
        dtype=_find_quantized_dtype(quantized),
    )


def _find_quantized_dtype(value: ir.Value) -> np.dtype | None:
    """The element type of an initializer or of a QuantizeLinear output, else None."""
    if value.const_value is not None:
        return value.const_value.numpy().dtype
    node = value.producer()
    if node is None or node.op_type != "QuantizeLinear":
        return None
    if len(node.inputs) > 2 and node.inputs[2] is not None:
        zero_point = _evaluate_constant(node.inputs[2])
        return None if zero_point is None else zero_point.dtype
    output_dtype = node.attributes.get_int("output_dtype", 0)  # 0: not set
    if output_dtype:
        return ir.DataType(output_dtype).numpy()
    return np.dtype(np.uint8)  # QuantizeLinear's default


def _check_absorbable(
    features: _Dequantizer | None,
    weights: _Dequantizer | None,
    quantized_weights: Weights | None,
) -> str | None:
    """Check whether SubMConv can absorb a pair of dequantizers.

    Args:
        features: The dequantizer on the features, if there is one.
        weights: The dequantizer on the weights, if there is one.
        quantized_weights: The constant ``weights`` dequantizes, if it is one.

    Returns:
        The reason, or None when the node can absorb both.
    """
    if features is None or weights is None:
        return "only one of features and weights is dequantized"
    if quantized_weights is None:
        return "the weights are not constant"

    operands = (("features", features, 1), ("weights", weights, len(quantized_weights)))
    for what, dequantizer, channels in operands:
        scale, zero_point, axis = dequantizer.scale, dequantizer.zero_point, dequantizer.axis
        if scale is None or zero_point is None:
            return f"the {what} have a scale or zero point that is not constant"
        if dequantizer.dtype not in EIGHT_BIT:
            return f"{dequantizer.dtype} {what}; want int8 or float8e4m3fn"
        if np.any(zero_point.astype(np.float32) != 0):
            return f"the {what} have a non-zero zero point"
        if scale.size not in (1, channels) or (scale.size > 1 and axis != 0):
            return f"the {what} have {scale.size} scales on axis {axis}"
        if not np.all(np.isfinite(scale) & (scale > 0)):
            return f"the {what} have a scale that is not positive and finite"

    if features.dtype != weights.dtype:
        return f"{features.dtype} features with {weights.dtype} weights"
    return None


def _evaluate_constant(value: ir.Value) -> Array | None:
    """The value if no graph input feeds it, evaluated by ONNX's reference evaluator."""
    if value.const_value is not None:
        return value.const_value.numpy()
    node = value.producer()
    if node is None or node.domain not in ("", "ai.onnx"):
        return None
    inputs = {v.name: _evaluate_constant(v) for v in node.inputs if v is not None}
    if any(array is None for array in inputs.values()):
        return None
    opsets = dict(node.graph.opset_imports)
    outputs = ReferenceEvaluator(ir.serde.serialize_node(node), opsets=opsets).run(None, inputs)
    return np.asarray(outputs[value.index()])


def _add_initializer(conv: ir.Node, role: str, array: Array) -> ir.Value:
    """Add an initializer named after the node's output and the operand's role."""
    graph = conv.graph
    names = {value.name for value in (*graph.inputs, *graph.initializers.values())}
    names.update(output.name for node in graph for output in node.outputs)
    name = f"{conv.outputs[0].name}_{role}"
    while name in names:
        name += "_"
    value = ir.Value(name=name, const_value=ir.tensor(np.ascontiguousarray(array), name=name))
    conv.graph.register_initializer(value)
    return value


def _replace_input(conv: ir.Node, index: int, value: ir.Value) -> None:
    """Point an input of ``conv`` at another value; remove what only the old one fed."""
    old = conv.inputs[index]
    conv.replace_input_with(index, value)
    _remove_if_unused(conv.graph, [old])


def _remove_if_unused(graph: ir.Graph, values: list[ir.Value | None]) -> None:
    """Remove the initializers and nodes behind values nothing reads, and what only they read."""
    stack = list(values)
    while stack:
        value = stack.pop()
        if value is None or value.uses() or value.is_graph_output() or value.is_graph_input():
            continue
        producer = value.producer()
        if producer is None:
            if graph.initializers.get(value.name) is value:
                graph.initializers.pop(value.name)
        elif producer.graph is graph and not any(
            output.uses() or output.is_graph_output() for output in producer.outputs
        ):
            stack.extend(producer.inputs)  # before the removal, which clears them
            graph.remove(producer, safe=True)


def _find_only_consumer(value: ir.Value, op_type: str) -> ir.Node | None:
    """The node that reads a value, if it is an ``op_type`` and the only reader."""
    consumers = value.consumers()
    if len(consumers) != 1 or value.is_graph_output() or consumers[0].op_type != op_type:
        return None
    return consumers[0]


def _fuse_into(conv: ir.Node, node: ir.Node) -> None:
    """Remove a node behind ``conv``; ``conv`` writes that node's output instead."""
    output, removed, inputs = conv.outputs[0], node.outputs[0], list(node.inputs)
    removed.replace_all_uses_with(output, replace_graph_outputs=True)
    conv.graph.remove(node, safe=True)
    output.name, output.type, output.shape = removed.name, removed.type, removed.shape
    _remove_if_unused(conv.graph, inputs)


def _set_floats(node: ir.Node, name: str, values: Float[np.ndarray, " n"] | list[float]) -> None:
    floats = [float(value) for value in np.asarray(values, dtype=np.float32)]
    node.attributes[name] = ir.AttrFloat32s(name, floats)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    fuse_file(sys.argv[1], sys.argv[2])
