# SPDX-License-Identifier: Apache-2.0
"""ONNX export: the two nodes of the TensorRT plugin.

    SubMRulebook(indices) -> pairs, point_mask, mask_argsort, tile_mask
    SubMConv(features, weight, pairs, point_mask, mask_argsort, tile_mask, bias) -> features

``torch.onnx.export`` reaches this module through :func:`t4sparse.torch.rulebook_for`
and :func:`t4sparse.torch.subm_conv`. The dynamo exporter traces without data and
takes the nodes from ``torch.onnx.ops``. The TorchScript exporter (``dynamo=False``)
traces real tensors, so there each node is an ``autograd.Function``: ``forward``
computes the values and ``symbolic`` names the node.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
from jaxtyping import Float, Int32
from torch import Tensor
from torch.autograd.function import FunctionCtx

from .. import _native as _lib
from . import _ops  # a module import: _ops imports this module too

if TYPE_CHECKING:
    from torch.onnx._internal.torchscript_exporter.jit_utils import GraphContext

DOMAIN = "jp.tier4.t4sparse"
VERSION = 1
RULEBOOK = f"{DOMAIN}::SubMRulebook"
CONV = f"{DOMAIN}::SubMConv"
# Every kernel tile is a multiple of this on both channel axes. Training zero-pads a layer
# to fit; the plugin does not.
CHANNEL_TILE = 32

Indices = Int32[Tensor, "points 4"]
Pairs = Int32[Tensor, "k0 k1 k2 padded_points"]
PointMask = Int32[Tensor, "points 1"]
MaskArgsort = Int32[Tensor, " points"]
TileMask = Int32[Tensor, " tiles"]
Features = Float[Tensor, "points c_in"]
Weight = Float[Tensor, "c_out k0 k1 k2 c_in"]
Bias = Float[Tensor, " c_out"]
Output = Float[Tensor, "points c_out"]


def exporting() -> bool:
    """Whether an ONNX export is tracing the caller."""
    return torch.onnx.is_in_onnx_export()


def rulebook(
    indices: Indices, spatial_shape: list[int], kernel_size: list[int]
) -> tuple[PointMask, MaskArgsort, TileMask, Pairs]:
    """Write a SubMRulebook node.

    Args:
        indices: Voxel coordinates, batch index first.
        spatial_shape: Extent of the voxel grid per axis.
        kernel_size: Extent of the kernel per axis.

    Returns:
        The node's outputs, in the order of ``Rulebook``'s fields.
    """
    if torch.compiler.is_exporting():
        node = _dynamo_rulebook
    else:
        node = _RulebookNode.apply
    pairs, point_mask, mask_argsort, tile_mask = node(indices, spatial_shape, kernel_size)
    return point_mask, mask_argsort, tile_mask, pairs


def subm_conv(
    features: Features,
    weight: Weight,
    bias: Bias | None,
    point_mask: PointMask,
    mask_argsort: MaskArgsort,
    tile_mask: TileMask,
    pairs: Pairs,
) -> Output:
    """Write a SubMConv node.

    Args:
        features: Input features.
        weight: Kernel weights.
        bias: Bias; the node always has one, so ``None`` exports zeros.
        point_mask: Output of :func:`rulebook`.
        mask_argsort: Output of :func:`rulebook`.
        tile_mask: Output of :func:`rulebook`.
        pairs: Output of :func:`rulebook`.

    Returns:
        The node's output features.

    Raises:
        ValueError: If a channel count is not a multiple of ``CHANNEL_TILE``, so that no
            TensorRT kernel takes the layer.
    """
    # While tracing, ``weight.shape`` holds tensors.
    c_out, *kernel_size, c_in = (int(size) for size in weight.shape)
    if c_in % CHANNEL_TILE or c_out % CHANNEL_TILE:
        raise ValueError(
            f"SubMConv3d({c_in}, {c_out}, kernel_size={tuple(kernel_size)}) is not supported in "
            f"inference. Channel counts have to be multiples of {CHANNEL_TILE}"
        )
    if bias is None:
        bias = weight.new_zeros(weight.shape[0])
    if torch.compiler.is_exporting():
        node = _dynamo_conv
    else:
        node = _ConvNode.apply
    return node(features, weight, pairs, point_mask, mask_argsort, tile_mask, bias)


def _dynamo_rulebook(
    indices: Indices, spatial_shape: list[int], kernel_size: list[int]
) -> tuple[Pairs, PointMask, MaskArgsort, TileMask]:
    """Declare the node and the shapes of its outputs to ``torch.onnx.ops``."""
    points = indices.shape[0]
    pad_rows = _lib.pad_rows()
    padded_points = (points + pad_rows - 1) // pad_rows * pad_rows
    output_shapes = [
        [*kernel_size, padded_points],
        [points, 1],
        [points],
        [padded_points // _lib.mask_rows()],
    ]
    outputs = torch.onnx.ops.symbolic_multi_out(
        RULEBOOK,
        [indices],
        {"kernel_size": kernel_size, "spatial_shape": spatial_shape},
        dtypes=[torch.int32] * 4,
        shapes=output_shapes,
        version=VERSION,
    )
    # torch.onnx.ops returns CPU tensors whatever the device of its inputs.
    return tuple(output.to(indices.device) for output in outputs)


def _dynamo_conv(
    features: Features,
    weight: Weight,
    pairs: Pairs,
    point_mask: PointMask,
    mask_argsort: MaskArgsort,
    tile_mask: TileMask,
    bias: Bias,
) -> Output:
    """Declare the node and the shape of its output to ``torch.onnx.ops``."""
    output = torch.onnx.ops.symbolic(
        CONV,
        [features, weight, pairs, point_mask, mask_argsort, tile_mask, bias],
        {"activation": "none", "act_alpha": 0.0},
        dtype=features.dtype,
        shape=[features.shape[0], weight.shape[0]],
        version=VERSION,
    )
    return output.to(features.device)


def _values_only(forward: Callable[..., Tensor | tuple[Tensor, ...]]) -> staticmethod:
    """Silence the tracer inside ``forward``.

    ``forward`` only computes values for the trace to continue with; the node
    comes from ``symbolic``, so what the tracer says about ``forward`` is noise.

    Args:
        forward: The ``forward`` of an ``autograd.Function``.

    Returns:
        ``forward`` as a static method without tracer warnings.
    """

    def quiet(*args: FunctionCtx | Tensor | list[int]) -> Tensor | tuple[Tensor, ...]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", torch.jit.TracerWarning)
            return forward(*args)

    return staticmethod(quiet)


class _RulebookNode(torch.autograd.Function):
    """SubMRulebook for the TorchScript exporter."""

    @_values_only
    def forward(
        ctx: FunctionCtx, indices: Indices, spatial_shape: list[int], kernel_size: list[int]
    ) -> tuple[Pairs, PointMask, MaskArgsort, TileMask]:
        """Build the rulebook and return it in the node's layout."""
        device = indices.device
        # Detached, or the tracer records the casts below as graph nodes. Built on the GPU
        # even when the model is traced on the CPU.
        indices = indices.detach().cuda()
        batch_size = int(indices[:, 0].max()) + 1
        rb = _ops.Rulebook.build(indices, spatial_shape, batch_size, kernel_size)
        pairs = rb.pairs_kernel.view(*kernel_size, -1)
        point_mask = rb.point_mask.view(-1, 1)
        outputs = (pairs, point_mask, rb.mask_argsort, rb.tile_mask)
        return tuple(output.to(device) for output in outputs)

    @staticmethod
    def symbolic(
        g: GraphContext, indices: torch.Value, spatial_shape: list[int], kernel_size: list[int]
    ) -> tuple[torch.Value, ...]:
        """Name the node for the exporter."""
        return g.op(
            RULEBOOK, indices, kernel_size_i=kernel_size, spatial_shape_i=spatial_shape, outputs=4
        )


class _ConvNode(torch.autograd.Function):
    """SubMConv for the TorchScript exporter."""

    @_values_only
    def forward(
        ctx: FunctionCtx,
        features: Features,
        weight: Weight,
        pairs: Pairs,
        point_mask: PointMask,
        mask_argsort: MaskArgsort,
        tile_mask: TileMask,
        bias: Bias,
    ) -> Output:
        """Run the plain-PyTorch reference on the node's inputs."""
        # While tracing, ``pairs.shape`` holds tensors; Rulebook wants ints.
        kernel_size = tuple(int(k) for k in pairs.shape[:3])
        rb = _ops.Rulebook(
            point_mask=point_mask.view(-1),
            mask_argsort=mask_argsort,
            tile_mask=tile_mask,
            pairs_kernel=pairs.view(math.prod(kernel_size), -1),
            kernel_size=kernel_size,
        )
        output = _ops.conv_reference(features, weight.to(features.dtype), rb)
        return output + bias.to(features.dtype)

    @staticmethod
    def symbolic(g: GraphContext, *inputs: torch.Value) -> torch.Value:
        """Name the node for the exporter."""
        return g.op(CONV, *inputs, activation_s="none", act_alpha_f=0.0)
