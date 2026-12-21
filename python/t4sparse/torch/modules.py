# SPDX-License-Identifier: Apache-2.0
"""``nn.Module`` faces: a drop-in for ``spconv.SubMConv3d`` and its sparse tensor."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from ._ops import Rulebook, _triple, rulebook_for, subm_conv


class SparseTensor:
    """Minimal sparse tensor for :class:`SubMConv3d`, interchangeable with spconv's
    ``SparseConvTensor``: the same fields, ``replace_feature`` and positional
    constructor order. spconv's tuning keywords (``grid``, ``voxel_num``,
    ``benchmark``, ...) are not accepted.
    """

    def __init__(
        self,
        features: torch.Tensor,
        indices: torch.Tensor,
        spatial_shape,
        batch_size: int,
        indice_dict: dict[str, Any] | None = None,
    ):
        self.features = features
        self.indices = indices
        self.spatial_shape = [int(s) for s in spatial_shape]
        self.batch_size = int(batch_size)
        self.indice_dict: dict[str, Any] = {} if indice_dict is None else indice_dict

    def replace_feature(self, features: torch.Tensor) -> "SparseTensor":
        return SparseTensor(
            features, self.indices, self.spatial_shape, self.batch_size, self.indice_dict
        )


def _spconv_arg(name: str, value, required: tuple[int, int, int]) -> tuple[int, int, int]:
    """``value`` as a triple; raises ``NotImplementedError`` unless it equals
    ``required``."""
    got = _triple(value)
    if got != required:
        raise NotImplementedError(
            f"t4sparse.torch.SubMConv3d: {name}={value!r} is not supported; the library "
            f"implements submanifold convolutions with {name}={required[0]} only"
        )
    return got


class SubMConv3d(nn.Module):
    """Submanifold 3-D sparse convolution with spconv's weight layout and call.

    ``weight`` is KRSC, ``[out_channels, k, k, k, in_channels]``, so an spconv
    state dict loads unchanged. ``forward`` takes and returns a sparse tensor
    (spconv's or :class:`SparseTensor`) and caches the rulebook on it under
    ``indice_key``, so the layers of a stage sharing a key build it once.

    The constructor has ``spconv.SubMConv3d``'s signature and the module carries
    its attributes (``stride``, ``padding``, ``dilation``, ``groups``, ``subm``,
    ``transposed``, ...). Only stride 1, no padding, no dilation and one group are
    implemented; anything else raises ``NotImplementedError``. spconv's tuning
    hints (``algo``, ``fp32_accum``, ``large_kernel_fast_algo``, ``name``) are
    stored and have no effect: kernels are chosen by the library and accumulate
    in fp32.

    Channel widths no kernel tile divides are zero-padded and sliced back, see
    :func:`t4sparse.torch.padded_widths`. A layer no kernel can run uses a
    plain-PyTorch gather-and-matmul, with a ``UserWarning`` once per layer shape.
    """

    ndim = 3
    subm = True
    transposed = False
    inverse = False
    conv1x1 = False
    output_padding = (0, 0, 0)

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size=3,
        stride=1,
        padding=0,
        dilation=1,
        groups: int = 1,
        bias: bool = True,
        indice_key: str | None = None,
        algo=None,
        fp32_accum: bool | None = None,
        large_kernel_fast_algo: bool = False,
        name: str | None = None,
    ):
        super().__init__()
        self.in_channels, self.out_channels = int(in_channels), int(out_channels)
        self.kernel_size = _triple(kernel_size)
        self.stride = _spconv_arg("stride", stride, (1, 1, 1))
        self.padding = _spconv_arg("padding", padding, (0, 0, 0))
        self.dilation = _spconv_arg("dilation", dilation, (1, 1, 1))
        if int(groups) != 1:
            raise NotImplementedError(
                f"t4sparse.torch.SubMConv3d: groups={groups!r} is not supported; the library "
                "implements groups=1 only"
            )
        self.groups = 1
        self.indice_key = indice_key
        self.algo = algo
        self.fp32_accum = fp32_accum
        self.large_kernel_fast_algo = bool(large_kernel_fast_algo)
        self.name = name
        self.weight = nn.Parameter(
            torch.empty(self.out_channels, *self.kernel_size, self.in_channels)
        )
        self.bias = nn.Parameter(torch.empty(self.out_channels)) if bias else None
        self.reset_parameters()

    @property
    def weight_shape(self) -> list[int]:
        return list(self.weight.shape)

    def reset_parameters(self) -> None:
        # nn.Conv's scheme; with this layout fan_in comes out as kv * in_channels.
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            bound = 1 / math.sqrt(self.in_channels * math.prod(self.kernel_size))
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        rb = rulebook_for(x, self.indice_key, self.kernel_size)
        return x.replace_feature(subm_conv(x.features, self.weight, self.bias, rb))

    def extra_repr(self) -> str:
        return (
            f"{self.in_channels}, {self.out_channels}, kernel_size={self.kernel_size}, "
            f"bias={self.bias is not None}, indice_key={self.indice_key!r}"
        )


__all__ = ["Rulebook", "SparseTensor", "SubMConv3d"]
