# SPDX-License-Identifier: Apache-2.0
"""Conversion between spconv and t4sparse.torch layers.

Both libraries take the same constructor arguments for a submanifold layer,
store the weight as KRSC ``[out, k, k, k, in]`` under the same parameter names,
and cache their index under ``indice_key``, so layers convert in either
direction with their parameters:

* :func:`convert` replaces every ``spconv.SubMConv3d`` under a module with
  :class:`t4sparse.torch.SubMConv3d`;
* :func:`to_spconv` replaces every :class:`t4sparse.torch.SubMConv3d` with
  ``spconv.SubMConv3d``.

spconv's strided and inverse layers have no counterpart: converting one raises,
or with ``on_unsupported="skip"`` leaves it in place and warns.

Only :func:`to_spconv_layer` imports spconv, so this module loads without it.
"""

from __future__ import annotations

import warnings
from typing import Literal

from torch import nn

from .modules import SparseTensor, SubMConv3d

# spconv's name for SparseTensor, for code written against spconv.
SparseConvTensor = SparseTensor

OnUnsupported = Literal["raise", "skip"]


def is_spconv_subm_conv(module: nn.Module) -> bool:
    """Whether ``module`` is an ``spconv.SubMConv3d``, without importing spconv.

    Duck-typed on ``subm``, ``indice_key`` and a 5-D KRSC weight, so it works
    across spconv versions.
    """
    return (
        type(module).__name__ == "SubMConv3d"
        and getattr(module, "subm", False)
        and hasattr(module, "indice_key")
        and getattr(module, "weight", None) is not None
        and module.weight.dim() == 5
        and not isinstance(module, SubMConv3d)
    )


def is_spconv_conv(module: nn.Module) -> bool:
    """Whether ``module`` is any spconv convolution layer (``SparseConvolution``)."""
    return any(klass.__name__ == "SparseConvolution" for klass in type(module).__mro__)


def from_spconv(layer: nn.Module) -> SubMConv3d:
    """A :class:`SubMConv3d` with ``layer``'s arguments and its parameters.

    Raises ``NotImplementedError`` for a layer the library does not implement
    (a stride, padding, dilation or group count other than the submanifold
    default, or a strided/inverse layer), naming what was asked for.
    """
    if not is_spconv_subm_conv(layer):
        raise NotImplementedError(
            f"t4sparse.torch: cannot convert {type(layer).__name__}; only spconv.SubMConv3d "
            "(stride 1, no padding, no dilation) has a counterpart in this library"
        )
    ours = SubMConv3d(
        layer.in_channels,
        layer.out_channels,
        layer.kernel_size,
        layer.stride,
        layer.padding,
        layer.dilation,
        layer.groups,
        bias=layer.bias is not None,
        indice_key=layer.indice_key,
        algo=getattr(layer, "algo", None),
        fp32_accum=getattr(layer, "fp32_accum", None),
        name=getattr(layer, "name", None),
    )
    ours.weight = layer.weight
    ours.bias = layer.bias
    return ours


def to_spconv_layer(layer: SubMConv3d, **spconv_kwargs) -> nn.Module:
    """An ``spconv.SubMConv3d`` with ``layer``'s arguments and its parameters.

    ``spconv_kwargs`` (``algo``, ``fp32_accum``, ``name``, ...) go to spconv's
    constructor and override the hints the layer carries. Needs spconv.
    """
    import spconv.pytorch as spconv

    kwargs = {
        "algo": layer.algo,
        "fp32_accum": layer.fp32_accum,
        "name": layer.name,
        "large_kernel_fast_algo": layer.large_kernel_fast_algo,
    }
    kwargs.update(spconv_kwargs)
    theirs = spconv.SubMConv3d(
        layer.in_channels,
        layer.out_channels,
        layer.kernel_size,
        layer.stride,
        layer.padding,
        layer.dilation,
        layer.groups,
        bias=layer.bias is not None,
        indice_key=layer.indice_key,
        **kwargs,
    )
    theirs.weight = layer.weight
    theirs.bias = layer.bias
    return theirs


def _unsupported(
    module: nn.Module, name: str, child: nn.Module, exc: Exception, on_unsupported: OnUnsupported
) -> None:
    if on_unsupported == "raise":
        raise NotImplementedError(f"{exc} (layer {name!r} of {type(module).__name__})") from exc
    if on_unsupported != "skip":
        raise ValueError(f"on_unsupported must be 'raise' or 'skip', got {on_unsupported!r}")
    warnings.warn(
        f"t4sparse.torch: layer {name!r} ({type(child).__name__}) left as is: {exc}",
        UserWarning,
        stacklevel=4,
    )


def convert(module: nn.Module, on_unsupported: OnUnsupported = "raise") -> nn.Module:
    """Replace every ``spconv.SubMConv3d`` under ``module`` with :class:`SubMConv3d`.

    In place, parameters carried over, the module returned for chaining. An
    spconv convolution the library cannot replace -- a strided or inverse
    layer, or a submanifold layer with padding, dilation or groups -- raises
    ``NotImplementedError``; with ``on_unsupported="skip"`` it stays and a
    ``UserWarning`` names it.
    """
    for name, child in module.named_children():
        if is_spconv_subm_conv(child) or is_spconv_conv(child):
            try:
                setattr(module, name, from_spconv(child))
            except NotImplementedError as exc:
                _unsupported(module, name, child, exc, on_unsupported)
        else:
            convert(child, on_unsupported)
    return module


def to_spconv(module: nn.Module, **spconv_kwargs) -> nn.Module:
    """Replace every :class:`SubMConv3d` under ``module`` with ``spconv.SubMConv3d``.

    The reverse of :func:`convert`: in place, parameters carried over, the
    module returned. ``spconv_kwargs`` are passed to every spconv layer built.
    Every t4sparse layer has an spconv counterpart.
    """
    for name, child in module.named_children():
        if isinstance(child, SubMConv3d):
            setattr(module, name, to_spconv_layer(child, **spconv_kwargs))
        else:
            to_spconv(child, **spconv_kwargs)
    return module


__all__ = [
    "SparseConvTensor",
    "convert",
    "from_spconv",
    "is_spconv_conv",
    "is_spconv_subm_conv",
    "to_spconv",
    "to_spconv_layer",
]
