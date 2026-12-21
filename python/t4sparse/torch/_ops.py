# SPDX-License-Identifier: Apache-2.0
"""Autograd for submanifold convolution on the library's kernels.

A training step runs three GEMMs:

* the forward pass, on the forward kernel;
* the input gradient, also on the forward kernel: the pairs table is symmetric
  under ``(row, tap) -> (neighbour, kv - 1 - tap)``, so it is the convolution
  with the taps reversed and the weight's channel axes swapped;
* the weight gradient, on the weight-gradient kernel (``t4sparse/train.hpp``),
  which accumulates and returns fp32, so under ``torch.autocast`` an fp32 master
  weight receives a gradient never rounded to 16 bits.

:func:`conv_reference` and :func:`weight_grad_reference` are plain-PyTorch
formulations, used for layers no kernel fits and by the tests.
"""

from __future__ import annotations

import math
import os
import warnings
from dataclasses import dataclass, field

import torch
from torch.nn import functional as F

from . import _export, _native

Tensor = torch.Tensor


# --- the rulebook ---------------------------------------------------------------


@dataclass
class Rulebook:
    """The library's index for one coordinate set, as four device tensors.

    ``pairs_kernel[k, m]`` is the input row the *mask-sorted* output row ``m``
    gathers at tap ``k``, or -1. ``mask_argsort[m]`` is the natural row that
    sits at sorted position ``m``. The other two are the per-point and per-tile
    tap masks the kernels skip work with.
    """

    point_mask: Tensor
    mask_argsort: Tensor
    tile_mask: Tensor
    pairs_kernel: Tensor
    kernel_size: tuple[int, int, int]
    _inverse: Tensor | None = field(default=None, repr=False)

    @staticmethod
    def build(indices: Tensor, spatial_shape, batch_size: int, kernel_size) -> "Rulebook":
        """Build from spconv-layout ``indices`` ([N, 4] int32, batch index first)."""
        ks = _triple(kernel_size)
        if indices.shape[0] == 0:  # nothing to index; the library wants at least one point
            e = torch.empty(0, dtype=torch.int32, device=indices.device)
            return Rulebook(e, e, e, e.view(math.prod(ks), 0), kernel_size=ks)
        tensors = _native.build_rulebook(
            indices.int().contiguous(), [int(s) for s in spatial_shape], int(batch_size), list(ks)
        )
        return Rulebook(*tensors, kernel_size=ks)

    @property
    def num_points(self) -> int:
        return self.mask_argsort.numel()

    @property
    def padded_m(self) -> int:
        return self.pairs_kernel.shape[1]

    @property
    def kernel_volume(self) -> int:
        return self.pairs_kernel.shape[0]

    @property
    def inverse_argsort(self) -> Tensor:
        """Sorted position of each natural row; the un-permutation."""
        if self._inverse is None:
            inv = torch.empty_like(self.mask_argsort)
            inv[self.mask_argsort.long()] = torch.arange(
                self.num_points, device=inv.device, dtype=inv.dtype
            )
            self._inverse = inv
        return self._inverse

    @property
    def padded_argsort(self) -> Tensor:
        """mask_argsort extended to padded_m rows with -1, so a gather through it
        lands in sorted row order with the padding rows zeroed."""
        pad = self.padded_m - self.num_points
        return torch.cat([self.mask_argsort, self.mask_argsort.new_full((pad,), -1)])

    @property
    def tensors(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        return self.point_mask, self.mask_argsort, self.tile_mask, self.pairs_kernel


def _triple(kernel_size) -> tuple[int, int, int]:
    if isinstance(kernel_size, int):
        return (kernel_size,) * 3
    ks = tuple(int(k) for k in kernel_size)
    if len(ks) != 3:
        raise ValueError(f"kernel_size must be an int or three ints, got {kernel_size}")
    return ks


def rulebook_for(x, indice_key: str | None, kernel_size) -> Rulebook:
    """The rulebook for sparse tensor ``x``, built once per ``indice_key``.

    ``x`` is anything with ``indices``, ``spatial_shape``, ``batch_size`` and an
    ``indice_dict``: spconv's ``SparseConvTensor`` or
    :class:`t4sparse.torch.SparseTensor`. The cache lives in ``indice_dict``, as
    in spconv, and travels through ``replace_feature``. Layers sharing a key must
    all be t4sparse layers.

    While ``torch.onnx.export`` traces, the rulebook is a SubMRulebook node and
    its tensors are that node's outputs.

    Raises:
        TypeError: the key holds an object that is not a :class:`Rulebook`.
    """
    ks = _triple(kernel_size)
    cache = getattr(x, "indice_dict", None)
    if indice_key is not None and cache is not None:
        rb = cache.get(indice_key)
        if rb is not None and not isinstance(rb, Rulebook):
            raise TypeError(
                f"indice_key {indice_key!r} holds a {type(rb).__module__}.{type(rb).__qualname__}, "
                "built by another sparse convolution library; the layers that share an "
                "indice_key must all run on one library"
            )
        if rb is not None and rb.kernel_size == ks:
            # Reused when the point count matches; during export it is symbolic and
            # a key's rulebook always fits.
            if _export.exporting() or rb.num_points == x.indices.shape[0]:
                return rb
    if _export.exporting():
        spatial_shape = [int(s) for s in x.spatial_shape]
        rb = Rulebook(*_export.rulebook(x.indices, spatial_shape, list(ks)), kernel_size=ks)
    else:
        rb = Rulebook.build(x.indices, x.spatial_shape, x.batch_size, ks)
    if indice_key is not None and cache is not None:
        cache[indice_key] = rb
    return rb


# --- kernel choice --------------------------------------------------------------

# One measured kernel per layer shape, point-count bucket and device; the first
# call for a key times every candidate and synchronises. T4SPARSE_TUNE=0 uses
# the library's shape heuristic instead.
_TUNED: dict[tuple, int] = {}
_TUNE = os.environ.get("T4SPARSE_TUNE", "1") != "0"


def kernel_for(features: Tensor, weight: Tensor, rb: Rulebook) -> int:
    key = (
        features.dtype,
        features.shape[1],
        weight.shape[0],
        rb.kernel_volume,
        rb.num_points.bit_length(),
        features.device.index,
    )
    kid = _TUNED.get(key)
    if kid is None:
        kid = _native.measure(features, weight, *rb.tensors)[0] if _TUNE else -1
        _TUNED[key] = kid
    return kid


_HAS_KERNEL: dict[tuple, bool] = {}


def has_kernel(c_in: int, c_out: int, kernel_size, dtype: torch.dtype) -> bool:
    key = (c_in, c_out, _triple(kernel_size), dtype)
    if key not in _HAS_KERNEL:
        _HAS_KERNEL[key] = bool(_native.has_kernel(c_in, c_out, list(key[2]), dtype))
    return _HAS_KERNEL[key]


# Channel widths a layer can be zero-padded to: every tile is a multiple of 32 on
# both channel axes. The registry decides which of them this build runs.
_PAD_CANDIDATES = range(32, 1025, 32)
_PADDED: dict[tuple, tuple[int, int] | None] = {}


def padded_widths(c_in: int, c_out: int, kernel_size, dtype: torch.dtype) -> tuple[int, int] | None:
    """The channel widths the kernels run this layer at, or ``None`` when no kernel can.

    ``(c_in, c_out)`` itself when the forward and the weight-gradient kernels
    take the layer as it is; otherwise the smallest ``(c_in', c_out')`` with
    ``c_in' >= c_in`` and ``c_out' >= c_out`` that both take, and
    :func:`subm_conv` zero-pads the operands to it. ``None`` -- an fp32 dtype,
    a kernel size no tile covers, or widths past every tile -- means the layer
    runs through :func:`conv_reference`.
    """
    key = (int(c_in), int(c_out), _triple(kernel_size), dtype)
    if key in _PADDED:
        return _PADDED[key]

    def fits(ci: int, co: int) -> bool:
        return has_kernel(ci, co, key[2], dtype) and has_weight_grad_kernel(ci, co, dtype)

    found = None
    if fits(c_in, c_out):
        found = (int(c_in), int(c_out))
    elif has_kernel(32, 32, key[2], dtype) or has_kernel(64, 64, key[2], dtype):
        found = next(
            (
                (ci, co)
                for ci in _PAD_CANDIDATES
                if ci >= c_in
                for co in _PAD_CANDIDATES
                if co >= c_out and fits(ci, co)
            ),
            None,
        )
    _PADDED[key] = found
    return found


# --- the plain-PyTorch pieces ---------------------------------------------------


def gather(features: Tensor, pairs: Tensor) -> Tensor:
    """``features`` at ``pairs`` ([kv, M] rows), zero where the pair is -1."""
    idx = pairs.reshape(-1).long()
    g = features.index_select(0, idx.clamp_min(0)).view(*pairs.shape, features.shape[1])
    return g.masked_fill((idx < 0).view(*pairs.shape, 1), 0)


def conv_reference(features: Tensor, weight: Tensor, rb: Rulebook) -> Tensor:
    """The convolution as gather-and-matmul, one tap at a time. Differentiable.

    Runs layers no kernel fits, and is the tests' reference.
    """
    c_out = weight.shape[0]
    w = weight.reshape(c_out, rb.kernel_volume, -1)  # [c_out, kv, c_in]
    out = None
    for k in range(rb.kernel_volume):
        part = gather(features, rb.pairs_kernel[k : k + 1])[0] @ w[:, k, :].t()
        out = part if out is None else out + part
    return out[: rb.num_points].index_select(0, rb.inverse_argsort.long())


def weight_grad_reference(
    features: Tensor, grad_out: Tensor, rb: Rulebook, chunk_bytes: int = 256 << 20
) -> Tensor:
    """dL/dW [c_out, kv, c_in] = sum over rows of grad_out^T x gathered features,
    in plain PyTorch. Runs layers no kernel fits, and is the tests' reference.

    One GEMM per chunk of taps, with the taps folded into N, so the reduction over
    all rows is a single cuBLAS call.
    """
    n, c_out = grad_out.shape
    c_in, m = features.shape[1], rb.padded_m
    if (c_out * grad_out.element_size()) % 16 == 0:
        go = _native.gather_rows(
            grad_out, rb.padded_argsort
        )  # into sorted row order, padding zeroed
    else:
        go = grad_out.new_zeros(m, c_out)
        go[:n] = grad_out.index_select(0, rb.mask_argsort.long())
    gw = grad_out.new_empty(c_out, rb.kernel_volume, c_in)
    taps = max(1, chunk_bytes // (m * c_in * features.element_size()))
    for k0 in range(0, rb.kernel_volume, taps):
        idx = rb.pairs_kernel[k0 : k0 + taps].t().contiguous()  # [M, t]: taps fold into N
        t = idx.shape[1]
        g = (
            _native.gather_rows(features, idx)
            if (c_in * features.element_size()) % 16 == 0
            else gather(features, idx.t()).transpose(0, 1)
        )
        gw[:, k0 : k0 + t] = (go.t() @ g.reshape(m, t * c_in)).view(c_out, t, c_in)
    return gw


_HAS_WG_KERNEL: dict[tuple, bool] = {}


def has_weight_grad_kernel(c_in: int, c_out: int, dtype: torch.dtype) -> bool:
    key = (c_in, c_out, dtype)
    if key not in _HAS_WG_KERNEL:
        _HAS_WG_KERNEL[key] = bool(_native.has_weight_grad_kernel(c_in, c_out, dtype))
    return _HAS_WG_KERNEL[key]


_WARNED_NONDETERMINISTIC = False


def _weight_grad_split() -> int:
    """The weight-gradient split: 0 (fp32 atomics, not bit-reproducible) unless
    PyTorch's deterministic mode asks for 1 (serial, exact); warn-only mode keeps
    0 and warns once."""
    global _WARNED_NONDETERMINISTIC
    if not torch.are_deterministic_algorithms_enabled():
        return 0
    if not torch.is_deterministic_algorithms_warn_only_enabled():
        return 1
    if not _WARNED_NONDETERMINISTIC:
        _WARNED_NONDETERMINISTIC = True
        warnings.warn(
            "t4sparse.torch: the weight gradient reduces with fp32 atomics and is "
            "not deterministic; use torch.use_deterministic_algorithms(True) "
            "without warn_only for a serial, reproducible reduction",
            stacklevel=3,
        )
    return 0


def weight_grad(features: Tensor, grad_out: Tensor, rb: Rulebook) -> Tensor:
    """dL/dW as fp32 [c_out, kv, c_in], by the library's kernel where one fits."""
    if features.is_cuda and has_weight_grad_kernel(
        features.shape[1], grad_out.shape[1], features.dtype
    ):
        return _native.weight_grad(features, grad_out, *rb.tensors, _weight_grad_split(), -1)
    return weight_grad_reference(features, grad_out, rb).float()


# --- autograd -------------------------------------------------------------------


class _SubMConv(torch.autograd.Function):
    """Casts to the compute dtype inside, so the fp32 weight gradient reaches an
    fp32 master weight unrounded. The input gradient is in the compute dtype."""

    @staticmethod
    def forward(ctx, features: Tensor, weight: Tensor, rb: Rulebook, dtype: torch.dtype) -> Tensor:
        features = features.to(dtype).contiguous()
        w = weight.to(dtype).contiguous()
        ctx.rb = rb
        ctx.weight_dtype = weight.dtype
        ctx.save_for_backward(features, w)
        return _native.implicit_gemm(features, w, *rb.tensors, kernel_for(features, w, rb))

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        features, w = ctx.saved_tensors
        rb: Rulebook = ctx.rb
        grad_out = grad_out.contiguous()
        grad_in = grad_w = None
        if ctx.needs_input_grad[0]:
            # The transposed convolution: taps reversed, channel axes swapped.
            wt = w.flip(1, 2, 3).permute(4, 1, 2, 3, 0).contiguous()
            grad_in = _native.implicit_gemm(grad_out, wt, *rb.tensors, kernel_for(grad_out, wt, rb))
        if ctx.needs_input_grad[1]:
            grad_w = weight_grad(features, grad_out, rb).view(w.shape).to(ctx.weight_dtype)
        return grad_in, grad_w, None, None


_WARNED_REFERENCE: set[tuple] = set()


def _warn_reference(c_in: int, c_out: int, kernel_size, dtype: torch.dtype) -> None:
    key = (c_in, c_out, kernel_size, dtype)
    if key in _WARNED_REFERENCE:
        return
    _WARNED_REFERENCE.add(key)
    why = (
        "the kernels take fp16 and bf16 operands only; run the layer under "
        "torch.autocast('cuda', dtype=torch.bfloat16) (or float16) for the kernels, or "
        "leave it in fp32 on purpose and silence this warning"
        if dtype == torch.float32
        else "no compiled kernel covers this kernel size and channel width, even zero-padded"
    )
    warnings.warn(
        f"t4sparse.torch: a {c_in}->{c_out} submanifold convolution with kernel "
        f"{kernel_size} in {str(dtype).removeprefix('torch.')} runs through the "
        f"plain-PyTorch reference, which is slow and keeps the gathered [N, "
        f"{math.prod(kernel_size)}, {c_in}] tensor alive for backward: {why}",
        UserWarning,
        stacklevel=4,
    )


def subm_conv(features: Tensor, weight: Tensor, bias: Tensor | None, rb: Rulebook) -> Tensor:
    """Submanifold convolution of ``features`` ([N, c_in]) with KRSC ``weight``.

    Under ``torch.autocast`` the operands run in the autocast dtype and an fp32
    weight receives an fp32 gradient. Bias is added in PyTorch.

    A layer whose channel widths divide no kernel tile is zero-padded to the
    widths :func:`padded_widths` names and sliced back; the gradients of the
    true parameters are exact. A layer no kernel can run (fp32 operands outside
    autocast, or a kernel size no tile covers) runs :func:`conv_reference`, with
    a ``UserWarning`` once per layer shape.

    While ``torch.onnx.export`` traces, this writes a SubMConv node instead.
    """
    if _export.exporting():
        return _export.subm_conv(features, weight, bias, *rb.tensors)
    if features.shape[0] == 0:
        out = features.new_zeros(0, weight.shape[0])
    else:
        c_in, c_out = features.shape[1], weight.shape[0]
        dt = features.dtype
        if torch.is_autocast_enabled("cuda") and features.is_cuda:
            dt = torch.get_autocast_dtype("cuda")
        widths = padded_widths(c_in, c_out, rb.kernel_size, dt) if features.is_cuda else None
        if widths is not None:
            pi, po = widths
            if pi != c_in:
                features = F.pad(features, (0, pi - c_in))
            if (pi, po) != (c_in, c_out):
                weight = F.pad(weight, (0, pi - c_in, 0, 0, 0, 0, 0, 0, 0, po - c_out))
            out = _SubMConv.apply(features.contiguous(), weight, rb, dt)
            if po != c_out:
                out = out[:, :c_out]
        else:
            if features.is_cuda:
                _warn_reference(c_in, c_out, rb.kernel_size, dt)
            with torch.autocast("cuda", enabled=False):
                out = conv_reference(features, weight.to(features.dtype).contiguous(), rb)
    if bias is not None:
        out = out + bias.to(out.dtype)
    return out
