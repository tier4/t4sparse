# SPDX-License-Identifier: Apache-2.0
"""The library's C API as torch-tensor functions.

Allocates through torch, launches on torch's current stream, and checks
device, dtype, contiguity and shape before passing raw pointers to
:mod:`t4sparse._native`.
"""

from __future__ import annotations

import ctypes

import torch

from .. import _native as _core
from .._native import Extents as _Extents, Rulebook as _Rulebook, _i32, _i32x3, check as _check

Tensor = torch.Tensor

# Initialise torch's CUDA first so the library binds to torch's libcudart.
torch.cuda.is_available()
_lib = _core.lib()

mask_rows: int = _lib.t4s_mask_rows()
pad_rows: int = _lib.t4s_pad_rows()

# t4sparse::DataType values of the element types the training kernels take.
_DTYPE = {torch.float16: 1, torch.bfloat16: 2}


def _dtype_code(t: Tensor) -> int:
    try:
        return _DTYPE[t.dtype]
    except KeyError:
        raise TypeError(f"t4sparse: no kernels for {t.dtype}") from None


def _p(t: Tensor) -> int:
    return t.data_ptr()


def _stream(t: Tensor) -> int:
    return torch.cuda.current_stream(t.device).cuda_stream


def _triple(ks) -> _i32x3:
    ks = [int(ks)] * 3 if isinstance(ks, int) else [int(k) for k in ks]
    if len(ks) != 3:
        raise ValueError(f"t4sparse: 3-D only, got kernel_size {ks}")
    return _i32x3(*ks)


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(f"t4sparse: {msg}")


def _rb(
    point_mask: Tensor, mask_argsort: Tensor, tile_mask: Tensor, pairs_kernel: Tensor
) -> _Rulebook:
    _require(
        all(
            t.is_cuda and t.dtype == torch.int32 and t.is_contiguous()
            for t in (point_mask, mask_argsort, tile_mask, pairs_kernel)
        ),
        "the rulebook's four arrays must be contiguous CUDA int32 tensors",
    )
    _require(pairs_kernel.dim() == 2, "pairs_kernel must be [kernel_volume, padded_m]")
    return _Rulebook(
        _p(point_mask),
        _p(mask_argsort),
        _p(tile_mask),
        _p(pairs_kernel),
        mask_argsort.numel(),
        pairs_kernel.shape[0],
        pairs_kernel.shape[1],
    )


def build_rulebook(indices: Tensor, spatial_shape, batch_size: int, kernel_size) -> tuple:
    """index::build for ``indices`` ([N, 4] int32, batch index first, as spconv
    lays them out). Returns (point_mask, mask_argsort, tile_mask,
    pairs_kernel[kv, padded_m])."""
    _require(
        indices.is_cuda
        and indices.dtype == torch.int32
        and indices.dim() == 2
        and indices.shape[1] == 4
        and indices.is_contiguous(),
        "indices must be a contiguous CUDA int32 [N, 4] tensor",
    )
    ks, shape = _triple(kernel_size), _triple(spatial_shape)
    n = indices.shape[0]
    ext = _Extents()
    _check(
        _lib.t4s_index_extents_of(ks, shape, int(batch_size), n, ctypes.byref(ext)),
        "index::extents",
    )
    opts = indices.new_empty(0)
    point_mask = opts.new_empty(ext.point_mask)
    mask_argsort = opts.new_empty(ext.mask_argsort)
    tile_mask = opts.new_empty(ext.tile_mask)
    pairs = opts.new_empty((ks[0] * ks[1] * ks[2], ext.padded_m))
    ws = torch.empty(ext.workspace_bytes, dtype=torch.uint8, device=indices.device)
    rb = _rb(point_mask, mask_argsort, tile_mask, pairs)
    _check(
        _lib.t4s_index_build(
            ks,
            shape,
            int(batch_size),
            _p(indices),
            n,
            ctypes.byref(rb),
            _p(ws),
            ws.numel(),
            _stream(indices),
        ),
        "index::build",
    )
    return point_mask, mask_argsort, tile_mask, pairs


_WORKSPACE: dict[int, Tensor] = {}


def _conv_workspace(device: torch.device) -> Tensor:
    """conv::workspace_size() bytes, allocated once per device and kept."""
    ws = _WORKSPACE.get(device.index)
    if ws is None:
        ws = torch.empty(_lib.t4s_conv_workspace_size(), dtype=torch.uint8, device=device)
        _WORKSPACE[device.index] = ws
    return ws


def _conv_operands(features: Tensor, weight: Tensor) -> tuple[int, int, int, _i32x3]:
    _require(
        features.is_cuda and features.dim() == 2 and features.is_contiguous(),
        "features must be a contiguous CUDA [N, c_in] tensor",
    )
    _require(
        weight.dim() == 5
        and weight.is_contiguous()
        and weight.dtype == features.dtype
        and weight.shape[4] == features.shape[1]
        and weight.device == features.device,
        "weight must be a contiguous KRSC [c_out, k, k, k, c_in] tensor of the features' dtype",
    )
    return (
        _dtype_code(features),
        features.shape[1],
        weight.shape[0],
        _i32x3(weight.shape[1], weight.shape[2], weight.shape[3]),
    )


def implicit_gemm(
    features: Tensor,
    weight: Tensor,
    point_mask: Tensor,
    mask_argsort: Tensor,
    tile_mask: Tensor,
    pairs_kernel: Tensor,
    kernel_id: int = -1,
) -> Tensor:
    """One masked implicit GEMM: out[N, c_out] = conv(features; weight), without
    bias or activation."""
    dt, c_in, c_out, ks = _conv_operands(features, weight)
    rb = _rb(point_mask, mask_argsort, tile_mask, pairs_kernel)
    _require(rb.num_points == features.shape[0], "features have as many rows as the rulebook")
    out = features.new_empty((rb.num_points, c_out))
    ws = _conv_workspace(features.device)
    _check(
        _lib.t4s_implicit_gemm(
            dt,
            c_in,
            c_out,
            ks,
            _p(features),
            _p(weight),
            _p(out),
            ctypes.byref(rb),
            int(kernel_id),
            _p(ws),
            ws.numel(),
            _stream(features),
        ),
        "conv::implicit_gemm",
    )
    return out


def has_kernel(c_in: int, c_out: int, kernel_size, dtype: torch.dtype) -> bool:
    """Whether any compiled kernel runs this layer on this device."""
    code = _DTYPE.get(dtype)
    return code is not None and bool(
        _lib.t4s_has_kernel(code, int(c_in), int(c_out), _triple(kernel_size))
    )


def measure(
    features: Tensor,
    weight: Tensor,
    point_mask: Tensor,
    mask_argsort: Tensor,
    tile_mask: Tensor,
    pairs_kernel: Tensor,
) -> tuple[int, float]:
    """Time every candidate kernel on this problem; returns (kernel_id, us).
    Synchronises."""
    dt, c_in, c_out, ks = _conv_operands(features, weight)
    rb = _rb(point_mask, mask_argsort, tile_mask, pairs_kernel)
    out = features.new_empty((rb.num_points, c_out))
    ws = _conv_workspace(features.device)
    kid, us = _i32(-1), ctypes.c_float(0.0)
    _check(
        _lib.t4s_measure(
            dt,
            c_in,
            c_out,
            ks,
            _p(features),
            _p(weight),
            _p(out),
            ctypes.byref(rb),
            _p(ws),
            ws.numel(),
            ctypes.byref(kid),
            ctypes.byref(us),
            _stream(features),
        ),
        "tune::measure",
    )
    return kid.value, us.value


def weight_grad(
    features: Tensor,
    grad_out: Tensor,
    point_mask: Tensor,
    mask_argsort: Tensor,
    tile_mask: Tensor,
    pairs_kernel: Tensor,
    split_k: int = 0,
    kernel_id: int = -1,
) -> Tensor:
    """The weight gradient, fp32 [c_out, kv, c_in], from the library's kernel.
    ``split_k`` 0 lets the library size the reduction split for the device; 1
    is bit-deterministic. ``kernel_id`` -1 picks the largest tile that divides
    the channel counts."""
    _require(
        features.is_cuda
        and features.dim() == 2
        and features.is_contiguous()
        and grad_out.is_cuda
        and grad_out.dim() == 2
        and grad_out.is_contiguous()
        and grad_out.dtype == features.dtype
        and grad_out.shape[0] == mask_argsort.numel(),
        "features and grad_out must be contiguous CUDA [N, c] tensors of one dtype",
    )
    dt = _dtype_code(features)
    rb = _rb(point_mask, mask_argsort, tile_mask, pairs_kernel)
    gw = torch.empty(
        (grad_out.shape[1], pairs_kernel.shape[0], features.shape[1]),
        dtype=torch.float32,
        device=features.device,
    )
    _check(
        _lib.t4s_weight_grad(
            dt,
            features.shape[1],
            grad_out.shape[1],
            _p(features),
            _p(grad_out),
            _p(gw),
            ctypes.byref(rb),
            int(split_k),
            int(kernel_id),
            _stream(features),
        ),
        "train::weight_grad",
    )
    return gw


def has_weight_grad_kernel(c_in: int, c_out: int, dtype: torch.dtype) -> bool:
    """Whether the weight-gradient kernel table has a kernel for this layer."""
    code = _DTYPE.get(dtype)
    return code is not None and bool(_lib.t4s_has_weight_grad_kernel(code, int(c_in), int(c_out)))


def gather_rows(features: Tensor, idx: Tensor) -> Tensor:
    """out[r, :] = features[idx[r], :], or zeros where idx[r] < 0. ``idx`` is any
    int32 tensor; the result is [idx.numel(), c]. Rows must be 16-byte multiples."""
    _require(
        features.is_cuda and features.dim() == 2 and features.is_contiguous(),
        "gather_rows: features must be a contiguous CUDA [N, C] tensor",
    )
    _require(
        idx.is_cuda and idx.dtype == torch.int32 and idx.is_contiguous(),
        "gather_rows: idx must be a contiguous CUDA int32 tensor",
    )
    row_bytes = features.shape[1] * features.element_size()
    _require(row_bytes % 16 == 0, "gather_rows: rows must be a multiple of 16 bytes")
    out = features.new_empty((idx.numel(), features.shape[1]))
    if out.numel():
        _check(
            _lib.t4s_gather_rows(
                _p(features), _p(idx), _p(out), idx.numel(), row_bytes, _stream(features)
            ),
            "gather_rows",
        )
    return out


kernel_names = _core.kernel_names
weight_grad_kernel_names = _core.weight_grad_kernel_names
