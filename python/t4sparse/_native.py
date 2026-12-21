# SPDX-License-Identifier: Apache-2.0
"""The library's C API (``t4sparse/c_api.h``) loaded with ctypes.

Loads ``libt4sparse_c.so`` from this package, declares the signatures and
exposes what needs no tensors: kernel tables, layout constants, status strings.
:mod:`t4sparse.torch._native` adds the tensor functions.
"""

from __future__ import annotations

import ctypes
from importlib import resources

_i32 = ctypes.c_int32
_i64 = ctypes.c_int64
_size = ctypes.c_size_t
_ptr = ctypes.c_void_p
_i32x3 = _i32 * 3


class Rulebook(ctypes.Structure):
    """``t4s_rulebook``: device pointers plus the three sizes."""

    _fields_ = [
        ("point_mask", _ptr),
        ("mask_argsort", _ptr),
        ("tile_mask", _ptr),
        ("pairs_kernel", _ptr),
        ("num_points", _i32),
        ("kernel_volume", _i32),
        ("padded_m", _i32),
    ]


class Extents(ctypes.Structure):
    """``t4s_index_extents``: element counts of the four arrays and the workspace."""

    _fields_ = [
        ("point_mask", _size),
        ("mask_argsort", _size),
        ("tile_mask", _size),
        ("pairs_kernel", _size),
        ("padded_m", _i32),
        ("workspace_bytes", _size),
    ]


_SIGNATURES = [
    ("t4s_status_string", ctypes.c_char_p, ctypes.c_int),
    ("t4s_mask_rows", _i32),
    ("t4s_pad_rows", _i32),
    ("t4s_index_extents_of", ctypes.c_int, _i32x3, _i32x3, _i32, _i32, ctypes.POINTER(Extents)),
    (
        "t4s_index_build",
        ctypes.c_int,
        _i32x3,
        _i32x3,
        _i32,
        _ptr,
        _i32,
        ctypes.POINTER(Rulebook),
        _ptr,
        _size,
        _ptr,
    ),
    ("t4s_conv_workspace_size", _size),
    (
        "t4s_implicit_gemm",
        ctypes.c_int,
        ctypes.c_int,
        _i32,
        _i32,
        _i32x3,
        _ptr,
        _ptr,
        _ptr,
        ctypes.POINTER(Rulebook),
        _i32,
        _ptr,
        _size,
        _ptr,
    ),
    ("t4s_has_kernel", ctypes.c_int, ctypes.c_int, _i32, _i32, _i32x3),
    (
        "t4s_measure",
        ctypes.c_int,
        ctypes.c_int,
        _i32,
        _i32,
        _i32x3,
        _ptr,
        _ptr,
        _ptr,
        ctypes.POINTER(Rulebook),
        _ptr,
        _size,
        ctypes.POINTER(_i32),
        ctypes.POINTER(ctypes.c_float),
        _ptr,
    ),
    (
        "t4s_weight_grad",
        ctypes.c_int,
        ctypes.c_int,
        _i32,
        _i32,
        _ptr,
        _ptr,
        _ptr,
        ctypes.POINTER(Rulebook),
        _i32,
        _i32,
        _ptr,
    ),
    ("t4s_has_weight_grad_kernel", ctypes.c_int, ctypes.c_int, _i32, _i32),
    ("t4s_gather_rows", ctypes.c_int, _ptr, _ptr, _ptr, _i64, _i32, _ptr),
    ("t4s_kernel_count", _i32),
    ("t4s_kernel_name", ctypes.c_char_p, _i32),
    ("t4s_weight_grad_kernel_count", _i32),
    ("t4s_weight_grad_kernel_name", ctypes.c_char_p, _i32),
]

_lib: ctypes.CDLL | None = None


def lib() -> ctypes.CDLL:
    """The library, loaded on first call.

    Loaded lazily so that it binds to the libcudart of a framework imported
    first; otherwise its RPATH finds the pip ``nvidia-cuda-runtime`` or the
    system cudart.
    """
    global _lib
    if _lib is None:
        # importlib.resources spans the build tree of an editable install.
        package = resources.files(__package__)
        candidates = [
            entry
            for entry in package.iterdir()
            if entry.name.startswith("libt4sparse_c") and entry.name.endswith((".so", ".dylib"))
        ]
        if not candidates:
            raise ImportError(
                f"t4sparse: libt4sparse_c not found in {package}; the package was "
                "installed without its compiled library (pip install . builds it)"
            )
        with resources.as_file(candidates[0]) as path:
            loaded = ctypes.CDLL(str(path))
        for name, restype, *argtypes in _SIGNATURES:
            f = getattr(loaded, name)
            f.restype, f.argtypes = restype, list(argtypes)
        _lib = loaded
    return _lib


def status_string(status: int) -> str:
    return lib().t4s_status_string(status).decode()


def check(status: int, what: str) -> None:
    if status != 0:
        raise RuntimeError(f"t4sparse {what}: {status_string(status)}")


def mask_rows() -> int:
    """Rows per mask word: the granularity of ``point_mask`` and ``tile_mask``."""
    return lib().t4s_mask_rows()


def pad_rows() -> int:
    """``padded_m`` is a multiple of this."""
    return lib().t4s_pad_rows()


def kernel_names() -> list[str]:
    """The compiled forward kernels, in kernel-id order."""
    library = lib()
    return [library.t4s_kernel_name(i).decode() for i in range(library.t4s_kernel_count())]


def weight_grad_kernel_names() -> list[str]:
    """The compiled weight-gradient kernels, in kernel-id order."""
    library = lib()
    count = library.t4s_weight_grad_kernel_count()
    return [library.t4s_weight_grad_kernel_name(i).decode() for i in range(count)]
