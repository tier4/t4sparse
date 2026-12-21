# SPDX-License-Identifier: Apache-2.0
"""Reader and writer for the .rbg tensor container, a dependency-free format the
C++ tests read.

  magic   char[8]  "RBGOLD\0\0"
  version u32      = 1
  count   u32
  repeat count times, each padded to an 8-byte boundary:
    name_len u32, name char[name_len]
    dtype    u32  (see DTYPE)
    ndim     u32
    shape    i64[ndim]
    nbytes   u64
    data     u8[nbytes]
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

DTYPE = {
    np.dtype("float32"): 0,
    np.dtype("float16"): 1,
    np.dtype("int32"): 2,
    np.dtype("int64"): 3,
    np.dtype("uint32"): 4,
    np.dtype("uint8"): 5,
}


INV_DTYPE = {v: k for k, v in DTYPE.items()}


def read(path: str | Path) -> dict[str, np.ndarray]:
    """Read a .rbg container written by write()."""
    path = Path(path)
    out: dict[str, np.ndarray] = {}
    with path.open("rb") as f:
        if f.read(8) != b"RBGOLD\0\0":
            raise ValueError(f"{path}: not an .rbg container")
        version, count = struct.unpack("<II", f.read(8))
        if version != 1:
            raise ValueError(f"{path}: unsupported version {version}")
        for _ in range(count):
            (name_len,) = struct.unpack("<I", f.read(4))
            name = f.read(name_len).decode()
            dtype, ndim = struct.unpack("<II", f.read(8))
            shape = struct.unpack(f"<{ndim}q", f.read(8 * ndim))
            (nbytes,) = struct.unpack("<Q", f.read(8))
            raw = f.read(nbytes)
            out[name] = np.frombuffer(raw, dtype=INV_DTYPE[dtype]).reshape(shape)
            pad = -f.tell() % 8
            if pad:
                f.read(pad)
    return out


def write(path: str | Path, tensors: dict[str, np.ndarray]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(b"RBGOLD\0\0")
        f.write(struct.pack("<II", 1, len(tensors)))
        for name, arr in tensors.items():
            arr = np.ascontiguousarray(arr)
            if arr.dtype not in DTYPE:
                raise TypeError(f"{name}: unsupported dtype {arr.dtype}")
            raw = name.encode()
            f.write(struct.pack("<I", len(raw)))
            f.write(raw)
            f.write(struct.pack("<II", DTYPE[arr.dtype], arr.ndim))
            f.write(struct.pack(f"<{arr.ndim}q", *arr.shape))
            f.write(struct.pack("<Q", arr.nbytes))
            f.write(arr.tobytes())
            pad = -f.tell() % 8
            if pad:
                f.write(b"\0" * pad)
    return path
