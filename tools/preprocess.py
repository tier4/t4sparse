# SPDX-License-Identifier: Apache-2.0
"""The autoware_ptv3 preprocessing in numpy.

Mirrors perception/autoware_ptv3/lib/preprocess/preprocess_kernel.cu, so the
rulebooks see the voxel set, row order and pooling that node produces:

  * crop is half-open per axis: min <= p < max;
  * voxel dedup keys on the 32-bit grid-linear code z*gx*gy + y*gx + x, so rows
    come out in ascending (z, y, x); the node's 64-bit FNV path for grids larger
    than uint32 is not implemented;
  * the dedup key truncates (p - min)/voxel, while grid_coord is
    floor(p/voxel) - floor(min/voxel);
  * serialization is two Morton codes, order 0 interleaving (x, y, z) and
    order 1 (y, x, z), `depth` bits per axis with x/y in the high slot;
  * pooling right-shifts the order-0 code by 3 bits per stride-2 step, sorts and
    keeps run heads, so pooled stages are in Morton order.
"""

from __future__ import annotations

import numpy as np

PC_RANGE = (-122.88, -122.88, -3.0, 122.88, 122.88, 5.0)
VOXEL = (0.12, 0.12, 0.12)


class Preprocess:
    def __init__(self, pc_range=PC_RANGE, voxel=VOXEL):
        self.min = np.array(pc_range[:3], dtype=np.float32)
        self.max = np.array(pc_range[3:], dtype=np.float32)
        self.voxel = np.array(voxel, dtype=np.float32)
        # PTv3Config: grid = round((max - min) / size)
        self.grid = np.round((self.max - self.min) / self.voxel).astype(np.int64)
        # coord_min = floor(min_range / voxel_size), an integer voxel index
        self.coord_min = np.floor(self.min / self.voxel).astype(np.int32)
        self.depth = int(np.ceil(np.log2(float(self.grid.max()))))
        self.use_64bit_hash = bool(np.prod(self.grid) > np.iinfo(np.uint32).max)

    # -- stage 0 ---------------------------------------------------------------
    def crop(self, xyz: np.ndarray) -> np.ndarray:
        return np.all((xyz >= self.min) & (xyz < self.max), axis=1)

    def _dedup_key(self, xyz: np.ndarray) -> np.ndarray:
        if self.use_64bit_hash:
            raise NotImplementedError("64-bit FNV path not needed for this grid")
        c = np.maximum((xyz - self.min) / self.voxel, 0.0).astype(np.uint32)
        gx, gy = int(self.grid[0]), int(self.grid[1])
        return c[:, 2] * np.uint32(gx * gy) + c[:, 1] * np.uint32(gx) + c[:, 0]

    def grid_coord(self, xyz: np.ndarray) -> np.ndarray:
        return np.floor(xyz / self.voxel).astype(np.int32) - self.coord_min

    def voxelize(self, xyz: np.ndarray, feat: np.ndarray | None = None):
        """-> (grid_coord, representative point indices) in node row order."""
        keep = self.crop(xyz)
        idx = np.flatnonzero(keep)
        keys = self._dedup_key(xyz[keep])
        order = np.argsort(keys, kind="stable")  # CUB radix sort is stable
        sorted_keys = keys[order]
        head = np.empty(len(sorted_keys), dtype=bool)
        head[0] = True
        np.not_equal(sorted_keys[1:], sorted_keys[:-1], out=head[1:])
        rep = idx[order[head]]  # first point of each run
        return self.grid_coord(xyz[rep]), rep

    # -- serialization ---------------------------------------------------------
    def morton(self, coord: np.ndarray) -> np.ndarray:
        """-> [2, N] int64: order 0 = (x,y,z), order 1 = (y,x,z)."""
        x = coord[:, 0].astype(np.int64)
        y = coord[:, 1].astype(np.int64)
        z = coord[:, 2].astype(np.int64)
        k1 = np.zeros(len(coord), dtype=np.int64)
        k2 = np.zeros(len(coord), dtype=np.int64)
        for i in range(self.depth):
            m = np.int64(1) << np.int64(i)
            k1 |= (x & m) << np.int64(2 * i + 2)
            k1 |= (y & m) << np.int64(2 * i + 1)
            k1 |= (z & m) << np.int64(2 * i + 0)
            k2 |= (y & m) << np.int64(2 * i + 2)
            k2 |= (x & m) << np.int64(2 * i + 1)
            k2 |= (z & m) << np.int64(2 * i + 0)
        return np.stack([k1, k2])

    # -- pooling ---------------------------------------------------------------
    @staticmethod
    def pool(coord: np.ndarray, code: np.ndarray, stride: int = 2):
        """One serialized grid-pooling stage. -> (coord, code, head indices)."""
        depth = int(np.log2(stride))
        key = code[0] >> np.int64(3 * depth)
        order = np.argsort(key, kind="stable")
        sorted_key = key[order]
        head = np.empty(len(sorted_key), dtype=bool)
        head[0] = True
        np.not_equal(sorted_key[1:], sorted_key[:-1], out=head[1:])
        heads = order[head]
        out_coord = coord[heads] >> np.int32(depth)
        out_code = code[:, heads] >> np.int64(3 * depth)
        return out_coord, out_code, heads
