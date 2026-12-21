#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Reference submanifold rulebooks for the PTv3 encoder from one point cloud.

Every sparse convolution in the PTv3 encoder is 3x3x3 submanifold with stride 1,
so a rulebook is determined by the active coordinate set alone and a numpy
oracle is an unambiguous reference.

Voxelisation, row order and pooling come from tools/preprocess.py. Row order
decides which points share an M tile: stage 0 is ordered by the grid-linear
dedup key (z, y, x), pooled stages by Morton code.

Offsets are enumerated row-major over (k0, k1, k2) with k2 fastest, and the
input coordinate for output p at offset o is p + (o - (K-1)/2);
tests/test_rulebook.cpp checks both against spconv.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import golden  # noqa: E402

from preprocess import Preprocess  # noqa: E402

KSIZE = (3, 3, 3)


def _keys(coord: np.ndarray, shape: np.ndarray) -> np.ndarray:
    """spconv's layout_npq: the shape-packed linear index, aliasing included.

    Pooled coordinates can equal the spatial shape (PTv3 floor-divides both), so
    (x, y, Z) collides with (x, y+1, 0). spconv's hash table is keyed on this
    value, so its rulebook contains those aliases and this one does too.
    """
    return (coord[:, 0].astype(np.int64) * shape[1] + coord[:, 1]) * shape[2] + coord[:, 2]


def subm_rulebook(coord: np.ndarray, shape: np.ndarray) -> np.ndarray:
    """[kernel_volume, N] int32; entry is the input row index, or -1.

    Mirrors spconv's calc_subm_conv_indices_mask:

      * the centre tap is the identity, written without a bounds test or lookup;
      * other offsets bounds-test the neighbour against the spatial shape before
        the lookup;
      * only the first half of the offsets is queried, and each hit is written
        in both directions (offset k for the output, kv-1-k for the input), so a
        pair whose near endpoint fails the bounds test is absent from both halves.

    spconv centres submanifold neighbourhoods with (ksize/2)*dilation whatever
    the padding attribute says, so the graph's padding=[0,0,0] makes no difference.
    """
    n = len(coord)
    kv = int(np.prod(KSIZE))
    keys = _keys(coord, shape)
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    centre = (np.array(KSIZE) - 1) // 2
    centre_kv = kv // 2

    rb = np.full((kv, n), -1, dtype=np.int32)
    rb[centre_kv] = np.arange(n, dtype=np.int32)

    rows = np.arange(n, dtype=np.int32)
    for k, off in enumerate(np.ndindex(*KSIZE)):
        if k >= centre_kv:  # blocks.y = kv/2 + 1; the rest are mirror writes
            break
        nb = coord + (np.array(off, dtype=np.int32) - centre)
        ok = np.all((nb >= 0) & (nb < shape), axis=1)
        q = _keys(nb, shape)
        pos = np.clip(np.searchsorted(sorted_keys, q), 0, n - 1)
        hit = ok & (sorted_keys[pos] == q)
        j = order[pos[hit]].astype(np.int32)
        rb[k, hit] = j
        rb[kv - 1 - k, j] = rows[hit]
    return rb


def masks(rb: np.ndarray) -> np.ndarray:
    """uint32 bitmask per point over the kernel volume."""
    kv, n = rb.shape
    assert kv <= 32, "mask is a uint32; kernel volume must be <= 32"
    m = np.zeros(n, dtype=np.uint32)
    for k in range(kv):
        m |= (np.uint32(1) << np.uint32(k)) * (rb[k] >= 0)
    return m


def tile_waste(mask: np.ndarray, tile: int) -> tuple[int, int, int]:
    """valid pairs, pairs computed unsorted, pairs computed after mask sort."""
    valid = int(np.unpackbits(mask.view(np.uint8)).sum())

    def computed(m):
        pad = (-len(m)) % tile
        mm = np.concatenate([m, np.zeros(pad, np.uint32)])
        tiles = mm.reshape(-1, tile)
        red = np.bitwise_or.reduce(tiles, axis=1)
        popc = np.unpackbits(red.view(np.uint8)).reshape(len(red), -1).sum(axis=1)
        return int((popc * tile).sum())

    return valid, computed(mask), computed(np.sort(mask))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cloud", type=Path, default=Path("tests/data/pointcloud.rbg"))
    ap.add_argument("--xyz-npy", type=Path, help="alternative raw xyz input")
    ap.add_argument("--out-dir", type=Path, default=Path("build/tests/data"))
    ap.add_argument("--tile", type=int, default=128, help="M tile for the waste report")
    args = ap.parse_args()

    if args.xyz_npy:
        xyz = np.load(args.xyz_npy).astype(np.float32)
    else:
        xyz = golden.read(args.cloud)["xyz"]

    pre = Preprocess()
    coord, _rep = pre.voxelize(xyz)
    code = pre.morton(coord)
    shape = pre.grid.copy()
    report = []
    tensors: dict[str, np.ndarray] = {}

    print(
        f"{'stage':6s} {'shape':>18s} {'N':>9s} {'valid':>11s} "
        f"{'unsorted':>11s} {'sorted':>11s} {'waste':>7s}"
    )
    for stage in range(5):
        rb = subm_rulebook(coord, shape)
        m = masks(rb)
        valid, unsorted_, sorted_ = tile_waste(m, args.tile)
        report.append(
            {
                "stage": stage,
                "spatial_shape": shape.tolist(),
                "num_points": len(coord),
                "valid_pairs": valid,
                "computed_unsorted": unsorted_,
                "computed_sorted": sorted_,
                "tile_m": args.tile,
                "mean_neighbours": valid / max(len(coord), 1),
            }
        )
        print(
            f"enc{stage}  {str(shape.tolist()):>18s} {len(coord):9d} {valid:11d} "
            f"{unsorted_:11d} {sorted_:11d} {sorted_ / max(valid, 1):6.2f}x"
        )
        tensors[f"enc{stage}/coord"] = coord.astype(np.int32)
        tensors[f"enc{stage}/rulebook"] = rb
        tensors[f"enc{stage}/mask"] = m
        tensors[f"enc{stage}/serialized_code"] = code.astype(np.int64)
        if stage < 4:
            coord, code, _heads = pre.pool(coord, code, stride=2)
            shape = shape // 2

    out = args.out_dir / "ptv3_encoder_rulebooks.rbg"
    golden.write(out, tensors)
    (args.out_dir / "ptv3_encoder_rulebooks.json").write_text(json.dumps(report, indent=2))
    print(f"\nwrote {out}\nwrote {args.out_dir / 'ptv3_encoder_rulebooks.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
