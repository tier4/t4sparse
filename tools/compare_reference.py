#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare the numpy rulebook oracle with spconv's rulebook, which settles the
kernel-offset order and the sign of the neighbour displacement.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import golden  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--ours", type=Path, default=Path("build/tests/data/ptv3_encoder_rulebooks.rbg")
    )
    ap.add_argument(
        "--spconv", type=Path, default=Path("build/tests/data/ptv3_encoder_spconv_reference.rbg")
    )
    args = ap.parse_args()

    ours, ref = golden.read(args.ours), golden.read(args.spconv)
    ok = True
    for stage in range(5):
        p = f"enc{stage}/"
        a = ours[p + "rulebook"].astype(np.int64)
        b = ref[p + "pair_fwd"].astype(np.int64)
        if a.shape != b.shape:
            print(f"enc{stage}: SHAPE {a.shape} vs {b.shape}")
            ok = False
            continue

        exact = int((a == b).sum())
        total = a.size
        va, vb = int((a >= 0).sum()), int((b >= 0).sum())
        # Coordinates that share spconv's shape-packed key (at the spatial shape,
        # or duplicate voxels in stage 0) can disagree on which row a lookup returns.
        status = (
            "ok"
            if (exact == total and va == vb)
            else (
                "ok (collision residue)"
                if va == vb and (total - exact) / total < 1e-3
                else "MISMATCH"
            )
        )
        print(
            f"enc{stage}: identical {exact / total:9.6%} ({total - exact:3d} entries) "
            f"| valid ours={va} spconv={vb} | {status}"
        )
        ok &= status.startswith("ok")
    print("\nMATCH" if ok else "\nMISMATCH -- see above")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
