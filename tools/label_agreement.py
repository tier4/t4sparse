#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Per-point label agreement of a segmentation model run with spconv and with t4sparse.

Runs the public PTv3 encoder and segmentation head from AutowareFoundation/ptv3
on tests/data/pointcloud.rbg with onnx's reference evaluator. Only the sparse
convolutions differ between the two runs: they run on the GPU in fp16, once
through spconv.pytorch and once through t4sparse.torch.

    python tools/label_agreement.py

Needs torch with CUDA, spconv, onnx and the t4sparse Python package.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

import numpy as np
import spconv.pytorch as spconv
import t4sparse.torch
import torch
from onnx.reference import ReferenceEvaluator
from onnx.reference.op_run import OpRun

sys.path.insert(0, str(Path(__file__).parent))
import golden  # noqa: E402

from preprocess import Preprocess  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
MODEL_URL = "https://huggingface.co/AutowareFoundation/ptv3/resolve/d62e52800ecb7de41fa9cc530df2d5d18624cf2b/"
MODELS = {
    "ptv3_encoder.onnx": "a8f93bf3fda957b44e8d8b8dede3a605e772cdec4aa5b7b2611353dce8cfb28d",
    "ptv3_seg3d_head.onnx": "138fbbe01c4e08bf3463f7fc646e5699fb99bcf8d3603e06ff6ef7e22b91e2c8",
}
CLASSES = (
    "car", "truck", "bus", "motorcycle", "bicycle", "pedestrian", "animal", "barrier",
    "traffic_cone", "debris", "driveable_flat", "non_driveable_flat", "vegetation",
    "manmade", "vertical_thin", "noise",
)  # fmt: skip
MAX_POINTS_PER_VOXEL = 32
POOLING_STAGES = 4


def fetch(model_dir: Path) -> dict[str, Path]:
    """Downloads the pinned model files that are not in `model_dir` yet."""
    model_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, sha256 in MODELS.items():
        path = model_dir / name
        if not path.exists():
            urllib.request.urlretrieve(MODEL_URL + name, path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
            raise RuntimeError(f"{path} does not match the pinned sha256")
        paths[name] = path
    return paths


def voxelize(points: np.ndarray, pre: Preprocess):
    """Groups the points by voxel in ascending Morton order, the first 32 of each voxel padded.

    Returns the encoder's first three inputs and the voxel of every point (-1 when cropped).
    """
    keep = np.flatnonzero(pre.crop(points[:, :3]))
    coord = pre.grid_coord(points[keep, :3])
    code = pre.morton(coord)[0]
    order = np.argsort(code, kind="stable")
    head = np.r_[True, code[order][1:] != code[order][:-1]]
    voxel = np.cumsum(head) - 1
    start = np.flatnonzero(head)
    slot = np.arange(len(order)) - start[voxel]
    fits = slot < MAX_POINTS_PER_VOXEL
    voxels = np.zeros((len(start), MAX_POINTS_PER_VOXEL, points.shape[1]), np.float32)
    voxels[voxel[fits], slot[fits]] = points[keep[order[fits]]]
    counts = np.minimum(np.diff(np.r_[start, len(order)]), MAX_POINTS_PER_VOXEL)
    voxel_of_point = np.full(len(points), -1)
    voxel_of_point[keep[order]] = voxel
    return voxels, counts.astype(np.int32), coord[order[start]], voxel_of_point


def serialized_inputs(grid: np.ndarray, pre: Preprocess) -> dict[str, np.ndarray]:
    """The serialization orders and pooling metadata of every stage, as the encoder expects them."""
    code = pre.morton(grid)
    order = np.stack([np.arange(len(grid)), np.argsort(code[1], kind="stable")])
    feeds = {"serialized_order": order, "serialized_inverse": np.argsort(order, axis=1)}
    for stage in range(POOLING_STAGES):
        parent = code[0] >> 3
        head = np.r_[True, parent[1:] != parent[:-1]]
        cluster = np.cumsum(head) - 1
        heads = np.flatnonzero(head)
        grid, code = grid[heads] >> 1, code[:, heads] >> 3
        # Every order visits each parent's children contiguously, so its run heads order the parents.
        walk = cluster[order[1]]
        order = np.stack([np.arange(len(heads)), walk[np.r_[True, walk[1:] != walk[:-1]]]])
        prefix = f"serialized_pooling_{stage}_"
        feeds |= {
            prefix + "indices": np.arange(len(cluster)),
            prefix + "indptr": np.r_[heads, len(cluster)],
            prefix + "head_indices": heads,
            prefix + "grid_coord": grid,
            prefix + "serialized_order": order,
            prefix + "serialized_inverse": np.argsort(order, axis=1),
            f"pooling_cluster_{stage}": cluster,
        }
    return feeds


def evaluator(path: Path, library) -> ReferenceEvaluator:
    """The model with its sparse convolutions run by `library`, spconv.pytorch or t4sparse.torch."""

    class GetIndicePairsImplicitGemm(OpRun):
        """Passes the coordinates and the spatial shape on; the convolution builds its own index.

        Hotfix: pooled coordinates reach the exported spatial shape, where both libraries
        alias them onto another row and spconv picks between the two nondeterministically,
        so the shape grows by one.
        TODO: remove once the model exports its pooled spatial shapes rounded up.
        """

        op_domain = "autoware"

        def _run(self, indices, spatial_shape=None, **_):
            shape = np.array(spatial_shape) + 1
            return indices, indices, shape, shape, shape

    class ImplicitGemm(OpRun):
        op_domain = "autoware"

        def _run(self, features, weight, indices, spatial_shape, _, **__):
            layer = library.SubMConv3d(weight.shape[-1], weight.shape[0], 3, bias=False)
            layer = layer.cuda().half()
            layer.weight.data.copy_(torch.tensor(weight))
            x = spconv.SparseConvTensor(
                torch.from_numpy(features).cuda().half(),
                torch.from_numpy(indices).cuda().int(),
                spatial_shape.tolist(),
                1,
            )
            with torch.no_grad():
                return (layer(x).features.float().cpu().numpy(),)

    class SegmentCSR(OpRun):
        op_domain = "autoware"

        def _run(self, x, indptr, reduce=None):
            assert reduce in ("max", b"max")
            return (np.maximum.reduceat(x, indptr[:-1], axis=0),)

    return ReferenceEvaluator(
        str(path), new_ops=[GetIndicePairsImplicitGemm, ImplicitGemm, SegmentCSR]
    )


def labels(models: dict[str, Path], feeds: dict[str, np.ndarray], library) -> np.ndarray:
    encoder = evaluator(models["ptv3_encoder.onnx"], library)
    head = evaluator(models["ptv3_seg3d_head.onnx"], library)
    features = encoder.run(None, {i: feeds[i] for i in encoder.input_names})
    feeds = feeds | dict(zip(encoder.output_names, features))
    return head.run(["pred_labels"], {i: feeds[i] for i in head.input_names})[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cloud", type=Path, default=REPO / "tests/data/pointcloud.rbg")
    parser.add_argument("--model-dir", type=Path, default=REPO / "build/tests/data")
    args = parser.parse_args()

    models = fetch(args.model_dir)
    cloud = golden.read(args.cloud)
    intensity = cloud["intensity"] / 255  # the model takes 8-bit intensity scaled to [0, 1]
    lag = np.zeros_like(intensity)  # one sweep: every point has time lag 0
    points = np.column_stack([cloud["xyz"], intensity, lag])
    pre = Preprocess()
    voxels, counts, grid, voxel_of_point = voxelize(points, pre)
    feeds = {"voxels": voxels, "num_points_per_voxel": counts, "grid_coord": grid}
    feeds |= serialized_inputs(grid, pre)

    reference = labels(models, feeds, spconv)[voxel_of_point[voxel_of_point >= 0]]
    candidate = labels(models, feeds, t4sparse.torch)[voxel_of_point[voxel_of_point >= 0]]

    agree = reference == candidate
    print(f"{agree.mean():.4%} of {len(agree)} points agree")
    print(f"{'class':<20}{'points':>8}{'agree':>10}")
    for index, name in enumerate(CLASSES):
        mine = reference == index
        if mine.any():
            print(f"{name:<20}{mine.sum():>8}{agree[mine].mean():>10.2%}")


if __name__ == "__main__":
    main()
