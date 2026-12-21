#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""List the sparse convolutions of an ONNX graph with spconv's nodes, such as PTv3.

Prints each layer's kernel shape, channels and rulebook, optionally as JSON, and
writes the weights into a .rbg container for the tests.

  python tools/inspect_onnx.py build/tests/data/ptv3_encoder.onnx \
      --json ptv3_encoder_layers.json --weights ptv3_encoder_weights.rbg
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

sys.path.insert(0, str(Path(__file__).parent))
import golden  # noqa: E402

INDEX_OP = "GetIndicePairsImplicitGemm"
CONV_OP = "ImplicitGemm"


def _attrs(node) -> dict:
    out = {}
    for a in node.attribute:
        v = onnx.helper.get_attribute_value(a)
        if isinstance(v, bytes):
            v = v.decode()
        elif isinstance(v, (list, tuple)):
            v = list(v)
        out[a.name] = v
    return out


def collect(model_path: Path) -> dict:
    model = onnx.load(str(model_path), load_external_data=False)
    graph = model.graph
    init = {i.name: i for i in graph.initializer}
    # producer of each tensor, so a conv can be traced back to its rulebook
    producer = {o: n for n in graph.node for o in n.output}

    index_ops, convs = {}, []
    for node in graph.node:
        if node.op_type == INDEX_OP:
            index_ops[node.name] = {
                "name": node.name,
                "attrs": _attrs(node),
                "outputs": list(node.output),
                "used_by": [],
            }

    for node in graph.node:
        if node.op_type != CONV_OP:
            continue
        w_name = next((i for i in node.input if i in init), None)
        w = init[w_name]
        dims = list(w.dims)
        # spconv KRSC: [C_out, *kernel_size, C_in]
        c_out, ksize, c_in = dims[0], dims[1:-1], dims[-1]

        rulebook = None
        for i in node.input:
            src = producer.get(i)
            if src is not None and src.op_type == INDEX_OP:
                rulebook = src.name
                break

        convs.append(
            {
                "name": node.name,
                "weight": w_name,
                "layout": "KRSC",
                "c_in": c_in,
                "c_out": c_out,
                "ksize": ksize,
                "kernel_volume": int(np.prod(ksize)),
                "attrs": _attrs(node),
                "rulebook": rulebook,
                "weight_dtype": onnx.TensorProto.DataType.Name(w.data_type),
                "weight_elems": int(np.prod(dims)),
            }
        )
        if rulebook:
            index_ops[rulebook]["used_by"].append(node.name)

    return {
        "model": model_path.name,
        "opsets": {(o.domain or "ai.onnx"): o.version for o in model.opset_import},
        "index_ops": list(index_ops.values()),
        "convs": convs,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--weights", type=Path, help="write conv weights to a .rbg container")
    args = ap.parse_args()

    info = collect(args.model)

    print(f"{info['model']}: {len(info['convs'])} sparse convs, {len(info['index_ops'])} rulebooks")
    print(f"{'layer':52s} {'Cin':>5s} {'Cout':>5s} {'k':>8s} {'subm':>5s} {'MACs/pt':>9s}")
    for c in info["convs"]:
        print(
            f"{c['name'][-52:]:52s} {c['c_in']:5d} {c['c_out']:5d} "
            f"{'x'.join(map(str, c['ksize'])):>8s} {c['attrs'].get('is_subm', '?')!s:>5s} "
            f"{c['c_in'] * c['c_out'] * c['kernel_volume']:9d}"
        )
    print()
    for r in info["index_ops"]:
        a = r["attrs"]
        print(
            f"rulebook {r['name'][-46:]:46s} subm={a.get('subm')} "
            f"stride={a.get('stride')} shape={a.get('spatial_shape')} "
            f"-> {len(r['used_by'])} conv(s)"
        )

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(info, indent=2))
        print(f"\nwrote {args.json}")

    if args.weights:
        model = onnx.load(str(args.model), load_external_data=False)
        init = {i.name: i for i in model.graph.initializer}
        tensors = {
            c["name"]: numpy_helper.to_array(init[c["weight"]]).astype(np.float32)
            for c in info["convs"]
        }
        golden.write(args.weights, tensors)
        print(f"wrote {args.weights}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
