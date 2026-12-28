# t4sparse

**A modern sparse convolution library for Blackwell, Thor and TensorRT. Drop-in for spconv.**

t4sparse runs spconv's submanifold sparse convolution on CUTLASS, with native
`tcgen05` tensor-core kernels for NVIDIA Blackwell and Thor, fp8, int8 and bf16
alongside fp16, fp32 accumulation always, and a TensorRT plugin that binds to a
stock spconv ONNX export without re-exporting. Weights and node names are
spconv's, and the rulebooks hold the same pairs. Training runs through PyTorch
with working `torch.autocast`.

| | spconv 2.3.8 | t4sparse |
| --- | :---: | :---: |
| sm_101, 103, 110 (Thor, B300) | `mma.sync` | native `tcgen05` |
| Ampere / Ada / Hopper | ✅ | ✅ |
| TensorRT plugins (`GetIndicePairsImplicitGemm`, `ImplicitGemm`) | ✅ | ✅ same names, same graph |
| ONNX export from PyTorch | ❌ | ✅ `SubMRulebook`, `SubMConv` |
| Kernel choice made at engine build and recorded in the engine | ❌ | ✅ |
| Allocation-free, sync-free inference path | ❌ | ✅ |
| fp16 | ✅ | ✅ |
| bf16 | ❌ | ✅ |
| fp8 (e4m3) | ❌ | ✅ |
| int8 | ✅ | ✅ int8 in, fp16 out (`T4SPARSE_DTYPES=...;s8`) |
| fp32 / tf32 kernels | ✅ | ❌ |
| fp32 accumulation | opt-in | always |
| `torch.autocast` (AMP) training | ❌ | ✅ |
| Submanifold conv, odd kernel, ≤ 32 taps (3x3x3 ...) | ✅ | ✅ |
| Strided / inverse / transposed conv, pooling, 1-D / 2-D / 4-D | ✅ | ❌ |

## Performance

Best t4sparse kernel against spconv 2.3.8's own implicit GEMM, 3x3x3 submanifold
convolution on the same point cloud, median of 50 launches. Each range spans
c_in = c_out from 32 to 512 channels. spconv's 8-bit path is int8, t4sparse's is fp8.

| GPU | fp16 speedup | 8-bit speedup |
| --- | :---: | :---: |
| Thor (sm_110) | 1.7x to 4.8x | 1.1x to 2.9x |
| RTX PRO 6000 (sm_120) | 1.2x to 2.2x | 0.8x to 2.0x |
| RTX 4000 Ada (sm_89) | 1.3x to 1.6x | 0.7x to 1.4x |

End to end, the public PTv3 segmentation model labels 99.98% of the points in
`tests/data/pointcloud.rbg` the same with t4sparse as with spconv at fp16
(`tools/label_agreement.py`).

## Supported architectures and types

| | fp16 | bf16 | fp8 e4m3 | int8 |
| --- | :---: | :---: | :---: | :---: |
| sm_80, 86, 87 (Ampere) | ✅ | ✅ | ❌ | ✅ |
| sm_89 (Ada) | ✅ | ✅ | ✅ | ✅ |
| sm_90 (Hopper) | ✅ | ✅ | ✅ | ✅ |
| sm_100 (Blackwell datacentre) | ✅ | ✅ | ✅ | ✅ |
| sm_101, 110 (Thor) | ✅ `tcgen05` | ✅ `tcgen05` | ✅ `tcgen05` | ✅ `tcgen05` |
| sm_103 (Blackwell) | ✅ `tcgen05` | ✅ `tcgen05` | ✅ `tcgen05` | ❌ |
| sm_120 (Blackwell workstation) | ✅ | ✅ | ✅ | ✅ |

sm_90, sm_100 and sm_103 are compiled for but not tested on hardware. Cells
without `tcgen05` run `mma.sync` kernels. Every floating-point kernel
accumulates in fp32; int8 accumulates in int32 and dequantizes in the epilogue.
fp8 and int8 kernels emit fp16. Layers need `c_in` and `c_out` to be multiples of
32; wider tiles are chosen where the channel count allows.

## Build

Requirements: CUDA 12 or 13, CMake 3.22+, a C++17 compiler. CMake fetches CUTLASS
unless the bootstrap script has checked it out. TensorRT and PyTorch are optional.

```bash
scripts/bootstrap_thirdparty.sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DT4SPARSE_ARCHS="89;101a;120"
cmake --build build -j$(nproc)
ctest --test-dir build
```

`T4SPARSE_ARCHS` selects the CUDA architectures (default `120`, `110a;120` on
CUDA 13) and `T4SPARSE_DTYPES` the element types (default `f16;bf16;e4m3`). The
`tcgen05` kernels are compiled when the architecture list names sm_100, 101, 103 or
110 with the `a` or `f` suffix (int8 needs `100a`, `101a` or `110a`) and run on
sm_101 to sm_110. Thor is `101a` before CUDA 13 and `110a` from it.

On a machine without a GPU, `ctest` runs the host-side tests (the kernel
registry, file formats, the plugin contract) and skips the rest.

The tests run the PTv3 encoder of
[AutowareFoundation/ptv3](https://huggingface.co/AutowareFoundation/ptv3) on the
point cloud in `tests/data`. Configuring downloads the model (113 MB) and the build
derives the fixtures from it, which needs Python with `numpy` and `onnx`;
`-DT4SPARSE_TEST_FIXTURES=OFF` skips both. The conformance tests against spconv
also need spconv 2.3.8 from the
[spconv_cpp](https://github.com/autowarefoundation/spconv_cpp) packages, and skip
without it. Installing them is not required: `dpkg-deb -x` them into a directory
and pass `-DCMAKE_PREFIX_PATH=<dir>/usr/local`. On Thor, spconv's headers also need
`-DCMAKE_CUDA_FLAGS=-I/usr/local/cuda/thor/targets/aarch64-linux/include`, where
JetPack keeps cuRAND.

In a ROS 2 environment (a non-pip build where CMake finds `ament_cmake`), the
package registers with the ament index, so the plugin library is at
`$(find-pkg-share t4sparse)/plugins/libt4sparse_trt_plugins.so`. Outside ROS 2,
none of ROS 2, ament or colcon is needed.

```bash
colcon build --packages-select t4sparse \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DT4SPARSE_ARCHS=101a \
  -DT4SPARSE_BUILD_TESTS=OFF -DT4SPARSE_BUILD_TOOLS=OFF
```

## PyTorch training

The `t4sparse` package is Python over a shared C library
(`include/t4sparse/c_api.h`) that links only cudart, with no torch at build time
and no Python extension, so one wheel serves every torch, Python and CUDA minor
version. The release wheel links CUDA 13 and needs an NVIDIA driver of 580 or newer;
pip installs its CUDA runtime, also next to a torch built for CUDA 12. The top level is framework-free (kernel tables, layout constants);
`t4sparse.torch` is the PyTorch layer (extra `torch`). The build needs `nvcc` on
the PATH; CMake, ninja and CUTLASS are fetched if missing:

```bash
pip install .
# or as a dependency, pinned to a commit
pip install "t4sparse[torch] @ git+https://github.com/tier4/t4sparse.git@<rev>"
```

The default build is the training one: `T4SPARSE_ARCHS="90;120"` (H100 and
Blackwell) and `T4SPARSE_DTYPES="f16;bf16"`. Any CMake define can be overridden
per install:

```bash
pip install -C cmake.define.T4SPARSE_ARCHS="120" .
```

In a pixi project the package is a git dependency that pixi builds when it
installs the environment. The only thing the build needs from the environment
is the CUDA compiler, which conda-forge provides for a machine whose system
toolkit is another version:

```toml
[tool.pixi.pypi-dependencies]
t4sparse = { git = "https://github.com/tier4/t4sparse.git", rev = "<commit>", extras = ["torch"] }

[tool.pixi.dependencies]
cuda-nvcc = "*"
cuda-cudart-dev = "*"
cuda-version = "12.8.*"
```

For development, install editable: the build tree is kept, `.py` edits are
live, and a C++ edit is rebuilt (incrementally) on the next import.

```bash
pip install -C cmake.define.T4SPARSE_ARCHS="120" -e .
python -m pytest python/tests
```

`SubMConv3d` takes spconv's `SparseConvTensor` or the package's own
`SparseTensor`, uses spconv's KRSC weight layout, and caches the rulebook under
`indice_key` exactly as spconv does. A spconv state dict loads unchanged.

```python
import torch
from t4sparse.torch import SubMConv3d, SparseTensor, convert, to_spconv

conv = SubMConv3d(64, 64, kernel_size=3, bias=True, indice_key="enc1").cuda()
x = SparseTensor(features, indices, spatial_shape=[1024, 1024, 33], batch_size=1)

with torch.autocast("cuda", dtype=torch.bfloat16):
    y = conv(x)              # bf16 operands, fp32 accumulation
    loss = y.features.sum()
loss.backward()              # fp32 gradients on the fp32 master weights

# or swap every spconv.SubMConv3d in an existing model, weights carried over
model = convert(spconv_model)
# ... and back, for ONNX export or inference through spconv
model = to_spconv(model)
```

The constructor has `spconv.SubMConv3d`'s signature and the module carries the
attributes spconv code reads (`stride`, `padding`, `dilation`, `groups`,
`subm`, ...), but only the submanifold geometry is implemented: a stride,
padding, dilation or group count other than the default raises
`NotImplementedError` at construction, and `convert` raises on a strided or
inverse spconv layer unless told to skip it (`on_unsupported="skip"`, which
warns). `t4sparse.torch.compat` holds the converters and the per-layer
`from_spconv`/`to_spconv_layer` pair.

The first call for a new shape times every candidate kernel and keeps the
fastest; `T4SPARSE_TUNE=0` uses the shape heuristic instead. Channel widths no
tile divides (four input channels, a 48-channel layer) are zero-padded to the
nearest width the kernels take and sliced back (`padded_widths` says which).
Layers no kernel runs, such as fp32 operands outside autocast, go through a
plain-PyTorch reference with a `UserWarning` once per layer shape. The weight
gradient is a dedicated kernel (`T4SPARSE_BUILD_TRAINING`, implied by the torch
build) that costs about one forward pass and writes an fp32 gradient, never
rounded to 16 bits, to the fp32 master weight.

## ONNX export and quantization

`torch.onnx.export` writes a model built on `SubMConv3d` as the library's own
TensorRT nodes, with either exporter (`dynamo=True` or `False`): one
`SubMRulebook` per `indice_key` and one `SubMConv` per layer.

```python
torch.onnx.export(model, (features, indices), "model.onnx")
```

The TorchScript exporter traces real tensors, so it needs a GPU to build the
rulebook; the model itself may be on the CPU.

The plugin takes channel counts that are multiples of 32. The export refuses a
layer with others, such as a four-feature input, which training zero-pads.

`t4sparse.onnx.fuse` (extra `onnx`) then fuses what the graph computes around
each node into the node, as TensorRT does for its own convolution:

* a following `BatchNormalization` goes into the weights and the bias, a
  following `Relu` or `LeakyRelu` into the `activation` attribute;
* `DequantizeLinear` on the features and on the weights, as a quantization tool
  writes them, makes the node int8 or fp8: it reads the quantized features,
  stores the weights in 8 bits, and carries the scales as attributes.

```python
from t4sparse.onnx import fuse_file

fuse_file("model.onnx")  # or: python -m t4sparse.onnx model.onnx fused.onnx
```

With [NVIDIA ModelOpt](https://github.com/NVIDIA/Model-Optimizer), one call
registers the layer, and a model is then quantized, calibrated or fine-tuned as
any other:

```python
import modelopt.torch.quantization as mtq
from t4sparse.torch.modelopt import register_quant_modules

register_quant_modules()
model = mtq.quantize(model, mtq.INT8_DEFAULT_CFG, calibrate)
torch.onnx.export(model, (features, indices), "model.onnx", dynamo=False)
fuse_file("model.onnx")
```

A convolution whose quantizers the node cannot express (a zero point, a scale
per feature channel) stays in float with a warning. The bias stays float32 in
every mode. A weakly typed build (`trtexec --fp16`) picks fp16 for the float part
itself. A strongly typed build takes each layer's precision from the graph, so
convert the float part to fp16 first and leave `SubMConv`'s bias in float32.

## TensorRT

With TensorRT on the system, the build also produces
`libt4sparse_trt_plugins.so`. It registers two node pairs:

* `SubMRulebook` and `SubMConv`, the library's own, in ONNX domain
  `jp.tier4.t4sparse`: what `torch.onnx.export` writes.
  `src/trt/subm_contract.hpp` is the table of inputs, attributes and types.
* `GetIndicePairsImplicitGemm` and `ImplicitGemm` under the names, version and
  namespace the spconv plugin nodes use, so a graph exported for spconv binds
  to it as-is.

```bash
# any TensorRT host: load it as a plugin library
trtexec --onnx=ptv3_encoder.onnx --fp16 \
        --staticPlugins=build/libt4sparse_trt_plugins.so
```

From C++, link `t4sparse_trt` and register the creators yourself:

```cpp
#include <t4sparse/trt/plugins.hpp>
t4sparse::trt::register_plugins(&logger);
```

The kernel for each layer is chosen at engine build and recorded in the
engine. Set `T4SPARSE_KERNELS=1` to print what each node runs on.

## Layout

| path | what |
| --- | --- |
| `include/t4sparse/`, `src/` | the library: `index/` builds rulebooks, `conv/` runs the masked implicit GEMM, `train/` the weight gradient, `registry/` and `tune/` choose kernels, `trt/` wraps it for TensorRT |
| `python/` | the `t4sparse` package; `t4sparse.torch` is the PyTorch layer |
| `tests/` | conformance tests against captured spconv references |
| `tools/` | ONNX graph tools and the spconv reference generator |

## License

Apache-2.0, see [LICENSE](LICENSE). Two files are modified copies of CUTLASS
and stay under its BSD-3-Clause license; see [NOTICE](NOTICE).
Contributions need a [DCO](https://developercertificate.org/) sign-off (`git commit -s`).
