// SPDX-License-Identifier: Apache-2.0
//
// The mma.sync masked implicit GEMM kernel, generic over the configurations in
// config_16bit.cuh and config_8bit.cuh. implicit_gemm.cu describes the
// algorithm.
#pragma once

#include <cuda.h>

#include <cute/tensor.hpp>
#include <cutlass/numeric_conversion.h>
#include <cutlass/numeric_types.h>

#include <cstdint>
#include <type_traits>

#include "t4sparse/conv.hpp"
#include "t4sparse/registry.hpp"
#include "t4sparse/detail/gather_tensor.hpp"

#include "masked_mma_sm80.hpp"

namespace t4sparse::conv::detail {

using namespace cute;
using t4sparse::detail::CustomStride;
using t4sparse::detail::IndexedGather;


/// Walks the set bits of a tile's reduced mask, emitting (c_chunk, kv) K-tile
/// coordinates for the mainloop's hierarchical K mode.
struct MaskedKTile {
  std::uint32_t mask;
  int c_chunks;
  int c = 0;

  CUTE_DEVICE auto operator*() const { return make_coord(c, __ffs(mask) - 1); }
  CUTE_DEVICE MaskedKTile& operator++() {
    if (++c == c_chunks) {
      c = 0;
      mask &= mask - 1;
    }
    return *this;
  }
};

/// The mask a TileM-row tile skips by: the OR of its TileM / mask_rows words.
CUTE_DEVICE std::uint32_t tile_mask_for(const std::uint32_t* tile_mask, int tile,
                                        int words) {
  std::uint32_t m = 0;
  for (int i = 0; i < words; ++i) m |= tile_mask[tile * words + i];
  return m;
}

/// The epilogue activation; a uniform runtime switch.
CUTE_DEVICE float apply_act(float v, int act, float alpha) {
  if (act == int(Activation::kReLU)) return v > 0.f ? v : 0.f;
  if (act == int(Activation::kLeakyReLU)) return v > 0.f ? v : alpha * v;
  return v;
}

template <class Element, class ElementOut>
struct Params {
  const Element* act{nullptr};
  const Element* weight{nullptr};
  const float* bias{nullptr};
  const float* per_channel{nullptr};
  ElementOut* out{nullptr};
  const std::int32_t* pairs{nullptr};    // [kv, padded_m]; absent taps are predicated off
  const std::int32_t* argsort{nullptr};  // [num_out]
  const std::uint32_t* point_mask{nullptr};  // [num_out], unsorted: one tap bit per point
  const std::uint32_t* tile_mask{nullptr};
  int num_out{0}, padded_m{0}, c_in{0}, c_out{0}, kv{0};
  /// Rows per tile_mask word; a kernel ORs TileM / mask_rows of them per tile.
  int mask_rows{0};
  /// Tile counts for the persistent tcgen05 kernel, whose grid does not encode
  /// them.
  int num_tiles{0}, tiles_n{0};
  float alpha{1.f};       ///< input_scale / output_scale
  float bias_scale{1.f};  ///< 1 / output_scale: the bias is given in real units
  /// Activation, spconv's codes: 1 = ReLU, 3 = LeakyReLU(act_alpha). 0 = none.
  int act_type{0};
  float act_alpha{0.f};
  /// kTmaB only. `tma_b` is a descriptor template encoded once per configuration
  /// (box, swizzle, element type), whose address and extents each CTA patches
  /// into its slot of `tma_slots`, gridDim.x descriptors of global scratch.
  CUtensorMap tma_b{};
  CUtensorMap* tma_slots{nullptr};
};

/// Bytes of `Workspace` a launch may need: one TMA descriptor slot per CTA of a
/// one-CTA-per-SM persistent grid, plus alignment slack.
constexpr std::size_t tma_workspace_bytes(int sms) {
  return std::size_t(sms) * sizeof(CUtensorMap) + 128;
}

template <class Cfg>
__global__ __launch_bounds__(Cfg::kThreads, Cfg::kMinBlocks) void sparse_conv_kernel(
    Params<typename Cfg::Element, typename Cfg::ElementOut> p) {
  using Element = typename Cfg::Element;
  using ElementOut = typename Cfg::ElementOut;
  using TileM = typename Cfg::TileM;
  using TileN = typename Cfg::TileN;
  using TileK = typename Cfg::TileK;
  extern __shared__ char smem[];

  const int tile_m = blockIdx.x;
  const int tile_n = blockIdx.y;
  const std::uint32_t mask = tile_mask_for(p.tile_mask, tile_m, int(TileM{}) / p.mask_rows);
  if (mask == 0) return;

  const int c_chunks = p.c_in / int(TileK{});

  // A is gathered inside the mainloop from the permuted rulebook; see GatherA.
  const GatherA<Element> gather{p.act, p.pairs + tile_m * int(TileM{}), p.padded_m, p.c_in};

  // B: (N,(C,KV)) -> weight index. KRSC is already K-major.
  auto mB = make_tensor(
      make_gmem_ptr(p.weight),
      make_layout(make_shape(p.c_out, make_shape(TileK{}, c_chunks, p.kv)),
                  make_stride(p.c_in * p.kv, make_stride(_1{}, TileK{}, p.c_in))));

  auto cta = make_shape(TileM{}, TileN{}, TileK{});
  Tensor gB = local_tile(mB, make_shape(TileN{}, TileK{}), make_coord(tile_n, _));

  typename Cfg::TiledMma tiled_mma;
  auto accum = partition_fragment_C(tiled_mma, take<0, 2>(cta));
  clear(accum);

  MaskedKTile k_iter{mask, c_chunks};
  const int k_tiles = __popc(mask) * c_chunks;

  typename Cfg::Mainloop mainloop;
  mainloop(accum, gB, accum, k_iter, k_tiles, gather, threadIdx.x, smem);

  // Epilogue through shared memory: scale, bias and convert into a
  // (TileM, TileN) tile in the pipeline smem, which is free after the mainloop,
  // then write whole rows through the argsort at 16 bytes per lane, instead of
  // the fragment's scattered 2- or 4-byte stores. The tile's per-channel
  // (alpha * scale, bias) pairs are staged alongside.
  constexpr int kM = int(TileM{}), kN = int(TileN{});
  static_assert(sizeof(typename Cfg::Mainloop::SharedStorage) >=
                    sizeof(ElementOut) * kM * kN + sizeof(float2) * kN,
                "the pipeline smem must hold the output tile and the scale table");
  auto* s_out = reinterpret_cast<ElementOut*>(smem);
  auto* s_sb = reinterpret_cast<float2*>(smem + sizeof(ElementOut) * kM * kN);
  for (int n = threadIdx.x; n < kN; n += Cfg::kThreads) {
    const int gn = tile_n * kN + n;
    const float sc = p.alpha * (p.per_channel ? p.per_channel[gn] : 1.f);
    s_sb[n] = make_float2(sc, p.bias ? p.bias[gn] * p.bias_scale : 0.f);
  }
  __syncthreads();

  auto thr_mma = tiled_mma.get_slice(threadIdx.x);
  Tensor cD = make_identity_tensor(make_shape(TileM{}, TileN{}));
  Tensor tCcD = thr_mma.partition_C(cD);
  CUTE_UNROLL
  for (int i = 0; i < size(accum); ++i) {
    const int m = get<0>(tCcD(i)), n = get<1>(tCcD(i));
    const float2 sb = s_sb[n];
    // The accumulator is float for the floating-point atoms and int32 for int8;
    // either way the scales are applied in float, which is the dequantization.
    float v = fmaf(static_cast<float>(accum(i)), sb.x, sb.y);
    v = apply_act(v, p.act_type, p.act_alpha);
    s_out[m * kN + n] = cutlass::NumericConverter<ElementOut, float>{}(v);
  }
  __syncthreads();

  constexpr int kChunk = 16 / int(sizeof(ElementOut));  // elements per 16-byte store
  constexpr int kChunksPerRow = kN / kChunk;
  static_assert(kN % kChunk == 0, "a row is a whole number of 16-byte chunks");
  const int n0 = tile_n * kN;
  for (int c = threadIdx.x; c < kM * kChunksPerRow; c += Cfg::kThreads) {
    const int r = c / kChunksPerRow, cc = c - r * kChunksPerRow;
    const int m = tile_m * kM + r;
    if (m >= p.num_out) continue;
    auto* dst = reinterpret_cast<uint128_t*>(
        p.out + std::int64_t(p.argsort[m]) * p.c_out + n0 + cc * kChunk);
    *dst = *reinterpret_cast<const uint128_t*>(s_out + r * kN + cc * kChunk);
  }
}

template <class Cfg>
Status launch(const Args& args, const Rulebook& rb, Workspace, cudaStream_t stream) {
  const int c_in = args.spec.c_in, c_out = args.spec.c_out;
  constexpr int kTileK = int(typename Cfg::TileK{});
  constexpr int kTileN = int(typename Cfg::TileN{});
  constexpr int kTileM = int(typename Cfg::TileM{});
  if (c_in % kTileK != 0 || c_out % kTileN != 0) return Status::kNoKernelForConfig;
  if (rb.tile_m <= 0 || kTileM % rb.tile_m != 0 || rb.padded_m % kTileM != 0)
    return Status::kNoKernelForConfig;

  using Element = typename Cfg::Element;
  using ElementOut = typename Cfg::ElementOut;
  Params<Element, ElementOut> p{};
  p.act = static_cast<const Element*>(args.features);
  p.weight = static_cast<const Element*>(args.weights);
  p.bias = static_cast<const float*>(args.bias);
  p.per_channel = args.scales.per_channel;
  p.out = static_cast<ElementOut*>(args.out);
  p.pairs = rb.pairs_kernel.data;
  p.argsort = rb.mask_argsort.data;
  p.point_mask = rb.point_mask.data;
  p.tile_mask = rb.tile_mask.data;
  p.num_out = rb.num_out;
  p.padded_m = rb.padded_m;
  p.c_in = c_in;
  p.c_out = c_out;
  p.kv = rb.kernel_volume;
  p.mask_rows = rb.tile_m;
  p.num_tiles = rb.padded_m / kTileM;
  p.tiles_n = c_out / kTileN;
  p.alpha = args.scales.input / args.scales.output;
  p.bias_scale = 1.f / args.scales.output;
  if (args.act != Activation::kNone && args.act != Activation::kReLU &&
      args.act != Activation::kLeakyReLU)
    return Status::kNotImplemented;
  p.act_type = int(args.act);
  p.act_alpha = args.act_alpha;

  const dim3 grid(static_cast<unsigned>(p.num_tiles),
                  static_cast<unsigned>(c_out / kTileN));
  const int smem = int(sizeof(typename Cfg::Mainloop::SharedStorage));
  auto* kernel = sparse_conv_kernel<Cfg>;
  if (smem > 48 * 1024 &&
      cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           smem) != cudaSuccess)
    return Status::kCudaError;

  kernel<<<grid, Cfg::kThreads, smem, stream>>>(p);
  return cudaPeekAtLastError() == cudaSuccess ? Status::kSuccess : Status::kCudaError;
}

/// Kernel table entry for a configuration; only the name and the launcher are
/// free. tcgen05 configurations pass launch_umma (sparse_conv_umma_kernel.cuh).
using LaunchFn = Status (*)(const Args&, const Rulebook&, Workspace, cudaStream_t);

/// The registry's name for a CUTLASS element type.
template <class T>
constexpr DataType data_type_of() {
  if constexpr (std::is_same_v<T, cutlass::half_t>) return DataType::kF16;
  else if constexpr (std::is_same_v<T, cutlass::bfloat16_t>) return DataType::kBF16;
  else if constexpr (std::is_same_v<T, cutlass::float_e4m3_t>) return DataType::kE4M3;
  else if constexpr (std::is_same_v<T, std::int8_t>) return DataType::kS8;
  else static_assert(sizeof(T) == 0, "no registry DataType for this element type");
}

/// Cfg::kGroups where the mainloop has load groups, 1 where it has none.
template <class Cfg, class = void>
constexpr int kLoadGroups = 1;
template <class Cfg>
constexpr int kLoadGroups<Cfg, std::void_t<decltype(Cfg::kGroups)>> = Cfg::kGroups;

/// Cfg::kTmaWeights where the mainloop has a load mode, false where it has none.
template <class Cfg, class = void>
constexpr bool kTmaWeights = false;
template <class Cfg>
constexpr bool kTmaWeights<Cfg, std::void_t<decltype(Cfg::kTmaWeights)>> = Cfg::kTmaWeights;

template <class Cfg>
constexpr registry::KernelDesc describe(const char* name,
                                        LaunchFn fn = &launch<Cfg>) {
  return {name,
          Cfg::kDataType,
          data_type_of<typename Cfg::ElementOut>(),
          int(typename Cfg::TileM{}),
          int(typename Cfg::TileN{}),
          int(typename Cfg::TileK{}),
          Cfg::kStages,
          kLoadGroups<Cfg>,
          kTmaWeights<Cfg>,
          Cfg::kMinArch,
          Cfg::kMaxArch,
          fn};
}

}  // namespace t4sparse::conv::detail
