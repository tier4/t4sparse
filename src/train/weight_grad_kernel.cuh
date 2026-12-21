// SPDX-License-Identifier: Apache-2.0
//
// The weight-gradient kernel template. Training only; see t4sparse/train.hpp
// for the contract and CMake's T4SPARSE_BUILD_TRAINING for the gate.
//
// The forward kernel is a GEMM whose *rows* are gathered: for each output row
// it reads one activation row per present tap and multiplies by dense weights.
// The weight gradient turns that inside out. Its reduction axis is the point
// set, so for a fixed tap it is
//
//     grad_weight[k] (c_out x c_in) = grad_out^T (c_out x M) . gathered_features[k] (M x c_in)
//
// with *both* operands gathered along the reduction: grad_out through the mask
// argsort (the rows are visited in sorted order so the tile mask applies) and
// the features through the pairs table. Each output row of a K-tile is one
// point, and a point's contribution is c_out contiguous values of grad_out and
// c_in contiguous values of features -- so both operands arrive MN-major and go
// through `ldmatrix.trans`, the standard sm80 arrangement for a column-major A.
//
// Sparsity is skipped the way the forward does it: a threadblock for tap k
// visits only the kMaskRows-row tiles whose tile_mask has bit k, and within a
// tile an absent pair is a zero-filled cp.async. The output per tap is tiny
// (c_out x c_in) while the reduction is long (every point), so threadblocks
// split the point range -- interleaved, because the mask sort clusters the
// tiles that have a given tap -- and add their partial sums into the fp32
// result with atomics.
#pragma once

#include <cute/arch/mma_sm80.hpp>
#include <cute/atom/mma_traits_sm80.hpp>
#include <cute/tensor.hpp>
#include <cutlass/numeric_types.h>

#include <cstdint>

#include "t4sparse/train.hpp"

namespace t4sparse::train::detail {

using namespace cute;

/// Row tiles a threadblock lists at a time; a longer range is taken in chunks.
constexpr int kMaxTiles = 1024;

/// A configuration is types and constants only, like the forward's. TileM tiles
/// c_out, TileN tiles c_in, TileK is one tile_mask word of points (kMaskRows).
template <class Element_, class MmaAtom_, DataType kDataType_, int kTileM_, int kTileN_,
          int kWarpsM_, int kWarpsN_, int kStages_, int kMinBlocks_>
struct WeightGradConfig {
  using Element = Element_;
  static constexpr DataType kDataType = kDataType_;
  static constexpr int kTileM = kTileM_;
  static constexpr int kTileN = kTileN_;
  static constexpr int kTileK = kMaskRows;
  static constexpr int kStages = kStages_;
  static constexpr int kThreads = 32 * kWarpsM_ * kWarpsN_;
  static constexpr int kMinBlocks = kMinBlocks_;
  static_assert(kTileM % 32 == 0 && kTileN % 32 == 0, "the swizzle atom is 32 wide");
  static_assert(kTileM % (16 * kWarpsM_) == 0 && kTileN % (16 * kWarpsN_) == 0,
                "warps must tile the threadblock tile");

  /// One 16x8x16 atom per warp, N repeated so a warp's B fragment is 16 wide --
  /// the 1x2x1 value grouping that lets ldmatrix.x4 feed both operands.
  using TiledMma = TiledMMA<MMA_Atom<MmaAtom_>, Layout<Shape<Int<kWarpsM_>, Int<kWarpsN_>, _1>>,
                            Tile<Int<16 * kWarpsM_>, Int<16 * kWarpsN_>, _16>>;

  /// MN-major shared memory: 32 contiguous M (or N) elements per K row, 64
  /// bytes, swizzled so ldmatrix's eight 16-byte rows hit eight distinct
  /// bank groups. The forward's K-major atom, transposed.
  using SmemAtom =
      decltype(composition(Swizzle<2, 3, 3>{}, Layout<Shape<_32, _8>, Stride<_1, _32>>{}));
  using SmemLayoutA = decltype(tile_to_shape(
      SmemAtom{}, make_shape(Int<kTileM>{}, Int<kTileK>{}, Int<kStages>{})));
  using SmemLayoutB = decltype(tile_to_shape(
      SmemAtom{}, make_shape(Int<kTileN>{}, Int<kTileK>{}, Int<kStages>{})));
  using SmemCopyAtom = Copy_Atom<SM75_U16x8_LDSM_T, Element>;

  /// Thread arrangement for the gathered global loads of an MN-major (Rows x
  /// TileK) tile: each thread moves eight contiguous MN elements (16 bytes)
  /// of one K row, threads run along MN first. Used for partitioning only;
  /// the copies themselves are issued by hand with the gathered address.
  template <int Rows>
  using GmemCopy = decltype(make_tiled_copy(
      Copy_Atom<SM80_CP_ASYNC_CACHEALWAYS_ZFILL<uint128_t>, Element>{},
      Layout<Shape<Int<Rows / 8>, Int<kThreads / (Rows / 8)>>, Stride<_1, Int<Rows / 8>>>{},
      Layout<Shape<_8, _1>>{}));
  static_assert(kThreads % (kTileM / 8) == 0 && kThreads % (kTileN / 8) == 0,
                "threads must tile a K row of 16-byte chunks");

  struct SharedStorage {
    array_aligned<Element, cosize_v<SmemLayoutA>> a;
    array_aligned<Element, cosize_v<SmemLayoutB>> b;
    std::int32_t tiles[kMaxTiles];
    std::int32_t warp_counts[kThreads / 32];
  };
};

template <class Element>
struct WeightGradParams {
  const Element* features{nullptr};  // [num_in, c_in]
  const Element* grad_out{nullptr};  // [num_out, c_out], natural row order
  float* grad_weight{nullptr};       // [c_out, kv, c_in]
  const std::int32_t* pairs{nullptr};        // [kv, padded_m]
  const std::int32_t* argsort{nullptr};      // [num_out]
  const std::uint32_t* tile_mask{nullptr};   // [num_tiles]
  int num_out{0}, padded_m{0}, num_tiles{0}, c_in{0}, c_out{0}, kv{0}, split{1};
};

template <class Cfg>
__global__ __launch_bounds__(Cfg::kThreads, Cfg::kMinBlocks) void weight_grad_kernel(
    WeightGradParams<typename Cfg::Element> p) {
  using Element = typename Cfg::Element;
  constexpr int kTileM = Cfg::kTileM, kTileN = Cfg::kTileN, kTileK = Cfg::kTileK;
  constexpr int kStages = Cfg::kStages, kWarps = Cfg::kThreads / 32;
  extern __shared__ char smem_raw[];
  auto& smem = *reinterpret_cast<typename Cfg::SharedStorage*>(smem_raw);

  const int tile_m = blockIdx.x, tile_n = blockIdx.y;
  const int tap = blockIdx.z / p.split, part = blockIdx.z - tap * p.split;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;

  Tensor sA = make_tensor(make_smem_ptr(smem.a.data()), typename Cfg::SmemLayoutA{});  // (M,K,PIPE)
  Tensor sB = make_tensor(make_smem_ptr(smem.b.data()), typename Cfg::SmemLayoutB{});  // (N,K,PIPE)

  // Gathered global -> shared. The tiled copies only partition: the source of
  // each 16-byte chunk is the gathered row plus this thread's MN offset.
  typename Cfg::template GmemCopy<kTileM> copy_a;
  typename Cfg::template GmemCopy<kTileN> copy_b;
  auto thr_a = copy_a.get_slice(threadIdx.x);
  auto thr_b = copy_b.get_slice(threadIdx.x);
  Tensor tAsA = thr_a.partition_D(sA);  // (CPY,CPY_M,CPY_K,PIPE)
  Tensor tBsB = thr_b.partition_D(sB);  // (CPY,CPY_N,CPY_K,PIPE)
  Tensor tAcA = thr_a.partition_S(make_identity_tensor(make_shape(Int<kTileM>{}, Int<kTileK>{})));
  Tensor tBcB = thr_b.partition_S(make_identity_tensor(make_shape(Int<kTileN>{}, Int<kTileK>{})));
  constexpr int kChunksA = decltype(size<1>(tAsA))::value * decltype(size<2>(tAsA))::value;
  constexpr int kChunksB = decltype(size<1>(tBsB))::value * decltype(size<2>(tBsB))::value;
  static_assert(decltype(size<0>(tAsA))::value * sizeof(Element) == 16, "one cp.async per chunk");
  Tensor tAsA_f = group_modes<1, 3>(tAsA);  // (CPY, CHUNK, PIPE)
  Tensor tBsB_f = group_modes<1, 3>(tBsB);
  Tensor tAcA_f = group_modes<1, 3>(tAcA);  // (CPY, CHUNK) -> (m, k)
  Tensor tBcB_f = group_modes<1, 3>(tBcB);
  using CopyAtom = SM80_CP_ASYNC_CACHEALWAYS_ZFILL<uint128_t>;

  // The gathered row of each chunk for the K-tile the iterator points at,
  // fetched one K-tile ahead so the dependent load never sits in front of
  // the copies that need it.
  std::int32_t idx_a[kChunksA], idx_b[kChunksB];
  const auto load_idx = [&](int tile) {
    const int row0 = tile * kTileK;
    CUTE_UNROLL
    for (int i = 0; i < kChunksA; ++i) {
      const int r = row0 + get<1>(tAcA_f(_0{}, i));
      idx_a[i] = r < p.num_out ? p.argsort[r] : -1;
    }
    CUTE_UNROLL
    for (int i = 0; i < kChunksB; ++i)
      idx_b[i] = p.pairs[tap * p.padded_m + row0 + get<1>(tBcB_f(_0{}, i))];
  };
  const auto issue = [&](int stage) {
    const Element* a0 = p.grad_out + tile_m * kTileM;
    CUTE_UNROLL
    for (int i = 0; i < kChunksA; ++i) {
      const bool ok = idx_a[i] >= 0;
      const Element* src = a0 + std::uint32_t(ok ? idx_a[i] : 0) * std::uint32_t(p.c_out) +
                           get<0>(tAcA_f(_0{}, i));
      CopyAtom::copy(*reinterpret_cast<const uint128_t*>(src),
                     *reinterpret_cast<uint128_t*>(&tAsA_f(_0{}, i, stage)), ok);
    }
    const Element* b0 = p.features + tile_n * kTileN;
    CUTE_UNROLL
    for (int i = 0; i < kChunksB; ++i) {
      const bool ok = idx_b[i] >= 0;
      const Element* src = b0 + std::uint32_t(ok ? idx_b[i] : 0) * std::uint32_t(p.c_in) +
                           get<0>(tBcB_f(_0{}, i));
      CopyAtom::copy(*reinterpret_cast<const uint128_t*>(src),
                     *reinterpret_cast<uint128_t*>(&tBsB_f(_0{}, i, stage)), ok);
    }
  };

  typename Cfg::TiledMma tiled_mma;
  auto thr_mma = tiled_mma.get_thread_slice(threadIdx.x);
  Tensor tCrA = thr_mma.partition_fragment_A(sA(_, _, 0));  // (MMA,MMA_M,MMA_K)
  Tensor tCrB = thr_mma.partition_fragment_B(sB(_, _, 0));  // (MMA,MMA_N,MMA_K)
  auto accum = partition_fragment_C(tiled_mma, Shape<Int<kTileM>, Int<kTileN>>{});
  clear(accum);

  auto s2r_a = make_tiled_copy_A(typename Cfg::SmemCopyAtom{}, tiled_mma);
  auto s2r_b = make_tiled_copy_B(typename Cfg::SmemCopyAtom{}, tiled_mma);
  auto thr_s2r_a = s2r_a.get_thread_slice(threadIdx.x);
  auto thr_s2r_b = s2r_b.get_thread_slice(threadIdx.x);
  Tensor tCsA = thr_s2r_a.partition_S(sA);      // (CPY,CPY_M,CPY_K,PIPE)
  Tensor tCsB = thr_s2r_b.partition_S(sB);      // (CPY,CPY_N,CPY_K,PIPE)
  Tensor tCrA_v = thr_s2r_a.retile_D(tCrA);     // (CPY,CPY_M,CPY_K)
  Tensor tCrB_v = thr_s2r_b.retile_D(tCrB);     // (CPY,CPY_N,CPY_K)
  auto K_BLOCK_MAX = size<2>(tCrA);

  // The multistage loop over a list of row tiles, as in the forward's vendored
  // sm80 mainloop. Accumulates into `accum`; may run more than once.
  const auto reduce = [&](const std::int32_t* k_tile_iter, int k_tile_count) {
    load_idx(*k_tile_iter);
    CUTE_UNROLL
    for (int s = 0; s < kStages - 1; ++s) {
      if (k_tile_count > 0) issue(s);
      cp_async_fence();
      --k_tile_count;
      if (k_tile_count > 0) load_idx(*++k_tile_iter);
    }
    int smem_pipe_read = 0, smem_pipe_write = kStages - 1;
    Tensor tCsA_p = tCsA(_, _, _, smem_pipe_read);
    Tensor tCsB_p = tCsB(_, _, _, smem_pipe_read);
    if (K_BLOCK_MAX > 1) {
      cp_async_wait<kStages - 2>();
      __syncthreads();
      copy(s2r_a, tCsA_p(_, _, Int<0>{}), tCrA_v(_, _, Int<0>{}));
      copy(s2r_b, tCsB_p(_, _, Int<0>{}), tCrB_v(_, _, Int<0>{}));
    }
    CUTE_NO_UNROLL
    while (k_tile_count > -(kStages - 1)) {
      for_each(make_int_sequence<K_BLOCK_MAX>{}, [&](auto k_block) {
        if (k_block == K_BLOCK_MAX - 1) {
          tCsA_p = tCsA(_, _, _, smem_pipe_read);
          tCsB_p = tCsB(_, _, _, smem_pipe_read);
          cp_async_wait<kStages - 2>();
          __syncthreads();
        }
        auto k_block_next = (k_block + Int<1>{}) % K_BLOCK_MAX;
        copy(s2r_a, tCsA_p(_, _, k_block_next), tCrA_v(_, _, k_block_next));
        copy(s2r_b, tCsB_p(_, _, k_block_next), tCrB_v(_, _, k_block_next));
        if (k_block == 0) {
          if (k_tile_count > 0) issue(smem_pipe_write);
          cp_async_fence();
          --k_tile_count;
          if (k_tile_count > 0) load_idx(*++k_tile_iter);
          smem_pipe_write = smem_pipe_read;
          smem_pipe_read = (smem_pipe_read + 1 == kStages) ? 0 : smem_pipe_read + 1;
        }
        cute::gemm(tiled_mma, accum, tCrA(_, _, k_block), tCrB(_, _, k_block), accum);
      });
    }
    cp_async_wait<0>();
    __syncthreads();
  };

  // The row tiles this threadblock reduces: every `split`-th one from `part`,
  // kept only if its mask has this tap, taken kMaxTiles candidates at a time.
  // Reading the mask words in bulk here is what keeps a skipped tile from
  // costing a dependent global load inside the pipeline. The compaction keeps
  // candidate order, so with split 1 the reduction order -- and the result --
  // is the same on every run.
  const int candidates = part < p.num_tiles ? (p.num_tiles - 1 - part) / p.split + 1 : 0;
  for (int base = 0; base < candidates; base += kMaxTiles) {
    const int chunk = min(kMaxTiles, candidates - base);
    int count = 0;
    for (int i0 = 0; i0 < chunk; i0 += Cfg::kThreads) {
      const int i = i0 + int(threadIdx.x);
      const int t = part + (base + i) * p.split;
      const bool hit = i < chunk && ((p.tile_mask[t] >> tap) & 1u);
      const unsigned votes = __ballot_sync(0xffffffffu, hit);
      if (lane == 0) smem.warp_counts[warp] = __popc(votes);
      __syncthreads();
      int offset = count;
      for (int w = 0; w < warp; ++w) offset += smem.warp_counts[w];
      if (hit) smem.tiles[offset + __popc(votes & ((1u << lane) - 1u))] = t;
      for (int w = 0; w < kWarps; ++w) count += smem.warp_counts[w];
      __syncthreads();
    }
    if (count > 0) reduce(smem.tiles, count);
  }

  // Into the fp32 result. The fragment scatters a thread over rows and column
  // pairs; the output is small and the atomics few, so no staging. With a
  // single part this block owns its tile outright and stores it -- zeros
  // included -- which is also why the host clears the output only when there
  // are parts to add up.
  Tensor tCcC = thr_mma.partition_C(make_identity_tensor(Shape<Int<kTileM>, Int<kTileN>>{}));
  float* dst = p.grad_weight +
               (std::int64_t(tile_m) * kTileM * p.kv + tap) * p.c_in + tile_n * kTileN;
  const std::int64_t row_stride = std::int64_t(p.kv) * p.c_in;
  if (p.split == 1) {
    CUTE_UNROLL
    for (int i = 0; i < size(accum); ++i)
      dst[get<0>(tCcC(i)) * row_stride + get<1>(tCcC(i))] = accum(i);
  } else {
    CUTE_UNROLL
    for (int i = 0; i < size(accum); ++i)
      atomicAdd(dst + get<0>(tCcC(i)) * row_stride + get<1>(tCcC(i)), accum(i));
  }
}

/// Fill in a table entry from a configuration.
template <class Cfg>
constexpr WeightGradKernelDesc describe(const char* name) {
  return {name, Cfg::kDataType, Cfg::kTileM, Cfg::kTileN, Cfg::kTileK, Cfg::kStages,
          Cfg::kThreads};
}

using LaunchFn = Status (*)(const WeightGradArgs&, const Rulebook&, int split, cudaStream_t);

template <class Cfg>
Status launch(const WeightGradArgs& a, const Rulebook& rb, int split, cudaStream_t stream) {
  using Element = typename Cfg::Element;
  if (a.c_out % Cfg::kTileM != 0 || a.c_in % Cfg::kTileN != 0) return Status::kNoKernelForConfig;
  if (rb.tile_m != Cfg::kTileK || rb.padded_m % Cfg::kTileK != 0) return Status::kNoKernelForConfig;
  // 16-byte gathers along a row.
  if ((a.c_in * int(sizeof(Element))) % 16 != 0 || (a.c_out * int(sizeof(Element))) % 16 != 0)
    return Status::kInvalidArgument;

  WeightGradParams<Element> p{};
  p.features = static_cast<const Element*>(a.features);
  p.grad_out = static_cast<const Element*>(a.grad_out);
  p.grad_weight = a.grad_weight;
  p.pairs = rb.pairs_kernel.data;
  p.argsort = rb.mask_argsort.data;
  p.tile_mask = rb.tile_mask.data;
  p.num_out = rb.num_out;
  p.padded_m = rb.padded_m;
  p.num_tiles = rb.padded_m / Cfg::kTileK;
  p.c_in = a.c_in;
  p.c_out = a.c_out;
  p.kv = rb.kernel_volume;
  p.split = split;

  const std::size_t out_bytes = std::size_t(a.c_out) * a.c_in * rb.kernel_volume * sizeof(float);
  if (split > 1 && cudaMemsetAsync(a.grad_weight, 0, out_bytes, stream) != cudaSuccess)
    return Status::kCudaError;

  const int smem = int(sizeof(typename Cfg::SharedStorage));
  auto* kernel = weight_grad_kernel<Cfg>;
  if (smem > 48 * 1024 &&
      cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) !=
          cudaSuccess)
    return Status::kCudaError;
  const dim3 grid(unsigned(a.c_out / Cfg::kTileM), unsigned(a.c_in / Cfg::kTileN),
                  unsigned(rb.kernel_volume * split));
  kernel<<<grid, Cfg::kThreads, smem, stream>>>(p);
  return cudaPeekAtLastError() == cudaSuccess ? Status::kSuccess : Status::kCudaError;
}

}  // namespace t4sparse::train::detail
