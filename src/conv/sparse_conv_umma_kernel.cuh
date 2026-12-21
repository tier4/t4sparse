// SPDX-License-Identifier: Apache-2.0
//
// The tcgen05 masked implicit GEMM kernel, for the sm_100 family, including
// Thor, which has no warp-level fp8 MMA. Params, MaskedKTile and the scatter
// arithmetic come from sparse_conv_kernel.cuh; the difference is the
// accumulator, which lives in tensor memory and is read through a copy atom.
//
// The kernel is persistent, one CTA per SM looping over output tiles: a kernel
// that issues `tcgen05.alloc` gets one resident CTA per SM however little
// tensor memory it requests (CUDA reports this as a shared-memory limit). With
// no other CTA resident, the tile loop amortizes the prologue and warp
// specialization (masked_mma_sm100_ws.hpp) hides the gather latency.
#pragma once

#include <cute/arch/tmem_allocator_sm100.hpp>
#include <cute/atom/copy_traits_sm100.hpp>
#include <cute/tensor.hpp>
#include <cutlass/arch/barrier.h>
#include <cutlass/numeric_conversion.h>

#include "t4sparse/conv.hpp"
#include "t4sparse/registry.hpp"

#include "masked_mma_sm100_ws.hpp"
#include "sparse_conv_kernel.cuh"

// CuTe compiles an instruction the target lacks into a trap; refuse the target.
#if defined(__CUDA_ARCH__) &&                                                      \
    !(defined(CUTLASS_ARCH_TCGEN_ENABLED) && defined(CUTE_ARCH_TCGEN05_TMEM_ENABLED) && \
      defined(CUTE_ARCH_TMA_SM90_ENABLED))
#error "tcgen05 kernels need sm_100, 101, 103 or 110 with the a or f suffix"
#endif

namespace t4sparse::conv::detail {

using namespace cute;

/// The weight operand: (N,(C,KV)) -> weight index. KRSC is already K-major.
/// The channel mode is split as (TileK, chunks) with TileK *static* so that
/// local_tile leaves BLK_K statically sized. The gathered A operand has no
/// tensor here: the load role forms its addresses from the rulebook itself.
template <class TileK, class Element>
CUTE_DEVICE auto make_weights_b(const Element* weight, int c_in, int c_out,
                                int c_chunks, int kv) {
  return make_tensor(
      make_gmem_ptr(weight),
      make_layout(make_shape(c_out, make_shape(TileK{}, c_chunks, kv)),
                  make_stride(c_in * kv, make_stride(_1{}, TileK{}, c_in))));
}

/// Build a live 2-D TMA descriptor in `slot` from `tmpl`: same box, swizzle and
/// element type, this launch's base address and extents. Global memory only --
/// `cp.async.bulk.tensor` reads its descriptor from there -- and finished with
/// the release fence that publishes generic-proxy writes to the tensor-map
/// proxy. Dims and strides are in bytes: the templates are encoded as UINT8 so
/// one encoding serves every element width.
CUTE_DEVICE void patch_tma_2d(CUtensorMap* slot, const CUtensorMap* tmpl, const void* base,
                              std::uint32_t dim0_bytes, std::uint32_t dim1,
                              std::uint64_t stride1_bytes) {
  const auto* src = reinterpret_cast<const std::uint64_t*>(tmpl);
  auto* dst = reinterpret_cast<std::uint64_t*>(slot);
  CUTE_UNROLL
  for (int i = 0; i < int(sizeof(CUtensorMap) / 8); ++i) dst[i] = src[i];
  const std::uint64_t d = reinterpret_cast<std::uint64_t>(slot);
  asm volatile("tensormap.replace.tile.global_address.global.b1024.b64 [%0], %1;" ::"l"(d),
               "l"(reinterpret_cast<std::uint64_t>(base)));
  asm volatile("tensormap.replace.tile.global_dim.global.b1024.b32 [%0], 0, %1;" ::"l"(d),
               "r"(dim0_bytes));
  asm volatile("tensormap.replace.tile.global_dim.global.b1024.b32 [%0], 1, %1;" ::"l"(d),
               "r"(dim1));
  asm volatile("tensormap.replace.tile.global_stride.global.b1024.b64 [%0], 0, %1;" ::"l"(d),
               "l"(stride1_bytes));
  asm volatile("fence.proxy.tensormap::generic.release.gpu;" ::: "memory");
}

/// The matching acquire, by every thread that will issue copies through `slot`.
CUTE_DEVICE void tma_acquire(const CUtensorMap* slot) {
  asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0], 128;" ::"l"(
                   reinterpret_cast<std::uint64_t>(slot))
               : "memory");
}

/// The warp-specialized persistent tcgen05 kernel; masked_mma_sm100_ws.hpp
/// describes the roles and barriers. All roles walk the same tile sequence and
/// skip the same masked-out tiles, so the private stage counters of the load and
/// MMA warps agree without communication.
template <class Cfg>
__global__ __launch_bounds__(Cfg::kThreads, 1) void sparse_conv_umma_ws_kernel(
    Params<typename Cfg::Element, typename Cfg::ElementOut> p) {
  using ElementOut = typename Cfg::ElementOut;
  using TileM = typename Cfg::TileM;
  using TileN = typename Cfg::TileN;
  using TileK = typename Cfg::TileK;
  using Mainloop = typename Cfg::Mainloop;
  extern __shared__ char smem[];
  auto& st = *reinterpret_cast<typename Mainloop::SharedStorage*>(smem);

  const int tid = int(threadIdx.x);
  const int warp = tid / 32;
  const bool is_load = warp < Mainloop::kLoadWarps;
  const bool is_mma = warp == Mainloop::kMmaWarp;
  // 0..127 for the epilogue warps; out of range for the others, which never use
  // it. The epilogue role sits immediately after the load role so that its warp
  // indices modulo 4 match the tensor-memory subpartitions it reads -- see
  // masked_mma_sm100_ws.hpp.
  const int epi_tid = tid - Mainloop::kEpilogueWarp0 * 32;

  if (tid == 0) Mainloop::init_barriers(smem);
  // TMA descriptors: one thread copies the templates into this CTA's global
  // slots, patches in this launch's buffers and extents and releases them to the
  // async proxy; the load warps acquire them after the CTA barrier.
  CUtensorMap* tma_b = nullptr;
  if constexpr (Mainloop::kTmaDesc) {
    tma_b = p.tma_slots + blockIdx.x;
    if (tid == 0) {
      using Element = typename Cfg::Element;
      patch_tma_2d(tma_b, &p.tma_b, p.weight,
                   std::uint32_t(p.kv * p.c_in) * sizeof(Element), std::uint32_t(p.c_out),
                   std::uint64_t(p.kv * p.c_in) * sizeof(Element));
    }
  }
  // Epilogue table: (alpha * scale[n], bias[n]) per output channel.
  if (!is_load && !is_mma) {
    for (int n = epi_tid; n < p.c_out; n += Mainloop::kEpilogueThreads) {
      const float sc = p.alpha * (p.per_channel ? p.per_channel[n] : 1.f);
      st.epi[n] = make_float2(sc, p.bias ? p.bias[n] * p.bias_scale : 0.f);
    }
  }
  // Both accumulator buffers in one allocation: tcgen05.alloc wants a power of
  // two, and one call keeps the "same warp for every allocation" rule trivial.
  cute::TMEM::Allocator1Sm tmem_allocator{};
  if (is_mma) {
    tmem_allocator.allocate(Cfg::kTmemCols * Mainloop::kAccStages, &st.tmem_base);
    tmem_allocator.release_allocation_lock();
  }
  __syncthreads();  // publishes the barriers, the descriptors and the tmem base
  const std::uint32_t tmem_base = st.tmem_base;
  if constexpr (Mainloop::kTmaDesc) {
    if (is_load) tma_acquire(tma_b);
  }

  const int c_chunks = p.c_in / int(TileK{});
  auto mB = make_weights_b<TileK>(p.weight, p.c_in, p.c_out, c_chunks, p.kv);
  auto cta = make_shape(TileM{}, TileN{}, TileK{});

  typename Cfg::TiledMma tiled_mma;
  Tensor accum = Cfg::TiledMma::make_fragment_C(
      partition_shape_C(tiled_mma, take<0, 2>(cta)));

  // Epilogue partitioning over one TileM x EpiN accumulator slice. Every warp
  // builds it, with the slice index clamped for the load and MMA warps. A wide
  // TileN is drained slice by slice to bound the register footprint.
  using EpiN = typename Cfg::EpiN;
  static_assert(int(TileN{}) % int(EpiN{}) == 0, "TileN is drained in EpiN slices.");
  constexpr int kEpiSlices = int(TileN{}) / int(EpiN{});
  typename Cfg::EpiMma epi_mma;
  Tensor acc_slice = Cfg::EpiMma::make_fragment_C(
      partition_shape_C(epi_mma, make_shape(TileM{}, EpiN{})));
  auto tiled_t2r = make_tmem_copy(typename Cfg::TmemLoadAtom{},
                                  acc_slice(make_coord(_, _), _0{}, _0{}));
  auto thr_t2r = tiled_t2r.get_slice(is_load || is_mma ? 0 : epi_tid);
  Tensor cD = make_identity_tensor(make_shape(TileM{}, EpiN{}));
  Tensor tTR_cD = thr_t2r.partition_D(cD);
  // In the accumulator's own type: the tensor-memory load moves 32-bit words,
  // and an int32 accumulator read into floats would be its bits, not its value.
  Tensor tTR_rAcc = make_tensor<typename Cfg::ElementAcc>(shape(tTR_cD));

  Mainloop mainloop;
  const int tiles = p.num_tiles * p.tiles_n;
  int cnt = 0;      // running K-tile counter, kept in step by load and MMA
  int acc_seq = 0;  // running output-tile counter, kept in step by all three

  for (int t = int(blockIdx.x); t < tiles; t += int(gridDim.x)) {
    const int tile_m = t / p.tiles_n;
    const int tile_n = t - tile_m * p.tiles_n;
    const std::uint32_t mask = tile_mask_for(p.tile_mask, tile_m, int(TileM{}) / p.mask_rows);
    if (mask == 0) continue;
    const int k_tiles = __popc(mask) * c_chunks;
    const RingPos<Mainloop::kAccStages> acc_pos(acc_seq++);

    if (is_load) {
      MaskedKTile k_iter{mask, c_chunks};
      Tensor gB = local_tile(mB, make_shape(TileN{}, TileK{}), make_coord(tile_n, _));
      mainloop.load_tile(p.act, p.pairs + tile_m * int(TileM{}), p.padded_m, p.c_in, gB,
                         tma_b, tile_n, k_iter, k_tiles, tid, smem, cnt);
    } else if (is_mma) {
      accum.data() = tmem_base + acc_pos.idx * Cfg::kTmemCols;
      mainloop.mma_tile(accum, k_tiles, smem, cnt, acc_pos);
    } else {
      // One row per thread: the 32dp32b load gives lane l row l of its warp's
      // subpartition. The scatter row is looked up once per tile, before the
      // wait so its latency overlaps the MMA, and each slice is written with
      // 16-byte stores.
      const int m = tile_m * int(TileM{}) + get<0>(tTR_cD(0));
      const bool row_ok = m < p.num_out;
      const std::int64_t row = row_ok ? std::int64_t(p.argsort[m]) : 0;
      ElementOut* dst_row = p.out + row * p.c_out + tile_n * int(TileN{});

      cutlass::arch::ClusterBarrier::wait(&st.acc_full[acc_pos.idx],
                                          acc_pos.phase());
      CUTLASS_PRAGMA_NO_UNROLL
      for (int j = 0; j < kEpiSlices; ++j) {
        acc_slice.data() =
            tmem_base + acc_pos.idx * Cfg::kTmemCols + j * int(EpiN{});
        Tensor tTR_tAcc = thr_t2r.partition_S(acc_slice(make_coord(_, _), _0{}, _0{}));
        copy(tiled_t2r, tTR_tAcc, tTR_rAcc);
        cutlass::arch::fence_view_async_tmem_load();
        // Release the buffer as soon as the last slice's reads have retired,
        // before its scatter -- everything after this point is registers and
        // global stores, so the MMA warp can start the next tile straight away.
        if (j + 1 == kEpiSlices)
          cutlass::arch::ClusterBarrier::arrive(&st.acc_empty[acc_pos.idx]);
        const int n0 = tile_n * int(TileN{}) + j * int(EpiN{});

        if constexpr (int(TileM{}) != 128) {
          // 64-row tiles: a thread holds two rows and two-column runs, so the
          // slice is staged in shared memory and the four epilogue warps write
          // whole rows from it. Named barrier 1 is the epilogue role's own; the
          // load and MMA warps never take part.
          auto* stage = reinterpret_cast<ElementOut*>(st.epi_stage);
          static_assert(Mainloop::kEpiStageBytes >= int(TileM{}) * int(EpiN{}) * int(sizeof(ElementOut)),
                        "epilogue staging must hold one slice");
          CUTE_UNROLL
          for (int i = 0; i < size(tTR_rAcc); ++i) {
            const int r = get<0>(tTR_cD(i)), c = get<1>(tTR_cD(i));
            const float2 sb = st.epi[n0 + c];
            float v = fmaf(static_cast<float>(tTR_rAcc(i)), sb.x, sb.y);
            v = apply_act(v, p.act_type, p.act_alpha);
            stage[r * int(EpiN{}) + c] = cutlass::NumericConverter<ElementOut, float>{}(v);
          }
          cutlass::arch::NamedBarrier::sync(Mainloop::kEpilogueThreads, 1);
          constexpr int kPerStore = 16 / int(sizeof(ElementOut));
          constexpr int kChunksPerRow = int(EpiN{}) / kPerStore;
          for (int c = epi_tid; c < int(TileM{}) * kChunksPerRow; c += Mainloop::kEpilogueThreads) {
            const int r = c / kChunksPerRow, cc = c - r * kChunksPerRow;
            const int gm = tile_m * int(TileM{}) + r;
            if (gm >= p.num_out) continue;
            auto* dst = reinterpret_cast<uint128_t*>(
                p.out + std::int64_t(p.argsort[gm]) * p.c_out + n0 + cc * kPerStore);
            *dst = *reinterpret_cast<const uint128_t*>(stage + r * int(EpiN{}) + cc * kPerStore);
          }
          cutlass::arch::NamedBarrier::sync(Mainloop::kEpilogueThreads, 1);
          continue;
        }
        if (!row_ok) continue;

        alignas(16) ElementOut vals[int(EpiN{})];
        CUTE_UNROLL
        for (int i = 0; i < size(tTR_rAcc); ++i) {
          const float2 sb = st.epi[n0 + get<1>(tTR_cD(i))];
          // float for the floating-point atoms, int32 for int8; the scales are
          // applied in float either way, which is the dequantization.
          float v = fmaf(static_cast<float>(tTR_rAcc(i)), sb.x, sb.y);
          v = apply_act(v, p.act_type, p.act_alpha);
          vals[get<1>(tTR_cD(i))] = cutlass::NumericConverter<ElementOut, float>{}(v);
        }
        constexpr int kPerStore = 16 / int(sizeof(ElementOut));
        auto* dst = reinterpret_cast<uint128_t*>(dst_row + j * int(EpiN{}));
        CUTE_UNROLL
        for (int c = 0; c < int(EpiN{}) / kPerStore; ++c)
          dst[c] = reinterpret_cast<const uint128_t*>(vals)[c];
      }
    }
  }

  __syncthreads();
  if (is_mma)
    tmem_allocator.free(tmem_base, Cfg::kTmemCols * Mainloop::kAccStages);
}

/// Encodes a TMA template on the host: a 2-D byte tensor with the given box and
/// the swizzle of the UMMA atom for that row width, with placeholder address and
/// extents that the kernel replaces. The driver entry point is fetched as CUTLASS
/// does.
inline bool encode_tma_template(CUtensorMap& out, int box_bytes, int box_rows) {
  using Fn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
                          const cuuint64_t*, const cuuint64_t*, const cuuint32_t*,
                          const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                          CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
  static Fn fn = [] {
    void* f = nullptr;
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &f, cudaEnableDefault, &q) !=
        cudaSuccess)
      return Fn(nullptr);
    return reinterpret_cast<Fn>(f);
  }();
  if (fn == nullptr) return false;
  const CUtensorMapSwizzle sw = box_bytes >= 128 ? CU_TENSOR_MAP_SWIZZLE_128B
                                : box_bytes >= 64 ? CU_TENSOR_MAP_SWIZZLE_64B
                                                  : CU_TENSOR_MAP_SWIZZLE_32B;
  // Placeholder extents equal to the box; the address is any 16-byte-aligned
  // non-null value, since encoding does not dereference it.
  const cuuint64_t dims[2] = {cuuint64_t(box_bytes), cuuint64_t(box_rows)};
  const cuuint64_t strides[1] = {cuuint64_t(box_bytes)};
  const cuuint32_t box[2] = {cuuint32_t(box_bytes), cuuint32_t(box_rows)};
  const cuuint32_t estride[2] = {1, 1};
  return fn(&out, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, reinterpret_cast<void*>(std::uintptr_t(4096)),
            dims, strides, box, estride, CU_TENSOR_MAP_INTERLEAVE_NONE, sw,
            CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) ==
         CUDA_SUCCESS;
}

template <class Cfg>
Status launch_umma(const Args& args, const Rulebook& rb, Workspace ws, cudaStream_t stream) {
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

  // One CTA per SM: a kernel that allocates tensor memory gets one resident CTA,
  // so further blocks would only queue.
  static const int sms = [] {
    int n = 0, dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 1;
    cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
    return n > 0 ? n : 1;
  }();
  const int tiles = p.num_tiles * p.tiles_n;
  if (tiles <= 0) return Status::kSuccess;
  const dim3 grid(static_cast<unsigned>(tiles < sms ? tiles : sms));

  if (c_out > Cfg::Mainloop::kMaxCout) return Status::kNoKernelForConfig;
  if constexpr (Cfg::Mainloop::kTmaDesc) {
    // The B template once per configuration; slots from the caller's workspace.
    struct Template {
      CUtensorMap b{};
      bool ok{false};
    };
    static const Template t = [] {
      Template r;
      r.ok = encode_tma_template(r.b, kTileK * int(sizeof(Element)), kTileN);
      return r;
    }();
    if (!t.ok) return Status::kCudaError;
    const auto base = reinterpret_cast<std::uintptr_t>(ws.data);
    const std::uintptr_t aligned = (base + 127) & ~std::uintptr_t(127);
    if (ws.data == nullptr ||
        aligned + std::size_t(grid.x) * sizeof(CUtensorMap) > base + ws.size)
      return Status::kWorkspaceTooSmall;
    p.tma_b = t.b;
    p.tma_slots = reinterpret_cast<CUtensorMap*>(aligned);
  }

  const int smem = int(sizeof(typename Cfg::Mainloop::SharedStorage));
  auto* kernel = &sparse_conv_umma_ws_kernel<Cfg>;
  if (smem > 48 * 1024 &&
      cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           smem) != cudaSuccess)
    return Status::kCudaError;

  kernel<<<grid, Cfg::kThreads, smem, stream>>>(p);
  return cudaPeekAtLastError() == cudaSuccess ? Status::kSuccess : Status::kCudaError;
}

}  // namespace t4sparse::conv::detail
