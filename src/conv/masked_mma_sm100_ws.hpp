// SPDX-License-Identifier: Apache-2.0
//
// ============================================================================
// Warp-specialized tcgen05 mainloop.
//
// Modelled on cutlass/gemm/collective/sm100_mma_cpasync_warpspecialized.hpp and
// the warp roles of cutlass/gemm/kernel/sm100_gemm_tma_warpspecialized.hpp
// (CUTLASS 4.7.0), but not copied: a two-barrier handshake is less code than
// upstream's PipelineUmmaConsumerAsync and persistent scheduler.
//
// Tensor memory limits the kernel to one resident CTA per SM, so the gather
// cannot hide behind other CTAs. Specialized warps coupled by per-stage
// mbarriers let the load warps run ahead of the MMA instead of meeting it at a
// CTA-wide barrier every K-tile.
//
// Roles, by warp index:
//
//   0 .. L-1     load      cp.async of A and B, L = the tiled copy's warp count
//   L .. L+3     epilogue  128 threads, because a 128-row tensor-memory
//                          accumulator is read 32 datapaths per warp
//   L+4          mma       one warp, because tcgen05.mma is issued by one thread
//
// The MMA warp is last because `tcgen05.ld` requires the issuing warp's index
// modulo 4 to equal the tensor-memory subpartition it reads (CUTLASS asserts
// `(threadIdx.x/32) % 4 == ((tmem_addr >> 16)/32) % 4`); for the same reason L
// is a multiple of four.
//
// Barriers:
//
//   full[s]      load -> mma       arrive count = load threads, via
//                                  cp.async.mbarrier.arrive.noinc; the phase
//                                  flips when the stage's copies have landed,
//                                  which also orders them before the MMA's read
//   empty[s]     mma -> load       arrive count = 1, via tcgen05.commit
//   acc_full[b]  mma -> epilogue   arrive count = 1, via tcgen05.commit
//   acc_empty[b] epilogue -> mma   arrive count = epilogue threads
//
// Each role keeps its own position, so the load warps run up to `Stages` K-tiles
// ahead of the MMA, and the MMA up to `kAccStages` output tiles ahead of the
// epilogue through the double-buffered tensor-memory accumulator.
// ============================================================================
#pragma once

#include <cuda.h>

#include <cute/arch/copy_sm90_tma.hpp>
#include <cute/arch/tmem_allocator_sm100.hpp>
#include <cute/arch/util.hpp>
#include <cute/tensor.hpp>
#include <cutlass/arch/barrier.h>
#include <cutlass/cutlass.h>

#include <cstdint>


namespace t4sparse::conv::detail {

using namespace cute;

/// Position in a ring of `N` mbarriers driven by a monotone counter. Each
/// barrier is used once per pass, so its phase parity follows from the counter,
/// which both sides advance identically.
template <int N>
struct RingPos {
  int idx;   ///< which barrier
  int use;   ///< how many times this barrier has been used before, 0-based

  CUTE_DEVICE explicit RingPos(int cnt) : idx(cnt % N), use(cnt / N) {}
  /// Parity to wait on for *this* use: the producer arrives once per use, so
  /// use u completes phase u.
  CUTE_DEVICE unsigned phase() const { return unsigned(use) & 1u; }
  /// Parity to wait on for the *previous* use of this barrier -- what a producer
  /// waits for before overwriting. Undefined at use 0, where there is nothing
  /// to wait for; callers guard with first().
  CUTE_DEVICE unsigned prev_phase() const { return unsigned(use - 1) & 1u; }
  CUTE_DEVICE bool first() const { return use == 0; }
};

/// How the load role moves bytes. In both modes A is gathered by cp.async, one
/// 16-byte chunk per thread per row, predicated off where the rulebook index is
/// -1.
///
///   kCpAsync  B by the tiled cp.async copy.
///   kTmaB     B by TMA, which removes B's share of the per-thread copies (two
///             thirds at TileN = 256).
enum LoadMode : int { kCpAsync = 0, kTmaB = 1 };

/// `LoadGroups` independent load groups each fill every LoadGroups-th K-tile.
/// A load thread's K-tile is a dependent chain (rulebook index load, then the
/// cp.async that uses it), and groups overlap that many chains; deeper pipelines
/// and wider tiled copies do not.

template <int Stages, class TileShape_, class ElementA_, class ElementB_,
          class TiledMma_, class GmemTiledCopyA_, class SmemLayoutAtomA_,
          class GmemTiledCopyB_, class SmemLayoutAtomB_, int LoadGroups = 1,
          int Mode = kCpAsync>
struct MaskedMmaSm100Ws {
  using TileShape = TileShape_;
  using ElementA = ElementA_;
  using ElementB = ElementB_;
  using TiledMma = TiledMma_;
  using GmemTiledCopyA = GmemTiledCopyA_;
  using GmemTiledCopyB = GmemTiledCopyB_;
  using SmemLayoutAtomA = SmemLayoutAtomA_;
  using SmemLayoutAtomB = SmemLayoutAtomB_;

  static constexpr int kStages = Stages;
  /// Tensor-memory accumulator buffers; two take the epilogue off the MMA's
  /// critical path.
  static constexpr int kAccStages = 2;
  static constexpr int kMode = Mode;
  static constexpr bool kTmaDesc = Mode == kTmaB;  ///< a TMA descriptor is needed
  static constexpr int kLoadGroups = LoadGroups;
  /// A group is the tiled copy's thread count.
  static constexpr int kGroupThreads = size(GmemTiledCopyA{});
  /// Arrivals that complete a stage's full barrier: every copying thread (via
  /// cp.async.mbarrier.arrive.noinc), plus one `arrive.expect_tx` for the
  /// TMA-issuing lane in kTmaB, whose bytes do the rest.
  static constexpr int kFullArrivals = Mode == kTmaB ? kGroupThreads + 1 : kGroupThreads;
  static constexpr int kTileBytesB =
      int(size<1>(TileShape{})) * int(size<2>(TileShape{})) * int(sizeof(ElementB));
  static constexpr int kLoadThreads = kGroupThreads * LoadGroups;
  static constexpr int kLoadWarps = kLoadThreads / 32;
  static constexpr int kEpilogueThreads = 128;
  static constexpr int kEpilogueWarps = kEpilogueThreads / 32;
  static constexpr int kThreads = kLoadThreads + kEpilogueThreads + 32;
  /// First warp of each role. See the header note on why the MMA warp is last.
  static constexpr int kEpilogueWarp0 = kLoadWarps;
  static constexpr int kMmaWarp = kLoadWarps + kEpilogueWarps;

  static_assert(Stages >= 2, "CpAsync mainloop must have at least 2 stages.");
  static_assert(kGroupThreads % 32 == 0, "The load role takes whole warps.");
  static_assert(LoadGroups >= 1 && Stages >= LoadGroups,
                "Each load group needs a stage of its own to be in flight.");
  static_assert(kLoadWarps % 4 == 0,
                "tcgen05.ld ties warp index mod 4 to the tensor-memory "
                "subpartition, so the epilogue role must start on a multiple "
                "of four warps.");
  static_assert(size(GmemTiledCopyA{}) == size(GmemTiledCopyB{}),
                "A and B must be copied by the same threads.");

  using MmaShapeA_MK = decltype(partition_shape_A(
      TiledMma{}, make_shape(size<0>(TileShape{}), size<2>(TileShape{}))));
  using MmaShapeB_NK = decltype(partition_shape_B(
      TiledMma{}, make_shape(size<1>(TileShape{}), size<2>(TileShape{}))));

  using LoadSmemLayoutA = decltype(tile_to_shape(
      SmemLayoutAtomA{},
      make_shape(size<0>(TileShape{}), size<2>(TileShape{}), Int<Stages>{})));
  using LoadSmemLayoutB = decltype(tile_to_shape(
      SmemLayoutAtomB{},
      make_shape(size<1>(TileShape{}), size<2>(TileShape{}), Int<Stages>{})));
  using MmaSmemLayoutA = decltype(UMMA::tile_to_mma_shape(
      SmemLayoutAtomA{}, append(MmaShapeA_MK{}, Int<Stages>{})));
  using MmaSmemLayoutB = decltype(UMMA::tile_to_mma_shape(
      SmemLayoutAtomB{}, append(MmaShapeB_NK{}, Int<Stages>{})));

  static_assert(cosize_v<LoadSmemLayoutA> == cosize_v<MmaSmemLayoutA>,
                "The cp.async and UMMA views of A must cover the same bytes.");
  static_assert(cosize_v<LoadSmemLayoutB> == cosize_v<MmaSmemLayoutB>,
                "The cp.async and UMMA views of B must cover the same bytes.");

  /// Widest c_out the epilogue's staged scale/bias table covers.
  static constexpr int kMaxCout = 1024;
  /// Staging for the 64-row epilogue: TileM x 64 columns of 16-bit output.
  /// One row per thread at 128 rows needs none; see the kernel.
  static constexpr int kEpiStageBytes =
      int(size<0>(TileShape{})) == 128 ? 16 : int(size<0>(TileShape{})) * 64 * 2;

  struct SharedStorage {
    alignas(16) char epi_stage[kEpiStageBytes];
    /// Per output channel: (alpha * per_channel_scale, bias), staged once per
    /// kernel so the epilogue reads one 8-byte broadcast per element instead
    /// of two dependent global loads.
    float2 epi[kMaxCout];
    // 1024-byte aligned because the TMA swizzle is a function of shared-memory
    // address bits [4,10), so a 128B-swizzled tile has to start on a 1 KB
    // boundary for the pattern to be the one the UMMA descriptor assumes.
    struct alignas(1024) TensorStorage {
      cute::array_aligned<ElementA, cute::cosize_v<LoadSmemLayoutA>> smem_a;
      cute::array_aligned<ElementB, cute::cosize_v<LoadSmemLayoutB>> smem_b;
    } tensors;
    alignas(8) std::uint64_t full[Stages];
    alignas(8) std::uint64_t empty[Stages];
    alignas(8) std::uint64_t acc_full[kAccStages];
    alignas(8) std::uint64_t acc_empty[kAccStages];
    alignas(4) std::uint32_t tmem_base;
  };

  MaskedMmaSm100Ws() = default;

  /// One thread only; the caller follows it with a CTA-wide barrier.
  CUTLASS_DEVICE static void init_barriers(char* smem_buf) {
    SharedStorage& st = *reinterpret_cast<SharedStorage*>(smem_buf);
    CUTLASS_PRAGMA_UNROLL
    for (int s = 0; s < Stages; ++s) {
      cutlass::arch::ClusterBarrier::init(&st.full[s], kFullArrivals);
      cutlass::arch::ClusterBarrier::init(&st.empty[s], 1);
    }
    CUTLASS_PRAGMA_UNROLL
    for (int b = 0; b < kAccStages; ++b) {
      cutlass::arch::ClusterBarrier::init(&st.acc_full[b], 1);
      cutlass::arch::ClusterBarrier::init(&st.acc_empty[b], kEpilogueThreads);
    }
  }

  /// Producer role: fill one output tile's K-tiles. `row_idx` is this tile's
  /// rows of the permuted rulebook for tap 0, taps `padded_m` apart; `cnt` is the
  /// running stage counter, advanced identically by the MMA warp. `tma_b` is
  /// used in kTmaB only.
  template <class TensorB, class KTileIterator>
  CUTLASS_DEVICE void load_tile(const ElementA* act, const std::int32_t* row_idx,
                                int padded_m, int c_in, TensorB gB,
                                const CUtensorMap* tma_b, int tile_n,
                                KTileIterator k_iter, int k_tile_count,
                                int thread_idx, char* smem_buf, int& cnt) {
    SharedStorage& st = *reinterpret_cast<SharedStorage*>(smem_buf);
    const int group = thread_idx / kGroupThreads;
    thread_idx -= group * kGroupThreads;
    const int lane = thread_idx % 32;
    Tensor sA = make_tensor(make_smem_ptr(st.tensors.smem_a.data()), LoadSmemLayoutA{});
    Tensor sB = make_tensor(make_smem_ptr(st.tensors.smem_b.data()), LoadSmemLayoutB{});
    constexpr int kTileK = int(size<2>(TileShape{}));
    constexpr int kTileN = int(size<1>(TileShape{}));

    GmemTiledCopyA gmem_tiled_copy_A;
    GmemTiledCopyB gmem_tiled_copy_B;
    auto thr_A = gmem_tiled_copy_A.get_slice(thread_idx);
    auto thr_B = gmem_tiled_copy_B.get_slice(thread_idx);
    // A's smem destinations and (row, col) coordinates come from the tiled
    // copy's partitioning; the *source* addresses are formed here, from the
    // index this thread loads itself, so the predicate is the index's sign and
    // the next K-tile's indices can be in flight while this one's copies issue.
    Tensor tAsA = thr_A.partition_D(sA);  // (CPY, ROWS, CHUNKS, STAGES)
    Tensor cA = make_identity_tensor(make_shape(size<0>(sA), size<1>(sA)));
    Tensor tAcA = thr_A.partition_S(cA);  // (CPY, ROWS, CHUNKS)
    Tensor tBgB = thr_B.partition_S(gB);
    Tensor tBsB = thr_B.partition_D(sB);
    constexpr int kRows = decltype(size<1>(tAsA))::value;
    constexpr int kChunks = decltype(size<2>(tAsA))::value;
    static_assert(decltype(size<0>(tAsA))::value == 16 / int(sizeof(ElementA)),
                  "one 16-byte cp.async per (row, chunk) per thread");
    using Atom = SM80_CP_ASYNC_CACHEALWAYS_ZFILL<uint128_t>;
    const std::uint64_t hint = std::uint64_t(TMA::CacheHintSm100::EVICT_NORMAL);

    auto step = [&](KTileIterator& it, int k, int by) {
      for (int s = 0; s < by && k + s + 1 < k_tile_count; ++s) ++it;
    };
    auto rows_of = [&](KTileIterator const& it, std::int32_t (&idx)[kRows]) {
      const int kv = get<1>(*it);
      CUTLASS_PRAGMA_UNROLL
      for (int m = 0; m < kRows; ++m)
        idx[m] = row_idx[std::int64_t(kv) * padded_m + get<0>(tAcA(_0{}, m, _0{}))];
    };

    // Group g fills the K-tiles with global index (cnt + k) % G == g, which keeps
    // a group's consecutive K-tiles exactly G <= Stages apart across tile
    // boundaries; the empty-barrier parity wait needs the producer at most one
    // ring pass ahead.
    int k = ((group - cnt) % LoadGroups + LoadGroups) % LoadGroups;
    step(k_iter, 0, k);
    std::int32_t idx[kRows];
    if (k < k_tile_count) rows_of(k_iter, idx);
    CUTLASS_PRAGMA_NO_UNROLL
    for (; k < k_tile_count; k += LoadGroups) {
      KTileIterator next = k_iter;
      step(next, k, LoadGroups);
      std::int32_t idx_next[kRows];
      if (k + LoadGroups < k_tile_count) rows_of(next, idx_next);

      const RingPos<Stages> pos(cnt + k);
      if (!pos.first())
        cutlass::arch::ClusterBarrier::wait(&st.empty[pos.idx], pos.prev_phase());
      const auto k_coord = *k_iter;
      const int kc = get<0>(k_coord), kv = get<1>(k_coord);
      const ElementA* a_base = act + kc * kTileK;

      if constexpr (Mode == kTmaB) {
        if (lane == 0 && thread_idx < 32) {
          cutlass::arch::ClusterTransactionBarrier::arrive_and_expect_tx(&st.full[pos.idx],
                                                                         kTileBytesB);
          // TMA coordinates: the descriptors are byte-typed (see
          // encode_tma_template), so the column is in bytes, the row in rows.
          SM90_TMA_LOAD_2D::copy(
              tma_b, &st.full[pos.idx], hint,
              reinterpret_cast<char*>(st.tensors.smem_b.data()) + std::size_t(pos.idx) * kTileBytesB,
              (kv * c_in + kc * kTileK) * int(sizeof(ElementB)), tile_n * kTileN);
        }
      } else {
        copy(gmem_tiled_copy_B, tBgB(_, _, _, k_coord), tBsB(_, _, _, pos.idx));
      }
      CUTLASS_PRAGMA_UNROLL
      for (int m = 0; m < kRows; ++m) {
        const bool present = idx[m] >= 0;
        const ElementA* src_row = a_base + std::int64_t(present ? idx[m] : 0) * c_in;
        CUTLASS_PRAGMA_UNROLL
        for (int c = 0; c < kChunks; ++c) {
          const auto* src = reinterpret_cast<const uint128_t*>(
              src_row + get<1>(tAcA(_0{}, m, c)));
          auto* dst = reinterpret_cast<uint128_t*>(&tAsA(_0{}, m, c, pos.idx));
          Atom::copy(*src, *dst, present);
        }
      }
      cutlass::arch::cpasync_barrier_arrive_noinc(&st.full[pos.idx]);

      k_iter = next;
      CUTLASS_PRAGMA_UNROLL
      for (int m = 0; m < kRows; ++m) idx[m] = idx_next[m];
    }
    cnt += k_tile_count;
  }

  /// Consumer role: one warp, issuing one tcgen05.mma per K-tile into
  /// accumulator buffer `acc_pos`.
  template <class FrgTensorC>
  CUTLASS_DEVICE void mma_tile(FrgTensorC& accum, int k_tile_count, char* smem_buf,
                               int& cnt, RingPos<kAccStages> acc_pos) {
    static_assert(is_tmem<typename FrgTensorC::engine_type>::value,
                  "Accumulator must be tmem resident.");
    SharedStorage& st = *reinterpret_cast<SharedStorage*>(smem_buf);
    Tensor sA = make_tensor(make_smem_ptr(st.tensors.smem_a.data()), MmaSmemLayoutA{});
    Tensor sB = make_tensor(make_smem_ptr(st.tensors.smem_b.data()), MmaSmemLayoutB{});
    Tensor tCrA = TiledMma::make_fragment_A(sA);
    Tensor tCrB = TiledMma::make_fragment_B(sB);

    // Wait for the epilogue to release this accumulator buffer.
    if (!acc_pos.first())
      cutlass::arch::ClusterBarrier::wait(&st.acc_empty[acc_pos.idx],
                                          acc_pos.prev_phase());

    TiledMma tiled_mma;
    tiled_mma.accumulate_ = UMMA::ScaleOut::Zero;  // the first MMA overwrites

    CUTLASS_PRAGMA_NO_UNROLL
    for (int k = 0; k < k_tile_count; ++k, ++cnt) {
      const RingPos<Stages> pos(cnt);
      cutlass::arch::ClusterBarrier::wait(&st.full[pos.idx], pos.phase());

      CUTLASS_PRAGMA_UNROLL
      for (int k_block = 0; k_block < size<2>(tCrA); ++k_block) {
        cute::gemm(tiled_mma, tCrA(_, _, k_block, pos.idx),
                   tCrB(_, _, k_block, pos.idx), accum);
        tiled_mma.accumulate_ = UMMA::ScaleOut::One;
      }
      // Frees the stage. tcgen05.commit arrives once every MMA issued before it
      // has completed, so this is also what orders the MMA against the refill.
      cutlass::arch::umma_arrive(&st.empty[pos.idx]);
    }
    cutlass::arch::umma_arrive(&st.acc_full[acc_pos.idx]);
  }
};

}  // namespace t4sparse::conv::detail
