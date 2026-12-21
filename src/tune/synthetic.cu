// SPDX-License-Identifier: Apache-2.0
//
// A rulebook with no geometry behind it, for timing candidate kernels where no
// real rulebook exists. Its statistics come from tune::measure_stats on a real
// rulebook; nothing here invents them.
//
// Three properties make a ranking measured here transfer to real data:
//
//   * a tile mask is drawn first and each point's mask is a subset of it,
//     because a tile mask is the OR over tile_m mask-sorted points and point
//     masks drawn independently would union to nearly every offset;
//   * tile counts are drawn uniformly with width sd*sqrt(12), so both the mean
//     and the spread match, and the spread decides whether a deeper pipeline pays;
//   * the gather is uniformly random; real rulebooks are 64-86% as scattered,
//     so uniform is a mildly pessimistic proxy.
//
// SyntheticRegret in tests/test_bench.cpp measures the cost of choosing on this
// data at real-data prices.
#include <cuda_runtime.h>

#include <cstdint>
#include <numeric>

#include "t4sparse/tune.hpp"
#include "t4sparse/types.hpp"

namespace t4sparse::tune {
namespace {

constexpr std::size_t kAlign = 256;
constexpr std::size_t align_up(std::size_t n) { return (n + kAlign - 1) / kAlign * kAlign; }

/// Turn measured statistics into the two draws the kernel needs: a fixed count
/// of offsets per point, and the range a tile's count is drawn from. Clamped so
/// a degenerate measurement or a 1x1x1 kernel still produces a usable rulebook.
inline void draws_from(const RulebookStats& s, int kv, int& point_taps,
                       int& tile_lo, int& tile_hi) {
  const double half = double(s.tile_taps_sd) * 1.7320508;  // sqrt(12)/2
  const auto clamp = [kv](double v, int lo) {
    int i = int(v + 0.5);
    if (i < lo) i = lo;
    if (i > kv) i = kv;
    return i;
  };
  point_taps = clamp(double(s.point_taps), 1);
  tile_lo = clamp(double(s.tile_taps) - half, 1);
  tile_hi = clamp(double(s.tile_taps) + half, tile_lo);
}

__device__ inline std::uint32_t mix(std::uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

/// `want` distinct bits of [0, kv), by selection sampling: bit k is taken with
/// probability (slots left)/(bits left), which lands on exactly `want` bits.
__device__ inline std::uint32_t pick_bits(std::uint32_t seed, int kv, int want) {
  std::uint32_t m = 0;
  int left = want < kv ? want : kv;
  for (int k = 0; k < kv && left > 0; ++k) {
    const std::uint32_t remaining = static_cast<std::uint32_t>(kv - k);
    if (mix(seed ^ (static_cast<std::uint32_t>(k) * 0x9e3779b9u)) % remaining <
        static_cast<std::uint32_t>(left)) {
      m |= 1u << k;
      --left;
    }
  }
  return m;
}

/// The same, restricted to the bits already set in `super` -- a point's offsets
/// have to be a subset of its tile's, or the tile would load taps no point uses.
__device__ inline std::uint32_t pick_within(std::uint32_t super, std::uint32_t seed,
                                           int want) {
  const int have = __popc(super);
  if (want >= have) return super;
  std::uint32_t out = 0;
  int left = want, seen = 0;
  for (std::uint32_t t = super; t != 0u; t &= t - 1u, ++seen) {
    const int k = __ffs(static_cast<int>(t)) - 1;
    const std::uint32_t remaining = static_cast<std::uint32_t>(have - seen);
    if (mix(seed ^ (static_cast<std::uint32_t>(k) * 0x85ebca6bu)) % remaining <
        static_cast<std::uint32_t>(left)) {
      out |= 1u << k;
      if (--left == 0) break;
    }
  }
  return out;
}

/// `m` indexes *sorted* rows throughout, which is what the mainloop and the
/// epilogue both use: A's gather index is pairs_kernel[kv][sorted row], and the
/// row predicate reads point_mask[mask_argsort[sorted row]].
__global__ void fill(std::int32_t* pairs_kernel, std::uint32_t* point_mask,
                     std::int32_t* mask_argsort, std::uint32_t* tile_mask,
                     int num_in, int num_out, int padded_m, int kv, int tile_m,
                     std::uint32_t perm_stride, int point_taps, int tile_lo,
                     int tile_hi) {
  const int m = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
  if (m >= padded_m) return;

  // The tile-level draw is made per kStatsRows rows, which is what the
  // statistics describe; the tile_mask emitted is at the rulebook's finer
  // granularity and is the OR of the point masks in each tile_m-row group,
  // exactly as index::build produces it. tile_mask is zeroed before this kernel.
  const int tile = m / kStatsRows;
  const std::uint32_t seed = mix(std::uint32_t(tile) + 0x1234567u);
  const int want = tile_lo + int(seed % std::uint32_t(tile_hi - tile_lo + 1));
  const std::uint32_t tmask = pick_bits(seed, kv, want);

  // Rows past num_out are the tile padding the index builder leaves behind: no
  // taps at all, as index::build writes them.
  const std::uint32_t pmask =
      m < num_out ? pick_within(tmask, mix(std::uint32_t(m) ^ 0x9e3779b9u), point_taps)
                  : 0u;
  if (pmask != 0u) atomicOr(tile_mask + m / tile_m, pmask);
  if (m < num_out) {
    // A permutation, like a real mask_argsort: the row predicate reads point_mask
    // through it, and the epilogue scatters through it, which an identity map
    // would coalesce. A stride coprime to num_out puts every write in its own
    // cache line.
    const int a = int((std::uint64_t(m) * perm_stride) % std::uint32_t(num_out));
    mask_argsort[m] = a;
    point_mask[a] = pmask;
  }

  for (int k = 0; k < kv; ++k) {
    // Absent taps are -1, as in src/index/build.cu: the cp.async mainloops
    // predicate them off, the TMA mainloop lets the hardware zero-fill them.
    pairs_kernel[std::size_t(k) * padded_m + m] =
        ((pmask >> k) & 1u) != 0u
            ? int(mix((std::uint32_t(m) << 5) ^ std::uint32_t(k) ^ 0xc2b2ae35u) %
                  std::uint32_t(num_in))
            : -1;
  }
}

}  // namespace

std::size_t synthetic_bytes(std::int32_t num_out, std::int32_t kernel_volume,
                            std::int32_t tile_m) noexcept {
  if (num_out <= 0 || kernel_volume <= 0 || tile_m <= 0 || kPadRows % tile_m != 0) return 0;
  const std::size_t padded = std::size_t(padded_rows(num_out));
  // pairs_kernel is [kv, padded]; the tile mask follows it in the same buffer,
  // which is how the plugin's rulebook tensor is laid out.
  return align_up(std::size_t(kernel_volume) * padded * 4) +
         align_up(padded / tile_m * 4) + align_up(std::size_t(num_out) * 4) * 2;
}

Status synthesize_rulebook(std::int32_t num_in, std::int32_t num_out,
                           std::int32_t kernel_volume, std::int32_t tile_m,
                           const RulebookStats& stats, Span<std::byte> scratch,
                           Rulebook& out, cudaStream_t stream) noexcept {
  if (num_in <= 0 || num_out <= 0 || kernel_volume <= 0 || tile_m <= 0)
    return Status::kInvalidArgument;
  if (!stats.valid()) return Status::kInvalidArgument;
  const std::size_t need = synthetic_bytes(num_out, kernel_volume, tile_m);
  if (scratch.data == nullptr || scratch.size < need) return Status::kInvalidArgument;

  const std::int32_t padded = padded_rows(num_out);
  const std::int32_t tiles = padded / tile_m;

  auto* base = reinterpret_cast<std::byte*>(scratch.data);
  std::size_t off = 0;
  auto* pk = reinterpret_cast<std::int32_t*>(base + off);
  off += align_up(std::size_t(kernel_volume) * padded * 4);
  auto* tm = reinterpret_cast<std::uint32_t*>(base + off);
  off += align_up(std::size_t(tiles) * 4);
  auto* pm = reinterpret_cast<std::uint32_t*>(base + off);
  off += align_up(std::size_t(num_out) * 4);
  auto* as = reinterpret_cast<std::int32_t*>(base + off);

  out = Rulebook{};
  out.pairs_kernel = {pk, std::size_t(kernel_volume) * padded};
  out.tile_mask = {tm, std::size_t(tiles)};
  out.point_mask = {pm, std::size_t(num_out)};
  out.mask_argsort = {as, std::size_t(num_out)};
  out.num_in = num_in;
  out.num_out = num_out;
  out.kernel_volume = kernel_volume;
  out.tile_m = tile_m;
  out.num_tiles = tiles;
  out.padded_m = padded;

  // Coprime to num_out, so m -> m * stride mod num_out is a permutation. Start
  // near the golden ratio for a stride that is large in both directions and walk
  // up until it is coprime, which takes a handful of steps at most.
  std::uint32_t stride = std::uint32_t(double(num_out) * 0.6180339887) | 1u;
  if (stride < 3u) stride = 3u;
  while (std::gcd(stride, std::uint32_t(num_out)) != 1u) stride += 2u;

  int point_taps = 0, tile_lo = 0, tile_hi = 0;
  draws_from(stats, kernel_volume, point_taps, tile_lo, tile_hi);

  constexpr int kThreads = 256;
  const int blocks = (padded + kThreads - 1) / kThreads;
  if (cudaMemsetAsync(tm, 0, std::size_t(tiles) * 4, stream) != cudaSuccess)
    return Status::kCudaError;
  fill<<<blocks, kThreads, 0, stream>>>(pk, pm, as, tm, num_in, num_out, padded,
                                        kernel_volume, tile_m, stride, point_taps,
                                        tile_lo, tile_hi);
  return cudaPeekAtLastError() == cudaSuccess ? Status::kSuccess : Status::kCudaError;
}

}  // namespace t4sparse::tune
