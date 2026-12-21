// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>

#include "t4sparse/conv.hpp"
#include "t4sparse/types.hpp"

namespace t4sparse::tune {

/// Identifies a layer for caching. Point counts are bucketed by power of two, so
/// an entry applies across frames of similar size.
struct LayerKey {
  DataType dtype{DataType::kF16};
  std::int32_t c_in{0};
  std::int32_t c_out{0};
  std::int32_t kernel_volume{0};
  std::int32_t tile_m{0};
  std::int32_t point_bucket{0};  ///< floor(log2(num_points))
  std::int32_t arch{0};          ///< SM version x10, e.g. 120

  static LayerKey make(const ConvSpec& spec, DataType dt, std::int32_t tile_m,
                       std::int32_t num_points, std::int32_t arch) noexcept;

  bool operator==(const LayerKey& o) const noexcept;
  std::string to_string() const;
};

struct Choice {
  std::int32_t kernel_id{-1};
  float microseconds{0.f};
};

struct Options {
  int warmup_iters{3};
  int timed_iters{10};
};

/// Rows per tile the statistics are defined over, independent of the rulebook's
/// mask granularity and of any kernel's TileM.
constexpr std::int32_t kStatsRows = 128;

/// Rulebook statistics: enough to synthesise a stand-in rulebook for timing.
/// They depend on the data, not on the device.
struct RulebookStats {
  float point_taps{0.f};     ///< mean popcount(point_mask), over points
  float tile_taps{0.f};      ///< mean popcount of a kStatsRows-row tile's mask, over non-empty tiles
  /// Standard deviation of tile_taps. The mask sort makes tile costs uneven, and
  /// without this spread the stand-in mis-ranks pipeline depths (21% slower on a
  /// 512-channel fp8 layer).
  float tile_taps_sd{0.f};
  /// Point count the statistics were measured at.
  std::int32_t num_out{0};

  bool valid() const noexcept {
    return num_out > 0 && point_taps >= 1.f && tile_taps >= point_taps &&
           tile_taps_sd >= 0.f;
  }
};

/// Measure the statistics of a built rulebook. The tile statistics depend on
/// this library's mask sort, so they are defined here.
///
/// Synchronous: reads the rulebook back to the host.
Status measure_stats(const Rulebook& rb, RulebookStats& out,
                     cudaStream_t stream) noexcept;

/// Device scratch synthesize_rulebook() needs for this problem size.
std::size_t synthetic_bytes(std::int32_t num_out, std::int32_t kernel_volume,
                            std::int32_t tile_m) noexcept;

/// Build a rulebook with the statistics `stats` and no geometry behind it, for
/// timing only: TensorRT's build phase times plugins on unfilled buffers, which
/// are invalid indices for this one.
///
/// `out` is filled in completely, with its spans carved from `scratch`.
Status synthesize_rulebook(std::int32_t num_in, std::int32_t num_out,
                           std::int32_t kernel_volume, std::int32_t tile_m,
                           const RulebookStats& stats, Span<std::byte> scratch,
                           Rulebook& out, cudaStream_t stream) noexcept;

/// The shape-only pick for this layer on an sm_`sm` device, or -1.
std::int32_t heuristic(const ConvSpec& spec, DataType dt, std::int32_t tile_m,
                       int sm) noexcept;

/// Time every candidate on this problem and return the fastest. Runs the kernels
/// on the given buffers and rulebook. All candidates compute the same result, so
/// a stale choice costs only performance.
Status measure(const conv::Args& args, const Rulebook& rb, const Options& opts,
               Choice& out, cudaStream_t stream) noexcept;

/// Persistent tuning cache.
///
/// Entries record the kernel name, not its table index, because indices differ
/// between builds.
class Cache {
 public:
  Cache();
  ~Cache();
  Cache(Cache&&) noexcept;
  Cache& operator=(Cache&&) noexcept;

  bool lookup(const LayerKey& key, Choice& out) const noexcept;
  void insert(const LayerKey& key, const Choice& choice);

  /// A missing file loads as an empty cache.
  Status load(const std::string& path);
  Status save(const std::string& path) const;

  std::size_t size() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/// Cache lookup, then measurement, then heuristic.
Status select(const conv::Args& args, const Rulebook& rb, const Options& opts,
              Cache& cache, Choice& out, cudaStream_t stream) noexcept;

}  // namespace t4sparse::tune
