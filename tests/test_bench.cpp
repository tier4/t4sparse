// SPDX-License-Identifier: Apache-2.0
//
// Per-candidate timings on the PTv3 encoder fixture, recorded as test
// properties. The tests assert only that every candidate launches, and that
// tuning on a synthetic rulebook picks nearly as well as tuning on the real one.
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "cuda_helpers.hpp"
#include "golden.hpp"
#include "paths.hpp"
#include "t4sparse/conv.hpp"
#include "t4sparse/index.hpp"
#include "t4sparse/device.hpp"
#include "t4sparse/registry.hpp"
#include "t4sparse/tune.hpp"

using namespace test;

namespace {

/// A rulebook built from one encoder stage of the fixture, plus device buffers
/// wide enough for the widest element type.
struct Stage {
  t4sparse::ConvSpec spec{};
  t4sparse::Rulebook rb{};
  t4sparse::conv::Args args{};
  int points{0};
  int channels{0};

  explicit Stage(int stage) {
    const std::string p = "enc" + std::to_string(stage) + "/";
    golden::File coords_f(t4sparse_test::kRulebooks);
    const auto& coord = coords_f.at(p + "coord");
    points = static_cast<int>(coord.shape[0]);
    channels = kChannels[stage];

    for (int d = 0; d < 3; ++d) spec.spatial_shape[d] = kSpatial[stage][d];
    spec.c_in = spec.c_out = channels;

    std::vector<std::int32_t> batched(static_cast<std::size_t>(points) * 4);
    const auto* cc = coord.as<std::int32_t>();
    for (int i = 0; i < points; ++i) {
      batched[i * 4] = 0;
      for (int d = 0; d < 3; ++d) batched[i * 4 + 1 + d] = cc[i * 3 + d];
    }

    const auto ext = t4sparse::index::extents(spec, points, kTileM);
    const std::size_t ws = t4sparse::index::workspace_size(spec, points);
    d_coords = upload(batched);
    d_ws = Dev(ws);
    d_mask = Dev(ext.point_mask * 4);
    d_argsort = Dev(ext.mask_argsort * 4);
    d_tile = Dev(ext.tile_mask * 4);
    d_kpairs = Dev(ext.pairs_kernel * 4);
    rb.point_mask = {d_mask.as<std::uint32_t>(), ext.point_mask};
    rb.mask_argsort = {d_argsort.as<std::int32_t>(), ext.mask_argsort};
    rb.tile_mask = {d_tile.as<std::uint32_t>(), ext.tile_mask};
    rb.pairs_kernel = {d_kpairs.as<std::int32_t>(), ext.pairs_kernel};
    ok = t4sparse::index::build(
             spec, {d_coords.as<const std::int32_t>(), batched.size()}, points,
             kTileM, rb, {static_cast<std::byte*>(d_ws.get()), ws},
             nullptr) == t4sparse::Status::kSuccess;

    // Two bytes per element covers every timed type.
    const std::size_t feat = static_cast<std::size_t>(points) * channels * 2;
    const std::size_t wts = static_cast<std::size_t>(channels) * 27 * channels * 2;
    d_feat = Dev(feat);
    d_w = Dev(wts);
    d_out = Dev(feat);
    cudaMemset(d_feat.get(), 0, feat);
    cudaMemset(d_w.get(), 0, wts);

    args.spec = spec;
    args.features = d_feat.get();
    args.weights = d_w.get();
    args.out = d_out.get();
  }

  /// The synthetic rulebook the plugin tunes against at engine-build time,
  /// synthesized from the real rulebook's statistics.
  t4sparse::Rulebook synthetic() {
    const std::int32_t kv = 27;
    t4sparse::Rulebook out{};
    t4sparse::tune::RulebookStats stats;
    if (t4sparse::tune::measure_stats(rb, stats, nullptr) != t4sparse::Status::kSuccess)
      return out;
    const std::size_t bytes = t4sparse::tune::synthetic_bytes(points, kv, kTileM);
    if (d_synth.get() == nullptr) d_synth = Dev(bytes);
    if (d_synth.get() == nullptr) return out;
    t4sparse::tune::synthesize_rulebook(
        points, points, kv, kTileM, stats,
        {static_cast<std::byte*>(d_synth.get()), bytes}, out, nullptr);
    cudaDeviceSynchronize();
    return out;
  }

  /// Re-run index::build on the same buffers, for timing it.
  bool rebuild() {
    const std::size_t ws = t4sparse::index::workspace_size(spec, points);
    return t4sparse::index::build(
               spec, {d_coords.as<const std::int32_t>(), std::size_t(points) * 4}, points,
               kTileM, rb, {static_cast<std::byte*>(d_ws.get()), ws}, nullptr) ==
           t4sparse::Status::kSuccess;
  }

  static constexpr std::int32_t kTileM = t4sparse::kMaskRows;
  bool ok{false};

 private:
  Dev d_coords, d_ws, d_mask, d_argsort, d_tile, d_kpairs;
  Dev d_feat, d_w, d_out, d_synth;
};

/// Median of `iters` launches after `warmup`, robust to a descheduled launch.
float time_kernel(t4sparse::conv::Args args, const t4sparse::Rulebook& rb,
                  std::int32_t kernel_id, int warmup = 10, int iters = 50) {
  args.kernel_id = kernel_id;
  for (int i = 0; i < warmup; ++i)
    if (t4sparse::conv::implicit_gemm(args, rb, conv_workspace(), nullptr) !=
        t4sparse::Status::kSuccess)
      return -1.f;
  if (cudaDeviceSynchronize() != cudaSuccess) return -1.f;

  cudaEvent_t a, b;
  cudaEventCreate(&a);
  cudaEventCreate(&b);
  std::vector<float> ms(iters);
  for (int i = 0; i < iters; ++i) {
    cudaEventRecord(a);
    if (t4sparse::conv::implicit_gemm(args, rb, conv_workspace(), nullptr) !=
        t4sparse::Status::kSuccess) {
      cudaEventDestroy(a);
      cudaEventDestroy(b);
      return -1.f;
    }
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    cudaEventElapsedTime(&ms[i], a, b);
  }
  cudaEventDestroy(a);
  cudaEventDestroy(b);
  std::sort(ms.begin(), ms.end());
  return ms[iters / 2] * 1000.f;  // microseconds
}

}  // namespace

class KernelBench : public ::testing::TestWithParam<int> {
 protected:
  void SetUp() override { T4SPARSE_SKIP_WITHOUT_GPU(); }
};

TEST_P(KernelBench, TimesEveryCandidate) {
  const int stage = GetParam();
  Stage s(stage);
  ASSERT_TRUE(s.ok) << "rulebook build failed";

  const auto table = t4sparse::registry::kernels();
  const t4sparse::DataType dts[] = {t4sparse::DataType::kF16, t4sparse::DataType::kBF16,
                                    t4sparse::DataType::kE4M3, t4sparse::DataType::kS8};

  std::printf("\nenc%d: %d points, c = %d\n", stage, s.points, s.channels);
  for (auto dt : dts) {
    std::int32_t ids[t4sparse::registry::kMaxKernels];
    const std::size_t n =
        t4sparse::registry::candidates(s.spec, dt, Stage::kTileM, t4sparse::device_sm(),
                                       ids, t4sparse::registry::kMaxKernels);
    // T4SPARSE_ONLY=<substring> times only the matching kernels.
    const char* only = std::getenv("T4SPARSE_ONLY");
    for (std::size_t i = 0; i < n; ++i) {
      if (only != nullptr && std::strstr(table.data[ids[i]].name, only) == nullptr) continue;
      t4sparse::conv::Args args = s.args;
      args.dtype = dt;
      const float us = time_kernel(args, s.rb, ids[i]);
      EXPECT_GT(us, 0.f) << table.data[ids[i]].name << " failed to launch";
      std::printf("  %-28s %9.2f us\n", table.data[ids[i]].name, us);
      RecordProperty(table.data[ids[i]].name, std::to_string(us));
    }
  }
}

/// The rulebook build per stage, a fixed cost per layer.
class IndexBench : public ::testing::TestWithParam<int> {
 protected:
  void SetUp() override { T4SPARSE_SKIP_WITHOUT_GPU(); }
};

TEST_P(IndexBench, TimesTheRulebookBuild) {
  const int stage = GetParam();
  Stage s(stage);
  ASSERT_TRUE(s.ok) << "rulebook build failed";
  cudaEvent_t a, b;
  ASSERT_EQ(cudaEventCreate(&a), cudaSuccess);
  ASSERT_EQ(cudaEventCreate(&b), cudaSuccess);
  for (int i = 0; i < 5; ++i) ASSERT_TRUE(s.rebuild());
  std::vector<float> ms(20);
  for (auto& m : ms) {
    cudaEventRecord(a);
    ASSERT_TRUE(s.rebuild());
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    cudaEventElapsedTime(&m, a, b);
  }
  std::sort(ms.begin(), ms.end());
  std::printf("  index::build enc%d (%d points)  %9.2f us\n", stage, s.points,
              ms[ms.size() / 2] * 1000.f);
  cudaEventDestroy(a);
  cudaEventDestroy(b);
}

INSTANTIATE_TEST_SUITE_P(PTv3Encoder, IndexBench, ::testing::Range(0, 5),
                         [](const ::testing::TestParamInfo<int>& i) {
                           return "enc" + std::to_string(i.param);
                         });

INSTANTIATE_TEST_SUITE_P(PTv3Encoder, KernelBench, ::testing::Range(0, 5),
                         [](const testing::TestParamInfo<int>& i) {
                           return "enc" + std::to_string(i.param);
                         });

// TensorRT's build phase has no rulebook, so the plugin tunes on
// tune::synthesize_rulebook. Regret is the real-data cost of the kernel the
// synthetic timings pick, relative to the best real time; rankings need not
// match, since near-equal candidates are interchangeable. The shape heuristic
// is charged the same way against a looser limit.
class SyntheticRegret : public ::testing::TestWithParam<int> {
 protected:
  void SetUp() override { T4SPARSE_SKIP_WITHOUT_GPU(); }
};

TEST_P(SyntheticRegret, PicksNearlyAsWellAsRealData) {
  const int stage = GetParam();
  Stage s(stage);
  ASSERT_TRUE(s.ok) << "rulebook build failed";
  t4sparse::Rulebook synth = s.synthetic();
  ASSERT_NE(synth.pairs_kernel.data, nullptr);

  const auto table = t4sparse::registry::kernels();
  const t4sparse::DataType dts[] = {t4sparse::DataType::kF16, t4sparse::DataType::kBF16,
                                    t4sparse::DataType::kE4M3, t4sparse::DataType::kS8};

  std::printf("\nenc%d: %d points, c = %d\n", stage, s.points, s.channels);
  for (auto dt : dts) {
    std::int32_t ids[t4sparse::registry::kMaxKernels];
    const std::size_t n =
        t4sparse::registry::candidates(s.spec, dt, Stage::kTileM, t4sparse::device_sm(),
                                       ids, t4sparse::registry::kMaxKernels);
    if (n < 2) continue;  // nothing to choose, nothing to regret
    const std::int32_t heuristic =
        t4sparse::tune::heuristic(s.spec, dt, Stage::kTileM, t4sparse::device_sm());
    const std::size_t h = std::size_t(std::find(ids, ids + n, heuristic) - ids);
    ASSERT_LT(h, n) << "the heuristic picks a kernel that is not a candidate";

    std::vector<float> real(n), fake(n);
    for (std::size_t i = 0; i < n; ++i) {
      t4sparse::conv::Args args = s.args;
      args.dtype = dt;
      real[i] = time_kernel(args, s.rb, ids[i]);
      fake[i] = time_kernel(args, synth, ids[i]);
      ASSERT_GT(real[i], 0.f) << table.data[ids[i]].name << " failed on real data";
      ASSERT_GT(fake[i], 0.f) << table.data[ids[i]].name << " failed on synthetic";
    }
    const auto best = [](const std::vector<float>& v) {
      return std::size_t(std::min_element(v.begin(), v.end()) - v.begin());
    };
    const std::size_t r = best(real), f = best(fake);
    const double regret = real[f] / real[r] - 1.0;
    const double h_regret = real[h] / real[r] - 1.0;

    std::printf("  %-5s %-28s %8s  %8s\n", dtype_name(dt), "", "real", "synth");
    for (std::size_t i = 0; i < n; ++i)
      std::printf("        %-28s %8.2f  %8.2f%s%s%s\n", table.data[ids[i]].name,
                  real[i], fake[i], i == r ? "  <- real best" : "",
                  i == f ? "  <- synth best" : "", i == h ? "  <- heuristic" : "");
    std::printf("        regret %.1f%%  heuristic regret %.1f%%\n", 100.0 * regret,
                100.0 * h_regret);
    RecordProperty(std::string("regret_") + dtype_name(dt), std::to_string(regret));
    RecordProperty(std::string("heuristic_regret_") + dtype_name(dt), std::to_string(h_regret));
    EXPECT_LT(regret, 0.10) << "tuning on synthetic data would cost "
                            << 100.0 * regret << "% at enc" << stage;
    EXPECT_LT(h_regret, 0.10) << "the shape heuristic's pick would cost "
                              << 100.0 * h_regret << "% at enc" << stage;
  }
}

INSTANTIATE_TEST_SUITE_P(PTv3Encoder, SyntheticRegret, ::testing::Range(0, 5),
                         [](const testing::TestParamInfo<int>& i) {
                           return "enc" + std::to_string(i.param);
                         });
