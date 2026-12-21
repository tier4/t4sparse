// SPDX-License-Identifier: Apache-2.0
//
// The tuner's cache survives a rebuild, a stale entry degrades to a re-tune
// rather than to a different kernel, and a pick is available without device work.
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cmath>

#include <cstdio>
#include <unistd.h>
#include <string>
#include <vector>

#include "archs.hpp"
#include "cuda_helpers.hpp"
#include "golden.hpp"
#include "paths.hpp"
#include "t4sparse/index.hpp"
#include "t4sparse/registry.hpp"
#include "t4sparse/conv.hpp"
#include "t4sparse/tune.hpp"

namespace {

std::string temp_path(const char* stem) {
  return std::string("/tmp/rulebook_test_") + stem + "_" +
         std::to_string(::getpid()) + ".cache";
}

using test::spec_for;

}  // namespace

TEST(Tune, HeuristicAlwaysHasAnAnswerForPTv3) {
  for (int sm : test::kArchs)
    for (t4sparse::DataType dt : test::dtypes_on(sm))
      for (int c : test::kChannels)
        EXPECT_GE(t4sparse::tune::heuristic(spec_for(c), dt, 128, sm), 0)
            << "sm_" << sm << ": no fallback pick for " << test::dtype_name(dt)
            << ", c = " << c;
}

TEST(Tune, LayerKeyBucketsNearbyPointCounts) {
  const auto a = t4sparse::tune::LayerKey::make(spec_for(64), t4sparse::DataType::kF16,
                                                128, 100000, 120);
  const auto b = t4sparse::tune::LayerKey::make(spec_for(64), t4sparse::DataType::kF16,
                                                128, 116333, 120);
  const auto c = t4sparse::tune::LayerKey::make(spec_for(64), t4sparse::DataType::kF16,
                                                128, 3033, 120);
  EXPECT_EQ(a, b) << "a frame-to-frame point count change should not miss the cache";
  EXPECT_FALSE(a == c) << "two orders of magnitude apart should be separate entries";
}

TEST(Tune, CacheRoundTripsThroughAFile) {
  const std::string path = temp_path("roundtrip");
  const auto key = t4sparse::tune::LayerKey::make(spec_for(128),
                                                  t4sparse::DataType::kF16, 128,
                                                  21672, 120);
  // Any id the table has; the cache stores it, it does not interpret it.
  const std::int32_t id = 0;
  ASSERT_GT(t4sparse::registry::kernels().size, 0u);

  {
    t4sparse::tune::Cache c;
    c.insert(key, {id, 42.5f});
    ASSERT_EQ(c.save(path), t4sparse::Status::kSuccess);
  }
  t4sparse::tune::Cache loaded;
  ASSERT_EQ(loaded.load(path), t4sparse::Status::kSuccess);
  EXPECT_EQ(loaded.size(), 1u);

  t4sparse::tune::Choice got;
  ASSERT_TRUE(loaded.lookup(key, got));
  EXPECT_EQ(got.kernel_id, id);
  EXPECT_NEAR(got.microseconds, 42.5f, 1e-3);
  std::remove(path.c_str());
}

TEST(Tune, CacheKeysOnKernelNameNotIndex) {
  // An entry naming a kernel this binary lacks is dropped rather than resolved to
  // whatever occupies that table slot.
  if (!test::dtype_compiled(t4sparse::DataType::kF16))
    GTEST_SKIP() << "no f16 kernel in this build";
  const std::string path = temp_path("stale");
  {
    std::FILE* f = std::fopen(path.c_str(), "w");
    ASSERT_NE(f, nullptr);
    std::fprintf(f, "t4sparse-tune-cache 1\n");
    std::fprintf(f, "120 f16 64 64 27 128 16 f16_sm80_128x64x32_s3 11.0\n");
    std::fprintf(f, "120 f16 64 64 27 128 15 a_kernel_that_was_removed 9.0\n");
    std::fclose(f);
  }
  t4sparse::tune::Cache c;
  ASSERT_EQ(c.load(path), t4sparse::Status::kSuccess);
  EXPECT_EQ(c.size(), 1u) << "the entry naming a missing kernel must be dropped";

  t4sparse::tune::Choice got;
  const auto live = t4sparse::tune::LayerKey::make(spec_for(64),
                                                   t4sparse::DataType::kF16, 128,
                                                   1 << 16, 120);
  ASSERT_TRUE(c.lookup(live, got));
  EXPECT_STREQ(t4sparse::registry::kernels().data[got.kernel_id].name,
               "f16_sm80_128x64x32_s3");
  std::remove(path.c_str());
}

TEST(Tune, MissingCacheFileIsNotAnError) {
  t4sparse::tune::Cache c;
  EXPECT_EQ(c.load("/tmp/t4sparse_no_such_cache_file"), t4sparse::Status::kSuccess);
  EXPECT_EQ(c.size(), 0u);
}

TEST(Tune, RejectsAForeignFile) {
  const std::string path = temp_path("foreign");
  {
    std::FILE* f = std::fopen(path.c_str(), "w");
    std::fprintf(f, "not-our-format 7\n");
    std::fclose(f);
  }
  t4sparse::tune::Cache c;
  EXPECT_EQ(c.load(path), t4sparse::Status::kInvalidArgument);
  std::remove(path.c_str());
}

// End to end: build a rulebook from the fixture, let the tuner time the
// candidates, and check the pick lands in the cache.
class TuneEndToEnd : public ::testing::TestWithParam<int> {
 protected:
  void SetUp() override {
    T4SPARSE_SKIP_WITHOUT_GPU();
    T4SPARSE_SKIP_WITHOUT_DTYPE(t4sparse::DataType::kF16);
  }
};

TEST_P(TuneEndToEnd, SelectsAndCachesAKernel) {
  using namespace test;
  const int stage = GetParam();
  const std::string p = "enc" + std::to_string(stage) + "/";
  golden::File coords_f(t4sparse_test::kRulebooks);
  const auto& coord = coords_f.at(p + "coord");
  const int n = static_cast<int>(coord.shape[0]);
  const int c = kChannels[stage];

  t4sparse::ConvSpec spec;
  for (int d = 0; d < 3; ++d) spec.spatial_shape[d] = kSpatial[stage][d];
  spec.c_in = c;
  spec.c_out = c;

  std::vector<std::int32_t> batched(static_cast<std::size_t>(n) * 4);
  const auto* cc = coord.as<std::int32_t>();
  for (int i = 0; i < n; ++i) {
    batched[i * 4] = 0;
    for (int d = 0; d < 3; ++d) batched[i * 4 + 1 + d] = cc[i * 3 + d];
  }

  constexpr std::int32_t kTileM = t4sparse::kMaskRows;
  const auto ext = t4sparse::index::extents(spec, n, kTileM);
  const std::size_t ws = t4sparse::index::workspace_size(spec, n);
  Dev d_coords = upload(batched);
  Dev d_ws(ws), d_mask(ext.point_mask * 4);
  Dev d_argsort(ext.mask_argsort * 4), d_tile(ext.tile_mask * 4);
  Dev d_kpairs(ext.pairs_kernel * 4);

  t4sparse::Rulebook rb;
  rb.point_mask = {d_mask.as<std::uint32_t>(), ext.point_mask};
  rb.mask_argsort = {d_argsort.as<std::int32_t>(), ext.mask_argsort};
  rb.tile_mask = {d_tile.as<std::uint32_t>(), ext.tile_mask};
  rb.pairs_kernel = {d_kpairs.as<std::int32_t>(), ext.pairs_kernel};
  ASSERT_EQ(t4sparse::index::build(spec,
                                   {d_coords.as<const std::int32_t>(), batched.size()},
                                   n, kTileM, rb,
                                   {static_cast<std::byte*>(d_ws.get()), ws}, nullptr),
            t4sparse::Status::kSuccess);

  Dev d_feat(static_cast<std::size_t>(n) * c * 2);
  Dev d_w(static_cast<std::size_t>(c) * 27 * c * 2);
  Dev d_out(static_cast<std::size_t>(n) * c * 2);
  ASSERT_EQ(cudaMemset(d_feat.get(), 0, static_cast<std::size_t>(n) * c * 2),
            cudaSuccess);
  ASSERT_EQ(cudaMemset(d_w.get(), 0, static_cast<std::size_t>(c) * 27 * c * 2),
            cudaSuccess);

  t4sparse::conv::Args args;
  args.spec = spec;
  args.features = d_feat.get();
  args.weights = d_w.get();
  args.out = d_out.get();
  args.dtype = t4sparse::DataType::kF16;

  t4sparse::tune::Cache cache;
  t4sparse::tune::Choice choice;
  ASSERT_EQ(t4sparse::tune::select(args, rb, {}, cache, choice, nullptr),
            t4sparse::Status::kSuccess);
  ASSERT_GE(choice.kernel_id, 0);
  EXPECT_GT(choice.microseconds, 0.f);
  EXPECT_EQ(cache.size(), 1u) << "a measured pick must be cached";

  const auto& k = t4sparse::registry::kernels().data[choice.kernel_id];
  RecordProperty("kernel", k.name);
  RecordProperty("microseconds", std::to_string(choice.microseconds));
  RecordProperty("points", std::to_string(n));
  EXPECT_EQ(c % k.tile_n, 0);

  // Second call must hit the cache, not re-measure.
  t4sparse::tune::Choice again;
  ASSERT_EQ(t4sparse::tune::select(args, rb, {}, cache, again, nullptr),
            t4sparse::Status::kSuccess);
  EXPECT_EQ(again.kernel_id, choice.kernel_id);
  EXPECT_EQ(cache.size(), 1u);
}

INSTANTIATE_TEST_SUITE_P(PTv3Encoder, TuneEndToEnd, ::testing::Range(0, 5),
                         [](const testing::TestParamInfo<int>& i) {
                           return "enc" + std::to_string(i.param);
                         });

// A synthetic rulebook reproduces the statistics it is built from, and every
// candidate convolution runs on it.
TEST(Synthetic, ReproducesItsStatisticsAndRuns) {
  T4SPARSE_SKIP_WITHOUT_GPU();
  T4SPARSE_SKIP_WITHOUT_DTYPE(t4sparse::DataType::kF16);
  using namespace test;
  constexpr std::int32_t kN = 8192, kKv = 27, kTileM = t4sparse::kMaskRows, kC = 64;

  // The tile range stays below the kernel volume, so no clamping shifts the mean.
  t4sparse::tune::RulebookStats want;
  want.point_taps = 10.f;
  want.tile_taps = 15.f;
  want.tile_taps_sd = 4.f;
  want.num_out = kN;
  ASSERT_TRUE(want.valid());

  const std::size_t bytes = t4sparse::tune::synthetic_bytes(kN, kKv, kTileM);
  ASSERT_GT(bytes, 0u);
  Dev scratch(bytes);
  ASSERT_NE(scratch.get(), nullptr);

  t4sparse::Rulebook rb;
  ASSERT_EQ(t4sparse::tune::synthesize_rulebook(
                kN, kN, kKv, kTileM, want,
                {static_cast<std::byte*>(scratch.get()), bytes}, rb, nullptr),
            t4sparse::Status::kSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  // Round-trip through the same function a calibration pass would use.
  t4sparse::tune::RulebookStats got;
  ASSERT_EQ(t4sparse::tune::measure_stats(rb, got, nullptr),
            t4sparse::Status::kSuccess);
  EXPECT_NEAR(got.point_taps, want.point_taps, 0.5f);
  EXPECT_NEAR(got.tile_taps, want.tile_taps, 0.5f);
  // The spread matters: a flat tap count per tile removes the load imbalance
  // that decides between pipeline depths.
  EXPECT_NEAR(got.tile_taps_sd, want.tile_taps_sd, 0.8f);

  std::vector<std::uint32_t> pmask(kN), tmask(rb.num_tiles);
  std::vector<std::int32_t> argsort(kN), pairs(std::size_t(kKv) * rb.padded_m);
  ASSERT_EQ(cudaMemcpy(pmask.data(), rb.point_mask.data, kN * 4, cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(tmask.data(), rb.tile_mask.data, tmask.size() * 4,
                       cudaMemcpyDeviceToHost), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(argsort.data(), rb.mask_argsort.data, kN * 4,
                       cudaMemcpyDeviceToHost), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(pairs.data(), rb.pairs_kernel.data, pairs.size() * 4,
                       cudaMemcpyDeviceToHost), cudaSuccess);

  // mask_argsort must be a permutation: the row predicate reads point_mask
  // through it, and the epilogue scatters through it.
  std::vector<char> seen(kN, 0);
  for (auto a : argsort) {
    ASSERT_GE(a, 0);
    ASSERT_LT(a, kN);
    ASSERT_EQ(seen[a], 0) << "mask_argsort is not injective at " << a;
    seen[a] = 1;
  }

  // A sorted row's taps must be a subset of its tile's, or the mainloop would
  // predicate in offsets it never loads.
  for (std::int32_t m = 0; m < kN; ++m)
    EXPECT_EQ(pmask[argsort[m]] & ~tmask[m / kTileM], 0u)
        << "row " << m << " escapes its tile mask";
  // And every gather index has to be in range, with -1 marking an absent tap.
  for (std::int32_t k = 0; k < kKv; ++k)
    for (std::int32_t m = 0; m < kN; ++m) {
      const std::int32_t idx = pairs[std::size_t(k) * rb.padded_m + m];
      ASSERT_GE(idx, -1);
      ASSERT_LT(idx, kN);
    }

  // Run every candidate on it, as the plugin does.
  Dev feat(std::size_t(kN) * kC * 2), w(std::size_t(kC) * kKv * kC * 2);
  Dev out(std::size_t(kN) * kC * 2);
  ASSERT_EQ(cudaMemset(feat.get(), 0, std::size_t(kN) * kC * 2), cudaSuccess);
  ASSERT_EQ(cudaMemset(w.get(), 0, std::size_t(kC) * kKv * kC * 2), cudaSuccess);

  t4sparse::conv::Args args;
  args.spec.c_in = args.spec.c_out = kC;
  for (int d = 0; d < 3; ++d) args.spec.spatial_shape[d] = 64;
  args.features = feat.get();
  args.weights = w.get();
  args.out = out.get();
  args.dtype = t4sparse::DataType::kF16;

  t4sparse::tune::Choice choice;
  ASSERT_EQ(t4sparse::tune::measure(args, rb, {}, choice, nullptr),
            t4sparse::Status::kSuccess);
  EXPECT_GE(choice.kernel_id, 0);
  EXPECT_GT(choice.microseconds, 0.f);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

// Without statistics there is no synthetic rulebook; an uncalibrated model gets
// the shape heuristic.
TEST(Synthetic, RefusesToInventStatistics) {
  T4SPARSE_SKIP_WITHOUT_GPU();
  using namespace test;
  constexpr std::int32_t kN = 1024, kKv = 27, kTileM = t4sparse::kMaskRows;
  const std::size_t bytes = t4sparse::tune::synthetic_bytes(kN, kKv, kTileM);
  Dev scratch(bytes);
  ASSERT_NE(scratch.get(), nullptr);

  t4sparse::Rulebook rb;
  t4sparse::tune::RulebookStats none;  // default-constructed: nothing measured
  EXPECT_FALSE(none.valid());
  EXPECT_EQ(t4sparse::tune::synthesize_rulebook(
                kN, kN, kKv, kTileM, none,
                {static_cast<std::byte*>(scratch.get()), bytes}, rb, nullptr),
            t4sparse::Status::kInvalidArgument);
}
