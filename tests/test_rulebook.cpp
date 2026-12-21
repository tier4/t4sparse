// SPDX-License-Identifier: Apache-2.0
//
// Conformance of index::build against spconv's rulebooks for the PTv3 encoder.
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <vector>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <ostream>
#include <string>

#include "cuda_helpers.hpp"
#include "golden.hpp"
#include "paths.hpp"
#include "t4sparse/index.hpp"
#include "rulebook_view.hpp"

namespace {

// The five PTv3 encoder stages, from tools/inspect_onnx.py.
struct Stage {
  int index;
  int spatial[3];
};
constexpr Stage kStages[] = {
    {0, {2048, 2048, 67}}, {1, {1024, 1024, 33}}, {2, {512, 512, 16}},
    {3, {256, 256, 8}},    {4, {128, 128, 4}},
};

void PrintTo(const Stage& s, std::ostream* os) {
  *os << "{index: " << s.index << ", spatial: " << s.spatial[0] << 'x' << s.spatial[1] << 'x'
      << s.spatial[2] << '}';
}

class DeviceBuffer {
 public:
  explicit DeviceBuffer(std::size_t bytes) {
    if (bytes && cudaMalloc(&p_, bytes) != cudaSuccess) p_ = nullptr;
  }
  ~DeviceBuffer() { if (p_) cudaFree(p_); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  void* get() const { return p_; }

 private:
  void* p_{nullptr};
};

/// Points whose pairs depend on spconv's hash table: a coordinate outside the
/// spatial shape, whose packed key aliases a real cell, or one sharing its
/// packed key with another point. spconv resolves those through an insert race
/// and index::build deterministically, so the rulebooks must agree everywhere else.
std::vector<char> irregular_points(const golden::Tensor& coord, const int spatial[3]) {
  const auto* c = coord.as<std::int32_t>();
  const std::int64_t n = coord.shape[0];
  std::vector<std::uint64_t> keys(n);
  std::vector<char> irregular(n, 0);
  for (std::int64_t i = 0; i < n; ++i) {
    keys[i] = (static_cast<std::uint64_t>(c[i * 3 + 0]) * spatial[1] + c[i * 3 + 1]) *
                  spatial[2] + c[i * 3 + 2];
    for (int d = 0; d < 3; ++d) irregular[i] |= c[i * 3 + d] < 0 || c[i * 3 + d] >= spatial[d];
  }
  std::vector<std::uint64_t> sorted = keys;
  std::sort(sorted.begin(), sorted.end());
  for (std::int64_t i = 0; i < n; ++i) {
    const auto lo = std::lower_bound(sorted.begin(), sorted.end(), keys[i]);
    const auto hi = std::upper_bound(sorted.begin(), sorted.end(), keys[i]);
    if (hi - lo > 1) irregular[i] = 1;
  }
  return irregular;
}

class RulebookConformance : public ::testing::TestWithParam<Stage> {
 protected:
  void SetUp() override { T4SPARSE_SKIP_WITHOUT_GPU(); }
};

}  // namespace

// The rulebook matches spconv's pair_fwd at every (kernel offset, point) that
// involves no irregular point.
TEST_P(RulebookConformance, MatchesReference) {
  const Stage stage = GetParam();
  const std::string prefix = "enc" + std::to_string(stage.index) + "/";
  if (!std::filesystem::exists(t4sparse_test::kSpconvReference)) GTEST_SKIP() << "no spconv reference";
  golden::File coords(t4sparse_test::kRulebooks);
  golden::File spconv(t4sparse_test::kSpconvReference);
  const auto& coord = coords.at(prefix + "coord");
  const auto& expected = spconv.at(prefix + "pair_fwd");

  const std::int32_t num_in = static_cast<std::int32_t>(coord.shape[0]);
  const std::int32_t kv = static_cast<std::int32_t>(expected.shape[0]);

  t4sparse::ConvSpec spec;
  for (int d = 0; d < 3; ++d) spec.spatial_shape[d] = stage.spatial[d];
  spec.submanifold = true;

  // Reference coords are [N, 3]; the library takes [N, ndim+1] with batch first.
  std::vector<std::int32_t> batched(static_cast<std::size_t>(num_in) * 4);
  const auto* c = coord.as<std::int32_t>();
  for (std::int32_t i = 0; i < num_in; ++i) {
    batched[i * 4 + 0] = 0;
    for (int d = 0; d < 3; ++d) batched[i * 4 + 1 + d] = c[i * 3 + d];
  }

  DeviceBuffer d_coords(batched.size() * sizeof(std::int32_t));
  ASSERT_NE(d_coords.get(), nullptr) << "cudaMalloc failed";
  ASSERT_EQ(cudaMemcpy(d_coords.get(), batched.data(),
                       batched.size() * sizeof(std::int32_t),
                       cudaMemcpyHostToDevice),
            cudaSuccess);

  constexpr std::int32_t kTileM = t4sparse::kMaskRows;
  const auto ext = t4sparse::index::extents(spec, num_in, kTileM);
  const std::size_t ws_bytes = t4sparse::index::workspace_size(spec, num_in);
  DeviceBuffer d_ws(ws_bytes);
  DeviceBuffer d_mask(ext.point_mask * sizeof(std::uint32_t));
  DeviceBuffer d_argsort(ext.mask_argsort * sizeof(std::int32_t));
  DeviceBuffer d_tile(ext.tile_mask * sizeof(std::uint32_t));
  DeviceBuffer d_kpairs(ext.pairs_kernel * sizeof(std::int32_t));

  t4sparse::Rulebook rb;
  rb.point_mask = {static_cast<std::uint32_t*>(d_mask.get()), ext.point_mask};
  rb.mask_argsort = {static_cast<std::int32_t*>(d_argsort.get()), ext.mask_argsort};
  rb.tile_mask = {static_cast<std::uint32_t*>(d_tile.get()), ext.tile_mask};
  rb.pairs_kernel = {static_cast<std::int32_t*>(d_kpairs.get()), ext.pairs_kernel};

  const t4sparse::Status st = t4sparse::index::build(
      spec, {static_cast<const std::int32_t*>(d_coords.get()), batched.size()},
      num_in, kTileM, rb,
      {static_cast<std::byte*>(d_ws.get()), ws_bytes}, nullptr);

  ASSERT_EQ(st, t4sparse::Status::kSuccess)
      << "index::build returned '" << t4sparse::to_string(st) << "'";

  EXPECT_EQ(rb.num_out, num_in) << "submanifold preserves the point set";
  EXPECT_EQ(rb.kernel_volume, kv);

  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  const std::vector<std::int32_t> got = t4sparse_test::natural_pairs(rb);

  // Every differing entry must involve an irregular point -- as the row, or as
  // the point either side names. Everywhere else the two rulebooks are identical.
  const auto* want = expected.as<std::int32_t>();
  const std::vector<char> irregular = irregular_points(coord, stage.spatial);
  std::size_t mismatches = 0, unexplained = 0;
  std::string sample;
  for (std::size_t i = 0; i < got.size(); ++i) {
    if (got[i] == want[i]) continue;
    ++mismatches;
    const std::int32_t m = static_cast<std::int32_t>(i % num_in);
    const bool explained = irregular[m] || (got[i] >= 0 && irregular[got[i]]) ||
                           (want[i] >= 0 && irregular[want[i]]);
    if (!explained && ++unexplained <= 8)
      sample += "\n  pair[" + std::to_string(i / num_in) + "][" + std::to_string(m) +
                "] = " + std::to_string(got[i]) + ", spconv says " + std::to_string(want[i]);
  }
  RecordProperty("irregular_points",
                 std::to_string(std::count(irregular.begin(), irregular.end(), char{1})));
  RecordProperty("mismatched_entries", std::to_string(mismatches));
  EXPECT_EQ(unexplained, 0u) << unexplained << " differing entries involve no irregular point:"
                             << sample;
}

// Each tile mask covers the point masks of its tile and sorting keeps every
// valid pair, which is what makes offset skipping safe.
TEST_P(RulebookConformance, TileMaskCoversEveryValidPair) {
  const Stage stage = GetParam();
  if (!std::filesystem::exists(t4sparse_test::kSpconvReference)) GTEST_SKIP() << "no spconv reference";
  golden::File spconv(t4sparse_test::kSpconvReference);
  const auto& expected = spconv.at("enc" + std::to_string(stage.index) + "/pair_mask");
  const std::int32_t n = static_cast<std::int32_t>(expected.numel());
  ASSERT_GT(n, 0);

  golden::File coords_f(t4sparse_test::kRulebooks);
  const auto& coord = coords_f.at("enc" + std::to_string(stage.index) + "/coord");
  std::vector<std::int32_t> batched(static_cast<std::size_t>(n) * 4);
  const auto* c = coord.as<std::int32_t>();
  for (std::int32_t i = 0; i < n; ++i) {
    batched[i * 4] = 0;
    for (int d = 0; d < 3; ++d) batched[i * 4 + 1 + d] = c[i * 3 + d];
  }
  DeviceBuffer d_coords(batched.size() * sizeof(std::int32_t));
  ASSERT_EQ(cudaMemcpy(d_coords.get(), batched.data(),
                       batched.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice),
            cudaSuccess);

  t4sparse::ConvSpec spec;
  for (int d = 0; d < 3; ++d) spec.spatial_shape[d] = stage.spatial[d];
  constexpr std::int32_t kTileM = t4sparse::kMaskRows;
  const auto ext = t4sparse::index::extents(spec, n, kTileM);
  DeviceBuffer d_ws(t4sparse::index::workspace_size(spec, n));
  DeviceBuffer d_mask(ext.point_mask * sizeof(std::uint32_t));
  DeviceBuffer d_argsort(ext.mask_argsort * sizeof(std::int32_t));
  DeviceBuffer d_tile(ext.tile_mask * sizeof(std::uint32_t));
  DeviceBuffer d_kpairs(ext.pairs_kernel * sizeof(std::int32_t));

  t4sparse::Rulebook rb;
  rb.point_mask = {static_cast<std::uint32_t*>(d_mask.get()), ext.point_mask};
  rb.mask_argsort = {static_cast<std::int32_t*>(d_argsort.get()), ext.mask_argsort};
  rb.tile_mask = {static_cast<std::uint32_t*>(d_tile.get()), ext.tile_mask};
  rb.pairs_kernel = {static_cast<std::int32_t*>(d_kpairs.get()), ext.pairs_kernel};

  ASSERT_EQ(t4sparse::index::build(
                spec, {static_cast<const std::int32_t*>(d_coords.get()), batched.size()},
                n, kTileM, rb,
                {static_cast<std::byte*>(d_ws.get()),
                 t4sparse::index::workspace_size(spec, n)},
                nullptr),
            t4sparse::Status::kSuccess);

  std::vector<std::uint32_t> mask(ext.point_mask), tile(ext.tile_mask);
  std::vector<std::int32_t> argsort(ext.mask_argsort);
  ASSERT_EQ(cudaMemcpy(mask.data(), rb.point_mask.data, mask.size() * 4,
                       cudaMemcpyDeviceToHost), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(tile.data(), rb.tile_mask.data, tile.size() * 4,
                       cudaMemcpyDeviceToHost), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(argsort.data(), rb.mask_argsort.data, argsort.size() * 4,
                       cudaMemcpyDeviceToHost), cudaSuccess);

  // spconv stores pair_mask in its own sorted order, so compare per point
  // through its mask_argsort.
  const auto* want = expected.as<std::uint32_t>();
  const auto* want_order =
      spconv.at("enc" + std::to_string(stage.index) + "/mask_argsort").as<std::int32_t>();
  const std::vector<char> irregular = irregular_points(coord, stage.spatial);
  const std::vector<std::int32_t> got_pairs = t4sparse_test::natural_pairs(rb);
  const auto* want_pairs =
      spconv.at("enc" + std::to_string(stage.index) + "/pair_fwd").as<std::int32_t>();
  std::size_t bad = 0;
  for (std::int32_t i = 0; i < n; ++i) {
    const std::int32_t pt = want_order[i];
    if (mask[pt] == want[i]) continue;
    // A regular point's mask may still differ if one of its neighbours is an
    // irregular point, so only count the differing *bits* that name none.
    std::uint32_t diff = mask[pt] ^ want[i];
    for (int k = 0; k < 32; ++k)
      if ((diff >> k) & 1u) {
        const std::int32_t nb = std::max(got_pairs[std::size_t(k) * n + pt],
                                         want_pairs[std::size_t(k) * n + pt]);
        bad += !(irregular[pt] || (nb >= 0 && irregular[nb]));
      }
  }
  EXPECT_EQ(bad, 0u) << bad << " point-mask bits differ from spconv without an irregular "
                     << "point involved";

  // argsort must be a permutation, sorted by mask
  std::vector<char> seen(n, 0);
  for (std::int32_t i = 0; i < n; ++i) {
    ASSERT_GE(argsort[i], 0);
    ASSERT_LT(argsort[i], n);
    ASSERT_FALSE(seen[argsort[i]]) << "argsort is not a permutation";
    seen[argsort[i]] = 1;
    if (i) EXPECT_LE(mask[argsort[i - 1]], mask[argsort[i]]) << "not mask-sorted";
  }

  // and the tile mask must cover every point in its tile
  for (std::int32_t i = 0; i < n; ++i) {
    const std::uint32_t t = tile[i / kTileM];
    ASSERT_EQ(mask[argsort[i]] & ~t, 0u)
        << "tile " << i / kTileM << " drops offsets needed by row " << i;
  }
}

// Pooled PTv3 stages contain points at coordinate == spatial_shape, where a key
// packed with the declared shape aliases (x, y, Z) onto (x, y+1, 0); the
// fixture must exercise that case.
TEST_P(RulebookConformance, PooledStagesHavePointsAtTheSpatialShape) {
  const Stage stage = GetParam();
  golden::File coords(t4sparse_test::kRulebooks);
  const auto& coord = coords.at("enc" + std::to_string(stage.index) + "/coord");
  const auto* c = coord.as<std::int32_t>();
  std::int64_t out_of_range = 0;
  for (std::int64_t i = 0; i < coord.shape[0]; ++i)
    for (int d = 0; d < 3; ++d)
      if (c[i * 3 + d] >= stage.spatial[d]) { ++out_of_range; break; }
  if (stage.index > 0) {
    EXPECT_GT(out_of_range, 0)
        << "expected boundary points at this stage; fixture may be stale";
  }
  RecordProperty("points_at_or_past_spatial_shape", std::to_string(out_of_range));
}

INSTANTIATE_TEST_SUITE_P(PTv3Encoder, RulebookConformance,
                         ::testing::ValuesIn(kStages),
                         [](const testing::TestParamInfo<Stage>& i) {
                           return "enc" + std::to_string(i.param.index);
                         });
