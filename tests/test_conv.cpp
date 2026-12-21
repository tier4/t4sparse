// SPDX-License-Identifier: Apache-2.0
//
// Conformance of conv::implicit_gemm against spconv's output, and of each
// element type against fp16.
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "cuda_helpers.hpp"
#include "rulebook_view.hpp"
#include "golden.hpp"
#include "paths.hpp"
#include "t4sparse/conv.hpp"
#include "t4sparse/index.hpp"
#include "t4sparse/device.hpp"
#include "t4sparse/registry.hpp"

using namespace test;

TEST(Conv, RejectsMalformedArguments) {
  T4SPARSE_SKIP_WITHOUT_GPU();
  t4sparse::conv::Args args;
  t4sparse::Rulebook rb;
  // Null buffers are a caller bug whatever the data type.
  EXPECT_EQ(t4sparse::conv::implicit_gemm(args, rb, conv_workspace(), nullptr),
            t4sparse::Status::kInvalidArgument);

  Dev d(64);
  ASSERT_NE(d.get(), nullptr);
  args.features = args.weights = d.get();
  args.out = d.get();
  rb.pairs_kernel = {d.as<std::int32_t>(), 16};
  rb.mask_argsort = {d.as<std::int32_t>(), 16};
  rb.tile_mask = {d.as<std::uint32_t>(), 16};
  rb.tile_m = t4sparse::kMaskRows;
  args.spec.c_in = args.spec.c_out = 64;

  // No f32 kernel is compiled into this binary (see T4SPARSE_DTYPES).
  args.dtype = t4sparse::DataType::kF32;
  EXPECT_EQ(t4sparse::conv::implicit_gemm(args, rb, conv_workspace(), nullptr),
            t4sparse::Status::kNoKernelForConfig);

  // An id past the end of the table is a caller bug, not a missing kernel.
  args.dtype = t4sparse::DataType::kF16;
  args.kernel_id = 9999;
  EXPECT_EQ(t4sparse::conv::implicit_gemm(args, rb, conv_workspace(), nullptr),
            t4sparse::Status::kInvalidArgument);

  // The epilogue divides by the output scale.
  args.kernel_id = -1;
  args.scales.output = 0.f;
  EXPECT_EQ(t4sparse::conv::implicit_gemm(args, rb, conv_workspace(), nullptr),
            t4sparse::Status::kInvalidArgument);
}

// The exported PTv3 encoder weights are KRSC, [c_out, k0, k1, k2, c_in].
TEST(Conv, WeightsAreKRSC) {
  golden::File f(t4sparse_test::kWeights);
  const auto names = f.names();
  ASSERT_FALSE(names.empty());
  for (const auto& n : names) {
    const auto& w = f.at(n);
    ASSERT_EQ(w.shape.size(), 5u) << n;
    EXPECT_EQ(w.shape[1], 3) << n;
    EXPECT_EQ(w.shape[2], 3) << n;
    EXPECT_EQ(w.shape[3], 3) << n;
    EXPECT_EQ(w.shape[0], w.shape[4])
        << n << ": PTv3 encoder convs are square (c_in == c_out)";
  }
}

class ConvConformance : public ::testing::TestWithParam<int> {
 protected:
  void SetUp() override {
    T4SPARSE_SKIP_WITHOUT_GPU();
    T4SPARSE_SKIP_WITHOUT_DTYPE(t4sparse::DataType::kF16);
  }
};

// On identical features, weights and coordinates the fp16 output matches
// spconv's within the rounding of a different kernel-offset order.
TEST_P(ConvConformance, MatchesSpconvReference) {
  const int stage = GetParam();
  if (!std::filesystem::exists(t4sparse_test::kSpconvReference)) GTEST_SKIP() << "no spconv reference";

  const std::string p = "enc" + std::to_string(stage) + "/";
  golden::File ref(t4sparse_test::kSpconvReference);
  golden::File coords_f(t4sparse_test::kRulebooks);
  const auto& coord = coords_f.at(p + "coord");
  const auto& feats = ref.at(p + "features");
  const auto& weights = ref.at(p + "weights");
  const auto& expect = ref.at(p + "output");

  const int n = static_cast<int>(coord.shape[0]);
  const int c = kChannels[stage];
  ASSERT_EQ(feats.shape[0], n);
  ASSERT_EQ(feats.shape[1], c);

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
  const std::size_t ws_bytes = t4sparse::index::workspace_size(spec, n);

  Dev d_coords = upload(batched);
  Dev d_ws(ws_bytes);
  Dev d_mask(ext.point_mask * 4);
  Dev d_argsort(ext.mask_argsort * 4), d_tile(ext.tile_mask * 4);
  Dev d_kpairs(ext.pairs_kernel * 4);
  ASSERT_NE(d_kpairs.get(), nullptr);

  t4sparse::Rulebook rb;
  rb.point_mask = {d_mask.as<std::uint32_t>(), ext.point_mask};
  rb.mask_argsort = {d_argsort.as<std::int32_t>(), ext.mask_argsort};
  rb.tile_mask = {d_tile.as<std::uint32_t>(), ext.tile_mask};
  rb.pairs_kernel = {d_kpairs.as<std::int32_t>(), ext.pairs_kernel};

  ASSERT_EQ(t4sparse::index::build(spec,
                                   {d_coords.as<const std::int32_t>(), batched.size()},
                                   n, kTileM, rb,
                                   {static_cast<std::byte*>(d_ws.get()), ws_bytes},
                                   nullptr),
            t4sparse::Status::kSuccess);

  // Absent neighbours are predicated off, so the feature matrix has one row per point.
  std::vector<std::uint16_t> feat_padded(static_cast<std::size_t>(n) * c, 0);
  std::memcpy(feat_padded.data(), feats.data.data(), feats.data.size());
  Dev d_feat = upload(feat_padded);
  std::vector<std::uint16_t> w(weights.numel());
  std::memcpy(w.data(), weights.data.data(), weights.data.size());
  Dev d_w = upload(w);
  Dev d_out(static_cast<std::size_t>(n) * c * 2);
  ASSERT_EQ(cudaMemset(d_out.get(), 0, static_cast<std::size_t>(n) * c * 2), cudaSuccess);

  t4sparse::conv::Args args;
  args.spec = spec;
  args.features = d_feat.get();
  args.weights = d_w.get();
  args.out = d_out.get();
  args.dtype = t4sparse::DataType::kF16;

  ASSERT_EQ(t4sparse::conv::implicit_gemm(args, rb, conv_workspace(), nullptr),
            t4sparse::Status::kSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  std::vector<std::uint16_t> got(static_cast<std::size_t>(n) * c);
  ASSERT_EQ(cudaMemcpy(got.data(), d_out.get(), got.size() * 2, cudaMemcpyDeviceToHost),
            cudaSuccess);

  // Rows whose rulebook row differs from spconv's gather different inputs and
  // are excluded from the comparison.
  const std::vector<std::int32_t> ours_pairs = t4sparse_test::natural_pairs(rb);
  const auto& ref_pairs = ref.at(p + "pair_fwd");
  const auto* rp = ref_pairs.as<std::int32_t>();
  const int kv = static_cast<int>(ref_pairs.shape[0]);
  std::vector<char> row_differs(n, 0);
  for (int k = 0; k < kv; ++k)
    for (int m = 0; m < n; ++m)
      if (ours_pairs[std::size_t(k) * n + m] != rp[std::size_t(k) * n + m])
        row_differs[m] = 1;
  const std::int64_t divergent_rows =
      std::count(row_differs.begin(), row_differs.end(), char{1});

  const auto* want = expect.as<std::uint16_t>();
  double max_abs = 0.0, sum_sq = 0.0, ref_sq = 0.0;
  std::size_t big = 0;
  for (int m = 0; m < n; ++m) {
    if (row_differs[m]) continue;
    for (int j = 0; j < c; ++j) {
      const std::size_t i = std::size_t(m) * c + j;
      const double a = half_to_float(got[i]), b = half_to_float(want[i]);
      const double e = std::abs(a - b);
      max_abs = std::max(max_abs, e);
      sum_sq += e * e;
      ref_sq += b * b;
      big += e > 2e-2;
    }
  }
  const double rel = std::sqrt(sum_sq / std::max(ref_sq, 1e-30));
  RecordProperty("max_abs_err", std::to_string(max_abs));
  RecordProperty("rel_l2", std::to_string(rel));
  RecordProperty("rulebook_divergent_rows", std::to_string(divergent_rows));
  EXPECT_LT(rel, 5e-3) << "over rows whose rulebook matches spconv: relative L2 "
                       << rel << ", max abs " << max_abs << ", " << big
                       << " elements over 2e-2 (" << divergent_rows
                       << " of " << n << " rows excluded as rulebook-divergent)";
}

INSTANTIATE_TEST_SUITE_P(PTv3Encoder, ConvConformance, ::testing::Range(0, 5),
                         [](const testing::TestParamInfo<int>& i) {
                           return "enc" + std::to_string(i.param);
                         });

// spconv has no bf16 path, so bf16 is checked against fp16 on identical data:
// bf16's 8-bit mantissa puts it near 1e-2, a mis-wired configuration orders of
// magnitude further.
TEST(Conv, BF16TracksF16) {
  T4SPARSE_SKIP_WITHOUT_GPU();
  T4SPARSE_SKIP_WITHOUT_DTYPE(t4sparse::DataType::kF16, t4sparse::DataType::kBF16);
  constexpr int n = 512, c = 64, kTileM = t4sparse::kMaskRows;
  t4sparse::ConvSpec spec;
  spec.c_in = spec.c_out = c;
  spec.spatial_shape[0] = spec.spatial_shape[1] = spec.spatial_shape[2] = 32;

  // A dense-ish blob: enough neighbours that most taps are present, so the
  // comparison exercises real accumulation rather than mostly-zero rows.
  std::vector<std::int32_t> coords(static_cast<std::size_t>(n) * 4, 0);
  for (int i = 0; i < n; ++i) {
    coords[i * 4 + 1] = i % 8;
    coords[i * 4 + 2] = (i / 8) % 8;
    coords[i * 4 + 3] = i / 64;
  }

  const auto ext = t4sparse::index::extents(spec, n, kTileM);
  const std::size_t ws_bytes = t4sparse::index::workspace_size(spec, n);
  Dev d_coords = upload(coords);
  Dev d_ws(ws_bytes);
  Dev d_mask(ext.point_mask * 4);
  Dev d_argsort(ext.mask_argsort * 4), d_tile(ext.tile_mask * 4);
  Dev d_kpairs(ext.pairs_kernel * 4);

  t4sparse::Rulebook rb;
  rb.point_mask = {d_mask.as<std::uint32_t>(), ext.point_mask};
  rb.mask_argsort = {d_argsort.as<std::int32_t>(), ext.mask_argsort};
  rb.tile_mask = {d_tile.as<std::uint32_t>(), ext.tile_mask};
  rb.pairs_kernel = {d_kpairs.as<std::int32_t>(), ext.pairs_kernel};
  ASSERT_EQ(t4sparse::index::build(spec,
                                   {d_coords.as<const std::int32_t>(), coords.size()},
                                   n, kTileM, rb,
                                   {static_cast<std::byte*>(d_ws.get()), ws_bytes},
                                   nullptr),
            t4sparse::Status::kSuccess);

  // Full-mantissa values: values exact in both formats would give identical outputs.
  const std::size_t feat_n = static_cast<std::size_t>(n) * c;
  const std::size_t w_n = static_cast<std::size_t>(c) * 27 * c;
  std::vector<float> feat_f(feat_n), w_f(w_n);
  std::uint32_t rng = 12345u;
  const auto next = [&rng] {
    rng = rng * 1664525u + 1013904223u;
    return static_cast<float>(static_cast<double>(rng >> 8) / 16777216.0) * 2.0f - 1.0f;
  };
  for (std::size_t i = 0; i < feat_n; ++i) feat_f[i] = next();
  for (std::size_t i = 0; i < w_n; ++i) w_f[i] = next() * 0.25f;

  const auto run = [&](t4sparse::DataType dt, auto to_elem, auto from_elem) {
    std::vector<std::uint16_t> feat(feat_n), w(w_n);
    for (std::size_t i = 0; i < feat_n; ++i) feat[i] = to_elem(feat_f[i]);
    for (std::size_t i = 0; i < w_n; ++i) w[i] = to_elem(w_f[i]);
    Dev d_feat = upload(feat), d_w = upload(w);
    Dev d_out(feat_n * 2);
    EXPECT_EQ(cudaMemset(d_out.get(), 0, feat_n * 2), cudaSuccess);

    t4sparse::conv::Args args;
    args.spec = spec;
    args.features = d_feat.get();
    args.weights = d_w.get();
    args.out = d_out.get();
    args.dtype = dt;
    EXPECT_EQ(t4sparse::conv::implicit_gemm(args, rb, conv_workspace(), nullptr),
              t4sparse::Status::kSuccess);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<std::uint16_t> raw(feat_n);
    EXPECT_EQ(cudaMemcpy(raw.data(), d_out.get(), feat_n * 2, cudaMemcpyDeviceToHost),
              cudaSuccess);
    std::vector<float> out(feat_n);
    for (std::size_t i = 0; i < feat_n; ++i) out[i] = from_elem(raw[i]);
    return out;
  };

  const std::vector<float> a = run(t4sparse::DataType::kF16, float_to_half, half_to_float);
  const std::vector<float> b = run(t4sparse::DataType::kBF16, float_to_bf16, bf16_to_float);

  double sum_sq = 0.0, ref_sq = 0.0, nonzero = 0.0;
  for (std::size_t i = 0; i < feat_n; ++i) {
    const double want = a[i], got = b[i];
    sum_sq += (want - got) * (want - got);
    ref_sq += want * want;
    if (want != 0.0) nonzero += 1.0;
  }
  ASSERT_GT(nonzero, 0.5 * static_cast<double>(feat_n))
      << "the fp16 reference is mostly zero; the comparison would prove nothing";
  const double rel = std::sqrt(sum_sq / ref_sq);
  EXPECT_LT(rel, 1e-2) << "bf16 vs fp16 relative L2 " << rel;
  // Identical outputs would mean the element type never reached the kernel.
  EXPECT_GT(rel, 1e-5) << "bf16 and fp16 agree to " << rel
                       << "; the two runs are not actually using different types";
}

// fp8 against fp16 on identical data, with a band wide enough for e4m3's 3-bit
// mantissa on both operands; a mis-wired configuration lands near 100 %.
namespace {
void check_e4m3_tracks_f16(int c, std::int32_t kernel_id = -1) {
  SCOPED_TRACE("c_in = c_out = " + std::to_string(c));
  constexpr int n = 512, kTileM = t4sparse::kMaskRows;

  t4sparse::ConvSpec spec;
  spec.c_in = spec.c_out = c;
  spec.spatial_shape[0] = spec.spatial_shape[1] = spec.spatial_shape[2] = 32;

  std::vector<std::int32_t> coords(static_cast<std::size_t>(n) * 4, 0);
  for (int i = 0; i < n; ++i) {
    coords[i * 4 + 1] = i % 8;
    coords[i * 4 + 2] = (i / 8) % 8;
    coords[i * 4 + 3] = i / 64;
  }

  const auto ext = t4sparse::index::extents(spec, n, kTileM);
  const std::size_t ws_bytes = t4sparse::index::workspace_size(spec, n);
  Dev d_coords = upload(coords);
  Dev d_ws(ws_bytes);
  Dev d_mask(ext.point_mask * 4);
  Dev d_argsort(ext.mask_argsort * 4), d_tile(ext.tile_mask * 4);
  Dev d_kpairs(ext.pairs_kernel * 4);

  t4sparse::Rulebook rb;
  rb.point_mask = {d_mask.as<std::uint32_t>(), ext.point_mask};
  rb.mask_argsort = {d_argsort.as<std::int32_t>(), ext.mask_argsort};
  rb.tile_mask = {d_tile.as<std::uint32_t>(), ext.tile_mask};
  rb.pairs_kernel = {d_kpairs.as<std::int32_t>(), ext.pairs_kernel};
  ASSERT_EQ(t4sparse::index::build(spec,
                                   {d_coords.as<const std::int32_t>(), coords.size()},
                                   n, kTileM, rb,
                                   {static_cast<std::byte*>(d_ws.get()), ws_bytes},
                                   nullptr),
            t4sparse::Status::kSuccess);

  const std::size_t feat_n = static_cast<std::size_t>(n) * c;
  const std::size_t w_n = static_cast<std::size_t>(c) * 27 * c;
  std::vector<float> feat_f(feat_n), w_f(w_n);
  std::uint32_t rng = 999u;
  const auto next = [&rng] {
    rng = rng * 1664525u + 1013904223u;
    return static_cast<float>(static_cast<double>(rng >> 8) / 16777216.0) * 2.0f - 1.0f;
  };
  for (std::size_t i = 0; i < feat_n; ++i) feat_f[i] = next();
  for (std::size_t i = 0; i < w_n; ++i) w_f[i] = next() * 0.25f;

  // fp16 reference.
  std::vector<std::uint16_t> feat16(feat_n), w16(w_n);
  for (std::size_t i = 0; i < feat_n; ++i) feat16[i] = float_to_half(feat_f[i]);
  for (std::size_t i = 0; i < w_n; ++i) w16[i] = float_to_half(w_f[i]);
  Dev d_f16 = upload(feat16), d_w16 = upload(w16), d_o16(feat_n * 2);
  ASSERT_EQ(cudaMemset(d_o16.get(), 0, feat_n * 2), cudaSuccess);
  t4sparse::conv::Args a16;
  a16.spec = spec;
  a16.features = d_f16.get();
  a16.weights = d_w16.get();
  a16.out = d_o16.get();
  a16.dtype = t4sparse::DataType::kF16;
  ASSERT_EQ(t4sparse::conv::implicit_gemm(a16, rb, conv_workspace(), nullptr),
            t4sparse::Status::kSuccess);

  // fp8 run: e4m3 in, fp16 out.
  std::vector<std::uint8_t> feat8(feat_n), w8(w_n);
  for (std::size_t i = 0; i < feat_n; ++i) feat8[i] = float_to_e4m3(feat_f[i]);
  for (std::size_t i = 0; i < w_n; ++i) w8[i] = float_to_e4m3(w_f[i]);
  Dev d_f8 = upload(feat8), d_w8 = upload(w8), d_o8(feat_n * 2);
  ASSERT_EQ(cudaMemset(d_o8.get(), 0, feat_n * 2), cudaSuccess);
  t4sparse::conv::Args a8;
  a8.spec = spec;
  a8.features = d_f8.get();
  a8.weights = d_w8.get();
  a8.out = d_o8.get();
  a8.dtype = t4sparse::DataType::kE4M3;
  a8.kernel_id = kernel_id;
  ASSERT_EQ(t4sparse::conv::implicit_gemm(a8, rb, conv_workspace(), nullptr),
            t4sparse::Status::kSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  std::vector<std::uint16_t> raw16(feat_n), raw8(feat_n);
  ASSERT_EQ(cudaMemcpy(raw16.data(), d_o16.get(), feat_n * 2, cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(raw8.data(), d_o8.get(), feat_n * 2, cudaMemcpyDeviceToHost),
            cudaSuccess);

  double sum_sq = 0.0, ref_sq = 0.0, nonzero = 0.0;
  for (std::size_t i = 0; i < feat_n; ++i) {
    const double want = half_to_float(raw16[i]), got = half_to_float(raw8[i]);
    sum_sq += (want - got) * (want - got);
    ref_sq += want * want;
    if (want != 0.0) nonzero += 1.0;
  }
  ASSERT_GT(nonzero, 0.5 * static_cast<double>(feat_n))
      << "the fp16 reference is mostly zero; the comparison would prove nothing";
  const double rel = std::sqrt(sum_sq / ref_sq);
  EXPECT_LT(rel, 0.2) << "e4m3 vs fp16 relative L2 " << rel;
  EXPECT_GT(rel, 1e-3) << "e4m3 and fp16 agree to " << rel
                       << "; the fp8 run is not actually using fp8";
}
}  // namespace

// Every fp8 kernel the device can run, so each configuration and instruction
// family is exercised, not only the default.
TEST(Conv, E4M3TracksF16) {
  T4SPARSE_SKIP_WITHOUT_GPU();
  T4SPARSE_SKIP_WITHOUT_DTYPE(t4sparse::DataType::kE4M3, t4sparse::DataType::kF16);

  const auto table = t4sparse::registry::kernels();
  for (const int c : {32, 64, 128, 256}) {  // TileK 32/64/128, TileN up to 256
    t4sparse::ConvSpec spec;
    spec.c_in = spec.c_out = c;
    for (int d = 0; d < 3; ++d) spec.spatial_shape[d] = 32;

    std::int32_t ids[t4sparse::registry::kMaxKernels];
    const std::size_t n = t4sparse::registry::candidates(
        spec, t4sparse::DataType::kE4M3, 128, t4sparse::device_sm(), ids,
        t4sparse::registry::kMaxKernels);
    ASSERT_GT(n, 0u) << "no fp8 kernel covers c_in = c_out = " << c;
    for (std::size_t i = 0; i < n; ++i) {
      SCOPED_TRACE(table.data[ids[i]].name);
      check_e4m3_tracks_f16(c, ids[i]);
    }
  }
}

// int8 against fp16 on identical data: each operand has a scale and the epilogue
// receives their product through scales.input. 127-step rounding costs ~0.4 % per
// operand, so the band is narrower than fp8's.
namespace {
void check_s8_tracks_f16(int c, std::int32_t kernel_id = -1) {
  SCOPED_TRACE("c_in = c_out = " + std::to_string(c));
  constexpr int n = 512, kTileM = t4sparse::kMaskRows;

  t4sparse::ConvSpec spec;
  spec.c_in = spec.c_out = c;
  spec.spatial_shape[0] = spec.spatial_shape[1] = spec.spatial_shape[2] = 32;

  std::vector<std::int32_t> coords(static_cast<std::size_t>(n) * 4, 0);
  for (int i = 0; i < n; ++i) {
    coords[i * 4 + 1] = i % 8;
    coords[i * 4 + 2] = (i / 8) % 8;
    coords[i * 4 + 3] = i / 64;
  }

  const auto ext = t4sparse::index::extents(spec, n, kTileM);
  const std::size_t ws_bytes = t4sparse::index::workspace_size(spec, n);
  Dev d_coords = upload(coords);
  Dev d_ws(ws_bytes);
  Dev d_mask(ext.point_mask * 4);
  Dev d_argsort(ext.mask_argsort * 4), d_tile(ext.tile_mask * 4);
  Dev d_kpairs(ext.pairs_kernel * 4);

  t4sparse::Rulebook rb;
  rb.point_mask = {d_mask.as<std::uint32_t>(), ext.point_mask};
  rb.mask_argsort = {d_argsort.as<std::int32_t>(), ext.mask_argsort};
  rb.tile_mask = {d_tile.as<std::uint32_t>(), ext.tile_mask};
  rb.pairs_kernel = {d_kpairs.as<std::int32_t>(), ext.pairs_kernel};
  ASSERT_EQ(t4sparse::index::build(spec,
                                   {d_coords.as<const std::int32_t>(), coords.size()},
                                   n, kTileM, rb,
                                   {static_cast<std::byte*>(d_ws.get()), ws_bytes},
                                   nullptr),
            t4sparse::Status::kSuccess);

  const std::size_t feat_n = static_cast<std::size_t>(n) * c;
  const std::size_t w_n = static_cast<std::size_t>(c) * 27 * c;
  std::vector<float> feat_f(feat_n), w_f(w_n);
  std::uint32_t rng = 999u;
  const auto next = [&rng] {
    rng = rng * 1664525u + 1013904223u;
    return static_cast<float>(static_cast<double>(rng >> 8) / 16777216.0) * 2.0f - 1.0f;
  };
  for (std::size_t i = 0; i < feat_n; ++i) feat_f[i] = next();
  for (std::size_t i = 0; i < w_n; ++i) w_f[i] = next() * 0.25f;

  // fp16 reference.
  std::vector<std::uint16_t> feat16(feat_n), w16(w_n);
  for (std::size_t i = 0; i < feat_n; ++i) feat16[i] = float_to_half(feat_f[i]);
  for (std::size_t i = 0; i < w_n; ++i) w16[i] = float_to_half(w_f[i]);
  Dev d_f16 = upload(feat16), d_w16 = upload(w16), d_o16(feat_n * 2);
  ASSERT_EQ(cudaMemset(d_o16.get(), 0, feat_n * 2), cudaSuccess);
  t4sparse::conv::Args a16;
  a16.spec = spec;
  a16.features = d_f16.get();
  a16.weights = d_w16.get();
  a16.out = d_o16.get();
  a16.dtype = t4sparse::DataType::kF16;
  ASSERT_EQ(t4sparse::conv::implicit_gemm(a16, rb, conv_workspace(), nullptr),
            t4sparse::Status::kSuccess);

  // int8 run: amax / 127 per operand, as a PTQ tool would write it, and the
  // product of the two scales handed to the epilogue. The output is fp16.
  const float s_act = 1.0f / 127.0f, s_w = 0.25f / 127.0f;
  const auto quant = [](float v, float s) {
    const float q = std::nearbyint(v / s);
    return static_cast<std::int8_t>(q < -127.f ? -127.f : (q > 127.f ? 127.f : q));
  };
  std::vector<std::int8_t> feat8(feat_n), w8(w_n);
  for (std::size_t i = 0; i < feat_n; ++i) feat8[i] = quant(feat_f[i], s_act);
  for (std::size_t i = 0; i < w_n; ++i) w8[i] = quant(w_f[i], s_w);
  Dev d_f8 = upload(feat8), d_w8 = upload(w8), d_o8(feat_n * 2);
  ASSERT_EQ(cudaMemset(d_o8.get(), 0, feat_n * 2), cudaSuccess);
  t4sparse::conv::Args a8;
  a8.spec = spec;
  a8.features = d_f8.get();
  a8.weights = d_w8.get();
  a8.out = d_o8.get();
  a8.dtype = t4sparse::DataType::kS8;
  a8.scales.input = s_act * s_w;
  a8.kernel_id = kernel_id;
  ASSERT_EQ(t4sparse::conv::implicit_gemm(a8, rb, conv_workspace(), nullptr),
            t4sparse::Status::kSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  std::vector<std::uint16_t> raw16(feat_n), raw8(feat_n);
  ASSERT_EQ(cudaMemcpy(raw16.data(), d_o16.get(), feat_n * 2, cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(raw8.data(), d_o8.get(), feat_n * 2, cudaMemcpyDeviceToHost),
            cudaSuccess);

  double sum_sq = 0.0, ref_sq = 0.0, nonzero = 0.0;
  for (std::size_t i = 0; i < feat_n; ++i) {
    const double want = half_to_float(raw16[i]), got = half_to_float(raw8[i]);
    sum_sq += (want - got) * (want - got);
    ref_sq += want * want;
    if (want != 0.0) nonzero += 1.0;
  }
  ASSERT_GT(nonzero, 0.5 * static_cast<double>(feat_n))
      << "the fp16 reference is mostly zero; the comparison would prove nothing";
  const double rel = std::sqrt(sum_sq / ref_sq);
  EXPECT_LT(rel, 0.05) << "int8 vs fp16 relative L2 " << rel;
  EXPECT_GT(rel, 1e-3) << "int8 and fp16 agree to " << rel
                       << "; the int8 run is not actually using int8";
}
}  // namespace

// Every int8 kernel the device can run, so each configuration is exercised.
TEST(Conv, S8TracksF16) {
  T4SPARSE_SKIP_WITHOUT_GPU();
  T4SPARSE_SKIP_WITHOUT_DTYPE(t4sparse::DataType::kS8, t4sparse::DataType::kF16);

  const auto table = t4sparse::registry::kernels();
  for (const int c : {32, 64, 128, 256}) {
    t4sparse::ConvSpec spec;
    spec.c_in = spec.c_out = c;
    for (int d = 0; d < 3; ++d) spec.spatial_shape[d] = 32;

    std::int32_t ids[t4sparse::registry::kMaxKernels];
    const std::size_t n = t4sparse::registry::candidates(
        spec, t4sparse::DataType::kS8, 128, t4sparse::device_sm(), ids,
        t4sparse::registry::kMaxKernels);
    ASSERT_GT(n, 0u) << "no int8 kernel covers c_in = c_out = " << c;
    for (std::size_t i = 0; i < n; ++i) {
      SCOPED_TRACE(table.data[ids[i]].name);
      check_s8_tracks_f16(c, ids[i]);
    }
  }
}

// Every kernel of `dt` the device can run agrees with the default one within
// `tol`, and quarters its output, bias included, at four times the output scale.
//
// `encode` turns a value in [-1, 1] into an input element, `input_scale` is
// what the epilogue multiplies the accumulator by to undo it, and the output is
// always a 16-bit float that `from16` decodes.
namespace {
template <class In>
void check_candidates_agree(t4sparse::DataType dt, In (*encode)(float),
                            float (*from16)(std::uint16_t), float input_scale, double tol) {
  const auto table = t4sparse::registry::kernels();
  for (const int c : {32, 64, 128, 256}) {
    SCOPED_TRACE("c_in = c_out = " + std::to_string(c));
    constexpr int n = 512, kTileM = t4sparse::kMaskRows;
    t4sparse::ConvSpec spec;
    spec.c_in = spec.c_out = c;
    spec.spatial_shape[0] = spec.spatial_shape[1] = spec.spatial_shape[2] = 32;
    std::int32_t ids[t4sparse::registry::kMaxKernels];
    const std::size_t nk = t4sparse::registry::candidates(
        spec, dt, kTileM, t4sparse::device_sm(), ids, t4sparse::registry::kMaxKernels);
    ASSERT_GT(nk, 0u);

    std::vector<std::int32_t> coords(static_cast<std::size_t>(n) * 4, 0);
    for (int i = 0; i < n; ++i) {
      coords[i * 4 + 1] = i % 8;
      coords[i * 4 + 2] = (i / 8) % 8;
      coords[i * 4 + 3] = i / 64;
    }
    const auto ext = t4sparse::index::extents(spec, n, kTileM);
    const std::size_t ws_bytes = t4sparse::index::workspace_size(spec, n);
    Dev d_coords = upload(coords), d_ws(ws_bytes);
    Dev d_mask(ext.point_mask * 4);
    Dev d_argsort(ext.mask_argsort * 4), d_tile(ext.tile_mask * 4);
    Dev d_kpairs(ext.pairs_kernel * 4);
    t4sparse::Rulebook rb;
    rb.point_mask = {d_mask.as<std::uint32_t>(), ext.point_mask};
    rb.mask_argsort = {d_argsort.as<std::int32_t>(), ext.mask_argsort};
    rb.tile_mask = {d_tile.as<std::uint32_t>(), ext.tile_mask};
    rb.pairs_kernel = {d_kpairs.as<std::int32_t>(), ext.pairs_kernel};
    ASSERT_EQ(t4sparse::index::build(spec, {d_coords.as<const std::int32_t>(), coords.size()},
                                     n, kTileM, rb,
                                     {static_cast<std::byte*>(d_ws.get()), ws_bytes}, nullptr),
              t4sparse::Status::kSuccess);

    const std::size_t feat_n = static_cast<std::size_t>(n) * c;
    const std::size_t w_n = static_cast<std::size_t>(c) * 27 * c;
    std::vector<In> feat(feat_n), w(w_n);
    std::uint32_t rng = 4242u;
    const auto next = [&rng] {
      rng = rng * 1664525u + 1013904223u;
      return static_cast<float>(static_cast<double>(rng >> 8) / 16777216.0) * 2.0f - 1.0f;
    };
    for (auto& v : feat) v = encode(next());
    for (auto& v : w) v = encode(next() * 0.25f);
    std::vector<float> bias(c);
    for (auto& v : bias) v = next();
    Dev d_f = upload(feat), d_w = upload(w), d_b = upload(bias);

    std::vector<std::vector<std::uint16_t>> outs(nk, std::vector<std::uint16_t>(feat_n));
    std::vector<std::uint16_t> quarter(feat_n);
    for (std::size_t k = 0; k < nk; ++k) {
      SCOPED_TRACE(table.data[ids[k]].name);
      for (const float output_scale : {1.f, 4.f}) {
        Dev d_o(feat_n * 2);
        ASSERT_EQ(cudaMemset(d_o.get(), 0, feat_n * 2), cudaSuccess);
        t4sparse::conv::Args a;
        a.spec = spec;
        a.features = d_f.get();
        a.weights = d_w.get();
        a.out = d_o.get();
        a.bias = d_b.get();  // exercises the epilogue's bias path on every kernel
        a.act = t4sparse::conv::Activation::kLeakyReLU;  // and its activation
        a.act_alpha = 0.1f;
        a.dtype = dt;
        a.scales.input = input_scale;
        a.scales.output = output_scale;
        a.kernel_id = ids[k];
        ASSERT_EQ(t4sparse::conv::implicit_gemm(a, rb, conv_workspace(), nullptr),
                  t4sparse::Status::kSuccess);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(output_scale == 1.f ? outs[k].data() : quarter.data(), d_o.get(),
                             feat_n * 2, cudaMemcpyDeviceToHost),
                  cudaSuccess);
      }
      // Exact but for fp16 subnormals, whose spacing is 2^-24.
      double worst = 0.0;
      for (std::size_t i = 0; i < feat_n; ++i)
        worst = std::max(worst, std::abs(double(from16(quarter[i])) - from16(outs[k][i]) / 4.0));
      EXPECT_LE(worst, 0x1p-24) << "output_scale 4 against output_scale 1, divided by 4";
    }
    for (std::size_t k = 1; k < nk; ++k) {
      double sum_sq = 0.0, ref_sq = 0.0;
      for (std::size_t i = 0; i < feat_n; ++i) {
        const double want = from16(outs[0][i]), got = from16(outs[k][i]);
        sum_sq += (want - got) * (want - got);
        ref_sq += want * want;
      }
      ASSERT_GT(ref_sq, 0.0);
      const double rel = std::sqrt(sum_sq / ref_sq);
      EXPECT_LE(rel, tol) << table.data[ids[k]].name << " vs " << table.data[ids[0]].name
                          << ": relative L2 " << rel;
    }
  }
}
}  // namespace

TEST(Conv, F16CandidatesAgree) {
  T4SPARSE_SKIP_WITHOUT_GPU();
  T4SPARSE_SKIP_WITHOUT_DTYPE(t4sparse::DataType::kF16);
  check_candidates_agree(t4sparse::DataType::kF16, float_to_half, half_to_float, 1.0f, 2e-3);
}

// bf16 keeps 7 mantissa bits to fp16's 10, so eight times the tolerance.
TEST(Conv, BF16CandidatesAgree) {
  T4SPARSE_SKIP_WITHOUT_GPU();
  T4SPARSE_SKIP_WITHOUT_DTYPE(t4sparse::DataType::kBF16);
  check_candidates_agree(t4sparse::DataType::kBF16, float_to_bf16, bf16_to_float, 1.0f, 1.6e-2);
}

// int8 kernels agree exactly: each reduces in int32, which is order-independent,
// and runs the same float epilogue.
namespace {
std::int8_t s8_from_unit(float v) {
  const float q = std::nearbyint(v * 127.0f);
  return static_cast<std::int8_t>(q < -127.f ? -127.f : (q > 127.f ? 127.f : q));
}
}  // namespace

TEST(Conv, S8CandidatesAgree) {
  T4SPARSE_SKIP_WITHOUT_GPU();
  T4SPARSE_SKIP_WITHOUT_DTYPE(t4sparse::DataType::kS8);
  check_candidates_agree(t4sparse::DataType::kS8, s8_from_unit, half_to_float,
                         1.0f / (127.0f * 127.0f), 0.0);
}
