// SPDX-License-Identifier: Apache-2.0
//
// The weight-gradient kernel against a host reference over the PTv3 encoder
// fixtures; compiled with T4SPARSE_BUILD_TRAINING.
//
// The reference sums, in double, the outer product of each grad_out row with its
// gathered feature row for every pair. Both sides multiply the same 16-bit
// values, so only fp32 summation order differs and the tolerance is tight.
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <ostream>
#include <string>
#include <vector>

#include "cuda_helpers.hpp"
#include "golden.hpp"
#include "paths.hpp"
#include "t4sparse/index.hpp"
#include "t4sparse/train.hpp"
#include "rulebook_view.hpp"

using namespace test;

namespace {

std::uint16_t float_to_half(float f) {
  std::uint32_t b;
  std::memcpy(&b, &f, 4);
  const std::uint32_t sign = (b >> 16) & 0x8000u;
  const int exp = int((b >> 23) & 0xffu) - 127 + 15;
  const std::uint32_t man = (b >> 13) & 0x3ffu;
  if (exp <= 0) return std::uint16_t(sign);
  return std::uint16_t(sign | (std::uint32_t(exp) << 10) | man);
}

/// Values in [-1, 1) exactly representable in fp16, from a fixed seed.
std::vector<std::uint16_t> random_half(std::size_t n, std::uint32_t seed) {
  std::vector<std::uint16_t> v(n);
  std::uint32_t s = seed;
  for (auto& x : v) {
    s = s * 1664525u + 1013904223u;
    x = float_to_half(float(int(s >> 8) % 2048 - 1024) / 1024.f);
  }
  return v;
}

struct Case {
  int stage;
  int split;
};

void PrintTo(const Case& c, std::ostream* os) {
  *os << "{stage: " << c.stage << ", split: " << c.split << '}';
}

class WeightGrad : public ::testing::TestWithParam<Case> {
 protected:
  void SetUp() override {
    T4SPARSE_SKIP_WITHOUT_GPU();
    const auto k = t4sparse::train::kernels();
    if (std::none_of(k.begin(), k.end(),
                     [](const auto& d) { return d.dtype == t4sparse::DataType::kF16; }))
      GTEST_SKIP() << "no f16 weight-gradient kernel in this build";
  }
};

TEST_P(WeightGrad, MatchesHostReference) {
  const auto [stage, split] = GetParam();
  golden::File coords_f(t4sparse_test::kRulebooks);
  const auto& coord = coords_f.at("enc" + std::to_string(stage) + "/coord");
  const int n = int(coord.shape[0]);
  const int c = kChannels[stage];

  t4sparse::ConvSpec spec;
  for (int d = 0; d < 3; ++d) spec.spatial_shape[d] = kSpatial[stage][d];
  spec.c_in = spec.c_out = c;
  std::vector<std::int32_t> batched(std::size_t(n) * 4);
  const auto* cc = coord.as<std::int32_t>();
  for (int i = 0; i < n; ++i) {
    batched[i * 4] = 0;
    for (int d = 0; d < 3; ++d) batched[i * 4 + 1 + d] = cc[i * 3 + d];
  }
  const auto ext = t4sparse::index::extents(spec, n, t4sparse::kMaskRows);
  Dev d_coords = upload(batched), d_ws(t4sparse::index::workspace_size(spec, n));
  Dev d_mask(ext.point_mask * 4), d_argsort(ext.mask_argsort * 4), d_tile(ext.tile_mask * 4),
      d_pairs(ext.pairs_kernel * 4);
  t4sparse::Rulebook rb;
  rb.point_mask = {d_mask.as<std::uint32_t>(), ext.point_mask};
  rb.mask_argsort = {d_argsort.as<std::int32_t>(), ext.mask_argsort};
  rb.tile_mask = {d_tile.as<std::uint32_t>(), ext.tile_mask};
  rb.pairs_kernel = {d_pairs.as<std::int32_t>(), ext.pairs_kernel};
  ASSERT_EQ(t4sparse::index::build(spec, {d_coords.as<const std::int32_t>(), batched.size()}, n,
                                   t4sparse::kMaskRows, rb,
                                   {static_cast<std::byte*>(d_ws.get()),
                                    t4sparse::index::workspace_size(spec, n)},
                                   nullptr),
            t4sparse::Status::kSuccess);
  const int kv = rb.kernel_volume;

  const auto feat = random_half(std::size_t(n) * c, 1), gout = random_half(std::size_t(n) * c, 2);
  Dev d_feat = upload(feat), d_gout = upload(gout);
  Dev d_gw(std::size_t(c) * kv * c * 4);

  t4sparse::train::WeightGradArgs a;
  a.features = d_feat.get();
  a.grad_out = d_gout.get();
  a.grad_weight = d_gw.as<float>();
  a.dtype = t4sparse::DataType::kF16;
  a.c_in = a.c_out = c;
  a.split_k = split;
  ASSERT_EQ(t4sparse::train::weight_grad(a, rb, nullptr), t4sparse::Status::kSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<float> got(std::size_t(c) * kv * c);
  ASSERT_EQ(cudaMemcpy(got.data(), d_gw.get(), got.size() * 4, cudaMemcpyDeviceToHost),
            cudaSuccess);

  // Host reference in natural row order, double accumulation.
  const auto pairs = t4sparse_test::natural_pairs(rb);
  std::vector<float> f(feat.size()), g(gout.size());
  for (std::size_t i = 0; i < f.size(); ++i) f[i] = half_to_float(feat[i]);
  for (std::size_t i = 0; i < g.size(); ++i) g[i] = half_to_float(gout[i]);
  std::vector<double> want(got.size(), 0.0);
  for (int k = 0; k < kv; ++k)
    for (int m = 0; m < n; ++m) {
      const std::int32_t src = pairs[std::size_t(k) * n + m];
      if (src < 0) continue;
      const float* fr = &f[std::size_t(src) * c];
      const float* gr = &g[std::size_t(m) * c];
      for (int co = 0; co < c; ++co) {
        double* w = &want[(std::size_t(co) * kv + k) * c];
        const double gv = gr[co];
        for (int ci = 0; ci < c; ++ci) w[ci] += gv * fr[ci];
      }
    }

  double sum_sq = 0, ref_sq = 0, max_abs = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double e = std::abs(double(got[i]) - want[i]);
    max_abs = std::max(max_abs, e);
    sum_sq += e * e;
    ref_sq += want[i] * want[i];
  }
  const double rel = std::sqrt(sum_sq / std::max(ref_sq, 1e-30));
  RecordProperty("rel_l2", std::to_string(rel));
  RecordProperty("max_abs_err", std::to_string(max_abs));
  EXPECT_LT(rel, 2e-4) << "relative L2 " << rel << ", max abs " << max_abs;
  EXPECT_GT(ref_sq, 0.0) << "the reference is identically zero; the test proves nothing";
}

INSTANTIATE_TEST_SUITE_P(PTv3Encoder, WeightGrad,
                         ::testing::Values(Case{0, 0}, Case{0, 1}, Case{1, 0}, Case{2, 0},
                                           Case{3, 0}, Case{4, 0}, Case{4, 1}),
                         [](const testing::TestParamInfo<Case>& i) {
                           return "enc" + std::to_string(i.param.stage) + "_split" +
                                  std::to_string(i.param.split);
                         });

TEST(WeightGrad, RejectsMalformedArguments) {
  t4sparse::train::WeightGradArgs a;
  t4sparse::Rulebook rb;
  EXPECT_EQ(t4sparse::train::weight_grad(a, rb, nullptr), t4sparse::Status::kInvalidArgument);
  EXPECT_FALSE(t4sparse::train::kernels().empty());
}

}  // namespace
