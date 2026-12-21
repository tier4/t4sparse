// SPDX-License-Identifier: Apache-2.0
//
// The fixtures are readable and the PTv3 encoder rulebooks have the shape the
// kernels assume.
#include <gtest/gtest.h>

#include "golden.hpp"
#include "paths.hpp"

TEST(Golden, RulebookFixtureLoads) {
  golden::File f(t4sparse_test::kRulebooks);
  for (int stage = 0; stage < 5; ++stage) {
    const std::string p = "enc" + std::to_string(stage) + "/";
    ASSERT_TRUE(f.has(p + "coord")) << p;
    ASSERT_TRUE(f.has(p + "rulebook")) << p;
    ASSERT_TRUE(f.has(p + "mask")) << p;

    const auto& rb = f.at(p + "rulebook");
    const auto& coord = f.at(p + "coord");
    ASSERT_EQ(rb.shape.size(), 2u);
    EXPECT_EQ(rb.shape[0], 27) << "PTv3 encoder is 3x3x3 throughout";
    EXPECT_EQ(rb.shape[1], coord.shape[0]) << "submanifold: one output per input";
    EXPECT_EQ(coord.shape[1], 3);
  }
}

TEST(Golden, SubmanifoldRulebookIsSelfConsistent) {
  golden::File f(t4sparse_test::kRulebooks);
  const auto& rb = f.at("enc0/rulebook");
  const auto* p = rb.as<std::int32_t>();
  const std::int64_t kv = rb.shape[0], n = rb.shape[1];

  // The centre offset of a submanifold conv always maps a point to itself.
  const std::int64_t centre = kv / 2;
  for (std::int64_t i = 0; i < n; ++i) {
    ASSERT_EQ(p[centre * n + i], static_cast<std::int32_t>(i))
        << "centre tap must be the identity at row " << i;
  }

  // Neighbourhood is symmetric: if a is b's neighbour at offset k, then b is
  // a's neighbour at the mirrored offset.
  std::int64_t checked = 0, asymmetric = 0;
  for (std::int64_t k = 0; k < kv && checked < 100000; ++k) {
    const std::int64_t mirror = kv - 1 - k;
    for (std::int64_t i = 0; i < n && checked < 100000; ++i) {
      const std::int32_t j = p[k * n + i];
      if (j < 0) continue;
      asymmetric += (p[mirror * n + j] != static_cast<std::int32_t>(i));
      ++checked;
    }
  }
  EXPECT_GT(checked, 0);
  RecordProperty("asymmetric_pairs", std::to_string(asymmetric));
  // spconv guarantees symmetry by construction -- it queries only the first
  // kv/2 + 1 offsets and writes each hit in both directions -- so an asymmetry
  // means a colliding coordinate key overwrote one side.
  EXPECT_LT(static_cast<double>(asymmetric) / checked, 1e-3)
      << asymmetric << " of " << checked << " pairs are asymmetric";
}
