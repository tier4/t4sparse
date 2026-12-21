// SPDX-License-Identifier: Apache-2.0
//
// Kernel table invariants: a bounded size, unique names, a deterministic
// candidate order, and coverage of every PTv3 encoder layer.
#include <gtest/gtest.h>

#include <set>
#include <string>

#include "archs.hpp"
#include "t4sparse/registry.hpp"

namespace {

// PTv3 encoder, from tools/inspect_onnx.py: five stages, all 3x3x3 submanifold
// with c_in == c_out.
constexpr int kChannels[5] = {32, 64, 128, 256, 512};

}  // namespace

// Every 16-bit kernel writes its input type, every 8-bit kernel fp16.
TEST(Registry, EveryKernelNamesItsOutputType) {
  const auto table = t4sparse::registry::kernels();
  for (std::size_t i = 0; i < table.size; ++i) {
    const auto& k = table.data[i];
    const bool eight_bit = k.dtype == t4sparse::DataType::kS8 ||
                           k.dtype == t4sparse::DataType::kE4M3;
    if (eight_bit)
      EXPECT_EQ(k.out_dtype, t4sparse::DataType::kF16) << k.name;
    else
      EXPECT_EQ(k.out_dtype, k.dtype) << k.name;
  }
}

using test::dtypes_on;
using test::kArchs;
using test::spec_for;

TEST(Registry, StaysWithinTheKernelBudget) {
  const auto k = t4sparse::registry::kernels();
  EXPECT_GT(k.size, 0u) << "no kernels compiled in; check T4SPARSE_DTYPES";
  // A bounded kernel count keeps build time and binary size down.
  EXPECT_LE(k.size, t4sparse::registry::kMaxKernels)
      << k.size << " kernels compiled; budget is " << t4sparse::registry::kMaxKernels;
}

TEST(Registry, NamesAreUniqueAndStable) {
  const auto k = t4sparse::registry::kernels();
  std::set<std::string> names;
  for (std::size_t i = 0; i < k.size; ++i) {
    ASSERT_NE(k.data[i].name, nullptr);
    EXPECT_TRUE(names.insert(k.data[i].name).second)
        << "duplicate kernel name '" << k.data[i].name << "'";
    EXPECT_NE(k.data[i].launch, nullptr);
    EXPECT_GT(k.data[i].tile_m, 0);
    EXPECT_GT(k.data[i].tile_n, 0);
    EXPECT_GT(k.data[i].tile_k, 0);
  }
}

TEST(Registry, CoversEveryPTv3EncoderLayer) {
  // Every compiled element type: an uncovered (dtype, channel count) pair would
  // pass the plugin's format check and fail at enqueue.
  const auto table = t4sparse::registry::kernels();
  int covered_archs = 0;
  for (int sm : kArchs) {
    const auto dtypes = dtypes_on(sm);
    if (dtypes.empty()) continue;
    ++covered_archs;
    for (t4sparse::DataType dt : dtypes) {
      for (int c : kChannels) {
        const std::int32_t id =
            t4sparse::registry::select_default(spec_for(c), dt, 128, sm);
        ASSERT_GE(id, 0) << "sm_" << sm << ": no kernel for " << test::dtype_name(dt)
                         << ", c_in = c_out = " << c;
        const auto& k = table.data[id];
        EXPECT_EQ(c % k.tile_n, 0) << k.name;
        EXPECT_EQ(c % k.tile_k, 0) << k.name;
      }
    }
  }
  EXPECT_GT(covered_archs, 0) << "no compiled kernel runs on any listed architecture";
}

TEST(Registry, PrefersTheWidestUsableNTile) {
  // c_out = 32 admits only the 32-wide tile; 64 and up should take the 64-wide
  // one, because a wider N keeps the tensor core busier.
  if (!test::dtype_compiled(t4sparse::DataType::kF16))
    GTEST_SKIP() << "no f16 kernel in this build";
  const auto& table = t4sparse::registry::kernels();
  for (int sm : kArchs) {
    if (!dtypes_on(sm).count(t4sparse::DataType::kF16)) continue;
    const std::int32_t narrow = t4sparse::registry::select_default(
        spec_for(32), t4sparse::DataType::kF16, 128, sm);
    const std::int32_t wide = t4sparse::registry::select_default(
        spec_for(128), t4sparse::DataType::kF16, 128, sm);
    ASSERT_GE(narrow, 0) << "sm_" << sm;
    ASSERT_GE(wide, 0) << "sm_" << sm;
    EXPECT_EQ(table.data[narrow].tile_n, 32) << "sm_" << sm;
    // 64 on mma.sync-only builds; the tcgen05 tables add 128- and 256-wide
    // tiles, which a Blackwell device then prefers.
    EXPECT_GE(table.data[wide].tile_n, 64) << "sm_" << sm;
  }
}

TEST(Registry, CandidatesAreOrderedAndFiltered) {
  if (!test::dtype_compiled(t4sparse::DataType::kF16))
    GTEST_SKIP() << "no f16 kernel in this build";
  std::int32_t ids[16];
  const auto& table = t4sparse::registry::kernels();
  for (int sm : kArchs) {
    if (!dtypes_on(sm).count(t4sparse::DataType::kF16)) continue;

    // c_out = 64 is divisible by both tiles, so both are candidates: newest
    // instruction family first, widest N first within one.
    const std::size_t n = t4sparse::registry::candidates(
        spec_for(64), t4sparse::DataType::kF16, 128, sm, ids, 16);
    ASSERT_GE(n, 2u) << "sm_" << sm;
    for (std::size_t i = 1; i < n; ++i) {
      const auto& prev = table.data[ids[i - 1]];
      const auto& cur = table.data[ids[i]];
      EXPECT_GE(prev.min_arch, cur.min_arch)
          << "sm_" << sm << ": " << cur.name << " ranks after an older family";
      if (prev.min_arch == cur.min_arch)
        EXPECT_GE(prev.tile_n, cur.tile_n)
            << "sm_" << sm << ": " << cur.name << " ranks after a narrower N tile";
    }

    // The rulebook's mask granularity must divide a kernel's TileM: a finer one
    // (kMaskRows, or 64) is fine for 128-row kernels, one that does not divide
    // excludes everything.
    EXPECT_GE(t4sparse::registry::candidates(spec_for(64), t4sparse::DataType::kF16,
                                             t4sparse::kMaskRows, sm, ids, 16),
              2u)
        << "sm_" << sm;
    EXPECT_EQ(t4sparse::registry::candidates(spec_for(64), t4sparse::DataType::kF16,
                                             96, sm, ids, 16),
              0u)
        << "sm_" << sm;
  }
}
