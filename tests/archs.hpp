// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <set>
#include <stdexcept>
#include <string>

#include "t4sparse/registry.hpp"

namespace test {

// Every architecture the README lists; a build may leave some without a kernel.
constexpr int kArchs[] = {80, 86, 87, 89, 90, 100, 101, 103, 110, 120};

inline const char* dtype_name(t4sparse::DataType dt) {
  switch (dt) {
    case t4sparse::DataType::kF32: return "f32";
    case t4sparse::DataType::kF16: return "f16";
    case t4sparse::DataType::kBF16: return "bf16";
    case t4sparse::DataType::kS8: return "s8";
    case t4sparse::DataType::kE4M3: return "e4m3";
  }
  throw std::invalid_argument("unknown DataType " + std::to_string(static_cast<int>(dt)));
}

/// True when a kernel of this element type is compiled in, for any architecture.
inline bool dtype_compiled(t4sparse::DataType dt) {
  const auto table = t4sparse::registry::kernels();
  return std::any_of(table.begin(), table.end(), [dt](const auto& k) { return k.dtype == dt; });
}

inline std::set<t4sparse::DataType> dtypes_on(int sm) {
  const auto table = t4sparse::registry::kernels();
  std::set<t4sparse::DataType> dtypes;
  for (std::size_t i = 0; i < table.size; ++i)
    if (table.data[i].runs_on(sm)) dtypes.insert(table.data[i].dtype);
  return dtypes;
}

inline t4sparse::ConvSpec spec_for(int c) {
  t4sparse::ConvSpec s;
  s.c_in = c;
  s.c_out = c;
  return s;
}

}  // namespace test
