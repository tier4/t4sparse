// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

#include "t4sparse/types.hpp"

namespace t4sparse_test {

/// spconv's pair_fwd view of a built rulebook: [kernel_volume][num_out] in
/// natural point order, -1 for an absent tap, recovered from the mask-sorted,
/// padded table through the argsort.
inline std::vector<std::int32_t> natural_pairs(const t4sparse::Rulebook& rb) {
  const std::size_t kv = std::size_t(rb.kernel_volume), n = std::size_t(rb.num_out);
  const std::size_t padded = std::size_t(rb.padded_m);
  std::vector<std::int32_t> sorted(kv * padded), argsort(n), natural(kv * n, -1);
  cudaMemcpy(sorted.data(), rb.pairs_kernel.data, sorted.size() * 4, cudaMemcpyDeviceToHost);
  cudaMemcpy(argsort.data(), rb.mask_argsort.data, argsort.size() * 4, cudaMemcpyDeviceToHost);
  for (std::size_t k = 0; k < kv; ++k)
    for (std::size_t m = 0; m < n; ++m)
      natural[k * n + std::size_t(argsort[m])] = sorted[k * padded + m];
  return natural;
}

}  // namespace t4sparse_test
