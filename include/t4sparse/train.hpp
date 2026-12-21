// SPDX-License-Identifier: Apache-2.0
//
// Training entry points, compiled into t4sparse_rt when T4SPARSE_BUILD_TRAINING
// is ON (implied by T4SPARSE_BUILD_TORCH).
#pragma once

#include <cuda_runtime.h>

#include "t4sparse/types.hpp"

namespace t4sparse::train {

/// The weight gradient of a submanifold convolution:
///
///   grad_weight[co, k, ci] = sum over output rows r with an input at tap k of
///                            grad_out[r, co] * features[pairs[k][r], ci]
///
/// Accumulated and returned in fp32 whatever the operand type.
struct WeightGradArgs {
  const void* features{nullptr};  ///< [num_in, c_in], the layer's input
  const void* grad_out{nullptr};  ///< [num_out, c_out], natural row order
  float* grad_weight{nullptr};    ///< [c_out, kernel_volume, c_in]; overwritten
  DataType dtype{DataType::kF16}; ///< of features and grad_out; f16 or bf16
  std::int32_t c_in{0};
  std::int32_t c_out{0};
  /// Threadblocks splitting the point range of one (c_out tile, c_in tile, tap),
  /// each adding its partial sum atomically. 0 sizes it to the device; 1 is
  /// bit-deterministic.
  std::int32_t split_k{0};
  std::int32_t kernel_id{-1};  ///< index into kernels(); -1 = pick by shape
};

/// One compiled weight-gradient kernel, like registry::KernelDesc.
/// tile_m tiles c_out, tile_n tiles c_in, tile_k is kMaskRows of points.
struct WeightGradKernelDesc {
  const char* name;
  DataType dtype;
  std::int32_t tile_m, tile_n, tile_k, stages, threads;

  bool supports(std::int32_t c_in, std::int32_t c_out, DataType dt) const noexcept {
    return dt == dtype && c_out % tile_m == 0 && c_in % tile_n == 0;
  }
};

Span<const WeightGradKernelDesc> kernels() noexcept;

/// Requires sm_80 or later. Allocation-free; clears grad_weight on `stream`
/// before accumulating into it.
Status weight_grad(const WeightGradArgs& args, const Rulebook& rb,
                   cudaStream_t stream) noexcept;

}  // namespace t4sparse::train
