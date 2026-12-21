// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime.h>

#include "t4sparse/types.hpp"

namespace t4sparse::conv {

/// Epilogue scaling:
///   out = act(input * per_channel[n] * acc + bias[n]) / output
/// with the bias in real units. 1/output is folded in before the activation,
/// valid only for positively homogeneous activations; launch() refuses others.
struct Scales {
  const float* per_channel{nullptr};  // [c_out], or null for an all-ones table
  float input{1.0f};
  float output{1.0f};
};

/// spconv's activation codes, as carried in the graph's `act_type`. kSigmoid is
/// rejected; LeakyReLU uses `act_alpha`.
enum class Activation : std::int32_t { kNone = 0, kReLU = 1, kSigmoid = 2, kLeakyReLU = 3 };

struct Args {
  ConvSpec spec;
  const void* features{nullptr};  // [num_in, c_in]
  const void* weights{nullptr};   // KRSC: [c_out, *kernel, c_in]
  const void* bias{nullptr};      // [c_out] or null
  void* out{nullptr};             // [num_out, c_out]
  DataType dtype{DataType::kF16};
  Scales scales{};
  Activation act{Activation::kNone};
  float act_alpha{0.f};        // LeakyReLU slope
  std::int32_t kernel_id{-1};  // chosen at engine build; -1 = pick a default
};

/// Bytes of device scratch implicit_gemm() may need with any kernel; a few KB,
/// independent of the problem.
std::size_t workspace_size() noexcept;

/// Masked implicit GEMM forward pass. `ws` holds workspace_size() bytes, or is
/// empty for a kernel that uses none.
Status implicit_gemm(const Args& args, const Rulebook& rb, Workspace ws,
                     cudaStream_t stream) noexcept;

}  // namespace t4sparse::conv
