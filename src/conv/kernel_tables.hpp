// SPDX-License-Identifier: Apache-2.0
//
// The kernel tables of the instantiation units; which exist depends on
// T4SPARSE_DTYPES and T4SPARSE_ARCHS. Host code includes this header, so it
// holds no device code.
#pragma once

#include <cstddef>

#include "t4sparse/registry.hpp"

namespace t4sparse::conv::detail {

extern const registry::KernelDesc kF16Kernels[];
extern const std::size_t kF16KernelCount;

extern const registry::KernelDesc kBF16Kernels[];
extern const std::size_t kBF16KernelCount;

extern const registry::KernelDesc kE4M3Kernels[];
extern const std::size_t kE4M3KernelCount;

extern const registry::KernelDesc kS8Kernels[];
extern const std::size_t kS8KernelCount;

/// tcgen05 tables, compiled when T4SPARSE_ARCHS names a tcgen05 architecture.
extern const registry::KernelDesc kUmmaE4M3Kernels[];
extern const std::size_t kUmmaE4M3KernelCount;
extern const registry::KernelDesc kUmmaF16Kernels[];
extern const std::size_t kUmmaF16KernelCount;
extern const registry::KernelDesc kUmmaBF16Kernels[];
extern const std::size_t kUmmaBF16KernelCount;
extern const registry::KernelDesc kUmmaS8Kernels[];
extern const std::size_t kUmmaS8KernelCount;


}  // namespace t4sparse::conv::detail
