// SPDX-License-Identifier: Apache-2.0
//
// The compiled-kernel table. Read this file to know exactly what is in the
// binary: each enabled instantiation unit contributes one array, and nothing
// else can add to it.
#include "t4sparse/registry.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <tuple>
#include <vector>

#include "conv/kernel_tables.hpp"

namespace t4sparse::registry {
namespace {

const std::vector<KernelDesc>& table() {
  static const std::vector<KernelDesc> t = [] {
    std::vector<KernelDesc> v;
#if defined(T4SPARSE_ENABLE_F16)
    v.insert(v.end(), conv::detail::kF16Kernels,
             conv::detail::kF16Kernels + conv::detail::kF16KernelCount);
#endif
#if defined(T4SPARSE_ENABLE_BF16)
    v.insert(v.end(), conv::detail::kBF16Kernels,
             conv::detail::kBF16Kernels + conv::detail::kBF16KernelCount);
#endif
#if defined(T4SPARSE_ENABLE_E4M3)
    v.insert(v.end(), conv::detail::kE4M3Kernels,
             conv::detail::kE4M3Kernels + conv::detail::kE4M3KernelCount);
#endif
#if defined(T4SPARSE_ENABLE_UMMA_E4M3)
    v.insert(v.end(), conv::detail::kUmmaE4M3Kernels,
             conv::detail::kUmmaE4M3Kernels + conv::detail::kUmmaE4M3KernelCount);
#endif
#if defined(T4SPARSE_ENABLE_UMMA_F16)
    v.insert(v.end(), conv::detail::kUmmaF16Kernels,
             conv::detail::kUmmaF16Kernels + conv::detail::kUmmaF16KernelCount);
#endif
#if defined(T4SPARSE_ENABLE_UMMA_BF16)
    v.insert(v.end(), conv::detail::kUmmaBF16Kernels,
             conv::detail::kUmmaBF16Kernels + conv::detail::kUmmaBF16KernelCount);
#endif
    // The table only appends, so kernel indices recorded in existing engines stay valid.
#if defined(T4SPARSE_ENABLE_S8)
    v.insert(v.end(), conv::detail::kS8Kernels,
             conv::detail::kS8Kernels + conv::detail::kS8KernelCount);
#endif
#if defined(T4SPARSE_ENABLE_UMMA_S8)
    v.insert(v.end(), conv::detail::kUmmaS8Kernels,
             conv::detail::kUmmaS8Kernels + conv::detail::kUmmaS8KernelCount);
#endif
    return v;
  }();
  return t;
}

}  // namespace

Span<const KernelDesc> kernels() noexcept {
  const auto& t = table();
  return {t.data(), t.size()};
}

std::size_t candidates(const ConvSpec& spec, DataType dt, std::int32_t tile_m, int sm,
                       std::int32_t* out_ids, std::size_t max) noexcept {
  const auto& t = table();
  std::size_t n = 0;
  for (std::size_t i = 0; i < t.size() && n < max; ++i)
    if (t[i].supports(spec, dt, tile_m) && t[i].runs_on(sm))
      out_ids[n++] = static_cast<std::int32_t>(i);

  // The newest instruction family first, then the largest tile, widest N first.
  // tcgen05 hides latency with pipeline depth and load groups, while a deeper
  // mma.sync pipeline costs occupancy, so stages count in opposite directions.
  // TMA weight loads break the last tie: they leave the load warps only the gather.
  // Remaining ties keep table order, so the default stays deterministic across builds.
  const auto rank = [&t](std::int32_t i) {
    const KernelDesc& k = t[i];
    const bool tcgen05 = k.min_arch >= 100;
    return std::make_tuple(k.min_arch, k.tile_n, k.tile_m, k.tile_k,
                           tcgen05 ? k.stages : -k.stages, k.load_groups, k.tma_weights);
  };
  std::stable_sort(out_ids, out_ids + n,
                   [&rank](std::int32_t a, std::int32_t b) { return rank(a) > rank(b); });
  return n;
}

std::int32_t select_default(const ConvSpec& spec, DataType dt, std::int32_t tile_m,
                            int sm) noexcept {
  std::int32_t ids[kMaxKernels];
  const std::size_t n = candidates(spec, dt, tile_m, sm, ids, kMaxKernels);
  return n ? ids[0] : -1;
}

}  // namespace t4sparse::registry
