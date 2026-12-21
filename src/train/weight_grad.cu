// SPDX-License-Identifier: Apache-2.0
//
// Weight-gradient kernel instantiations and dispatch, compiled when
// T4SPARSE_BUILD_TRAINING is ON, for the 16-bit types in T4SPARSE_DTYPES.
#include "t4sparse/train.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <vector>

#include "train/weight_grad_kernel.cuh"

namespace t4sparse::train {
namespace {

using namespace detail;

// Three tile sizes cover channel counts from 32 to 512: 32 for a 32-channel stem,
// 64 as the general case, 128 with eight warps for the wide stages, where a
// 64x64 tile would need sixteen times the atomics for the same work.
#if defined(T4SPARSE_ENABLE_F16)
using F16_32 = WeightGradConfig<cutlass::half_t, SM80_16x8x16_F32F16F16F32_TN, DataType::kF16,
                                32, 32, 2, 2, 4, 4>;
using F16_64 = WeightGradConfig<cutlass::half_t, SM80_16x8x16_F32F16F16F32_TN, DataType::kF16,
                                64, 64, 2, 2, 4, 2>;
using F16_128 = WeightGradConfig<cutlass::half_t, SM80_16x8x16_F32F16F16F32_TN, DataType::kF16,
                                 128, 128, 4, 2, 3, 1>;
#endif
#if defined(T4SPARSE_ENABLE_BF16)
using BF16_32 = WeightGradConfig<cutlass::bfloat16_t, SM80_16x8x16_F32BF16BF16F32_TN,
                                 DataType::kBF16, 32, 32, 2, 2, 4, 4>;
using BF16_64 = WeightGradConfig<cutlass::bfloat16_t, SM80_16x8x16_F32BF16BF16F32_TN,
                                 DataType::kBF16, 64, 64, 2, 2, 4, 2>;
using BF16_128 = WeightGradConfig<cutlass::bfloat16_t, SM80_16x8x16_F32BF16BF16F32_TN,
                                  DataType::kBF16, 128, 128, 4, 2, 3, 1>;
#endif

struct Entry {
  WeightGradKernelDesc desc;
  LaunchFn fn;
  /// Resident blocks per SM the default split aims for: the small tiles are
  /// latency-bound and want the device oversubscribed, the 128x128 tile with
  /// its eight warps and 64 KB of atomics per part wants one wave.
  int blocks_per_sm;
};

constexpr Entry kTable[] = {
#if defined(T4SPARSE_ENABLE_F16)
    {describe<F16_32>("wg_f16_sm80_32x32x32_s4"), &launch<F16_32>, 8},
    {describe<F16_64>("wg_f16_sm80_64x64x32_s4"), &launch<F16_64>, 4},
    {describe<F16_128>("wg_f16_sm80_128x128x32_s3"), &launch<F16_128>, 1},
#endif
#if defined(T4SPARSE_ENABLE_BF16)
    {describe<BF16_32>("wg_bf16_sm80_32x32x32_s4"), &launch<BF16_32>, 8},
    {describe<BF16_64>("wg_bf16_sm80_64x64x32_s4"), &launch<BF16_64>, 4},
    {describe<BF16_128>("wg_bf16_sm80_128x128x32_s3"), &launch<BF16_128>, 1},
#endif
};
constexpr std::size_t kCount = sizeof(kTable) / sizeof(kTable[0]);

/// Multiprocessors of the current device, queried once per device.
int sm_count() {
  static std::atomic<int> cached[64];
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 0;
  int n = cached[dev].load(std::memory_order_relaxed);
  if (n > 0) return n;
  if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return 0;
  cached[dev].store(n, std::memory_order_relaxed);
  return n;
}

/// Largest tile that divides both channel counts: fewest atomics per FLOP.
int pick(const WeightGradArgs& a) {
  int best = -1;
  for (std::size_t i = 0; i < kCount; ++i) {
    const auto& d = kTable[i].desc;
    if (!d.supports(a.c_in, a.c_out, a.dtype)) continue;
    if (best < 0 || d.tile_m * d.tile_n > kTable[best].desc.tile_m * kTable[best].desc.tile_n)
      best = int(i);
  }
  return best;
}

}  // namespace

Span<const WeightGradKernelDesc> kernels() noexcept {
  static const std::vector<WeightGradKernelDesc> descs = [] {
    std::vector<WeightGradKernelDesc> v;
    for (const auto& e : kTable) v.push_back(e.desc);
    return v;
  }();
  return {descs.data(), descs.size()};
}

Status weight_grad(const WeightGradArgs& a, const Rulebook& rb, cudaStream_t stream) noexcept {
  if (!a.features || !a.grad_out || !a.grad_weight || a.c_in <= 0 || a.c_out <= 0)
    return Status::kInvalidArgument;
  if (!rb.pairs_kernel.data || !rb.mask_argsort.data || !rb.tile_mask.data ||
      rb.kernel_volume <= 0 || rb.padded_m <= 0 || rb.tile_m != kMaskRows)
    return Status::kInvalidArgument;
  if (a.kernel_id >= int(kCount)) return Status::kInvalidArgument;
  const int id = a.kernel_id >= 0 ? a.kernel_id : pick(a);
  if (id < 0) return Status::kNoKernelForConfig;
  const auto& e = kTable[id];
  if (!e.desc.supports(a.c_in, a.c_out, a.dtype)) return Status::kNoKernelForConfig;

  // The reduction split balances two costs. The kernel is gather-bound like
  // the forward, so it wants enough resident blocks to hide latency; but every
  // part adds a c_out x c_in tile of fp32 atomics, which on the wide stages
  // outweighs the gathers unless the parts stay few. The row bound below keeps
  // the atomic traffic under the gather traffic (rows x (c_in + c_out) x 2 B
  // against parts x c_out x c_in x 4 B, at roughly a third of rows present).
  const int num_tiles = rb.padded_m / kMaskRows;
  const int tiles_mn = (a.c_out / e.desc.tile_m) * (a.c_in / e.desc.tile_n);
  int split = a.split_k;
  if (split <= 0) {
    const int target = e.blocks_per_sm * std::max(sm_count(), 1);
    split = std::max(1, (target + tiles_mn * rb.kernel_volume - 1) / (tiles_mn * rb.kernel_volume));
    const double c = std::sqrt(double(a.c_in) * a.c_out);
    split = std::min(split, std::max(1, int(rb.padded_m / (8.0 * c))));
  }
  if (std::int64_t(rb.kernel_volume) * split > 65535) return Status::kInvalidArgument;
  return e.fn(a, rb, split, stream);
}

}  // namespace t4sparse::train
