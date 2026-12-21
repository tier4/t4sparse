// SPDX-License-Identifier: Apache-2.0
//
// The masked implicit GEMM.
//
//   Out[m, n] = sum over (kv, c) of  Act[rulebook[kv][m], c] * W[n, kv, c]
//
// which is a GEMM with M = active points, N = c_out, K = kernel_volume * c_in.
// Three sparse-specific pieces sit on top of a stock CUTLASS collective:
//
//   * A is gathered inside the mainloop from the mask-sorted, tile-padded
//     rulebook: each thread loads its rows' indices one K-tile ahead and issues
//     cp.async predicated on the index's sign (-1 is an absent tap, zero-filled);
//   * the K-tile iterator walks the set bits of the tile's reduced mask, so a
//     tile skips kernel offsets none of its points use;
//   * the epilogue scatters through the mask argsort and applies bias,
//     per-channel scale and activation.
//
// spconv's KRSC weights are [c_out, kv, c_in], contiguous along the reduction
// axis, so both operands are K-major (TN) with no transform.
//
// The kernels are defined in sparse_conv_kernel.cuh and sparse_conv_umma_kernel.cuh
// and instantiated by kernels_*.cu; this file dispatches.

#include "t4sparse/conv.hpp"
#include "t4sparse/device.hpp"
#include "t4sparse/registry.hpp"

namespace t4sparse::conv {

std::size_t workspace_size() noexcept {
  // One 128-byte TMA descriptor per CTA, one CTA per SM, plus alignment.
  static const std::size_t bytes = [] {
    int n = 0, dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess)
      cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
    return std::size_t(n > 0 ? n : 1) * 128 + 128;
  }();
  return bytes;
}

Status implicit_gemm(const Args& args, const Rulebook& rb, Workspace ws,
                     cudaStream_t stream) noexcept {
  if (args.features == nullptr || args.weights == nullptr || args.out == nullptr)
    return Status::kInvalidArgument;
  if (rb.pairs_kernel.data == nullptr || rb.mask_argsort.data == nullptr ||
      rb.tile_mask.data == nullptr)
    return Status::kInvalidArgument;
  if (!(args.scales.output > 0.f)) return Status::kInvalidArgument;

  const auto table = registry::kernels();
  const int sm = device_sm();
  std::int32_t id = args.kernel_id;
  if (id < 0) {
    // No tuned kernel: use the registry's default.
    id = registry::select_default(args.spec, args.dtype, rb.tile_m, sm);
    if (id < 0)
      return table.size == 0 ? Status::kNotImplemented : Status::kNoKernelForConfig;
  } else if (static_cast<std::size_t>(id) >= table.size) {
    return Status::kInvalidArgument;
  }

  const registry::KernelDesc& k = table.data[id];
  if (!k.supports(args.spec, args.dtype, rb.tile_m) || !k.runs_on(sm))
    return Status::kNoKernelForConfig;
  return k.launch(args, rb, ws, stream);
}

}  // namespace t4sparse::conv
