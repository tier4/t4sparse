// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime.h>

#include "t4sparse/conv.hpp"
#include "t4sparse/types.hpp"

namespace t4sparse::registry {

/// One compiled kernel, described for the selector and the tuner. The table is
/// a static array assembled at link time from the enabled instantiation units;
/// src/registry/registry.cpp lists them.
struct KernelDesc {
  const char* name;          ///< stable id; the tuner's cache key
  DataType dtype;      ///< element type of both operands
  DataType out_dtype;  ///< element type the epilogue writes
  std::int32_t tile_m;
  std::int32_t tile_n;
  std::int32_t tile_k;
  std::int32_t stages;
  std::int32_t load_groups;  ///< K-tile load groups in flight; 1 for mma.sync
  bool tma_weights;          ///< weights loaded by TMA rather than cp.async
  std::int32_t min_arch;     ///< SM version x10, e.g. 80
  /// Highest SM version this kernel runs on, inclusive; 0 means unbounded.
  /// `tcgen05` kernels are bounded because sm_120 lacks the instruction.
  std::int32_t max_arch;
  /// The workspace is conv::workspace_size() bytes, or empty.
  Status (*launch)(const conv::Args&, const Rulebook&, Workspace, cudaStream_t);

  /// Whether the layer's shape fits this kernel. `rb_tile_m`, the rulebook's
  /// mask granularity, must divide TileM.
  bool supports(const ConvSpec& spec, DataType dt, std::int32_t rb_tile_m) const noexcept {
    return dt == dtype && spec.c_in % tile_k == 0 && spec.c_out % tile_n == 0 &&
           rb_tile_m > 0 && tile_m % rb_tile_m == 0;
  }

  /// Whether the kernel runs on an sm_`sm` device. Kept out of supports() so the
  /// table, and with it every kernel_id, is the same on every device.
  bool runs_on(int sm) const noexcept {
    return sm >= min_arch && (max_arch == 0 || sm <= max_arch);
  }
};

/// Upper bound on the table size, and so on any candidate list.
constexpr std::size_t kMaxKernels = 64;

/// Every compiled kernel. `conv::Args::kernel_id` indexes this span; new kernels
/// are appended, so indices stay stable.
Span<const KernelDesc> kernels() noexcept;

/// Kernels that can run this layer on an sm_`sm` device, most preferred first.
std::size_t candidates(const ConvSpec& spec, DataType dt, std::int32_t tile_m, int sm,
                       std::int32_t* out_ids, std::size_t max) noexcept;

/// The first candidate, or -1 if there is none.
std::int32_t select_default(const ConvSpec& spec, DataType dt, std::int32_t tile_m,
                            int sm) noexcept;

}  // namespace t4sparse::registry
