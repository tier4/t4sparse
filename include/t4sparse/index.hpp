// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime.h>

#include "t4sparse/types.hpp"

namespace t4sparse::index {

/// Bytes of scratch build() needs for this problem size.
std::size_t workspace_size(const ConvSpec& spec, std::int32_t num_in) noexcept;

/// Elements each output span of `out` must have room for.
struct Extents {
  std::size_t point_mask{0};    // num_out
  std::size_t mask_argsort{0};  // num_out
  std::size_t tile_mask{0};     // round_up(num_out, kPadRows) / tile_m
  std::size_t pairs_kernel{0};  // kernel_volume * round_up(num_out, kPadRows)
  std::int32_t padded_m{0};
};
Extents extents(const ConvSpec& spec, std::int32_t num_in,
                std::int32_t tile_m) noexcept;

/// Build the rulebook for `coords` ([num_in, ndim+1], batch-major int32).
///
/// Submanifold layers use the input coordinates as the output set. The pairs are
/// spconv's (same neighbours, -1 for an absent one), stored as `pairs_kernel` in
/// mask-sorted row order and padded; `mask_argsort` maps back to natural order.
/// `point_mask` has one bit per offset, `mask_argsort` groups points by mask, and
/// `tile_mask` is the OR of the point masks per `tile_m` sorted rows. `tile_m`
/// is the mask granularity (kMaskRows) and must divide kPadRows.
///
/// Allocation-free; does not synchronise the host.
Status build(const ConvSpec& spec, Span<const std::int32_t> coords,
             std::int32_t num_in, std::int32_t tile_m, Rulebook& out,
             Workspace ws, cudaStream_t stream) noexcept;

}  // namespace t4sparse::index
