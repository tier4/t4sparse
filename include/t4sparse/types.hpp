// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>

namespace t4sparse {

enum class Status {
  kSuccess = 0,
  kNotImplemented,
  kInvalidArgument,
  kWorkspaceTooSmall,
  kNoKernelForConfig,
  kCudaError,
};

const char* to_string(Status s) noexcept;

/// Non-owning device buffer. The library never allocates; scratch comes from a
/// caller-provided workspace.
template <class T>
struct Span {
  T* data{nullptr};
  std::size_t size{0};

  constexpr T* begin() const noexcept { return data; }
  constexpr T* end() const noexcept { return data + size; }
  constexpr bool empty() const noexcept { return size == 0; }
};

using Workspace = Span<std::byte>;

enum class DataType : std::uint8_t { kF32 = 0, kF16, kBF16, kS8, kE4M3 };

/// The rulebook's tile granularities: `tile_mask` has one word per kMaskRows
/// sorted rows, the finest kernel TileM, and `pairs_kernel` is padded to a
/// multiple of kPadRows, the coarsest. A kernel with TileM = T ORs T / kMaskRows
/// consecutive words; the mask sort is global, so the result equals a mask
/// computed at TileM.
constexpr std::int32_t kMaskRows = 32;
constexpr std::int32_t kPadRows = 256;

/// The rows `pairs_kernel` has for `rows` points: rounded up to a multiple of kPadRows.
constexpr std::int32_t padded_rows(std::int32_t rows) noexcept {
  return (rows + kPadRows - 1) / kPadRows * kPadRows;
}

/// Everything about a sparse convolution that is fixed at engine-build time.
struct ConvSpec {
  std::int32_t ndim{3};
  std::int32_t kernel[3]{3, 3, 3};
  std::int32_t stride[3]{1, 1, 1};
  std::int32_t padding[3]{0, 0, 0};
  std::int32_t dilation[3]{1, 1, 1};
  std::int32_t spatial_shape[3]{0, 0, 0};
  std::int32_t c_in{0};
  std::int32_t c_out{0};
  std::int32_t batch_size{1};
  bool submanifold{true};
  bool transposed{false};

  constexpr std::int32_t kernel_volume() const noexcept {
    return kernel[0] * kernel[1] * kernel[2];
  }
};

/// Written by index::build(), consumed by conv::implicit_gemm().
///
/// `pairs_kernel` is [kernel_volume, padded_m]: for each tap, the input row each
/// *mask-sorted* output row gathers from, -1 where the tap is absent or the row
/// is padding: spconv's pairs, permuted by `mask_argsort` and padded to kPadRows.
/// `point_mask` carries one tap bit per point in natural order, `mask_argsort`
/// groups points by mask so a tile can skip whole taps, and `tile_mask` is the
/// OR of the point masks per kMaskRows sorted rows.
struct Rulebook {
  Span<std::uint32_t> point_mask;
  Span<std::int32_t> mask_argsort;
  Span<std::uint32_t> tile_mask;
  Span<std::int32_t> pairs_kernel;
  std::int32_t num_in{0};
  std::int32_t num_out{0};
  std::int32_t kernel_volume{0};
  std::int32_t tile_m{0};     // rows per tile_mask word (kMaskRows)
  std::int32_t num_tiles{0};  // padded_m / tile_m
  std::int32_t padded_m{0};   // stride of pairs_kernel rows, a multiple of kPadRows
};

}  // namespace t4sparse
