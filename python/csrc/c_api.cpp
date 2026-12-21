// SPDX-License-Identifier: Apache-2.0
//
// t4sparse/c_api.h over the C++ library. Checks here cover only arguments the
// library would otherwise read out of bounds on; allocation and type checks are
// the caller's.

#include "t4sparse/c_api.h"

#include <cuda_runtime.h>

#include "t4sparse/conv.hpp"
#include "t4sparse/index.hpp"
#include "t4sparse/device.hpp"
#include "t4sparse/registry.hpp"
#include "t4sparse/train.hpp"
#include "t4sparse/tune.hpp"

namespace {

using t4sparse::Status;

int code(Status s) { return static_cast<int>(s); }

bool training_dtype(int dtype) {
  return dtype == static_cast<int>(t4sparse::DataType::kF16) ||
         dtype == static_cast<int>(t4sparse::DataType::kBF16);
}

t4sparse::ConvSpec spec_of(const int32_t kernel[3], const int32_t spatial_shape[3],
                           int32_t batch_size, int32_t c_in, int32_t c_out) {
  t4sparse::ConvSpec spec;
  for (int d = 0; d < 3; ++d) {
    spec.kernel[d] = kernel[d];
    spec.spatial_shape[d] = spatial_shape ? spatial_shape[d] : 1;
  }
  spec.batch_size = batch_size;
  spec.c_in = c_in;
  spec.c_out = c_out;
  return spec;
}

/// The library's view of the caller's four arrays. The mask granularity is
/// always kMaskRows; padded_m is the pairs table's row stride.
t4sparse::Rulebook view(const t4s_rulebook& r) {
  t4sparse::Rulebook rb;
  const auto n = static_cast<std::size_t>(r.num_points);
  rb.point_mask = {static_cast<std::uint32_t*>(r.point_mask), n};
  rb.mask_argsort = {static_cast<std::int32_t*>(r.mask_argsort), n};
  rb.tile_mask = {static_cast<std::uint32_t*>(r.tile_mask),
                  static_cast<std::size_t>(r.padded_m / t4sparse::kMaskRows)};
  rb.pairs_kernel = {static_cast<std::int32_t*>(r.pairs_kernel),
                     static_cast<std::size_t>(r.kernel_volume) * r.padded_m};
  rb.num_in = rb.num_out = r.num_points;
  rb.kernel_volume = r.kernel_volume;
  rb.padded_m = r.padded_m;
  rb.tile_m = t4sparse::kMaskRows;
  rb.num_tiles = r.padded_m / rb.tile_m;
  return rb;
}

t4sparse::conv::Args conv_args(int dtype, int32_t c_in, int32_t c_out, const int32_t kernel[3],
                               const void* features, const void* weight, void* out,
                               int32_t kernel_id) {
  t4sparse::conv::Args a;
  // The spatial shape does not enter the GEMM; the rulebook already encodes it.
  a.spec = spec_of(kernel, nullptr, 1, c_in, c_out);
  a.features = features;
  a.weights = weight;
  a.out = out;
  a.dtype = static_cast<t4sparse::DataType>(dtype);
  a.kernel_id = kernel_id;
  return a;
}

cudaStream_t stream_of(void* s) { return static_cast<cudaStream_t>(s); }

}  // namespace

extern "C" {

const char* t4s_status_string(int status) { return t4sparse::to_string(static_cast<Status>(status)); }
int32_t t4s_mask_rows(void) { return t4sparse::kMaskRows; }
int32_t t4s_pad_rows(void) { return t4sparse::kPadRows; }

int t4s_index_extents_of(const int32_t kernel[3], const int32_t spatial_shape[3],
                        int32_t batch_size, int32_t num_points, t4s_index_extents* out) {
  if (!kernel || !spatial_shape || !out || num_points < 0) return code(Status::kInvalidArgument);
  // c_in / c_out do not enter the index; any positive values will do.
  const auto spec = spec_of(kernel, spatial_shape, batch_size, 1, 1);
  const auto ext = t4sparse::index::extents(spec, num_points, t4sparse::kMaskRows);
  out->point_mask = ext.point_mask;
  out->mask_argsort = ext.mask_argsort;
  out->tile_mask = ext.tile_mask;
  out->pairs_kernel = ext.pairs_kernel;
  out->padded_m = ext.padded_m;
  out->workspace_bytes = t4sparse::index::workspace_size(spec, num_points);
  return code(Status::kSuccess);
}

int t4s_index_build(const int32_t kernel[3], const int32_t spatial_shape[3], int32_t batch_size,
                   const int32_t* indices, int32_t num_points, t4s_rulebook* rb, void* workspace,
                   size_t workspace_bytes, void* stream) {
  if (!kernel || !spatial_shape || !indices || !rb || num_points <= 0)
    return code(Status::kInvalidArgument);
  const auto spec = spec_of(kernel, spatial_shape, batch_size, 1, 1);
  auto v = view(*rb);
  return code(t4sparse::index::build(
      spec, {indices, static_cast<std::size_t>(num_points) * 4}, num_points, t4sparse::kMaskRows,
      v, {static_cast<std::byte*>(workspace), workspace_bytes}, stream_of(stream)));
}

size_t t4s_conv_workspace_size(void) { return t4sparse::conv::workspace_size(); }

int t4s_implicit_gemm(int dtype, int32_t c_in, int32_t c_out, const int32_t kernel[3],
                     const void* features, const void* weight, void* out, const t4s_rulebook* rb,
                     int32_t kernel_id, void* workspace, size_t workspace_bytes, void* stream) {
  if (!training_dtype(dtype) || !kernel || !features || !weight || !out || !rb)
    return code(Status::kInvalidArgument);
  const auto a = conv_args(dtype, c_in, c_out, kernel, features, weight, out, kernel_id);
  return code(t4sparse::conv::implicit_gemm(
      a, view(*rb), {static_cast<std::byte*>(workspace), workspace_bytes}, stream_of(stream)));
}

int t4s_has_kernel(int dtype, int32_t c_in, int32_t c_out, const int32_t kernel[3]) {
  if (!training_dtype(dtype) || !kernel) return 0;
  const auto spec = spec_of(kernel, nullptr, 1, c_in, c_out);
  const auto dt = static_cast<t4sparse::DataType>(dtype);
  const auto table = t4sparse::registry::kernels();
  for (std::size_t i = 0; i < table.size; ++i)
    if (table.data[i].supports(spec, dt, t4sparse::kMaskRows) &&
        table.data[i].runs_on(t4sparse::device_sm()))
      return 1;
  return 0;
}

int t4s_measure(int dtype, int32_t c_in, int32_t c_out, const int32_t kernel[3],
               const void* features, const void* weight, void* out, const t4s_rulebook* rb,
               void* workspace, size_t workspace_bytes, int32_t* kernel_id, float* microseconds,
               void* stream) {
  if (!training_dtype(dtype) || !kernel || !features || !weight || !out || !rb || !kernel_id ||
      !microseconds)
    return code(Status::kInvalidArgument);
  (void)workspace;
  (void)workspace_bytes;
  const auto a = conv_args(dtype, c_in, c_out, kernel, features, weight, out, -1);
  t4sparse::tune::Choice choice;
  const auto s = t4sparse::tune::measure(a, view(*rb), {}, choice, stream_of(stream));
  *kernel_id = choice.kernel_id;
  *microseconds = choice.microseconds;
  return code(s);
}

int t4s_weight_grad(int dtype, int32_t c_in, int32_t c_out, const void* features,
                   const void* grad_out, float* grad_weight, const t4s_rulebook* rb,
                   int32_t split_k, int32_t kernel_id, void* stream) {
  if (!training_dtype(dtype) || !features || !grad_out || !grad_weight || !rb)
    return code(Status::kInvalidArgument);
  t4sparse::train::WeightGradArgs a;
  a.features = features;
  a.grad_out = grad_out;
  a.grad_weight = grad_weight;
  a.dtype = static_cast<t4sparse::DataType>(dtype);
  a.c_in = c_in;
  a.c_out = c_out;
  a.split_k = split_k;
  a.kernel_id = kernel_id;
  return code(t4sparse::train::weight_grad(a, view(*rb), stream_of(stream)));
}

int t4s_has_weight_grad_kernel(int dtype, int32_t c_in, int32_t c_out) {
  if (!training_dtype(dtype)) return 0;
  const auto dt = static_cast<t4sparse::DataType>(dtype);
  for (const auto& k : t4sparse::train::kernels())
    if (k.supports(c_in, c_out, dt)) return 1;
  return 0;
}

int32_t t4s_kernel_count(void) { return static_cast<int32_t>(t4sparse::registry::kernels().size); }
const char* t4s_kernel_name(int32_t i) {
  const auto table = t4sparse::registry::kernels();
  return i >= 0 && static_cast<std::size_t>(i) < table.size ? table.data[i].name : nullptr;
}
int32_t t4s_weight_grad_kernel_count(void) {
  return static_cast<int32_t>(t4sparse::train::kernels().size);
}
const char* t4s_weight_grad_kernel_name(int32_t i) {
  const auto table = t4sparse::train::kernels();
  return i >= 0 && static_cast<std::size_t>(i) < table.size ? table.data[i].name : nullptr;
}

}  // extern "C"
