// SPDX-License-Identifier: Apache-2.0
//
// Row gather for the weight gradient, used instead of torch's index_select,
// which is bound by row rate (1.7 ms for 3 M short rows). One 16-byte vector per
// thread, coalesced on the output, zeros where the index is negative.

#include <cuda_runtime.h>

#include "t4sparse/c_api.h"
#include "t4sparse/types.hpp"

namespace {

__global__ void gather_rows_kernel(const int4* __restrict__ in, const int32_t* __restrict__ idx,
                                   int4* __restrict__ out, int64_t total, int vec_per_row) {
  const int64_t v = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (v >= total) return;
  const int64_t r = v / vec_per_row;
  const int c = static_cast<int>(v - r * vec_per_row);
  const int32_t src = idx[r];
  out[v] = src >= 0 ? in[static_cast<int64_t>(src) * vec_per_row + c] : make_int4(0, 0, 0, 0);
}

}  // namespace

extern "C" int t4s_gather_rows(const void* in, const int32_t* idx, void* out, int64_t rows,
                              int32_t row_bytes, void* stream) {
  using t4sparse::Status;
  if (!in || !idx || !out || rows < 0 || row_bytes <= 0 || row_bytes % 16 != 0)
    return static_cast<int>(Status::kInvalidArgument);
  const int vec = row_bytes / 16;
  const int64_t total = rows * vec;
  if (total == 0) return static_cast<int>(Status::kSuccess);
  const int threads = 256;
  const auto blocks = static_cast<unsigned>((total + threads - 1) / threads);
  gather_rows_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const int4*>(in), idx, static_cast<int4*>(out), total, vec);
  return cudaGetLastError() == cudaSuccess ? static_cast<int>(Status::kSuccess)
                                           : static_cast<int>(Status::kCudaError);
}
