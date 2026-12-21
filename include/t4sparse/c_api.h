// SPDX-License-Identifier: Apache-2.0
//
// C interface for language bindings, independent of Python and tensor libraries.
//
// Functions that can fail return a t4sparse::Status as int (0 = success;
// t4s_status_string names the rest). Buffers are caller-owned device pointers,
// sized by the *_extents / *_size queries. `stream` is a cudaStream_t passed as
// void*. Element types are t4sparse::DataType values; the training kernels take
// 1 = f16 and 2 = bf16.
#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define T4SPARSE_API __declspec(dllexport)
#else
#define T4SPARSE_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/// The four device arrays of a rulebook plus its shape, see t4sparse::Rulebook.
/// point_mask and tile_mask are uint32 words, mask_argsort and pairs_kernel
/// int32; pairs_kernel is [kernel_volume, padded_m] row-major.
typedef struct t4s_rulebook {
  void* point_mask;
  void* mask_argsort;
  void* tile_mask;
  void* pairs_kernel;
  int32_t num_points;
  int32_t kernel_volume;
  int32_t padded_m;
} t4s_rulebook;

/// Element counts of the four arrays and the padded row count, see
/// t4sparse::index::Extents.
typedef struct t4s_index_extents {
  size_t point_mask;
  size_t mask_argsort;
  size_t tile_mask;
  size_t pairs_kernel;
  int32_t padded_m;
  size_t workspace_bytes;
} t4s_index_extents;

T4SPARSE_API const char* t4s_status_string(int status);
T4SPARSE_API int32_t t4s_mask_rows(void);
T4SPARSE_API int32_t t4s_pad_rows(void);

/// Sizes to allocate before t4s_index_build for num_points coordinates.
T4SPARSE_API int t4s_index_extents_of(const int32_t kernel[3], const int32_t spatial_shape[3],
                               int32_t batch_size, int32_t num_points, t4s_index_extents* out);

/// Build the rulebook of `indices` ([num_points, 4] int32: batch index, then the
/// three grid coordinates, as in spconv) into `rb`, whose arrays are sized and
/// shape fields filled from t4s_index_extents_of.
T4SPARSE_API int t4s_index_build(const int32_t kernel[3], const int32_t spatial_shape[3],
                          int32_t batch_size, const int32_t* indices, int32_t num_points,
                          t4s_rulebook* rb, void* workspace, size_t workspace_bytes,
                          void* stream);

T4SPARSE_API size_t t4s_conv_workspace_size(void);

/// out[num_points, c_out] = conv(features[num_points, c_in]; weight), with the
/// weight in KRSC layout [c_out, k0, k1, k2, c_in]; all three in `dtype`. No
/// bias, no activation. kernel_id -1 lets the library pick.
T4SPARSE_API int t4s_implicit_gemm(int dtype, int32_t c_in, int32_t c_out, const int32_t kernel[3],
                            const void* features, const void* weight, void* out,
                            const t4s_rulebook* rb, int32_t kernel_id, void* workspace,
                            size_t workspace_bytes, void* stream);

/// Whether a compiled kernel runs this layer on the current device.
T4SPARSE_API int t4s_has_kernel(int dtype, int32_t c_in, int32_t c_out, const int32_t kernel[3]);

/// Time every candidate kernel on this problem and return the fastest as
/// kernel_id and its time in microseconds. Synchronises. `out` is scratch of
/// the output's size.
T4SPARSE_API int t4s_measure(int dtype, int32_t c_in, int32_t c_out, const int32_t kernel[3],
                      const void* features, const void* weight, void* out,
                      const t4s_rulebook* rb, void* workspace, size_t workspace_bytes,
                      int32_t* kernel_id, float* microseconds, void* stream);

/// The weight gradient, fp32 [c_out, kernel_volume, c_in], of a layer whose
/// input was `features` and whose output gradient is `grad_out`, both in
/// `dtype` and in natural row order. split_k 0 lets the library choose, 1 is a
/// serial, bit-reproducible reduction. kernel_id -1 picks by shape.
T4SPARSE_API int t4s_weight_grad(int dtype, int32_t c_in, int32_t c_out, const void* features,
                          const void* grad_out, float* grad_weight, const t4s_rulebook* rb,
                          int32_t split_k, int32_t kernel_id, void* stream);

T4SPARSE_API int t4s_has_weight_grad_kernel(int dtype, int32_t c_in, int32_t c_out);

/// out[r, :] = in[idx[r], :], or zeros where idx[r] < 0, for `rows` rows of
/// `row_bytes` bytes each (a multiple of 16).
T4SPARSE_API int t4s_gather_rows(const void* in, const int32_t* idx, void* out, int64_t rows,
                          int32_t row_bytes, void* stream);

/// The compiled kernel tables, by name; `i` in [0, count).
T4SPARSE_API int32_t t4s_kernel_count(void);
T4SPARSE_API const char* t4s_kernel_name(int32_t i);
T4SPARSE_API int32_t t4s_weight_grad_kernel_count(void);
T4SPARSE_API const char* t4s_weight_grad_kernel_name(int32_t i);

#ifdef __cplusplus
}
#endif
