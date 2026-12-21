// SPDX-License-Identifier: Apache-2.0
//
// What a SubMConv node carries. The scale attributes select the mode, the
// element types have to agree with it, and every violation is refused at
// build. This header is the one copy of the table.
//
//                     float         8-bit in          8-bit in and out
//   attributes
//   input_scale       -             floats [1]        floats [1]
//   weight_scale      -             floats [C_out]    floats [C_out]
//   output_scale      -             -                 floats [1]
//   inputs
//   0 features        T: f32 | f16  T: s8 | e4m3      T: s8 | e4m3
//                        | bf16
//   1 weights         T [C_out, k0, k1, k2, C_in]
//   2 pairs           int32 [k0, k1, k2, P], P = N rounded up to kPadRows
//   3 point_mask      int32 [N, 1]
//   4 mask_argsort    int32 [N]
//   5 tile_mask       int32 [P / kMaskRows]
//   6 bias            f32 [C_out]
//   output            T             f16               T
//
// Which T has a kernel is the kernel table's answer, not this table's.
//
// Epilogue, in fp32:  out = act(input_scale * weight_scale[n] * acc + bias[n]) / output_scale
//
// Every scale is positive and finite. "-" is an absent attribute or an empty
// list; the ONNX parser warns about each absent one, so a writer sets it empty.
#pragma once

#include <NvInferRuntime.h>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace t4sparse::trt::subm {

enum class Mode { kFloat, k8BitIn, k8BitInOut };
const char* to_string(Mode mode) noexcept;

/// Input positions.
enum class Slot : std::int32_t {
  kFeatures,
  kWeights,
  kPairs,
  kPointMask,
  kMaskArgsort,
  kTileMask,
  kBias,
};

constexpr std::int32_t kInputs = 7;

/// The position of a slot among the inputs.
constexpr std::int32_t at(Slot slot) noexcept { return static_cast<std::int32_t>(slot); }

/// The scale attributes a node carries.
struct Scales {
  std::optional<float> input;
  std::vector<float> weight;  ///< empty when absent
  std::optional<float> output;
};

/// Why something is refused, or nothing when it is accepted.
using Refusal = std::optional<std::string>;

/// kFloat when no scale is set, k8BitIn with input_scale and weight_scale,
/// k8BitInOut with all three; nothing for any other combination.
std::optional<Mode> mode_for(const Scales& scales) noexcept;

/// Refuses scales set without their partner, and values that are not positive and finite.
Refusal scale_refusal(const Scales& scales);

bool is_8bit(nvinfer1::DataType type) noexcept;
bool is_float(nvinfer1::DataType type) noexcept;
const char* type_name(nvinfer1::DataType type) noexcept;

/// The output element type for these features.
nvinfer1::DataType output_type(Mode mode, nvinfer1::DataType features_type) noexcept;

/// Whether the tensor at `position` (`kInputs` is the output) may have `type`
/// when the features have `features_type`. Says nothing about which features
/// have a kernel.
bool accepts(std::int32_t position, nvinfer1::DataType type, nvinfer1::DataType features_type,
             Mode mode) noexcept;

/// Refuses the scales, the input count or an input's type. The weights' type is
/// left to `refusal`.
Refusal type_refusal(const nvinfer1::DataType* input_types, std::int32_t n_inputs,
                     const Scales& scales);

/// Refuses everything the table says, plus shapes that disagree with each
/// other; nothing about the kernel table.
Refusal refusal(const nvinfer1::DynamicPluginTensorDesc* input_descs, std::int32_t n_inputs,
                nvinfer1::DataType output_type_given, const Scales& scales);

}  // namespace t4sparse::trt::subm
