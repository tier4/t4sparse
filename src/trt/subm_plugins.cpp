// SPDX-License-Identifier: Apache-2.0
//
// SubMRulebook and SubMConv, this library's own plugin pair.
// SubMConv's inputs, modes and epilogue are in subm_contract.hpp.

#include "t4sparse/trt/plugins.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "log.hpp"
#include "subm_contract.hpp"
#include "t4sparse/conv.hpp"
#include "t4sparse/index.hpp"
#include "t4sparse/device.hpp"
#include "t4sparse/registry.hpp"
#include "t4sparse/tune.hpp"

namespace t4sparse::trt {
namespace {

/// The conv plugin's workspace as the library wants it. TensorRT sizes it from
/// getWorkspaceSize(), which returns conv::workspace_size().
inline Workspace conv_ws(void* workspace) {
  return {static_cast<std::byte*>(workspace), conv::workspace_size()};
}

using namespace nvinfer1;
using subm::at;
using subm::Slot;

// The rulebook is emitted at the library's fixed granularities: masks per
// kMaskRows rows, pairs padded to kPadRows. Every kernel whose TileM is a
// multiple of kMaskRows and divides kPadRows can run on it.
constexpr std::int32_t kMaskRows = t4sparse::kMaskRows;
constexpr std::int32_t kPadRows = t4sparse::kPadRows;

/// The ONNX parser hands INTS attributes through as int32 arrays; a plugin
/// built by hand may pass them as kDIMS instead. Both are accepted.
constexpr std::int32_t kMaxAttrLen = 8;  // ndim-ish; nothing here is a big list

void read_ints(const PluginField& f, std::vector<std::int32_t>& out) {
  // A declared-but-absent attribute can arrive with an arbitrary length, so the length is bounded.
  if (f.data == nullptr || f.length < 1 || f.length > kMaxAttrLen) return;
  const std::int32_t n = f.length;
  switch (f.type) {
    case PluginFieldType::kDIMS: {
      const auto* d = static_cast<const Dims*>(f.data);
      out.assign(d->d, d->d + d->nbDims);
      break;
    }
    case PluginFieldType::kINT64: {
      // ONNX INTS are int64, and the parser passes them through as such.
      const auto* v = static_cast<const std::int64_t*>(f.data);
      out.assign(v, v + n);
      break;
    }
    default: {
      const auto* v = static_cast<const std::int32_t*>(f.data);
      out.assign(v, v + n);
      break;
    }
  }
}

/// Scalars arrive as int32 or int64.
std::int32_t read_int(const PluginField& f) {
  if (f.data == nullptr) return 0;
  if (f.type == PluginFieldType::kINT64)
    return static_cast<std::int32_t>(*static_cast<const std::int64_t*>(f.data));
  return *static_cast<const std::int32_t*>(f.data);
}

/// The ONNX parser counts the terminator in a string's length; a hand-built
/// field may not. Either way the string ends at the first NUL.
std::string read_string(const PluginField& f) {
  if (f.data == nullptr || f.type != PluginFieldType::kCHAR || f.length < 0) return {};
  const auto* chars = static_cast<const char*>(f.data);
  return std::string(chars, strnlen(chars, static_cast<std::size_t>(f.length)));
}

float read_float(const PluginField& f, float fallback) {
  if (f.data == nullptr || f.type != PluginFieldType::kFLOAT32) return fallback;
  return *static_cast<const float*>(f.data);
}

/// One float32 number, or a problem naming the attribute; an empty list is no scale.
void read_scale(const PluginField& f, std::optional<float>& out, std::string& problem) {
  if (f.length == 0) return;
  if (f.type != PluginFieldType::kFLOAT32 || f.length != 1)
    problem = std::string(f.name) + " is not one float32";  // a FLOAT, or FLOATS of one
  else
    out = *static_cast<const float*>(f.data);
}

/// A float32 list, or a problem naming the attribute; an empty list is no scale.
void read_scales(const PluginField& f, std::vector<float>& out, std::string& problem) {
  if (f.length == 0) return;
  if (f.type != PluginFieldType::kFLOAT32 || f.length < 1) {
    problem = std::string(f.name) + " is not a float32 list";
    return;
  }
  const auto* v = static_cast<const float*>(f.data);
  out.assign(v, v + f.length);
}

void trace_field(const PluginField& f) {
  if (std::getenv("T4SPARSE_DUMP") == nullptr) return;
  std::fprintf(stderr, "[t4sparse] attr %-16s type=%d len=%d%s\n", f.name,
               static_cast<int>(f.type), f.length, f.data ? "" : " (absent)");
}

const char* activation_name(conv::Activation a) {
  switch (a) {
    case conv::Activation::kReLU: return "relu";
    case conv::Activation::kLeakyReLU: return "leaky_relu";
    default: return "none";
  }
}

/// -1 for a name the node does not define.
std::int32_t activation_code(const std::string& s) {
  if (s == "none") return static_cast<std::int32_t>(conv::Activation::kNone);
  if (s == "relu") return static_cast<std::int32_t>(conv::Activation::kReLU);
  if (s == "leaky_relu") return static_cast<std::int32_t>(conv::Activation::kLeakyReLU);
  return -1;
}

// --- SubMRulebook ------------------------------------------------------------
//
// attributes: kernel_size ints[3], spatial_shape ints[3]
// in : 0 coords int32 [N, 4]
// out: 0 pairs int32 [k0, k1, k2, P]
//      1 point_mask int32 [N, 1]
//      2 mask_argsort int32 [N]
//      3 tile_mask int32 [P / kMaskRows]
// P is N rounded up to kPadRows: a row per kernel tap, mask-sorted, absent
// neighbours predicated off in the mainloop; one tile-mask word per kMaskRows rows.
struct RulebookAttrs {
  std::vector<std::int32_t> kernel_size;
  std::vector<std::int32_t> spatial_shape;
  std::string node_name;

  ConvSpec to_spec() const {
    ConvSpec s;
    for (int d = 0; d < 3; ++d) {
      s.kernel[d] = kernel_size[d];
      s.spatial_shape[d] = spatial_shape[d];
    }
    return s;
  }
  /// Why a node has no rulebook, or empty. The kernel volume is a mask word, so
  /// it is at most 32; symmetric taps need odd sizes.
  std::string problem() const {
    if (kernel_size.empty()) return "kernel_size is missing";
    if (spatial_shape.empty()) return "spatial_shape is missing";
    if (kernel_size.size() != 3 || spatial_shape.size() != 3)
      return "kernel_size " + extent(kernel_size) + ", spatial_shape " + extent(spatial_shape) +
             "; three ints each";
    std::int64_t kv = 1;
    for (auto k : kernel_size) {
      if (k < 1 || k % 2 == 0) return "kernel_size " + extent(kernel_size) + "; odd on every axis";
      kv *= k;
    }
    if (kv > 32)
      return "kernel_size " + extent(kernel_size) + " has " + std::to_string(kv) +
             " taps; at most 32";
    for (auto s : spatial_shape)
      if (s < 1) return "spatial_shape " + extent(spatial_shape) + "; positive on every axis";
    return {};
  }

  /// "3x3x1"
  static std::string extent(const std::vector<std::int32_t>& v) {
    std::string s;
    for (auto e : v) s += (s.empty() ? "" : "x") + std::to_string(e);
    return s;
  }
};

class SubMRulebookPlugin : public IPluginV3,
                           public IPluginV3OneCore,
                           public IPluginV3OneBuild,
                           public IPluginV3OneRuntime {
 public:
  explicit SubMRulebookPlugin(RulebookAttrs a, TensorRTPhase phase)
      : attrs_(std::move(a)), build_phase_(phase == TensorRTPhase::kBUILD) {
    build_fields();
  }

  IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
    switch (t) {
      case PluginCapabilityType::kCORE: return static_cast<IPluginV3OneCore*>(this);
      case PluginCapabilityType::kBUILD: return static_cast<IPluginV3OneBuild*>(this);
      case PluginCapabilityType::kRUNTIME: return static_cast<IPluginV3OneRuntime*>(this);
    }
    return nullptr;
  }
  IPluginV3* clone() noexcept override {
    return new SubMRulebookPlugin(
        attrs_, build_phase_ ? TensorRTPhase::kBUILD : TensorRTPhase::kRUNTIME);
  }

  const char* getPluginName() const noexcept override { return kSubMRulebookName; }
  const char* getPluginVersion() const noexcept override { return kPluginVersion; }
  const char* getPluginNamespace() const noexcept override { return kPluginNamespace; }

  std::int32_t getNbOutputs() const noexcept override { return 4; }

  std::int32_t configurePlugin(const DynamicPluginTensorDesc* in, std::int32_t nb_in,
                               const DynamicPluginTensorDesc*,
                               std::int32_t nb_out) noexcept override {
    const char* node = attrs_.node_name.c_str();
    if (nb_in != 1 || nb_out != 4)
      T4SPARSE_TRT_FAIL("SubMRulebook %s: %d inputs, %d outputs; want 1 and 4", node, nb_in,
                        nb_out);
    if (in[0].desc.dims.nbDims != 2 || in[0].desc.dims.d[1] != 4)
      T4SPARSE_TRT_FAIL("SubMRulebook %s: coords are %s; want [N, 4]", node,
                        dims_string(in[0].desc.dims).c_str());
    if (const auto why = attrs_.problem(); !why.empty())
      T4SPARSE_TRT_FAIL("SubMRulebook %s: %s", node, why.c_str());
    return 0;
  }

  std::int32_t getOutputDataTypes(nvinfer1::DataType* out, std::int32_t nb,
                                  const nvinfer1::DataType*,
                                  std::int32_t) const noexcept override {
    for (std::int32_t i = 0; i < nb; ++i) out[i] = nvinfer1::DataType::kINT32;
    return 0;
  }

  std::int32_t getOutputShapes(const DimsExprs* inputs, std::int32_t nb_inputs,
                               const DimsExprs*, std::int32_t, DimsExprs* out,
                               std::int32_t nb_outputs,
                               IExprBuilder& eb) noexcept override {
    if (nb_inputs != 1 || nb_outputs != 4 || inputs[0].nbDims != 2) return -1;
    if (const auto why = attrs_.problem(); !why.empty())
      T4SPARSE_TRT_FAIL("SubMRulebook %s: %s", attrs_.node_name.c_str(), why.c_str());
    const IDimensionExpr* n = inputs[0].d[0];

    // [k0, k1, k2, P]: a row per tap padded to kPadRows, which gives every TileM
    // an unpredicated M dimension.
    const auto* padded = eb.operation(
        DimensionOperation::kPROD,
        *eb.operation(DimensionOperation::kFLOOR_DIV,
                      *eb.operation(DimensionOperation::kSUM, *n,
                                    *eb.constant(kPadRows - 1)),
                      *eb.constant(kPadRows)),
        *eb.constant(kPadRows));
    out[0].nbDims = 4;
    for (int d = 0; d < 3; ++d) out[0].d[d] = eb.constant(attrs_.kernel_size[d]);
    out[0].d[3] = padded;

    out[1].nbDims = 2;
    out[1].d[0] = n;
    out[1].d[1] = eb.constant(1);

    out[2].nbDims = 1;
    out[2].d[0] = n;

    out[3].nbDims = 1;  // one mask word per kMaskRows sorted rows
    out[3].d[0] =
        eb.operation(DimensionOperation::kFLOOR_DIV, *padded, *eb.constant(kMaskRows));
    return 0;
  }

  bool supportsFormatCombination(std::int32_t pos, const DynamicPluginTensorDesc* io,
                                 std::int32_t, std::int32_t) noexcept override {
    return io[pos].desc.format == TensorFormat::kLINEAR &&
           io[pos].desc.type == nvinfer1::DataType::kINT32;
  }

  std::size_t getWorkspaceSize(const DynamicPluginTensorDesc* inputs, std::int32_t,
                               const DynamicPluginTensorDesc*,
                               std::int32_t) const noexcept override {
    const std::int32_t n = static_cast<std::int32_t>(inputs[0].max.d[0]);
    return index::workspace_size(attrs_.to_spec(), n);
  }

  std::int32_t onShapeChange(const PluginTensorDesc*, std::int32_t,
                             const PluginTensorDesc*, std::int32_t) noexcept override {
    return 0;
  }
  IPluginV3* attachToContext(IPluginResourceContext*) noexcept override {
    return clone();
  }
  const PluginFieldCollection* getFieldsToSerialize() noexcept override { return &fc_; }

  std::int32_t enqueue(const PluginTensorDesc* in_desc, const PluginTensorDesc*,
                       const void* const* inputs, void* const* outputs,
                       void* workspace, cudaStream_t stream) noexcept override {
    const std::int32_t n = static_cast<std::int32_t>(in_desc[0].dims.d[0]);
    if (n <= 0) return 0;

    // TensorRT times a plugin by calling enqueue against buffers it allocated
    // and never filled. Nothing consumes this output during a build, so a
    // build-phase instance does nothing.
    if (build_phase_) return 0;

    const ConvSpec spec = attrs_.to_spec();
    const std::int32_t kv = spec.kernel_volume();
    const std::int32_t padded = padded_rows(n);

    Rulebook rb;
    rb.pairs_kernel = {static_cast<std::int32_t*>(outputs[0]),
                       static_cast<std::size_t>(kv) * padded};
    rb.point_mask = {static_cast<std::uint32_t*>(outputs[1]), static_cast<std::size_t>(n)};
    rb.mask_argsort = {static_cast<std::int32_t*>(outputs[2]), static_cast<std::size_t>(n)};
    rb.tile_mask = {static_cast<std::uint32_t*>(outputs[3]),
                    static_cast<std::size_t>(padded / kMaskRows)};

    const std::size_t ws = index::workspace_size(spec, n);
    if (std::getenv("T4SPARSE_DUMP") != nullptr)
      std::fprintf(stderr, "[t4sparse] SubMRulebook enqueue n=%d kv=%d padded=%d ws=%zu\n", n,
                   kv, padded, ws);
    const Status st = index::build(spec, {static_cast<const std::int32_t*>(inputs[0]),
                                          static_cast<std::size_t>(n) * 4},
                                   n, kMaskRows, rb,
                                   {static_cast<std::byte*>(workspace), ws}, stream);
    if (st != Status::kSuccess)
      T4SPARSE_TRT_FAIL("SubMRulebook %s: index::build failed: %s (n=%d kv=%d)",
                        attrs_.node_name.c_str(), to_string(st), n, kv);
    return 0;
  }

 private:
  /// Everything the runtime object needs: TensorRT rebuilds the executing
  /// plugin from these fields only.
  void build_fields() {
    fields_.clear();
    fields_.emplace_back(PluginField{"kernel_size", attrs_.kernel_size.data(),
                                     PluginFieldType::kINT32,
                                     static_cast<std::int32_t>(attrs_.kernel_size.size())});
    fields_.emplace_back(PluginField{"spatial_shape", attrs_.spatial_shape.data(),
                                     PluginFieldType::kINT32,
                                     static_cast<std::int32_t>(attrs_.spatial_shape.size())});
    fc_.nbFields = static_cast<std::int32_t>(fields_.size());
    fc_.fields = fields_.data();
  }

  RulebookAttrs attrs_;
  bool build_phase_{false};
  std::vector<PluginField> fields_;
  PluginFieldCollection fc_{};
};

class SubMRulebookCreator : public IPluginCreatorV3One {
 public:
  SubMRulebookCreator() {
    fields_ = {PluginField{"kernel_size", nullptr, PluginFieldType::kINT32, 3},
               PluginField{"spatial_shape", nullptr, PluginFieldType::kINT32, 3}};
    fc_.nbFields = static_cast<std::int32_t>(fields_.size());
    fc_.fields = fields_.data();
  }
  IPluginV3* createPlugin(const AsciiChar* name, const PluginFieldCollection* fc,
                          TensorRTPhase phase) noexcept override {
    RulebookAttrs a;
    if (name != nullptr) a.node_name = name;
    for (std::int32_t i = 0; fc != nullptr && i < fc->nbFields; ++i) {
      const PluginField& f = fc->fields[i];
      trace_field(f);
      if (f.data == nullptr) continue;
      const std::string n = f.name;
      if (n == "kernel_size") read_ints(f, a.kernel_size);
      else if (n == "spatial_shape") read_ints(f, a.spatial_shape);
    }
    if (std::getenv("T4SPARSE_DUMP") != nullptr)
      std::fprintf(stderr, "[t4sparse] SubMRulebook %s kernel_size=%s spatial_shape=%s\n",
                   a.node_name.c_str(), RulebookAttrs::extent(a.kernel_size).c_str(),
                   RulebookAttrs::extent(a.spatial_shape).c_str());
    return new SubMRulebookPlugin(std::move(a), phase);
  }
  const PluginFieldCollection* getFieldNames() noexcept override { return &fc_; }
  const AsciiChar* getPluginName() const noexcept override { return kSubMRulebookName; }
  const AsciiChar* getPluginVersion() const noexcept override { return kPluginVersion; }
  const AsciiChar* getPluginNamespace() const noexcept override { return kPluginNamespace; }

 private:
  std::vector<PluginField> fields_;
  PluginFieldCollection fc_{};
};

// --- SubMConv ----------------------------------------------------------------
//
// attributes: activation string, act_alpha float, and the scales
// scales, inputs and output: subm_contract.hpp
struct ConvAttrs {
  std::string activation{"none"};
  float act_alpha{0.f};
  subm::Scales scales;
  std::string problem;         ///< an attribute of the wrong type, or empty
  std::int32_t kernel_id{-1};  ///< chosen at engine build, carried in the engine
  std::string node_name;
};

/// A device copy of a float list.
struct DeviceFloats {
  float* data{nullptr};
  DeviceFloats() = default;
  DeviceFloats(const DeviceFloats&) = delete;
  DeviceFloats& operator=(const DeviceFloats&) = delete;
  ~DeviceFloats() { cudaFree(data); }
};

class SubMConvPlugin : public IPluginV3,
                       public IPluginV3OneCore,
                       public IPluginV3OneBuild,
                       public IPluginV3OneRuntime {
 public:
  explicit SubMConvPlugin(ConvAttrs a, TensorRTPhase phase)
      : attrs_(std::move(a)), build_phase_(phase == TensorRTPhase::kBUILD) {
    kernel_id_ = attrs_.kernel_id;
    build_fields();
  }

  IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
    switch (t) {
      case PluginCapabilityType::kCORE: return static_cast<IPluginV3OneCore*>(this);
      case PluginCapabilityType::kBUILD: return static_cast<IPluginV3OneBuild*>(this);
      case PluginCapabilityType::kRUNTIME: return static_cast<IPluginV3OneRuntime*>(this);
    }
    return nullptr;
  }
  IPluginV3* clone() noexcept override {
    auto* p = new SubMConvPlugin(
        attrs_, build_phase_ ? TensorRTPhase::kBUILD : TensorRTPhase::kRUNTIME);
    p->c_in_ = c_in_;
    p->c_out_ = c_out_;
    for (int d = 0; d < 3; ++d) p->kernel_[d] = kernel_[d];
    p->dtype_ = dtype_;
    p->kernel_id_ = kernel_id_;
    p->weight_scale_ = weight_scale_;
    return p;
  }

  const char* getPluginName() const noexcept override { return kSubMConvName; }
  const char* getPluginVersion() const noexcept override { return kPluginVersion; }
  const char* getPluginNamespace() const noexcept override { return kPluginNamespace; }

  std::int32_t getNbOutputs() const noexcept override { return 1; }

  /// The contract first, then the kernel table: a bad node is refused on any
  /// machine, with the reason printed. Shapes are concrete here, so the kernel
  /// is chosen once at engine build and serialised into the engine.
  std::int32_t configurePlugin(const DynamicPluginTensorDesc* in, std::int32_t nb_in,
                               const DynamicPluginTensorDesc* out,
                               std::int32_t) noexcept override {
    const char* node = attrs_.node_name.c_str();
    if (!attrs_.problem.empty()) T4SPARSE_TRT_FAIL("SubMConv %s: %s", node, attrs_.problem.c_str());
    if (const auto why = subm::refusal(in, nb_in, out[0].desc.type, attrs_.scales))
      T4SPARSE_TRT_FAIL("SubMConv %s: %s", node, why->c_str());
    if (activation_code(attrs_.activation) < 0)
      T4SPARSE_TRT_FAIL("SubMConv %s: activation \"%s\" is not none, relu or leaky_relu", node,
                        attrs_.activation.c_str());
    const auto& flt = in[at(Slot::kWeights)].desc.dims;
    c_out_ = static_cast<std::int32_t>(flt.d[0]);
    c_in_ = static_cast<std::int32_t>(flt.d[4]);
    for (int d = 0; d < 3; ++d) kernel_[d] = static_cast<std::int32_t>(flt.d[1 + d]);
    dtype_ = in[0].desc.type;
    kernel_id_ = tune::heuristic(layer_spec(), element_type(), kMaskRows, device_sm());
    if (kernel_id_ < 0)
      T4SPARSE_TRT_FAIL("SubMConv %s: no compiled kernel for c_in=%d c_out=%d", node, c_in_,
                        c_out_);
    // The output type must be the one the chosen kernel's epilogue writes.
    const t4sparse::DataType written = registry::kernels().data[kernel_id_].out_dtype;
    if (written != to_element(out[0].desc.type))
      T4SPARSE_TRT_FAIL("SubMConv %s: no compiled kernel writes %s from %s features", node,
                        subm::type_name(out[0].desc.type), subm::type_name(in[0].desc.type));
    return 0;
  }

  std::int32_t getOutputDataTypes(nvinfer1::DataType* out, std::int32_t,
                                  const nvinfer1::DataType* in,
                                  std::int32_t nb_in) const noexcept override {
    // A type supportsFormatCombination refuses fails the build with only "no
    // supported formats"; the graph's types reach here in every mode.
    const char* node = attrs_.node_name.c_str();
    if (!attrs_.problem.empty()) T4SPARSE_TRT_FAIL("SubMConv %s: %s", node, attrs_.problem.c_str());
    if (const auto why = subm::type_refusal(in, nb_in, attrs_.scales))
      T4SPARSE_TRT_FAIL("SubMConv %s: %s", node, why->c_str());
    const std::optional<subm::Mode> mode = subm::mode_for(attrs_.scales);
    if (!mode) T4SPARSE_TRT_FAIL("SubMConv %s: the scale attributes name no mode", node);
    out[0] = subm::output_type(*mode, in[at(Slot::kFeatures)]);
    return 0;
  }

  std::int32_t getOutputShapes(const DimsExprs* inputs, std::int32_t nb_inputs,
                               const DimsExprs*, std::int32_t, DimsExprs* out,
                               std::int32_t, IExprBuilder&) noexcept override {
    // TensorRT asks for the output shapes before configurePlugin.
    const char* node = attrs_.node_name.c_str();
    if (nb_inputs != subm::kInputs)
      T4SPARSE_TRT_FAIL("SubMConv %s: %d inputs; want %d", node, nb_inputs, subm::kInputs);
    if (inputs[0].nbDims != 2 || inputs[1].nbDims != 5)
      T4SPARSE_TRT_FAIL("SubMConv %s: features of rank %d, weights of rank %d; want 2 and 5",
                        node, inputs[0].nbDims, inputs[1].nbDims);
    out[0].nbDims = 2;
    out[0].d[0] = inputs[0].d[0];  // submanifold: one row per input point
    out[0].d[1] = inputs[1].d[0];  // c_out
    return 0;
  }

  bool supportsFormatCombination(std::int32_t pos, const DynamicPluginTensorDesc* io,
                                 std::int32_t nb_inputs, std::int32_t) noexcept override {
    if (io[pos].desc.format != TensorFormat::kLINEAR) return false;
    const auto mode = subm::mode_for(attrs_.scales);
    if (!mode || nb_inputs != subm::kInputs) return false;
    const nvinfer1::DataType features = io[0].desc.type;
    if (!subm::accepts(pos, io[pos].desc.type, features, *mode)) return false;
    // Features are offered only when the compiled kernel table can run them, so a
    // missing kernel fails the build.
    return pos != 0 || have_kernel_for(features, &io[1].desc.dims);
  }

  std::size_t getWorkspaceSize(const DynamicPluginTensorDesc*, std::int32_t,
                               const DynamicPluginTensorDesc*,
                               std::int32_t) const noexcept override {
    return conv::workspace_size();
  }

  std::int32_t onShapeChange(const PluginTensorDesc*, std::int32_t,
                             const PluginTensorDesc*, std::int32_t) noexcept override {
    return 0;
  }
  /// The kernel reads weight_scale from device memory; it is uploaded here,
  /// once per context, so enqueue copies nothing.
  IPluginV3* attachToContext(IPluginResourceContext*) noexcept override {
    auto* p = static_cast<SubMConvPlugin*>(clone());
    const auto& w = attrs_.scales.weight;
    if (build_phase_ || w.empty() || p->weight_scale_) return p;
    auto dev = std::make_shared<DeviceFloats>();
    const std::size_t bytes = w.size() * sizeof(float);
    if (cudaMalloc(&dev->data, bytes) != cudaSuccess ||
        cudaMemcpy(dev->data, w.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
      delete p;
      log_message(ILogger::Severity::kERROR, "SubMConv %s: weight_scale did not reach the device",
                  attrs_.node_name.c_str());
      return nullptr;
    }
    p->weight_scale_ = std::move(dev);
    return p;
  }
  const PluginFieldCollection* getFieldsToSerialize() noexcept override { return &fc_; }

  std::int32_t enqueue(const PluginTensorDesc* in_desc, const PluginTensorDesc* out_desc,
                       const void* const* inputs, void* const* outputs, void* workspace,
                       cudaStream_t stream) noexcept override {
    const std::int32_t n = static_cast<std::int32_t>(out_desc[0].dims.d[0]);
    if (n <= 0) return 0;

    // Derive the shapes here rather than trusting configurePlugin: TensorRT
    // rebuilds the executing plugin from serialised fields, so anything only a
    // build-phase object learned is gone by now. The descriptors carry it all.
    const auto& w = in_desc[1].dims;
    ConvSpec spec;
    for (int d = 0; d < 3; ++d) spec.kernel[d] = static_cast<std::int32_t>(w.d[1 + d]);
    spec.c_out = static_cast<std::int32_t>(w.d[0]);
    spec.c_in = static_cast<std::int32_t>(w.d[4]);
    const std::int32_t kv = spec.kernel_volume();
    const std::int32_t padded = padded_rows(n);
    const t4sparse::DataType dt = to_element(in_desc[0].type);
    const auto& pairs = in_desc[2].dims;
    if (pairs.nbDims != 4 || pairs.d[0] != spec.kernel[0] || pairs.d[1] != spec.kernel[1] ||
        pairs.d[2] != spec.kernel[2] || pairs.d[3] != padded)
      T4SPARSE_TRT_FAIL("SubMConv %s: pairs is %s; want [%d, %d, %d, %d]",
                        attrs_.node_name.c_str(), dims_string(pairs).c_str(), spec.kernel[0],
                        spec.kernel[1], spec.kernel[2], padded);

    conv::Args args;
    args.spec = spec;
    args.features = inputs[at(Slot::kFeatures)];
    args.weights = inputs[at(Slot::kWeights)];
    args.bias = inputs[at(Slot::kBias)];
    args.out = outputs[0];
    args.dtype = dt;
    args.act = static_cast<conv::Activation>(activation_code(attrs_.activation));
    args.act_alpha = attrs_.act_alpha;

    // TensorRT times a plugin by calling enqueue during the build, against
    // buffers it allocated and never filled. For this plugin those buffers are
    // indices, so running on them would gather from wild addresses: a
    // build-phase instance does nothing.
    if (build_phase_) return 0;

    if (attrs_.scales.input) {
      if (!weight_scale_)
        T4SPARSE_TRT_FAIL("SubMConv %s: enqueue on a plugin no context attached",
                          attrs_.node_name.c_str());
      args.scales.per_channel = weight_scale_->data;
      args.scales.input = *attrs_.scales.input;
    }
    if (attrs_.scales.output) args.scales.output = *attrs_.scales.output;

    Rulebook rb;
    rb.pairs_kernel = {const_cast<std::int32_t*>(
                           static_cast<const std::int32_t*>(inputs[at(Slot::kPairs)])),
                       static_cast<std::size_t>(kv) * padded};
    rb.mask_argsort = {const_cast<std::int32_t*>(
                           static_cast<const std::int32_t*>(inputs[at(Slot::kMaskArgsort)])),
                       static_cast<std::size_t>(n)};
    // The mainloop predicates absent taps off per row, so it needs the
    // per-point tap bits, not just the tile-level reduction.
    rb.point_mask = {reinterpret_cast<std::uint32_t*>(const_cast<std::int32_t*>(
                         static_cast<const std::int32_t*>(inputs[at(Slot::kPointMask)]))),
                     static_cast<std::size_t>(n)};
    rb.tile_mask = {reinterpret_cast<std::uint32_t*>(const_cast<std::int32_t*>(
                        static_cast<const std::int32_t*>(inputs[at(Slot::kTileMask)]))),
                    static_cast<std::size_t>(padded / kMaskRows)};
    rb.num_in = static_cast<std::int32_t>(in_desc[0].dims.d[0]);
    rb.num_out = n;
    rb.kernel_volume = kv;
    rb.tile_m = kMaskRows;
    rb.num_tiles = padded / kMaskRows;
    rb.padded_m = padded;

    // The kernel chosen at engine build, or the shape heuristic's when the
    // engine carries none.
    args.kernel_id = kernel_id_ >= 0 ? kernel_id_
                                     : tune::heuristic(spec, dt, kMaskRows, device_sm());

    // One line per node on the first call, so an engine's kernel choices can be
    // read off a run rather than inferred.
    if (!choice_reported_ && std::getenv("T4SPARSE_KERNELS") != nullptr) {
      const auto table = registry::kernels();
      const std::int32_t id = args.kernel_id;
      std::fprintf(stderr, "[t4sparse] %-40s c_in=%-4d c_out=%-4d n=%-7d %s %s\n",
                   attrs_.node_name.empty() ? "unnamed" : attrs_.node_name.c_str(),
                   spec.c_in, spec.c_out, n,
                   id >= 0 && static_cast<std::size_t>(id) < table.size
                       ? table.data[id].name
                       : "none",
                   activation_name(args.act));
      choice_reported_ = true;
    }

    const Status st = conv::implicit_gemm(args, rb, conv_ws(workspace), stream);
    if (st != Status::kSuccess)
      T4SPARSE_TRT_FAIL("SubMConv %s: conv::implicit_gemm failed: %s (c_in=%d c_out=%d "
                        "kernel=%d)",
                        attrs_.node_name.c_str(), to_string(st), spec.c_in, spec.c_out,
                        args.kernel_id);
    return 0;
  }

 private:
  /// The layer as configurePlugin learnt it from the weights.
  ConvSpec layer_spec() const {
    ConvSpec spec;
    for (int d = 0; d < 3; ++d) spec.kernel[d] = kernel_[d];
    spec.c_in = c_in_;
    spec.c_out = c_out_;
    return spec;
  }

  static t4sparse::DataType to_element(nvinfer1::DataType t) {
    switch (t) {
      case nvinfer1::DataType::kHALF: return t4sparse::DataType::kF16;
      case nvinfer1::DataType::kBF16: return t4sparse::DataType::kBF16;
      case nvinfer1::DataType::kINT8: return t4sparse::DataType::kS8;
      case nvinfer1::DataType::kFP8: return t4sparse::DataType::kE4M3;
      default: return t4sparse::DataType::kF32;
    }
  }
  t4sparse::DataType element_type() const { return to_element(dtype_); }

  /// True when a compiled kernel handles this element type for this layer's
  /// channel counts, read from the build-time filter shape [c_out, k, k, k, c_in].
  static bool have_kernel_for(nvinfer1::DataType t, const Dims* filters) {
    const t4sparse::DataType want = to_element(t);
    if (filters != nullptr && filters->nbDims == 5) {
      ConvSpec spec;
      spec.c_out = static_cast<std::int32_t>(filters->d[0]);
      spec.c_in = static_cast<std::int32_t>(filters->d[4]);
      return registry::select_default(spec, want, kMaskRows, device_sm()) >= 0;
    }
    // No filter shape to reason about; fall back to the element type alone.
    const auto table = registry::kernels();
    for (std::size_t i = 0; i < table.size; ++i)
      if (table.data[i].dtype == want && table.data[i].runs_on(device_sm()))
        return true;
    return false;
  }
  void build_fields() {
    fields_.clear();
    fields_.emplace_back(PluginField{"activation", attrs_.activation.c_str(),
                                     PluginFieldType::kCHAR,
                                     static_cast<std::int32_t>(attrs_.activation.size())});
    fields_.emplace_back(
        PluginField{"act_alpha", &attrs_.act_alpha, PluginFieldType::kFLOAT32, 1});
    fields_.emplace_back(
        PluginField{"kernel_id", &kernel_id_, PluginFieldType::kINT32, 1});
    const subm::Scales& sc = attrs_.scales;
    if (sc.input)
      fields_.emplace_back(PluginField{"input_scale", &*sc.input, PluginFieldType::kFLOAT32, 1});
    if (!sc.weight.empty())
      fields_.emplace_back(PluginField{"weight_scale", sc.weight.data(), PluginFieldType::kFLOAT32,
                                       static_cast<std::int32_t>(sc.weight.size())});
    if (sc.output)
      fields_.emplace_back(PluginField{"output_scale", &*sc.output, PluginFieldType::kFLOAT32, 1});
    fc_.nbFields = static_cast<std::int32_t>(fields_.size());
    fc_.fields = fields_.data();
  }

  ConvAttrs attrs_;
  std::int32_t c_in_{0}, c_out_{0};
  std::int32_t kernel_[3]{3, 3, 3};
  nvinfer1::DataType dtype_{nvinfer1::DataType::kHALF};
  std::int32_t kernel_id_{-1};
  std::shared_ptr<DeviceFloats> weight_scale_;  ///< shared by a context's clones
  /// True for the instance TensorRT builds with, false for the one it runs.
  bool build_phase_{false};
  bool choice_reported_{false};
  std::vector<PluginField> fields_;
  PluginFieldCollection fc_{};
};

class SubMConvCreator : public IPluginCreatorV3One {
 public:
  SubMConvCreator() {
    fields_ = {PluginField{"activation", nullptr, PluginFieldType::kCHAR, 1},
               PluginField{"act_alpha", nullptr, PluginFieldType::kFLOAT32, 1},
               PluginField{"input_scale", nullptr, PluginFieldType::kFLOAT32, 1},
               PluginField{"weight_scale", nullptr, PluginFieldType::kFLOAT32, 1},
               PluginField{"output_scale", nullptr, PluginFieldType::kFLOAT32, 1}};
    fc_.nbFields = static_cast<std::int32_t>(fields_.size());
    fc_.fields = fields_.data();
  }
  IPluginV3* createPlugin(const AsciiChar* name, const PluginFieldCollection* fc,
                          TensorRTPhase phase) noexcept override {
    ConvAttrs a;
    if (name != nullptr) a.node_name = name;
    for (std::int32_t i = 0; fc != nullptr && i < fc->nbFields; ++i) {
      const PluginField& f = fc->fields[i];
      trace_field(f);
      if (f.data == nullptr) continue;
      const std::string n = f.name;
      if (n == "activation") a.activation = read_string(f);
      else if (n == "act_alpha") a.act_alpha = read_float(f, a.act_alpha);
      else if (n == "kernel_id") a.kernel_id = read_int(f);
      else if (n == "input_scale") read_scale(f, a.scales.input, a.problem);
      else if (n == "weight_scale") read_scales(f, a.scales.weight, a.problem);
      else if (n == "output_scale") read_scale(f, a.scales.output, a.problem);
    }
    return new SubMConvPlugin(std::move(a), phase);
  }
  const PluginFieldCollection* getFieldNames() noexcept override { return &fc_; }
  const AsciiChar* getPluginName() const noexcept override { return kSubMConvName; }
  const AsciiChar* getPluginVersion() const noexcept override { return kPluginVersion; }
  const AsciiChar* getPluginNamespace() const noexcept override { return kPluginNamespace; }

 private:
  std::vector<PluginField> fields_;
  PluginFieldCollection fc_{};
};

}  // namespace

namespace {

SubMRulebookCreator& subm_rulebook_creator_instance() {
  static SubMRulebookCreator c;
  return c;
}

SubMConvCreator& subm_conv_creator_instance() {
  static SubMConvCreator c;
  return c;
}

}  // namespace

std::vector<IPluginCreatorV3One*> subm_creators() noexcept {
  return {&subm_rulebook_creator_instance(), &subm_conv_creator_instance()};
}

}  // namespace t4sparse::trt
