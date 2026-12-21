// SPDX-License-Identifier: Apache-2.0
//
// TensorRT wrappers. Two plugins with the spconv plugin nodes' names and
// arities, so an exported graph binds without being re-exported.

#include "t4sparse/trt/plugins.hpp"

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <vector>

#include "log.hpp"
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

// The rulebook is emitted at the library's fixed granularities: masks per
// kMaskRows rows, pairs padded to kPadRows. Every kernel whose TileM is a
// multiple of kMaskRows and divides kPadRows can run on it.
constexpr std::int32_t kMaskRows = t4sparse::kMaskRows;
constexpr std::int32_t kPadRows = t4sparse::kPadRows;

struct Attrs {
  std::vector<std::int32_t> ksize{3, 3, 3};
  std::vector<std::int32_t> stride{1, 1, 1};
  std::vector<std::int32_t> padding{0, 0, 0};
  std::vector<std::int32_t> dilation{1, 1, 1};
  std::vector<std::int32_t> spatial_shape{0, 0, 0};
  std::int32_t subm{1};
  std::int32_t batch_size{1};
  float output_scale{1.0f};
  std::int32_t act_type{0};  ///< spconv's codes; see conv::Activation
  float act_alpha{0.f};
  std::int32_t kernel_id{-1};  ///< chosen at engine build, carried in the engine
  /// The graph node's name, from the creator. Not serialised -- TensorRT hands
  /// it back on deserialisation too -- and used only for tracing.
  std::string node_name;

  void trace(const char* who) const {
    if (std::getenv("T4SPARSE_DUMP") == nullptr) return;
    std::fprintf(stderr,
                 "[t4sparse] %s ksize=%d,%d,%d stride=%d,%d,%d spatial=%d,%d,%d subm=%d\n",
                 who, ksize[0], ksize[1], ksize[2], stride[0], stride[1], stride[2],
                 spatial_shape[0], spatial_shape[1], spatial_shape[2], subm);
  }

  ConvSpec to_spec() const {
    ConvSpec s;
    for (int d = 0; d < 3; ++d) {
      s.kernel[d] = ksize[d];
      s.stride[d] = stride[d];
      s.padding[d] = padding[d];
      s.dilation[d] = dilation[d];
      s.spatial_shape[d] = spatial_shape[d];
    }
    s.batch_size = batch_size;
    s.submanifold = subm != 0;
    return s;
  }
};

/// The ONNX parser hands INTS attributes through as int32 arrays; a plugin
/// built by hand may pass them as kDIMS instead. Both are accepted.
constexpr std::int32_t kMaxAttrLen = 8;  // attributes are short shape vectors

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

void read_attrs(const PluginFieldCollection* fc, Attrs& a) {
  if (fc == nullptr) return;
  const bool trace = std::getenv("T4SPARSE_DUMP") != nullptr;
  for (std::int32_t i = 0; i < fc->nbFields; ++i) {
    const PluginField& f = fc->fields[i];
    const std::string name = f.name;
    if (trace)
      std::fprintf(stderr, "[t4sparse] attr %-16s type=%d len=%d%s\n", f.name,
                   static_cast<int>(f.type), f.length, f.data ? "" : " (absent)");
    if (f.data == nullptr) continue;
    // Names are the spconv ONNX nodes' attribute names; the *_dims spellings are
    // what a hand-built network passes.
    if (name == "ksize" || name == "ksize_dims") read_ints(f, a.ksize);
    else if (name == "stride" || name == "stride_dims") read_ints(f, a.stride);
    else if (name == "padding" || name == "padding_dims") read_ints(f, a.padding);
    else if (name == "dilation" || name == "dilation_dims") read_ints(f, a.dilation);
    else if (name == "spatial_shape" || name == "spatial_shape_dims")
      read_ints(f, a.spatial_shape);
    else if (name == "subm") a.subm = read_int(f);
    else if (name == "batch_size") a.batch_size = read_int(f);
    else if (name == "is_subm") a.subm = read_int(f);
    else if (name == "act_type") a.act_type = read_int(f);
    else if (name == "act_alpha" && f.type == PluginFieldType::kFLOAT32)
      a.act_alpha = *static_cast<const float*>(f.data);
    else if (name == "output_scale" && f.type == PluginFieldType::kFLOAT32)
      a.output_scale = *static_cast<const float*>(f.data);
    else if (name == "kernel_id") a.kernel_id = read_int(f);
  }
}

// --- rulebook plugin ---------------------------------------------------------
//
// in : coords            [N, 4]  int32
// out: 0 out_coords      [N, 4]  int32   (submanifold: a copy of the input)
//      1 pairs           [KV, N + kMaskRows] int32  (t4sparse layout)
//      2 point_mask      [N, 1]  int32
//      3 mask_argsort    [N]     int32
//      4 num_act_out     [1]     int32
class RulebookPlugin : public IPluginV3,
                       public IPluginV3OneCore,
                       public IPluginV3OneBuild,
                       public IPluginV3OneRuntime {
 public:
  explicit RulebookPlugin(Attrs a, TensorRTPhase phase = TensorRTPhase::kRUNTIME)
      : attrs_(std::move(a)), build_phase_(phase == TensorRTPhase::kBUILD) {
    build_fields();
  }

  // IPluginV3
  IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
    switch (t) {
      case PluginCapabilityType::kCORE: return static_cast<IPluginV3OneCore*>(this);
      case PluginCapabilityType::kBUILD: return static_cast<IPluginV3OneBuild*>(this);
      case PluginCapabilityType::kRUNTIME: return static_cast<IPluginV3OneRuntime*>(this);
    }
    return nullptr;
  }
  IPluginV3* clone() noexcept override {
    return new RulebookPlugin(
        attrs_, build_phase_ ? TensorRTPhase::kBUILD : TensorRTPhase::kRUNTIME);
  }

  // IPluginV3OneCore
  const char* getPluginName() const noexcept override { return kRulebookPluginName; }
  const char* getPluginVersion() const noexcept override { return kPluginVersion; }
  const char* getPluginNamespace() const noexcept override { return kPluginNamespace; }

  // IPluginV3OneBuild
  std::int32_t getNbOutputs() const noexcept override { return 5; }

  std::int32_t configurePlugin(const DynamicPluginTensorDesc*, std::int32_t,
                               const DynamicPluginTensorDesc*, std::int32_t) noexcept override {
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
    if (nb_inputs != 1 || nb_outputs != 5 || inputs[0].nbDims != 2) return -1;
    if (!attrs_.to_spec().submanifold) return -1;  // strided: not implemented

    std::int64_t kv = 1;
    for (auto k : attrs_.ksize) kv *= k;
    const IDimensionExpr* n = inputs[0].d[0];

    out[0] = inputs[0];

    // [kv + 1, padded_m]: kv rulebook rows padded to kPadRows, which gives every
    // TileM an unpredicated M dimension, plus one row holding the
    // padded_m / kMaskRows tile-mask words, which keeps the node's arity
    // identical to spconv's.
    const auto* padded = eb.operation(
        DimensionOperation::kPROD,
        *eb.operation(DimensionOperation::kFLOOR_DIV,
                      *eb.operation(DimensionOperation::kSUM, *n,
                                    *eb.constant(kPadRows - 1)),
                      *eb.constant(kPadRows)),
        *eb.constant(kPadRows));
    out[1].nbDims = 2;
    out[1].d[0] = eb.constant(kv + 1);
    out[1].d[1] = padded;

    out[2].nbDims = 2;
    out[2].d[0] = n;
    out[2].d[1] = eb.constant(1);

    out[3].nbDims = 1;
    out[3].d[0] = n;

    out[4].nbDims = 1;
    out[4].d[0] = eb.constant(1);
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

  // IPluginV3OneRuntime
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
    rb.point_mask = {static_cast<std::uint32_t*>(outputs[2]), static_cast<std::size_t>(n)};
    rb.mask_argsort = {static_cast<std::int32_t*>(outputs[3]), static_cast<std::size_t>(n)};
    rb.tile_mask = {tile_mask_of(outputs[1], kv, n),
                    static_cast<std::size_t>(padded / kMaskRows)};
    rb.pairs_kernel = {static_cast<std::int32_t*>(outputs[1]),
                       static_cast<std::size_t>(kv) * padded};

    if (std::getenv("T4SPARSE_DUMP") != nullptr) {
      std::vector<std::int32_t> host(std::size_t(n) * 4);
      cudaMemcpyAsync(host.data(), inputs[0], host.size() * 4, cudaMemcpyDeviceToHost,
                      stream);
      cudaStreamSynchronize(stream);
      std::uint64_t sum = 0;
      for (auto v : host) sum = sum * 1000003u + static_cast<std::uint32_t>(v);
      std::fprintf(stderr,
                   "[t4sparse] enqueue n=%d kv=%d padded=%d coord_checksum=%llu "
                   "first=(%d,%d,%d,%d) ws=%zu\n",
                   n, kv, padded, static_cast<unsigned long long>(sum), host[0],
                   host[1], host[2], host[3],
                   index::workspace_size(spec, n));
    }
    const std::size_t ws = index::workspace_size(spec, n);
    const Status st = index::build(spec, {static_cast<const std::int32_t*>(inputs[0]),
                                          static_cast<std::size_t>(n) * 4},
                                  n, kMaskRows, rb,
                                  {static_cast<std::byte*>(workspace), ws}, stream);
    if (st != Status::kSuccess)
      T4SPARSE_TRT_FAIL("index::build failed: %s (n=%d kv=%d)", to_string(st), n, kv);

    // out_coords is the input for a submanifold layer, and num_act_out is n.
    if (cudaMemcpyAsync(outputs[0], inputs[0], std::size_t(n) * 4 * sizeof(std::int32_t),
                        cudaMemcpyDeviceToDevice, stream) != cudaSuccess)
      T4SPARSE_TRT_FAIL("out_coords copy failed");
    num_act_out_ = n;
    if (cudaMemcpyAsync(outputs[4], &num_act_out_, sizeof(num_act_out_),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess)
      T4SPARSE_TRT_FAIL("num_act_out copy failed");
    return 0;
  }

 private:
  // The tile mask occupies the spare row past the kv rulebook rows.
  std::uint32_t* tile_mask_of(void* pairs, std::int32_t kv, std::int32_t n) const {
    auto* base = static_cast<std::int32_t*>(pairs);
    return reinterpret_cast<std::uint32_t*>(base + std::size_t(kv) * padded_rows(n));
  }

  /// Everything the runtime object needs: TensorRT rebuilds the executing
  /// plugin from these fields only.
  void build_fields() {
    fields_.clear();
    const auto ints = [this](const char* name, std::vector<std::int32_t>& v) {
      fields_.emplace_back(PluginField{name, v.data(), PluginFieldType::kINT32,
                                       static_cast<std::int32_t>(v.size())});
    };
    ints("ksize", attrs_.ksize);
    ints("stride", attrs_.stride);
    ints("padding", attrs_.padding);
    ints("dilation", attrs_.dilation);
    ints("spatial_shape", attrs_.spatial_shape);
    fields_.emplace_back(PluginField{"subm", &attrs_.subm, PluginFieldType::kINT32, 1});
    fields_.emplace_back(
        PluginField{"batch_size", &attrs_.batch_size, PluginFieldType::kINT32, 1});
    fc_.nbFields = static_cast<std::int32_t>(fields_.size());
    fc_.fields = fields_.data();
  }

  Attrs attrs_;
  // A member, so the source of the async host-to-device copy outlives the launch.
  std::int32_t num_act_out_{0};
  std::vector<PluginField> fields_;
  PluginFieldCollection fc_{};
  bool build_phase_{false};
};

// --- conv plugin -------------------------------------------------------------
//
// in : 0 features [N, C_in]                1 filters [C_out,k,k,k,C_in] (KRSC)
//      2 pairs    [KV, N + kMaskRows]        3 point_mask [N, 1]
//      4 mask_argsort [N]
// out: 0 features [N, C_out]
class ConvPlugin : public IPluginV3,
                   public IPluginV3OneCore,
                   public IPluginV3OneBuild,
                   public IPluginV3OneRuntime {
 public:
  explicit ConvPlugin(Attrs a, TensorRTPhase phase = TensorRTPhase::kRUNTIME)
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
    auto* p = new ConvPlugin(
        attrs_, build_phase_ ? TensorRTPhase::kBUILD : TensorRTPhase::kRUNTIME);
    p->c_in_ = c_in_;
    p->c_out_ = c_out_;
    p->dtype_ = dtype_;
    p->kernel_id_ = kernel_id_;
    return p;
  }

  const char* getPluginName() const noexcept override { return kConvPluginName; }
  const char* getPluginVersion() const noexcept override { return kPluginVersion; }
  const char* getPluginNamespace() const noexcept override { return kPluginNamespace; }

  std::int32_t getNbOutputs() const noexcept override { return 1; }

  /// Shapes are concrete here, so the kernel is chosen once at engine build and
  /// serialised into the engine.
  std::int32_t configurePlugin(const DynamicPluginTensorDesc* in, std::int32_t nb_in,
                              const DynamicPluginTensorDesc*, std::int32_t) noexcept override {
    if (nb_in != 5) T4SPARSE_TRT_FAIL("configurePlugin: %d inputs, expected 5", nb_in);
    const auto& flt = in[1].desc.dims;
    if (flt.nbDims != 5) T4SPARSE_TRT_FAIL("filters must be 5-D KRSC, got %d dims", flt.nbDims);
    c_out_ = static_cast<std::int32_t>(flt.d[0]);
    c_in_ = static_cast<std::int32_t>(flt.d[4]);
    dtype_ = in[0].desc.type;
    // The epilogue fuses ReLU and LeakyReLU. Anything else must fail here, at
    // build, rather than run without its activation.
    if (attrs_.act_type != 0 && attrs_.act_type != 1 && attrs_.act_type != 3)
      T4SPARSE_TRT_FAIL("act_type %d (spconv code) is not implemented; 0, 1 (ReLU) and "
                        "3 (LeakyReLU) are", attrs_.act_type);
    if (attrs_.output_scale != 1.0f)
      T4SPARSE_TRT_FAIL("only output_scale 1 is supported (is: %g)", attrs_.output_scale);

    ConvSpec spec = attrs_.to_spec();
    spec.c_in = c_in_;
    spec.c_out = c_out_;
    kernel_id_ = tune::heuristic(spec, element_type(), kMaskRows, device_sm());
    if (kernel_id_ < 0)
      T4SPARSE_TRT_FAIL("no compiled kernel for c_in=%d c_out=%d", c_in_, c_out_);
    return 0;
  }

  std::int32_t getOutputDataTypes(nvinfer1::DataType* out, std::int32_t,
                                  const nvinfer1::DataType* in,
                                  std::int32_t) const noexcept override {
    out[0] = in[0];
    return 0;
  }

  std::int32_t getOutputShapes(const DimsExprs* inputs, std::int32_t nb_inputs,
                               const DimsExprs*, std::int32_t, DimsExprs* out,
                               std::int32_t, IExprBuilder&) noexcept override {
    if (nb_inputs != 5) return -1;
    out[0].nbDims = 2;
    out[0].d[0] = inputs[4].d[0];  // one row per active output point
    out[0].d[1] = inputs[1].d[0];  // c_out
    return 0;
  }

  bool supportsFormatCombination(std::int32_t pos, const DynamicPluginTensorDesc* io,
                                 std::int32_t nb_inputs, std::int32_t) noexcept override {
    if (io[pos].desc.format != TensorFormat::kLINEAR) return false;
    // Indices are int32. The other tensors share one element type, offered only
    // when the compiled kernel table can run it, so a missing kernel fails the build.
    if (pos == 2 || pos == 3 || pos == 4)
      return io[pos].desc.type == nvinfer1::DataType::kINT32;
    if (pos != 0) return io[pos].desc.type == io[0].desc.type;
    const nvinfer1::DataType t = io[0].desc.type;
    if (t != nvinfer1::DataType::kHALF && t != nvinfer1::DataType::kBF16) return false;
    return have_kernel_for(t, nb_inputs > 1 ? &io[1].desc.dims : nullptr);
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
  IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
  const PluginFieldCollection* getFieldsToSerialize() noexcept override { return &fc_; }

  std::int32_t enqueue(const PluginTensorDesc* in_desc, const PluginTensorDesc* out_desc,
                       const void* const* inputs, void* const* outputs, void* workspace,
                       cudaStream_t stream) noexcept override {
    const std::int32_t n = static_cast<std::int32_t>(out_desc[0].dims.d[0]);
    if (n <= 0) return 0;

    // Derive the shapes here rather than trusting configurePlugin: TensorRT
    // rebuilds the executing plugin from serialised fields, so anything only a
    // build-phase object learned is gone by now. The descriptors carry it all.
    const std::int32_t c_out = static_cast<std::int32_t>(in_desc[1].dims.d[0]);
    const std::int32_t c_in = static_cast<std::int32_t>(in_desc[1].dims.d[4]);
    const t4sparse::DataType dt = to_element(in_desc[0].type);
    // The rulebook tensor is [kv + 1, padded_m]: one row per filter tap and the
    // tile-mask row.
    const std::int32_t kv = static_cast<std::int32_t>(in_desc[2].dims.d[0]) - 1;
    const std::int32_t taps = static_cast<std::int32_t>(
        in_desc[1].dims.d[1] * in_desc[1].dims.d[2] * in_desc[1].dims.d[3]);
    const std::int32_t pair_cols = static_cast<std::int32_t>(in_desc[2].dims.d[1]);
    if (kv != taps || pair_cols != padded_rows(n))
      T4SPARSE_TRT_FAIL("rulebook tensor is [%d, %d]; expected [%d, %d]", kv + 1, pair_cols,
                        taps + 1, padded_rows(n));

    // TensorRT times a plugin by calling enqueue during the build, against
    // buffers it allocated and never filled. For this plugin those buffers are
    // indices, so running on them would gather from wild addresses: a
    // build-phase instance does nothing.
    if (build_phase_) return 0;

    ConvSpec spec = attrs_.to_spec();
    spec.c_in = c_in;
    spec.c_out = c_out;

    Rulebook rb;
    rb.pairs_kernel = {const_cast<std::int32_t*>(
                           static_cast<const std::int32_t*>(inputs[2])),
                       static_cast<std::size_t>(kv) * padded_rows(n)};
    rb.mask_argsort = {const_cast<std::int32_t*>(
                           static_cast<const std::int32_t*>(inputs[4])),
                       static_cast<std::size_t>(n)};
    // The mainloop predicates absent taps off per row, so it needs the
    // per-point tap bits, not just the tile-level reduction.
    rb.point_mask = {reinterpret_cast<std::uint32_t*>(const_cast<std::int32_t*>(
                         static_cast<const std::int32_t*>(inputs[3]))),
                     static_cast<std::size_t>(n)};
    rb.tile_mask = {reinterpret_cast<std::uint32_t*>(
                        const_cast<std::int32_t*>(
                            static_cast<const std::int32_t*>(inputs[2])) +
                        std::size_t(kv) * padded_rows(n)),
                    static_cast<std::size_t>(padded_rows(n) / kMaskRows)};
    rb.num_in = static_cast<std::int32_t>(in_desc[0].dims.d[0]);
    rb.num_out = n;
    rb.kernel_volume = kv;
    rb.tile_m = kMaskRows;
    rb.num_tiles = padded_rows(n) / kMaskRows;
    rb.padded_m = padded_rows(n);

    conv::Args args;
    args.spec = spec;
    args.features = inputs[0];
    args.weights = inputs[1];
    args.out = outputs[0];
    args.dtype = dt;
    args.act = static_cast<conv::Activation>(attrs_.act_type);
    args.act_alpha = attrs_.act_alpha;
    // The kernel chosen at engine build, or the shape heuristic's when the
    // engine carries none.
    args.kernel_id = kernel_id_ >= 0 ? kernel_id_
                                     : tune::heuristic(spec, dt, kMaskRows, device_sm());

    // One line per node on the first call, so an engine's kernel choices can be
    // read off a run rather than inferred.
    if (!choice_reported_ && std::getenv("T4SPARSE_KERNELS") != nullptr) {
      const auto table = registry::kernels();
      const std::int32_t id = args.kernel_id;
      std::fprintf(stderr, "[t4sparse] %-40s c_in=%-4d c_out=%-4d n=%-7d %s\n",
                   attrs_.node_name.empty() ? "unnamed" : attrs_.node_name.c_str(),
                   c_in, c_out, n,
                   id >= 0 && static_cast<std::size_t>(id) < table.size
                       ? table.data[id].name
                       : "none");
      choice_reported_ = true;
    }

    const Status st = conv::implicit_gemm(args, rb, conv_ws(workspace), stream);
    if (st != Status::kSuccess)
      T4SPARSE_TRT_FAIL("conv::implicit_gemm failed: %s (c_in=%d c_out=%d kernel=%d)",
                        to_string(st), c_in, c_out, args.kernel_id);
    return 0;
  }

 private:
  static t4sparse::DataType to_element(nvinfer1::DataType t) {
    switch (t) {
      case nvinfer1::DataType::kHALF: return t4sparse::DataType::kF16;
      case nvinfer1::DataType::kBF16: return t4sparse::DataType::kBF16;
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
    fields_.emplace_back(PluginField{"is_subm", &attrs_.subm, PluginFieldType::kINT32, 1});
    fields_.emplace_back(
        PluginField{"output_scale", &attrs_.output_scale, PluginFieldType::kFLOAT32, 1});
    fields_.emplace_back(
        PluginField{"act_type", &attrs_.act_type, PluginFieldType::kINT32, 1});
    fields_.push_back(
        PluginField{"act_alpha", &attrs_.act_alpha, PluginFieldType::kFLOAT32, 1});
    fields_.emplace_back(
        PluginField{"kernel_id", &kernel_id_, PluginFieldType::kINT32, 1});
    fc_.nbFields = static_cast<std::int32_t>(fields_.size());
    fc_.fields = fields_.data();
  }

  Attrs attrs_;
  std::int32_t c_in_{0}, c_out_{0};
  nvinfer1::DataType dtype_{nvinfer1::DataType::kHALF};
  std::int32_t kernel_id_{-1};
  /// True for the instance TensorRT builds with, false for the one it runs.
  bool build_phase_{false};
  bool choice_reported_{false};
  std::vector<PluginField> fields_;
  PluginFieldCollection fc_{};
};

// --- creators ----------------------------------------------------------------
template <class Plugin>
class Creator : public IPluginCreatorV3One {
 public:
  Creator(const char* name, std::vector<const char*> attr_names)
      : name_(name), attr_names_(std::move(attr_names)) {
    for (const char* a : attr_names_)
      fields_.emplace_back(PluginField{a, nullptr, PluginFieldType::kINT32, 1});
    fc_.nbFields = static_cast<std::int32_t>(fields_.size());
    fc_.fields = fields_.data();
  }

  IPluginV3* createPlugin(const AsciiChar* name, const PluginFieldCollection* fc,
                          TensorRTPhase phase) noexcept override {
    Attrs a;
    if (name != nullptr) a.node_name = name;
    read_attrs(fc, a);
    a.trace(name_);
    return new Plugin(std::move(a), phase);
  }
  const PluginFieldCollection* getFieldNames() noexcept override { return &fc_; }
  const AsciiChar* getPluginName() const noexcept override { return name_; }
  const AsciiChar* getPluginVersion() const noexcept override { return kPluginVersion; }
  const AsciiChar* getPluginNamespace() const noexcept override { return kPluginNamespace; }

 private:
  const char* name_;
  std::vector<const char*> attr_names_;
  std::vector<PluginField> fields_;
  PluginFieldCollection fc_{};
};

}  // namespace

namespace {

/// One instance each, shared by register_plugins() and creators(). The declared
/// attribute names are the spconv ONNX nodes'; TensorRT warns about any it cannot
/// find on a node.
Creator<RulebookPlugin>& rulebook_creator_instance() {
  static Creator<RulebookPlugin> c{
      kRulebookPluginName,
      {"algo", "batch_size", "dilation", "is_train", "ksize", "out_padding",
       "padding", "spatial_shape", "stride", "subm", "transpose"}};
  return c;
}

Creator<ConvPlugin>& conv_creator_instance() {
  static Creator<ConvPlugin> c{
      kConvPluginName,
      // The ONNX parser only forwards attributes the creator declares.
      {"is_subm", "is_train", "act_type", "act_alpha", "act_beta", "output_scale",
       "output_add_scale"}};
  return c;
}

}  // namespace

std::vector<IPluginCreatorV3One*> subm_creators() noexcept;  // src/trt/subm_plugins.cpp

std::vector<IPluginCreatorV3One*> creators() noexcept {
  std::vector<IPluginCreatorV3One*> v{&rulebook_creator_instance(), &conv_creator_instance()};
  for (IPluginCreatorV3One* c : subm_creators()) v.push_back(c);
  return v;
}

bool register_plugins(ILogger* logger) noexcept {
  static std::once_flag once;
  static bool ok = false;
  set_logger(logger);
  std::call_once(once, [] {
    auto* registry = getPluginRegistry();
    if (registry == nullptr) return;
    ok = true;
    for (IPluginCreatorV3One* c : creators()) {
      if (registry->registerCreator(*c, kPluginNamespace)) continue;
      ok = false;
      log_message(ILogger::Severity::kERROR, "could not register %s: already registered",
                  c->getPluginName());
    }
  });
  return ok;
}

}  // namespace t4sparse::trt
