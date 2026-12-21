// SPDX-License-Identifier: Apache-2.0
//
// The tests of test_trt_plugin.cpp, run against SubMRulebook and SubMConv.
#include <NvInfer.h>
#include <NvInferRuntime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "cuda_helpers.hpp"
#include "golden.hpp"
#include "paths.hpp"
#include "t4sparse/conv.hpp"
#include "t4sparse/index.hpp"
#include "t4sparse/trt/plugins.hpp"

namespace {

using namespace nvinfer1;

class SilentLogger : public ILogger {
 public:
  std::string last_error;

 private:
  void log(Severity s, const char* msg) noexcept override {
    if (s != Severity::kERROR && s != Severity::kINTERNAL_ERROR) return;
    std::fprintf(stderr, "[trt] %s\n", msg);
    last_error = msg;
  }
};
SilentLogger g_logger;

IPluginCreatorInterface* find_creator(const char* name) {
  return getPluginRegistry()->getCreator(name, t4sparse::trt::kPluginVersion,
                                         t4sparse::trt::kPluginNamespace);
}

Dims dims2(std::int64_t a, std::int64_t b) {
  Dims d{};
  d.nbDims = 2;
  d.d[0] = a;
  d.d[1] = b;
  return d;
}
Dims dims1(std::int64_t a) {
  Dims d{};
  d.nbDims = 1;
  d.d[0] = a;
  return d;
}

DynamicPluginTensorDesc dyn(Dims d, DataType t);

PluginTensorDesc desc(Dims d, DataType t) {
  PluginTensorDesc p{};
  p.dims = d;
  p.type = t;
  p.format = TensorFormat::kLINEAR;
  p.scale = 1.f;
  return p;
}

DynamicPluginTensorDesc dyn(Dims d, DataType t) {
  DynamicPluginTensorDesc p{};
  p.desc = desc(d, t);
  p.min = p.opt = p.max = d;
  return p;
}

/// A SubMConv plugin with the given activation and extra attributes.
IPluginV3* conv_plugin(const char* activation, std::vector<PluginField> extra = {},
                       TensorRTPhase phase = TensorRTPhase::kBUILD) {
  std::vector<PluginField> f{
      {"activation", activation, PluginFieldType::kCHAR,
       static_cast<std::int32_t>(std::strlen(activation))}};
  f.insert(f.end(), extra.begin(), extra.end());
  PluginFieldCollection fc{static_cast<std::int32_t>(f.size()), f.data()};
  return static_cast<IPluginCreatorV3One*>(find_creator(t4sparse::trt::kSubMConvName))
      ->createPlugin("n", &fc, phase);
}

/// For getOutputShapes calls that are refused before building any expression.
struct NoExprs : IExprBuilder {
  NoExprs() { mImpl = nullptr; }
};

}  // namespace

class SubMPlugins : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    ASSERT_TRUE(t4sparse::trt::register_plugins(&g_logger))
        << "plugin registration was rejected";
  }
};

TEST_F(SubMPlugins, BothNodesAreRegisteredAtTheParserDefaults) {
  for (const char* name : {t4sparse::trt::kSubMRulebookName,
                           t4sparse::trt::kSubMConvName}) {
    auto* c = find_creator(name);
    ASSERT_NE(c, nullptr) << "no creator registered for '" << name << "'";
    auto* v3 = static_cast<IPluginCreatorV3One*>(c);
    EXPECT_STREQ(v3->getPluginName(), name);
    EXPECT_STREQ(v3->getPluginVersion(), "1");
    EXPECT_STREQ(v3->getPluginNamespace(), "");
  }
}

TEST_F(SubMPlugins, RulebookNodeDeclaresTwoAttributesAndKeepsThem) {
  auto* creator = static_cast<IPluginCreatorV3One*>(
      find_creator(t4sparse::trt::kSubMRulebookName));
  ASSERT_NE(creator, nullptr);
  const PluginFieldCollection* declared = creator->getFieldNames();
  ASSERT_NE(declared, nullptr);
  std::vector<std::string> names;
  for (std::int32_t i = 0; i < declared->nbFields; ++i)
    names.emplace_back(declared->fields[i].name);
  std::sort(names.begin(), names.end());
  EXPECT_EQ(names, (std::vector<std::string>{"kernel_size", "spatial_shape"}));

  const std::int32_t ksize[3] = {3, 3, 1};
  const std::int32_t spatial[3] = {512, 512, 16};
  std::vector<PluginField> f{{"kernel_size", ksize, PluginFieldType::kINT32, 3},
                             {"spatial_shape", spatial, PluginFieldType::kINT32, 3}};
  PluginFieldCollection fc{static_cast<std::int32_t>(f.size()), f.data()};
  IPluginV3* p = creator->createPlugin("n", &fc, TensorRTPhase::kBUILD);
  ASSERT_NE(p, nullptr);
  auto* build = static_cast<IPluginV3OneBuild*>(
      p->getCapabilityInterface(PluginCapabilityType::kBUILD));
  auto* rt = static_cast<IPluginV3OneRuntime*>(
      p->getCapabilityInterface(PluginCapabilityType::kRUNTIME));
  ASSERT_NE(build, nullptr);
  ASSERT_NE(rt, nullptr);

  const PluginFieldCollection* out = rt->getFieldsToSerialize();
  ASSERT_NE(out, nullptr);
  std::map<std::string, const PluginField*> got;
  for (std::int32_t i = 0; i < out->nbFields; ++i) got[out->fields[i].name] = &out->fields[i];
  ASSERT_NE(got["kernel_size"], nullptr);
  ASSERT_NE(got["spatial_shape"], nullptr);
  EXPECT_EQ(got["kernel_size"]->length, 3);
  EXPECT_EQ(static_cast<const std::int32_t*>(got["spatial_shape"]->data)[2], 16);

  EXPECT_EQ(build->getNbOutputs(), 4);
  DataType types[4]{};
  const DataType in = DataType::kINT32;
  ASSERT_EQ(build->getOutputDataTypes(types, 4, &in, 1), 0);
  for (DataType t : types) EXPECT_EQ(t, DataType::kINT32);

  std::vector<DynamicPluginTensorDesc> io{dyn(dims2(4096, 4), DataType::kINT32),
                                          dyn(Dims{4, {3, 3, 1, 4096}}, DataType::kINT32),
                                          dyn(dims2(4096, 1), DataType::kINT32),
                                          dyn(dims1(4096), DataType::kINT32),
                                          dyn(dims1(128), DataType::kINT32)};
  EXPECT_EQ(build->configurePlugin(io.data(), 1, io.data() + 1, 4), 0);
  delete p;

  // An even kernel has no centre tap; a kernel volume over 32 has no mask bit.
  const std::int32_t even[3] = {3, 2, 3}, large[3] = {5, 5, 3}, flat[3] = {512, 0, 16};
  const std::vector<std::pair<std::vector<PluginField>, const char*>> cases{
      {{{"kernel_size", even, PluginFieldType::kINT32, 3},
        {"spatial_shape", spatial, PluginFieldType::kINT32, 3}},
       "SubMRulebook n: kernel_size 3x2x3; odd on every axis"},
      {{{"kernel_size", large, PluginFieldType::kINT32, 3},
        {"spatial_shape", spatial, PluginFieldType::kINT32, 3}},
       "kernel_size 5x5x3 has 75 taps; at most 32"},
      {{{"kernel_size", ksize, PluginFieldType::kINT32, 3},
        {"spatial_shape", flat, PluginFieldType::kINT32, 3}},
       "spatial_shape 512x0x16; positive on every axis"},
      {{{"spatial_shape", spatial, PluginFieldType::kINT32, 3}}, "kernel_size is missing"},
      {{{"kernel_size", ksize, PluginFieldType::kINT32, 3}}, "spatial_shape is missing"},
  };
  // TensorRT asks for the output shapes before configurePlugin, so both say why.
  NoExprs no_exprs;
  DimsExprs coords{};
  coords.nbDims = 2;
  DimsExprs shapes[4]{};
  for (const auto& [fields, message] : cases) {
    PluginFieldCollection gc{static_cast<std::int32_t>(fields.size()), fields.data()};
    IPluginV3* q = creator->createPlugin("n", &gc, TensorRTPhase::kBUILD);
    ASSERT_NE(q, nullptr);
    auto* qb = static_cast<IPluginV3OneBuild*>(
        q->getCapabilityInterface(PluginCapabilityType::kBUILD));
    g_logger.last_error.clear();
    EXPECT_NE(qb->getOutputShapes(&coords, 1, nullptr, 0, shapes, 4, no_exprs), 0) << message;
    EXPECT_NE(g_logger.last_error.find(message), std::string::npos) << g_logger.last_error;
    g_logger.last_error.clear();
    EXPECT_NE(qb->configurePlugin(io.data(), 1, io.data() + 1, 4), 0) << message;
    EXPECT_NE(g_logger.last_error.find(message), std::string::npos) << g_logger.last_error;
    delete q;
  }
}

TEST_F(SubMPlugins, ConvNodeDeclaresItsAttributesAndKeepsThem) {
  auto* creator =
      static_cast<IPluginCreatorV3One*>(find_creator(t4sparse::trt::kSubMConvName));
  ASSERT_NE(creator, nullptr);
  const PluginFieldCollection* declared = creator->getFieldNames();
  ASSERT_NE(declared, nullptr);
  std::vector<std::string> names;
  for (std::int32_t i = 0; i < declared->nbFields; ++i)
    names.emplace_back(declared->fields[i].name);
  std::sort(names.begin(), names.end());
  EXPECT_EQ(names, (std::vector<std::string>{"act_alpha", "activation", "input_scale",
                                             "output_scale", "weight_scale"}));

  const float alpha = 0.125f, in_scale = 0.02f;
  const std::vector<float> w_scale{0.01f, 0.03f};
  std::vector<PluginField> f{{"activation", "leaky_relu", PluginFieldType::kCHAR, 10},
                             {"act_alpha", &alpha, PluginFieldType::kFLOAT32, 1},
                             {"input_scale", &in_scale, PluginFieldType::kFLOAT32, 1},
                             {"weight_scale", w_scale.data(), PluginFieldType::kFLOAT32, 2}};
  PluginFieldCollection fc{static_cast<std::int32_t>(f.size()), f.data()};
  IPluginV3* built = creator->createPlugin("n", &fc, TensorRTPhase::kBUILD);
  ASSERT_NE(built, nullptr);
  const auto fields = [](IPluginV3* p) {
    std::map<std::string, const PluginField*> out;
    auto* rt = static_cast<IPluginV3OneRuntime*>(
        p->getCapabilityInterface(PluginCapabilityType::kRUNTIME));
    const PluginFieldCollection* fc = rt->getFieldsToSerialize();
    for (std::int32_t i = 0; fc != nullptr && i < fc->nbFields; ++i)
      out[fc->fields[i].name] = &fc->fields[i];
    return out;
  };
  const auto text = [](const PluginField* f) {
    return std::string(static_cast<const char*>(f->data), static_cast<std::size_t>(f->length));
  };
  auto got = fields(built);
  ASSERT_NE(got["activation"], nullptr);
  EXPECT_EQ(text(got["activation"]), "leaky_relu");
  EXPECT_FLOAT_EQ(*static_cast<const float*>(got["act_alpha"]->data), alpha);
  EXPECT_EQ(got.count("output_scale"), 0u) << "absent stays absent";

  // The runtime instance is rebuilt from exactly those fields.
  IPluginV3* runtime = creator->createPlugin(
      "n",
      static_cast<IPluginV3OneRuntime*>(
          built->getCapabilityInterface(PluginCapabilityType::kRUNTIME))
          ->getFieldsToSerialize(),
      TensorRTPhase::kRUNTIME);
  ASSERT_NE(runtime, nullptr);
  got = fields(runtime);
  EXPECT_EQ(text(got["activation"]), "leaky_relu");
  ASSERT_NE(got["input_scale"], nullptr);
  EXPECT_FLOAT_EQ(*static_cast<const float*>(got["input_scale"]->data), in_scale);
  ASSERT_NE(got["weight_scale"], nullptr);
  ASSERT_EQ(got["weight_scale"]->length, 2);
  EXPECT_FLOAT_EQ(static_cast<const float*>(got["weight_scale"]->data)[1], w_scale[1]);
  EXPECT_EQ(got.count("output_scale"), 0u);
  delete runtime;
  delete built;
}

// Every input has one element type: the features' for the weights and the
// output, int32 for the rulebook, float32 for the bias whatever the features.
TEST_F(SubMPlugins, ConvNodeTypesEachInput) {
  IPluginV3* p = conv_plugin("none");
  ASSERT_NE(p, nullptr);
  auto* build = static_cast<IPluginV3OneBuild*>(
      p->getCapabilityInterface(PluginCapabilityType::kBUILD));
  constexpr std::int32_t kN = 256, kC = 64;
  std::vector<DynamicPluginTensorDesc> io{
      dyn(dims2(kN, kC), DataType::kHALF),
      dyn(Dims{5, {kC, 3, 3, 3, kC}}, DataType::kHALF),
      dyn(Dims{4, {3, 3, 3, kN}}, DataType::kINT32),
      dyn(dims2(kN, 1), DataType::kINT32),
      dyn(dims1(kN), DataType::kINT32),
      dyn(dims1(kN / 32), DataType::kINT32),
      dyn(dims1(kC), DataType::kFLOAT),
      dyn(dims2(kN, kC), DataType::kHALF),
  };
  for (std::int32_t pos = 1; pos <= 7; ++pos)
    EXPECT_TRUE(build->supportsFormatCombination(pos, io.data(), 7, 1)) << pos;
  io[6] = dyn(dims1(kC), DataType::kHALF);
  EXPECT_FALSE(build->supportsFormatCombination(6, io.data(), 7, 1)) << "the bias is float32";
  io[5] = dyn(dims1(kN / 32), DataType::kINT64);
  EXPECT_FALSE(build->supportsFormatCombination(5, io.data(), 7, 1)) << "the rulebook is int32";
  io[1] = dyn(Dims{5, {kC, 3, 3, 3, kC}}, DataType::kBF16);
  EXPECT_FALSE(build->supportsFormatCombination(1, io.data(), 7, 1))
      << "the weights share the features' type";
  io[7] = dyn(dims2(kN, kC), DataType::kFLOAT);
  EXPECT_FALSE(build->supportsFormatCombination(7, io.data(), 7, 1))
      << "the output has the features' type";
  io[0] = dyn(dims2(kN, kC), DataType::kINT8);
  EXPECT_FALSE(build->supportsFormatCombination(0, io.data(), 7, 1))
      << "8-bit features without their scales";

  DataType out{};
  const DataType in[7] = {DataType::kBF16,  DataType::kBF16,  DataType::kINT32, DataType::kINT32,
                          DataType::kINT32, DataType::kINT32, DataType::kFLOAT};
  ASSERT_EQ(build->getOutputDataTypes(&out, 1, in, 7), 0);
  EXPECT_EQ(out, DataType::kBF16);
  const DataType half_bias[7] = {DataType::kHALF,  DataType::kHALF,  DataType::kINT32,
                                 DataType::kINT32, DataType::kINT32, DataType::kINT32,
                                 DataType::kHALF};
  g_logger.last_error.clear();
  EXPECT_NE(build->getOutputDataTypes(&out, 1, half_bias, 7), 0)
      << "a float16 bias is refused while the graph is built, in every mode";
  EXPECT_NE(g_logger.last_error.find("SubMConv n: bias is float16; want float32"),
            std::string::npos)
      << g_logger.last_error;
  g_logger.last_error.clear();
  EXPECT_NE(build->getOutputDataTypes(&out, 1, in, 6), 0);
  EXPECT_NE(g_logger.last_error.find("SubMConv n: 6 inputs; want 7"), std::string::npos)
      << g_logger.last_error;
  const DataType f32_graph[7] = {DataType::kFLOAT, DataType::kFLOAT, DataType::kINT32,
                                 DataType::kINT32, DataType::kINT32, DataType::kINT32,
                                 DataType::kFLOAT};
  EXPECT_EQ(build->getOutputDataTypes(&out, 1, f32_graph, 7), 0)
      << "a weakly typed build shows the graph's float32";
  delete p;
}

// A channel count no compiled tile geometry divides is refused at engine build,
// not at enqueue.
TEST_F(SubMPlugins, ConvPluginRefusesAnUncoveredChannelCount) {
  T4SPARSE_SKIP_WITHOUT_GPU();
  T4SPARSE_SKIP_WITHOUT_DTYPE(t4sparse::DataType::kF16);
  auto* creator =
      static_cast<IPluginCreatorV3One*>(find_creator(t4sparse::trt::kSubMConvName));
  ASSERT_NE(creator, nullptr);
  IPluginV3* p = creator->createPlugin("n", nullptr, TensorRTPhase::kBUILD);
  ASSERT_NE(p, nullptr);
  auto* build = static_cast<IPluginV3OneBuild*>(
      p->getCapabilityInterface(PluginCapabilityType::kBUILD));
  ASSERT_NE(build, nullptr);

  const auto io_for = [](std::int32_t c) {
    return std::vector<DynamicPluginTensorDesc>{
        dyn(dims2(256, c), DataType::kHALF),
        dyn(Dims{5, {c, 3, 3, 3, c}}, DataType::kHALF),
        dyn(Dims{4, {3, 3, 3, 256}}, DataType::kINT32),
        dyn(dims2(256, 1), DataType::kINT32),
        dyn(Dims{1, {256}}, DataType::kINT32),
        dyn(Dims{1, {8}}, DataType::kINT32),
        dyn(Dims{1, {c}}, DataType::kFLOAT),
        dyn(dims2(256, c), DataType::kHALF),
    };
  };

  // 64 divides both compiled fp16 tiles; 48 divides neither the N nor the K one.
  auto ok = io_for(64);
  EXPECT_TRUE(build->supportsFormatCombination(0, ok.data(), 7, 1));
  auto f32 = io_for(64);
  f32[0].desc.type = f32[1].desc.type = f32[7].desc.type = DataType::kFLOAT;
  EXPECT_FALSE(build->supportsFormatCombination(0, f32.data(), 7, 1))
      << "the contract takes float32, no kernel does";
  auto bad = io_for(48);
  EXPECT_FALSE(build->supportsFormatCombination(0, bad.data(), 7, 1))
      << "48 channels have no kernel; refusing at build time is the point";
  delete p;
}

// A build-phase instance does nothing: TensorRT times it against buffers it
// never filled, and the kernel was chosen in configurePlugin.
TEST_F(SubMPlugins, ConvPluginDoesNoWorkWhileBeingTimed) {
  T4SPARSE_SKIP_WITHOUT_GPU();
  auto* creator =
      static_cast<IPluginCreatorV3One*>(find_creator(t4sparse::trt::kSubMConvName));
  ASSERT_NE(creator, nullptr);
  IPluginV3* p = creator->createPlugin("n", nullptr, TensorRTPhase::kBUILD);
  ASSERT_NE(p, nullptr);
  auto* runtime = static_cast<IPluginV3OneRuntime*>(
      p->getCapabilityInterface(PluginCapabilityType::kRUNTIME));
  ASSERT_NE(runtime, nullptr);

  constexpr std::int32_t kN = 256, kC = 64;
  std::vector<PluginTensorDesc> in{
      desc(dims2(kN, kC), DataType::kHALF),
      desc(Dims{5, {kC, 3, 3, 3, kC}}, DataType::kHALF),
      desc(Dims{4, {3, 3, 3, kN}}, DataType::kINT32),
      desc(dims2(kN, 1), DataType::kINT32),
      desc(Dims{1, {kN}}, DataType::kINT32),
      desc(Dims{1, {kN / 32}}, DataType::kINT32),
      desc(Dims{1, {kC}}, DataType::kFLOAT),
  };
  std::vector<PluginTensorDesc> out{desc(dims2(kN, kC), DataType::kHALF)};

  test::Dev scratch(1 << 20);
  ASSERT_NE(scratch.get(), nullptr);
  ASSERT_EQ(cudaMemset(scratch.get(), 0, 1 << 20), cudaSuccess);
  const void* ins[7] = {scratch.get(), scratch.get(), scratch.get(), scratch.get(),
                        scratch.get(), scratch.get(), nullptr};
  void* outs[1] = {scratch.get()};

  EXPECT_EQ(runtime->enqueue(in.data(), out.data(), ins, outs, nullptr, nullptr), 0)
      << "a build-phase instance must not fail the engine build";
  delete p;
}

// A build-phase instance builds nothing: TensorRT times it against coordinates
// it never filled, and nothing reads the output during a build.
TEST_F(SubMPlugins, RulebookNodeDoesNoWorkWhileBeingTimed) {
  T4SPARSE_SKIP_WITHOUT_GPU();
  auto* creator = static_cast<IPluginCreatorV3One*>(
      find_creator(t4sparse::trt::kSubMRulebookName));
  ASSERT_NE(creator, nullptr);

  const std::int32_t ksize[3] = {3, 3, 3};
  const std::int32_t spatial[3] = {512, 512, 16};
  std::vector<PluginField> f{
      {"kernel_size", ksize, PluginFieldType::kINT32, 3},
      {"spatial_shape", spatial, PluginFieldType::kINT32, 3},
  };
  PluginFieldCollection fc{static_cast<std::int32_t>(f.size()), f.data()};
  IPluginV3* p = creator->createPlugin("n", &fc, TensorRTPhase::kBUILD);
  ASSERT_NE(p, nullptr);
  auto* runtime = static_cast<IPluginV3OneRuntime*>(
      p->getCapabilityInterface(PluginCapabilityType::kRUNTIME));
  ASSERT_NE(runtime, nullptr);

  constexpr std::int32_t kN = 4096;
  std::vector<PluginTensorDesc> in{desc(dims2(kN, 4), DataType::kINT32)};
  std::vector<PluginTensorDesc> out{
      desc(Dims{4, {3, 3, 3, kN}}, DataType::kINT32),
      desc(dims2(kN, 1), DataType::kINT32),
      desc(Dims{1, {kN}}, DataType::kINT32),
      desc(Dims{1, {kN / 32}}, DataType::kINT32),
  };

  // Deliberately not zeroed: this is what a build-phase buffer looks like.
  test::Dev scratch(1 << 22);
  ASSERT_NE(scratch.get(), nullptr);
  const void* ins[1] = {scratch.get()};
  void* outs[4] = {scratch.get(), scratch.get(), scratch.get(), scratch.get()};

  EXPECT_EQ(runtime->enqueue(in.data(), out.data(), ins, outs, scratch.get(), nullptr), 0);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess)
      << "a build-phase instance must leave the device unharmed";
  // And the capability query must still work.
  EXPECT_GT(t4sparse::registry::kernels().size, 0u);
  delete p;
}

// pairs is [k0, k1, k2, padded_m], the filter's kernel; enqueue refuses any
// other shape rather than gathering from it.
//
// kRUNTIME on purpose: a build-phase instance runs against buffers TensorRT
// never filled and does not look at them.
TEST_F(SubMPlugins, ConvPluginRefusesARulebookOfAnotherShape) {
  T4SPARSE_SKIP_WITHOUT_GPU();
  T4SPARSE_SKIP_WITHOUT_DTYPE(t4sparse::DataType::kF16);
  auto* creator =
      static_cast<IPluginCreatorV3One*>(find_creator(t4sparse::trt::kSubMConvName));
  ASSERT_NE(creator, nullptr);
  IPluginV3* p = creator->createPlugin("n", nullptr, TensorRTPhase::kRUNTIME);
  ASSERT_NE(p, nullptr);
  auto* runtime = static_cast<IPluginV3OneRuntime*>(
      p->getCapabilityInterface(PluginCapabilityType::kRUNTIME));
  auto* build = static_cast<IPluginV3OneBuild*>(
      p->getCapabilityInterface(PluginCapabilityType::kBUILD));
  ASSERT_NE(runtime, nullptr);
  ASSERT_NE(build, nullptr);

  constexpr std::int32_t kN = 200, kC = 64, kPadded = 256;

  // TensorRT calls configurePlugin before any enqueue; that is where channel
  // counts are learned and the kernel is chosen.
  std::vector<DynamicPluginTensorDesc> cfg_in{
      dyn(dims2(kN, kC), DataType::kHALF),
      dyn(Dims{5, {kC, 3, 3, 3, kC}}, DataType::kHALF),
      dyn(Dims{4, {3, 3, 3, kPadded}}, DataType::kINT32),
      dyn(dims2(kN, 1), DataType::kINT32),
      dyn(Dims{1, {kN}}, DataType::kINT32),
      dyn(Dims{1, {kPadded / 32}}, DataType::kINT32),
      dyn(Dims{1, {kC}}, DataType::kFLOAT),
  };
  std::vector<DynamicPluginTensorDesc> cfg_out{dyn(dims2(kN, kC), DataType::kHALF)};
  ASSERT_EQ(build->configurePlugin(cfg_in.data(), 7, cfg_out.data(), 1), 0);
  std::vector<PluginTensorDesc> in{
      desc(dims2(kN, kC), DataType::kHALF),
      desc(Dims{5, {kC, 3, 3, 3, kC}}, DataType::kHALF),
      desc(Dims{4, {3, 3, 3, kN}}, DataType::kINT32),  // kN columns, not padded to kPadded
      desc(dims2(kN, 1), DataType::kINT32),
      desc(Dims{1, {kN}}, DataType::kINT32),
      desc(Dims{1, {kPadded / 32}}, DataType::kINT32),
      desc(Dims{1, {kC}}, DataType::kFLOAT),
  };
  std::vector<PluginTensorDesc> out{desc(dims2(kN, kC), DataType::kHALF)};

  test::Dev scratch(1 << 20);
  ASSERT_NE(scratch.get(), nullptr);
  // Zeroed: index 0 is a valid gather row and a zero tile mask makes the kernel
  // skip, so the accept path exercises the guard without reading garbage.
  ASSERT_EQ(cudaMemset(scratch.get(), 0, 1 << 20), cudaSuccess);
  const void* ins[7] = {scratch.get(), scratch.get(), scratch.get(), scratch.get(),
                        scratch.get(), scratch.get(), nullptr};
  void* outs[1] = {scratch.get()};
  test::Dev ws(t4sparse::conv::workspace_size());  // what getWorkspaceSize asks for

  EXPECT_NE(runtime->enqueue(in.data(), out.data(), ins, outs, ws.get(), nullptr), 0)
      << "an unpadded rulebook must be refused, not silently consumed";

  in[2] = desc(Dims{4, {3, 9, 1, kPadded}}, DataType::kINT32);  // 27 taps, another kernel
  EXPECT_NE(runtime->enqueue(in.data(), out.data(), ins, outs, ws.get(), nullptr), 0)
      << "a rulebook for another kernel shape must be refused, whatever its tap count";

  in[2] = desc(Dims{4, {3, 3, 3, kPadded}}, DataType::kINT32);
  EXPECT_EQ(runtime->enqueue(in.data(), out.data(), ins, outs, ws.get(), nullptr), 0)
      << "a correctly padded rulebook must be accepted";
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  delete p;
}

// What configurePlugin refuses, on any machine: these checks come before the
// kernel table is asked anything. The table itself, row by row, is
// test_subm_contract.cpp.
TEST_F(SubMPlugins, ConvNodeRefusesAtBuild) {
  constexpr std::int32_t kN = 256, kC = 64;
  const auto io_ok = [] {
    return std::vector<DynamicPluginTensorDesc>{
        dyn(dims2(kN, kC), DataType::kHALF),
        dyn(Dims{5, {kC, 3, 3, 3, kC}}, DataType::kHALF),
        dyn(Dims{4, {3, 3, 3, kN}}, DataType::kINT32),
        dyn(dims2(kN, 1), DataType::kINT32),
        dyn(dims1(kN), DataType::kINT32),
        dyn(dims1(kN / 32), DataType::kINT32),
        dyn(dims1(kC), DataType::kFLOAT),
    };
  };
  std::vector<DynamicPluginTensorDesc> out{dyn(dims2(kN, kC), DataType::kHALF)};
  const auto configure = [&](const char* activation, std::vector<DynamicPluginTensorDesc> io,
                             std::int32_t nb_in) {
    IPluginV3* p = conv_plugin(activation);
    EXPECT_NE(p, nullptr);
    auto* build = static_cast<IPluginV3OneBuild*>(
        p->getCapabilityInterface(PluginCapabilityType::kBUILD));
    g_logger.last_error.clear();
    const std::int32_t rc = build->configurePlugin(io.data(), nb_in, out.data(), 1);
    delete p;
    return rc;
  };
  const auto refused = [&](const char* activation, std::vector<DynamicPluginTensorDesc> io,
                           std::int32_t nb_in, const char* message) {
    EXPECT_NE(configure(activation, std::move(io), nb_in), 0) << message;
    EXPECT_NE(g_logger.last_error.find(message), std::string::npos) << g_logger.last_error;
  };
  refused("none", io_ok(), 6, "SubMConv n: 6 inputs; want 7");
  refused("", io_ok(), 7, "activation \"\" is not none, relu or leaky_relu");
  refused("sigmoid", io_ok(), 7, "activation \"sigmoid\" is not none, relu or leaky_relu");
  auto io = io_ok();
  io[1] = dyn(Dims{5, {kC, 3, 3, 3, kC}}, DataType::kBF16);
  refused("none", io, 7, "weights are bfloat16, the features float16");
  io = io_ok();
  io[1] = dyn(Dims{5, {kC, 1, 3, 3, kC}}, DataType::kHALF);
  io[2] = dyn(Dims{4, {3, 3, 1, kN}}, DataType::kINT32);
  refused("none", io, 7,
          "pairs is [3, 3, 1, 256] for N=256; the weights' kernel wants [1, 3, 3, 256]");
  io = io_ok();
  io[5] = dyn(dims1(kN / 32 + 1), DataType::kINT32);
  refused("none", io, 7, "tile_mask is [9]; want [8] for N=256");
  io = io_ok();
  io[0] = dyn(dims2(kN, kC / 2), DataType::kHALF);
  refused("none", io, 7, "features have 32 channels, the weights 64");
  io = io_ok();
  io[6] = dyn(dims1(kC + 1), DataType::kFLOAT);
  refused("none", io, 7, "bias is [65]; want [64]");

  // TensorRT asks for the output shapes before configurePlugin, so they name it too.
  NoExprs no_exprs;
  DimsExprs in[7]{}, shape{};
  in[0].nbDims = 2;
  in[1].nbDims = 4;
  IPluginV3* p = conv_plugin("none");
  ASSERT_NE(p, nullptr);
  auto* build =
      static_cast<IPluginV3OneBuild*>(p->getCapabilityInterface(PluginCapabilityType::kBUILD));
  g_logger.last_error.clear();
  EXPECT_NE(build->getOutputShapes(in, 6, nullptr, 0, &shape, 1, no_exprs), 0);
  EXPECT_NE(g_logger.last_error.find("SubMConv n: 6 inputs; want 7"), std::string::npos)
      << g_logger.last_error;
  g_logger.last_error.clear();
  EXPECT_NE(build->getOutputShapes(in, 7, nullptr, 0, &shape, 1, no_exprs), 0);
  EXPECT_NE(g_logger.last_error.find("features of rank 2, weights of rank 4; want 2 and 5"),
            std::string::npos)
      << g_logger.last_error;
  delete p;
}

// A scale attribute is refused by name: a wrong field type, a missing partner,
// a value the epilogue cannot divide by.
TEST_F(SubMPlugins, ConvNodeRefusesItsScaleAttributes) {
  const DataType in[7] = {DataType::kINT8,  DataType::kINT8,  DataType::kINT32, DataType::kINT32,
                          DataType::kINT32, DataType::kINT32, DataType::kFLOAT};
  const float scale = 0.02f, zero = 0.f;
  const double wide = 0.02;
  const std::vector<float> w(64, 0.01f);
  const PluginField w_field{"weight_scale", w.data(), PluginFieldType::kFLOAT32, 64};
  const auto refused = [&](std::vector<PluginField> extra, const char* message) {
    IPluginV3* p = conv_plugin("none", std::move(extra));
    ASSERT_NE(p, nullptr);
    DataType out{};
    g_logger.last_error.clear();
    EXPECT_NE(static_cast<IPluginV3OneBuild*>(
                  p->getCapabilityInterface(PluginCapabilityType::kBUILD))
                  ->getOutputDataTypes(&out, 1, in, 7),
              0)
        << message;
    EXPECT_NE(g_logger.last_error.find(message), std::string::npos) << g_logger.last_error;
    delete p;
  };
  refused({}, "SubMConv n: int8 features without scale attributes");
  // An empty list is not set: the ONNX parser passes `floats []` without data, a
  // hand-built field may carry a pointer.
  refused({{"input_scale", nullptr, PluginFieldType::kFLOAT32, 0},
           {"weight_scale", nullptr, PluginFieldType::kFLOAT32, 0},
           {"output_scale", nullptr, PluginFieldType::kFLOAT32, 0}},
          "SubMConv n: int8 features without scale attributes");
  refused({{"input_scale", &scale, PluginFieldType::kFLOAT32, 0},
           {"weight_scale", w.data(), PluginFieldType::kFLOAT32, 0},
           {"output_scale", &scale, PluginFieldType::kFLOAT32, 0}},
          "SubMConv n: int8 features without scale attributes");
  refused({{"input_scale", &scale, PluginFieldType::kFLOAT32, 1}},
          "input_scale without weight_scale");
  refused({{"input_scale", &wide, PluginFieldType::kFLOAT64, 1}, w_field},
          "input_scale is not one float32");
  refused({{"input_scale", &scale, PluginFieldType::kFLOAT32, 1},
           {"weight_scale", w.data(), PluginFieldType::kINT32, 64}},
          "weight_scale is not a float32 list");
  refused({{"input_scale", &scale, PluginFieldType::kFLOAT32, 1},
           w_field,
           {"output_scale", &zero, PluginFieldType::kFLOAT32, 1}},
          "output_scale is 0; want positive and finite");
}

// The 8-bit modes against the kernel table: int8 in finds a kernel that writes
// fp16; output_scale asks for an int8 output, and no compiled kernel writes
// one.
TEST_F(SubMPlugins, EightBitModesMeetTheKernelTable) {
  T4SPARSE_SKIP_WITHOUT_GPU();
  T4SPARSE_SKIP_WITHOUT_DTYPE(t4sparse::DataType::kS8);
  constexpr std::int32_t kN = 256, kC = 64;
  std::vector<DynamicPluginTensorDesc> io{
      dyn(dims2(kN, kC), DataType::kINT8),
      dyn(Dims{5, {kC, 3, 3, 3, kC}}, DataType::kINT8),
      dyn(Dims{4, {3, 3, 3, kN}}, DataType::kINT32),
      dyn(dims2(kN, 1), DataType::kINT32),
      dyn(dims1(kN), DataType::kINT32),
      dyn(dims1(kN / 32), DataType::kINT32),
      dyn(dims1(kC), DataType::kFLOAT),
  };
  std::vector<DynamicPluginTensorDesc> out16{dyn(dims2(kN, kC), DataType::kHALF)};
  std::vector<DynamicPluginTensorDesc> out8{dyn(dims2(kN, kC), DataType::kINT8)};
  const auto build_of = [](IPluginV3* p) {
    return static_cast<IPluginV3OneBuild*>(
        p->getCapabilityInterface(PluginCapabilityType::kBUILD));
  };
  const float scale = 0.02f;
  const std::vector<float> w(kC, 0.01f);
  std::vector<PluginField> in_only{{"input_scale", &scale, PluginFieldType::kFLOAT32, 1},
                                   {"weight_scale", w.data(), PluginFieldType::kFLOAT32, kC}};
  auto in_out = in_only;
  in_out.push_back({"output_scale", &scale, PluginFieldType::kFLOAT32, 1});

  IPluginV3* p = conv_plugin("relu", in_only);
  ASSERT_NE(p, nullptr);
  EXPECT_TRUE(build_of(p)->supportsFormatCombination(0, io.data(), 7, 1));
  EXPECT_EQ(build_of(p)->configurePlugin(io.data(), 7, out16.data(), 1), 0)
      << "int8 in, fp16 out: a compiled kernel";
  delete p;

  p = conv_plugin("relu", in_out);
  ASSERT_NE(p, nullptr);
  g_logger.last_error.clear();
  EXPECT_NE(build_of(p)->configurePlugin(io.data(), 7, out8.data(), 1), 0)
      << "int8 out: the contract accepts it, the kernel table has nothing that writes it";
  EXPECT_NE(g_logger.last_error.find("no compiled kernel writes int8"), std::string::npos)
      << g_logger.last_error;
  delete p;
}

// End to end through TensorRT: its shape inference carries the four rulebook
// tensors, the two nodes bind through them, and the engine's output is the
// library's. With `s8` the layer is 8-bit in: int8 features and weights, the
// scales as attributes, fp16 out.
void engine_matches_the_library(bool s8) {
  // Stage 2 of the encoder fixture: real geometry, a middling point count.
  golden::File coords_file(t4sparse_test::kRulebooks);
  const auto& coord = coords_file.at("enc2/coord");
  const std::int32_t n = static_cast<std::int32_t>(coord.shape[0]);
  constexpr std::int32_t kC = 128, kKv = 27;
  const std::int32_t spatial[3] = {512, 512, 16};
  std::vector<std::int32_t> batched(static_cast<std::size_t>(n) * 4);
  const auto* c = coord.as<std::int32_t>();
  for (std::int32_t i = 0; i < n; ++i) {
    batched[i * 4] = 0;
    for (int d = 0; d < 3; ++d) batched[i * 4 + 1 + d] = c[i * 3 + d];
  }

  const std::size_t feat_n = static_cast<std::size_t>(n) * kC;
  const std::size_t w_n = static_cast<std::size_t>(kC) * kKv * kC;
  std::vector<std::uint16_t> feat16(feat_n), w16(w_n);
  std::vector<float> bias(kC);
  std::uint32_t rng = 777u;
  const auto next = [&rng] {
    rng = rng * 1664525u + 1013904223u;
    return static_cast<float>(static_cast<double>(rng >> 8) / 16777216.0) * 2.0f - 1.0f;
  };
  for (auto& v : feat16) v = test::float_to_half(next());
  for (auto& v : w16) v = test::float_to_half(next() * 0.25f);
  for (auto& v : bias) v = next();
  std::vector<std::int8_t> feat8(s8 ? feat_n : 0), w8(s8 ? w_n : 0);
  for (auto& v : feat8) v = static_cast<std::int8_t>(std::lround(next() * 127.f));
  for (auto& v : w8) v = static_cast<std::int8_t>(std::lround(next() * 127.f));
  const float in_scale = 1.f / 127.f;
  std::vector<float> w_scale(kC);
  for (std::int32_t ch = 0; ch < kC; ++ch) w_scale[ch] = (0.25f + 0.25f * ch / kC) / 127.f;

  // --- the library, called directly ---
  t4sparse::ConvSpec spec;
  for (int d = 0; d < 3; ++d) spec.spatial_shape[d] = spatial[d];
  spec.c_in = spec.c_out = kC;
  const auto ext = t4sparse::index::extents(spec, n, t4sparse::kMaskRows);
  const std::size_t ws_bytes = t4sparse::index::workspace_size(spec, n);
  test::Dev d_coords = test::upload(batched), d_ws(ws_bytes);
  test::Dev d_mask(ext.point_mask * 4), d_argsort(ext.mask_argsort * 4),
      d_tile(ext.tile_mask * 4), d_pairs(ext.pairs_kernel * 4);
  t4sparse::Rulebook rb;
  rb.point_mask = {d_mask.as<std::uint32_t>(), ext.point_mask};
  rb.mask_argsort = {d_argsort.as<std::int32_t>(), ext.mask_argsort};
  rb.tile_mask = {d_tile.as<std::uint32_t>(), ext.tile_mask};
  rb.pairs_kernel = {d_pairs.as<std::int32_t>(), ext.pairs_kernel};
  ASSERT_EQ(t4sparse::index::build(spec, {d_coords.as<const std::int32_t>(), batched.size()},
                                   n, t4sparse::kMaskRows, rb,
                                   {static_cast<std::byte*>(d_ws.get()), ws_bytes}, nullptr),
            t4sparse::Status::kSuccess);
  test::Dev d_f = s8 ? test::upload(feat8) : test::upload(feat16);
  test::Dev d_w = s8 ? test::upload(w8) : test::upload(w16);
  test::Dev d_b = test::upload(bias), d_w_scale = test::upload(w_scale);
  test::Dev d_ref(feat_n * 2);
  t4sparse::conv::Args args;
  args.spec = spec;
  args.features = d_f.get();
  args.weights = d_w.get();
  args.bias = d_b.get();
  args.out = d_ref.get();
  args.dtype = s8 ? t4sparse::DataType::kS8 : t4sparse::DataType::kF16;
  if (s8) {
    args.scales.input = in_scale;
    args.scales.per_channel = d_w_scale.as<const float>();
  }
  args.act = t4sparse::conv::Activation::kLeakyReLU;
  args.act_alpha = 0.1f;
  ASSERT_EQ(t4sparse::conv::implicit_gemm(args, rb, conv_workspace(), nullptr),
            t4sparse::Status::kSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<std::uint16_t> ref(feat_n);
  ASSERT_EQ(cudaMemcpy(ref.data(), d_ref.get(), feat_n * 2, cudaMemcpyDeviceToHost),
            cudaSuccess);

  // --- the same layer as a TensorRT network: coords -> SubMRulebook -> SubMConv ---
  const auto flags =
      1U << static_cast<std::uint32_t>(NetworkDefinitionCreationFlag::kSTRONGLY_TYPED);
  std::unique_ptr<IBuilder> builder{createInferBuilder(g_logger)};
  std::unique_ptr<INetworkDefinition> network{builder->createNetworkV2(flags)};
  auto* in_coords = network->addInput("coords", DataType::kINT32, dims2(n, 4));
  auto* in_feat =
      network->addInput("features", s8 ? DataType::kINT8 : DataType::kHALF, dims2(n, kC));
  const Weights w_weights = s8 ? Weights{DataType::kINT8, w8.data(), static_cast<std::int64_t>(w_n)}
                               : Weights{DataType::kHALF, w16.data(), static_cast<std::int64_t>(w_n)};
  const Weights w_bias{DataType::kFLOAT, bias.data(), kC};
  auto* weights = network->addConstant(Dims{5, {kC, 3, 3, 3, kC}}, w_weights)->getOutput(0);
  auto* bias_t = network->addConstant(dims1(kC), w_bias)->getOutput(0);

  const std::int32_t ksize[3] = {3, 3, 3};
  std::vector<PluginField> rf{{"kernel_size", ksize, PluginFieldType::kINT32, 3},
                              {"spatial_shape", spatial, PluginFieldType::kINT32, 3}};
  PluginFieldCollection rfc{static_cast<std::int32_t>(rf.size()), rf.data()};
  IPluginV3* rulebook_plugin =
      static_cast<IPluginCreatorV3One*>(find_creator(t4sparse::trt::kSubMRulebookName))
          ->createPlugin("rulebook", &rfc, TensorRTPhase::kBUILD);
  ASSERT_NE(rulebook_plugin, nullptr);
  ITensor* rb_inputs[1] = {in_coords};
  auto* rulebook = network->addPluginV3(rb_inputs, 1, nullptr, 0, *rulebook_plugin);
  ASSERT_NE(rulebook, nullptr);

  const float alpha = 0.1f;
  std::vector<PluginField> cf{{"activation", "leaky_relu", PluginFieldType::kCHAR, 10},
                              {"act_alpha", &alpha, PluginFieldType::kFLOAT32, 1}};
  if (s8) {
    cf.push_back({"input_scale", &in_scale, PluginFieldType::kFLOAT32, 1});
    cf.push_back({"weight_scale", w_scale.data(), PluginFieldType::kFLOAT32, kC});
  }
  PluginFieldCollection cfc{static_cast<std::int32_t>(cf.size()), cf.data()};
  IPluginV3* conv_plugin =
      static_cast<IPluginCreatorV3One*>(find_creator(t4sparse::trt::kSubMConvName))
          ->createPlugin("conv", &cfc, TensorRTPhase::kBUILD);
  ASSERT_NE(conv_plugin, nullptr);
  ITensor* conv_inputs[7] = {in_feat,
                             weights,
                             rulebook->getOutput(0),
                             rulebook->getOutput(1),
                             rulebook->getOutput(2),
                             rulebook->getOutput(3),
                             bias_t};
  auto* conv = network->addPluginV3(conv_inputs, 7, nullptr, 0, *conv_plugin);
  ASSERT_NE(conv, nullptr);
  conv->getOutput(0)->setName("out");
  network->markOutput(*conv->getOutput(0));

  std::unique_ptr<IBuilderConfig> config{builder->createBuilderConfig()};
  std::unique_ptr<IHostMemory> plan{builder->buildSerializedNetwork(*network, *config)};
  ASSERT_NE(plan, nullptr) << "the engine must build";
  std::unique_ptr<IRuntime> runtime{createInferRuntime(g_logger)};
  std::unique_ptr<ICudaEngine> engine{
      runtime->deserializeCudaEngine(plan->data(), plan->size())};
  ASSERT_NE(engine, nullptr);
  std::unique_ptr<IExecutionContext> ctx{engine->createExecutionContext()};
  ASSERT_NE(ctx, nullptr);

  test::Dev d_out(feat_n * 2);
  ASSERT_TRUE(ctx->setTensorAddress("coords", d_coords.get()));
  ASSERT_TRUE(ctx->setTensorAddress("features", d_f.get()));
  ASSERT_TRUE(ctx->setTensorAddress("out", d_out.get()));
  ASSERT_TRUE(ctx->enqueueV3(nullptr));
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<std::uint16_t> got(feat_n);
  ASSERT_EQ(cudaMemcpy(got.data(), d_out.get(), feat_n * 2, cudaMemcpyDeviceToHost),
            cudaSuccess);

  double sum_sq = 0.0, ref_sq = 0.0;
  for (std::size_t i = 0; i < feat_n; ++i) {
    const double want = test::half_to_float(ref[i]), have = test::half_to_float(got[i]);
    sum_sq += (want - have) * (want - have);
    ref_sq += want * want;
  }
  ASSERT_GT(ref_sq, 0.0);
  // The engine may pick another candidate kernel than the direct call did;
  // they agree to fp16 output rounding.
  EXPECT_LT(std::sqrt(sum_sq / ref_sq), 2e-3) << "relative L2 against the library";
}

TEST_F(SubMPlugins, EngineMatchesTheLibrary) {
  T4SPARSE_SKIP_WITHOUT_GPU();
  engine_matches_the_library(false);
}

TEST_F(SubMPlugins, EightBitEngineMatchesTheLibrary) {
  T4SPARSE_SKIP_WITHOUT_GPU();
  T4SPARSE_SKIP_WITHOUT_DTYPE(t4sparse::DataType::kS8);
  engine_matches_the_library(true);
}
