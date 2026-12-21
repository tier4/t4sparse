// SPDX-License-Identifier: Apache-2.0
//
// The spconv-compatible plugins match autoware_tensorrt_plugins in node names,
// versions, output arity and data types, so graphs exported for it build.
#include <NvInferRuntime.h>
#include <gtest/gtest.h>

#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "cuda_helpers.hpp"
#include "t4sparse/conv.hpp"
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

}  // namespace

class TrtPlugins : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    ASSERT_TRUE(t4sparse::trt::register_plugins(&g_logger))
        << "plugin registration was rejected";
  }
};

TEST_F(TrtPlugins, BothCreatorsAreRegisteredUnderAutowaresNames) {
  for (const char* name : {t4sparse::trt::kRulebookPluginName,
                           t4sparse::trt::kConvPluginName}) {
    auto* c = find_creator(name);
    ASSERT_NE(c, nullptr) << "no creator registered for '" << name << "'";
    auto* v3 = static_cast<IPluginCreatorV3One*>(c);
    EXPECT_STREQ(v3->getPluginName(), name);
    EXPECT_STREQ(v3->getPluginVersion(), t4sparse::trt::kPluginVersion);
  }
}

TEST_F(TrtPlugins, RegistrationIsIdempotent) {
  EXPECT_TRUE(t4sparse::trt::register_plugins(&g_logger));
}

TEST_F(TrtPlugins, RulebookPluginReportsFiveInt32Outputs) {
  auto* creator = static_cast<IPluginCreatorV3One*>(
      find_creator(t4sparse::trt::kRulebookPluginName));
  ASSERT_NE(creator, nullptr);

  const std::int32_t subm = 1;
  std::vector<PluginField> f{{"subm", &subm, PluginFieldType::kINT32, 1}};
  PluginFieldCollection fc{static_cast<std::int32_t>(f.size()), f.data()};

  std::unique_ptr<IPluginV3> p{creator->createPlugin("n", &fc, TensorRTPhase::kBUILD)};
  ASSERT_NE(p, nullptr);
  auto* build = static_cast<IPluginV3OneBuild*>(
      p->getCapabilityInterface(PluginCapabilityType::kBUILD));
  ASSERT_NE(build, nullptr);
  EXPECT_EQ(build->getNbOutputs(), 5);

  DataType types[5]{};
  const DataType in = DataType::kINT32;
  ASSERT_EQ(build->getOutputDataTypes(types, 5, &in, 1), 0);
  for (DataType t : types) EXPECT_EQ(t, DataType::kINT32);
}

TEST_F(TrtPlugins, ConvPluginReportsOneOutputMatchingTheFeatureType) {
  auto* creator =
      static_cast<IPluginCreatorV3One*>(find_creator(t4sparse::trt::kConvPluginName));
  ASSERT_NE(creator, nullptr);
  std::unique_ptr<IPluginV3> p{creator->createPlugin("n", nullptr, TensorRTPhase::kBUILD)};
  ASSERT_NE(p, nullptr);
  auto* build = static_cast<IPluginV3OneBuild*>(
      p->getCapabilityInterface(PluginCapabilityType::kBUILD));
  ASSERT_NE(build, nullptr);
  EXPECT_EQ(build->getNbOutputs(), 1);

  DataType out{};
  const DataType in[5] = {DataType::kHALF, DataType::kHALF, DataType::kINT32,
                          DataType::kINT32, DataType::kINT32};
  ASSERT_EQ(build->getOutputDataTypes(&out, 1, in, 5), 0);
  EXPECT_EQ(out, DataType::kHALF);
}

// Five inputs of one 16-bit element type, and nothing else.
TEST_F(TrtPlugins, ConvPluginTakesFiveInputsOfOneSixteenBitType) {
  auto* creator =
      static_cast<IPluginCreatorV3One*>(find_creator(t4sparse::trt::kConvPluginName));
  ASSERT_NE(creator, nullptr);
  std::unique_ptr<IPluginV3> p{creator->createPlugin("n", nullptr, TensorRTPhase::kBUILD)};
  ASSERT_NE(p, nullptr);
  auto* build = static_cast<IPluginV3OneBuild*>(
      p->getCapabilityInterface(PluginCapabilityType::kBUILD));
  ASSERT_NE(build, nullptr);

  constexpr std::int32_t kN = 256, kC = 64;
  const auto io_for = [](DataType t) {
    return std::vector<DynamicPluginTensorDesc>{
        dyn(dims2(kN, kC), t),
        dyn(Dims{5, {kC, 3, 3, 3, kC}}, t),
        dyn(dims2(28, kN), DataType::kINT32),
        dyn(dims2(kN, 1), DataType::kINT32),
        dyn(Dims{1, {kN}}, DataType::kINT32),
        dyn(Dims{1, {kC}}, DataType::kFLOAT),  // a sixth input
        dyn(dims2(kN, kC), t),
    };
  };
  for (DataType t : {DataType::kINT8, DataType::kFP8, DataType::kFLOAT}) {
    auto io = io_for(t);
    EXPECT_FALSE(build->supportsFormatCombination(0, io.data(), 5, 1));
  }

  auto six = io_for(DataType::kHALF);
  std::vector<DynamicPluginTensorDesc> out{dyn(dims2(kN, kC), DataType::kHALF)};
  EXPECT_NE(build->configurePlugin(six.data(), 6, out.data(), 1), 0)
      << "a sixth input must be refused at build";
}

TEST_F(TrtPlugins, ConvPluginRefusesAnActTypeOrOutputScaleItCannotApply) {
  auto* creator =
      static_cast<IPluginCreatorV3One*>(find_creator(t4sparse::trt::kConvPluginName));
  ASSERT_NE(creator, nullptr);

  constexpr std::int32_t kN = 256, kC = 64;
  std::vector<DynamicPluginTensorDesc> io{
      dyn(dims2(kN, kC), DataType::kHALF),
      dyn(Dims{5, {kC, 3, 3, 3, kC}}, DataType::kHALF),
      dyn(dims2(28, kN), DataType::kINT32),
      dyn(dims2(kN, 1), DataType::kINT32),
      dyn(Dims{1, {kN}}, DataType::kINT32),
  };
  std::vector<DynamicPluginTensorDesc> out{dyn(dims2(kN, kC), DataType::kHALF)};

  const std::int32_t sigmoid = 2;
  const float two = 2.f;
  const std::vector<std::pair<PluginField, std::string>> cases{
      {{"act_type", &sigmoid, PluginFieldType::kINT32, 1}, "act_type 2"},
      {{"output_scale", &two, PluginFieldType::kFLOAT32, 1}, "output_scale 1"},
  };
  for (const auto& [field, message] : cases) {
    PluginFieldCollection fc{1, &field};
    std::unique_ptr<IPluginV3> p{creator->createPlugin("n", &fc, TensorRTPhase::kBUILD)};
    ASSERT_NE(p, nullptr);
    auto* build = static_cast<IPluginV3OneBuild*>(
        p->getCapabilityInterface(PluginCapabilityType::kBUILD));
    ASSERT_NE(build, nullptr);
    g_logger.last_error.clear();
    EXPECT_NE(build->configurePlugin(io.data(), 5, out.data(), 1), 0) << field.name;
    EXPECT_NE(g_logger.last_error.find(message), std::string::npos)
        << field.name << " must be refused before the kernel choice";
  }
}

// A channel count no compiled tile geometry divides is refused at engine build,
// not at enqueue.
TEST_F(TrtPlugins, ConvPluginRefusesAnUncoveredChannelCount) {
  T4SPARSE_SKIP_WITHOUT_GPU();
  T4SPARSE_SKIP_WITHOUT_DTYPE(t4sparse::DataType::kF16);
  auto* creator =
      static_cast<IPluginCreatorV3One*>(find_creator(t4sparse::trt::kConvPluginName));
  ASSERT_NE(creator, nullptr);
  std::unique_ptr<IPluginV3> p{creator->createPlugin("n", nullptr, TensorRTPhase::kBUILD)};
  ASSERT_NE(p, nullptr);
  auto* build = static_cast<IPluginV3OneBuild*>(
      p->getCapabilityInterface(PluginCapabilityType::kBUILD));
  ASSERT_NE(build, nullptr);

  const auto io_for = [](std::int32_t c) {
    return std::vector<DynamicPluginTensorDesc>{
        dyn(dims2(256, c), DataType::kHALF),
        dyn(Dims{5, {c, 3, 3, 3, c}}, DataType::kHALF),
        dyn(dims2(28, 256), DataType::kINT32),
        dyn(dims2(256, 1), DataType::kINT32),
        dyn(Dims{1, {256}}, DataType::kINT32),
        dyn(dims2(256, c), DataType::kHALF),
    };
  };

  // 64 divides both compiled fp16 tiles; 48 divides neither the N nor the K one.
  auto ok = io_for(64);
  EXPECT_TRUE(build->supportsFormatCombination(0, ok.data(), 5, 1));
  auto bad = io_for(48);
  EXPECT_FALSE(build->supportsFormatCombination(0, bad.data(), 5, 1))
      << "48 channels have no kernel; refusing at build time is the point";
}

// A build-phase instance does nothing: TensorRT times it against buffers it
// never filled, and the kernel was chosen in configurePlugin.
TEST_F(TrtPlugins, ConvPluginDoesNoWorkWhileBeingTimed) {
  T4SPARSE_SKIP_WITHOUT_GPU();
  auto* creator =
      static_cast<IPluginCreatorV3One*>(find_creator(t4sparse::trt::kConvPluginName));
  ASSERT_NE(creator, nullptr);
  std::unique_ptr<IPluginV3> p{creator->createPlugin("n", nullptr, TensorRTPhase::kBUILD)};
  ASSERT_NE(p, nullptr);
  auto* runtime = static_cast<IPluginV3OneRuntime*>(
      p->getCapabilityInterface(PluginCapabilityType::kRUNTIME));
  ASSERT_NE(runtime, nullptr);

  constexpr std::int32_t kN = 256, kC = 64, kKv = 27;
  std::vector<PluginTensorDesc> in{
      desc(dims2(kN, kC), DataType::kHALF),
      desc(Dims{5, {kC, 3, 3, 3, kC}}, DataType::kHALF),
      desc(dims2(kKv + 1, kN), DataType::kINT32),
      desc(dims2(kN, 1), DataType::kINT32),
      desc(Dims{1, {kN}}, DataType::kINT32),
      desc(Dims{0, {}}, DataType::kHALF),
  };
  std::vector<PluginTensorDesc> out{desc(dims2(kN, kC), DataType::kHALF)};

  test::Dev scratch(1 << 20);
  ASSERT_NE(scratch.get(), nullptr);
  ASSERT_EQ(cudaMemset(scratch.get(), 0, 1 << 20), cudaSuccess);
  const void* ins[6] = {scratch.get(), scratch.get(), scratch.get(),
                        scratch.get(), scratch.get(), nullptr};
  void* outs[1] = {scratch.get()};

  EXPECT_EQ(runtime->enqueue(in.data(), out.data(), ins, outs, nullptr, nullptr), 0)
      << "a build-phase instance must not fail the engine build";
}

// The rulebook plugin builds no rulebook while TensorRT times it: the coordinates
// are uninitialised memory then, and hashing them can raise a CUDA error that
// later device queries would report.
TEST_F(TrtPlugins, RulebookPluginDoesNoWorkWhileBeingTimed) {
  T4SPARSE_SKIP_WITHOUT_GPU();
  auto* creator = static_cast<IPluginCreatorV3One*>(
      find_creator(t4sparse::trt::kRulebookPluginName));
  ASSERT_NE(creator, nullptr);

  const std::int32_t ksize[3] = {3, 3, 3};
  const std::int32_t spatial[3] = {512, 512, 16};
  const std::int32_t subm = 1;
  std::vector<PluginField> f{
      {"ksize", ksize, PluginFieldType::kINT32, 3},
      {"spatial_shape", spatial, PluginFieldType::kINT32, 3},
      {"subm", &subm, PluginFieldType::kINT32, 1},
  };
  PluginFieldCollection fc{static_cast<std::int32_t>(f.size()), f.data()};
  std::unique_ptr<IPluginV3> p{creator->createPlugin("n", &fc, TensorRTPhase::kBUILD)};
  ASSERT_NE(p, nullptr);
  auto* runtime = static_cast<IPluginV3OneRuntime*>(
      p->getCapabilityInterface(PluginCapabilityType::kRUNTIME));
  ASSERT_NE(runtime, nullptr);

  constexpr std::int32_t kN = 4096;
  std::vector<PluginTensorDesc> in{desc(dims2(kN, 4), DataType::kINT32)};
  std::vector<PluginTensorDesc> out{
      desc(dims2(kN, 4), DataType::kINT32),
      desc(dims2(28, kN + 128), DataType::kINT32),
      desc(dims2(kN, 1), DataType::kINT32),
      desc(Dims{1, {kN}}, DataType::kINT32),
      desc(Dims{1, {1}}, DataType::kINT32),
  };

  // Deliberately not zeroed: this is what a build-phase buffer looks like.
  test::Dev scratch(1 << 22);
  ASSERT_NE(scratch.get(), nullptr);
  const void* ins[1] = {scratch.get()};
  void* outs[5] = {scratch.get(), scratch.get(), scratch.get(), scratch.get(),
                   scratch.get()};

  EXPECT_EQ(runtime->enqueue(in.data(), out.data(), ins, outs, scratch.get(), nullptr), 0);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess)
      << "a build-phase instance must leave the device unharmed";
  // The capability query still works afterwards.
  EXPECT_GT(t4sparse::registry::kernels().size, 0u);
}

// The rulebook tensor is [kv + 1, padded_m], a row per filter tap and the
// tile-mask row; enqueue refuses any other shape rather than gathering from it.
//
// kRUNTIME on purpose: a build-phase instance runs against buffers TensorRT
// never filled and does not look at them.
TEST_F(TrtPlugins, ConvPluginRefusesARulebookOfAnotherShape) {
  T4SPARSE_SKIP_WITHOUT_GPU();
  T4SPARSE_SKIP_WITHOUT_DTYPE(t4sparse::DataType::kF16);
  auto* creator =
      static_cast<IPluginCreatorV3One*>(find_creator(t4sparse::trt::kConvPluginName));
  ASSERT_NE(creator, nullptr);
  std::unique_ptr<IPluginV3> p{creator->createPlugin("n", nullptr, TensorRTPhase::kRUNTIME)};
  ASSERT_NE(p, nullptr);
  auto* runtime = static_cast<IPluginV3OneRuntime*>(
      p->getCapabilityInterface(PluginCapabilityType::kRUNTIME));
  auto* build = static_cast<IPluginV3OneBuild*>(
      p->getCapabilityInterface(PluginCapabilityType::kBUILD));
  ASSERT_NE(runtime, nullptr);
  ASSERT_NE(build, nullptr);

  constexpr std::int32_t kN = 200, kC = 64, kKv = 27, kPadded = 256;

  // TensorRT calls configurePlugin before any enqueue; that is where channel
  // counts are learned and the kernel is chosen.
  std::vector<DynamicPluginTensorDesc> cfg_in{
      dyn(dims2(kN, kC), DataType::kHALF),
      dyn(Dims{5, {kC, 3, 3, 3, kC}}, DataType::kHALF),
      dyn(dims2(kKv + 1, kPadded), DataType::kINT32),
      dyn(dims2(kN, 1), DataType::kINT32),
      dyn(Dims{1, {kN}}, DataType::kINT32),
  };
  std::vector<DynamicPluginTensorDesc> cfg_out{dyn(dims2(kN, kC), DataType::kHALF)};
  ASSERT_EQ(build->configurePlugin(cfg_in.data(), 5, cfg_out.data(), 1), 0);
  std::vector<PluginTensorDesc> in{
      desc(dims2(kN, kC), DataType::kHALF),
      desc(Dims{5, {kC, 3, 3, 3, kC}}, DataType::kHALF),
      desc(dims2(kKv + 1, kN), DataType::kINT32),  // kN columns, not padded to kPadded
      desc(dims2(kN, 1), DataType::kINT32),
      desc(Dims{1, {kN}}, DataType::kINT32),
      desc(Dims{0, {}}, DataType::kHALF),
  };
  std::vector<PluginTensorDesc> out{desc(dims2(kN, kC), DataType::kHALF)};

  test::Dev scratch(1 << 20);
  ASSERT_NE(scratch.get(), nullptr);
  // Zeroed: index 0 is a valid gather row and a zero tile mask makes the kernel
  // skip, so the accept path exercises the guard without reading garbage.
  ASSERT_EQ(cudaMemset(scratch.get(), 0, 1 << 20), cudaSuccess);
  const void* ins[6] = {scratch.get(), scratch.get(), scratch.get(),
                        scratch.get(), scratch.get(), nullptr};
  void* outs[1] = {scratch.get()};
  test::Dev ws(t4sparse::conv::workspace_size());  // what getWorkspaceSize asks for

  EXPECT_NE(runtime->enqueue(in.data(), out.data(), ins, outs, ws.get(), nullptr), 0)
      << "an unpadded rulebook must be refused, not silently consumed";

  in[2] = desc(dims2(kKv, kPadded), DataType::kINT32);  // right width, a tap row short
  EXPECT_NE(runtime->enqueue(in.data(), out.data(), ins, outs, ws.get(), nullptr), 0)
      << "a rulebook with fewer tap rows than the filter has taps must be refused";

  in[2] = desc(dims2(kKv + 1, kPadded), DataType::kINT32);
  EXPECT_EQ(runtime->enqueue(in.data(), out.data(), ins, outs, ws.get(), nullptr), 0)
      << "a correctly padded rulebook must be accepted";
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

// TensorRT rebuilds the executing plugin from getFieldsToSerialize(), so the
// spatial shape must survive that round trip; without it every neighbour lookup
// misses silently.
TEST_F(TrtPlugins, RulebookPluginSerialisesEverythingItNeeds) {
  auto* creator = static_cast<IPluginCreatorV3One*>(
      find_creator(t4sparse::trt::kRulebookPluginName));
  ASSERT_NE(creator, nullptr);

  const std::int32_t ksize[3] = {3, 3, 3};
  const std::int32_t spatial[3] = {2048, 2048, 67};
  const std::int32_t stride[3] = {1, 1, 1};
  const std::int32_t subm = 1;
  std::vector<PluginField> f{
      {"ksize", ksize, PluginFieldType::kINT32, 3},
      {"spatial_shape", spatial, PluginFieldType::kINT32, 3},
      {"stride", stride, PluginFieldType::kINT32, 3},
      {"subm", &subm, PluginFieldType::kINT32, 1},
  };
  PluginFieldCollection fc{static_cast<std::int32_t>(f.size()), f.data()};

  std::unique_ptr<IPluginV3> built{creator->createPlugin("n", &fc, TensorRTPhase::kBUILD)};
  ASSERT_NE(built, nullptr);
  auto* rt = static_cast<IPluginV3OneRuntime*>(
      built->getCapabilityInterface(PluginCapabilityType::kRUNTIME));
  ASSERT_NE(rt, nullptr);

  const PluginFieldCollection* out = rt->getFieldsToSerialize();
  ASSERT_NE(out, nullptr);
  std::map<std::string, std::vector<std::int32_t>> got;
  for (std::int32_t i = 0; i < out->nbFields; ++i) {
    const PluginField& g = out->fields[i];
    ASSERT_NE(g.data, nullptr) << g.name;
    const auto* v = static_cast<const std::int32_t*>(g.data);
    got[g.name].assign(v, v + g.length);
  }
  EXPECT_EQ(got["spatial_shape"], (std::vector<std::int32_t>{2048, 2048, 67}))
      << "a runtime plugin without the spatial shape finds no neighbours at all";
  EXPECT_EQ(got["ksize"], (std::vector<std::int32_t>{3, 3, 3}));
  EXPECT_EQ(got["stride"], (std::vector<std::int32_t>{1, 1, 1}));
  EXPECT_EQ(got["subm"], (std::vector<std::int32_t>{1}));

  // Round trip: rebuilding from those fields must reproduce the same shapes.
  std::unique_ptr<IPluginV3> runtime{creator->createPlugin("n", out, TensorRTPhase::kRUNTIME)};
  ASSERT_NE(runtime, nullptr);
  auto* rt2 = static_cast<IPluginV3OneRuntime*>(
      runtime->getCapabilityInterface(PluginCapabilityType::kRUNTIME));
  const PluginFieldCollection* again = rt2->getFieldsToSerialize();
  std::map<std::string, std::vector<std::int32_t>> got2;
  for (std::int32_t i = 0; i < again->nbFields; ++i) {
    const PluginField& g = again->fields[i];
    const auto* v = static_cast<const std::int32_t*>(g.data);
    got2[g.name].assign(v, v + g.length);
  }
  EXPECT_EQ(got2["spatial_shape"], got["spatial_shape"]) << "shape lost in the round trip";
}

