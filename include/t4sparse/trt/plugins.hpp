// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <NvInferRuntime.h>

#include <vector>

namespace t4sparse::trt {

/// Compatible with autoware_tensorrt_plugins: same names, version and namespace.
constexpr const char* kRulebookPluginName = "GetIndicePairsImplicitGemm";
constexpr const char* kConvPluginName = "ImplicitGemm";
/// This library's own pair.
constexpr const char* kSubMRulebookName = "SubMRulebook";
constexpr const char* kSubMConvName = "SubMConv";
constexpr const char* kPluginVersion = "1";
constexpr const char* kPluginNamespace = "";

/// Registers every creator with TensorRT's plugin registry, once per process;
/// every call returns whether that registration succeeded. It fails if the
/// registry already held any of the names. A non-null `logger` receives the
/// plugins' messages from then on.
bool register_plugins(nvinfer1::ILogger* logger = nullptr) noexcept;

/// The creators this library provides.
std::vector<nvinfer1::IPluginCreatorV3One*> creators() noexcept;

}  // namespace t4sparse::trt
