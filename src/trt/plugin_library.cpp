// SPDX-License-Identifier: Apache-2.0
//
// The loadable plugin library: TensorRT's two entry points, plus registration
// of the creators in plugins.hpp as the library loads.

#include <NvInferRuntime.h>

#include <cstdint>
#include <vector>

#include "log.hpp"
#include "t4sparse/trt/plugins.hpp"

/// The library is built with hidden visibility so nothing else leaks out of it;
/// these two are the entry points TensorRT looks up by name and must not be.
#define T4SPARSE_PLUGIN_API extern "C" __attribute__((visibility("default")))

T4SPARSE_PLUGIN_API void setLoggerFinder(nvinfer1::ILoggerFinder* finder) {
  t4sparse::trt::set_logger_finder(finder);
}

namespace {

/// Applications that load a plugin library with plain dlopen expect it to
/// register its creators as it loads. IPluginCreatorV3One has no
/// REGISTER_TENSORRT_PLUGIN, so this does it.
struct SelfRegistrar {
  SelfRegistrar() {
    auto* registry = ::getPluginRegistry();
    if (registry == nullptr) {
      t4sparse::trt::log_message(nvinfer1::ILogger::Severity::kERROR,
                                 "no plugin registry at library load");
      return;
    }
    for (auto* c : t4sparse::trt::creators()) {
      if (!registry->registerCreator(*c, c->getPluginNamespace()))
        t4sparse::trt::log_message(nvinfer1::ILogger::Severity::kERROR,
                                   "could not register %s: already registered",
                                   c->getPluginName());
    }
  }
};

const SelfRegistrar g_self_registrar{};

}  // namespace

T4SPARSE_PLUGIN_API nvinfer1::IPluginCreatorInterface* const* getCreators(
    std::int32_t& num_creators) {
  static std::vector<nvinfer1::IPluginCreatorInterface*> creators = [] {
    std::vector<nvinfer1::IPluginCreatorInterface*> v;
    for (auto* c : t4sparse::trt::creators()) v.push_back(c);
    return v;
  }();
  num_creators = static_cast<std::int32_t>(creators.size());
  return creators.data();
}
