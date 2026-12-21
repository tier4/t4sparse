// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <NvInferRuntime.h>

#include <string>

namespace t4sparse::trt {

void set_logger_finder(nvinfer1::ILoggerFinder* finder) noexcept;
/// A null logger leaves the current one in place.
void set_logger(nvinfer1::ILogger* logger) noexcept;

/// Logs one "[t4sparse] " line through the finder's logger, else the one set
/// by set_logger(), else TensorRT's global logger, else stderr.
void log_message(nvinfer1::ILogger::Severity severity, const char* format, ...) noexcept
    __attribute__((format(printf, 2, 3)));

/// The dimensions as "[d0, d1, ...]".
std::string dims_string(const nvinfer1::Dims& d);

}  // namespace t4sparse::trt

/// TensorRT reports only that a plugin failed, so say why on the way out.
#define T4SPARSE_TRT_FAIL(...)                                                        \
  do {                                                                                \
    ::t4sparse::trt::log_message(::nvinfer1::ILogger::Severity::kERROR, __VA_ARGS__); \
    return -1;                                                                        \
  } while (0)
