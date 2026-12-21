// SPDX-License-Identifier: Apache-2.0

#include "log.hpp"

#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstring>

namespace t4sparse::trt {
namespace {

std::atomic<nvinfer1::ILoggerFinder*> g_finder{nullptr};
std::atomic<nvinfer1::ILogger*> g_logger{nullptr};

nvinfer1::ILogger* current_logger() noexcept {
  if (auto* finder = g_finder.load())
    if (auto* logger = finder->findLogger()) return logger;
  if (auto* logger = g_logger.load()) return logger;
  return ::getLogger();
}

}  // namespace

void set_logger_finder(nvinfer1::ILoggerFinder* finder) noexcept { g_finder.store(finder); }

void set_logger(nvinfer1::ILogger* logger) noexcept {
  if (logger != nullptr) g_logger.store(logger);
}

void log_message(nvinfer1::ILogger::Severity severity, const char* format, ...) noexcept {
  char line[512] = "[t4sparse] ";
  const std::size_t prefix = std::strlen(line);
  va_list args;
  va_start(args, format);
  std::vsnprintf(line + prefix, sizeof(line) - prefix, format, args);
  va_end(args);
  if (auto* logger = current_logger())
    logger->log(severity, line);
  else
    std::fprintf(stderr, "%s\n", line);
}

std::string dims_string(const nvinfer1::Dims& d) {
  std::string s = "[";
  for (std::int32_t i = 0; i < d.nbDims; ++i) {
    if (i > 0) s += ", ";
    s += std::to_string(d.d[i]);
  }
  return s + "]";
}

}  // namespace t4sparse::trt
