// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstring>
#include <vector>

#include "archs.hpp"
#include "t4sparse/device.hpp"
#include "t4sparse/registry.hpp"

namespace test {

inline bool have_gpu() {
  static const bool yes = [] {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
  }();
  return yes;
}

/// Skip the test (or, from a fixture's SetUp, every test of it) without a GPU.
#define T4SPARSE_SKIP_WITHOUT_GPU() \
  do { if (!::test::have_gpu()) GTEST_SKIP() << "no CUDA device"; } while (0)

/// Skip unless each listed element type has a kernel compiled in that runs here.
#define T4SPARSE_SKIP_WITHOUT_DTYPE(...)                                      \
  do {                                                                        \
    for (const t4sparse::DataType dt_ : {__VA_ARGS__})                        \
      if (!::test::dtype_available(dt_))                                      \
        GTEST_SKIP() << "no " << ::test::dtype_name(dt_)                      \
                     << " kernel for this device or build";                   \
  } while (0)

/// Owning device allocation, movable so it can be returned from a helper.
class Dev {
 public:
  Dev() = default;
  explicit Dev(std::size_t bytes) {
    if (bytes && cudaMalloc(&p_, bytes) != cudaSuccess) p_ = nullptr;
  }
  ~Dev() { if (p_) cudaFree(p_); }
  Dev(const Dev&) = delete;
  Dev& operator=(const Dev&) = delete;
  Dev(Dev&& o) noexcept : p_(o.p_) { o.p_ = nullptr; }
  Dev& operator=(Dev&& o) noexcept {
    if (this != &o) { if (p_) cudaFree(p_); p_ = o.p_; o.p_ = nullptr; }
    return *this;
  }
  void* get() const { return p_; }
  template <class T> T* as() const { return static_cast<T*>(p_); }

 private:
  void* p_{nullptr};
};

template <class T>
Dev upload(const std::vector<T>& v) {
  Dev d(v.size() * sizeof(T));
  if (d.get())
    cudaMemcpy(d.get(), v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
  return d;
}

/// Half-precision to float, so tests need no CUDA half header on the host.
inline float half_to_float(std::uint16_t h) {
  const std::uint32_t sign = (h & 0x8000u) << 16;
  std::uint32_t exp = (h >> 10) & 0x1fu;
  std::uint32_t man = h & 0x3ffu;
  if (exp == 0) {
    if (man == 0) { const std::uint32_t b = sign; float f; std::memcpy(&f, &b, 4); return f; }
    while (!(man & 0x400u)) { man <<= 1; --exp; }
    ++exp;
    man &= 0x3ffu;
  } else if (exp == 31) {
    const std::uint32_t b = sign | 0x7f800000u | (man << 13);
    float f; std::memcpy(&f, &b, 4); return f;
  }
  const std::uint32_t b = sign | ((exp + 112) << 23) | (man << 13);
  float f; std::memcpy(&f, &b, 4); return f;
}

/// Float to half. The test values are small and exact in both formats, so this
/// only has to be right for normals -- no subnormal or overflow handling.
inline std::uint16_t float_to_half(float f) {
  std::uint32_t b;
  std::memcpy(&b, &f, 4);
  const std::uint32_t sign = (b >> 16) & 0x8000u;
  const std::int32_t exp = static_cast<std::int32_t>((b >> 23) & 0xffu) - 112;
  const std::uint32_t man = (b >> 13) & 0x3ffu;
  if (exp <= 0 || exp >= 31) return static_cast<std::uint16_t>(sign);
  return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10) | man);
}

/// bf16 is the top 16 bits of the fp32 pattern, round-to-nearest-even.
inline std::uint16_t float_to_bf16(float f) {
  std::uint32_t b;
  std::memcpy(&b, &f, 4);
  return static_cast<std::uint16_t>((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
}

inline float bf16_to_float(std::uint16_t h) {
  const std::uint32_t b = static_cast<std::uint32_t>(h) << 16;
  float f;
  std::memcpy(&f, &b, 4);
  return f;
}

/// Float to e4m3 and back. Round-to-nearest-even on the 3 mantissa bits, with
/// saturation -- enough for test data, which stays inside the format's range.
inline std::uint8_t float_to_e4m3(float f) {
  std::uint32_t b;
  std::memcpy(&b, &f, 4);
  const std::uint8_t sign = static_cast<std::uint8_t>((b >> 24) & 0x80u);
  const std::int32_t exp = static_cast<std::int32_t>((b >> 23) & 0xffu) - 127 + 7;
  if (exp <= 0) return sign;                       // flush subnormals to zero
  if (exp > 15) return static_cast<std::uint8_t>(sign | 0x7eu);  // saturate
  const std::uint32_t man = b & 0x7fffffu;
  std::uint32_t m = man >> 20;
  if ((man & 0xfffffu) > 0x80000u || ((man & 0xfffffu) == 0x80000u && (m & 1u)))
    ++m;  // round to nearest even
  std::int32_t e = exp;
  if (m == 8) { m = 0; ++e; }
  if (e > 15) return static_cast<std::uint8_t>(sign | 0x7eu);
  return static_cast<std::uint8_t>(sign | (static_cast<std::uint32_t>(e) << 3) | m);
}

inline float e4m3_to_float(std::uint8_t v) {
  const std::uint32_t sign = static_cast<std::uint32_t>(v & 0x80u) << 24;
  std::int32_t exp = (v >> 3) & 0x0fu;
  std::uint32_t man = v & 0x07u;
  if (exp == 0) {
    if (man == 0) { float f; std::memcpy(&f, &sign, 4); return f; }
    while (!(man & 0x08u)) { man <<= 1; --exp; }   // normalise the subnormal
    ++exp;
    man &= 0x07u;
  }
  const std::uint32_t b =
      sign | (static_cast<std::uint32_t>(exp + 120) << 23) | (man << 20);
  float f;
  std::memcpy(&f, &b, 4);
  return f;
}

/// True when a kernel of this element type is both compiled in and runnable here.
inline bool dtype_available(t4sparse::DataType dt) {
  const auto table = t4sparse::registry::kernels();
  for (std::size_t i = 0; i < table.size; ++i)
    if (table.data[i].dtype == dt && table.data[i].runs_on(t4sparse::device_sm()))
      return true;
  return false;
}

constexpr int kSpatial[5][3] = {{2048, 2048, 67}, {1024, 1024, 33}, {512, 512, 16},
                                {256, 256, 8},    {128, 128, 4}};
constexpr int kChannels[5] = {32, 64, 128, 256, 512};

}  // namespace test

#include "t4sparse/conv.hpp"

/// Scratch for conv::implicit_gemm, allocated once per process: the TMA kernels
/// build their descriptors in it and the others ignore it.
inline t4sparse::Workspace conv_workspace() {
  static void* mem = [] {
    void* m = nullptr;
    cudaMalloc(&m, t4sparse::conv::workspace_size());
    return m;
  }();
  return {static_cast<std::byte*>(mem), t4sparse::conv::workspace_size()};
}
