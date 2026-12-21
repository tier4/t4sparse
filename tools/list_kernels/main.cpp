// SPDX-License-Identifier: Apache-2.0
//
// Prints the compiled kernel table and, for this device, the candidates for each
// PTv3 encoder layer. Kernels carry an architecture range (the tcgen05 entries
// run on sm_101 to sm_110 only), so which entries run depends on the device.
#include <cuda_runtime.h>

#include <cstdio>
#include <string>

#include "t4sparse/device.hpp"
#include "t4sparse/registry.hpp"

namespace {

const char* dtype_name(t4sparse::DataType d) {
  switch (d) {
    case t4sparse::DataType::kF16: return "f16";
    case t4sparse::DataType::kBF16: return "bf16";
    case t4sparse::DataType::kE4M3: return "e4m3";
    case t4sparse::DataType::kS8: return "s8";
    case t4sparse::DataType::kF32: return "f32";
  }
  return "?";
}

// The PTv3 encoder: five stages, c_in = c_out, all with a 3x3x3 kernel.
constexpr int kChannels[5] = {32, 64, 128, 256, 512};

}  // namespace

int main() {
  int major = 0, minor = 0, dev = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
  cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
  char name[256] = "unknown";
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) std::snprintf(name, sizeof name, "%s", prop.name);
  const int sm = major * 10 + minor;
  std::printf("device: %s (sm_%d)\n\n", name, sm);

  const auto table = t4sparse::registry::kernels();
  std::printf("%-4s %-28s %-10s %-14s %-7s %-10s %s\n", "id", "name", "in->out",
              "tile (MxNxK)", "stages", "arch", "here");
  for (std::size_t i = 0; i < table.size; ++i) {
    const auto& k = table.data[i];
    char tile[16], arch[16];
    std::snprintf(tile, sizeof tile, "%dx%dx%d", k.tile_m, k.tile_n, k.tile_k);
    if (k.max_arch == 0)
      std::snprintf(arch, sizeof arch, ">=%d", k.min_arch);
    else if (k.max_arch == k.min_arch)
      std::snprintf(arch, sizeof arch, "==%d", k.min_arch);
    else
      std::snprintf(arch, sizeof arch, "%d-%d", k.min_arch, k.max_arch);
    const std::string io = std::string(dtype_name(k.dtype)) + "->" + dtype_name(k.out_dtype);
    std::printf("%-4zu %-28s %-10s %-14s %-7d %-10s %s\n", i, k.name, io.c_str(), tile,
                k.stages, arch, k.runs_on(sm) ? "yes" : "-");
  }

  const t4sparse::DataType dts[] = {t4sparse::DataType::kF16,
                                    t4sparse::DataType::kBF16,
                                    t4sparse::DataType::kE4M3,
                                    t4sparse::DataType::kS8};
  std::printf("\ncandidates per encoder layer, preferred first:\n");
  for (auto dt : dts) {
    for (int s = 0; s < 5; ++s) {
      t4sparse::ConvSpec spec;
      spec.c_in = spec.c_out = kChannels[s];
      for (int d = 0; d < 3; ++d) spec.spatial_shape[d] = 128;
      std::int32_t ids[t4sparse::registry::kMaxKernels];
      const std::size_t n =
          t4sparse::registry::candidates(spec, dt, 128, t4sparse::device_sm(), ids,
                                         t4sparse::registry::kMaxKernels);
      std::printf("  %-5s enc%d (c=%3d): ", dtype_name(dt), s, kChannels[s]);
      if (n == 0) std::printf("(none)");
      for (std::size_t i = 0; i < n; ++i)
        std::printf("%s%s", i ? ", " : "", table.data[ids[i]].name);
      std::printf("\n");
    }
  }
  return 0;
}
