// SPDX-License-Identifier: Apache-2.0
#include "t4sparse/device.hpp"

#include <cuda_runtime.h>

#include <atomic>

namespace t4sparse {

int device_sm() noexcept {
  // A failed query is not cached, so a transient CUDA error left by other code
  // cannot disable every kernel for the rest of the process.
  static std::atomic<int> cached{0};
  const int known = cached.load(std::memory_order_relaxed);
  if (known > 0) return known;

  int dev = 0, major = 0, minor = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) !=
          cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) !=
          cudaSuccess)
    return 0;
  const int sm = major * 10 + minor;
  cached.store(sm, std::memory_order_relaxed);
  return sm;
}

}  // namespace t4sparse
