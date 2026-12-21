// SPDX-License-Identifier: Apache-2.0
#include "t4sparse/types.hpp"

namespace t4sparse {

const char* to_string(Status s) noexcept {
  switch (s) {
    case Status::kSuccess: return "success";
    case Status::kNotImplemented: return "not implemented";
    case Status::kInvalidArgument: return "invalid argument";
    case Status::kWorkspaceTooSmall: return "workspace too small";
    case Status::kNoKernelForConfig: return "no compiled kernel for this config";
    case Status::kCudaError: return "cuda error";
  }
  return "unknown";
}

}  // namespace t4sparse
