// SPDX-License-Identifier: Apache-2.0
//
// fp16 mma.sync kernel table, compiled when f16 is in T4SPARSE_DTYPES.
#include "conv/config_16bit.cuh"
#include "conv/kernel_tables.hpp"
#include "conv/sparse_conv_kernel.cuh"

namespace t4sparse::conv::detail {

using CfgN64 = ConfigF16<cute::_64>;
using CfgN32 = ConfigF16<cute::_32>;

extern const registry::KernelDesc kF16Kernels[] = {
    describe<CfgN64>("f16_sm80_128x64x32_s3"),
    describe<CfgN32>("f16_sm80_128x32x32_s3"),
};
extern const std::size_t kF16KernelCount = sizeof(kF16Kernels) / sizeof(kF16Kernels[0]);

}  // namespace t4sparse::conv::detail
