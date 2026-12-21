// SPDX-License-Identifier: Apache-2.0
//
// bf16 mma.sync kernel table, compiled when bf16 is in T4SPARSE_DTYPES. The
// configurations equal the fp16 ones because the element size is the same; only
// the MMA atom differs.
#include "conv/config_16bit.cuh"
#include "conv/kernel_tables.hpp"
#include "conv/sparse_conv_kernel.cuh"

namespace t4sparse::conv::detail {

using CfgN64 = ConfigBF16<cute::_64>;
using CfgN32 = ConfigBF16<cute::_32>;

extern const registry::KernelDesc kBF16Kernels[] = {
    describe<CfgN64>("bf16_sm80_128x64x32_s3"),
    describe<CfgN32>("bf16_sm80_128x32x32_s3"),
};
extern const std::size_t kBF16KernelCount =
    sizeof(kBF16Kernels) / sizeof(kBF16Kernels[0]);

}  // namespace t4sparse::conv::detail
