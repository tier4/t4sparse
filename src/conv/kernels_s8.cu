// SPDX-License-Identifier: Apache-2.0
//
// int8 mma.sync kernel table, compiled when s8 is in T4SPARSE_DTYPES. The
// configurations equal the fp8 ones, which share their tile geometry
// (config_8bit.cuh). The names carry sm80 because Ampere has the int8 `mma.sync`
// shape.
#include "conv/config_8bit.cuh"
#include "conv/kernel_tables.hpp"
#include "conv/sparse_conv_kernel.cuh"

namespace t4sparse::conv::detail {

using CfgN64 = ConfigS8<cute::_64>;
using CfgN64K32 = ConfigS8K32<cute::_64>;
using CfgN64S5 = ConfigS8<cute::_64, 5>;

extern const registry::KernelDesc kS8Kernels[] = {
    describe<CfgN64>("s8_sm80_128x64x64_s3"),
    describe<CfgN64K32>("s8_sm80_128x64x32_s3"),
    describe<CfgN64S5>("s8_sm80_128x64x64_s5"),
    describe<ConfigS8Narrow>("s8_sm80_128x32x32_s5"),
};
extern const std::size_t kS8KernelCount = sizeof(kS8Kernels) / sizeof(kS8Kernels[0]);

}  // namespace t4sparse::conv::detail
