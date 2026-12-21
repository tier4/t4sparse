// SPDX-License-Identifier: Apache-2.0
//
// fp8 (e4m3) mma.sync kernel table, compiled when e4m3 is in T4SPARSE_DTYPES.
// The TileK = 64 configurations need c_in % 64 == 0; the narrow one serves
// 32-channel layers (config_8bit.cuh).
#include "conv/config_8bit.cuh"
#include "conv/kernel_tables.hpp"
#include "conv/sparse_conv_kernel.cuh"

namespace t4sparse::conv::detail {

using CfgN64 = ConfigE4M3<cute::_64>;
using CfgN64K32 = ConfigE4M3K32<cute::_64>;
using CfgN64S5 = ConfigE4M3<cute::_64, 5>;

extern const registry::KernelDesc kE4M3Kernels[] = {
    describe<CfgN64>("e4m3_sm89_128x64x64_s3"),
    describe<CfgN64K32>("e4m3_sm89_128x64x32_s3"),
    describe<CfgN64S5>("e4m3_sm89_128x64x64_s5"),
    describe<ConfigE4M3Narrow>("e4m3_sm89_128x32x32_s5"),
};
extern const std::size_t kE4M3KernelCount =
    sizeof(kE4M3Kernels) / sizeof(kE4M3Kernels[0]);

}  // namespace t4sparse::conv::detail
