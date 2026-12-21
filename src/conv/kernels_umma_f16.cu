// SPDX-License-Identifier: Apache-2.0
//
// fp16 tcgen05 (kind::f16) kernel table, compiled when T4SPARSE_ARCHS names a
// tcgen05 architecture and f16 is in T4SPARSE_DTYPES. TileK = 64 is the 128-byte
// SW128 row and needs c_in % 64 == 0; the 32-channel configuration uses
// TileK = 32 (SW64).
#include "conv/config_umma.cuh"
#include "conv/kernel_tables.hpp"
#include "conv/sparse_conv_umma_kernel.cuh"

namespace t4sparse::conv::detail {

template <class TileN, int Stages, int LoadWarps, class TileK, int Groups, int Mode,
          class TileM = cute::_128>
using F16 = ConfigUmmaWs<cutlass::half_t, TileN, Stages, LoadWarps, TileK, Groups, Mode, TileM>;

using CfgF16N64G2 = F16<cute::_64, 4, 4, cute::_64, 2, kCpAsync>;
using CfgF16N64TbG2 = F16<cute::_64, 6, 4, cute::_64, 2, kTmaB>;
using CfgF16N128TbG2 = F16<cute::_128, 4, 4, cute::_64, 2, kTmaB>;
using CfgF16N256TbG2 = F16<cute::_256, 3, 4, cute::_64, 2, kTmaB>;
using CfgF16N32TbG4 = F16<cute::_32, 8, 2, cute::_32, 4, kTmaB>;
using CfgF16M64N256TbG2 = F16<cute::_256, 4, 4, cute::_64, 2, kTmaB, cute::_64>;
using CfgF16M64N128TbG2 = F16<cute::_128, 6, 4, cute::_64, 2, kTmaB, cute::_64>;
using CfgF16M64N64TbG4 = F16<cute::_64, 8, 2, cute::_64, 4, kTmaB, cute::_64>;

extern const registry::KernelDesc kUmmaF16Kernels[] = {
    describe<CfgF16N64G2>("f16_sm101ws_128x64x64_s4_g2", &launch_umma<CfgF16N64G2>),
    describe<CfgF16N64TbG2>("f16_sm101tb_128x64x64_s6_g2", &launch_umma<CfgF16N64TbG2>),
    describe<CfgF16N128TbG2>("f16_sm101tb_128x128x64_s4_g2",
                             &launch_umma<CfgF16N128TbG2>),
    describe<CfgF16N256TbG2>("f16_sm101tb_128x256x64_s3_g2",
                             &launch_umma<CfgF16N256TbG2>),
    describe<CfgF16N32TbG4>("f16_sm101tb_128x32x32_s8_g4", &launch_umma<CfgF16N32TbG4>),
    describe<CfgF16M64N256TbG2>("f16_sm101tb_64x256x64_s4_g2",
                                &launch_umma<CfgF16M64N256TbG2>),
    describe<CfgF16M64N128TbG2>("f16_sm101tb_64x128x64_s6_g2",
                                &launch_umma<CfgF16M64N128TbG2>),
    describe<CfgF16M64N64TbG4>("f16_sm101tb_64x64x64_s8_g4", &launch_umma<CfgF16M64N64TbG4>),
};
extern const std::size_t kUmmaF16KernelCount =
    sizeof(kUmmaF16Kernels) / sizeof(kUmmaF16Kernels[0]);

}  // namespace t4sparse::conv::detail
