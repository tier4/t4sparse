// SPDX-License-Identifier: Apache-2.0
//
// bf16 tcgen05 (kind::f16) kernel table, compiled when T4SPARSE_ARCHS names a
// tcgen05 architecture and bf16 is in T4SPARSE_DTYPES. The configurations equal
// the fp16 ones because the element size is the same; the MMA operand kind and
// the output conversion come from UmmaTraits<bfloat16_t>.
#include "conv/config_umma.cuh"
#include "conv/kernel_tables.hpp"
#include "conv/sparse_conv_umma_kernel.cuh"

namespace t4sparse::conv::detail {

template <class TileN, int Stages, int LoadWarps, class TileK, int Groups, int Mode,
          class TileM = cute::_128>
using BF16 =
    ConfigUmmaWs<cutlass::bfloat16_t, TileN, Stages, LoadWarps, TileK, Groups, Mode, TileM>;

using CfgBF16N64G2 = BF16<cute::_64, 4, 4, cute::_64, 2, kCpAsync>;
using CfgBF16N64TbG2 = BF16<cute::_64, 6, 4, cute::_64, 2, kTmaB>;
using CfgBF16N128TbG2 = BF16<cute::_128, 4, 4, cute::_64, 2, kTmaB>;
using CfgBF16N256TbG2 = BF16<cute::_256, 3, 4, cute::_64, 2, kTmaB>;
using CfgBF16N32TbG4 = BF16<cute::_32, 8, 2, cute::_32, 4, kTmaB>;
using CfgBF16M64N256TbG2 = BF16<cute::_256, 4, 4, cute::_64, 2, kTmaB, cute::_64>;
using CfgBF16M64N128TbG2 = BF16<cute::_128, 6, 4, cute::_64, 2, kTmaB, cute::_64>;
using CfgBF16M64N64TbG4 = BF16<cute::_64, 8, 2, cute::_64, 4, kTmaB, cute::_64>;

extern const registry::KernelDesc kUmmaBF16Kernels[] = {
    describe<CfgBF16N64G2>("bf16_sm101ws_128x64x64_s4_g2", &launch_umma<CfgBF16N64G2>),
    describe<CfgBF16N64TbG2>("bf16_sm101tb_128x64x64_s6_g2", &launch_umma<CfgBF16N64TbG2>),
    describe<CfgBF16N128TbG2>("bf16_sm101tb_128x128x64_s4_g2",
                              &launch_umma<CfgBF16N128TbG2>),
    describe<CfgBF16N256TbG2>("bf16_sm101tb_128x256x64_s3_g2",
                              &launch_umma<CfgBF16N256TbG2>),
    describe<CfgBF16N32TbG4>("bf16_sm101tb_128x32x32_s8_g4", &launch_umma<CfgBF16N32TbG4>),
    describe<CfgBF16M64N256TbG2>("bf16_sm101tb_64x256x64_s4_g2",
                                 &launch_umma<CfgBF16M64N256TbG2>),
    describe<CfgBF16M64N128TbG2>("bf16_sm101tb_64x128x64_s6_g2",
                                 &launch_umma<CfgBF16M64N128TbG2>),
    describe<CfgBF16M64N64TbG4>("bf16_sm101tb_64x64x64_s8_g4",
                                &launch_umma<CfgBF16M64N64TbG4>),
};
extern const std::size_t kUmmaBF16KernelCount =
    sizeof(kUmmaBF16Kernels) / sizeof(kUmmaBF16Kernels[0]);

}  // namespace t4sparse::conv::detail
