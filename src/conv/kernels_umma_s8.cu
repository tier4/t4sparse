// SPDX-License-Identifier: Apache-2.0
//
// int8 tcgen05 (kind::i8) kernel table, compiled when T4SPARSE_ARCHS names a
// tcgen05 architecture and s8 is in T4SPARSE_DTYPES. int8 `mma.sync` is native
// on Thor, so these differ from it in structure: tensor-memory accumulators
// allow TileN above 64, and there is no ldmatrix and no CTA-wide barrier between
// gather and MMA.
//
// An int8 element has fp8's tile geometry and differs only in UmmaTraits<int8_t>,
// so the configurations are the fastest fp8 tcgen05 ones on Thor for each channel
// width from 32 to 512, plus the runner-up. 64-row tiles are not the fastest fp8
// tile at any width and are omitted to stay within the kernel budget.
#include "conv/config_umma.cuh"
#include "conv/kernel_tables.hpp"
#include "conv/sparse_conv_umma_kernel.cuh"

// tcgen05 kind::i8 exists only on sm_100a, 101a and 110a.
#if defined(__CUDA_ARCH__) && !defined(CUTE_ARCH_TCGEN05_S8_MMA_ENABLED)
#error "tcgen05 kind::i8 needs sm_100a, 101a or 110a"
#endif

namespace t4sparse::conv::detail {

template <class TileN, int Stages, int LoadWarps, class TileK, int Groups, int Mode,
          class TileM = cute::_128>
using S8 = ConfigUmmaWs<std::int8_t, TileN, Stages, LoadWarps, TileK, Groups, Mode, TileM>;

using CfgS8TbN32K32G4 = S8<cute::_32, 8, 2, cute::_32, 4, kTmaB>;
using CfgS8TbN64K64G4 = S8<cute::_64, 8, 2, cute::_64, 4, kTmaB>;
using CfgS8TbN64K64G2 = S8<cute::_64, 6, 4, cute::_64, 2, kTmaB>;
using CfgS8TbN128K128G2 = S8<cute::_128, 4, 4, cute::_128, 2, kTmaB>;
using CfgS8TbN256K128G2 = S8<cute::_256, 4, 4, cute::_128, 2, kTmaB>;
using CfgS8TbN256K128G3 = S8<cute::_256, 4, 4, cute::_128, 3, kTmaB>;

extern const registry::KernelDesc kUmmaS8Kernels[] = {
    describe<CfgS8TbN32K32G4>("s8_sm101tb_128x32x32_s8_g4", &launch_umma<CfgS8TbN32K32G4>),
    describe<CfgS8TbN64K64G4>("s8_sm101tb_128x64x64_s8_g4", &launch_umma<CfgS8TbN64K64G4>),
    describe<CfgS8TbN64K64G2>("s8_sm101tb_128x64x64_s6_g2", &launch_umma<CfgS8TbN64K64G2>),
    describe<CfgS8TbN128K128G2>("s8_sm101tb_128x128x128_s4_g2",
                                &launch_umma<CfgS8TbN128K128G2>),
    describe<CfgS8TbN256K128G2>("s8_sm101tb_128x256x128_s4_g2",
                                &launch_umma<CfgS8TbN256K128G2>),
    describe<CfgS8TbN256K128G3>("s8_sm101tb_128x256x128_s4_g3",
                                &launch_umma<CfgS8TbN256K128G3>),
};
extern const std::size_t kUmmaS8KernelCount = sizeof(kUmmaS8Kernels) / sizeof(kUmmaS8Kernels[0]);

}  // namespace t4sparse::conv::detail
