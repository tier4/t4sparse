// SPDX-License-Identifier: Apache-2.0
//
// fp8 (e4m3) tcgen05 kernel table, compiled when T4SPARSE_ARCHS names a tcgen05
// architecture. The tcgen05 tables follow the mma.sync ones, so a build without
// them has a shorter table and the same ids for every other kernel.
#include "conv/config_umma.cuh"
#include "conv/kernel_tables.hpp"
#include "conv/sparse_conv_umma_kernel.cuh"

namespace t4sparse::conv::detail {

// Names: `ws` loads A and B by cp.async, `tb` loads B by TMA; then
// TileM x TileN x TileK, `s` stages and `g` load groups. Fastest per channel
// width on Thor (tests/test_bench.cpp):
//
//   c=32   tb_128x32x32_s8_g4
//   c=64   tb_128x64x64_s8_g4
//   c=128  tb_128x128x128_s4_g2
//   c=256  tb_128x256x128_s4_g3
//   c=512  tb_128x256x128_s4_g3
using CfgWsN64S3 = ConfigUmmaE4M3Ws<cute::_64, 3>;
using CfgWsN64S3L8 = ConfigUmmaE4M3Ws<cute::_64, 3, 8>;  // 8 load warps

// <TileN, Stages, LoadWarps, TileK, Groups>.
using CfgWsG2 = ConfigUmmaE4M3Ws<cute::_64, 3, 4, cute::_64, 2>;
using CfgWsG3 = ConfigUmmaE4M3Ws<cute::_64, 3, 4, cute::_64, 3>;
using CfgWsG4S4 = ConfigUmmaE4M3Ws<cute::_64, 4, 2, cute::_64, 4>;  // 2-warp groups
using CfgWsG3S4 = ConfigUmmaE4M3Ws<cute::_64, 4, 4, cute::_64, 3>;
using CfgWsG3S6 = ConfigUmmaE4M3Ws<cute::_64, 6, 4, cute::_64, 3>;
using CfgWsG4S8 = ConfigUmmaE4M3Ws<cute::_64, 8, 2, cute::_64, 4>;
using CfgWsK128 = ConfigUmmaE4M3Ws<cute::_64, 3, 4, cute::_128, 1>;
using CfgWsK128G2 = ConfigUmmaE4M3Ws<cute::_64, 3, 4, cute::_128, 2>;
using CfgWsN128G2 = ConfigUmmaE4M3Ws<cute::_128, 3, 4, cute::_64, 2>;
using CfgWsN256G2 = ConfigUmmaE4M3Ws<cute::_256, 3, 4, cute::_64, 2>;
using CfgWsN256K128G2 = ConfigUmmaE4M3Ws<cute::_256, 3, 4, cute::_128, 2>;
// B by TMA: <TileN, Stages, LoadWarps, TileK, Groups, kTmaB>.
using CfgTbN64K64G2 = ConfigUmmaE4M3Ws<cute::_64, 6, 4, cute::_64, 2, kTmaB>;
using CfgTbN64K64G4 = ConfigUmmaE4M3Ws<cute::_64, 8, 2, cute::_64, 4, kTmaB>;
using CfgTbN128K128G2 = ConfigUmmaE4M3Ws<cute::_128, 4, 4, cute::_128, 2, kTmaB>;
using CfgTbN256K128G2 = ConfigUmmaE4M3Ws<cute::_256, 4, 4, cute::_128, 2, kTmaB>;
using CfgTbN256K128G3 = ConfigUmmaE4M3Ws<cute::_256, 4, 4, cute::_128, 3, kTmaB>;
using CfgTbN32K32G4 = ConfigUmmaE4M3Ws<cute::_32, 8, 2, cute::_32, 4, kTmaB>;
// 64-row tiles: <TileN, Stages, LoadWarps, TileK, Groups, Mode, TileM>.
using CfgTb64N256K128G3 = ConfigUmmaE4M3Ws<cute::_256, 4, 4, cute::_128, 3, kTmaB, cute::_64>;
using CfgTb64N256K128G2 = ConfigUmmaE4M3Ws<cute::_256, 5, 4, cute::_128, 2, kTmaB, cute::_64>;  // s6 exceeds smem
using CfgTb64N128K128G2 = ConfigUmmaE4M3Ws<cute::_128, 6, 4, cute::_128, 2, kTmaB, cute::_64>;
using CfgTb64N64K64G4 = ConfigUmmaE4M3Ws<cute::_64, 8, 2, cute::_64, 4, kTmaB, cute::_64>;
using CfgTb64N32K32G4 = ConfigUmmaE4M3Ws<cute::_32, 8, 2, cute::_32, 4, kTmaB, cute::_64>;

extern const registry::KernelDesc kUmmaE4M3Kernels[] = {
    describe<CfgWsN64S3>("e4m3_sm101ws_128x64x64_s3",
                         &launch_umma<CfgWsN64S3>),
    describe<CfgWsN64S3L8>("e4m3_sm101ws8_128x64x64_s3",
                           &launch_umma<CfgWsN64S3L8>),
    describe<CfgWsG2>("e4m3_sm101ws_128x64x64_s3_g2", &launch_umma<CfgWsG2>),
    describe<CfgWsG3>("e4m3_sm101ws_128x64x64_s3_g3", &launch_umma<CfgWsG3>),
    describe<CfgWsG4S4>("e4m3_sm101ws_128x64x64_s4_g4", &launch_umma<CfgWsG4S4>),
    describe<CfgWsK128>("e4m3_sm101ws_128x64x128_s3", &launch_umma<CfgWsK128>),
    describe<CfgWsK128G2>("e4m3_sm101ws_128x64x128_s3_g2",
                          &launch_umma<CfgWsK128G2>),
    describe<CfgWsN128G2>("e4m3_sm101ws_128x128x64_s3_g2",
                          &launch_umma<CfgWsN128G2>),
    describe<CfgWsN256G2>("e4m3_sm101ws_128x256x64_s3_g2",
                          &launch_umma<CfgWsN256G2>),
    describe<CfgWsN256K128G2>("e4m3_sm101ws_128x256x128_s3_g2",
                              &launch_umma<CfgWsN256K128G2>),
    describe<CfgTbN64K64G2>("e4m3_sm101tb_128x64x64_s6_g2", &launch_umma<CfgTbN64K64G2>),
    describe<CfgTbN64K64G4>("e4m3_sm101tb_128x64x64_s8_g4", &launch_umma<CfgTbN64K64G4>),
    describe<CfgTbN128K128G2>("e4m3_sm101tb_128x128x128_s4_g2",
                              &launch_umma<CfgTbN128K128G2>),
    describe<CfgTbN256K128G2>("e4m3_sm101tb_128x256x128_s4_g2",
                              &launch_umma<CfgTbN256K128G2>),
    describe<CfgTbN256K128G3>("e4m3_sm101tb_128x256x128_s4_g3",
                              &launch_umma<CfgTbN256K128G3>),
    describe<CfgTbN32K32G4>("e4m3_sm101tb_128x32x32_s8_g4", &launch_umma<CfgTbN32K32G4>),
    describe<CfgWsG3S4>("e4m3_sm101ws_128x64x64_s4_g3", &launch_umma<CfgWsG3S4>),
    describe<CfgWsG3S6>("e4m3_sm101ws_128x64x64_s6_g3", &launch_umma<CfgWsG3S6>),
    describe<CfgWsG4S8>("e4m3_sm101ws_128x64x64_s8_g4", &launch_umma<CfgWsG4S8>),
    describe<CfgTb64N256K128G3>("e4m3_sm101tb_64x256x128_s4_g3",
                                &launch_umma<CfgTb64N256K128G3>),
    describe<CfgTb64N256K128G2>("e4m3_sm101tb_64x256x128_s5_g2",
                                &launch_umma<CfgTb64N256K128G2>),
    describe<CfgTb64N128K128G2>("e4m3_sm101tb_64x128x128_s6_g2",
                                &launch_umma<CfgTb64N128K128G2>),
    describe<CfgTb64N64K64G4>("e4m3_sm101tb_64x64x64_s8_g4", &launch_umma<CfgTb64N64K64G4>),
    describe<CfgTb64N32K32G4>("e4m3_sm101tb_64x32x32_s8_g4", &launch_umma<CfgTb64N32K32G4>),
};
extern const std::size_t kUmmaE4M3KernelCount =
    sizeof(kUmmaE4M3Kernels) / sizeof(kUmmaE4M3Kernels[0]);

}  // namespace t4sparse::conv::detail
