// SPDX-License-Identifier: Apache-2.0
//
// Kernel configurations for `tcgen05.mma` (the sm_100 family), for every element
// type. They share TileM, the gathered A operand, the cp.async copies and the
// swizzle atoms with the mma.sync configurations, and differ in three ways:
//
//   * TiledMma is a single-thread MMA whose atom covers the whole tile, so
//     `size(TiledMma{})` is 1;
//   * there is no SmemCopyAtom: the MMA reads shared memory directly;
//   * the accumulator is in tensor memory, which the kernel allocates and the
//     epilogue reads with a TMEM_LOAD atom.
#pragma once

// cute/tensor.hpp first: the sm100 headers below use cute::cast_smem_ptr_to_uint
// without including cute/arch/util.hpp, which declares it.
#include <cute/tensor.hpp>

#include <cute/arch/mma_sm100_umma.hpp>
#include <cute/atom/copy_traits_sm100.hpp>
#include <cute/atom/mma_traits_sm100.hpp>
#include <cutlass/numeric_types.h>

#include <cstdint>

#include "t4sparse/types.hpp"

#include "masked_mma_sm100_ws.hpp"

namespace t4sparse::conv::detail {

using namespace cute;

/// Swizzle atom for a K-tile row, chosen by the row's size in bytes.
template <class Element, int TileK>
using UmmaSmemAtom = cute::conditional_t<
    (TileK * int(sizeof(Element)) >= 128), UMMA::Layout_K_SW128_Atom<Element>,
    cute::conditional_t<(TileK * int(sizeof(Element)) >= 64),
                        UMMA::Layout_K_SW64_Atom<Element>,
                        UMMA::Layout_K_SW32_Atom<Element>>>;

/// tcgen05 MMA atom, accumulator, output type and registry dtype of an element
/// type: kind::f8f6f4 for fp8, kind::f16 for fp16 and bf16, kind::i8 for int8.
template <class Element, int M, int N>
struct UmmaTraits;
template <int M, int N>
struct UmmaTraits<cutlass::float_e4m3_t, M, N> {
  using Atom = SM100_MMA_F8F6F4_SS<cutlass::float_e4m3_t, cutlass::float_e4m3_t, float, M, N,
                                   UMMA::Major::K, UMMA::Major::K>;
  using Acc = float;
  using ElementOut = cutlass::half_t;  ///< see ConfigE4M3 in config_8bit.cuh
  static constexpr DataType kDataType = DataType::kE4M3;
};
template <int M, int N>
struct UmmaTraits<cutlass::half_t, M, N> {
  using Atom = SM100_MMA_F16BF16_SS<cutlass::half_t, cutlass::half_t, float, M, N,
                                    UMMA::Major::K, UMMA::Major::K>;
  using Acc = float;
  using ElementOut = cutlass::half_t;
  static constexpr DataType kDataType = DataType::kF16;
};
template <int M, int N>
struct UmmaTraits<cutlass::bfloat16_t, M, N> {
  using Atom = SM100_MMA_F16BF16_SS<cutlass::bfloat16_t, cutlass::bfloat16_t, float, M, N,
                                    UMMA::Major::K, UMMA::Major::K>;
  using Acc = float;
  using ElementOut = cutlass::bfloat16_t;
  static constexpr DataType kDataType = DataType::kBF16;
};
/// int8 accumulates in int32 and converts to float before scaling, so it matches
/// the mma.sync int8 kernels bit for bit. There is no saturation: int32 holds
/// 133,000 full-scale 127 x 127 products, c_in up to about 4,900 at 27 taps.
template <int M, int N>
struct UmmaTraits<std::int8_t, M, N> {
  using Atom = SM100_MMA_S8_SS<std::int8_t, std::int8_t, std::int32_t, M, N, UMMA::Major::K,
                               UMMA::Major::K>;
  using Acc = std::int32_t;
  using ElementOut = cutlass::half_t;
  static constexpr DataType kDataType = DataType::kS8;
};

/// Warp-specialized tcgen05 configuration. The thread count comes from the
/// mainloop: the load groups, one MMA warp and 128 epilogue threads.
///
///   * `LoadWarps_`: warps per load group, splitting the tile's rows;
///   * `Groups_`: load groups, each taking every Groups_-th K-tile
///     (MaskedMmaSm100Ws);
///   * `TileK_`: in elements; larger means fewer K-tiles and a 128-byte row the
///     SW128 swizzle; needs c_in % TileK == 0;
///   * `TileN_`: up to 256; the accumulator is in tensor memory, so a wide tile
///     costs no registers and re-fetches the gathered A operand fewer times;
///   * `Mode_`: how the load role moves bytes (LoadMode);
///   * `TileM_`: 128 or 64. A 64-row accumulator occupies 16 datapaths per
///     subpartition, so its epilogue goes through shared memory. 64-row tiles
///     halve the mask waste and double the tile count, which fills Thor's 20
///     SMs at the widest layers.
template <class Element_, class TileN_, int Stages_ = 3, int LoadWarps_ = 4,
          class TileK_ = _64, int Groups_ = 1, int Mode_ = kCpAsync, class TileM_ = _128>
struct ConfigUmmaWs {
  using Element = Element_;
  using Traits = UmmaTraits<Element, int(TileM_{}), int(TileN_{})>;
  using ElementOut = typename Traits::ElementOut;
  using ElementAcc = typename Traits::Acc;
  using TileM = TileM_;
  static_assert(int(TileM{}) == 128 || int(TileM{}) == 64, "UMMA 1-SM M is 64 or 128");
  using TileN = TileN_;
  using TileK = TileK_;
  static constexpr int kStages = Stages_;
  static constexpr int kGroups = Groups_;
  static constexpr bool kTmaWeights = Mode_ == kTmaB;
  static constexpr int kMinBlocks = 1;  ///< all that fits; see the kernel
  static constexpr DataType kDataType = Traits::kDataType;
  static constexpr int kMinArch = 101;
  static constexpr int kMaxArch = 110;  ///< Thor is sm_110 from CUDA 13 on

  /// Per accumulator buffer; the kernel allocates kAccStages of them.
  static constexpr int kTmemCols = int(TileN{});
  static_assert(kTmemCols >= 32 && (kTmemCols & (kTmemCols - 1)) == 0,
                "tcgen05.alloc takes a power of two, at least 32 columns.");
  static_assert(kTmemCols * 2 <= 512, "Two accumulator buffers must fit tensor memory.");

  using TiledMma = decltype(make_tiled_mma(typename Traits::Atom{}));
  /// Columns per epilogue slice: 32 for TileN >= 128, where 64 spills under
  /// ptxas 13, and 64 below, where 32 spills.
  using EpiN = Int<(int(TileN{}) >= 128 ? 32 : (int(TileN{}) < 64 ? int(TileN{}) : 64))>;
  /// 32dp32b for a 128-row accumulator (one row per thread), 16dp256b for a
  /// 64-row one (two rows per thread), as in CUTLASS's epilogues.
  using TmemLoadAtom = cute::conditional_t<
      int(TileM{}) == 128,
      decltype(TMEM::op_repeater<SM100_TMEM_LOAD_32dp32b1x, int(EpiN{}) * 32>()),
      decltype(TMEM::op_repeater<SM100_TMEM_LOAD_16dp256b1x, int(EpiN{}) * 32>())>;
  /// Layout of one TileM x EpiN accumulator slice, from a TiledMma with N = EpiN.
  using EpiMma = decltype(make_tiled_mma(
      typename UmmaTraits<Element, int(TileM{}), int(EpiN{})>::Atom{}));

  /// Threads per K-tile row at 16 bytes each.
  static constexpr int kThrK = int(TileK{}) * int(sizeof(Element)) / 16;
  static constexpr int kThrM = LoadWarps_ * 32 / kThrK;
  static_assert(int(TileM{}) % kThrM == 0, "the load warps must tile the M dimension");
  static constexpr int kVec = 16 / int(sizeof(Element));
  using GmemCopy = decltype(make_tiled_copy(
      Copy_Atom<SM80_CP_ASYNC_CACHEALWAYS<uint128_t>, Element>{},
      Layout<Shape<Int<kThrM>, Int<kThrK>>, Stride<Int<kThrK>, _1>>{},
      Layout<Shape<_1, Int<kVec>>>{}));
  using GmemCopyA = decltype(make_tiled_copy(
      Copy_Atom<SM80_CP_ASYNC_CACHEALWAYS_ZFILL<uint128_t>, Element>{},
      Layout<Shape<Int<kThrM>, Int<kThrK>>, Stride<Int<kThrK>, _1>>{},
      Layout<Shape<_1, Int<kVec>>>{}));

  using SmemAtom = UmmaSmemAtom<Element, int(TileK{})>;

  using Mainloop = MaskedMmaSm100Ws<kStages, Shape<TileM, TileN, TileK>, Element,
                                    Element, TiledMma, GmemCopyA, SmemAtom,
                                    GmemCopy, SmemAtom, Groups_, Mode_>;

  static constexpr int kThreads = Mainloop::kThreads;
};

template <class TileN_, int Stages_ = 3, int LoadWarps_ = 4, class TileK_ = _64,
          int Groups_ = 1, int Mode_ = kCpAsync, class TileM_ = _128>
using ConfigUmmaE4M3Ws = ConfigUmmaWs<cutlass::float_e4m3_t, TileN_, Stages_, LoadWarps_,
                                      TileK_, Groups_, Mode_, TileM_>;

}  // namespace t4sparse::conv::detail
