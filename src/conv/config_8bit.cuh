// SPDX-License-Identifier: Apache-2.0
//
// 8-bit mma.sync kernel configurations, shared by fp8 (e4m3) and int8. With one
// byte per element the MMA reduces 32 elements per instruction, a 128-bit
// cp.async carries 16 values, and a 64-byte swizzle row spans 64 columns.
// CUTLASS's k32 8-bit atoms share their fragment layouts, so the two types
// differ only in what Mma8Bit carries.
#pragma once

#include <cute/arch/mma_sm80.hpp>
#include <cute/arch/mma_sm89.hpp>
#include <cute/atom/mma_traits_sm80.hpp>
#include <cute/atom/mma_traits_sm89.hpp>
#include <cute/atom/mma_traits_sm90_gmma.hpp>
#include <cute/tensor.hpp>
#include <cutlass/numeric_types.h>

#include <cstdint>

#include "t4sparse/types.hpp"

#include "masked_mma_sm80.hpp"

namespace t4sparse::conv::detail {

using namespace cute;

/// MMA atom, accumulator, data type and minimum architecture of an 8-bit element.
template <class Element>
struct Mma8Bit;

template <>
struct Mma8Bit<cutlass::float_e4m3_t> {
  using Atom = SM89_16x8x32_F32E4M3E4M3F32_TN;
  using Acc = float;
  static constexpr DataType kDataType = DataType::kE4M3;
  static constexpr int kMinArch = 89;
};

/// int8 accumulates exactly in int32; the epilogue converts to float (exact below
/// 2^24) before applying alpha * channel_scale[n] * acc + bias, with alpha
/// carrying both operand scales. This is spconv's int8 formula.
template <>
struct Mma8Bit<std::int8_t> {
  using Atom = SM80_16x8x32_S32S8S8S32_TN;
  using Acc = std::int32_t;
  static constexpr DataType kDataType = DataType::kS8;
  /// Ampere has the int8 `mma.sync` shape and cp.async.
  static constexpr int kMinArch = 80;
};

/// 8-bit at TileK = 64, one 64-byte swizzle row. Needs c_in % 64 == 0;
/// Config8BitNarrow serves 32-channel layers.
template <class Element_, class TileN_, int Stages_ = 3>
struct Config8Bit {
  using Element = Element_;
  using Mma = Mma8Bit<Element_>;
  /// 8-bit in, fp16 out: the epilogue applies the scales, so it performs the
  /// dequantization that TensorRT expects a plugin to absorb.
  using ElementOut = cutlass::half_t;
  using ElementAcc = typename Mma::Acc;
  using TileM = _128;
  using TileN = TileN_;
  using TileK = _64;
  /// Pipeline depth. Three fits under 48 KB; deeper uses the dynamic shared
  /// memory opt-in that launch() performs.
  static constexpr int kStages = Stages_;
  static constexpr int kThreads = 128;
  /// Blocks per SM to allocate registers for; see Config16Bit::kMinBlocks.
  static constexpr int kMinBlocks = 3;
  static constexpr DataType kDataType = Mma::kDataType;
  static constexpr int kMinArch = Mma::kMinArch;
  /// No upper bound: later architectures keep `mma.sync` and cp.async.
  static constexpr int kMaxArch = 0;

  using TiledMma = TiledMMA<MMA_Atom<typename Mma::Atom>, Layout<Shape<_2, _2, _1>>,
                            Tile<_32, _32, _32>>;

  // 128 threads x 16 bytes = one 32x64 slab of a K-major operand per step.
  using GmemCopy = decltype(make_tiled_copy(
      Copy_Atom<SM80_CP_ASYNC_CACHEALWAYS<uint128_t>, Element>{},
      Layout<Shape<_32, _4>, Stride<_4, _1>>{}, Layout<Shape<_1, _16>>{}));
  using GmemCopyA = decltype(make_tiled_copy(
      Copy_Atom<SM80_CP_ASYNC_CACHEALWAYS_ZFILL<uint128_t>, Element>{},
      Layout<Shape<_32, _4>, Stride<_4, _1>>{}, Layout<Shape<_1, _16>>{}));

  // CUTLASS's K-major SW64 atom; for a two-byte element it equals the 16-bit
  // configuration's Swizzle<2,3,3> over 8x32.
  using SmemAtom = UMMA::Layout_K_SW64_Atom<Element>;
  using SmemCopyAtom = Copy_Atom<SM75_U32x4_LDSM_N, Element>;

  using Mainloop =
      MaskedMmaSm80<kStages, Shape<TileM, TileN, TileK>, Element, Underscore,
                    Element, Underscore, TiledMma, GmemCopyA, SmemAtom,
                    SmemCopyAtom, cute::identity, GmemCopy, SmemAtom,
                    SmemCopyAtom, cute::identity>;
};

/// 8-bit at TileK = 32 for c_in >= 32. The mainloop's prologue and drain cost a
/// fixed two K-tiles, and TileK = 32 spreads that over twice as many K-tiles as
/// TileK = 64, which helps where the kernel is latency-bound, as on Thor.
/// The 32-byte smem row uses the SW32 atom; A is 128x32 in two copy passes, B
/// 64x32 in one.
template <class Element_, class TileN_>
struct Config8BitK32 {
  using Element = Element_;
  using Mma = Mma8Bit<Element_>;
  using ElementOut = cutlass::half_t;
  using ElementAcc = typename Mma::Acc;
  using TileM = _128;
  using TileN = TileN_;
  using TileK = _32;
  static constexpr int kStages = 3;
  static constexpr int kThreads = 128;
  /// Blocks per SM to allocate registers for; see Config16Bit::kMinBlocks.
  static constexpr int kMinBlocks = 3;
  static constexpr DataType kDataType = Mma::kDataType;
  static constexpr int kMinArch = Mma::kMinArch;
  /// No upper bound: later architectures keep `mma.sync` and cp.async.
  static constexpr int kMaxArch = 0;

  using TiledMma = TiledMMA<MMA_Atom<typename Mma::Atom>, Layout<Shape<_2, _2, _1>>,
                            Tile<_32, _32, _32>>;

  // 128 threads x 16 bytes = a 64x32 slab, so two passes over A and one over B.
  using GmemCopyA = decltype(make_tiled_copy(
      Copy_Atom<SM80_CP_ASYNC_CACHEALWAYS_ZFILL<uint128_t>, Element>{},
      Layout<Shape<_64, _2>, Stride<_2, _1>>{}, Layout<Shape<_1, _16>>{}));
  using GmemCopyB = decltype(make_tiled_copy(
      Copy_Atom<SM80_CP_ASYNC_CACHEALWAYS<uint128_t>, Element>{},
      Layout<Shape<_64, _2>, Stride<_2, _1>>{}, Layout<Shape<_1, _16>>{}));

  using SmemAtom = UMMA::Layout_K_SW32_Atom<Element>;
  using SmemCopyAtom = Copy_Atom<SM75_U32x4_LDSM_N, Element>;

  using Mainloop =
      MaskedMmaSm80<kStages, Shape<TileM, TileN, TileK>, Element, Underscore,
                    Element, Underscore, TiledMma, GmemCopyA, SmemAtom,
                    SmemCopyAtom, cute::identity, GmemCopyB, SmemAtom,
                    SmemCopyAtom, cute::identity>;
};

/// 8-bit for c_in = c_out = 32. TileK = 32 has three costs:
///
///   * the 32-byte smem row admits only the SW32 atom, which leaves some bank
///     conflicts on the smem-to-register path;
///   * TileK equals the MMA's K, so there is one k_block per K-tile and the
///     ldmatrix latency is not hidden behind an MMA; global loads still overlap;
///   * a 32x32 B tile is too small for 128 threads at 128 bits each, so B uses
///     64-bit accesses.
///
/// Five stages fit in 25.6 KB and pipeline the gathered A operand's irregular
/// latency.
template <class Element_>
struct Config8BitNarrow {
  using Element = Element_;
  using Mma = Mma8Bit<Element_>;
  using ElementOut = cutlass::half_t;  ///< see Config8Bit
  using ElementAcc = typename Mma::Acc;
  using TileM = _128;
  using TileN = _32;
  using TileK = _32;
  static constexpr int kStages = 5;
  static constexpr int kThreads = 128;
  /// Blocks per SM to allocate registers for; see Config16Bit::kMinBlocks.
  static constexpr int kMinBlocks = 3;
  static constexpr DataType kDataType = Mma::kDataType;
  static constexpr int kMinArch = Mma::kMinArch;
  /// No upper bound: later architectures keep `mma.sync` and cp.async.
  static constexpr int kMaxArch = 0;

  using TiledMma = TiledMMA<MMA_Atom<typename Mma::Atom>, Layout<Shape<_2, _2, _1>>,
                            Tile<_32, _32, _32>>;

  // A: 128 threads x 16 bytes = a 64x32 slab, so two passes over a 128x32 tile.
  using GmemCopyA = decltype(make_tiled_copy(
      Copy_Atom<SM80_CP_ASYNC_CACHEALWAYS_ZFILL<uint128_t>, Element>{},
      Layout<Shape<_64, _2>, Stride<_2, _1>>{}, Layout<Shape<_1, _16>>{}));
  // B: the 32x32 tile is 1024 elements, 8 per thread in one pass; a 16-byte copy
  // would cover twice the tile.
  using GmemCopyB = decltype(make_tiled_copy(
      Copy_Atom<SM80_CP_ASYNC_CACHEALWAYS<uint64_t>, Element>{},
      Layout<Shape<_32, _4>, Stride<_4, _1>>{}, Layout<Shape<_1, _8>>{}));

  using SmemAtom = UMMA::Layout_K_SW32_Atom<Element>;
  using SmemCopyAtom = Copy_Atom<SM75_U32x4_LDSM_N, Element>;

  using Mainloop =
      MaskedMmaSm80<kStages, Shape<TileM, TileN, TileK>, Element, Underscore,
                    Element, Underscore, TiledMma, GmemCopyA, SmemAtom,
                    SmemCopyAtom, cute::identity, GmemCopyB, SmemAtom,
                    SmemCopyAtom, cute::identity>;
};

// Names used by the instantiation units.
template <class TileN_, int Stages_ = 3>
using ConfigE4M3 = Config8Bit<cutlass::float_e4m3_t, TileN_, Stages_>;
template <class TileN_>
using ConfigE4M3K32 = Config8BitK32<cutlass::float_e4m3_t, TileN_>;
using ConfigE4M3Narrow = Config8BitNarrow<cutlass::float_e4m3_t>;

template <class TileN_, int Stages_ = 3>
using ConfigS8 = Config8Bit<std::int8_t, TileN_, Stages_>;
template <class TileN_>
using ConfigS8K32 = Config8BitK32<std::int8_t, TileN_>;
using ConfigS8Narrow = Config8BitNarrow<std::int8_t>;

}  // namespace t4sparse::conv::detail
