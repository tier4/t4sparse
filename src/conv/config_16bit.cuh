// SPDX-License-Identifier: Apache-2.0
//
// 16-bit mma.sync kernel configurations. The element size fixes the swizzle, the
// LDSM atom and the values per 128-bit cp.async, so configurations are grouped
// by width (8-bit ones in config_8bit.cuh). They hold only types and constants,
// so the registry describes a kernel without instantiating it.
#pragma once

#include <cute/tensor.hpp>
#include <cutlass/numeric_types.h>

#include "t4sparse/types.hpp"

#include "masked_mma_sm80.hpp"

namespace t4sparse::conv::detail {

using namespace cute;

/// 16-bit configuration; fp16 and bf16 differ only in the element type and MMA
/// atom. TileN is 64 or 32, since c_out may be 32.
template <class Element_, class MmaAtom_, DataType kDataType_, class TileN_>
struct Config16Bit {
  using Element = Element_;
  /// Output has the input's type; nothing is quantized.
  using ElementOut = Element_;
  using ElementAcc = float;
  using TileM = _128;
  using TileN = TileN_;
  using TileK = _32;
  static constexpr int kStages = 3;
  static constexpr int kThreads = 128;
  /// Blocks per SM to allocate registers for: three blocks of 128 threads fit
  /// Thor's 64K registers at <= 170 each, and the latency-bound kernel gains
  /// more from the third block than the register cap costs it.
  static constexpr int kMinBlocks = 3;
  static constexpr DataType kDataType = kDataType_;
  static constexpr int kMinArch = 80;
  /// No upper bound: later architectures keep `mma.sync` and cp.async.
  static constexpr int kMaxArch = 0;

  // Tile<_32,_32,_16> is CUTLASS's SM80 fp16 value grouping; it gives each thread
  // enough A values for LDSM x4.
  using TiledMma = TiledMMA<MMA_Atom<MmaAtom_>, Layout<Shape<_2, _2, _1>>,
                            Tile<_32, _32, _16>>;

  // 128 threads x 8 halves = one 32x32 slab of a K-major operand per step.
  using GmemCopy = decltype(make_tiled_copy(
      Copy_Atom<SM80_CP_ASYNC_CACHEALWAYS<uint128_t>, Element>{},
      Layout<Shape<_32, _4>, Stride<_4, _1>>{}, Layout<Shape<_1, _8>>{}));
  // A only: ZFILL writes zeros for a false predicate, so an absent tap needs no
  // gather source and no clear.
  using GmemCopyA = decltype(make_tiled_copy(
      Copy_Atom<SM80_CP_ASYNC_CACHEALWAYS_ZFILL<uint128_t>, Element>{},
      Layout<Shape<_32, _4>, Stride<_4, _1>>{}, Layout<Shape<_1, _8>>{}));

  using SmemAtom = decltype(composition(
      Swizzle<2, 3, 3>{}, Layout<Shape<_8, _32>, Stride<_32, _1>>{}));
  using SmemCopyAtom = Copy_Atom<SM75_U32x4_LDSM_N, Element>;

  using Mainloop =
      MaskedMmaSm80<kStages, Shape<TileM, TileN, TileK>, Element, Underscore,
                    Element, Underscore, TiledMma, GmemCopyA, SmemAtom,
                    SmemCopyAtom, cute::identity, GmemCopy, SmemAtom,
                    SmemCopyAtom, cute::identity>;
};

template <class TileN>
using ConfigF16 = Config16Bit<cutlass::half_t, SM80_16x8x16_F32F16F16F32_TN,
                              DataType::kF16, TileN>;
template <class TileN>
using ConfigBF16 = Config16Bit<cutlass::bfloat16_t, SM80_16x8x16_F32BF16BF16F32_TN,
                               DataType::kBF16, TileN>;

}  // namespace t4sparse::conv::detail
