// SPDX-License-Identifier: Apache-2.0
//
// Submanifold rulebook construction.
//
// Produces the pairs of spconv's get_indice_pairs_implicit_gemm for submanifold
// layers, directly in the layout the convolution reads: rows in mask-sorted
// order, padded to kPadRows, one tap per row, -1 for an absent neighbour.
//
// Three conventions follow spconv's calc_subm_conv_indices_mask:
//
//   1. padding is (ksize/2)*dilation regardless of the requested padding, so
//      the neighbourhood is centred;
//   2. spconv queries only the first kv/2 + 1 offsets, bounds-testing the
//      neighbour, and fills the upper half by mirror writes. Evaluating every
//      tap directly gives the same set if an upper-half tap bounds-tests the
//      row's own coordinate and looks the neighbour's key up whether or not it
//      is in range, since an out-of-range coordinate packs to the same aliased
//      key it was inserted under;
//   3. the centre tap is an unconditional identity, with no bounds test and no
//      table lookup.
//
// The coordinate key is spconv's shape-packed linear index, which aliases once
// a coordinate reaches the spatial shape, as floor-divided pooling produces.
// The aliasing is reproduced so both rulebooks agree; where two points share a
// key but not a coordinate, pairs at that key can differ from spconv's, and the
// conformance tests bound the difference by the collision count.
//
// Lookups are latency-bound random sector reads, so the lower-half taps are
// looked up once per point and mirrored to the upper half. The intermediate is
// point-major, a point's taps in one 128-byte run, so the mirror writes and the
// final gather touch four sectors per point rather than 27; each point writes
// its own run before the mirror writes land, so no fill pass is needed.
#include <cub/cub.cuh>

#include <cstdio>

#include "t4sparse/index.hpp"

namespace t4sparse::index {
namespace {

using Key = std::uint64_t;
constexpr Key kEmptyKey = ~Key{0};
constexpr int kBlock = 256;

__host__ __device__ inline std::size_t table_capacity(std::int32_t num_in) {
  std::size_t cap = 1;
  while (cap < static_cast<std::size_t>(num_in) * 2) cap <<= 1;
  return cap < 1024 ? 1024 : cap;
}

__device__ inline Key hash_key(Key k) {  // splitmix64 finaliser
  k ^= k >> 33;
  k *= 0xff51afd7ed558ccdULL;
  k ^= k >> 33;
  k *= 0xc4ceb9fe1a85ec53ULL;
  k ^= k >> 33;
  return k;
}

/// spconv's layout_npq: ((batch * D0 + d0) * D1 + d1) * D2 + d2.
__device__ inline Key pack(const std::int32_t* c, const std::int32_t (&dims)[3]) {
  Key k = static_cast<Key>(c[0]);
  for (int d = 0; d < 3; ++d)
    k = k * static_cast<Key>(dims[d]) + static_cast<Key>(c[d + 1]);
  return k;
}

/// Problem shape, passed by value as a kernel argument so it is valid on any stream.
struct Problem {
  std::int32_t dims[3];
  std::int32_t ksize[3];
  std::int32_t dilation[3];
};

/// One 16-byte slot per entry, key and value together, so a lookup touches one
/// sector. Colliding keys keep the lowest row index, which is reproducible where
/// spconv's choice depends on the insert race.
struct Slot {
  Key key;
  std::int32_t val;
  std::int32_t pad;
};

struct Table {
  Slot* slots;
  std::size_t mask;  // capacity - 1

  __device__ void insert(Key key, std::int32_t value) const {
    std::size_t s = hash_key(key) & mask;
    for (;;) {
      const Key prev = atomicCAS(reinterpret_cast<unsigned long long*>(&slots[s].key),
                                 static_cast<unsigned long long>(kEmptyKey),
                                 static_cast<unsigned long long>(key));
      if (prev == kEmptyKey || prev == key) {
        atomicMin(&slots[s].val, value);
        return;
      }
      s = (s + 1) & mask;
    }
  }
  __device__ std::int32_t lookup(Key key) const {
    std::size_t s = hash_key(key) & mask;
    for (;;) {
      const Slot e = *reinterpret_cast<const Slot*>(
          __builtin_assume_aligned(&slots[s], 16));
      if (e.key == key) return e.val;
      if (e.key == kEmptyKey) return -1;
      s = (s + 1) & mask;
    }
  }
};

__global__ void clear_table(Table t, std::size_t capacity) {
  for (std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
       i < capacity; i += std::size_t(gridDim.x) * blockDim.x)
    t.slots[i] = Slot{kEmptyKey, 0x7fffffff, 0};  // atomicMin sentinel
}

__global__ void build_table(Table t, const std::int32_t* coords, std::int32_t n,
                            Problem p) {
  for (std::int32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * blockDim.x)
    t.insert(pack(coords + i * 4, p.dims), i);
}

/// The input row that lower-half tap `k` of the point at `c` gathers from, or
/// -1: the neighbour's coordinate must be in range (convention 2), then one
/// lookup -- a single dependent round trip.
__device__ inline std::int32_t neighbour(const Table& t, const std::int32_t* c, int k,
                                         const Problem& p) {
  std::int32_t nb[4] = {c[0], c[1], c[2], c[3]};
  bool ok = true;
  std::int32_t rem = k;
  for (int d = 2; d >= 0; --d) {
    nb[d + 1] += (rem % p.ksize[d] - p.ksize[d] / 2) * p.dilation[d];
    rem /= p.ksize[d];
    ok &= (nb[d + 1] >= 0) & (nb[d + 1] < p.dims[d]);
  }
  return ok ? t.lookup(pack(nb, p.dims)) : -1;
}

/// Sixteen lanes per point: 13 lower-half lookups fill them better than a whole
/// warp, which matters because the lookups are latency-bound, and two taps per
/// lane cover 27.
constexpr int kLanes = 16;
constexpr int kPointsPerBlock = kBlock / kLanes;
/// Ints per point in the intermediate: kernel_volume <= 32 rounded to four
/// aligned sectors, read as one 8-byte pair per lane.
constexpr int kRun = 32;

__device__ inline std::int32_t block_point(std::int32_t& lane) {
  lane = threadIdx.x % kLanes;
  return blockIdx.x * kPointsPerBlock + threadIdx.x / kLanes;
}

/// Pass one: lower-half lanes look their neighbour up, the centre is the
/// identity, upper-half slots get the -1 the mirror pass may overwrite.
__global__ void query_taps(Table t, const std::int32_t* coords, std::int32_t n,
                           std::int32_t kv, Problem p, std::int32_t* nat) {
  std::int32_t lane;
  const std::int32_t i = block_point(lane);
  if (i >= n) return;
  for (int tap = lane; tap < kRun; tap += kLanes) {
    std::int32_t v = -1;
    if (tap == kv / 2) v = i;
    else if (tap < kv / 2) v = neighbour(t, coords + i * 4, tap, p);
    nat[std::int64_t(i) * kRun + tap] = v;
  }
}

/// spconv's mirror writes: a pair found from `out` under tap k is also the pair
/// of `in` under the opposite tap. Its own kernel so that every point's -1 run
/// is in place before anyone writes into it.
__global__ void mirror_taps(std::int32_t n, std::int32_t kv, std::int32_t* nat) {
  std::int32_t lane;
  const std::int32_t out = block_point(lane);
  if (out >= n || lane >= kv / 2) return;
  const std::int32_t in = nat[std::int64_t(out) * kRun + lane];
  if (in >= 0) nat[std::int64_t(in) * kRun + (kv - 1 - lane)] = out;
}

/// Every point's tap mask, from its run, and the identity the sort permutes.
__global__ void point_masks(const std::int32_t* nat, std::int32_t n, std::int32_t kv,
                            std::uint32_t* mask, std::int32_t* iota) {
  std::int32_t lane;
  const std::int32_t i = block_point(lane);
  if (i >= n) return;
  const int2 v = reinterpret_cast<const int2*>(nat + std::int64_t(i) * kRun)[lane];
  std::uint32_t bits = (v.x >= 0 ? 1u << (2 * lane) : 0u) | (v.y >= 0 ? 1u << (2 * lane + 1) : 0u);
  const unsigned half = 0xffffu << (kLanes * ((threadIdx.x / kLanes) % 2));
  bits = __reduce_or_sync(half, bits);
  if (lane == 0) {
    mask[i] = bits;
    iota[i] = i;
  }
}

/// The kernel's table: one block per tile of kMaskRows sorted rows, sixteen
/// lanes per row reading the point's run as 8-byte pairs, a shared-memory
/// transpose so the stores are coalesced along the row dimension the table is
/// laid out in, and the tile mask as the OR of it all.
constexpr int kRowBlock = kMaskRows * kLanes;
__global__ void kernel_pairs(const std::int32_t* nat, const std::int32_t* argsort,
                             std::int32_t n, std::int32_t padded, std::int32_t kv,
                             std::int32_t* pairs_kernel, std::uint32_t* tile_mask) {
  __shared__ std::int32_t tile[kRun][kMaskRows + 1];  // [tap][row]; +1 keeps lanes off one bank
  __shared__ std::uint32_t bits;
  const int lane = threadIdx.x % kLanes, r = threadIdx.x / kLanes;
  const std::int32_t row0 = blockIdx.x * kMaskRows;
  if (threadIdx.x == 0) bits = 0;
  __syncthreads();
  const std::int32_t m = row0 + r;
  const std::int32_t src = m < n ? argsort[m] : -1;
  int2 v{-1, -1};
  if (src >= 0) v = reinterpret_cast<const int2*>(nat + std::int64_t(src) * kRun)[lane];
  tile[2 * lane][r] = v.x;
  tile[2 * lane + 1][r] = v.y;
  const std::uint32_t got =
      (v.x >= 0 ? 1u << (2 * lane) : 0u) | (v.y >= 0 ? 1u << (2 * lane + 1) : 0u);
  const unsigned half = 0xffffu << (kLanes * ((threadIdx.x / kLanes) % 2));
  const std::uint32_t row_bits = __reduce_or_sync(half, got);
  if (lane == 0) atomicOr(&bits, row_bits);
  __syncthreads();
  for (int i = threadIdx.x; i < kv * kMaskRows; i += kRowBlock)
    pairs_kernel[std::int64_t(i / kMaskRows) * padded + row0 + i % kMaskRows] =
        tile[i / kMaskRows][i % kMaskRows];
  if (threadIdx.x == 0) tile_mask[blockIdx.x] = bits;
}

}  // namespace

// --- workspace layout --------------------------------------------------------
namespace {
struct Layout {
  std::size_t table, nat, sort_keys_out, sort_vals_in, cub_temp;
  std::size_t cub_bytes, total, capacity;
};

inline std::size_t align_up(std::size_t v, std::size_t a = 256) {
  return (v + a - 1) / a * a;
}

Layout plan(std::int32_t num_in, std::int32_t kv) {
  Layout l{};
  l.capacity = table_capacity(num_in);
  const std::size_t n = static_cast<std::size_t>(num_in);
  std::size_t off = 0;
  l.table = off;           off = align_up(off + l.capacity * sizeof(Slot));
  l.nat = off;             off = align_up(off + n * std::size_t(kRun) * sizeof(std::int32_t));
  l.sort_keys_out = off;   off = align_up(off + n * sizeof(std::uint32_t));
  l.sort_vals_in = off;    off = align_up(off + n * sizeof(std::int32_t));
  l.cub_bytes = 0;
  cub::DeviceRadixSort::SortPairs(nullptr, l.cub_bytes,
                                  static_cast<const std::uint32_t*>(nullptr),
                                  static_cast<std::uint32_t*>(nullptr),
                                  static_cast<const std::int32_t*>(nullptr),
                                  static_cast<std::int32_t*>(nullptr),
                                  num_in > 0 ? num_in : 1);
  l.cub_temp = off;        off = align_up(off + l.cub_bytes);
  l.total = off;
  return l;
}

inline std::int32_t grid_for(std::int64_t n) {
  const std::int64_t g = (n + kBlock - 1) / kBlock;
  return static_cast<std::int32_t>(g < 1 ? 1 : (g > 65535 ? 65535 : g));
}

}  // namespace

std::size_t workspace_size(const ConvSpec& spec, std::int32_t num_in) noexcept {
  if (num_in <= 0 || !spec.submanifold) return 0;
  return plan(num_in, spec.kernel_volume()).total;
}

Extents extents(const ConvSpec& spec, std::int32_t num_in,
                std::int32_t tile_m) noexcept {
  Extents e;
  const std::size_t n = static_cast<std::size_t>(num_in);
  e.point_mask = n;
  e.mask_argsort = n;
  // Pad to the coarsest tile any kernel uses, mask at the finest; see kMaskRows.
  e.padded_m = tile_m > 0 ? padded_rows(num_in) : 0;
  e.tile_mask = tile_m > 0 ? static_cast<std::size_t>(e.padded_m / tile_m) : 0;
  e.pairs_kernel = static_cast<std::size_t>(e.padded_m) *
                   static_cast<std::size_t>(spec.kernel_volume());
  return e;
}

Status build(const ConvSpec& spec, Span<const std::int32_t> coords,
             std::int32_t num_in, std::int32_t tile_m, Rulebook& out,
             Workspace ws, cudaStream_t stream) noexcept {
  if (!spec.submanifold) return Status::kNotImplemented;
  if (num_in <= 0 || tile_m <= 0 || kPadRows % tile_m != 0 || coords.data == nullptr)
    return Status::kInvalidArgument;

  const std::int32_t kv = spec.kernel_volume();
  if (kv > 32 || kv % 2 == 0) return Status::kInvalidArgument;  // mask is a uint32

  const Extents ext = extents(spec, num_in, tile_m);
  if (out.point_mask.size < ext.point_mask || out.mask_argsort.size < ext.mask_argsort ||
      out.tile_mask.size < ext.tile_mask || out.pairs_kernel.data == nullptr ||
      out.pairs_kernel.size < ext.pairs_kernel)
    return Status::kInvalidArgument;

  const Layout l = plan(num_in, kv);
  if (ws.size < l.total || ws.data == nullptr) return Status::kWorkspaceTooSmall;

  auto* base = reinterpret_cast<std::byte*>(ws.data);
  Table table{reinterpret_cast<Slot*>(base + l.table), l.capacity - 1};
  auto* sorted_mask = reinterpret_cast<std::uint32_t*>(base + l.sort_keys_out);
  auto* iota_buf = reinterpret_cast<std::int32_t*>(base + l.sort_vals_in);

  Problem prob{};
  for (int d = 0; d < 3; ++d) {
    prob.dims[d] = spec.spatial_shape[d];
    prob.ksize[d] = spec.kernel[d];
    prob.dilation[d] = spec.dilation[d];
  }

  auto* nat = reinterpret_cast<std::int32_t*>(base + l.nat);
  // Sixteen lanes per point, no grid stride: the block count is exact, not clamped.
  const int point_grid = (num_in + kPointsPerBlock - 1) / kPointsPerBlock;
  clear_table<<<grid_for(static_cast<std::int64_t>(l.capacity)), kBlock, 0, stream>>>(
      table, l.capacity);
  build_table<<<grid_for(num_in), kBlock, 0, stream>>>(table, coords.data, num_in, prob);
  query_taps<<<point_grid, kBlock, 0, stream>>>(table, coords.data, num_in, kv, prob, nat);
  mirror_taps<<<point_grid, kBlock, 0, stream>>>(num_in, kv, nat);
  point_masks<<<point_grid, kBlock, 0, stream>>>(nat, num_in, kv, out.point_mask.data, iota_buf);
  std::size_t cub_bytes = l.cub_bytes;
  if (cub::DeviceRadixSort::SortPairs(base + l.cub_temp, cub_bytes,
                                      out.point_mask.data, sorted_mask, iota_buf,
                                      out.mask_argsort.data, num_in, 0, kv,
                                      stream) != cudaSuccess)
    return Status::kCudaError;
  kernel_pairs<<<ext.padded_m / kMaskRows, kRowBlock, 0, stream>>>(
      nat, out.mask_argsort.data, num_in, ext.padded_m, kv, out.pairs_kernel.data,
      out.tile_mask.data);

  out.num_in = num_in;
  out.num_out = num_in;  // submanifold preserves the point set
  out.kernel_volume = kv;
  out.tile_m = tile_m;
  out.num_tiles = static_cast<std::int32_t>(ext.tile_mask);
  out.padded_m = ext.padded_m;
  return cudaPeekAtLastError() == cudaSuccess ? Status::kSuccess : Status::kCudaError;
}

}  // namespace t4sparse::index
