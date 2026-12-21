// SPDX-License-Identifier: Apache-2.0
//
// Engine-build-time kernel selection. Candidates compute the same result, so the
// choice affects only speed.
#include "t4sparse/tune.hpp"

#include <cstdint>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <unordered_map>
#include <vector>

#include "t4sparse/device.hpp"
#include "t4sparse/registry.hpp"

namespace t4sparse::tune {
namespace {

constexpr const char* kMagic = "t4sparse-tune-cache";
constexpr int kVersion = 1;

const char* dtype_name(DataType d) {
  switch (d) {
    case DataType::kF32: return "f32";
    case DataType::kF16: return "f16";
    case DataType::kBF16: return "bf16";
    case DataType::kS8: return "s8";
    case DataType::kE4M3: return "e4m3";
  }
  return "?";
}

bool dtype_from_name(const std::string& s, DataType& out) {
  if (s == "f32") { out = DataType::kF32; return true; }
  if (s == "f16") { out = DataType::kF16; return true; }
  if (s == "bf16") { out = DataType::kBF16; return true; }
  if (s == "s8") { out = DataType::kS8; return true; }
  if (s == "e4m3") { out = DataType::kE4M3; return true; }
  return false;
}

struct KeyHash {
  std::size_t operator()(const LayerKey& k) const noexcept {
    std::size_t h = 1469598103934665603ull;
    const auto mix = [&h](std::int64_t v) {
      h ^= static_cast<std::size_t>(v);
      h *= 1099511628211ull;
    };
    mix(static_cast<std::int64_t>(k.dtype));
    mix(k.c_in);
    mix(k.c_out);
    mix(k.kernel_volume);
    mix(k.tile_m);
    mix(k.point_bucket);
    mix(k.arch);
    return h;
  }
};

std::int32_t name_to_id(const std::string& name) {
  const auto t = registry::kernels();
  for (std::size_t i = 0; i < t.size; ++i)
    if (name == t.data[i].name) return static_cast<std::int32_t>(i);
  return -1;
}

}  // namespace

LayerKey LayerKey::make(const ConvSpec& spec, DataType dt, std::int32_t tile_m,
                        std::int32_t num_points, std::int32_t arch) noexcept {
  LayerKey k;
  k.dtype = dt;
  k.c_in = spec.c_in;
  k.c_out = spec.c_out;
  k.kernel_volume = spec.kernel_volume();
  k.tile_m = tile_m;
  k.point_bucket = num_points > 0
                       ? static_cast<std::int32_t>(std::floor(std::log2(
                             static_cast<double>(num_points))))
                       : 0;
  k.arch = arch;
  return k;
}

bool LayerKey::operator==(const LayerKey& o) const noexcept {
  return dtype == o.dtype && c_in == o.c_in && c_out == o.c_out &&
         kernel_volume == o.kernel_volume && tile_m == o.tile_m &&
         point_bucket == o.point_bucket && arch == o.arch;
}

std::string LayerKey::to_string() const {
  std::ostringstream os;
  os << "sm" << arch << ' ' << dtype_name(dtype) << " c_in=" << c_in
     << " c_out=" << c_out << " kv=" << kernel_volume << " tile_m=" << tile_m
     << " pts2=" << point_bucket;
  return os.str();
}

std::int32_t heuristic(const ConvSpec& spec, DataType dt, std::int32_t tile_m,
                       int sm) noexcept {
  return registry::select_default(spec, dt, tile_m, sm);
}

Status measure(const conv::Args& args, const Rulebook& rb, const Options& opts,
               Choice& out, cudaStream_t stream) noexcept {
  std::int32_t ids[registry::kMaxKernels];
  const std::size_t n =
      registry::candidates(args.spec, args.dtype, rb.tile_m, device_sm(), ids,
                           registry::kMaxKernels);
  if (n == 0) return Status::kNoKernelForConfig;

  cudaEvent_t start{}, stop{};
  if (cudaEventCreate(&start) != cudaSuccess) return Status::kCudaError;
  if (cudaEventCreate(&stop) != cudaSuccess) {
    cudaEventDestroy(start);
    return Status::kCudaError;
  }

  // Engine-build time only, so allocating here is fine.
  void* ws_mem = nullptr;
  const std::size_t ws_bytes = conv::workspace_size();
  if (cudaMalloc(&ws_mem, ws_bytes) != cudaSuccess) {
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return Status::kCudaError;
  }
  const Workspace ws{static_cast<std::byte*>(ws_mem), ws_bytes};

  Choice best;
  Status status = Status::kNoKernelForConfig;
  for (std::size_t i = 0; i < n; ++i) {
    conv::Args probe = args;
    probe.kernel_id = ids[i];

    bool usable = true;
    for (int w = 0; w < opts.warmup_iters && usable; ++w)
      usable = conv::implicit_gemm(probe, rb, ws, stream) == Status::kSuccess;
    if (!usable || cudaStreamSynchronize(stream) != cudaSuccess) continue;

    if (cudaEventRecord(start, stream) != cudaSuccess) continue;
    for (int it = 0; it < opts.timed_iters; ++it)
      (void)conv::implicit_gemm(probe, rb, ws, stream);
    if (cudaEventRecord(stop, stream) != cudaSuccess) continue;
    if (cudaEventSynchronize(stop) != cudaSuccess) continue;

    float ms = 0.f;
    if (cudaEventElapsedTime(&ms, start, stop) != cudaSuccess) continue;
    const float us = ms * 1000.f / static_cast<float>(std::max(opts.timed_iters, 1));
    status = Status::kSuccess;
    if (best.kernel_id < 0 || us < best.microseconds) {
      best.kernel_id = ids[i];
      best.microseconds = us;
    }
  }

  cudaFree(ws_mem);
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  out = best;
  return best.kernel_id >= 0 ? Status::kSuccess : status;
}

// --- cache -------------------------------------------------------------------

struct Cache::Impl {
  std::unordered_map<LayerKey, Choice, KeyHash> entries;
};

Cache::Cache() : impl_(std::make_unique<Impl>()) {}
Cache::~Cache() = default;
Cache::Cache(Cache&&) noexcept = default;
Cache& Cache::operator=(Cache&&) noexcept = default;

std::size_t Cache::size() const noexcept { return impl_->entries.size(); }

bool Cache::lookup(const LayerKey& key, Choice& out) const noexcept {
  const auto it = impl_->entries.find(key);
  if (it == impl_->entries.end()) return false;
  out = it->second;
  return true;
}

void Cache::insert(const LayerKey& key, const Choice& choice) {
  impl_->entries[key] = choice;
}

Status Cache::load(const std::string& path) {
  std::ifstream in(path);
  if (!in) return Status::kSuccess;  // no cache yet is a valid starting state

  std::string magic;
  int version = 0;
  if (!(in >> magic >> version) || magic != kMagic || version != kVersion)
    return Status::kInvalidArgument;

  std::string line;
  std::getline(in, line);
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream os(line);
    std::string dt, name;
    LayerKey k;
    Choice c;
    if (!(os >> k.arch >> dt >> k.c_in >> k.c_out >> k.kernel_volume >>
          k.tile_m >> k.point_bucket >> name >> c.microseconds))
      continue;
    if (!dtype_from_name(dt, k.dtype)) continue;
    // Resolve by name: an index from another build may point anywhere.
    c.kernel_id = name_to_id(name);
    if (c.kernel_id < 0) continue;  // kernel no longer compiled in; re-tune
    impl_->entries[k] = c;
  }
  return Status::kSuccess;
}

Status Cache::save(const std::string& path) const {
  std::ofstream f(path);
  if (!f) return Status::kInvalidArgument;
  const auto t = registry::kernels();
  f << kMagic << ' ' << kVersion << '\n';
  f << "# arch dtype c_in c_out kv tile_m pts2 kernel microseconds\n";
  std::vector<std::pair<LayerKey, Choice>> sorted(impl_->entries.begin(),
                                                  impl_->entries.end());
  std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) {
    return std::tie(a.first.arch, a.first.c_in, a.first.c_out, a.first.point_bucket) <
           std::tie(b.first.arch, b.first.c_in, b.first.c_out, b.first.point_bucket);
  });
  for (const auto& [k, c] : sorted) {
    if (c.kernel_id < 0 || static_cast<std::size_t>(c.kernel_id) >= t.size) continue;
    f << k.arch << ' ' << dtype_name(k.dtype) << ' ' << k.c_in << ' ' << k.c_out
      << ' ' << k.kernel_volume << ' ' << k.tile_m << ' ' << k.point_bucket << ' '
      << t.data[c.kernel_id].name << ' ' << c.microseconds << '\n';
  }
  return f.good() ? Status::kSuccess : Status::kInvalidArgument;
}

Status select(const conv::Args& args, const Rulebook& rb, const Options& opts,
              Cache& cache, Choice& out, cudaStream_t stream) noexcept {
  int major = 0, minor = 0;
  cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0);
  cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0);
  const LayerKey key =
      LayerKey::make(args.spec, args.dtype, rb.tile_m, rb.num_out, major * 10 + minor);

  if (cache.lookup(key, out)) return Status::kSuccess;

  const Status st = measure(args, rb, opts, out, stream);
  if (st == Status::kSuccess) {
    cache.insert(key, out);
    return st;
  }

  out.kernel_id = heuristic(args.spec, args.dtype, rb.tile_m, device_sm());
  out.microseconds = 0.f;
  return out.kernel_id >= 0 ? Status::kSuccess : Status::kNoKernelForConfig;
}


namespace {

int popcount32(std::uint32_t w) {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_popcount(w);
#else
  int n = 0;
  for (; w != 0; w &= w - 1) ++n;
  return n;
#endif
}

}  // namespace

Status measure_stats(const Rulebook& rb, RulebookStats& out,
                     cudaStream_t stream) noexcept {
  if (rb.point_mask.data == nullptr || rb.tile_mask.data == nullptr ||
      rb.num_out <= 0 || rb.num_tiles <= 0)
    return Status::kInvalidArgument;

  std::vector<std::uint32_t> pmask, tmask;
  try {
    pmask.resize(static_cast<std::size_t>(rb.num_out));
    tmask.resize(static_cast<std::size_t>(rb.num_tiles));
  } catch (...) {
    return Status::kInvalidArgument;
  }

  if (cudaMemcpyAsync(pmask.data(), rb.point_mask.data, pmask.size() * 4,
                      cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
      cudaMemcpyAsync(tmask.data(), rb.tile_mask.data, tmask.size() * 4,
                      cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
      cudaStreamSynchronize(stream) != cudaSuccess)
    return Status::kCudaError;

  double point_sum = 0.0;
  for (auto w : pmask) point_sum += popcount32(w);

  // Empty tiles are skipped on both sides of this: the mainloop returns
  // immediately for them, so they contribute no work and averaging them in would
  // understate what a live tile costs.
  // The rulebook's mask is at rb.tile_m rows; the statistic is defined at
  // kStatsRows, so OR the words of each kStatsRows-row group first.
  if (rb.tile_m <= 0 || kStatsRows % rb.tile_m != 0) return Status::kInvalidArgument;
  const std::size_t words = static_cast<std::size_t>(kStatsRows / rb.tile_m);
  double tile_sum = 0.0, tile_sq = 0.0;
  std::size_t live = 0;
  for (std::size_t t = 0; t + words <= tmask.size(); t += words) {
    std::uint32_t w = 0;
    for (std::size_t i = 0; i < words; ++i) w |= tmask[t + i];
    const int p = popcount32(w);
    if (p == 0) continue;
    tile_sum += p;
    tile_sq += double(p) * p;
    ++live;
  }
  if (live == 0) return Status::kInvalidArgument;

  const double tile_mean = tile_sum / double(live);
  const double var = tile_sq / double(live) - tile_mean * tile_mean;

  out = RulebookStats{};
  out.point_taps = static_cast<float>(point_sum / double(rb.num_out));
  out.tile_taps = static_cast<float>(tile_mean);
  out.tile_taps_sd = static_cast<float>(var > 0.0 ? std::sqrt(var) : 0.0);
  out.num_out = rb.num_out;
  return Status::kSuccess;
}

}  // namespace t4sparse::tune
