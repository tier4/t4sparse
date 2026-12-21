// SPDX-License-Identifier: Apache-2.0
//
// Reference data from spconv 2.3.8 (the spconv_cpp packages), through the entry
// points autoware_tensorrt_plugins calls.
//
// Writes, per PTv3 encoder stage: the rulebook (pair_fwd), the split masks, the
// mask argsorts, and the convolution output for fixed pseudo-random features.
// The conformance tests compare against these.

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <spconvlib/spconv/csrc/sparse/all/SpconvOps.h>
#include <spconvlib/spconv/csrc/sparse/alloc/ExternalAllocator.h>
#include <spconvlib/spconv/csrc/sparse/convops/convops/ConvTunerSimple.h>
#include <spconvlib/spconv/csrc/sparse/alloc/StaticAllocator.h>
#include <spconvlib/spconv/csrc/sparse/convops/spops/ConvGemmOps.h>
#include <spconvlib/cumm/conv/main/ConvMainUnitTest.h>

using SpconvOps = spconvlib::spconv::csrc::sparse::all::SpconvOps;
using ExternalAllocator = spconvlib::spconv::csrc::sparse::alloc::ExternalAllocator;
using ConvGemmOps = spconvlib::spconv::csrc::sparse::convops::spops::ConvGemmOps;
using ConvMain = spconvlib::cumm::conv::main::ConvMainUnitTest;
using StaticAllocator = spconvlib::spconv::csrc::sparse::alloc::StaticAllocator;
using ConvTunerSimple = spconvlib::spconv::csrc::sparse::convops::convops::ConvTunerSimple;

namespace {

// Allocates on demand and keeps every tensor alive until the tool exits.
struct OwningAllocator : public ExternalAllocator {
  std::unordered_map<std::string, tv::Tensor> named;
  std::vector<tv::Tensor> anon;

  tv::Tensor keep(std::string name, tv::Tensor t) {
    if (name.empty()) anon.push_back(t);
    else named[name] = t;
    return t;
  }
  tv::Tensor zeros(std::string n, std::vector<int64_t> s, int dt, int dev,
                   std::uintptr_t stream = 0, bool = false, float = 1.0) override {
    return keep(n, tv::zeros(s, tv::DType(dt), dev));
  }
  tv::Tensor empty(std::string n, std::vector<int64_t> s, int dt, int dev,
                   std::uintptr_t = 0, bool = false, float = 1.0) override {
    return keep(n, tv::empty(s, tv::DType(dt), dev));
  }
  tv::Tensor full_int(std::string n, std::vector<int64_t> s, int v, int dt, int dev,
                      std::uintptr_t = 0, bool = false) override {
    return keep(n, tv::full(s, v, tv::DType(dt), dev));
  }
  tv::Tensor full_float(std::string n, std::vector<int64_t> s, float v, int dt, int dev,
                        std::uintptr_t = 0, bool = false) override {
    return keep(n, tv::full(s, v, tv::DType(dt), dev));
  }
  tv::Tensor get_tensor_by_name(std::string n) override { return named.at(n); }
  void free(tv::Tensor) override {}
  void free_noexcept(tv::Tensor) noexcept override {}
};

// --- .rbg writer, mirroring tools/golden.py ---------------------------------
enum class DType : std::uint32_t { kF32 = 0, kF16, kS32, kS64, kU32, kU8 };

struct Out {
  DType dtype;
  std::vector<std::int64_t> shape;
  std::vector<std::byte> data;
};

void write_rbg(const std::string& path, const std::map<std::string, Out>& t) {
  std::ofstream f(path, std::ios::binary);
  f.write("RBGOLD\0\0", 8);
  const std::uint32_t ver = 1, count = static_cast<std::uint32_t>(t.size());
  f.write(reinterpret_cast<const char*>(&ver), 4);
  f.write(reinterpret_cast<const char*>(&count), 4);
  std::size_t off = 16;
  for (const auto& [name, o] : t) {
    const std::uint32_t nl = static_cast<std::uint32_t>(name.size());
    const std::uint32_t dt = static_cast<std::uint32_t>(o.dtype);
    const std::uint32_t nd = static_cast<std::uint32_t>(o.shape.size());
    const std::uint64_t nb = o.data.size();
    f.write(reinterpret_cast<const char*>(&nl), 4);
    f.write(name.data(), nl);
    f.write(reinterpret_cast<const char*>(&dt), 4);
    f.write(reinterpret_cast<const char*>(&nd), 4);
    f.write(reinterpret_cast<const char*>(o.shape.data()), 8 * nd);
    f.write(reinterpret_cast<const char*>(&nb), 8);
    f.write(reinterpret_cast<const char*>(o.data.data()), nb);
    off += 4 + nl + 4 + 4 + 8 * nd + 8 + nb;
    const std::size_t pad = (8 - off % 8) % 8;
    for (std::size_t i = 0; i < pad; ++i) f.put('\0');
    off += pad;
  }
}

Out to_out(const tv::Tensor& dev, DType dt) {
  tv::Tensor host = dev.cpu();
  Out o;
  o.dtype = dt;
  for (auto d : host.shape()) o.shape.push_back(d);
  o.data.resize(host.raw_size());
  std::memcpy(o.data.data(), host.raw_data(), host.raw_size());
  return o;
}

// --- reading the rulebook fixture --------------------------------------------
struct Fixture {
  std::map<std::string, std::pair<std::vector<std::int64_t>, std::vector<std::int32_t>>> i32;
};

/// Same container, float32 payloads. Keys come back in file order so a stage
/// can be matched to its layer by position.
struct FixtureF32 {
  std::map<std::string, std::pair<std::vector<std::int64_t>, std::vector<float>>> f32;
};

FixtureF32 read_coords_f32(const std::string& path, std::vector<std::string>& keys);

Fixture read_coords(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open " + path);
  std::vector<char> b((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  std::size_t off = 8;
  auto u32 = [&] { std::uint32_t v; std::memcpy(&v, b.data() + off, 4); off += 4; return v; };
  auto u64 = [&] { std::uint64_t v; std::memcpy(&v, b.data() + off, 8); off += 8; return v; };
  auto i64 = [&] { std::int64_t v; std::memcpy(&v, b.data() + off, 8); off += 8; return v; };
  u32();
  const std::uint32_t n = u32();
  Fixture fx;
  for (std::uint32_t i = 0; i < n; ++i) {
    const std::uint32_t nl = u32();
    std::string name(b.data() + off, nl);
    off += nl;
    const std::uint32_t dt = u32(), nd = u32();
    std::vector<std::int64_t> shape;
    for (std::uint32_t d = 0; d < nd; ++d) shape.push_back(i64());
    const std::uint64_t nb = u64();
    if (dt == static_cast<std::uint32_t>(DType::kS32)) {
      std::vector<std::int32_t> v(nb / 4);
      std::memcpy(v.data(), b.data() + off, nb);
      fx.i32[name] = {shape, std::move(v)};
    }
    off += nb;
    off += (8 - off % 8) % 8;
  }
  return fx;
}

FixtureF32 read_coords_f32(const std::string& path, std::vector<std::string>& keys) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open " + path);
  std::vector<char> b((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  std::size_t off = 8;
  auto u32 = [&] { std::uint32_t v; std::memcpy(&v, b.data() + off, 4); off += 4; return v; };
  auto u64 = [&] { std::uint64_t v; std::memcpy(&v, b.data() + off, 8); off += 8; return v; };
  auto i64 = [&] { std::int64_t v; std::memcpy(&v, b.data() + off, 8); off += 8; return v; };
  u32();
  const std::uint32_t n = u32();
  FixtureF32 fx;
  for (std::uint32_t i = 0; i < n; ++i) {
    const std::uint32_t nl = u32();
    std::string name(b.data() + off, nl);
    off += nl;
    const std::uint32_t dt = u32(), nd = u32();
    std::vector<std::int64_t> shape;
    for (std::uint32_t d = 0; d < nd; ++d) shape.push_back(i64());
    const std::uint64_t nb = u64();
    if (dt == static_cast<std::uint32_t>(DType::kF32)) {
      std::vector<float> v(nb / 4);
      std::memcpy(v.data(), b.data() + off, nb);
      fx.f32[name] = {shape, std::move(v)};
      keys.push_back(name);
    }
    off += nb;
    off += (8 - off % 8) % 8;
  }
  return fx;
}

}  // namespace

/// Median microseconds of `iters` calls after `warmup`, events on the null stream.
template <class F>
float median_us(F&& call, int warmup = 10, int iters = 50) {
  cudaEvent_t a, b;
  cudaEventCreate(&a);
  cudaEventCreate(&b);
  for (int i = 0; i < warmup; ++i) call();
  cudaDeviceSynchronize();
  std::vector<float> ms(iters);
  for (int i = 0; i < iters; ++i) {
    cudaEventRecord(a);
    call();
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    cudaEventElapsedTime(&ms[i], a, b);
  }
  std::sort(ms.begin(), ms.end());
  cudaEventDestroy(a);
  cudaEventDestroy(b);
  return ms[iters / 2] * 1000.f;
}

int main(int argc, char** argv) {
  std::cout << std::unitbuf;  // abort() skips buffered output
  // --bench [stage|all] [f16|s8|all]: times spconv's implicit GEMM as
  // tests/test_bench.cpp times t4sparse's, median of 50 launches after 10
  // warm-ups. One stage per process suits `nsys profile --stats=true`.
  const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
  const int bench_stage = bench && argc > 2 && std::string(argv[2]) != "all" ? std::atoi(argv[2]) : -1;
  const std::string bench_dtype = bench && argc > 3 ? argv[3] : "all";
  if (bench) { argc = 1; }
  const std::string in_path = argc > 1 ? argv[1] : "build/tests/data/ptv3_encoder_rulebooks.rbg";
  const std::string out_path = argc > 2 ? argv[2] : "build/tests/data/ptv3_encoder_spconv_reference.rbg";
  // The exported graph carries padding=[0,0,0] for its submanifold layers;
  // selectable to show that spconv ignores padding there.
  const int pad = argc > 3 ? std::atoi(argv[3]) : 0;
  // spconv may choose fp16 accumulation for wide layers; fp32 is the accurate reference.
  const bool force_fp32_accum = argc > 4 ? std::atoi(argv[4]) != 0 : true;
  constexpr int kChannels[5] = {32, 64, 128, 256, 512};
  const int spatial[5][3] = {{2048, 2048, 67}, {1024, 1024, 33}, {512, 512, 16},
                             {256, 256, 8},    {128, 128, 4}};

  Fixture fx = read_coords(in_path);
  // The model's weights when present, so the reference matches an engine built from the graph.
  FixtureF32 weights_fx;
  std::vector<std::string> weight_keys;
  try {
    weights_fx = read_coords_f32(
        (std::filesystem::path(in_path).parent_path() / "ptv3_encoder_weights.rbg").string(),
        weight_keys);
    std::cout << "loaded " << weight_keys.size() << " weight tensors\n";
  } catch (const std::exception& e) {
    std::cout << "no exported weights (" << e.what() << "); using random\n";
  }
  std::map<std::string, Out> out;

  int major = 0, minor = 0;
  cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0);
  cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0);
  // SPCONV_ARCH=8.6 pretends another architecture to the tuner, to see which
  // of its kernel families a device is excluded from.
  if (const char* a = std::getenv("SPCONV_ARCH")) std::sscanf(a, "%d.%d", &major, &minor);
  const std::tuple<int, int> arch{major, minor};
  std::cout << "device sm_" << major << minor << " padding=" << pad << "\n";

  ConvTunerSimple tuner(ConvMain::get_all_conv_algo_desp());
  if (bench && bench_dtype == "list") {
    for (auto& d : ConvMain::get_all_conv_algo_desp()) std::cout << d.__repr__() << "\n";
    return 0;
  }

  for (int stage = 0; stage < 5; ++stage) {
    if (bench_stage >= 0 && stage != bench_stage) continue;
    const std::string p = "enc" + std::to_string(stage) + "/";
    const auto& [shape, coords3] = fx.i32.at(p + "coord");
    const int num_act = static_cast<int>(shape[0]);
    const int c = kChannels[stage];

    // spconv wants [N, 1 + ndim] with the batch index first
    std::vector<std::int32_t> batched(static_cast<std::size_t>(num_act) * 4);
    for (int i = 0; i < num_act; ++i) {
      batched[i * 4] = 0;
      for (int d = 0; d < 3; ++d) batched[i * 4 + 1 + d] = coords3[i * 3 + d];
    }
    tv::Tensor indices = tv::empty({num_act, 4}, tv::int32, -1);
    std::memcpy(indices.data_ptr<std::int32_t>(), batched.data(), batched.size() * 4);
    indices = indices.cuda();

    OwningAllocator alloc;
    auto [pair_res, num_out] = SpconvOps::get_indice_pairs_implicit_gemm(
        alloc, indices, /*batch_size=*/1,
        {spatial[stage][0], spatial[stage][1], spatial[stage][2]},
        /*algo=*/static_cast<int>(tv::gemm::SparseConvAlgo::kMaskImplicitGemm),
        {3, 3, 3}, {1, 1, 1}, {pad, pad, pad}, {1, 1, 1}, {0, 0, 0},
        /*subm=*/true, /*transposed=*/false, /*is_train=*/false,
        reinterpret_cast<std::uintptr_t>(nullptr));

    tv::Tensor pair_fwd_raw = alloc.get_tensor_by_name(SPCONV_ALLOC_PAIR_FWD);
    // spconv hands back [1, KV, N]; the plugin passes a 2D [KV, N] view.
    tv::Tensor pair_fwd = pair_fwd_raw.view(
        {pair_fwd_raw.shape()[pair_fwd_raw.ndim() - 2],
         pair_fwd_raw.shape()[pair_fwd_raw.ndim() - 1]});
    tv::Tensor mask = alloc.get_tensor_by_name(SPCONV_ALLOC_PAIR_MASK);
    tv::Tensor argsort = alloc.get_tensor_by_name(SPCONV_ALLOC_MASK_ARG_SORT);

    std::cout << "enc" << stage << ": N=" << num_act << " out=" << num_out
              << " pair_fwd=" << pair_fwd.shape()[0] << "x" << pair_fwd.shape()[1]
              << " C=" << c << "\n";

    out[p + "pair_fwd"] = to_out(pair_fwd, DType::kS32);
    out[p + "pair_mask"] = to_out(mask, DType::kU32);
    out[p + "mask_argsort"] = to_out(argsort, DType::kS32);

    // deterministic features and weights so the test is reproducible
    std::mt19937 rng(1234u + stage);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    tv::Tensor feats_h = tv::empty({num_act, c}, tv::float16, -1);
    for (std::int64_t i = 0; i < feats_h.size(); ++i)
      feats_h.data_ptr<__half>()[i] = __float2half(dist(rng) * 0.1f);
    tv::Tensor filt_h = tv::empty({c, 3, 3, 3, c}, tv::float16, -1);
    const std::string wkey = "/enc/enc" + std::to_string(stage) +
                             "/block0/cpe/cpe.0/ImplicitGemm";
    const auto wit = weights_fx.f32.find(wkey);
    if (wit != weights_fx.f32.end() &&
        static_cast<std::int64_t>(wit->second.second.size()) == filt_h.size()) {
      for (std::int64_t i = 0; i < filt_h.size(); ++i)
        filt_h.data_ptr<__half>()[i] = __float2half(wit->second.second[i]);
    } else {
      for (std::int64_t i = 0; i < filt_h.size(); ++i)
        filt_h.data_ptr<__half>()[i] = __float2half(dist(rng) * 0.05f);
    }

    tv::Tensor feats = feats_h.cuda();
    tv::Tensor filters = filt_h.cuda();
    tv::Tensor output = tv::zeros({num_out, c}, tv::float16, 0);

    // Mirror implicit_gemm_plugin.cpp exactly: masks and argsorts are 2D
    // {1, N} split views, and the three big tensors come in by name through a
    // StaticAllocator rather than being allocated by spconv.
    const std::int64_t n_out64 = static_cast<std::int64_t>(num_out);
    std::vector<tv::Tensor> mask_splits{mask.view({1, n_out64})};
    std::vector<tv::Tensor> argsort_splits{argsort.view({1, n_out64})};
    tv::Tensor masks_ten = tv::zeros({1}, tv::uint32, -1);
    masks_ten.data_ptr<std::uint32_t>()[0] = 0xffffffffu;

    std::unordered_map<std::string, tv::Tensor> dict{
        {SPCONV_ALLOC_FEATURES, feats},
        {SPCONV_ALLOC_FILTERS, filters},
        {SPCONV_ALLOC_OUT_FEATURES, output}};
    StaticAllocator conv_alloc(dict);

    if (bench) {
      // fp16 in, fp16 out, fp32 accumulation as in the reference; spconv's tuner
      // finds no algorithm for the automatic choice on sm_120.
      if (bench_dtype == "all" || bench_dtype == "f16") {
        const float us = median_us([&] {
          ConvGemmOps::implicit_gemm(conv_alloc, tuner, feats, filters, pair_fwd,
                                     mask_splits, argsort_splits, num_out, masks_ten,
                                     arch, false, true, 0, tv::CUDAKernelTimer(false),
                                     /*auto_fp32_accum=*/false, /*fp32_accum=*/true);
        });
        std::cout << "  spconv enc" << stage << " f16 " << us << " us\n";
      }
      // spconv's int8 inference path: int8 in, int8 out, per-channel scale. It
      // writes half the output bytes of t4sparse's 8-bit kernels, which emit fp16.
      if (bench_dtype == "all" || bench_dtype == "s8") {
        tv::Tensor feats8 = tv::zeros({num_act, c}, tv::int8, 0);
        tv::Tensor filt8 = tv::zeros({c, 3, 3, 3, c}, tv::int8, 0);
        tv::Tensor out8 = tv::zeros({num_out, c}, tv::int8, 0);
        tv::Tensor scale = tv::zeros({c}, tv::float32, 0);
        tv::Tensor bias8 = tv::zeros({c}, tv::float32, 0);
        std::unordered_map<std::string, tv::Tensor> dict8{
            {SPCONV_ALLOC_FEATURES, feats8},
            {SPCONV_ALLOC_FILTERS, filt8},
            {SPCONV_ALLOC_OUT_FEATURES, out8}};
        StaticAllocator alloc8(dict8);
        const float us = median_us([&] {
          ConvGemmOps::implicit_gemm(alloc8, tuner, feats8, filt8, pair_fwd,
                                     mask_splits, argsort_splits, num_out, masks_ten,
                                     arch, false, true, 0, tv::CUDAKernelTimer(false),
                                     true, false, bias8, 0.f, 0.f,
                                     tv::gemm::Activation::kNone, true,
                                     /*output_scale=*/1.f, scale, tv::Tensor(), 1.f,
                                     /*output_dtype=*/static_cast<int>(tv::int8));
        });
        std::cout << "  spconv enc" << stage << " s8  " << us << " us\n";
      }
      continue;
    }
    ConvGemmOps::implicit_gemm(conv_alloc, tuner, feats, filters, pair_fwd,
                               mask_splits, argsort_splits, num_out, masks_ten,
                               arch, /*is_train=*/false, /*is_subm=*/true,
                               reinterpret_cast<std::uintptr_t>(nullptr),
                               tv::CUDAKernelTimer(false),
                               /*auto_fp32_accum=*/!force_fp32_accum,
                               /*fp32_accum=*/force_fp32_accum);
    cudaDeviceSynchronize();
    out[p + "features"] = to_out(feats, DType::kF16);
    out[p + "weights"] = to_out(filters, DType::kF16);
    out[p + "output"] = to_out(output, DType::kF16);
  }

  if (bench) return 0;
  write_rbg(out_path, out);
  std::cout << "wrote " << out_path << "\n";
  return 0;
}
