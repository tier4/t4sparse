// SPDX-License-Identifier: Apache-2.0
//
// Reader for the .rbg container written by tools/golden.py.
#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace golden {

enum class DType : std::uint32_t { kF32 = 0, kF16, kS32, kS64, kU32, kU8 };

inline std::size_t itemsize(DType d) {
  switch (d) {
    case DType::kF32: case DType::kS32: case DType::kU32: return 4;
    case DType::kF16: return 2;
    case DType::kS64: return 8;
    case DType::kU8: return 1;
  }
  throw std::runtime_error("bad dtype");
}

struct Tensor {
  DType dtype{};
  std::vector<std::int64_t> shape;
  std::vector<std::byte> data;

  std::size_t numel() const {
    std::size_t n = 1;
    for (auto s : shape) n *= static_cast<std::size_t>(s);
    return n;
  }
  template <class T>
  const T* as() const { return reinterpret_cast<const T*>(data.data()); }
};

class File {
 public:
  explicit File(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open golden file: " + path);
    std::vector<char> buf((std::istreambuf_iterator<char>(in)),
                          std::istreambuf_iterator<char>());
    if (buf.size() < 16 || std::memcmp(buf.data(), "RBGOLD\0\0", 8) != 0)
      throw std::runtime_error("not a .rbg file: " + path);

    std::size_t off = 8;
    const auto u32 = [&] { std::uint32_t v; std::memcpy(&v, buf.data() + off, 4); off += 4; return v; };
    const auto u64 = [&] { std::uint64_t v; std::memcpy(&v, buf.data() + off, 8); off += 8; return v; };
    const auto i64 = [&] { std::int64_t v; std::memcpy(&v, buf.data() + off, 8); off += 8; return v; };

    if (u32() != 1u) throw std::runtime_error("unsupported .rbg version");
    const std::uint32_t count = u32();
    for (std::uint32_t i = 0; i < count; ++i) {
      const std::uint32_t name_len = u32();
      std::string name(buf.data() + off, name_len);
      off += name_len;
      Tensor t;
      t.dtype = static_cast<DType>(u32());
      const std::uint32_t ndim = u32();
      for (std::uint32_t d = 0; d < ndim; ++d) t.shape.push_back(i64());
      const std::uint64_t nbytes = u64();
      t.data.resize(nbytes);
      std::memcpy(t.data.data(), buf.data() + off, nbytes);
      off += nbytes;
      off += (8 - off % 8) % 8;
      tensors_.emplace(std::move(name), std::move(t));
    }
  }

  bool has(const std::string& name) const { return tensors_.count(name) != 0; }

  const Tensor& at(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("no tensor '" + name + "'");
    return it->second;
  }

  std::vector<std::string> names() const {
    std::vector<std::string> out;
    for (const auto& [k, _] : tensors_) out.push_back(k);
    return out;
  }

 private:
  std::map<std::string, Tensor> tensors_;
};

}  // namespace golden
