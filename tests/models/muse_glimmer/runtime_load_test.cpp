// gufo-muse-load-test: bit-identity gate for the Muse-Glimmer weight loader.
// Usage: gufo-muse-load-test <model.gguf> [--context N]
//
// Runs Runtime::Init (the load path under test) against the real GGUF, then
// reads every bound matrix back from VRAM and compares it byte-for-byte with
// the source-derived expected value:
//   - output.weight + the 416 layer projections: the GGUF source bytes
//     (packed and F16 matrices are copied verbatim);
//   - token_embd.weight (F16 expansion): CPU DequantizeQ4_K + F16 bit_cast,
//     the same per-element math the loader uses.
// FQ4 repacks are derived on the GPU from the packed bytes (gufo-fq4-test
// covers those kernels) and norm vectors ride the unchanged sequential
// BindVector, so neither is re-checked here. Prints the Init wall time.
// Exit 0 when every compared byte matches, 1 on any mismatch or failure.
#include <hip/hip_runtime.h>

#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/models/muse_glimmer/engine.hpp"
#include "src/models/muse_glimmer/runtime.hpp"

namespace gufo::models::muse_glimmer {
namespace {

/// Readback chunk budget. The driver keeps its own so a loader staging change
/// cannot silently shrink the gate.
constexpr std::size_t kCompareBudget = 8u << 20;

bool Ok(hipError_t err, const std::string& what) {
  if (err == hipSuccess)
    return true;
  std::fprintf(stderr, "muse-load-test: %s: %s\n", what.c_str(),
               hipGetErrorString(err));
  return false;
}

}  // namespace

class RuntimeLoadTest {
public:
  int Run(int argc, char** argv) {
    if (argc < 2) {
      std::fprintf(stderr,
                   "usage: gufo-muse-load-test <model.gguf> "
                   "[--context N]\n");
      return 2;
    }
    std::uint32_t context = 4096;
    for (int i = 2; i + 1 < argc; ++i) {
      if (std::string(argv[i]) == "--context")
        context =
            static_cast<std::uint32_t>(std::strtoul(argv[i + 1], nullptr, 10));
    }

    std::string error;
    auto reader = core::GgufReader::OpenFile(argv[1], &error);
    if (reader == nullptr) {
      std::fprintf(stderr, "muse-load-test: %s\n", error.c_str());
      return 1;
    }
    Config geo;
    if (!LoadGeometry(*reader, &geo, &error)) {
      std::fprintf(stderr, "muse-load-test: %s\n", error.c_str());
      return 1;
    }

    Runtime runtime;
    const auto started = std::chrono::steady_clock::now();
    if (!runtime.Init(*reader, geo, context + kMaxVerifyRows, &error)) {
      std::fprintf(stderr, "muse-load-test: Init failed: %s\n", error.c_str());
      return 1;
    }
    const double seconds = std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - started)
                               .count();
    const double gib =
        static_cast<double>(runtime.weights_bytes()) / (1ULL << 30);
    std::fprintf(stderr,
                 "muse-load-test: Init %.2f s (%.2f GiB bound, "
                 "%.2f GiB/s)\n",
                 seconds, gib, seconds > 0 ? gib / seconds : 0.0);

    if (!CheckAll(runtime, *reader))
      return 1;
    std::fprintf(stderr,
                 "muse-load-test: PASS: %llu matrices bit-identical "
                 "(%.2f GB compared)\n",
                 static_cast<unsigned long long>(checked_matrices_),
                 static_cast<double>(checked_bytes_) / 1e9);
    return 0;
  }

private:
  std::size_t checked_matrices_{0}, checked_bytes_{0};

  /// Device bytes vs host bytes, chunked readback + memcmp.
  bool CheckAgainstSource(const std::string& name, const void* device,
                          const std::uint8_t* source, std::size_t bytes) {
    if (device == nullptr || source == nullptr) {
      std::fprintf(stderr, "muse-load-test: %s: unbound (device %p)\n",
                   name.c_str(), device);
      return false;
    }
    std::vector<std::uint8_t> got(std::min(bytes, kCompareBudget));
    for (std::size_t off = 0; off < bytes;) {
      const std::size_t n = std::min(kCompareBudget, bytes - off);
      if (!Ok(hipMemcpy(got.data(),
                        static_cast<const std::uint8_t*>(device) + off, n,
                        hipMemcpyDeviceToHost),
              name + " readback"))
        return false;
      if (const auto diff = Compare(got.data(), source + off, n);
          diff != decltype(diff)(-1)) {
        std::fprintf(stderr,
                     "muse-load-test: %s MISMATCH at byte %zu (device %02x, "
                     "source %02x)\n",
                     name.c_str(), off + static_cast<std::size_t>(diff),
                     got[static_cast<std::size_t>(diff)],
                     source[off + static_cast<std::size_t>(diff)]);
        return false;
      }
      checked_bytes_ += n;
      off += n;
    }
    ++checked_matrices_;
    return true;
  }

  /// token_embd.weight bound as F16: verbatim copy when the source is F16,
  /// otherwise the Q4_K expansion the loader performs (same math, chunked).
  bool CheckEmbedding(const core::GgufTensorInfo& tensor, const void* device) {
    const auto name = std::string("token_embd.weight");
    if (tensor.dimensions.size() != 2) {
      std::fprintf(stderr, "muse-load-test: %s: not 2-D\n", name.c_str());
      return false;
    }
    const auto cols = tensor.dimensions[0];
    const auto rows = tensor.dimensions[1];
    const std::size_t bytes =
        static_cast<std::size_t>(rows) * cols * sizeof(std::uint16_t);
    if (tensor.type == core::GgmlType::kF16)
      return CheckAgainstSource(
          name, device, static_cast<const std::uint8_t*>(tensor.data), bytes);
    if (tensor.type != core::GgmlType::kQ4_K || device == nullptr) {
      std::fprintf(stderr, "muse-load-test: %s: unexpected source type %s\n",
                   name.c_str(),
                   std::string(core::ToString(tensor.type)).c_str());
      return false;
    }

    constexpr std::size_t kBlockBytes = 144, kBlockElems = 256;
    const std::size_t row_bytes = cols / kBlockElems * kBlockBytes;
    const std::size_t chunk = std::max<std::size_t>(
        1, std::min<std::size_t>(rows, kCompareBudget * 4 / (cols * 6)));
    std::vector<float> f32(chunk * cols);
    std::vector<std::uint8_t> got(chunk * cols * 2), expect(chunk * cols * 2);
    const auto* source = static_cast<const std::uint8_t*>(tensor.data);
    auto* dst = static_cast<const std::uint8_t*>(device);
    for (std::size_t r0 = 0; r0 < rows; r0 += chunk) {
      const std::size_t nr = std::min(chunk, rows - r0);
      for (std::size_t r = 0; r < nr; ++r)
        quant::DequantizeQ4_K(source + (r0 + r) * row_bytes,
                              f32.data() + r * cols, cols);
      auto* out = reinterpret_cast<std::uint16_t*>(expect.data());
      for (std::size_t i = 0; i < nr * cols; ++i)
        out[i] = std::bit_cast<std::uint16_t>(static_cast<_Float16>(f32[i]));
      const std::size_t n = nr * cols * sizeof(std::uint16_t);
      if (!Ok(hipMemcpy(got.data(), dst + r0 * cols * 2, n,
                        hipMemcpyDeviceToHost),
              name + " readback"))
        return false;
      if (const auto diff = Compare(got.data(), expect.data(), n);
          diff != decltype(diff)(-1)) {
        std::fprintf(stderr,
                     "muse-load-test: %s MISMATCH at byte %zu (device %02x, "
                     "expected %02x)\n",
                     name.c_str(),
                     r0 * cols * 2 + static_cast<std::size_t>(diff),
                     got[static_cast<std::size_t>(diff)],
                     expect[static_cast<std::size_t>(diff)]);
        return false;
      }
      checked_bytes_ += n;
    }
    ++checked_matrices_;
    return true;
  }

  static std::ptrdiff_t Compare(const std::uint8_t* a, const std::uint8_t* b,
                                std::size_t n) {
    for (std::size_t i = 0; i < n; ++i)
      if (a[i] != b[i])
        return static_cast<std::ptrdiff_t>(i);
    return -1;
  }

  bool CheckAll(const Runtime& runtime, const core::GgufReader& reader) {
    const auto* embd = reader.FindTensor("token_embd.weight");
    const auto* head = reader.FindTensor("output.weight");
    if (embd == nullptr || head == nullptr) {
      std::fprintf(stderr, "muse-load-test: trunk tensors missing\n");
      return false;
    }
    if (!CheckEmbedding(*embd, runtime.embd_.p))
      return false;
    if (!CheckAgainstSource("output.weight", runtime.output_.p,
                            static_cast<const std::uint8_t*>(head->data),
                            head->size_bytes))
      return false;

    for (std::uint32_t l = 0; l < runtime.geo_.layers; ++l) {
      const auto& w = runtime.layers_[l];
      const auto prefix = "blk." + std::to_string(l) + ".";
      const struct Slot {
        std::string_view suffix;
        const Mat* target;
      } slots[] = {
          {"attn_q.weight", &w.q},
          {"attn_k.weight", &w.k},
          {"attn_v.weight", &w.v},
          {"attn_gate.weight", &w.gate},
          {"attn_output.weight", &w.attn_out},
          {"ffn_gate.weight", &w.ffn_gate},
          {"ffn_up.weight", &w.ffn_up},
          {"ffn_down.weight", &w.ffn_down},
      };
      for (const auto& slot : slots) {
        const auto name = prefix + std::string(slot.suffix);
        const auto* tensor = reader.FindTensor(name);
        if (tensor == nullptr || tensor->size_bytes == 0) {
          std::fprintf(stderr, "muse-load-test: %s: missing from the GGUF\n",
                       name.c_str());
          return false;
        }
        if (!CheckAgainstSource(name, slot.target->p,
                                static_cast<const std::uint8_t*>(tensor->data),
                                tensor->size_bytes))
          return false;
      }
    }
    return true;
  }
};

}  // namespace gufo::models::muse_glimmer

int main(int argc, char** argv) {
  gufo::models::muse_glimmer::RuntimeLoadTest test;
  return test.Run(argc, argv);
}