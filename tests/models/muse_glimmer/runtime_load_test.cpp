// gufo-muse-load-test: bit-identity gate for the Muse-Glimmer weight loaders.
// Usage: gufo-muse-load-test <model.gguf> [--context N] [--dflash DRAFT.gguf]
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
//
// With --dflash, DFlash::Load is timed and every drafter buffer loaded from
// the GGUF is read back too: matrices and F32 vectors verbatim, Q8_0 selector
// codebooks via the CPU-side DequantizeQ8_0 + round-to-nearest BF16 widen the
// loader performs, and the rope table recomputed from the metadata. The KV
// rings and scratch hold no source bytes, so there is nothing to compare.
// Exit 0 when every compared byte matches, 1 on any mismatch or failure.
#include <hip/hip_runtime.h>

#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/models/muse_glimmer/dflash.hpp"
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
                   "[--context N] [--dflash DRAFT.gguf]\n");
      return 2;
    }
    std::uint32_t context = 4096;
    std::string dflash_path;
    for (int i = 2; i + 1 < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "--context")
        context =
            static_cast<std::uint32_t>(std::strtoul(argv[i + 1], nullptr, 10));
      else if (arg == "--dflash")
        dflash_path = argv[i + 1];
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

    if (!dflash_path.empty()) {
      auto dreader = core::GgufReader::OpenFile(dflash_path, &error);
      if (dreader == nullptr) {
        std::fprintf(stderr, "muse-load-test: %s\n", error.c_str());
        return 1;
      }
      const auto dstarted = std::chrono::steady_clock::now();
      auto dflash =
          DFlash::Load(*dreader, &runtime, context + kMaxVerifyRows, &error);
      const double dseconds = std::chrono::duration<double>(
                                  std::chrono::steady_clock::now() - dstarted)
                                  .count();
      if (dflash == nullptr) {
        std::fprintf(stderr, "muse-load-test: DFlash Load failed: %s\n",
                     error.c_str());
        return 1;
      }
      std::fprintf(stderr, "muse-load-test: DFlash Load %.2f s\n", dseconds);
      const auto before_matrices = checked_matrices_;
      const auto before_bytes = checked_bytes_;
      if (!CheckDFlash(*dflash, *dreader))
        return 1;
      std::fprintf(
          stderr,
          "muse-load-test: DFlash PASS: %llu buffers bit-identical "
          "(%.2f GB compared)\n",
          static_cast<unsigned long long>(checked_matrices_ - before_matrices),
          static_cast<double>(checked_bytes_ - before_bytes) / 1e9);
    }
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

  /// Every DFlash buffer DFlash::Load fills from the GGUF: matrices and F32
  /// vectors verbatim source copies, Q8_0 selector codebooks through the
  /// CPU-side widen the loader performs, and the rope table recomputed from
  /// the metadata. The rings and scratch are uninitialized allocations with
  /// no source bytes, so there is nothing to compare there.
  bool CheckDFlash(const DFlash& d, const core::GgufReader& reader) {
    struct MatSlot {
      std::string name;
      const Mat* target;
    };
    std::vector<MatSlot> mats{{"fc.weight", &d.fc_},
                              {"selector_hidden.weight", &d.sel_hidden_}};
    struct VecSlot {
      std::string name;
      const float* target;
    };
    std::vector<VecSlot> vecs{{"enc.output_norm.weight", d.enc_norm_},
                              {"output_norm.weight", d.out_norm_}};
    for (std::size_t i = 0; i < d.layers_.size(); ++i) {
      const auto& l = *d.layers_[i];
      const auto p = "blk." + std::to_string(i) + ".";
      const struct LSlot {
        const char* suffix;
        const Mat* target;
      } lslots[] = {
          {"attn_q.weight", &l.q},
          {"attn_k.weight", &l.k},
          {"attn_v.weight", &l.v},
          {"attn_output.weight", &l.o},
          {"ffn_gate.weight", &l.gate},
          {"ffn_up.weight", &l.up},
          {"ffn_down.weight", &l.down},
          {"attn_conv_proj.weight", &l.attn_conv_proj},
          {"ffn_conv_proj.weight", &l.ffn_conv_proj},
      };
      for (const auto& s : lslots)
        mats.push_back({p + s.suffix, s.target});
      const struct VSlot {
        const char* suffix;
        const float* target;
      } vslots[] = {
          {"attn_norm.weight", l.attn_norm},
          {"ffn_norm.weight", l.ffn_norm},
          {"attn_q_norm.weight", l.q_norm},
          {"attn_k_norm.weight", l.k_norm},
          {"attn_conv_base", l.attn_conv_base},
          {"ffn_conv_base", l.ffn_conv_base},
      };
      for (const auto& s : vslots)
        vecs.push_back({p + s.suffix, s.target});
    }
    for (const auto& m : mats) {
      const auto* tensor = reader.FindTensor(m.name);
      if (tensor == nullptr || tensor->size_bytes == 0) {
        std::fprintf(stderr, "muse-load-test: %s: missing from the GGUF\n",
                     m.name.c_str());
        return false;
      }
      if (!CheckAgainstSource(m.name, m.target->p,
                              static_cast<const std::uint8_t*>(tensor->data),
                              tensor->size_bytes))
        return false;
    }
    for (const auto& v : vecs) {
      const auto* tensor = reader.FindTensor(v.name);
      if (tensor == nullptr || tensor->type != core::GgmlType::kF32) {
        std::fprintf(stderr, "muse-load-test: %s: missing or not F32\n",
                     v.name.c_str());
        return false;
      }
      if (!CheckAgainstSource(v.name, v.target,
                              static_cast<const std::uint8_t*>(tensor->data),
                              tensor->ElementCount() * sizeof(float)))
        return false;
    }
    const struct CBSlot {
      const char* name;
      void* target;
    } cbs[] = {{"selector_predecessor.weight", d.pred_},
               {"selector_successor.weight", d.succ_}};
    for (const auto& cb : cbs) {
      const auto* tensor = reader.FindTensor(cb.name);
      if (tensor == nullptr) {
        std::fprintf(stderr, "muse-load-test: %s: missing from the GGUF\n",
                     cb.name);
        return false;
      }
      if (!CheckCodebook(cb.name, *tensor, cb.target))
        return false;
    }
    return CheckRope(d, reader);
  }

  /// selector_{predecessor,successor}.weight: a BF16 source copies verbatim;
  /// a Q8_0 source is widened on the host (DequantizeQ8_0 + round-to-nearest
  /// BF16, the same per-element math dflash.cpp applies) before upload.
  bool CheckCodebook(const std::string& name,
                     const core::GgufTensorInfo& tensor, const void* device) {
    const auto n = tensor.ElementCount();
    if (tensor.type == core::GgmlType::kBF16)
      return CheckAgainstSource(name, device,
                                static_cast<const std::uint8_t*>(tensor.data),
                                n * sizeof(std::uint16_t));
    if (tensor.type != core::GgmlType::kQ8_0 || device == nullptr) {
      std::fprintf(stderr, "muse-load-test: %s: unexpected source type %s\n",
                   name.c_str(),
                   std::string(core::ToString(tensor.type)).c_str());
      return false;
    }

    constexpr std::size_t kElems = 1u << 20;  // 4 MiB of F32 per step
    std::vector<float> f32(kElems);
    std::vector<std::uint16_t> expect(kElems);
    std::vector<std::uint8_t> got(kElems * sizeof(std::uint16_t));
    const auto* source = static_cast<const std::uint8_t*>(tensor.data);
    const auto* dst = static_cast<const std::uint8_t*>(device);
    // Same round-to-nearest-even BF16 rounding as dflash.cpp's FloatToBf16.
    const auto to_bf16 = [](float f) {
      std::uint32_t u = std::bit_cast<std::uint32_t>(f);
      u += 0x7FFFu + ((u >> 16) & 1u);
      return static_cast<std::uint16_t>(u >> 16);
    };
    const auto* expect_bytes =
        reinterpret_cast<const std::uint8_t*>(expect.data());
    for (std::size_t e0 = 0; e0 < n; e0 += kElems) {
      const std::size_t ne = std::min(kElems, n - e0);
      quant::DequantizeQ8_0(source + e0 / 32 * 34, f32.data(), ne);
      for (std::size_t i = 0; i < ne; ++i)
        expect[i] = to_bf16(f32[i]);
      const std::size_t bytes = ne * sizeof(std::uint16_t);
      if (!Ok(hipMemcpy(got.data(), dst + e0 * sizeof(std::uint16_t), bytes,
                        hipMemcpyDeviceToHost),
              name + " readback"))
        return false;
      if (const auto diff = Compare(got.data(), expect_bytes, bytes);
          diff != decltype(diff)(-1)) {
        std::fprintf(
            stderr,
            "muse-load-test: %s MISMATCH at byte %zu (device %02x, "
            "expected %02x)\n",
            name.c_str(),
            e0 * sizeof(std::uint16_t) + static_cast<std::size_t>(diff),
            got[static_cast<std::size_t>(diff)],
            expect_bytes[static_cast<std::size_t>(diff)]);
        return false;
      }
      checked_bytes_ += bytes;
    }
    ++checked_matrices_;
    return true;
  }

  /// rope_inv_: recomputed from the drafter metadata with exactly the float
  /// expression DFlash::Load evaluates (same types -> same bits).
  bool CheckRope(const DFlash& d, const core::GgufReader& reader) {
    const float theta =
        reader.GetMetadataFloat32("dflash.rope.freq_base").value_or(1e7F);
    const std::size_t hd = d.head_dim_;
    std::vector<float> inv(hd / 2);
    for (std::size_t j = 0; j < hd / 2; ++j)
      inv[j] = 1.0F / std::pow(theta, 2.0F * j / hd);
    return CheckAgainstSource("rope_inv", d.rope_inv_,
                              reinterpret_cast<const std::uint8_t*>(inv.data()),
                              inv.size() * sizeof(float));
  }
};

}  // namespace gufo::models::muse_glimmer

int main(int argc, char** argv) {
  gufo::models::muse_glimmer::RuntimeLoadTest test;
  return test.Run(argc, argv);
}