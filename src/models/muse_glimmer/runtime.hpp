#ifndef GUFO_MODELS_MUSE_GLIMMER_RUNTIME_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_RUNTIME_HPP_

#include <cstdint>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>

#include "src/core/gguf_reader.hpp"
#include "src/models/muse_glimmer/engine.hpp"

// Muse-Glimmer-1.5-30B Stage-1 inference runtime: VRAM-resident quantized
// weights (Q4_K/Q6_K kept packed exactly as the GGUF stores them, 16 GB for the
// trunk instead of the 56 GB an F16 expansion needs), F32 activations, F32 KV
// (SWA ring + global), and a chunked forward through the 52-layer
// gated-attention trunk. Matmuls go through the engine's K-quant GEMV (decode)
// and WMMA (prefill) kernels. See docs/models/muse-glimmer/PORT-PLAN.md.
namespace gufo::models::muse_glimmer {

/// One bound weight matrix: packed rows exactly as the GGUF stores them.
struct Mat {
  void* p{nullptr};
  core::GgmlType t{core::GgmlType::kF16};
};

/// Prompt tokens per Forward call (cancellation point; also sizes the SWA
/// ring slack so a chunk cannot overwrite live window data).
inline constexpr std::size_t kPrefillChunk = 512;

/// Post-attention / post-FFN norm epsilon. Fixed by the architecture
/// (MG_POST_NORM_EPS); the pre-norm epsilon comes from the GGUF metadata.
inline constexpr float kPostNormEpsilon = 1e-8F;

class Runtime {
 public:
  Runtime() = default;
  ~Runtime();
  Runtime(const Runtime&) = delete;
  Runtime& operator=(const Runtime&) = delete;

  /// Binds every trunk tensor to VRAM and allocates the KV caches and
  /// scratch. The reader must stay open for the call; nothing of it is kept.
  bool Init(const core::GgufReader& reader, const Config& geometry,
            std::uint32_t limit, std::string* error);

  /// Drops request state. The weights and the (overwrite-safe) KV buffers
  /// stay resident; a restarted sequence simply rewrites rows from 0.
  void Reset() noexcept {}

  /// Runs `n` (<= kPrefillChunk) tokens from absolute `position` through the
  /// trunk, writes their KV rows and leaves the soft-capped, scaled logits of
  /// the LAST token in Logits(). Synchronizes before returning.
  bool Forward(const std::int32_t* tokens, std::size_t n,
               std::uint32_t position, std::string* error);

  /// Diagnostics driver switch: Forward prints per-layer hidden-state stats
  /// (min/max/NaN of row 0) and the top-5 logits. Off in serving.
  bool debug_layers{false};

  [[nodiscard]] const float* Logits() const noexcept {
    return logits_.data();
  }
  [[nodiscard]] std::uint32_t Vocab() const noexcept { return geo_.vocab; }
  [[nodiscard]] std::uint64_t weights_bytes() const noexcept {
    return weights_bytes_;
  }
  [[nodiscard]] std::uint64_t kv_bytes() const noexcept { return kv_bytes_; }
  [[nodiscard]] std::uint64_t scratch_bytes() const noexcept {
    return scratch_bytes_;
  }

 private:
  struct Layer {
    Mat q, k, v, gate, attn_out, ffn_gate, ffn_up, ffn_down;
    const float *attn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr,
                *ffn_norm = nullptr, *post_attn_norm = nullptr,
                *post_ffw_norm = nullptr;
  };

  /// [cols(contiguous), rows] matrix -> device buffer. `as_f16` expands a
  /// quantized tensor to F16 (the embedding table is read row-wise); otherwise
  /// the packed bytes are copied verbatim and the GEMM kernels dequantize.
  bool BindMatrix(const core::GgufTensorInfo& tensor, Mat* out, bool as_f16,
                  std::string* error);
  /// F32 vector -> device copy.
  bool BindVector(const core::GgufTensorInfo& tensor, const float** device,
                  std::string* error);
  /// y[n][m] = x[n][k] @ W[m][k]^T, F32 activations out.
  bool Gemm(const Mat& weight, const float* x, float* y, std::uint32_t m,
            std::uint32_t n, std::uint32_t k, std::string* error) const;

  Config geo_;
  std::uint32_t limit_{0};
  std::uint32_t kv_dim_{0};
  std::uint32_t ring_rows_{0};
  float attn_scale_{0.0F};
  hipStream_t stream_{nullptr};

  Mat embd_, output_;
  const float* output_norm_{nullptr};
  float* rope_inv_{nullptr};
  std::vector<Layer> layers_;

  std::vector<void*> kv_all_k_, kv_all_v_;  // per layer: ring or global

  std::int32_t* tokens_dev_{nullptr};
  float *h0_{nullptr}, *h1_{nullptr}, *q_{nullptr}, *k_{nullptr}, *v_{nullptr},
      *gate_{nullptr}, *y_{nullptr}, *y2_{nullptr}, *ga_{nullptr},
      *up_{nullptr}, *xn_{nullptr}, *xn2_{nullptr}, *att_{nullptr},
      *act_{nullptr}, *logits_dev_{nullptr};
  void* q8_{nullptr};  // Q8_1 activation blocks for the prefill GEMM path
  std::vector<float> logits_;  // host mirror of logits_dev_

  std::uint64_t weights_bytes_{0};
  std::uint64_t kv_bytes_{0};
  std::uint64_t scratch_bytes_{0};
};

}  // namespace gufo::models::muse_glimmer

#endif  // GUFO_MODELS_MUSE_GLIMMER_RUNTIME_HPP_