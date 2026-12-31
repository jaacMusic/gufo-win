#ifndef GUFO_MODELS_MUSE_GLIMMER_RUNTIME_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_RUNTIME_HPP_

#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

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
  /// FQ4 (uniform gs=256 fractional INT4) repack for the W4A8 prefill GEMM.
  /// Null when the matrix is not Q4_K, not uniform, or out of memory: the
  /// Q8_1 WMMA path on `p` stays the fallback. Decode/verify never read this.
  void* fq4{nullptr};
};

/// Prompt tokens per Forward call (cancellation point; also sizes the SWA
/// ring slack so a chunk cannot overwrite live window data).
inline constexpr std::size_t kPrefillChunk = 1024;

/// Post-attention / post-FFN norm epsilon. Fixed by the architecture
/// (MG_POST_NORM_EPS); the pre-norm epsilon comes from the GGUF metadata.
inline constexpr float kPostNormEpsilon = 1e-8F;

/// Scored rows per Forward call at most (draft verify: anchor + drafts).
inline constexpr std::size_t kMaxVerifyRows = 17;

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

  /// Forward runs `n` tokens through the trunk and writes their KV rows.
  /// score_rows > 0 (<= kMaxVerifyRows): the last `score_rows` tokens are all
  /// scored instead and Logits() = [score_rows][vocab] (speculative verify).
  bool Forward(const std::int32_t* tokens, std::size_t n,
               std::uint32_t position, std::string* error,
               std::size_t score_rows = 0);

  /// DFlash context taps: per trunk layer, feature slot or -1. Afterwards
  /// Forward leaves the residual after each tapped layer in Taps()
  /// ([n][ntaps * hidden]) for its last call.
  bool EnableTaps(const std::vector<int>& slots, std::string* error);
  [[nodiscard]] const float* Taps() const noexcept { return tap_feat_; }

  /// Diagnostics driver switch: Forward prints per-layer hidden-state stats
  /// (min/max/NaN of row 0) and the top-5 logits. Off in serving.
  bool debug_layers{false};

  [[nodiscard]] const float* Logits() const noexcept { return logits_.data(); }
  [[nodiscard]] std::uint32_t Vocab() const noexcept { return geo_.vocab; }
  [[nodiscard]] std::uint64_t weights_bytes() const noexcept {
    return weights_bytes_;
  }
  [[nodiscard]] std::uint64_t kv_bytes() const noexcept { return kv_bytes_; }
  [[nodiscard]] std::uint64_t scratch_bytes() const noexcept {
    return scratch_bytes_;
  }

  /// Exact KV bytes of the valid region [0, position): per layer the SWA ring
  /// contributes its last min(position, sliding_window) rows, global layers
  /// their first `position` rows. Snapshot sizing for the continuation cache.
  [[nodiscard]] std::uint64_t StatePayloadBytes(
      std::uint32_t position) const noexcept;
  /// Copies that valid region into `out` (layer order, K rows then V rows per
  /// layer). The runtime must be idle: no Forward in flight on stream_.
  bool SaveState(std::vector<std::uint8_t>& out, std::uint32_t position,
                 std::string* error) const;
  /// Writes a SaveState blob of the same position back (fast-path restore).
  bool LoadState(std::span<const std::uint8_t> in, std::uint32_t position,
                 std::string* error);
  /// Restores one logits row into the host mirror and the device buffer.
  void RestoreLogits(std::size_t row, std::span<const float> logits);

private:
  friend class DFlash;
  // Bit-identity gate for the weight loader: reads the bound buffers back
  // (tests/models/muse_glimmer/runtime_load_test.cpp).
  friend class RuntimeLoadTest;

  struct Layer {
    Mat q, k, v, gate, attn_out, ffn_gate, ffn_up, ffn_down;
    const float *attn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr,
                *ffn_norm = nullptr, *post_attn_norm = nullptr,
                *post_ffw_norm = nullptr;
  };

  /// One weight-bind worker's private upload state (Init's parallel bind
  /// phase, runtime.cpp): a pinned staging chunk and the non-blocking stream
  /// its async uploads run on.
  struct BindSlot {
    void* stage{nullptr};
    hipStream_t stream{nullptr};
  };

  /// [cols(contiguous), rows] matrix -> device buffer. `as_f16` expands a
  /// quantized tensor to F16 (the embedding table is read row-wise); otherwise
  /// the packed bytes are copied verbatim and the GEMM kernels dequantize.
  /// Uploads run through `slot`'s pinned staging, chunk by chunk.
  bool BindMatrix(const core::GgufTensorInfo& tensor, Mat* out, bool as_f16,
                  BindSlot& slot, std::string* error);
  /// Binds rows [row0, row0 + nrows) of an already-allocated F16 expansion
  /// (`out->p` sized rows*cols*2, `out->t` F16) from a Q4_K source: the same
  /// per-element DequantizeQ4_K + F16 bit_cast math as BindMatrix's expansion
  /// path, chunk by chunk through `slot`'s staging. Lets the embedding
  /// expansion spread over workers instead of straggling as one job.
  bool BindExpandedRows(const core::GgufTensorInfo& tensor, Mat* out,
                        std::size_t row0, std::size_t nrows, BindSlot& slot,
                        std::string* error);
  /// F32 vector -> device copy.
  bool BindVector(const core::GgufTensorInfo& tensor, const float** device,
                  std::string* error);
  /// Repacks a bound Q4_K matrix into an FQ4 (W4A8) copy when every 256-col
  /// block is uniform. Graceful no-op (leaves Mat::fq4 null, old path used)
  /// when the matrix is not Q4_K, dims are misaligned, the check/repack fails,
  /// or the device is out of memory. `rows`/`cols` are the fq4 orientation
  /// (out features / in features).
  bool RepackFq4(Mat& m, std::uint64_t rows, std::uint64_t cols,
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
  void *q8_{nullptr},
      *q8_ffn_{nullptr};  // Q8_1 activations: hidden and ffn width
  // FQ4 W4A8 prefill activation bundles, sized for kPrefillChunk rows. Each
  // is {int8 q[n][cols], f32 sx[n][cols/32], f32 xsum[n][cols/256]}; the
  // Fq4Act view is built in runtime.cpp with cap_rows = kPrefillChunk.
  struct Fq4Bufs {
    int8_t* q{nullptr};
    float* sx{nullptr};
    float* xsum{nullptr};
  };
  Fq4Bufs fq4_h_,                  // hidden width (attn/ffn pre-norm quant)
      fq4_f_,                      // ffn width (gate_up_swiglu output)
      fq4_att_;                    // qdim width (attention output quant)
  int32_t* fq4_uniform_{nullptr};  // reusable device flag for fq4_check_q4k
  std::uint64_t fq4_repacked_{0}, fq4_skipped_{0};  // load-time tally
  // Partial pool for the libosmos GQA-16 WMMA prefill attention (split-chunk
  // softmax states); null keeps the scalar attention kernels.
  void* attn_scratch_{nullptr};
  std::uint64_t attn_scratch_bytes_{0};
  std::vector<float> logits_;  // host mirror of logits_dev_
  std::vector<int> tap_slots_;
  float* tap_feat_{nullptr};  // [kPrefillChunk][ntaps * hidden]

  std::atomic<std::uint64_t> weights_bytes_{0};
  std::uint64_t kv_bytes_{0};
  std::uint64_t scratch_bytes_{0};
};

}  // namespace gufo::models::muse_glimmer

#endif  // GUFO_MODELS_MUSE_GLIMMER_RUNTIME_HPP_