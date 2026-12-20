// Muse-Glimmer-1.5-30B Stage-1 runtime (see runtime.hpp).
//
// Weights: quantized matrices are copied to VRAM exactly as the GGUF stores
// them (Q4_K/Q6_K packed) and dequantized inside the GEMM kernels; only the
// embedding table is expanded to F16 because the row-wise lookup needs it. F32
// norm vectors upload as-is. KV: SWA layers use a fixed ring (window + chunk +
// slack rows), global layers a full [limit][kv_dim] cache, both F32. Forward is
// one chunk: embed -> 52 x (gated attention + SwiGLU FFN) -> output norm ->
// head -> softcap+scale -> host logits.
#include "src/models/muse_glimmer/runtime.hpp"

#include <bit>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

#include "src/core/quant/ggml_dequant.hpp"
#include "src/models/muse_glimmer/kernels.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"

namespace gufo::models::muse_glimmer {
namespace {

// Q4_K: one 256-element block is 144 bytes (d, dmin, 12 scale bytes, 128
// nibble bytes).
constexpr std::size_t kQ4KBlockBytes = 144;
constexpr std::size_t kQ4KBlockElems = 256;
/// Host staging target per matrix upload chunk.
constexpr std::size_t kStageBudget = 32u << 20;

void Fail(std::string* error, std::string message) {
  if (error != nullptr && error->empty()) *error = std::move(message);
}

bool Ok(hipError_t err, const char* what, std::string* error) {
  if (err == hipSuccess) return true;
  Fail(error, std::string(what) + ": " + hipGetErrorString(err));
  return false;
}

const core::GgufTensorInfo* RequireTensor(const core::GgufReader& reader,
                                          const std::string& name,
                                          std::string* error) {
  const auto* tensor = reader.FindTensor(name);
  if (tensor == nullptr) Fail(error, "missing tensor " + name);
  return tensor;
}

/// GGUF 2-D dims are [contiguous, slow]; a projection matrix is
/// [in, out] with `in` the GEMM's k and `out` its m.
bool CheckDims(const core::GgufTensorInfo& tensor, std::uint64_t cols,
               std::uint64_t rows, const std::string& name, std::string* error) {
  if (tensor.dimensions.size() != 2 || tensor.dimensions[0] != cols ||
      tensor.dimensions[1] != rows) {
    Fail(error, name + " has unexpected dims (expected [" +
                   std::to_string(cols) + ", " + std::to_string(rows) + "])");
    return false;
  }
  return true;
}

std::string LayerPrefix(std::uint32_t layer) {
  return "blk." + std::to_string(layer) + ".";
}

}  // namespace

bool Runtime::Init(const core::GgufReader& reader, const Config& geometry,
                   std::uint32_t limit, std::string* error) {
  geo_ = geometry;
  limit_ = limit;
  if (geo_.head_dim != 128) {
    Fail(error, "head_dim " + std::to_string(geo_.head_dim) +
                    " is not the pinned 128");
    return false;
  }
  if (geo_.swa.size() != geo_.layers) {
    Fail(error, "layer pattern does not match block_count");
    return false;
  }
  if (limit == 0 || limit > geo_.context) {
    Fail(error, "context limit is out of range");
    return false;
  }

  if (!Ok(hipSetDevice(0), "hipSetDevice", error)) return false;
  if (!Ok(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking), "stream",
           error))
    return false;

  kv_dim_ = geo_.kv_heads * geo_.head_dim;
  ring_rows_ = geo_.sliding_window + kPrefillChunk + 16;
  attn_scale_ = 1.0F / std::sqrt(static_cast<float>(geo_.head_dim));

  // RoPE inverse frequencies for the adjacent-pair rotation:
  // invfreq[j] = theta^(-2j/head_dim), theta from the metadata (SWA layers).
  std::vector<float> invfreq(geo_.head_dim / 2);
  for (std::size_t j = 0; j < invfreq.size(); ++j)
    invfreq[j] = std::pow(geo_.rope_freq_base,
                          -(2.0F * static_cast<float>(j)) /
                              static_cast<float>(geo_.head_dim));
  if (!Ok(hipMalloc(&rope_inv_, invfreq.size() * sizeof(float)), "rope table",
           error))
    return false;
  if (!Ok(hipMemcpy(rope_inv_, invfreq.data(), invfreq.size() * sizeof(float),
                    hipMemcpyHostToDevice),
           "rope table upload", error))
    return false;

  // Embedding + head: [hidden, vocab], each vocabulary row contiguous.
  const auto* embd =
      RequireTensor(reader, "token_embd.weight", error);
  if (embd == nullptr ||
      !CheckDims(*embd, geo_.hidden, geo_.vocab, "token_embd.weight", error))
    return false;
  if (!BindMatrix(*embd, &embd_, /*as_f16=*/true, error)) return false;
  const auto* head = RequireTensor(reader, "output.weight", error);
  if (head == nullptr ||
      !CheckDims(*head, geo_.hidden, geo_.vocab, "output.weight", error))
    return false;
  if (!BindMatrix(*head, &output_, /*as_f16=*/false, error)) return false;
  const auto* out_norm = RequireTensor(reader, "output_norm.weight", error);
  if (out_norm == nullptr) return false;
  if (!BindVector(*out_norm, &output_norm_, error)) return false;

  // Per-layer weights. Projections are [in, out] with `in` contiguous.
  const auto qdim = geo_.heads * geo_.head_dim;
  layers_.resize(geo_.layers);
  for (std::uint32_t l = 0; l < geo_.layers; ++l) {
    Layer& w = layers_[l];
    const auto prefix = LayerPrefix(l);
    struct Slot {
      std::string_view suffix;
      Mat* target;
      std::uint64_t cols;
      std::uint64_t rows;
    };
    const Slot slots[] = {
        {"attn_q.weight", &w.q, geo_.hidden, qdim},
        {"attn_k.weight", &w.k, geo_.hidden, kv_dim_},
        {"attn_v.weight", &w.v, geo_.hidden, kv_dim_},
        {"attn_gate.weight", &w.gate, geo_.hidden, qdim},
        {"attn_output.weight", &w.attn_out, qdim, geo_.hidden},
        {"ffn_gate.weight", &w.ffn_gate, geo_.hidden, geo_.ffn},
        {"ffn_up.weight", &w.ffn_up, geo_.hidden, geo_.ffn},
        {"ffn_down.weight", &w.ffn_down, geo_.ffn, geo_.hidden},
    };
    for (const auto& slot : slots) {
      const auto* tensor =
          RequireTensor(reader, prefix + std::string(slot.suffix), error);
      if (tensor == nullptr ||
          !CheckDims(*tensor, slot.cols, slot.rows,
                     prefix + std::string(slot.suffix), error))
        return false;
      if (!BindMatrix(*tensor, slot.target, /*as_f16=*/false, error))
        return false;
    }
    struct VSlot {
      std::string_view suffix;
      const float** target;
    };
    const VSlot vectors[] = {
        {"attn_norm.weight", &w.attn_norm},
        {"attn_q_norm.weight", &w.q_norm},
        {"attn_k_norm.weight", &w.k_norm},
        {"ffn_norm.weight", &w.ffn_norm},
        {"post_attention_norm.weight", &w.post_attn_norm},
        {"post_ffw_norm.weight", &w.post_ffw_norm},
    };
    for (const auto& slot : vectors) {
      const auto* tensor =
          RequireTensor(reader, prefix + std::string(slot.suffix), error);
      if (tensor == nullptr) return false;
      if (!BindVector(*tensor, slot.target, error)) return false;
    }
  }

  // KV caches: SWA layers ring, global layers full context. F32 rows of
  // kv_dim (2 KV heads x 128).
  kv_all_k_.assign(geo_.layers, nullptr);
  kv_all_v_.assign(geo_.layers, nullptr);
  for (std::uint32_t l = 0; l < geo_.layers; ++l) {
    const bool swa = geo_.swa[l] != 0;
    const std::size_t rows = swa ? ring_rows_ : limit_;
    void *k = nullptr, *v = nullptr;
    if (!Ok(hipMalloc(&k, rows * kv_dim_ * sizeof(float)), "kv k", error) ||
        !Ok(hipMalloc(&v, rows * kv_dim_ * sizeof(float)), "kv v", error))
      return false;
    kv_all_k_[l] = k;
    kv_all_v_[l] = v;
    kv_bytes_ += 2 * rows * kv_dim_ * sizeof(float);
  }

  // Scratch, sized for one full chunk.
  const std::size_t n = kPrefillChunk;
  auto Scratch = [&](void** ptr, std::size_t bytes, const char* what) {
    if (!Ok(hipMalloc(ptr, bytes), what, error)) return false;
    scratch_bytes_ += bytes;
    return true;
  };
  if (!Scratch(reinterpret_cast<void**>(&tokens_dev_), n * sizeof(std::int32_t),
               "tokens scratch") ||
      !Scratch(reinterpret_cast<void**>(&h0_), n * geo_.hidden * 4, "h0") ||
      !Scratch(reinterpret_cast<void**>(&h1_), n * geo_.hidden * 4, "h1") ||
      !Scratch(reinterpret_cast<void**>(&xn_), n * geo_.hidden * 4, "xn") ||
      !Scratch(reinterpret_cast<void**>(&xn2_), n * geo_.hidden * 4, "xn2") ||
      !Scratch(reinterpret_cast<void**>(&q_), n * qdim * 4, "q") ||
      !Scratch(reinterpret_cast<void**>(&gate_), n * qdim * 4, "gate") ||
      !Scratch(reinterpret_cast<void**>(&k_), n * kv_dim_ * 4, "k") ||
      !Scratch(reinterpret_cast<void**>(&v_), n * kv_dim_ * 4, "v") ||
      !Scratch(reinterpret_cast<void**>(&att_), n * qdim * 4, "att") ||
      !Scratch(reinterpret_cast<void**>(&y_), n * geo_.hidden * 4, "y") ||
      !Scratch(reinterpret_cast<void**>(&y2_), n * geo_.hidden * 4, "y2") ||
      !Scratch(reinterpret_cast<void**>(&ga_), n * geo_.ffn * 4, "ga") ||
      !Scratch(reinterpret_cast<void**>(&up_), n * geo_.ffn * 4, "up") ||
      !Scratch(reinterpret_cast<void**>(&act_), n * geo_.ffn * 4, "act") ||
      !Scratch(&q8_, hip::QuantizedActivationBytes(n, geo_.ffn), "q8 acts") ||
      !Scratch(reinterpret_cast<void**>(&logits_dev_),
               geo_.vocab * sizeof(float), "logits"))
    return false;
  logits_.resize(geo_.vocab);
  return true;
}

Runtime::~Runtime() {
  const auto free_all = [](void* ptr) {
    if (ptr != nullptr) (void)hipFree(ptr);
  };
  for (auto* k : kv_all_k_) free_all(k);
  for (auto* v : kv_all_v_) free_all(v);
  free_all(embd_.p);
  free_all(output_.p);
  free_all(const_cast<float*>(output_norm_));
  free_all(rope_inv_);
  for (auto& w : layers_) {
    free_all(w.q.p);
    free_all(w.k.p);
    free_all(w.v.p);
    free_all(w.gate.p);
    free_all(w.attn_out.p);
    free_all(w.ffn_gate.p);
    free_all(w.ffn_up.p);
    free_all(w.ffn_down.p);
    free_all(const_cast<float*>(w.attn_norm));
    free_all(const_cast<float*>(w.q_norm));
    free_all(const_cast<float*>(w.k_norm));
    free_all(const_cast<float*>(w.ffn_norm));
    free_all(const_cast<float*>(w.post_attn_norm));
    free_all(const_cast<float*>(w.post_ffw_norm));
  }
  free_all(tokens_dev_);
  free_all(h0_);
  free_all(h1_);
  free_all(xn_);
  free_all(xn2_);
  free_all(q_);
  free_all(k_);
  free_all(v_);
  free_all(gate_);
  free_all(att_);
  free_all(y_);
  free_all(y2_);
  free_all(ga_);
  free_all(up_);
  free_all(act_);
  free_all(q8_);
  free_all(logits_dev_);
  if (stream_ != nullptr) (void)hipStreamDestroy(stream_);
}

bool Runtime::BindMatrix(const core::GgufTensorInfo& tensor, Mat* out,
                         bool as_f16, std::string* error) {
  if (tensor.dimensions.size() != 2) {
    Fail(error, "matrix tensor is not 2-D");
    return false;
  }
  const auto cols = tensor.dimensions[0];
  const auto rows = tensor.dimensions[1];
  if (cols == 0 || rows == 0) {
    Fail(error, "matrix tensor is empty");
    return false;
  }

  // Packed path: the K-quant GEMM kernels dequantize on the fly, so the trunk
  // stays at the file's 16 GB instead of a 56 GB F16 expansion.
  if (!as_f16 && tensor.type != core::GgmlType::kF16) {
    if (tensor.size_bytes == 0 || tensor.data == nullptr) {
      Fail(error, "matrix tensor has no payload");
      return false;
    }
    if (!Ok(hipMalloc(&out->p, tensor.size_bytes), "weight alloc", error))
      return false;
    if (!Ok(hipMemcpy(out->p, tensor.data, tensor.size_bytes,
                      hipMemcpyHostToDevice),
             "weight upload", error))
      return false;
    out->t = tensor.type;
    weights_bytes_ += tensor.size_bytes;
    return true;
  }

  if (cols % kQ4KBlockElems != 0) {
    Fail(error, "matrix cols are not Q4_K-block aligned");
    return false;
  }
  const std::size_t bytes =
      static_cast<std::size_t>(rows) * cols * sizeof(std::uint16_t);
  if (!Ok(hipMalloc(&out->p, bytes), "weight alloc", error)) return false;
  out->t = core::GgmlType::kF16;

  if (tensor.type == core::GgmlType::kF16) {
    if (!Ok(hipMemcpy(out->p, tensor.data, bytes, hipMemcpyHostToDevice),
             "F16 weight upload", error))
      return false;
    weights_bytes_ += bytes;
    return true;
  }
  if (tensor.type != core::GgmlType::kQ4_K) {
    Fail(error, std::string("unsupported weight type ") +
                    std::string(core::ToString(tensor.type)));
    (void)hipFree(out->p);
    out->p = nullptr;
    return false;
  }

  const std::size_t row_bytes =
      cols / kQ4KBlockElems * kQ4KBlockBytes;
  const std::size_t chunk = std::max<std::size_t>(
      1, std::min<std::size_t>(rows, kStageBudget / (cols * 6)));
  std::vector<float> f32(chunk * cols);
  std::vector<std::uint16_t> f16(chunk * cols);
  const auto* src = static_cast<const std::uint8_t*>(tensor.data);
  for (std::size_t r0 = 0; r0 < rows; r0 += chunk) {
    const std::size_t nr = std::min(chunk, rows - r0);
    for (std::size_t r = 0; r < nr; ++r)
      quant::DequantizeQ4_K(src + (r0 + r) * row_bytes,
                            f32.data() + r * cols, cols);
    for (std::size_t i = 0; i < nr * cols; ++i)
      f16[i] = std::bit_cast<std::uint16_t>(static_cast<_Float16>(f32[i]));
    if (!Ok(hipMemcpy(static_cast<std::uint8_t*>(out->p) + r0 * cols * 2,
                      f16.data(), nr * cols * sizeof(std::uint16_t),
                      hipMemcpyHostToDevice),
             "weight upload", error))
      return false;
  }
  weights_bytes_ += bytes;
  return true;
}

bool Runtime::BindVector(const core::GgufTensorInfo& tensor,
                         const float** device, std::string* error) {
  if (tensor.type != core::GgmlType::kF32) {
    Fail(error, std::string("norm vector is not F32 (") +
                    std::string(core::ToString(tensor.type)) + ")");
    return false;
  }
  const std::size_t bytes = tensor.ElementCount() * sizeof(float);
  void* raw = nullptr;
  if (!Ok(hipMalloc(&raw, bytes), "norm alloc", error)) return false;
  if (!Ok(hipMemcpy(raw, tensor.data, bytes, hipMemcpyHostToDevice),
           "norm upload", error))
    return false;
  *device = static_cast<const float*>(raw);
  weights_bytes_ += bytes;
  return true;
}

bool Runtime::Gemm(const Mat& w, const float* x, float* y, std::uint32_t m,
                   std::uint32_t n, std::uint32_t k, std::string* error) const {
  if (w.p == nullptr) {
    Fail(error, "GEMM on an unbound weight");
    return false;
  }
  if (n == 1) {
    // Decode: one warp per output row, quant blocks dequantized in registers.
    hip::LaunchQ8KBlockGEMV(w.p, w.t, x, y, m, k, stream_);
  } else {
    // Prefill: quantize the activations once, then a WMMA tile over (m, n).
    hip::LaunchQuantizeActivationQ8_1FromFp32(x, q8_, n, k, stream_);
    hip::LaunchBatchedQuantGEMMPreQuantized(w.t, w.p, q8_, y, n, m, k,
                                            stream_);
  }
  return Ok(hipGetLastError(), "GEMM launch", error);
}

bool Runtime::Forward(const std::int32_t* tokens, std::size_t n,
                      std::uint32_t position, std::string* error) {
  if (n == 0 || n > kPrefillChunk) {
    Fail(error, "chunk size out of range");
    return false;
  }
  if (static_cast<std::uint64_t>(position) + n > limit_) {
    Fail(error, "position exceeds the context limit");
    return false;
  }
  if (!Ok(hipMemcpyAsync(tokens_dev_, tokens, n * sizeof(std::int32_t),
                         hipMemcpyHostToDevice, stream_),
           "tokens upload", error))
    return false;

  const auto H = geo_.hidden;
  const auto F = geo_.ffn;
  const auto qdim = geo_.heads * geo_.head_dim;
  float* hc = h0_;
  float* hn = h1_;

  KEmbedRmsNorm(tokens_dev_, embd_.p, hc, geo_.norm_epsilon,
                static_cast<std::uint32_t>(n), H, stream_);
  for (std::uint32_t l = 0; l < geo_.layers; ++l) {
    const Layer& w = layers_[l];
    const bool swa = geo_.swa[l] != 0;
    KRmsNorm32(hc, w.attn_norm, xn_, geo_.norm_epsilon,
               static_cast<std::uint32_t>(n), H, stream_);
    if (!Gemm(w.q, xn_, q_, qdim, static_cast<std::uint32_t>(n), H, error))
      return false;
    if (!Gemm(w.k, xn_, k_, kv_dim_, static_cast<std::uint32_t>(n), H, error))
      return false;
    if (!Gemm(w.v, xn_, v_, kv_dim_, static_cast<std::uint32_t>(n), H, error))
      return false;
    if (!Gemm(w.gate, xn_, gate_, qdim, static_cast<std::uint32_t>(n), H,
              error))
      return false;
    KQkNormRope(q_, k_, w.q_norm, w.k_norm, rope_inv_, geo_.norm_epsilon,
                position, swa ? 1 : 0, static_cast<std::uint32_t>(n),
                geo_.heads, geo_.kv_heads, geo_.head_dim, stream_);
    KKvWrite(k_, v_, kv_all_k_[l], kv_all_v_[l], swa ? 1 : 0, ring_rows_,
             position, static_cast<std::uint32_t>(n), kv_dim_, stream_);
    KAttn(q_, kv_all_k_[l], kv_all_v_[l], gate_, att_, swa ? 1 : 0, ring_rows_,
          geo_.sliding_window, position, static_cast<std::uint32_t>(n),
          geo_.heads, geo_.kv_heads, geo_.head_dim, attn_scale_, stream_);
    if (!Gemm(w.attn_out, att_, y_, H, static_cast<std::uint32_t>(n), qdim,
              error))
      return false;
    KAddNorm(y_, hc, w.post_attn_norm, hn, kPostNormEpsilon,
             static_cast<std::uint32_t>(n), H, stream_);
    KRmsNorm32(hn, w.ffn_norm, xn2_, geo_.norm_epsilon,
               static_cast<std::uint32_t>(n), H, stream_);
    if (!Gemm(w.ffn_gate, xn2_, ga_, F, static_cast<std::uint32_t>(n), H,
              error))
      return false;
    if (!Gemm(w.ffn_up, xn2_, up_, F, static_cast<std::uint32_t>(n), H, error))
      return false;
    KSwiGLU(ga_, up_, act_,
            static_cast<std::uint64_t>(n) * F, stream_);
    if (!Gemm(w.ffn_down, act_, y2_, H, static_cast<std::uint32_t>(n), F,
              error))
      return false;
    KAddNorm(y2_, hn, w.post_ffw_norm, hc, kPostNormEpsilon,
             static_cast<std::uint32_t>(n), H, stream_);
  }

  // Head on the last row only: its logits are the sampling frontier.
  KRmsNorm32(hc + (n - 1) * H, output_norm_, xn_, geo_.norm_epsilon, 1, H,
             stream_);
  if (!Gemm(output_, xn_, logits_dev_, geo_.vocab, 1, H, error)) return false;
  KSoftcap(logits_dev_, geo_.logit_scale, geo_.logit_softcapping, geo_.vocab,
           stream_);
  if (!Ok(hipMemcpyAsync(logits_.data(), logits_dev_,
                         logits_.size() * sizeof(float),
                         hipMemcpyDeviceToHost, stream_),
           "logits download", error))
    return false;
  return Ok(hipStreamSynchronize(stream_), "forward sync", error);
}

}  // namespace gufo::models::muse_glimmer