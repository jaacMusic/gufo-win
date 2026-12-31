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

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "osmos/gpu/fq4.h"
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
/// Weight-bind workers. libosmos measured 6.85-6.98 GB/s at 4-8 threads on
/// this APU; 8 sits at the top of that band.
constexpr std::size_t kLoadWorkers = 8;
/// Rows of an F16 expansion bound per job. The embedding's Q4_K -> F16
/// dequant is ~11.6 s of CPU work as one job (measured on the 30B trunk) and
/// would straggle the whole bind phase; row-range jobs keep every job at
/// ~0.2 s. DequantizeQ4_K is row-independent, so the split is bit-neutral.
constexpr std::size_t kExpandRowsPerJob = 4096;

void Fail(std::string* error, std::string message) {
  if (error != nullptr && error->empty())
    *error = std::move(message);
}

bool Ok(hipError_t err, const char* what, std::string* error) {
  if (err == hipSuccess)
    return true;
  Fail(error, std::string(what) + ": " + hipGetErrorString(err));
  return false;
}

const core::GgufTensorInfo* RequireTensor(const core::GgufReader& reader,
                                          const std::string& name,
                                          std::string* error) {
  const auto* tensor = reader.FindTensor(name);
  if (tensor == nullptr)
    Fail(error, "missing tensor " + name);
  return tensor;
}

/// GGUF 2-D dims are [contiguous, slow]; a projection matrix is
/// [in, out] with `in` the GEMM's k and `out` its m.
bool CheckDims(const core::GgufTensorInfo& tensor, std::uint64_t cols,
               std::uint64_t rows, const std::string& name,
               std::string* error) {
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

/// One pinned-chunk upload: the head of `stage` holds `bytes` ready. The copy
/// runs on the calling worker's own non-blocking stream and is synchronized
/// before that worker refills the staging, so no two workers share a buffer
/// or a queue.
bool FlushChunk(void* dst, std::size_t bytes, void* stage, hipStream_t stream,
                const char* what, std::string* error) {
  if (!Ok(hipMemcpyAsync(dst, stage, bytes, hipMemcpyHostToDevice, stream),
          what, error))
    return false;
  return Ok(hipStreamSynchronize(stream), what, error);
}

/// Mapped-GGUF source -> pinned staging -> VRAM, one kStageBudget chunk at a
/// time: the CPU-side staging read parallelizes the page-in across workers,
/// and the DMA then runs from pinned memory.
bool UploadPacked(void* dst, const void* src, std::size_t bytes, void* stage,
                  hipStream_t stream, const char* what, std::string* error) {
  const auto* from = static_cast<const std::uint8_t*>(src);
  auto* to = static_cast<std::uint8_t*>(dst);
  for (std::size_t off = 0; off < bytes;) {
    const std::size_t n = std::min<std::size_t>(kStageBudget, bytes - off);
    std::memcpy(stage, from + off, n);
    if (!FlushChunk(to + off, n, stage, stream, what, error))
      return false;
    off += n;
  }
  return true;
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

  if (!Ok(hipSetDevice(0), "hipSetDevice", error))
    return false;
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
    invfreq[j] =
        std::pow(geo_.rope_freq_base, -(2.0F * static_cast<float>(j)) /
                                          static_cast<float>(geo_.head_dim));
  if (!Ok(hipMalloc(&rope_inv_, invfreq.size() * sizeof(float)), "rope table",
          error))
    return false;
  if (!Ok(hipMemcpy(rope_inv_, invfreq.data(), invfreq.size() * sizeof(float),
                    hipMemcpyHostToDevice),
          "rope table upload", error))
    return false;

  // Embedding + head: [hidden, vocab], each vocabulary row contiguous.
  const auto* embd = RequireTensor(reader, "token_embd.weight", error);
  if (embd == nullptr ||
      !CheckDims(*embd, geo_.hidden, geo_.vocab, "token_embd.weight", error))
    return false;
  const auto* head = RequireTensor(reader, "output.weight", error);
  if (head == nullptr ||
      !CheckDims(*head, geo_.hidden, geo_.vocab, "output.weight", error))
    return false;
  const auto* out_norm = RequireTensor(reader, "output_norm.weight", error);
  if (out_norm == nullptr)
    return false;
  if (!BindVector(*out_norm, &output_norm_, error))
    return false;

  // FQ4 uniformity flag: one reusable device int32, allocated before the
  // bind phase because RepackFq4 (below) drives fq4_check_q4k through it.
  if (!Ok(hipMalloc(&fq4_uniform_, sizeof(std::int32_t)), "fq4 flag", error))
    return false;
  scratch_bytes_ += sizeof(std::int32_t);

  // Weight-bind jobs. Every matrix is resolved and dimension-checked up
  // front, in the old sequential order, then bound in parallel: the ~15 GB
  // read is the bottleneck and each worker stages through its own pinned
  // buffer on its own stream. Bit-identity: the same per-element dequant
  // math and byte copies, into per-matrix destination buffers.
  struct Job {
    const core::GgufTensorInfo* tensor;
    Mat* target;
    bool as_f16;
    bool repack;  // layer projections get the FQ4 copy; embd/head never do
    // Rows [row0, row1) of an expanded matrix to bind; row1 == 0 means the
    // whole matrix through BindMatrix (which allocates).
    std::size_t row0{0}, row1{0};
  };
  std::vector<Job> jobs;
  jobs.reserve(2 + static_cast<std::size_t>(geo_.layers) * 8);
  // The embedding expansion dequantizes on the CPU: split it into row-range
  // jobs over a pre-allocated buffer so no single job straggles the phase.
  // Any other source type (or a misaligned shape) stays one BindMatrix job,
  // which reproduces the original type/alignment errors.
  const auto embd_cols = embd->dimensions[0];
  const auto embd_rows = embd->dimensions[1];
  if (embd->type == core::GgmlType::kQ4_K && embd_cols != 0 &&
      embd_cols % kQ4KBlockElems == 0 && embd_rows != 0) {
    const std::size_t bytes =
        static_cast<std::size_t>(embd_rows) * embd_cols * sizeof(std::uint16_t);
    if (!Ok(hipMalloc(&embd_.p, bytes), "weight alloc", error))
      return false;
    embd_.t = core::GgmlType::kF16;
    weights_bytes_ += bytes;
    for (std::size_t r0 = 0; r0 < embd_rows; r0 += kExpandRowsPerJob)
      jobs.push_back({embd, &embd_, /*as_f16=*/true, /*repack=*/false, r0,
                      r0 + std::min(kExpandRowsPerJob, embd_rows - r0)});
  } else {
    jobs.push_back({embd, &embd_, /*as_f16=*/true, /*repack=*/false});
  }
  jobs.push_back({head, &output_, /*as_f16=*/false, /*repack=*/false});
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
      jobs.push_back({tensor, slot.target, /*as_f16=*/false, /*repack=*/true});
    }
  }

  // Bind phase: kLoadWorkers workers pull matrix jobs; the calling thread
  // binds too, then joins. A worker failure stops the phase and surfaces
  // through *error with the first message, as the sequential loop did.
  std::atomic<std::size_t> next{0};
  std::atomic<bool> bind_failed{false};
  std::mutex mutex;
  std::string failure;
  const auto worker = [&]() {
    try {
      BindSlot slot;
      if (hipHostMalloc(&slot.stage, kStageBudget) != hipSuccess ||
          hipStreamCreateWithFlags(&slot.stream, hipStreamNonBlocking) !=
              hipSuccess) {
        std::lock_guard lock(mutex);
        if (failure.empty())
          failure = "weight bind staging allocation failed";
        bind_failed = true;
        return;
      }
      while (!bind_failed.load(std::memory_order_relaxed)) {
        const auto i = next.fetch_add(1);
        if (i >= jobs.size())
          break;
        std::string err;
        const bool ok = jobs[i].row1 == 0
                            ? BindMatrix(*jobs[i].tensor, jobs[i].target,
                                         jobs[i].as_f16, slot, &err)
                            : BindExpandedRows(
                                  *jobs[i].tensor, jobs[i].target, jobs[i].row0,
                                  jobs[i].row1 - jobs[i].row0, slot, &err);
        if (!ok) {
          std::lock_guard lock(mutex);
          if (failure.empty())
            failure = std::move(err);
          bind_failed = true;
          break;
        }
      }
      (void)hipStreamDestroy(slot.stream);
      (void)hipHostFree(slot.stage);
    } catch (const std::exception& e) {
      // A jthread that throws terminates; surface the failure instead.
      std::lock_guard lock(mutex);
      if (failure.empty())
        failure = std::string("weight bind worker failed: ") + e.what();
      bind_failed = true;
    }
  };
  std::vector<std::jthread> workers;
  try {
    for (std::size_t w = 1; w < kLoadWorkers; ++w)
      workers.emplace_back(worker);
    worker();
  } catch (const std::system_error& e) {
    std::lock_guard lock(mutex);
    if (failure.empty())
      failure = std::string("weight bind worker creation failed: ") + e.what();
    bind_failed = true;
  }
  // Join before anything downstream reads the bound buffers: once the queue
  // runs dry a worker may still be copying its last jobs.
  for (auto& w : workers)
    w.join();
  if (bind_failed) {
    Fail(error, failure);
    return false;
  }

  // Repack + norm phase (sequential): RepackFq4 drives the GPU on stream_
  // with a per-matrix readback. Uniform Q4_K -> FQ4 (W4A8) copy for the
  // prefill GEMM. Graceful: a non-uniform matrix, a misaligned shape or an
  // OOM leaves fq4 null and the Q8_1 path on `p` as the fallback (decode/
  // verify always use it). The fq4 orientation is rows = out features
  // (dims[1]), cols = in (dims[0]).
  for (const auto& job : jobs) {
    if (!job.repack)
      continue;
    if (!RepackFq4(*job.target, job.tensor->dimensions[1],
                   job.tensor->dimensions[0], error))
      return false;
  }
  for (std::uint32_t l = 0; l < geo_.layers; ++l) {
    Layer& w = layers_[l];
    const auto prefix = LayerPrefix(l);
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
      if (tensor == nullptr)
        return false;
      if (!BindVector(*tensor, slot.target, error))
        return false;
    }
  }
  // Drain the repack stream so a kernel failure is attributed here (not deep
  // in the first Forward) and log how much of the trunk got the FQ4 copy.
  if (!Ok(hipStreamSynchronize(stream_), "fq4 repack drain", error))
    return false;
  std::fprintf(stderr, "muse fq4: repacked %llu, skipped %llu\n",
               static_cast<unsigned long long>(fq4_repacked_),
               static_cast<unsigned long long>(fq4_skipped_));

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
    if (!Ok(hipMalloc(ptr, bytes), what, error))
      return false;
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
      !Scratch(&q8_ffn_, hip::QuantizedActivationBytes(n, geo_.ffn),
               "q8 ffn acts") ||
      !Scratch(reinterpret_cast<void**>(&logits_dev_),
               kMaxVerifyRows * geo_.vocab * sizeof(float), "logits"))
    return false;
  // FQ4 W4A8 prefill activation bundles: int8 gs=32 quant of the hidden, ffn
  // and attention-output widths, one chunk deep (~18 MB total).
  const auto Fq4Bundle = [&](Fq4Bufs& b, std::uint64_t cols) {
    return Scratch(reinterpret_cast<void**>(&b.q), n * cols, "fq4 q") &&
           Scratch(reinterpret_cast<void**>(&b.sx),
                   n * (cols / 32) * sizeof(float), "fq4 sx") &&
           Scratch(reinterpret_cast<void**>(&b.xsum),
                   n * (cols / 256) * sizeof(float), "fq4 xsum");
  };
  if (!Fq4Bundle(fq4_h_, geo_.hidden) || !Fq4Bundle(fq4_f_, geo_.ffn) ||
      !Fq4Bundle(fq4_att_, qdim))
    return false;
  // WMMA prefill attention partial pool. The libosmos sizing formula scales
  // with the context; cap it and let the core flush more often when the pool
  // is smaller than the formula wants (flushing stays correct, just costs
  // extra launches at very deep contexts).
  attn_scratch_bytes_ = std::min<std::uint64_t>(
      KAttnWmmaScratchBytes(kPrefillChunk, geo_.heads, limit_,
                            geo_.sliding_window),
      96ULL << 20);
  if (!Scratch(&attn_scratch_, attn_scratch_bytes_, "attn wmma scratch"))
    return false;
  logits_.resize(geo_.vocab);
  return true;
}

Runtime::~Runtime() {
  const auto free_all = [](void* ptr) {
    if (ptr != nullptr)
      (void)hipFree(ptr);
  };
  for (auto* k : kv_all_k_)
    free_all(k);
  for (auto* v : kv_all_v_)
    free_all(v);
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
    free_all(w.q.fq4);
    free_all(w.k.fq4);
    free_all(w.v.fq4);
    free_all(w.gate.fq4);
    free_all(w.attn_out.fq4);
    free_all(w.ffn_gate.fq4);
    free_all(w.ffn_up.fq4);
    free_all(w.ffn_down.fq4);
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
  free_all(attn_scratch_);
  free_all(q8_);
  free_all(q8_ffn_);
  free_all(fq4_h_.q);
  free_all(fq4_h_.sx);
  free_all(fq4_h_.xsum);
  free_all(fq4_f_.q);
  free_all(fq4_f_.sx);
  free_all(fq4_f_.xsum);
  free_all(fq4_att_.q);
  free_all(fq4_att_.sx);
  free_all(fq4_att_.xsum);
  free_all(fq4_uniform_);
  free_all(logits_dev_);
  free_all(tap_feat_);
  if (stream_ != nullptr)
    (void)hipStreamDestroy(stream_);
}

bool Runtime::BindMatrix(const core::GgufTensorInfo& tensor, Mat* out,
                         bool as_f16, BindSlot& slot, std::string* error) {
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
    if (!UploadPacked(out->p, tensor.data, tensor.size_bytes, slot.stage,
                      slot.stream, "weight upload", error))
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
  if (!Ok(hipMalloc(&out->p, bytes), "weight alloc", error))
    return false;
  out->t = core::GgmlType::kF16;

  if (tensor.type == core::GgmlType::kF16) {
    if (!UploadPacked(out->p, tensor.data, bytes, slot.stage, slot.stream,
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

  if (!BindExpandedRows(tensor, out, 0, rows, slot, error))
    return false;
  weights_bytes_ += bytes;
  return true;
}

bool Runtime::BindExpandedRows(const core::GgufTensorInfo& tensor, Mat* out,
                               std::size_t row0, std::size_t nrows,
                               BindSlot& slot, std::string* error) {
  const auto cols = tensor.dimensions[0];
  const std::size_t row_bytes = cols / kQ4KBlockElems * kQ4KBlockBytes;
  const std::size_t chunk = std::max<std::size_t>(
      1, std::min<std::size_t>(nrows, kStageBudget / (cols * 6)));
  std::vector<float> f32(chunk * cols);
  // The F16 chunk is converted straight into the worker's pinned staging
  // (chunk*cols*2 <= kStageBudget/3) and uploads from there.
  auto* f16 = static_cast<std::uint16_t*>(slot.stage);
  const auto* src = static_cast<const std::uint8_t*>(tensor.data);
  auto* dst = static_cast<std::uint8_t*>(out->p);
  for (std::size_t r = 0; r < nrows; r += chunk) {
    const std::size_t nr = std::min(chunk, nrows - r);
    for (std::size_t i = 0; i < nr; ++i)
      quant::DequantizeQ4_K(src + (row0 + r + i) * row_bytes,
                            f32.data() + i * cols, cols);
    for (std::size_t i = 0; i < nr * cols; ++i)
      f16[i] = std::bit_cast<std::uint16_t>(static_cast<_Float16>(f32[i]));
    if (!FlushChunk(dst + (row0 + r) * cols * 2,
                    nr * cols * sizeof(std::uint16_t), slot.stage, slot.stream,
                    "weight upload", error))
      return false;
  }
  return true;
}

bool Runtime::RepackFq4(Mat& m, std::uint64_t rows, std::uint64_t cols,
                        std::string* error) {
  // Only the packed Q4_K trunk matrices repack. F16, unbound, misaligned
  // shapes and non-uniform blocks are silently left on the Q8_1 path on `p`.
  if (m.t != core::GgmlType::kQ4_K || m.p == nullptr || rows % 16 != 0 ||
      cols % 256 != 0)
    return true;
  if (!Ok(hipMemsetAsync(fq4_uniform_, 0, sizeof(std::int32_t), stream_),
          "fq4 flag init", error))
    return false;
  if (!fq4_check_q4k(m.p, static_cast<std::uint32_t>(rows),
                     static_cast<std::uint32_t>(cols), fq4_uniform_, stream_)) {
    Fail(error, "fq4 uniformity check");
    return false;
  }
  std::int32_t flag = 0;
  if (!Ok(hipMemcpyAsync(&flag, fq4_uniform_, sizeof(flag),
                         hipMemcpyDeviceToHost, stream_),
          "fq4 flag readback", error) ||
      !Ok(hipStreamSynchronize(stream_), "fq4 check sync", error))
    return false;
  if (flag != 1) {
    ++fq4_skipped_;
    std::fprintf(stderr, "muse fq4: non-uniform, Q8_1 kept (%llu x %llu)\n",
                 static_cast<unsigned long long>(rows),
                 static_cast<unsigned long long>(cols));
    return true;
  }
  const std::size_t bytes = FQ4_MAT_BYTES(rows, cols);
  void* fq = nullptr;
  if (hipMalloc(&fq, bytes) != hipSuccess) {
    // Out of memory is not fatal: this matrix stays on the proven Q8_1 path.
    ++fq4_skipped_;
    std::fprintf(stderr, "muse fq4: OOM, Q8_1 kept (%llu x %llu)\n",
                 static_cast<unsigned long long>(rows),
                 static_cast<unsigned long long>(cols));
    return true;
  }
  m.fq4 = fq;
  weights_bytes_ += bytes;
  ++fq4_repacked_;
  if (!fq4_repack_q4k(m.p, static_cast<std::uint32_t>(rows),
                      static_cast<std::uint32_t>(cols), m.fq4, stream_)) {
    Fail(error, "fq4 repack");
    return false;
  }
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
  if (!Ok(hipMalloc(&raw, bytes), "norm alloc", error))
    return false;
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
    hip::LaunchBatchedQuantGEMMPreQuantized(w.t, w.p, q8_, y, n, m, k, stream_);
  }
  return Ok(hipGetLastError(), "GEMM launch", error);
}

bool Runtime::Forward(const std::int32_t* tokens, std::size_t n,
                      std::uint32_t position, std::string* error,
                      std::size_t score_rows) {
  if (score_rows > kMaxVerifyRows || score_rows > n) {
    Fail(error, "scored rows out of range");
    return false;
  }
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
  const bool pre = n > 1;
  // FQ4 W4A8 GEMMs are prefill-only: decode (n=1) and verify (n<=17) stay on
  // the proven bit-identical Q8_1 path. n>=32 matches the MH attention kernel.
  const bool fq4_pre = n >= 32;
  const std::size_t rows = score_rows != 0 ? score_rows : 1;
  const std::size_t tap_width =
      tap_slots_.empty()
          ? 0
          : geo_.hidden *
                (1 + *std::max_element(tap_slots_.begin(), tap_slots_.end()));
  const bool fused_norm_quant = hip::IsFusedRMSNormQuantizeQ8_1Supported(H);
  // Prefill only: norm a row and quantize it for the Q8_1 GEMM path in one
  // pass per projection group (decode uses the FP32 GEMV path).
  const auto pre_norm_quant = [&](const float* src, const float* w,
                                  void* q8_out) {
    if (fused_norm_quant) {
      hip::LaunchBatchedFusedRMSNormQuantizeQ8_1(
          src, nullptr, w, nullptr, q8_out, n, H, geo_.norm_epsilon, stream_);
    } else {
      KRmsNorm32(src, w, xn_, geo_.norm_epsilon, static_cast<std::uint32_t>(n),
                 H, stream_);
      hip::LaunchQuantizeActivationQ8_1FromFp32(xn_, q8_out, n, H, stream_);
    }
  };
  const auto pre_gemm = [&](const Mat& w, const void* q8_x, float* y,
                            std::uint32_t m, std::uint32_t k) {
    hip::LaunchBatchedQuantGEMMPreQuantized(w.t, w.p, q8_x, y, n, m, k,
                                            stream_);
  };
  float* hc = h0_;
  float* hn = h1_;

  KEmbedRmsNorm(tokens_dev_, embd_.p, hc, geo_.norm_epsilon,
                static_cast<std::uint32_t>(n), H, stream_);
  for (std::uint32_t l = 0; l < geo_.layers; ++l) {
    const Layer& w = layers_[l];
    const bool swa = geo_.swa[l] != 0;
    if (fq4_pre && w.q.fq4 && w.k.fq4 && w.v.fq4 && w.gate.fq4) {
      // W4A8: one int8 quantization of the normed rows feeds all four
      // projections through a single multi-slice GEMM (no FP32 activation).
      const Fq4Act a = {fq4_h_.q,
                        fq4_h_.sx,
                        fq4_h_.xsum,
                        H,
                        static_cast<std::uint32_t>(kPrefillChunk),
                        nullptr};
      if (!fq4_rms_quant(hc, H, w.attn_norm, geo_.norm_epsilon,
                         static_cast<std::uint32_t>(n), H, nullptr, 0, &a,
                         stream_)) {
        Fail(error, "fq4 attn rms_quant");
        return false;
      }
      const Fq4Out outs[4] = {
          {w.q.fq4, qdim, q_, qdim},
          {w.k.fq4, kv_dim_, k_, kv_dim_},
          {w.v.fq4, kv_dim_, v_, kv_dim_},
          {w.gate.fq4, qdim, gate_, qdim},
      };
      if (!fq4_mat_multi(outs, 4, H, &a, static_cast<std::uint32_t>(n),
                         stream_)) {
        Fail(error, "fq4 qkvg mat_multi");
        return false;
      }
    } else if (pre) {
      // One activation quantization feeds q/k/v/gate: all four read the same
      // normed rows.
      pre_norm_quant(hc, w.attn_norm, q8_);
      // k/v are m=256 (2 row tiles each): separate launches pay a ~140 us
      // wave for 0.96 MB apiece. One merged launch shares the q/gate wave.
      if (w.q.t == w.k.t && w.q.t == w.v.t && w.q.t == w.gate.t) {
        const std::size_t ms[4] = {qdim, kv_dim_, kv_dim_, qdim};
        const void* ws[4] = {w.q.p, w.k.p, w.v.p, w.gate.p};
        float* ys[4] = {q_, k_, v_, gate_};
        hip::LaunchBatchedQuantGEMMPreQuantizedMulti(w.q.t, ws, q8_, ys, ms, 4,
                                                     n, H, stream_);
      } else {
        pre_gemm(w.q, q8_, q_, qdim, H);
        pre_gemm(w.k, q8_, k_, kv_dim_, H);
        pre_gemm(w.v, q8_, v_, kv_dim_, H);
        pre_gemm(w.gate, q8_, gate_, qdim, H);
      }
    } else {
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
    }
    KQkNormRope(q_, k_, w.q_norm, w.k_norm, rope_inv_, geo_.norm_epsilon,
                position, swa ? 1 : 0, static_cast<std::uint32_t>(n),
                geo_.heads, geo_.kv_heads, geo_.head_dim, stream_);
    KKvWrite(k_, v_, kv_all_k_[l], kv_all_v_[l], swa ? 1 : 0, ring_rows_,
             position, static_cast<std::uint32_t>(n), kv_dim_, stream_);
    KAttn(q_, kv_all_k_[l], kv_all_v_[l], gate_, att_, swa ? 1 : 0, ring_rows_,
          geo_.sliding_window, position, static_cast<std::uint32_t>(n),
          geo_.heads, geo_.kv_heads, geo_.head_dim, attn_scale_, attn_scratch_,
          attn_scratch_bytes_, stream_);
    if (fq4_pre && w.attn_out.fq4) {
      const Fq4Act a = {fq4_att_.q,
                        fq4_att_.sx,
                        fq4_att_.xsum,
                        qdim,
                        static_cast<std::uint32_t>(kPrefillChunk),
                        nullptr};
      if (!fq4_quant_x(att_, qdim, static_cast<std::uint32_t>(n), qdim, &a,
                       stream_)) {
        Fail(error, "fq4 attn_out quant");
        return false;
      }
      if (!fq4_mat(w.attn_out.fq4, H, qdim, &a, static_cast<std::uint32_t>(n),
                   y_, H, stream_)) {
        Fail(error, "fq4 attn_out mat");
        return false;
      }
    } else if (!Gemm(w.attn_out, att_, y_, H, static_cast<std::uint32_t>(n),
                     qdim, error)) {
      return false;
    }
    KAddNorm(y_, hc, w.post_attn_norm, hn, kPostNormEpsilon,
             static_cast<std::uint32_t>(n), H, stream_);
    if (fq4_pre && w.ffn_gate.fq4 && w.ffn_up.fq4 && w.ffn_down.fq4) {
      // W4A8: norm+quantize once, fused gate/up/SwiGLU straight into the
      // ffn_down int8 activation, then the down projection. No FP32 gate/up
      // round trip and no separate SwiGLU launch.
      const Fq4Act ah = {fq4_h_.q,
                         fq4_h_.sx,
                         fq4_h_.xsum,
                         H,
                         static_cast<std::uint32_t>(kPrefillChunk),
                         nullptr};
      const Fq4Act af = {fq4_f_.q,
                         fq4_f_.sx,
                         fq4_f_.xsum,
                         F,
                         static_cast<std::uint32_t>(kPrefillChunk),
                         nullptr};
      if (!fq4_rms_quant(hn, H, w.ffn_norm, geo_.norm_epsilon,
                         static_cast<std::uint32_t>(n), H, nullptr, 0, &ah,
                         stream_)) {
        Fail(error, "fq4 ffn rms_quant");
        return false;
      }
      if (!fq4_gate_up_swiglu(w.ffn_gate.fq4, w.ffn_up.fq4, F, H, &ah,
                              static_cast<std::uint32_t>(n), &af, stream_)) {
        Fail(error, "fq4 gate_up_swiglu");
        return false;
      }
      if (!fq4_mat(w.ffn_down.fq4, H, F, &af, static_cast<std::uint32_t>(n),
                   y2_, H, stream_)) {
        Fail(error, "fq4 ffn_down mat");
        return false;
      }
    } else if (pre) {
      // gate/up share one norm+quantize; SwiGLU quantizes straight into the
      // ffn_down activation layout (no FP32 activation round trip).
      pre_norm_quant(hn, w.ffn_norm, q8_);
      pre_gemm(w.ffn_gate, q8_, ga_, F, H);
      pre_gemm(w.ffn_up, q8_, up_, F, H);
      hip::LaunchBatchedFusedSwiGLUQuantizeQ8_1(ga_, up_, q8_ffn_, n, F,
                                                stream_);
      pre_gemm(w.ffn_down, q8_ffn_, y2_, H, F);
    } else {
      KRmsNorm32(hn, w.ffn_norm, xn2_, geo_.norm_epsilon,
                 static_cast<std::uint32_t>(n), H, stream_);
      if (!Gemm(w.ffn_gate, xn2_, ga_, F, static_cast<std::uint32_t>(n), H,
                error))
        return false;
      if (!Gemm(w.ffn_up, xn2_, up_, F, static_cast<std::uint32_t>(n), H,
                error))
        return false;
      KSwiGLU(ga_, up_, act_, static_cast<std::uint64_t>(n) * F, stream_);
      if (!Gemm(w.ffn_down, act_, y2_, H, static_cast<std::uint32_t>(n), F,
                error))
        return false;
    }
    KAddNorm(y2_, hn, w.post_ffw_norm, hc, kPostNormEpsilon,
             static_cast<std::uint32_t>(n), H, stream_);
    if (tap_width != 0 && tap_slots_[l] >= 0 &&
        !Ok(hipMemcpy2DAsync(
                tap_feat_ + static_cast<std::size_t>(tap_slots_[l]) * H,
                tap_width * sizeof(float), hc, H * sizeof(float),
                H * sizeof(float), n, hipMemcpyDeviceToDevice, stream_),
            "tap copy", error))
      return false;
  }

  // Head: the last row only is the sampling frontier, unless verify asked for
  // the last `rows` rows.
  KRmsNorm32(hc + (n - rows) * H, output_norm_, xn_, geo_.norm_epsilon,
             static_cast<std::uint32_t>(rows), H, stream_);
  if (!Gemm(output_, xn_, logits_dev_, geo_.vocab,
            static_cast<std::uint32_t>(rows), H, error))
    return false;
  KSoftcap(logits_dev_, geo_.logit_scale, geo_.logit_softcapping,
           static_cast<std::uint64_t>(rows) * geo_.vocab, stream_);
  logits_.resize(rows * geo_.vocab);
  if (!Ok(hipMemcpyAsync(logits_.data(), logits_dev_,
                         logits_.size() * sizeof(float), hipMemcpyDeviceToHost,
                         stream_),
          "logits download", error))
    return false;
  return Ok(hipStreamSynchronize(stream_), "forward sync", error);
}

bool Runtime::EnableTaps(const std::vector<int>& slots, std::string* error) {
  if (!tap_slots_.empty() || slots.size() != geo_.layers) {
    Fail(error, "tap slots do not match the trunk");
    return false;
  }
  std::size_t width = 0;  // tap count; slots must be 0..width-1 or -1
  for (const int slot : slots)
    if (slot >= 0)
      ++width;
  std::fprintf(stderr,
               "muse EnableTaps: slots %zu layers %u width %zu first %d\n",
               slots.size(), geo_.layers, width, slots.empty() ? -9 : slots[0]);
  for (const int slot : slots) {
    if (slot < -1 || slot >= static_cast<int>(width)) {
      Fail(error, "tap slot out of range");
      return false;
    }
  }
  tap_slots_ = slots;
  const std::size_t bytes = kPrefillChunk * geo_.hidden * width * sizeof(float);
  if (!Ok(hipMalloc(&tap_feat_, bytes), "tap scratch", error))
    return false;
  scratch_bytes_ += bytes;
  return Ok(hipMemset(tap_feat_, 0, bytes), "tap clear", error);
}

std::uint64_t Runtime::StatePayloadBytes(
    std::uint32_t position) const noexcept {
  const std::uint64_t row = std::uint64_t{kv_dim_} * sizeof(float);
  std::uint64_t bytes = 0;
  for (std::size_t l = 0; l < layers_.size(); ++l) {
    const std::uint32_t rows =
        geo_.swa[l] != 0 ? std::min(position, geo_.sliding_window) : position;
    bytes += 2 * std::uint64_t{rows} * row;
  }
  return bytes;
}

bool Runtime::SaveState(std::vector<std::uint8_t>& out, std::uint32_t position,
                        std::string* error) const {
  out.assign(StatePayloadBytes(position), 0);
  if (out.empty())
    return true;
  const std::size_t row_bytes = kv_dim_ * sizeof(float);
  std::uint8_t* dst = out.data();
  bool ok = true;
  for (int pass = 0; pass < 2 && ok; ++pass) {
    const std::vector<void*>* const all = pass == 0 ? &kv_all_k_ : &kv_all_v_;
    for (std::size_t l = 0; l < layers_.size() && ok; ++l) {
      const bool swa = geo_.swa[l] != 0;
      const std::uint32_t first = swa && position > geo_.sliding_window
                                      ? position - geo_.sliding_window
                                      : 0;
      const std::uint32_t rows = position - first;
      if (rows == 0)
        continue;
      const std::uint32_t phys = swa ? first % ring_rows_ : first;
      // Ring rows are contiguous; the valid region wraps at most once
      // (rows <= window < ring_rows), so it is at most two 1-D blocks.
      std::uint32_t seg = rows;
      if (swa && phys + rows > ring_rows_)
        seg = ring_rows_ - phys;
      const std::uint8_t* src = static_cast<const std::uint8_t*>((*all)[l]) +
                                std::size_t{phys} * row_bytes;
      if (!Ok(hipMemcpyAsync(dst, src, std::size_t{seg} * row_bytes,
                             hipMemcpyDeviceToHost, stream_),
              "save state", error)) {
        ok = false;
        break;
      }
      dst += std::size_t{seg} * row_bytes;
      if (ok && swa && seg < rows) {
        if (!Ok(hipMemcpyAsync(dst, (*all)[l],
                               std::size_t{rows - seg} * row_bytes,
                               hipMemcpyDeviceToHost, stream_),
                "save state", error))
          ok = false;
        dst += std::size_t{rows - seg} * row_bytes;
      }
    }
  }
  if (ok && !Ok(hipStreamSynchronize(stream_), "save state sync", error))
    ok = false;
  return ok;
}

bool Runtime::LoadState(std::span<const std::uint8_t> in,
                        std::uint32_t position, std::string* error) {
  if (in.size() != StatePayloadBytes(position)) {
    Fail(error, "snapshot KV payload size mismatch");
    return false;
  }
  if (in.empty())
    return true;
  const std::size_t row_bytes = kv_dim_ * sizeof(float);
  const std::uint8_t* src = in.data();
  bool ok = true;
  for (int pass = 0; pass < 2 && ok; ++pass) {
    const std::vector<void*>* const all = pass == 0 ? &kv_all_k_ : &kv_all_v_;
    for (std::size_t l = 0; l < layers_.size() && ok; ++l) {
      const bool swa = geo_.swa[l] != 0;
      const std::uint32_t first = swa && position > geo_.sliding_window
                                      ? position - geo_.sliding_window
                                      : 0;
      const std::uint32_t rows = position - first;
      if (rows == 0)
        continue;
      const std::uint32_t phys = swa ? first % ring_rows_ : first;
      std::uint32_t seg = rows;
      if (swa && phys + rows > ring_rows_)
        seg = ring_rows_ - phys;
      if (!Ok(hipMemcpyAsync(static_cast<std::uint8_t*>((*all)[l]) +
                                 std::size_t{phys} * row_bytes,
                             src, std::size_t{seg} * row_bytes,
                             hipMemcpyHostToDevice, stream_),
              "load state", error)) {
        ok = false;
        break;
      }
      src += std::size_t{seg} * row_bytes;
      if (ok && swa && seg < rows) {
        if (!Ok(hipMemcpyAsync((*all)[l], src,
                               std::size_t{rows - seg} * row_bytes,
                               hipMemcpyHostToDevice, stream_),
                "load state", error))
          ok = false;
        src += std::size_t{rows - seg} * row_bytes;
      }
    }
  }
  if (ok && !Ok(hipStreamSynchronize(stream_), "load state sync", error))
    ok = false;
  return ok;
}

void Runtime::RestoreLogits(std::size_t row, std::span<const float> logits) {
  const std::size_t vocab = geo_.vocab;
  if (logits_.size() >= (row + 1) * vocab && logits.size() == vocab) {
    for (std::size_t i = 0; i < vocab; ++i)
      logits_[row * vocab + i] = logits[i];
  }
  if (logits_dev_ != nullptr && row < kMaxVerifyRows &&
      logits.size() == vocab) {
    (void)hipMemcpyAsync(logits_dev_ + row * vocab, logits.data(),
                         logits.size() * sizeof(float), hipMemcpyHostToDevice,
                         stream_);
  }
}

}  // namespace gufo::models::muse_glimmer