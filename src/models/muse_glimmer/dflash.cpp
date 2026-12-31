// DFlash-2 drafter for the Muse-Glimmer runtime (see dflash.hpp). Port of the
// A3B drafter (src/models/qwen36_a3b/dflash.cpp) onto the Muse trunk: the
// draft GGUF layout and the selector/conv/attention kernels are shared.
#include "src/models/muse_glimmer/dflash.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/models/muse_glimmer/kernels.hpp"
#include "src/models/qwen/hip/kernels/dflash_kernels.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"

namespace gufo::models::muse_glimmer {
std::size_t NanCount(const float* p, std::size_t n) {
  static std::vector<float> tmp;
  n = std::min<std::size_t>(n, 4000000);
  tmp.resize(n);
  if (hipMemcpy(tmp.data(), p, n * sizeof(float), hipMemcpyDeviceToHost) !=
      hipSuccess)
    return SIZE_MAX;
  std::size_t c = 0;
  for (float v : tmp)
    if (!std::isfinite(v))
      ++c;
  return c;
}
int g_dbg_inject = 0, g_dbg_draft = 0;
namespace {

namespace dk = gufo::hip::kernels;
constexpr std::size_t kDraftRows = kMaxVerifyRows;  // anchor + drafts

bool Fail(std::string* error, std::string message) {
  if (error != nullptr)
    *error = std::move(message);
  return false;
}

bool Ok(hipError_t err, const char* what, std::string* error) {
  if (err == hipSuccess)
    return true;
  return Fail(error, std::string(what) + ": " + hipGetErrorString(err));
}

std::uint16_t FloatToBf16(float f) {
  std::uint32_t u = std::bit_cast<std::uint32_t>(f);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<std::uint16_t>(u >> 16);
}

// Pinned-staging upload pattern, identical to Runtime::Init's bind phase
// (runtime.cpp); the two loaders are separate TUs, so the small helpers and
// their tuning constants are duplicated here rather than shared.
/// Host staging target per matrix upload chunk.
constexpr std::size_t kStageBudget = 32u << 20;
/// Weight-bind workers, matching kLoadWorkers in runtime.cpp.
constexpr std::size_t kLoadWorkers = 8;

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

/// Q8_0 codebook -> BF16 device buffer, chunked through the worker's pinned
/// staging. The per-element DequantizeQ8_0 + FloatToBf16 math is the loader's
/// own (the codebook widen is DFlash::Load's only converted copy); chunks end
/// on Q8_0 block boundaries (32 elements), so the split is bit-neutral, the
/// same argument as the trunk embedding's row-range jobs.
bool UploadCodebook(const core::GgufTensorInfo& tensor, void* dst,
                    std::size_t elems, void* stage, hipStream_t stream,
                    std::string* error) {
  const std::size_t chunk = std::max<std::size_t>(1, kStageBudget / (32 * 8));
  std::vector<float> f32(chunk * 32);
  auto* bf = static_cast<std::uint16_t*>(stage);
  const auto* src = static_cast<const std::uint8_t*>(tensor.data);
  auto* out = static_cast<std::uint8_t*>(dst);
  for (std::size_t e0 = 0; e0 < elems; e0 += chunk * 32) {
    const std::size_t ne = std::min(chunk * 32, elems - e0);
    quant::DequantizeQ8_0(src + e0 / 32 * 34, f32.data(), ne);
    for (std::size_t i = 0; i < ne; ++i)
      bf[i] = FloatToBf16(f32[i]);
    if (!FlushChunk(out + e0 * 2, ne * 2, stage, stream,
                    "DFlash codebook upload", error))
      return false;
  }
  return true;
}

struct DFlashLayer {
  Mat q, k, v, o, gate, up, down, attn_conv_proj, ffn_conv_proj;
  const float *attn_norm = nullptr, *ffn_norm = nullptr, *q_norm = nullptr,
              *k_norm = nullptr, *attn_conv_base = nullptr,
              *ffn_conv_base = nullptr;
  void* ring_k = nullptr;  // [capacity][kv_heads * head_dim] F32
  void* ring_v = nullptr;
};

// Scratch of one Draft call.
struct Scratch {
  std::int32_t* tok = nullptr;
  float *h = nullptr, *xn = nullptr, *dyn = nullptr, *conv = nullptr,
        *q = nullptr, *k = nullptr, *v = nullptr, *att = nullptr, *o = nullptr,
        *ga = nullptr, *up = nullptr, *f = nullptr, *sel = nullptr,
        *logits = nullptr, *conf = nullptr, *ps = nullptr, *inj_xn = nullptr,
        *inj_k = nullptr, *inj_v = nullptr;
  std::uint32_t* pi = nullptr;
  void* aq = nullptr;  // Q8_1 activations
};

}  // namespace

DFlash::~DFlash() {
  delete reinterpret_cast<Scratch*>(scratch_);
  for (void* p : owned_)
    if (p != nullptr)
      (void)hipFree(p);
}

bool DFlash::Gemm(const Mat& w, const float* x, float* y, std::uint32_t m,
                  std::size_t rows, std::uint32_t k, std::string* error) const {
  auto* sc = reinterpret_cast<Scratch*>(aq_scratch_);
  if (w.t == core::GgmlType::kBF16) {
    // The INT4 drafter ships conv/selector matrices as BF16; the quant GEMM
    // dispatch ignores BF16 and left those outputs unwritten.
    hip::LaunchExactBf16GEMMFp32SmallBatch(w.p, x, y, rows, m, k, s_);
    return Ok(hipGetLastError(), "DFlash BF16 GEMM", error);
  }
  if (rows == 1 &&
      (w.t == core::GgmlType::kQ8_0 || hip::detail::IsNativeWmmaQuant(w.t))) {
    hip::LaunchQ8KBlockGEMV(w.p, w.t, x, y, m, k, s_);
    return Ok(hipGetLastError(), "DFlash GEMV", error);
  }
  // Multi-row blocks read each weight once; a GEMV per row re-read the whole
  // drafter for every one of the sixteen draft rows.
  hip::LaunchQuantizeActivationQ8_1FromFp32(x, sc->aq, rows, k, s_);
  // Pass the weight's real type, NOT a hardcoded Q8_0: the drafter head
  // reuses the trunk lm_head (rt_->output_), which BindMatrix keeps at its
  // native (non-Q8_0) type. Mislabeling it Q8_0 made the kernel read the
  // wrong bytes and emit NaN logits for a fixed row subset (0% acceptance).
  hip::LaunchBatchedQuantGEMMPreQuantized(w.t, w.p, sc->aq, y, rows, m, k, s_);
  return Ok(hipGetLastError(), "DFlash GEMM", error);
}

std::shared_ptr<DFlash> DFlash::Load(const core::GgufReader& reader,
                                     Runtime* runtime,
                                     std::uint32_t max_context,
                                     std::string* error) {
  const auto arch = reader.GetMetadataString("general.architecture");
  if (!arch || *arch != "dflash")
    return Fail(error, "not a DFlash GGUF"), nullptr;
  auto d = std::shared_ptr<DFlash>(new DFlash(runtime, runtime->stream_));
  const auto u32 = [&](const char* key, std::uint32_t* out) {
    const auto v = reader.GetMetadataUint32(std::string("dflash.") + key);
    if (!v)
      return Fail(error, std::string("DFlash GGUF lacks dflash.") + key);
    *out = *v;
    return true;
  };
  std::uint32_t n_layers = 0;
  if (!u32("embedding_length", &d->hidden_) ||
      !u32("attention.head_count", &d->heads_) ||
      !u32("attention.head_count_kv", &d->kv_heads_) ||
      !u32("attention.key_length", &d->head_dim_) ||
      !u32("feed_forward_length", &d->ff_) || !u32("block_count", &n_layers) ||
      !u32("block_size", &d->block_size_) ||
      !u32("conv_kernel_size", &d->conv_k_) ||
      !u32("conv_group_size", &d->conv_g_) ||
      !u32("selector_rank", &d->sel_rank_) ||
      !u32("selector_top_k", &d->sel_topk_) ||
      !u32("attention.sliding_window", &d->window_))
    return nullptr;
  const float theta =
      reader.GetMetadataFloat32("dflash.rope.freq_base").value_or(1e7F);
  d->eps_ = reader.GetMetadataFloat32("dflash.attention.layer_norm_rms_epsilon")
                .value_or(1e-6F);
  const auto mask = reader.GetMetadataUint32("tokenizer.ggml.mask_token_id");
  if (!mask)
    return Fail(error, "DFlash GGUF lacks tokenizer.ggml.mask_token_id"),
           nullptr;
  d->mask_token_ = *mask;
  if (reader.GetMetadataBool("dflash.attention.causal").value_or(false))
    return Fail(error, "causal DFlash drafts are not supported"), nullptr;
  const auto H = runtime->geo_.hidden, F = runtime->geo_.ffn;
  const auto vocab = runtime->Vocab();
  if (d->hidden_ != H || d->heads_ % d->kv_heads_ != 0 || H % d->conv_g_ != 0 ||
      d->sel_topk_ > 16 || d->mask_token_ >= vocab || d->block_size_ < 2 ||
      n_layers == 0 || n_layers > 64)
    return Fail(error, "DFlash draft does not match the Muse trunk"), nullptr;

  std::vector<std::uint32_t> taps;
  if (const auto* m = reader.FindMetadata("dflash.target_layers")) {
    if (const auto* u = std::get_if<std::vector<std::uint64_t>>(&m->value))
      for (const auto x : *u)
        taps.push_back(static_cast<std::uint32_t>(x));
    if (const auto* s = std::get_if<std::vector<std::int64_t>>(&m->value))
      for (const auto x : *s)
        taps.push_back(static_cast<std::uint32_t>(x));
    std::fprintf(stderr, "muse dflash: meta type %u taps %zu:",
                 static_cast<unsigned>(m->type), taps.size());
    for (const auto t : taps)
      std::fprintf(stderr, " %u", t);
    std::fprintf(stderr, " (layers %u)\n", runtime->geo_.layers);
  }
  // Taps are layer-input indices: trunk layer N - 1's output (residual).
  std::vector<int> slots(runtime->geo_.layers, -1);
  for (std::size_t i = 0; i < taps.size(); ++i) {
    if (taps[i] == 0 || taps[i] > slots.size())
      return Fail(error, "DFlash target layer out of range"), nullptr;
    slots[taps[i] - 1] = static_cast<int>(i);
  }
  if (taps.empty() || !runtime->EnableTaps(slots, error))
    return nullptr;
  d->capacity_ = std::min(max_context, d->window_);
  d->scale_ = 1.0F / std::sqrt(static_cast<float>(d->head_dim_));
  d->dyn_ = 2 * d->conv_k_ * (H / d->conv_g_);

  const auto alloc = [&](std::size_t bytes, void** out, const char* what) {
    void* p = nullptr;
    if (!Ok(hipMalloc(&p, bytes), what, error))
      return false;
    d->owned_.push_back(p);
    *out = p;
    return true;
  };
  // Upload jobs for the parallel copy phase below: every matrix and codebook
  // is resolved, shape-checked and allocated here, in the old sequential
  // order; only the byte movement moves to the workers. The small F32 vector
  // copies (norms, conv bases) and the rope table stay inline: each is at
  // most ~100 KB, and Runtime::Init keeps its norm vectors sequential too.
  struct CopyJob {
    const core::GgufTensorInfo* tensor;  // mmap'd source, read-only
    void* dst;
    std::size_t bytes;  // raw-copy size
    std::size_t elems;  // != 0: Q8_0 -> BF16 codebook widen job
    const char* what;   // upload-failure label, as the sequential loop used
  };
  std::vector<CopyJob> jobs;
  // [rows, cols] GGML matrix -> device, verbatim. The Q8_0 drafter ships Q8_0
  // matrices and the official INT4 one ships Q4_K; Gemm dispatches on the real
  // type, as it already does for the borrowed trunk head.
  const auto matrix = [&](const char* name, std::size_t rows, std::size_t cols,
                          Mat* out) {
    const auto* t = reader.FindTensor(name);
    if (t == nullptr || t->ElementCount() != rows * cols || cols % 32 != 0)
      return Fail(error, std::string("DFlash tensor ") + name +
                             " is missing or has the wrong shape");
    if (!alloc(t->size_bytes, &out->p, "DFlash matrix"))
      return false;
    out->t = t->type;
    jobs.push_back({t, out->p, t->size_bytes, 0, "DFlash matrix upload"});
    return true;
  };
  const auto vector = [&](const char* name, std::size_t n, const float** out) {
    const auto* t = reader.FindTensor(name);
    if (t == nullptr || t->type != core::GgmlType::kF32 ||
        t->ElementCount() != n)
      return Fail(error, std::string("DFlash tensor ") + name +
                             " is missing or not F32 of the expected size");
    void* raw = nullptr;
    return alloc(n * sizeof(float), &raw, "DFlash vector") &&
           Ok(hipMemcpy(raw, t->data, n * sizeof(float), hipMemcpyHostToDevice),
              "DFlash vector upload", error) &&
           (*out = static_cast<const float*>(raw), true);
  };
  const auto codebook = [&](const char* name, void** out) {
    const auto* t = reader.FindTensor(name);
    const auto n = static_cast<std::size_t>(vocab) * d->sel_rank_;
    if (t == nullptr || t->ElementCount() != n ||
        (t->type != core::GgmlType::kQ8_0 && t->type != core::GgmlType::kBF16))
      return Fail(error, std::string("DFlash tensor ") + name + " is missing");
    // The INT4 drafter stores the codebooks as BF16 already; the Q8_0 one
    // needs them widened (in the worker, with the same per-element math).
    if (!alloc(n * 2, out, "DFlash codebook"))
      return false;
    const bool widen = t->type == core::GgmlType::kQ8_0;
    jobs.push_back(
        {t, *out, widen ? 0 : n * 2, widen ? n : 0, "DFlash codebook upload"});
    return true;
  };

  const auto hd = d->head_dim_, kvd = d->kv_heads_ * hd, qd = d->heads_ * hd;
  if (!matrix("fc.weight", H, taps.size() * H, &d->fc_) ||
      !vector("enc.output_norm.weight", H, &d->enc_norm_) ||
      !vector("output_norm.weight", H, &d->out_norm_) ||
      !matrix("selector_hidden.weight", d->sel_rank_, H, &d->sel_hidden_) ||
      !codebook("selector_predecessor.weight", &d->pred_) ||
      !codebook("selector_successor.weight", &d->succ_))
    return nullptr;
  d->feat_ = static_cast<std::uint32_t>(taps.size()) * H;
  for (std::uint32_t i = 0; i < n_layers; ++i) {
    const std::string p = "blk." + std::to_string(i) + ".";
    auto l = std::make_unique<Layer>();
    if (!vector((p + "attn_norm.weight").c_str(), H, &l->attn_norm) ||
        !vector((p + "ffn_norm.weight").c_str(), H, &l->ffn_norm) ||
        !vector((p + "attn_q_norm.weight").c_str(), hd, &l->q_norm) ||
        !vector((p + "attn_k_norm.weight").c_str(), hd, &l->k_norm) ||
        !vector((p + "attn_conv_base").c_str(), H * d->conv_k_ * 2,
                &l->attn_conv_base) ||
        !vector((p + "ffn_conv_base").c_str(), H * d->conv_k_ * 2,
                &l->ffn_conv_base) ||
        !matrix((p + "attn_q.weight").c_str(), qd, H, &l->q) ||
        !matrix((p + "attn_k.weight").c_str(), kvd, H, &l->k) ||
        !matrix((p + "attn_v.weight").c_str(), kvd, H, &l->v) ||
        !matrix((p + "attn_output.weight").c_str(), H, qd, &l->o) ||
        !matrix((p + "ffn_gate.weight").c_str(), d->ff_, H, &l->gate) ||
        !matrix((p + "ffn_up.weight").c_str(), d->ff_, H, &l->up) ||
        !matrix((p + "ffn_down.weight").c_str(), H, d->ff_, &l->down) ||
        !matrix((p + "attn_conv_proj.weight").c_str(), d->dyn_, H,
                &l->attn_conv_proj) ||
        !matrix((p + "ffn_conv_proj.weight").c_str(), d->dyn_, H,
                &l->ffn_conv_proj))
      return nullptr;
    const std::size_t ring =
        static_cast<std::size_t>(d->capacity_) * kvd * sizeof(float);
    if (!alloc(ring, &l->ring_k, "DFlash ring") ||
        !alloc(ring, &l->ring_v, "DFlash ring"))
      return nullptr;
    d->ring_k_.push_back(l->ring_k);
    d->ring_v_.push_back(l->ring_v);
    d->layers_.push_back(std::move(l));
  }

  // Copy phase: kLoadWorkers workers pull upload jobs through their own
  // pinned staging and stream, the Runtime::Init bind pattern. Every job is
  // an independent whole-tensor copy (or block-aligned codebook widen), so
  // the device bytes are bit-identical to the sequential loop this replaces;
  // a worker failure stops the phase and surfaces first-failure-wins, as the
  // sequential loop's first error did.
  std::atomic<std::size_t> next{0};
  std::atomic<bool> copy_failed{false};
  std::mutex mutex;
  std::string failure;
  const auto worker = [&]() {
    try {
      Runtime::BindSlot slot;
      if (hipHostMalloc(&slot.stage, kStageBudget) != hipSuccess ||
          hipStreamCreateWithFlags(&slot.stream, hipStreamNonBlocking) !=
              hipSuccess) {
        std::lock_guard lock(mutex);
        if (failure.empty())
          failure = "DFlash load staging allocation failed";
        copy_failed = true;
        return;
      }
      while (!copy_failed.load(std::memory_order_relaxed)) {
        const auto i = next.fetch_add(1);
        if (i >= jobs.size())
          break;
        std::string err;
        const bool ok =
            jobs[i].elems != 0
                ? UploadCodebook(*jobs[i].tensor, jobs[i].dst, jobs[i].elems,
                                 slot.stage, slot.stream, &err)
                : UploadPacked(jobs[i].dst, jobs[i].tensor->data, jobs[i].bytes,
                               slot.stage, slot.stream, jobs[i].what, &err);
        if (!ok) {
          std::lock_guard lock(mutex);
          if (failure.empty())
            failure = std::move(err);
          copy_failed = true;
          break;
        }
      }
      (void)hipStreamDestroy(slot.stream);
      (void)hipHostFree(slot.stage);
    } catch (const std::exception& e) {
      // A jthread that throws terminates; surface the failure instead.
      std::lock_guard lock(mutex);
      if (failure.empty())
        failure = std::string("DFlash load worker failed: ") + e.what();
      copy_failed = true;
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
      failure = std::string("DFlash load worker creation failed: ") + e.what();
    copy_failed = true;
  }
  // Join before anything downstream reads the bound buffers: once the queue
  // runs dry a worker may still be copying its last jobs.
  for (auto& w : workers)
    w.join();
  if (copy_failed) {
    Fail(error, failure);
    return nullptr;
  }

  std::vector<float> inv(hd / 2);
  for (std::uint32_t j = 0; j < hd / 2; ++j)
    inv[j] = 1.0F / std::pow(theta, 2.0F * j / hd);
  void* rope_raw = nullptr;
  if (!alloc(inv.size() * sizeof(float), &rope_raw, "DFlash rope") ||
      !Ok(hipMemcpy(rope_raw, inv.data(), inv.size() * sizeof(float),
                    hipMemcpyHostToDevice),
          "DFlash rope upload", error))
    return nullptr;
  d->rope_inv_ = static_cast<const float*>(rope_raw);

  // Scratch (one draft block + one full inject group).
  auto* sc = new Scratch();
  d->scratch_ = sc;
  const auto buf = [&](std::size_t floats, float** out, const char* what) {
    return alloc(floats * sizeof(float), reinterpret_cast<void**>(out), what);
  };
  const std::size_t n = kPrefillChunk, R = kDraftRows;
  const std::size_t partial = dk::DFlashSelectorScratchElements(vocab);
  if (!buf(R * H, &sc->h, "df h") || !buf(R * H, &sc->xn, "df xn") ||
      !buf(R * H, &sc->dyn, "df dyn") || !buf(R * H, &sc->conv, "df conv") ||
      !buf(R * qd, &sc->q, "df q") || !buf(R * kvd, &sc->k, "df k") ||
      !buf(R * kvd, &sc->v, "df v") || !buf(R * qd, &sc->att, "df att") ||
      !buf(R * H, &sc->o, "df o") || !buf(R * d->ff_, &sc->ga, "df ga") ||
      !buf(R * d->ff_, &sc->up, "df up") || !buf(R * d->ff_, &sc->f, "df f") ||
      !buf(R * d->sel_rank_, &sc->sel, "df sel") ||
      !buf((R - 1) * vocab, &sc->logits, "df logits") ||
      !buf(R, &sc->conf, "df conf") ||
      !buf((R - 1) * partial, &sc->ps, "df partial") ||
      !alloc((R - 1) * partial * sizeof(std::uint32_t),
             reinterpret_cast<void**>(&sc->pi), "df partial") ||
      !alloc(R * sizeof(std::int32_t), reinterpret_cast<void**>(&sc->tok),
             "df tok") ||
      !buf(n * H, &sc->inj_xn, "df inj xn") ||
      !buf(n * kvd, &sc->inj_k, "df inj k") ||
      !buf(n * kvd, &sc->inj_v, "df inj v") ||
      !alloc(std::max(hip::QuantizedActivationBytes(n, taps.size() * H),
                      hip::QuantizedActivationBytes(R, d->ff_)),
             &sc->aq, "df aq"))
    return nullptr;
  d->aq_scratch_ = sc;
  return d;
}

bool DFlash::Inject(std::size_t n, std::uint32_t pos0, std::string* error) {
  if (n == 0 || n > kPrefillChunk || pos0 != injected) {
    if (pos0 != injected)
      injected = 0;  // ring no longer contiguous
    return Fail(error, "DFlash inject position does not follow the ring");
  }
  auto* sc = reinterpret_cast<Scratch*>(aq_scratch_);
  const auto H = hidden_;
  const auto F = feat_;
  const std::uint32_t end = pos0 + static_cast<std::uint32_t>(n);
  const std::uint32_t first =
      end > capacity_ && end - capacity_ > pos0 ? end - capacity_ - pos0 : 0;
  const std::uint32_t rows = static_cast<std::uint32_t>(n) - first;
  if (rows != 0) {
    const std::uint32_t pos = pos0 + first;
    const float* feat = rt_->Taps() + static_cast<std::size_t>(first) * F;
    if (g_dbg_inject < 2)
      std::fprintf(stderr, "muse inj: taps nan %zu / %zu\n",
                   NanCount(feat, rows * F), rows * F);
    if (!Gemm(fc_, feat, sc->inj_xn, H, rows, F, error))
      return false;
    KDfAddRmsNorm(sc->inj_xn, nullptr, enc_norm_, sc->inj_xn, eps_, rows, H,
                  s_);
    for (auto& l : layers_) {
      const std::size_t kvd = kv_heads_ * head_dim_;
      if (!Gemm(l->k, sc->inj_xn, sc->inj_k, static_cast<std::uint32_t>(kvd),
                rows, H, error) ||
          !Gemm(l->v, sc->inj_xn, sc->inj_v, static_cast<std::uint32_t>(kvd),
                rows, H, error))
        return false;
      KDfKRope(sc->inj_k, l->k_norm, rope_inv_, eps_, pos, 1, rows, kv_heads_,
               head_dim_, s_);
      KKvWrite(sc->inj_k, sc->inj_v, l->ring_k, l->ring_v, 1, capacity_, pos,
               rows, static_cast<std::uint32_t>(kvd), s_);
    }
  }
  if (g_dbg_inject < 2) {
    ++g_dbg_inject;
    std::fprintf(stderr, "muse inj: xn %zu k %zu v %zu (rows %zu)\n",
                 NanCount(sc->inj_xn, rows * H),
                 NanCount(sc->inj_k, static_cast<std::size_t>(rows) *
                                         kv_heads_ * head_dim_),
                 NanCount(sc->inj_v, static_cast<std::size_t>(rows) *
                                         kv_heads_ * head_dim_),
                 rows);
  }
  injected = end;
  return Ok(hipStreamSynchronize(s_), "DFlash inject", error);
}

bool DFlash::Draft(std::uint32_t anchor, std::uint32_t count,
                   std::vector<std::uint32_t>* drafts, std::string* error) {
  drafts->clear();
  if (count == 0)
    return true;
  count = std::min(count, MaxDrafts());
  if (injected == 0)
    return true;  // nothing in the ring yet
  auto* sc = reinterpret_cast<Scratch*>(aq_scratch_);
  const auto H = hidden_, F = ff_;
  const std::size_t kvd = kv_heads_ * head_dim_, qd = heads_ * head_dim_;
  const std::uint32_t b = count + 1;  // anchor + drafts
  std::vector<std::int32_t> tok(b);
  tok[0] = static_cast<std::int32_t>(anchor);
  std::fill(tok.begin() + 1, tok.end(), static_cast<std::int32_t>(mask_token_));
  if (!Ok(hipMemcpyAsync(sc->tok, tok.data(), tok.size() * sizeof(std::int32_t),
                         hipMemcpyHostToDevice, s_),
          "df tokens", error))
    return false;
  KEmbedRmsNorm(sc->tok, rt_->embd_.p, sc->h, rt_->geo_.norm_epsilon, b, H, s_);
  const float* add = nullptr;
  std::size_t li = 0;
  for (auto& l : layers_) {
    const auto R = static_cast<std::size_t>(b);
    KDfAddRmsNorm(sc->h, add, l->attn_norm, sc->xn, eps_, b, H, s_);
    if (g_dbg_draft < 2)
      std::fprintf(stderr, "muse L%d: h %zu xn %zu dyn %zu\n", li,
                   NanCount(sc->h, b * H), NanCount(sc->xn, b * H),
                   NanCount(sc->dyn, b * dyn_));
    if (!Gemm(l->attn_conv_proj, sc->xn, sc->dyn, dyn_, R, H, error))
      return false;
    dk::LaunchDFlashGroupedDynamicConv(sc->xn, sc->dyn, l->attn_conv_base,
                                       sc->conv, b, H, conv_k_, conv_g_, 0, s_);
    if (l->q.t == core::GgmlType::kQ4_K && l->k.t == core::GgmlType::kQ4_K &&
        l->v.t == core::GgmlType::kQ4_K) {
      // q/k/v share conv and K; k/v are m=256 (2 row tiles) so one merged
      // launch fills the wave instead of 3 serialized launches per layer.
      hip::LaunchQuantizeActivationQ8_1FromFp32(sc->conv, sc->aq, R, H, s_);
      const std::size_t ms[3] = {qd, kvd, kvd};
      const void* ws[3] = {l->q.p, l->k.p, l->v.p};
      float* ys[3] = {sc->q, sc->k, sc->v};
      hip::LaunchBatchedQuantGEMMPreQuantizedMulti(l->q.t, ws, sc->aq, ys, ms,
                                                   3, R, H, s_);
      if (!Ok(hipGetLastError(), "DFlash qkv GEMM", error))
        return false;
    } else if (!Gemm(l->q, sc->conv, sc->q, qd, R, H, error) ||
               !Gemm(l->k, sc->conv, sc->k, kvd, R, H, error) ||
               !Gemm(l->v, sc->conv, sc->v, kvd, R, H, error)) {
      return false;
    }
    // A block is one bidirectional position: every row shares the anchor's.
    KDfQkNormRope(sc->q, sc->k, l->q_norm, l->k_norm, rope_inv_, eps_, injected,
                  1, b, heads_, kv_heads_, head_dim_, s_);
    dk::LaunchDFlashNonCausalAttention(
        sc->q, static_cast<const float*>(l->ring_k),
        static_cast<const float*>(l->ring_v), sc->k, sc->v, sc->att, injected,
        injected, b, window_, heads_, kv_heads_, head_dim_, scale_, s_,
        capacity_);
    if (g_dbg_draft < 2)
      std::fprintf(stderr, "muse L%d: conv %zu q %zu k %zu att %zu\n", li,
                   NanCount(sc->conv, b * H), NanCount(sc->q, b * qd),
                   NanCount(sc->k, b * kvd), NanCount(sc->att, b * qd));
    if (!Gemm(l->o, sc->att, sc->o, H, R, qd, error))
      return false;
    dk::LaunchDFlashGroupedDynamicConv(sc->o, sc->dyn, l->attn_conv_base,
                                       sc->conv, b, H, conv_k_, conv_g_, 1, s_);
    KDfAddRmsNorm(sc->h, sc->conv, l->ffn_norm, sc->xn, eps_, b, H, s_);
    if (!Gemm(l->ffn_conv_proj, sc->xn, sc->dyn, dyn_, R, H, error))
      return false;
    dk::LaunchDFlashGroupedDynamicConv(sc->xn, sc->dyn, l->ffn_conv_base,
                                       sc->conv, b, H, conv_k_, conv_g_, 0, s_);
    if (!Gemm(l->gate, sc->conv, sc->ga, F, R, H, error) ||
        !Gemm(l->up, sc->conv, sc->up, F, R, H, error))
      return false;
    dk::LaunchDFlashSiLUMul(sc->ga, sc->up, b * F, s_);
    if (g_dbg_draft < 2)
      std::fprintf(stderr, "muse L%d: ga %zu\n", li, NanCount(sc->ga, b * F));
    if (!Gemm(l->down, sc->ga, sc->o, H, R, F, error))
      return false;
    dk::LaunchDFlashGroupedDynamicConv(sc->o, sc->dyn, l->ffn_conv_base,
                                       sc->conv, b, H, conv_k_, conv_g_, 1, s_);
    add = sc->conv;
    ++li;
  }
  KDfAddRmsNorm(sc->h, add, out_norm_, sc->xn, eps_, b, H, s_);
  // Proposals only (rows 1..): selector features and the trunk's raw head.
  const bool dbg_draft = g_dbg_draft < 2;
  if (dbg_draft) {
    ++g_dbg_draft;
    std::fprintf(stderr, "muse final: h %zu xn %zu b %d\n",
                 NanCount(sc->h, b * H), NanCount(sc->xn, b * H), b);
  }
  const float* prop = sc->xn + H;
  if (!Gemm(sel_hidden_, prop, sc->sel, sel_rank_, count, H, error) ||
      !Gemm(rt_->output_, prop, sc->logits, rt_->Vocab(), count, H, error))
    return false;
  const dk::DFlashSelectorSequence seq{count, 0.0F};
  dk::LaunchDFlashSelectorBatch(
      sc->logits, sc->sel, pred_, succ_,
      reinterpret_cast<std::uint32_t*>(sc->tok), sc->conf, sc->ps, sc->pi,
      nullptr, nullptr, nullptr,
      std::span<const dk::DFlashSelectorSequence>(&seq, 1), rt_->Vocab(),
      sel_rank_, sel_topk_, s_);
  if (!Ok(hipStreamSynchronize(s_), "DFlash draft", error))
    return false;
  if (dbg_draft) {  // debug: drafter logits sanity (first two rounds; the
                    // full-vocab D2H copy below is otherwise pure overhead)
    float sc_h0 = 0.0F;
    hipMemcpy(&sc_h0, prop, 4, hipMemcpyDeviceToHost);
    std::vector<float> lg(rt_->Vocab()), cf(count);
    std::vector<std::uint32_t> tk(count + 1);
    hipMemcpy(lg.data(), sc->logits, lg.size() * 4, hipMemcpyDeviceToHost);
    hipMemcpy(cf.data(), sc->conf, count * 4, hipMemcpyDeviceToHost);
    hipMemcpy(tk.data(), sc->tok, (count + 1) * 4, hipMemcpyDeviceToHost);
    std::uint32_t am = 0;
    float mx = -1e30F, nan = 0;
    for (std::uint32_t i = 0; i < lg.size(); ++i) {
      if (std::isnan(lg[i]))
        nan += 1;
      else if (lg[i] > mx) {
        mx = lg[i];
        am = i;
      }
    }
    std::fprintf(stderr,
                 "muse draft: anchor %u n %u argmax0 %u (%.2f) nan %g conf0 "
                 "%.3f tok %u %u %u h0 %.3f\n",
                 anchor, count, am, mx, nan, cf[0], tk[1],
                 tk[2 < count ? 2 : 0], tk[0], sc_h0);
  }
  drafts->resize(count);
  return Ok(hipMemcpy(drafts->data(), sc->tok + 1,
                      count * sizeof(std::uint32_t), hipMemcpyDeviceToHost),
            "DFlash drafts download", error);
}

bool DFlash::SaveRing(std::vector<std::uint8_t>* out,
                      std::string* error) const {
  const std::size_t bytes =
      std::size_t{capacity_} * kv_heads_ * head_dim_ * sizeof(float);
  out->assign(RingPayloadBytes(), 0);
  if (out->empty())
    return true;
  std::uint8_t* dst = out->data();
  bool ok = true;
  for (std::size_t i = 0; i < ring_k_.size() && ok; ++i) {
    if (!Ok(hipMemcpyAsync(dst, ring_k_[i], bytes, hipMemcpyDeviceToHost, s_),
            "ring K save", error)) {
      ok = false;
      break;
    }
    dst += bytes;
    if (!Ok(hipMemcpyAsync(dst, ring_v_[i], bytes, hipMemcpyDeviceToHost, s_),
            "ring V save", error)) {
      ok = false;
      break;
    }
    dst += bytes;
  }
  if (ok && !Ok(hipStreamSynchronize(s_), "ring save sync", error))
    ok = false;
  return ok;
}

bool DFlash::LoadRing(std::span<const std::uint8_t> in, std::string* error) {
  if (in.size() != RingPayloadBytes()) {
    Fail(error, "drafter ring payload size mismatch");
    return false;
  }
  if (in.empty())
    return true;
  const std::size_t bytes =
      std::size_t{capacity_} * kv_heads_ * head_dim_ * sizeof(float);
  const std::uint8_t* src = in.data();
  bool ok = true;
  for (std::size_t i = 0; i < ring_k_.size() && ok; ++i) {
    if (!Ok(hipMemcpyAsync(ring_k_[i], src, bytes, hipMemcpyHostToDevice, s_),
            "ring K load", error)) {
      ok = false;
      break;
    }
    src += bytes;
    if (!Ok(hipMemcpyAsync(ring_v_[i], src, bytes, hipMemcpyHostToDevice, s_),
            "ring V load", error)) {
      ok = false;
      break;
    }
    src += bytes;
  }
  if (ok && !Ok(hipStreamSynchronize(s_), "ring load sync", error))
    ok = false;
  return ok;
}

}  // namespace gufo::models::muse_glimmer
