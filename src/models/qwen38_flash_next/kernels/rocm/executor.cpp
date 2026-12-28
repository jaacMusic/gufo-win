#include "src/models/qwen38_flash_next/kernels/rocm/executor.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <type_traits>
#include <vector>

#include "qfn_mmq.h"
#include "src/core/hip/snapshot_transfer.hpp"
#include "src/core/platform/tuning.hpp"
#include "src/core/ttft_probe.hpp"
#include "src/models/qwen38_flash_next/draft_vocab.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/dflash2_kernels.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/trace.hpp"
#ifdef GUFO_NPU
#include "src/cli/serve/logging.hpp"
#include "src/models/qwen38_flash_next/npu/linear_z.hpp"
#include "src/models/qwen38_flash_next/npu/linear_z_hip.hpp"
#include "src/models/qwen38_flash_next/npu/projection.hpp"
#include "src/models/qwen38_flash_next/npu/request_stats.hpp"
#include "src/models/qwen38_flash_next/npu/server_prefill.hpp"
#endif

namespace gufo::models::qwen38_flash_next::rocm {
namespace {

using core::GgmlType;

void AssignError(std::string* error_msg, const std::string& message) {
  if (error_msg != nullptr) {
    *error_msg = message;
  }
}

bool Check(hipError_t err, const char* what, std::string* error_msg) {
  if (err == hipSuccess) {
    return true;
  }
  // hipGetErrorString can return null for an unregistered code;
  // concatenating a null char* is UB and masks the real failure behind a
  // crash (rows-audit bisect: memchr AV inside Forward).
  const char* text = hipGetErrorString(err);
  AssignError(error_msg,
              std::string(what) + ": " + (text != nullptr ? text : "unknown"));
  return false;
}

/// The device calls behind the L-REL-2 retry backup buffer and its events.
NpuRetryBackupOps HipRetryBackupOps() {
  NpuRetryBackupOps ops;
  ops.alloc = [](std::size_t bytes) -> void* {
    void* p = nullptr;
    return hipMalloc(&p, bytes) == hipSuccess ? p : nullptr;
  };
  ops.free = [](void* p) { (void)hipFree(p); };
  ops.create_event = []() -> void* {
    hipEvent_t event = nullptr;
    return hipEventCreate(&event) == hipSuccess ? static_cast<void*>(event)
                                                : nullptr;
  };
  ops.destroy_event = [](void* event) {
    (void)hipEventDestroy(static_cast<hipEvent_t>(event));
  };
  ops.clear_error = [] { (void)hipGetLastError(); };
  return ops;
}

/// Allocates `count` elements of T and records the allocation.
template<typename T>
T* Alloc(std::vector<void*>& allocations, std::size_t count,
         std::string* error_msg, std::size_t* allocated_bytes = nullptr) {
  void* p = nullptr;
  const std::size_t bytes = std::max<std::size_t>(1, count) * sizeof(T);
  if (hipMalloc(&p, bytes) != hipSuccess) {
    AssignError(error_msg,
                "hipMalloc of " + std::to_string(bytes) + " bytes failed");
    allocations.push_back(nullptr);
    return nullptr;
  }
  (void)hipMemset(p, 0, bytes);
  allocations.push_back(p);
  if (allocated_bytes)
    *allocated_bytes += bytes;
  return static_cast<T*>(p);
}

WeightType SmallType(GgmlType type) {
  switch (type) {
    case GgmlType::kBF16:
      return WeightType::kBF16;
    case GgmlType::kF16:
      return WeightType::kF16;
    case GgmlType::kQ8_0:
      return WeightType::kQ8_0;
    case GgmlType::kF32:
      return WeightType::kF32;
    default:
      throw std::logic_error("unsupported Flash-Next matrix format");
  }
}

// The tier's tiled kernels compute whole column tiles; below this width the
// matrix-vector kernels read each weight once per row and win outright.
constexpr std::uint32_t kVecBatch = 8;
constexpr std::uint32_t kDraftHeadRows = 8;
// Keep prompt arithmetic independent of chunk width. A scoped, per-thread
// policy also lets the output head retain its existing logits-row arithmetic.
thread_local bool prefill_phase = false;
struct PrefillPhase {
  bool previous;
  explicit PrefillPhase(bool enabled) : previous(prefill_phase) {
    prefill_phase = enabled;
  }
  ~PrefillPhase() { prefill_phase = previous; }
};
bool MatrixRows(std::uint32_t rows) {
  return prefill_phase || rows > kVecBatch;
}
bool ExpertMatrixRows(std::uint32_t rows) {
  return prefill_phase || rows > 4 * kVecBatch;
}
// 12 MiB of each attention output projection (16.5 MiB) during the recurrence
// or attention, with the FFN mixer's down projection (3.5 MiB), and the next
// attention mixer's down projection after the MoE (tg128 30.5 -> 31.2 tok/s).
// 24 or 60 blocks, the input projections, and the mixers' up projections with
// the router measured no better.
constexpr std::size_t kPrefetchOutputBytes = 12 << 20;
constexpr std::size_t kPrefetchMixerBytes = 4 << 20;
constexpr std::uint32_t kPrefetchBlocks = 40;
// Bytes a prefetch of `w` may read.
std::size_t WeightBytes(const DeviceTensor& w) {
  if (w.data == nullptr) {
    return 0;
  }
  const std::size_t n = static_cast<std::size_t>(w.rows) * w.cols * w.experts;
  switch (w.type) {
    case GgmlType::kQ8_0:
      return n / 32 * 34;
    case GgmlType::kF16:
    case GgmlType::kBF16:
      return n * 2;
    case GgmlType::kF32:
      return n * 4;
    default:
      return 0;
  }
}
/// Prefill passes wider than a vector batch take the fused projections and
/// the paired routed expert tiles: they win from 9 rows up to the full chunk.
/// Decode and verification batches keep their single-token arithmetic.
bool WidePrefill(std::uint32_t rows) {
  return prefill_phase && rows > kVecBatch;
}

/// Whether mmq's Q8_1 rows of width k carry no padding, so a producer's
/// contiguous element order is the layout.
bool UnpaddedQ8(std::uint32_t k) {
  return k % 32 == 0 &&
         qfn_mmq_q8_1_bytes(1, static_cast<int>(k)) == k / 32 * 36;
}

/// Key-tile splits per row of a narrow attention batch (decode at depth).
constexpr std::uint32_t kAttnSplits = 16;
/// Wide dense Q8_0 projections take the F16 WMMA GEMM (F16 activation
/// rows, weights dequantized as they are staged, no per-block scaling) when
/// its 256-row tiles fill the device and the K sweep is short enough that
/// the F16 rows stay cache-resident: measured per shape at 2048 tokens
/// (W8A8 -> F16 ms): 16384x2560 5.7 -> 4.6, 13312x2560 4.3 -> 3.9,
/// 10240x320 1.02 -> 0.79, 2560x2560 0.81 -> 0.74, 2560x640 0.24 -> 0.21;
/// against 2560x6144 1.8 -> 2.1+, 640x2560 0.19 -> 0.23 and 320x10240
/// 0.40 -> 1.3, which keep the int8 route.
constexpr std::uint32_t kDenseF16MinRows = 2048;
constexpr std::uint32_t kDenseF16MaxCols = 2560;

/// Routed down_e rows are 128 halves apart beyond hidden when hidden is a
/// whole 4 KiB: the combine gathers each token's expert rows and whole-KiB
/// pitches collide (4.85 -> 4.46 ms at 4,096 tokens).
inline std::size_t PaddedExpertStride(std::size_t hidden) noexcept {
  return hidden % 2048 == 0 ? hidden + 128 : hidden;
}

/// Token rows per routed F16 expert GEMM tile: the narrow tile for batches
/// whose buckets pad to one or two 16-row tiles, the wide one when the
/// mean bucket fills most of it (the weight dequantization is per tile).
constexpr std::uint32_t kRoutedTileRowsNarrow = 16;
constexpr std::uint32_t kRoutedTileRowsWide = 48;

std::uint32_t RoutedTileRows(std::size_t slots, const Config& c) {
  return slots >= static_cast<std::size_t>(16) * c.num_experts
             ? kRoutedTileRowsWide
             : kRoutedTileRowsNarrow;
}

/// Upper bound on launched routed tiles: every 16-padded bucket contributes
/// at most one partial tile beyond its rows.
std::size_t RoutedTileCapacity(std::size_t slots, const Config& c) {
  return (slots + static_cast<std::size_t>(c.num_experts) * 15) /
             kRoutedTileRowsNarrow +
         c.num_experts + 1;
}

std::uint32_t IndexerCapacity(const Config& c, std::uint32_t batch,
                              std::uint32_t context) {
  return static_cast<std::uint32_t>(std::bit_ceil(std::min<std::uint64_t>(
      context, std::uint64_t{c.indexer_top_k} + batch)));
}

/// The Windows-validated switches (src/core/platform/tuning.hpp).
const platform::Tuning& Tune() {
  return platform::PlatformTuning();
}

/// Pinned buffers the host reads after a Wait: with flag waits the host
/// does not synchronize the stream, so they must be coherent (GPU writes
/// visible without a flush).
unsigned ResultHostFlags() {
  return Tune().flag_waits ? hipHostMallocCoherent : hipHostMallocDefault;
}

/// Copy between device memory and pinned host memory: with
/// Tuning::copy_kernels a kernel that reads or writes the pinned pages
/// directly (a hipMemcpyAsync hand-off to the copy engine costs ~30 us per
/// graph node on Windows), otherwise hipMemcpyAsync.
bool CopyPinned(const void* src, void* dst, std::size_t bytes,
                hipMemcpyKind kind, hipStream_t stream, const char* what,
                std::string* error_msg) {
  if (Tune().copy_kernels) {
    CopyMapped(src, dst, bytes, stream);
    return Check(hipGetLastError(), what, error_msg);
  }
  return Check(hipMemcpyAsync(dst, src, bytes, kind, stream), what, error_msg);
}

/// Device-to-device float copy: with Tuning::copy_kernels a kernel on the
/// compute queue (no cross-engine wait), otherwise hipMemcpyAsync.
bool CopyFloats(const float* src, float* dst, std::size_t count,
                hipStream_t stream, const char* what, std::string* error_msg) {
  if (Tune().copy_kernels) {
    CopyDevice(src, dst, count, stream);
    return Check(hipGetLastError(), what, error_msg);
  }
  return Check(hipMemcpyAsync(dst, src, count * sizeof(float),
                              hipMemcpyDeviceToDevice, stream),
               what, error_msg);
}

}  // namespace

Session::~Session() {
  TrimRollback(0);
  for (auto& [key, exec] : graphs_) {
    (void)hipGraphExecDestroy(exec);
  }
  for (void* p : allocations_) {
    (void)hipFree(p);
  }
  (void)hipHostFree(pinned_frontier_);
}

void Session::RestoreVisionLayout(const qwen::vision::RopeLayout& layout,
                                  hipStream_t stream) {
  layout.Validate(max_context_);
  const auto* previous = vision_input_.rope();
  vision_input_.RestoreLayout(layout, stream);
  for (auto& attention : attention_)
    attention.rope = vision_input_.rope();
  if (previous != vision_input_.rope()) {
    for (const auto& [key, graph] : graphs_)
      (void)hipGraphExecDestroy(graph);
    graphs_.clear();
    warmed_.clear();
  }
}

void Session::PrepareVision(hipStream_t stream) {
  vision_input_.PrepareRope(stream);
  for (auto& attention : attention_)
    attention.rope = vision_input_.rope();
}

void Session::ConfigureVision(
    std::shared_ptr<const qwen::vision::Prompt> prompt,
    std::shared_ptr<qwen::vision::Encoder> encoder, hipStream_t stream) {
  if (prompt)
    prompt->rope.Validate(max_context_);
  const auto* previous = vision_input_.rope();
  vision_input_.Configure(std::move(prompt), std::move(encoder), stream);
  for (auto& attention : attention_)
    attention.rope = vision_input_.rope();
  if (previous != vision_input_.rope()) {
    for (const auto& [key, graph] : graphs_)
      (void)hipGraphExecDestroy(graph);
    graphs_.clear();
    warmed_.clear();
  }
}

void Session::SetCancellationCheck(std::function<bool()> check) {
  cancelled_ = false;
  is_cancelled_ = std::move(check);
  vision_input_.SetCancellationCheck(is_cancelled_);
}

bool Session::CheckCancellation(std::string* error) const {
  try {
    cancelled_ = cancelled_ || (is_cancelled_ && is_cancelled_());
  } catch (...) {
    cancelled_ = true;
  }
  if (cancelled_) {
    AssignError(error, "generation cancelled");
    return false;
  }
  return true;
}

std::size_t Session::AllocatedBytes() const noexcept {
  return allocated_bytes_ + rollback_bytes_ + vision_input_.Bytes();
}

/// Graph key of a recorded speculative rollback; the low bits hold the kept
/// token count.
constexpr std::uint64_t kRollbackKey = std::uint64_t{1} << 48;

void Session::TrimRollback(std::uint32_t depth) noexcept {
  if (depth >= rollback_depth_)
    return;
  // Keep graphs whose rows still exist. Deeper verifier graphs capture
  // discarded pointers, as do rollbacks keeping more than `depth` tokens
  // (they read rows 0..keep-1); ordinary decode and MTP graphs do not.
  for (auto it = graphs_.begin(); it != graphs_.end();) {
    const bool rollback = (it->first & kRollbackKey) != 0;
    if ((rollback && (it->first & 0xFFFFU) > depth) ||
        (!rollback && (it->first & (std::uint64_t{1} << 32)) != 0 &&
         (it->first & (std::uint64_t{1} << 40)) == 0 &&
         (it->first & 0xFFFFU) > depth + 1)) {
      (void)hipGraphExecDestroy(it->second);
      it = graphs_.erase(it);
    } else {
      ++it;
    }
  }
  for (auto row = depth; row < rollback_depth_; ++row) {
    (void)hipFree(rollback_allocations_[row]);
    for (auto& layer : linear_) {
      layer.conv_snapshots.rows[row] = nullptr;
      layer.state_snapshots.rows[row] = nullptr;
    }
    for (auto& pass : loop_linear_) {
      for (auto& layer : pass) {
        layer.conv_snapshots.rows[row] = nullptr;
        layer.state_snapshots.rows[row] = nullptr;
      }
    }
    ple_snapshots_.rows[row] = nullptr;
  }
  rollback_allocations_.resize(depth);
  rollback_depth_ = depth;
  rollback_bytes_ =
      owner_->SessionBytes(core::SessionMode::kAutoregressive, max_context_,
                           depth) -
      owner_->SessionBytes(core::SessionMode::kAutoregressive, max_context_, 0);
  ngram_snapshots_.resize(depth);
}

void Session::Reset() {
  // With Tuning::keep_rollback_rows the rows stay allocated: every verify
  // rewrites them before a rollback reads them, and freeing them would move
  // the pointers recorded in this session's verify and rollback graphs,
  // forcing every width to be captured again on the next request.
  if (!Tune().keep_rollback_rows) {
    TrimRollback(0);
  }
  position_ = 0;
  spec_tokens_ = 0;
  ngram_.Reset();
  mtp_.position = 0;
  mtp_.blocks = 0;
  gdn_chain_rows_ = 0;
  const Config& c = owner_->config();
  for (auto& l : linear_) {
    if (l.state != nullptr) {
      (void)hipMemset(l.conv_state, 0,
                      static_cast<std::size_t>(c.ssm_conv_kernel - 1) *
                          c.SsmConvChannels() * sizeof(float));
      (void)hipMemset(l.state, 0,
                      static_cast<std::size_t>(c.ssm_num_v_heads) *
                          c.ssm_head_dim * c.ssm_head_dim * sizeof(float));
    }
  }
  // Extra loop passes start each sequence from a zero recurrence, like pass 0.
  for (auto& pass : loop_linear_) {
    for (auto& l : pass) {
      if (l.state == nullptr)
        continue;
      (void)hipMemset(l.conv_state, 0,
                      static_cast<std::size_t>(c.ssm_conv_kernel - 1) *
                          c.SsmConvChannels() * sizeof(float));
      (void)hipMemset(l.state, 0,
                      static_cast<std::size_t>(c.ssm_num_v_heads) *
                          c.ssm_head_dim * c.ssm_head_dim * sizeof(float));
    }
  }
  blocks_ = 0;
  if (ple_history_ != nullptr) {
    (void)hipMemset(ple_history_, 0,
                    static_cast<std::size_t>(c.PleConvHistory()) * c.HcDim() *
                        sizeof(float));
  }
}

Executor::~Executor() {
  // Readers write pinned staging memory; drain them before freeing it,
  // including when a forward failed before reaching PLE.
  if (ple_pending_ || prefetch_.pending) {
    (void)ngram_->WaitRead();
  }
  (void)hipFree(batch_logits_);
  (void)hipFree(dflash_small_);
  (void)hipFree(dflash_wide_);
  (void)hipFree(hook_park_);
  (void)hipFree(wide_controls_);
  for (float* p : wide_allocations_) {
    (void)hipFree(p);
  }
  (void)hipFree(verification_penalties_);
  (void)hipHostFree(batch_gdn_host_);
  (void)hipHostFree(batch_controls_);
  (void)hipHostFree(batch_candidates_host_);
  for (void* p : allocations_) {
    (void)hipFree(p);
  }
  for (void* p :
       {static_cast<void*>(host_emb_), static_cast<void*>(control_host_),
        static_cast<void*>(tokens_host_), static_cast<void*>(logits_host_),
        static_cast<void*>(mtp_token_host_), static_cast<void*>(counts_host_),
        static_cast<void*>(mtp_candidates_host_),
        static_cast<void*>(verify_candidates_host_),
        static_cast<void*>(tiles_host_), static_cast<void*>(done_flag_),
        static_cast<void*>(greedy_host_)}) {
    if (p != nullptr) {
      (void)hipHostFree(p);
    }
  }
  if (blas_ != nullptr) {
    (void)hipblasDestroy(blas_);
  }
  if (counts_ready_ != nullptr) {
    (void)hipEventDestroy(counts_ready_);
  }
  if (side_stream_ != nullptr) {
    (void)hipStreamDestroy(side_stream_);
  }
  if (prefetch_stream_ != nullptr) {
    (void)hipStreamDestroy(prefetch_stream_);
  }
  for (hipEvent_t event :
       {side_start_, side_done_, prefetch_fork_, prefetch_done_}) {
    if (event != nullptr) {
      (void)hipEventDestroy(event);
    }
  }
  if (alt_stream_ != nullptr) {
    qfn_mmq_release_stream(alt_stream_);
    (void)hipStreamDestroy(alt_stream_);
  }
  if (primary_stream_ != nullptr) {
    qfn_mmq_release_stream(primary_stream_);
    (void)hipStreamDestroy(primary_stream_);
  }
}

std::unique_ptr<Executor> Executor::Create(const DeviceModel& model,
                                           NgramTable* ngram, Options options,
                                           std::string* error_msg) {
  std::unique_ptr<Executor> e(new Executor());
  e->model_ = &model;
  e->ngram_ = ngram;
  e->options_ = options;
  e->retry_backup_ = NpuRetryBackupResources(HipRetryBackupOps());
  e->options_.max_batch = std::max<std::uint32_t>(1, options.max_batch);
  e->options_.max_logit_rows = std::clamp<std::uint32_t>(
      options.max_logit_rows, 1, e->options_.max_batch);
  e->options_.max_speculative = std::clamp<std::uint32_t>(
      options.max_speculative, 1, e->options_.max_logit_rows);
  if (e->dflash2()) {
    // Prompt passes run eagerly; their window must be complete from the
    // first one, before any decode graph captures the small buffer.
    const std::size_t row =
        d2::kFeatures * model.config().hidden_size * sizeof(_Float16);
    if (!Check(hipMalloc(reinterpret_cast<void**>(&e->dflash_small_),
                         kWideRows * row),
               "DFlash2 features", error_msg) ||
        !Check(hipMalloc(reinterpret_cast<void**>(&e->dflash_wide_),
                         kDflashPrefillRows * row),
               "DFlash2 features", error_msg)) {
      return nullptr;
    }
  }
  qfn_mmq_set_hc_down_deep_prefetch(Tune().fused_hc_down ? 1 : 0);
  if (qfn_mmq_init(0) != 0) {
    AssignError(error_msg, "quantized GEMM tier initialization failed");
    return nullptr;
  }
  {
    // Strix Halo (gfx1151) runs wave32; the MTP fast paths (shared
    // verification, mapped frontier, predictor embedding cache) apply there.
    hipDeviceProp_t prop{};
    const bool wave32 =
        hipGetDeviceProperties(&prop, 0) == hipSuccess && prop.warpSize == 32 &&
        std::string_view(prop.gcnArchName).starts_with("gfx1151");
    e->halo_wave32_ = wave32;
    e->halo_mtp_ = wave32 && e->speculative();
  }
  if (e->halo_mtp_) {
    // Shared verification gathers greedy argmaxes straight into pinned host
    // memory; the mapped alias lets the gather kernel write it from the GPU.
    void* host = nullptr;
    if (!Check(hipHostMalloc(&host, 7 * sizeof(ArgmaxCandidate),
                             hipHostMallocMapped | hipHostMallocCoherent),
               "pinned greedy argmax", error_msg) ||
        !Check(hipHostGetDevicePointer(
                   reinterpret_cast<void**>(&e->greedy_mapped_), host, 0),
               "mapped greedy argmax", error_msg)) {
      return nullptr;
    }
    e->greedy_host_ = static_cast<ArgmaxCandidate*>(host);
  }
  if (!Check(hipStreamCreate(&e->primary_stream_), "hipStreamCreate",
             error_msg) ||
      !Check(hipStreamCreate(&e->alt_stream_), "hipStreamCreate", error_msg)) {
    return nullptr;
  }
  e->stream_ = e->primary_stream_;
  if (!Check(hipEventCreateWithFlags(&e->counts_ready_, hipEventDisableTiming),
             "expert counts event", error_msg) ||
      !Check(hipStreamCreate(&e->side_stream_), "side stream", error_msg) ||
      !Check(hipEventCreateWithFlags(&e->side_start_, hipEventDisableTiming),
             "side stream fork", error_msg) ||
      !Check(hipEventCreateWithFlags(&e->side_done_, hipEventDisableTiming),
             "side stream join", error_msg) ||
      !Check(hipStreamCreate(&e->prefetch_stream_), "prefetch stream",
             error_msg) ||
      !Check(hipEventCreateWithFlags(&e->prefetch_fork_, hipEventDisableTiming),
             "prefetch fork event", error_msg) ||
      !Check(hipEventCreateWithFlags(&e->prefetch_done_, hipEventDisableTiming),
             "prefetch join event", error_msg)) {
    return nullptr;
  }
  if (hipblasCreate(&e->blas_) != HIPBLAS_STATUS_SUCCESS ||
      hipblasSetStream(e->blas_, e->stream_) != HIPBLAS_STATUS_SUCCESS) {
    AssignError(error_msg, "hipblasCreate failed");
    return nullptr;
  }
  const Config& c = model.config();
  const std::size_t T = e->options_.max_batch;
  e->blaslt_ = BlasLt::Create(e->stream_, error_msg);
  if (e->blaslt_ == nullptr) {
    return nullptr;
  }
  if (MatrixRows(static_cast<std::uint32_t>(T))) {
    // The first indexer heuristic query also loads the library's code object.
    // Do that before readiness instead of leaving a ~100 ms GPU idle gap in
    // the first prefill. Exact geometry still determines every plan; no trial
    // GEMM runs and no model activations or session state are touched.
    for (const auto& layer : model.layers()) {
      for (const auto* tensor : {&layer.indexer_k, &layer.indexer_q}) {
        if (!tensor->empty() &&
            (tensor->type == GgmlType::kBF16 ||
             tensor->type == GgmlType::kF16) &&
            !e->blaslt_->Prepare(
                tensor->type == GgmlType::kBF16 ? HIP_R_16BF : HIP_R_16F,
                static_cast<int>(tensor->rows), static_cast<int>(T),
                static_cast<int>(tensor->cols), error_msg)) {
          return nullptr;
        }
      }
    }
  }
  const std::size_t hc_dim = c.HcDim();
  const std::size_t hidden = c.hidden_size;
  const std::size_t slots = T * c.num_experts_used;
  auto& a = e->allocations_;
  Scratch& s = e->s_;
  auto f32 = [&](std::size_t n) { return Alloc<float>(a, n, error_msg); };
  s.tokens = Alloc<std::int32_t>(a, T, error_msg);
  s.x_half = Alloc<std::uint16_t>(a, T * model.max_half_cols(), error_msg);
  for (void*& slot : s.x_q8) {
    slot = Alloc<std::uint8_t>(
        a,
        qfn_mmq_q8_1_bytes(static_cast<int>(kVecBatch),
                           static_cast<int>(model.max_q8_cols())),
        error_msg);
  }
  const auto q8_1 = [&](std::size_t k) {
    return Alloc<std::uint8_t>(
        a, qfn_mmq_q8_1_bytes(static_cast<int>(kVecBatch), static_cast<int>(k)),
        error_msg);
  };
  s.xn_q8_1 = q8_1(hc_dim);
  s.mixed_q8_1 = q8_1(hidden);
  s.gdn_q8_1 = q8_1(c.SsmValueDim());
  s.ctx_q8_1 = q8_1(c.AttentionQDim());
  s.x_q8t =
      Alloc<std::uint8_t>(a, Q8TiledBytes(T, model.max_q8_cols()), error_msg);
  s.res = f32(T * hc_dim);
  s.xn = f32(T * hc_dim);
  s.xn_half = Alloc<__half>(a, T * (hc_dim + XnHalfPad(c)), error_msg);
  s.xn_q8t = Alloc<std::uint8_t>(a, Q8TiledBytes(T, hc_dim), error_msg);
  s.lo = f32(T * c.hc_low_rank);
  s.lo_q8_1 = q8_1(c.hc_low_rank);
  s.mixed = f32(T * hidden);
  s.inject = f32(T * c.hc_count * HcInjectParts(hidden));
  s.block_out = f32(T * hidden);
  s.hc_defer_w = f32(T * c.hc_count);
  e->hc_fused_state_ =
      Alloc<std::uint8_t>(a, HcMixQ8FusedStateBytes(), error_msg);
  e->router_fused_state_ =
      Alloc<std::uint8_t>(a, RouterFusedStateBytes(), error_msg);
  const std::uint32_t max_blocks =
      (c.context_length + c.compress_ratio - 1) / c.compress_ratio;
  e->mask_words_ = (max_blocks + 31) / 32;
  const std::size_t linear_projection = std::max<std::size_t>(
      c.SsmConvChannels() + c.SsmValueDim(), c.ple_layer >= 0 ? hc_dim : 0);
  const std::size_t linear_floats =
      T * (linear_projection + 2 * c.ssm_num_v_heads + 2 * c.SsmKeyDim() +
           2 * c.SsmValueDim()) +
      (T + c.ssm_conv_kernel) * c.SsmConvChannels();
  const std::size_t attention_floats =
      T * (5 * c.AttentionQDim() + 4 * c.AttentionKvDim() +
           c.indexer_heads * c.indexer_head_dim + c.indexer_head_dim +
           e->mask_words_);
  const std::size_t expert_floats = slots * (2 * c.expert_ff + hidden);
  // Linear/full attention and routed experts run sequentially on stream_.
  // Their intermediates die before the next stage, including batched rows,
  // MTP catch-up and the deferred MoE epilogue consumed by Combine. Keep
  // stable addresses for graph replay without reserving all three stages.
  float* const stage =
      f32(std::max({linear_floats, attention_floats, expert_floats,
                    T * (linear_projection + hc_dim)}));
  if (stage == nullptr) {
    return nullptr;
  }
  // Mixer gates die before attention/experts start. PLE also uses this
  // buffer as its key, so keep it beyond PLE's gated output at stage.
  s.hc_gate = stage + T * linear_projection;
  float* cursor = stage;
  const auto take = [&](std::size_t count) {
    float* result = cursor;
    cursor += count;
    return result;
  };
  // Stacked and separate SSM projections are mutually exclusive. MTP's
  // projected embedding is consumed before attention and reuses this space.
  s.qkvz = take(T * linear_projection);
  s.qkv = s.qkvz;
  s.z = s.qkvz != nullptr ? s.qkvz + T * c.SsmConvChannels() : nullptr;
  s.alpha_beta = take(T * 2 * c.ssm_num_v_heads);
  s.conv_scratch = take((T + c.ssm_conv_kernel) * c.SsmConvChannels());
  s.qn = take(T * c.SsmKeyDim());
  s.kn = take(T * c.SsmKeyDim());
  s.gdn_raw = take(T * c.SsmValueDim());
  s.gdn_out = take(T * c.SsmValueDim());
  cursor = stage;
  s.qg = take(T * (2 * c.AttentionQDim() + 2 * c.AttentionKvDim()));
  s.q = take(T * c.AttentionQDim());
  s.attn_gate = take(T * c.AttentionQDim());
  s.k = take(T * c.AttentionKvDim());
  s.v = take(T * c.AttentionKvDim());
  s.iq = take(T * c.indexer_heads * c.indexer_head_dim);
  s.ik = take(T * c.indexer_head_dim);
  s.mask = reinterpret_cast<std::uint32_t*>(take(T * e->mask_words_));
  s.ctx = take(T * c.AttentionQDim());
  // Keep score/selection traffic near the device cache size. Captured
  // verification still needs all its rows at the maximum context.
  const std::size_t score_stride = std::size_t{e->mask_words_} * 32;
  e->select_score_floats_ =
      std::max(kVecBatch * score_stride,
               std::min(std::size_t{8 * 1024 * 1024}, 512 * score_stride));
  s.scores = f32(e->select_score_floats_ + kSelectScoreExtraFloats);
  s.attn_partials = f32(static_cast<std::size_t>(kVecBatch) * c.num_heads *
                        kAttnSplits * (c.head_dim + 2));
  s.attn_lists = Alloc<std::uint32_t>(
      a,
      std::size_t{kVecBatch} *
          static_cast<std::size_t>(c.indexer_top_k / c.compress_ratio),
      error_msg);
  s.attn_counts = Alloc<std::uint32_t>(a, kVecBatch, error_msg);
  if (c.ple_layer >= 0) {
    // PLE finishes before this layer's mixer/SSM. Its gate consumes key
    // and query before normalization/convolution reuse those two buffers.
    // The gated input stays separate until PleInject consumes both outputs.
    s.ple_key = s.hc_gate;
    s.ple_value = s.block_out;
    s.ple_query = s.xn;
    s.ple_gated = s.qkvz;
    s.ple_norm = s.hc_gate;
    s.ple_conv = s.xn;
    s.ple_history_scratch =
        f32(static_cast<std::size_t>(c.PleConvHistory()) * hc_dim);
    void* pinned = nullptr;
    // Mapped memory: the n-gram rows are read directly by the device,
    // without an upload copy.
    if (!Check(hipHostMalloc(&pinned, T * c.PleEmbeddingDim() * sizeof(float),
                             hipHostMallocMapped | hipHostMallocCoherent),
               "pinned n-gram buffer", error_msg) ||
        !Check(hipHostGetDevicePointer(reinterpret_cast<void**>(&s.ple_emb),
                                       pinned, 0),
               "mapped n-gram buffer", error_msg)) {
      return nullptr;
    }
    e->host_emb_ = static_cast<float*>(pinned);
    e->host_rows_.resize(T * c.ple_heads);
  }
  s.router = f32(T * (c.num_experts + 1));
  s.ids = Alloc<std::int32_t>(a, slots, error_msg);
  s.expert_counts = Alloc<std::uint32_t>(a, c.num_experts, error_msg);
  {
    const std::size_t compact = RoutedCompactRows(slots, c.num_experts);
    s.routed_bounds = Alloc<std::int32_t>(a, c.num_experts + 1, error_msg);
    s.routed_cursors = Alloc<std::int32_t>(a, c.num_experts, error_msg);
    s.rows_token = Alloc<std::int32_t>(a, compact, error_msg);
    s.rows_slot = Alloc<std::int32_t>(a, compact, error_msg);
    s.routed_tiles =
        Alloc<std::int32_t>(a, 3 * RoutedTileCapacity(slots, c), error_msg);
  }
  s.weights = f32(slots);
  cursor = stage;
  s.gate_e = take(slots * c.expert_ff);
  s.up_e = take(slots * c.expert_ff);
  s.down_e = take(slots * PaddedExpertStride(hidden));
  s.shexp_gate = f32(T * c.shared_expert_ff);
  s.shexp_up = f32(T * c.shared_expert_ff);
  s.shexp_out = f32(T * hidden);
  if (model.loop() != nullptr) {
    // Loop overlay scratch. anchor / m_prev survive across passes; cat and
    // delta are dead outside run_layer, so they reuse the expert stage and
    // the grouped-norm buffer instead of reserving two more T-row arrays.
    s.loop_anchor = f32(T * hc_dim);
    s.loop_m_prev = f32(T * hc_dim);
    // The stage is at least T * (linear_projection + hc_dim) floats, which
    // covers the T * (2 * hc_dim) entry/mixer input.
    s.loop_cat = s.gate_e;
    s.loop_delta = s.xn;
    s.loop_y = f32(T * 128);
    s.loop_scale = f32(T * c.hc_count);
    s.lora_y = f32(T * LoopAdapter::kLoraRank);
    // One row per token, wide enough for the largest LoRA output (q: 2 *
    // AttentionQDim covers q/k/v, in_qkv, in_z and every narrow projection).
    s.lora_delta = f32(T * 2 * c.AttentionQDim());
    if (model.loop()->loop4 != nullptr) {
      // Loop4 taps: uniform mode bridges full prefill batches (T rows);
      // prompt split bridges decode batches only, which stay within the
      // parked-hook row budget.
      const std::uint32_t tap_rows =
          model.loop()->loop4->prompt_split != 0 ? kHookParkedRows : T;
      s.loop_taps = f32(static_cast<std::size_t>(4) *
                        (model.loop()->passes - 1) * tap_rows * hc_dim);
    }
  }
  s.shexp_half = Alloc<__half>(a, T * c.shared_expert_ff, error_msg);
  s.logits =
      f32(static_cast<std::size_t>(e->options_.max_logit_rows) * c.vocab_size);
  {
    void* control = nullptr;
    void* tokens = nullptr;
    void* logits = nullptr;
    if (!Check(hipHostMalloc(&control, sizeof(Session::Control)),
               "pinned control buffer", error_msg) ||
        !Check(hipHostMalloc(&tokens, T * sizeof(std::int32_t)),
               "pinned token buffer", error_msg) ||
        !Check(
            hipHostMalloc(&logits,
                          static_cast<std::size_t>(e->options_.max_logit_rows) *
                              c.vocab_size * sizeof(float),
                          ResultHostFlags()),
            "pinned logits buffer", error_msg)) {
      return nullptr;
    }
    void* frontier = nullptr;
    if (!Check(hipHostMalloc(&frontier, c.vocab_size * sizeof(float),
                             ResultHostFlags()),
               "pinned frontier buffer", error_msg)) {
      return nullptr;
    }
    e->frontier_host_ = static_cast<float*>(frontier);
    if (Tune().flag_waits) {
      void* done = nullptr;
      if (!Check(hipHostMalloc(&done, 64, hipHostMallocCoherent),
                 "pinned completion flag", error_msg)) {
        return nullptr;
      }
      e->done_flag_ = static_cast<std::uint32_t*>(done);
      *e->done_flag_ = 0;
    }
    void* counts = nullptr;
    if (!Check(hipHostMalloc(&counts, c.num_experts * sizeof(std::uint32_t)),
               "pinned expert counts", error_msg)) {
      return nullptr;
    }
    e->counts_host_ = static_cast<std::uint32_t*>(counts);
    void* tiles = nullptr;
    if (!Check(hipHostMalloc(&tiles, 3 * RoutedTileCapacity(slots, c) *
                                         sizeof(std::int32_t)),
               "pinned routed tile map", error_msg)) {
      return nullptr;
    }
    e->tiles_host_ = static_cast<std::int32_t*>(tiles);
    e->control_host_ = static_cast<Session::Control*>(control);
    e->tokens_host_ = static_cast<std::int32_t*>(tokens);
    e->logits_host_ = static_cast<float*>(logits);
  }
  // The wide mixer route (F16 norm for the epilogue, tiled Q8 norm for the
  // W8A8 down projection) needs the four-stream geometry, 32-wide blocks and
  // a Q8_0 down projection.
  e->wide_mixer_ = c.hc_count == 4 && c.hidden_size % 32 == 0 &&
                   !model.layers().empty() &&
                   model.layers()[0].hc_ffn.down.type == GgmlType::kQ8_0;
  if (model.has_mtp() || e->dflash2()) {
    // The trunk's kept rows are session-owned. Its transient residual and
    // mixer buffers are free while MTP constructs its input. The split
    // projections consume h/embd before the first mixer rewrites xn/mixed.
    s.mtp_h = s.xn;
    s.mtp_embd = s.mixed;
    s.mtp_eproj = s.qkvz;
    s.mtp_res = s.res;
    s.mtp_argmax = Alloc<ArgmaxCandidate>(a, kArgmaxParts, error_msg);
    // The draft token and its confidence (float bits), one host transfer.
    s.mtp_token = Alloc<std::int32_t>(a, 2, error_msg);
    // Draft head IDs (8 rows, zero-filled by Alloc's hipMemset).
    s.draft_head_ids = Alloc<std::int32_t>(a, kDraftHeadRows, error_msg);
    const auto candidate_ids = std::max<std::size_t>(
        MtpCandidateWorkspaceSize(c.vocab_size),
        e->options_.max_speculative * kArgmaxParts *
            sizeof(PenaltyArgmaxCandidate) / sizeof(std::uint32_t));
    s.mtp_ids = Alloc<std::uint32_t>(a, candidate_ids, error_msg);
    s.mtp_scratch_ids = Alloc<std::uint32_t>(a, candidate_ids, error_msg);
    // Final selection consumes intermediate IDs before writing its scores.
    // Pack those scores behind the 64 returned IDs for one host transfer.
    s.mtp_scores = reinterpret_cast<float*>(s.mtp_ids + kMtpCandidates);
    // The screened head's exact rescores (see Executor::ScreenHead).
    s.mtp_rescore = Alloc<float>(a, kMtpCandidates, error_msg);
    s.mtp_rescore_rows = Alloc<std::uint8_t>(
        a, std::size_t{kMtpCandidates} * model.output_row_bytes() + 4096,
        error_msg);
    // Options::draft_vocab (optional): the draft head proposes only from
    // these tokens, reading that fraction of the output head per draft
    // step. Verification still uses the full head, so the output
    // distribution is unchanged; only acceptance can drop when the target
    // wants a token outside the list.
    if (!options.draft_vocab.empty()) {
      const DeviceTensor& out = model.output();
      std::vector<std::int32_t> ids;
      for (const std::int32_t id : options.draft_vocab) {
        if (id >= 0 && static_cast<std::uint32_t>(id) < out.rows) {
          ids.push_back(id);
        }
      }
      std::sort(ids.begin(), ids.end());
      ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
      if (ids.size() < kMtpCandidates || out.type != GgmlType::kQ8_0 ||
          out.experts != 1 || out.cols % 32 != 0) {
        AssignError(error_msg,
                    "the draft vocabulary needs at least 64 valid token ids "
                    "and a Q8_0 output head");
        return nullptr;
      }
      const std::size_t row_bytes = std::size_t{out.cols} / 32 * 34;
      auto* rows =
          Alloc<std::uint8_t>(a, ids.size() * row_bytes + 256, error_msg);
      auto* map = Alloc<std::int32_t>(a, ids.size(), error_msg);
      if (rows == nullptr || map == nullptr ||
          !Check(hipMemcpy(map, ids.data(), ids.size() * sizeof(std::int32_t),
                           hipMemcpyHostToDevice),
                 "draft vocabulary ids", error_msg)) {
        return nullptr;
      }
      GatherRows(out.data, rows, map, static_cast<std::uint32_t>(ids.size()),
                 row_bytes, e->stream_);
      if (!Check(hipStreamSynchronize(e->stream_), "draft vocabulary rows",
                 error_msg)) {
        return nullptr;
      }
      e->draft_head_ = out;
      e->draft_head_.data = rows;
      e->draft_head_.rows = static_cast<std::uint32_t>(ids.size());
      e->draft_ids_ = map;
      std::fprintf(stderr,
                   "qwen38_flash_next: draft vocabulary %zu of %u tokens "
                   "(%.0f MB)\n",
                   ids.size(), out.rows,
                   static_cast<double>(ids.size() * row_bytes) / 1e6);
    }
    // The 2-bit proxy of whichever head the draft positions score: the
    // screened rows are rescored exactly, so only the ranking is lossy.
    const DeviceTensor& draft_src =
        e->draft_head_.empty() ? model.output() : e->draft_head_;
    if (options.head_proxy && draft_src.type == GgmlType::kQ8_0 &&
        draft_src.cols % 256 == 0) {
      auto* proxy = Alloc<std::uint8_t>(
          a, std::size_t{draft_src.rows} * (draft_src.cols / 256) * 84 + 256,
          error_msg);
      if (proxy == nullptr) {
        return nullptr;
      }
      RequantQ8_0ToQ2_K(draft_src.data, proxy,
                        std::size_t{draft_src.rows} * (draft_src.cols / 256),
                        e->stream_);
      if (!Check(hipStreamSynchronize(e->stream_), "draft head proxy",
                 error_msg)) {
        return nullptr;
      }
      e->draft_proxy_ = draft_src;
      e->draft_proxy_.data = proxy;
      e->draft_proxy_.type = GgmlType::kQ2_K;
    }
    if (!Check(hipHostMalloc(&e->mtp_token_host_, 2 * sizeof(std::int32_t),
                             ResultHostFlags()),
               "pinned draft token", error_msg) ||
        !Check(hipHostMalloc(&e->mtp_candidates_host_,
                             sizeof(MtpCandidateLogits), ResultHostFlags()),
               "pinned draft candidates", error_msg)) {
      return nullptr;
    }
    std::construct_at(e->mtp_candidates_host_);
    e->mtp_candidates_host_->size =
        std::min<std::size_t>(c.vocab_size, kMtpCandidates);
    if (Tune().fast_sampling) {
      const std::size_t verify_rows =
          std::max<std::uint32_t>(options.max_logit_rows, 1);
      if (!Check(hipHostMalloc(&e->verify_candidates_host_,
                               verify_rows * sizeof(MtpCandidateLogits),
                               ResultHostFlags()),
                 "pinned verification candidates", error_msg)) {
        return nullptr;
      }
      for (std::size_t r = 0; r < verify_rows; ++r) {
        std::construct_at(e->verify_candidates_host_ + r);
      }
    }
  }
  for (void* p : a) {
    if (p == nullptr) {
      return nullptr;
    }
  }
  if (!e->CalibrateDecodeOverlap(error_msg)) {
    return nullptr;
  }
  // Only one stream interleaves decode work with the side stream's overlap
  // (issue #1107); the weight prefetches add cross-stream dependencies of the
  // same kind, so they ride along with it.
  e->decode_prefetch_ = e->decode_overlap_;
  return e;
}

bool Executor::CalibrateDecodeOverlap(std::string* error_msg) {
  decode_overlap_ = false;
  const auto& layers = model_->layers();
  // Only Q8_0 shared experts overlap (see Moe).
  if (std::none_of(layers.begin(), layers.end(), [](const DeviceLayer& l) {
        return l.shexp_gate.type == GgmlType::kQ8_0 &&
               l.shexp_up.type == GgmlType::kQ8_0 &&
               l.shexp_down.type == GgmlType::kQ8_0;
      })) {
    return true;
  }
  // One decode row through every layer: the weights stream from memory as
  // they do in decode instead of being reread from cache.
  std::vector<float> row(config().hidden_size);
  for (std::size_t i = 0; i < row.size(); ++i) {
    row[i] = 0.1F * std::sin(static_cast<float>(i) * 0.13F);
  }
  if (!Check(hipMemcpy(s_.mixed, row.data(), row.size() * sizeof(float),
                       hipMemcpyHostToDevice),
             "overlap calibration input", error_msg)) {
    return false;
  }
  // Time eager passes, not graph replays: the fork/join cost ranks the
  // layouts the same way, and capturing a graph this early slowed that
  // process's decode. Alternate the layouts and keep each one's fastest
  // pass; the first round grows the GEMM tier's arena and is not timed.
  auto state = std::tie(moe_pending_, defer_residual_, res_deferred_,
                        shexp_half_ready_, q8t_src_, q8t_rows_, q8t_cols_,
                        half_src_, half_rows_, half_cols_, half_bf16_, xn_half_,
                        inject_parts_, inject_fused_, q8_slot_, expert_stride_,
                        xn_q8_ready_, mixed_q8_ready_, pending_combine_);
  const auto saved = std::apply(
      [](const auto&... fields) { return std::make_tuple(fields...); }, state);
  double best[2] = {std::numeric_limits<double>::infinity(),
                    std::numeric_limits<double>::infinity()};
  for (int round = 0; round < 4; ++round) {
    for (int layout = 0; layout < 2; ++layout) {
      decode_overlap_ = layout == 1;
      const auto start = std::chrono::steady_clock::now();
      for (std::size_t il = 0; il < layers.size(); ++il) {
        // In decode the HC mixer rewrites each layer's MoE input, which
        // invalidates the converted-input caches. Clear them here too, so
        // every layer converts its input instead of reusing the previous
        // layer's copy of the same s_.mixed.
        DropReadyQ8();
        q8t_src_ = nullptr;
        half_src_ = nullptr;
        if (!Moe(layers[il], s_.mixed, s_.block_out, 1, error_msg
#ifdef GUFO_NPU
                 ,
                 /*last_only=*/false, /*npu_prefill=*/false,
                 static_cast<int>(il)
#endif
                     )) {
          return false;
        }
      }
      if (!Check(hipStreamSynchronize(stream_), "overlap calibration",
                 error_msg)) {
        return false;
      }
      const std::chrono::duration<double> elapsed =
          std::chrono::steady_clock::now() - start;
      if (round > 0) {
        best[layout] = std::min(best[layout], elapsed.count());
      }
    }
  }
  state = saved;
  // A tie keeps the serial layout. The layouts' outputs are identical, so
  // either choice changes only speed.
  decode_overlap_ = best[1] < best[0];
  if (Tl().Enabled()) {
    std::fprintf(stderr,
                 "qwen38_flash_next: decode overlap %s (%.2f/%.2f ms)\n",
                 decode_overlap_ ? "on" : "off", best[0] * 1e3, best[1] * 1e3);
  }
  return true;
}

std::unique_ptr<Session> Executor::CreateSession(core::SessionMode mode,
                                                 std::uint32_t max_context,
                                                 std::string* error_msg) const {
  std::unique_ptr<Session> s(new Session());
  s->owner_ = this;
  s->mtp_enabled_ = mode == core::SessionMode::kSpeculative && has_mtp();
  if (mode == core::SessionMode::kSpeculative && !speculative()) {
    AssignError(error_msg,
                "speculative session requires a loaded MTP or "
                "DFlash2 drafter");
    return nullptr;
  }
  const Config& c = config();
  if (max_context == 0 || max_context > c.context_length) {
    AssignError(error_msg, "session context exceeds the model context");
    return nullptr;
  }
  s->max_context_ = max_context;
  // Before sparse attention starts, pooling can lag by indexer_top_k
  // rows. Afterwards only an incomplete block precedes the current batch.
  // Completed block keys remain in block_k; their raw rows are dead.
  s->index_capacity_ = IndexerCapacity(c, options_.max_batch, max_context);
  s->linear_.resize(c.num_layers);
  s->attention_.resize(c.num_layers);
  auto& a = s->allocations_;
  const std::size_t kv_row = c.AttentionKvDim();
  const std::size_t conv_elems =
      static_cast<std::size_t>(c.ssm_conv_kernel - 1) * c.SsmConvChannels();
  const std::size_t state_elems = static_cast<std::size_t>(c.ssm_num_v_heads) *
                                  c.ssm_head_dim * c.ssm_head_dim;
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    if (c.IsLinearLayer(il)) {
      auto& l = s->linear_[il];
      l.conv_state =
          Alloc<float>(a, conv_elems, error_msg, &s->allocated_bytes_);
      l.state = Alloc<float>(a, state_elems, error_msg, &s->allocated_bytes_);
      l.chain = Alloc<float>(
          a,
          kGdnChainSlots * GdnChainRowFloats(c.ssm_num_k_heads,
                                             c.ssm_num_v_heads, c.ssm_head_dim),
          error_msg, &s->allocated_bytes_);
    } else {
      auto& at = s->attention_[il];
      at.k_cache =
          Alloc<__half>(a, static_cast<std::size_t>(max_context) * kv_row,
                        error_msg, &s->allocated_bytes_);
      at.v_cache =
          Alloc<__half>(a, static_cast<std::size_t>(max_context) * kv_row,
                        error_msg, &s->allocated_bytes_);
      at.index_k = Alloc<float>(
          a, static_cast<std::size_t>(s->index_capacity_) * c.indexer_head_dim,
          error_msg, &s->allocated_bytes_);
      at.block_k = Alloc<__half>(
          a,
          static_cast<std::size_t>(max_context / c.compress_ratio + 1) *
              c.indexer_head_dim,
          error_msg, &s->allocated_bytes_);
    }
  }
  if (const DeviceLoop* loop = model_->loop();
      loop != nullptr && loop->passes > 1) {
    // Every pass past the first owns its GDN recurrence and QSA KV/indexer
    // state: the checkpoint trains them as independent slots.
    const std::uint32_t extra = loop->passes - 1;
    s->loop_linear_.resize(extra);
    s->loop_attention_.resize(extra);
    for (auto& pass : s->loop_linear_)
      pass.resize(c.num_layers);
    for (auto& pass : s->loop_attention_)
      pass.resize(c.num_layers);
    for (std::uint32_t p = 0; p < extra; ++p) {
      for (std::uint32_t il = loop->core_start;
           il < loop->core_start + LoopAdapter::kCoreSteps; ++il) {
        if (c.IsLinearLayer(il)) {
          auto& l = s->loop_linear_[p][il];
          l.conv_state =
              Alloc<float>(a, conv_elems, error_msg, &s->allocated_bytes_);
          l.state =
              Alloc<float>(a, state_elems, error_msg, &s->allocated_bytes_);
        } else {
          auto& at = s->loop_attention_[p][il];
          at.k_cache =
              Alloc<__half>(a, static_cast<std::size_t>(max_context) * kv_row,
                            error_msg, &s->allocated_bytes_);
          at.v_cache =
              Alloc<__half>(a, static_cast<std::size_t>(max_context) * kv_row,
                            error_msg, &s->allocated_bytes_);
          at.index_k = Alloc<float>(
              a,
              static_cast<std::size_t>(s->index_capacity_) * c.indexer_head_dim,
              error_msg, &s->allocated_bytes_);
          at.block_k = Alloc<__half>(
              a,
              static_cast<std::size_t>(max_context / c.compress_ratio + 1) *
                  c.indexer_head_dim,
              error_msg, &s->allocated_bytes_);
        }
      }
    }
  }
  if (c.ple_layer >= 0) {
    const std::size_t hist =
        static_cast<std::size_t>(c.PleConvHistory()) * c.HcDim();
    s->ple_history_ = Alloc<float>(a, hist, error_msg, &s->allocated_bytes_);
  }
  s->control_ = Alloc<Session::Control>(a, 1, error_msg, &s->allocated_bytes_);
  if (s->mtp_enabled_) {
    // Wide copy verification keeps every row for the draft catch-up.
    s->mtp_.target_hidden =
        Alloc<float>(a,
                     static_cast<std::size_t>(
                         std::max(options_.max_speculative, max_copy_rows())) *
                         c.HcDim(),
                     error_msg, &s->allocated_bytes_);
    s->mtp_.k_cache =
        Alloc<__half>(a, static_cast<std::size_t>(max_context) * kv_row,
                      error_msg, &s->allocated_bytes_);
    s->mtp_.v_cache =
        Alloc<__half>(a, static_cast<std::size_t>(max_context) * kv_row,
                      error_msg, &s->allocated_bytes_);
    s->mtp_.index_k =
        Alloc<float>(a, std::size_t{s->index_capacity_} * c.indexer_head_dim,
                     error_msg, &s->allocated_bytes_);
    s->mtp_.block_k = Alloc<__half>(
        a, std::size_t{max_context / c.compress_ratio + 1} * c.indexer_head_dim,
        error_msg, &s->allocated_bytes_);
    s->mtp_.h = Alloc<float>(a, c.HcDim(), error_msg, &s->allocated_bytes_);
    if (!model_->draft_output().empty()) {
      s->mtp_.draft_rows = Alloc<std::uint8_t>(
          a,
          std::size_t{kMtpDraftExtraRows} * model_->output_row_bytes() + 4096,
          error_msg, &s->allocated_bytes_);
      s->mtp_.draft_ids = Alloc<std::int32_t>(a, kMtpDraftExtraRows, error_msg,
                                              &s->allocated_bytes_);
    }
    // Shared greedy verification writes the target logit rows straight into
    // this session's pinned frontier instead of staging them on the GPU.
    const std::size_t frontier_bytes = FrontierBytes();
    if (frontier_bytes > 0) {
      void* pinned = nullptr;
      if (!Check(hipHostMalloc(&pinned, frontier_bytes,
                               hipHostMallocMapped | hipHostMallocCoherent),
                 "pinned verify frontier", error_msg)) {
        return nullptr;
      }
      s->pinned_frontier_ = static_cast<float*>(pinned);
      if (!Check(hipHostGetDevicePointer(
                     reinterpret_cast<void**>(&s->mapped_frontier_), pinned, 0),
                 "mapped verify frontier", error_msg)) {
        return nullptr;
      }
      if (frontier_bytes <= std::size_t{c.vocab_size} * sizeof(float)) {
        // One row never satisfies the shared condition (it needs >= 2 rows);
        // the host pointer alone serves the fallback paths.
        s->mapped_frontier_ = nullptr;
      }
      s->allocated_bytes_ += frontier_bytes;
    }
  }
  for (void* p : a) {
    if (p == nullptr) {
      return nullptr;
    }
  }
  // The zero fills above run on the null stream; nothing may read the new
  // buffers until they have landed.
  if (!Check(hipDeviceSynchronize(), "session init", error_msg)) {
    return nullptr;
  }
  // The table starts with the special tokens; every other slot is empty.
  if (s->mtp_.draft_rows != nullptr &&
      (!ClearDraftRows(*s, 0, error_msg) ||
       !AppendDraftRows(*s, 0, model_->draft_specials(), error_msg) ||
       !Check(hipStreamSynchronize(stream_), "draft table init", error_msg))) {
    return nullptr;
  }
  return s;
}

bool Executor::AppendDraftRows(Session& session, std::uint32_t first,
                               std::span<const std::int32_t> ids,
                               std::string* error_msg) const {
  if (ids.empty())
    return true;
  if (session.owner_ != this || session.mtp_.draft_rows == nullptr ||
      first > kMtpDraftExtraRows || ids.size() > kMtpDraftExtraRows - first) {
    AssignError(error_msg, "invalid draft table append");
    return false;
  }
  const auto& output = model_->output();
  const std::size_t row_bytes = model_->output_row_bytes();
  for (std::size_t i = 0; i < ids.size(); ++i) {
    if (ids[i] < 0 || static_cast<std::uint32_t>(ids[i]) >= output.rows) {
      AssignError(error_msg, "draft table token out of range");
      return false;
    }
    // The ID goes by value, so no host buffer has to outlive the call.
    if (!Check(hipMemcpyAsync(session.mtp_.draft_rows + (first + i) * row_bytes,
                              static_cast<const std::uint8_t*>(output.data) +
                                  static_cast<std::size_t>(ids[i]) * row_bytes,
                              row_bytes, hipMemcpyDeviceToDevice, stream_),
               "draft table row", error_msg) ||
        !Check(hipMemsetD32Async(reinterpret_cast<hipDeviceptr_t>(
                                     session.mtp_.draft_ids + first + i),
                                 ids[i], 1, stream_),
               "draft table id", error_msg))
      return false;
  }
  return true;
}

bool Executor::ClearDraftRows(Session& session, std::uint32_t first,
                              std::string* error_msg) const {
  if (session.owner_ != this || session.mtp_.draft_ids == nullptr ||
      first > kMtpDraftExtraRows) {
    AssignError(error_msg, "invalid draft table clear");
    return false;
  }
  // Stale rows stay; an ID of -1 masks the slot.
  return first == kMtpDraftExtraRows ||
         Check(
             hipMemsetAsync(session.mtp_.draft_ids + first, 0xFF,
                            (kMtpDraftExtraRows - first) * sizeof(std::int32_t),
                            stream_),
             "draft table clear", error_msg);
}

DeviceTensor Executor::DraftTable(const Session& session) const noexcept {
  DeviceTensor table = model_->output();
  table.data = session.mtp_.draft_rows;
  table.rows = kMtpDraftExtraRows;
  return table;
}

bool Executor::DraftLogits(const Session& session, const float* x,
                           float* logits, std::string* error_msg) const {
  const auto& prefix = model_->draft_output();
  if (!Dense(prefix, x, logits, 1, error_msg) ||
      !Dense(DraftTable(session), x, logits + prefix.rows, 1, error_msg))
    return false;
  MaskDraftLogits(logits + prefix.rows, session.mtp_.draft_ids,
                  kMtpDraftExtraRows, stream_);
  return true;
}

bool Executor::ScreenHead(const DeviceTensor& output, const float* x,
                          std::uint32_t rows, std::string* error_msg) const {
  // Rank every row from the 2-bit proxy, then read and score the near-best
  // rows exactly: the picks and the confidence come from the rows the Q8_0
  // head would have won with, for a third of the bytes per draft position.
  const auto count = std::min<std::uint32_t>(rows, kMtpCandidates);
  if (!Dense(draft_proxy_, x, s_.logits, 1, error_msg)) {
    return false;
  }
  MtpTopCandidates(s_.logits, s_.mtp_ids, s_.mtp_scratch_ids, s_.mtp_scores,
                   rows, stream_);
  // Rescore reads the same bytes the batched head's GEMV multiplies: with a
  // Q4_1/Q2_K decode copy the original Q8_0 rows would rank a different
  // candidate set, so batched and one-row drafts would disagree.
  const void* gather_src = output.data;
  std::size_t row_bytes = model_->output_row_bytes();
  if (output.decode_data != nullptr) {
    gather_src = output.decode_data;
    row_bytes = output.decode_type == core::GgmlType::kQ2_K
                    ? std::size_t{output.cols / 256} * 84
                    : std::size_t{output.cols / 32} * 20;
  }
  GatherRows(gather_src, s_.mtp_rescore_rows,
             reinterpret_cast<const std::int32_t*>(s_.mtp_ids), count,
             row_bytes, stream_);
  DeviceTensor picked{s_.mtp_rescore_rows, output.type, output.cols, count, 1};
  picked.decode_data =
      output.decode_data != nullptr ? s_.mtp_rescore_rows : nullptr;
  picked.decode_type = output.decode_type;
  if (!Dense(picked, x, s_.mtp_rescore, 1, error_msg)) {
    return false;
  }
  // The argmax and candidate ranking below read every row; cap the unscreened
  // rows' proxy values one below the worst exact rescore so only the picks the
  // Q8_0 head would have won with can be selected.
  ScreenCap(s_.mtp_rescore, count, s_.mtp_scores, stream_);
  CapLogits(s_.logits, rows, s_.mtp_scores, stream_);
  ScatterLogits(s_.logits, s_.mtp_ids, s_.mtp_rescore, count, stream_);
  return true;
}

bool Executor::EnsureRollback(Session& session, std::uint32_t depth,
                              std::string* error_msg) const {
  if (depth <= session.rollback_depth_)
    return true;
  if (depth >= options_.max_speculative ||
      depth > std::size(session.ple_snapshots_.rows) ||
      session.spec_tokens_ != 0) {
    AssignError(error_msg, "invalid rollback allocation depth");
    return false;
  }
  const auto& c = config();
  const std::size_t conv =
      std::size_t{c.ssm_conv_kernel - 1} * c.SsmConvChannels();
  const std::size_t linear =
      c.num_layers - c.num_layers / c.full_attention_interval;
  // A rejected draft rewinds every loop pass, so passes past the first keep
  // their own rollback rows.
  const std::uint32_t extra =
      model_->loop() != nullptr && model_->loop()->passes > 1
          ? model_->loop()->passes - 1
          : 0;
  const std::uint32_t core_start =
      model_->loop() != nullptr ? model_->loop()->core_start : 0;
  std::size_t core_linear = 0;
  for (std::uint32_t il = core_start; il < core_start + LoopAdapter::kCoreSteps;
       ++il) {
    if (c.IsLinearLayer(il))
      ++core_linear;
  }
  const std::size_t loop_linear = std::size_t{extra} * core_linear;
  const std::size_t ple =
      c.ple_layer >= 0 ? std::size_t{c.PleConvHistory()} * c.HcDim() : 0;
  session.rollback_allocations_.reserve(depth);
  session.ngram_snapshots_.resize(depth);
  for (auto row = session.rollback_depth_; row < depth; ++row) {
    const auto state = GdnRollbackRowFloats(row, c.ssm_num_k_heads,
                                            c.ssm_num_v_heads, c.ssm_head_dim);
    const auto bytes =
        ((linear + loop_linear) * (conv + state) + ple) * sizeof(float);
    float* allocation = nullptr;
    if (!Check(hipMalloc(&allocation, bytes), "rollback allocation", error_msg))
      return false;
    session.rollback_allocations_.push_back(allocation);
    session.rollback_bytes_ += bytes;
    auto* next = allocation;
    for (std::uint32_t il = 0; il < c.num_layers; ++il) {
      if (!c.IsLinearLayer(il))
        continue;
      session.linear_[il].conv_snapshots.rows[row] = next;
      next += conv;
      session.linear_[il].state_snapshots.rows[row] = next;
      next += state;
    }
    for (std::uint32_t p = 0; p < extra; ++p) {
      for (std::uint32_t il = core_start;
           il < core_start + LoopAdapter::kCoreSteps; ++il) {
        if (!c.IsLinearLayer(il))
          continue;
        auto& l = session.loop_linear_[p][il];
        l.conv_snapshots.rows[row] = next;
        next += conv;
        l.state_snapshots.rows[row] = next;
        next += state;
      }
    }
    if (ple != 0) {
      session.ple_snapshots_.rows[row] = next;
    }
    session.rollback_depth_ = row + 1;
  }
  return true;
}

std::size_t Executor::WideSegmentFloats() const {
  const auto& c = config();
  const std::size_t conv =
      std::size_t{c.ssm_conv_kernel - 1} * c.SsmConvChannels();
  const std::size_t full = GdnRollbackRowFloats(
      0, c.ssm_num_k_heads, c.ssm_num_v_heads, c.ssm_head_dim);
  const std::size_t ple =
      c.ple_layer >= 0 ? std::size_t{c.PleConvHistory()} * c.HcDim() : 0;
  constexpr std::uint32_t kRows =
      static_cast<std::uint32_t>(sizeof(RollbackRows::rows) / sizeof(float*));
  std::size_t floats = ple * (kRows + 1);
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    if (!c.IsLinearLayer(il))
      continue;
    floats += conv * (kRows + 1) + full;
    for (std::uint32_t row = 0; row < kRows; ++row)
      floats += GdnRollbackRowFloats(row, c.ssm_num_k_heads, c.ssm_num_v_heads,
                                     c.ssm_head_dim);
  }
  return floats;
}

bool Executor::EnsureWideSegments(std::uint32_t segments,
                                  std::string* error_msg) const {
  if (wide_controls_ == nullptr &&
      !Check(hipMalloc(&wide_controls_,
                       std::size_t{kWideRows / 8} * sizeof(Session::Control)),
             "wide verification controls", error_msg))
    return false;
  const auto& c = config();
  const std::size_t conv =
      std::size_t{c.ssm_conv_kernel - 1} * c.SsmConvChannels();
  const std::size_t full = GdnRollbackRowFloats(
      0, c.ssm_num_k_heads, c.ssm_num_v_heads, c.ssm_head_dim);
  const std::size_t ple =
      c.ple_layer >= 0 ? std::size_t{c.PleConvHistory()} * c.HcDim() : 0;
  constexpr std::uint32_t kRows =
      static_cast<std::uint32_t>(sizeof(RollbackRows::rows) / sizeof(float*));
  while (wide_segments_.size() < segments) {
    const std::size_t floats = WideSegmentFloats();
    float* allocation = nullptr;
    if (!Check(hipMalloc(&allocation, floats * sizeof(float)),
               "wide rollback allocation", error_msg))
      return false;
    wide_allocations_.push_back(allocation);
    WideSegment seg;
    seg.conv.resize(c.num_layers);
    seg.state.resize(c.num_layers);
    seg.conv_start.resize(c.num_layers, nullptr);
    seg.state_start.resize(c.num_layers, nullptr);
    auto* next = allocation;
    for (std::uint32_t il = 0; il < c.num_layers; ++il) {
      if (!c.IsLinearLayer(il))
        continue;
      seg.conv_start[il] = next;
      next += conv;
      seg.state_start[il] = next;
      next += full;
      for (std::uint32_t row = 0; row < kRows; ++row) {
        seg.conv[il].rows[row] = next;
        next += conv;
        seg.state[il].rows[row] = next;
        next += GdnRollbackRowFloats(row, c.ssm_num_k_heads, c.ssm_num_v_heads,
                                     c.ssm_head_dim);
      }
    }
    if (ple != 0) {
      seg.ple_start = next;
      next += ple;
      for (std::uint32_t row = 0; row < kRows; ++row) {
        seg.ple.rows[row] = next;
        next += ple;
      }
    }
    wide_segments_.push_back(std::move(seg));
  }
  return true;
}

static_assert(kNpuRetryRegionsPerLaunch == kCopyRegionsPerLaunch);

bool Executor::CopyNpuRetryState(Session& session, bool save,
                                 std::string* error_msg) const {
  const auto regions = NpuRetryRegions(config());
  if (!NpuRetryFits(regions.size())) {
    AssignError(error_msg, "retry backup: too many regions for one backup");
    return false;
  }
  float* buffer = static_cast<float*>(retry_backup_.buffer());
  std::vector<CopyRegion> table;
  table.reserve(regions.size());
  for (const auto& r : regions) {
    float* live =
        r.kind == NpuRetryKind::kConv    ? session.linear_[r.layer].conv_state
        : r.kind == NpuRetryKind::kState ? session.linear_[r.layer].state
                                         : session.ple_history_;
    if (live == nullptr) {
      AssignError(error_msg, "retry backup: session state is not allocated");
      return false;
    }
    float* backup = buffer + r.offset;
    table.push_back(save ? CopyRegion{live, backup, r.count}
                         : CopyRegion{backup, live, r.count});
  }
  // The whole backup is a few launches (64 regions each), not one per region.
  for (std::size_t at = 0; at < table.size(); at += kCopyRegionsPerLaunch) {
    const auto n = static_cast<unsigned>(
        std::min<std::size_t>(kCopyRegionsPerLaunch, table.size() - at));
    CopyRegions(table.data() + at, n, stream_);
    if (!Check(hipGetLastError(),
               save ? "retry backup copy" : "retry restore copy", error_msg)) {
      return false;
    }
  }
  return true;
}

bool Executor::SaveNpuRetryBackup(Session& session,
                                  std::string* error_msg) const {
  retry_owner_ = nullptr;
  if (session.owner_ != this) {
    AssignError(error_msg, "retry backup: session belongs to another executor");
    return false;
  }
  if (!UsePrimaryStream(error_msg)) {
    return false;
  }
  if (!retry_backup_.Ensure(NpuRetryBackupBytes(config(), true))) {
    AssignError(error_msg,
                "retry backup: the buffer could not be set up (retry is off)");
    return false;
  }
  const auto fail = [] {
    (void)hipGetLastError();
    return false;
  };
  const auto begin = static_cast<hipEvent_t>(retry_backup_.begin_event());
  const auto end = static_cast<hipEvent_t>(retry_backup_.end_event());
  if (!Check(hipEventRecord(begin, stream_), "retry backup begin", error_msg) ||
      !CopyNpuRetryState(session, true, error_msg) ||
      !Check(hipEventRecord(end, stream_), "retry backup end", error_msg)) {
    return fail();
  }
  retry_ngram_ = session.ngram_;
  retry_owner_ = &session;
  return true;
}

bool Executor::RestoreNpuRetryBackup(Session& session,
                                     std::string* error_msg) const {
  if (retry_owner_ != &session || !retry_backup_.allocated()) {
    AssignError(error_msg, "retry backup: no backup of this session");
    return false;
  }
  if (!UsePrimaryStream(error_msg) ||
      !CopyNpuRetryState(session, false, error_msg)) {
    return false;
  }
  session.ngram_ = retry_ngram_;
  return true;
}

void Executor::ReleaseNpuRetryBackup() const {
  if (!retry_backup_.allocated()) {
    return;
  }
  // The last restore may still be queued if its chunk never ran.
  (void)hipStreamSynchronize(primary_stream_);
  retry_owner_ = nullptr;
  retry_backup_.Release();
}

bool Executor::NpuRetryBackupMs(double* ms) const {
  float elapsed = 0;
  if (retry_owner_ == nullptr || !retry_backup_.allocated() ||
      hipEventElapsedTime(
          &elapsed, static_cast<hipEvent_t>(retry_backup_.begin_event()),
          static_cast<hipEvent_t>(retry_backup_.end_event())) != hipSuccess) {
    (void)hipGetLastError();
    return false;
  }
  *ms = elapsed;
  return true;
}

std::size_t Executor::FrontierBytes() const noexcept {
  if (!halo_mtp_ || config().hidden_size != 2048 ||
      config().vocab_size != 248320) {
    return 0;
  }
  const std::uint32_t rows =
      std::min({kVecBatch, options_.max_speculative, frontier_rows_cap_});
  return std::size_t{rows} * config().vocab_size * sizeof(float);
}

std::size_t Executor::SessionBytes(
    core::SessionMode mode, std::uint32_t max_context,
    std::uint32_t rollback_depth) const noexcept {
  const auto& c = config();
  const std::size_t attention = c.num_layers / c.full_attention_interval;
  const std::size_t linear = c.num_layers - attention;
  const std::size_t conv =
      std::size_t{c.ssm_conv_kernel - 1} * c.SsmConvChannels();
  const std::size_t state =
      std::size_t{c.ssm_num_v_heads} * c.ssm_head_dim * c.ssm_head_dim;
  const std::size_t ple =
      c.ple_layer >= 0 ? std::size_t{c.PleConvHistory()} * c.HcDim() : 0;
  // The chained-decode update ring every linear layer allocates.
  const std::size_t chain =
      linear * kGdnChainSlots *
      GdnChainRowFloats(c.ssm_num_k_heads, c.ssm_num_v_heads, c.ssm_head_dim) *
      sizeof(float);
  const std::size_t kv =
      2 * std::size_t{max_context} * c.AttentionKvDim() * sizeof(__half);
  const std::size_t index =
      std::size_t{IndexerCapacity(c, options_.max_batch, max_context)} *
          c.indexer_head_dim * sizeof(float) +
      std::size_t{max_context / c.compress_ratio + 1} * c.indexer_head_dim *
          sizeof(__half);
  const auto rollback_state =
      rollback_depth == 0
          ? 0
          : state + (rollback_depth - 1) *
                        GdnRollbackRowFloats(1, c.ssm_num_k_heads,
                                             c.ssm_num_v_heads, c.ssm_head_dim);
  // MTP keeps every verified trunk hidden row (target_hidden: the verifier
  // width, or a wide copy's) plus the draft block's own row (h).
  const std::size_t hidden_rows =
      std::size_t{std::max(options_.max_speculative, max_copy_rows())} + 1;
  std::size_t loop = 0;
  std::size_t loop_rollback = 0;
  if (const DeviceLoop* adapter = model_->loop();
      adapter != nullptr && adapter->passes > 1) {
    std::size_t core_linear = 0;
    std::size_t core_attention = 0;
    for (std::uint32_t il = adapter->core_start;
         il < adapter->core_start + LoopAdapter::kCoreSteps; ++il) {
      if (c.IsLinearLayer(il)) {
        ++core_linear;
      } else {
        ++core_attention;
      }
    }
    const std::size_t extra = std::size_t{adapter->passes - 1};
    loop = extra * (core_linear * (conv + state) * sizeof(float) +
                    core_attention * (kv + index));
    loop_rollback = extra * core_linear *
                    (conv * rollback_depth + rollback_state) * sizeof(float);
  }
  return ((linear * conv + ple) * (rollback_depth + 1) +
          linear * (state + rollback_state)) *
             sizeof(float) +
         attention * (kv + index) + loop + loop_rollback + chain +
         sizeof(Session::Control) +
         (mode == core::SessionMode::kSpeculative
              ? kv + index + hidden_rows * c.HcDim() * sizeof(float) +
                    FrontierBytes() +
                    (model_->draft_output().empty()
                         ? 0
                         : std::size_t{kMtpDraftExtraRows} *
                                   (model_->output_row_bytes() +
                                    sizeof(std::int32_t)) +
                               4096)
              : 0);
}

std::size_t Executor::DeferredScratchBytes() const {
  const auto& c = config();
  std::size_t bytes = batch_logits_ == nullptr
                          ? std::size_t{8} *
                                std::min(8U, options_.max_logit_rows) *
                                c.vocab_size * sizeof(float)
                          : 0;
  // Rollback rows of a wide copy verification's later segments.
  const std::size_t wide_segments = max_copy_rows() / 8;
  if (wide_segments > 1 + wide_segments_.size())
    bytes += (wide_segments - 1 - wide_segments_.size()) * WideSegmentFloats() *
             sizeof(float);
  return bytes;
}

/// Column-tile width for the routed expert GEMMs: the tile at or above twice
/// the mean bucket, so most experts fit one tile with little padding.
int RoutedTileCols(std::uint32_t n_tokens, std::uint32_t n_used,
                   std::uint32_t n_experts) {
  const std::uint32_t mean =
      std::max<std::uint32_t>(1, n_tokens * n_used / std::max(n_experts, 1u));
  for (int cols = 16; cols < 80; cols += 16) {
    if (static_cast<std::uint32_t>(cols) >= 2 * mean) {
      return cols;
    }
  }
  return 80;
}

const void* Executor::ReadyQ8(const float* x, std::uint32_t n_tokens,
                              std::uint32_t k) const {
  for (const ReadyRows* r : {&xn_q8_ready_, &mixed_q8_ready_}) {
    if (r->src != nullptr && r->src == x && r->n == n_tokens && r->k == k) {
      return r->data;
    }
  }
  return nullptr;
}

void Executor::DropReadyQ8() const {
  xn_q8_ready_ = {};
  mixed_q8_ready_ = {};
  pending_combine_ = {};  // a cancelled pass may have left one
}

bool Executor::Quantize(const float* x, std::uint32_t n_tokens, std::uint32_t k,
                        Q8Input* q, std::string* error_msg) const {
  q->x = x;
  q->data = nullptr;
  q->n = n_tokens;
  q->k = k;
  if (MatrixRows(n_tokens)) {
    return true;  // the tiled path quantizes per call
  }
  if (const void* ready = ReadyQ8(x, n_tokens, k)) {
    q->data = ready;
    return true;
  }
  // Two slots alternate, so an input stays valid across one other
  // quantization; captured graphs replay the same alternation.
  void* slot = s_.x_q8[q8_slot_];
  q8_slot_ ^= 1u;
  if (qfn_mmq_quantize_q8_1(x, slot, static_cast<int>(n_tokens),
                            static_cast<int>(k), stream_) != 0) {
    AssignError(error_msg, "activation quantization failed");
    return false;
  }
  q->data = slot;
  return true;
}

bool Executor::Dense(const DeviceTensor& w, const Q8Input& q, float* out,
                     std::string* error_msg) const {
  // Decode copies: a Q4_1 requantized weight serves the narrow GEMV.
  if (w.decode_data != nullptr && w.decode_type == GgmlType::kQ4_1 &&
      q.data != nullptr) {
    if (w.cols != q.k) {
      AssignError(error_msg, "quantized input width mismatch");
      return false;
    }
    if (qfn_mmq_q4_1_dense_vec_preq(
            w.decode_data, nullptr, q.data, out, static_cast<int>(w.rows),
            static_cast<int>(q.n), static_cast<int>(w.cols), stream_) != 0) {
      AssignError(error_msg, "Q4_1 decode GEMV failed");
      return false;
    }
    return true;
  }
  if (w.decode_data != nullptr && w.decode_type == GgmlType::kQ2_K &&
      q.data != nullptr && q.n == 1) {
    if (w.cols != q.k) {
      AssignError(error_msg, "quantized input width mismatch");
      return false;
    }
    if (qfn_mmq_q2_k_dense_vec_preq(
            w.decode_data, q.data, out, static_cast<int>(w.rows),
            static_cast<int>(q.n), static_cast<int>(w.cols), stream_) != 0) {
      AssignError(error_msg, "Q2_K decode GEMV failed");
      return false;
    }
    return true;
  }
  if (w.type == GgmlType::kQ8_0 && q.data != nullptr) {
    if (w.cols != q.k) {
      AssignError(error_msg, "quantized input width mismatch");
      return false;
    }
    if (qfn_mmq_q8_0_dense_vec_preq(
            w.data, nullptr, q.data, out, static_cast<int>(w.rows),
            static_cast<int>(q.n), static_cast<int>(w.cols), stream_) != 0) {
      AssignError(error_msg, "Q8_0 GEMV failed");
      return false;
    }
    return true;
  }
  return Dense(w, q.x, out, q.n, error_msg);
}

bool Executor::GatedDense(const DeviceTensor& up, const DeviceTensor& gate,
                          const float* x, float* out, std::uint32_t n_tokens,
                          const DeviceTensor* down,
                          std::string* error_msg) const {
  // Decode and verification use the same fused projections and activation.
  // A different SwiGLU rounding can change later activation quantization.
  if (!MatrixRows(n_tokens) && up.type == GgmlType::kQ8_0 &&
      gate.type == GgmlType::kQ8_0 && up.rows == gate.rows &&
      up.cols == gate.cols) {
    Q8Input xq;
    if (!Quantize(x, n_tokens, up.cols, &xq, error_msg)) {
      return false;
    }
    if (qfn_mmq_q8_0_dense_vec_preq(up.data, gate.data, xq.data, out,
                                    static_cast<int>(up.rows),
                                    static_cast<int>(n_tokens),
                                    static_cast<int>(up.cols), stream_) != 0) {
      AssignError(error_msg, "gated Q8_0 GEMV failed");
      return false;
    }
    return true;
  }
  // Decode copies: fused gate+up from their Q4_1 requantized weights.
  if (!MatrixRows(n_tokens) && up.decode_data != nullptr &&
      gate.decode_data != nullptr && up.decode_type == GgmlType::kQ4_1 &&
      gate.decode_type == GgmlType::kQ4_1 && up.rows == gate.rows &&
      up.cols == gate.cols) {
    Q8Input xq;
    if (!Quantize(x, n_tokens, up.cols, &xq, error_msg)) {
      return false;
    }
    if (qfn_mmq_q4_1_dense_vec_preq(up.decode_data, gate.decode_data, xq.data,
                                    out, static_cast<int>(up.rows),
                                    static_cast<int>(n_tokens),
                                    static_cast<int>(up.cols), stream_) != 0) {
      AssignError(error_msg, "gated Q4_1 decode GEMV failed");
      return false;
    }
    return true;
  }
  // Swiglu is in place over its first operand.
  if (!Dense(gate, x, out, n_tokens, error_msg) ||
      !Dense(up, x, s_.shexp_gate, n_tokens, error_msg)) {
    return false;
  }
  // A wide batch writes the down projection's staged input directly (the
  // F32 rows are read by nothing else): F16 rows for the F16 route, else
  // the tiled Q8 layout; the cache lets Dense skip its activation pass.
  if (down != nullptr && down->cols == up.rows && MatrixRows(n_tokens) &&
      n_tokens <= options_.max_batch) {
    if (DenseF16Route(*down, n_tokens)) {
      // A private F16 buffer: s_.x_half keeps the narrowed token rows the
      // router left there, which the routed experts read next.
      SwigluHalf(out, s_.shexp_gate, s_.shexp_half,
                 static_cast<std::size_t>(n_tokens) * up.rows, stream_);
      shexp_half_ready_ = true;
      return true;
    }
    if (down->type == GgmlType::kQ8_0 &&
        SwigluQ8Tiled(out, s_.shexp_gate, s_.x_q8t, n_tokens, up.rows,
                      stream_)) {
      q8t_src_ = out;
      q8t_rows_ = n_tokens;
      q8t_cols_ = up.rows;
      return true;
    }
  }
  Swiglu(out, s_.shexp_gate, static_cast<std::size_t>(n_tokens) * up.rows,
         stream_);
  return true;
}

void Executor::PrepareHalfInput(const float* x, std::uint32_t rows,
                                std::uint32_t cols) const {
  if (half_src_ == x && half_rows_ == rows && half_cols_ == cols &&
      !half_bf16_) {
    return;
  }
  NarrowActivations(x, s_.x_half, false, static_cast<std::size_t>(rows) * cols,
                    stream_);
  half_src_ = x;
  half_rows_ = rows;
  half_cols_ = cols;
  half_bf16_ = false;
}

bool Executor::DenseF16Route(const DeviceTensor& w,
                             std::uint32_t n_tokens) const {
  return w.type == GgmlType::kQ8_0 && MatrixRows(n_tokens) &&
         w.rows >= kDenseF16MinRows && w.cols <= kDenseF16MaxCols &&
         w.cols <= model_->max_half_cols();
}

bool Executor::Dense(const DeviceTensor& w, const float* x, float* out,
                     std::uint32_t n_tokens, std::string* error_msg) const {
  if (w.type == GgmlType::kQ4_K || w.type == GgmlType::kQ2_K) {
    // The draft head (DeviceModel::SetDraftVocab) as one routed expert:
    // every row's logits are the same at any batch width. The Q2_K copy is
    // the screening proxy (Executor::ScreenHead).
    if (n_tokens > kDraftHeadRows || s_.draft_head_ids == nullptr ||
        qfn_mmq_moe_vec(static_cast<int>(w.type), w.data, x, s_.draft_head_ids,
                        out, static_cast<int>(w.rows), static_cast<int>(w.cols),
                        static_cast<int>(n_tokens), 1, 1, stream_) != 0) {
      AssignError(error_msg, "draft head projection failed");
      return false;
    }
    return true;
  }
  if (w.type == GgmlType::kQ8_0) {
    if (!MatrixRows(n_tokens)) {
      Q8Input q;
      return Quantize(x, n_tokens, w.cols, &q, error_msg) &&
             Dense(w, q, out, error_msg);
    }
    // Wide batches: the F16 route for the shapes it wins (F16 rows in
    // s_.x_half, often left there by a producer), else activations
    // quantized per 32-wide block into the tiled layout and the int8 WMMA
    // GEMM. Both staging buffers hold max_batch rows; a wider call (the
    // draft block folds its streams into rows) runs in pieces.
    const bool f16 = DenseF16Route(w, n_tokens);
    const std::uint32_t piece = static_cast<std::uint32_t>(options_.max_batch);
    for (std::uint32_t r0 = 0; r0 < n_tokens; r0 += piece) {
      const std::uint32_t rows = std::min(piece, n_tokens - r0);
      // The staging buffer may already hold this input (a producer wrote
      // it, or the previous projection read the same rows).
      const float* src = x + static_cast<std::size_t>(r0) * w.cols;
      if (f16) {
        PrepareHalfInput(src, rows, w.cols);
        if (!DenseF16Gemm(w.data, static_cast<const __half*>(s_.x_half),
                          out + static_cast<std::size_t>(r0) * w.rows, rows,
                          w.rows, w.cols, stream_)) {
          AssignError(error_msg, "dense F16 GEMM failed");
          return false;
        }
        continue;
      }
      if (!(q8t_src_ == src && q8t_rows_ == rows && q8t_cols_ == w.cols)) {
        QuantizeQ8Tiled(src, s_.x_q8t, rows, w.cols, stream_);
        q8t_src_ = src;
        q8t_rows_ = rows;
        q8t_cols_ = w.cols;
      }
      if (!W8A8Gemm(w.data, s_.x_q8t,
                    out + static_cast<std::size_t>(r0) * w.rows, rows, w.rows,
                    w.cols, stream_)) {
        AssignError(error_msg, "W8A8 GEMM failed");
        return false;
      }
    }
    return true;
  }
  if (!MatrixRows(n_tokens)) {
    SmallGemm(w.data, SmallType(w.type), x, out, n_tokens, w.rows, w.cols,
              stream_);
    return true;
  }
  // Wide batches of the unquantized projections (router, alpha/beta,
  // indexer): out[t][m] = sum_k w[m][k] x[t][k].
  const int m = static_cast<int>(w.rows);
  const int k = static_cast<int>(w.cols);
  const int n = static_cast<int>(n_tokens);
  if (w.type == GgmlType::kF32) {
    const float alpha = 1.0F;
    const float beta = 0.0F;
    if (hipblasSgemm(blas_, HIPBLAS_OP_T, HIPBLAS_OP_N, m, n, k, &alpha,
                     static_cast<const float*>(w.data), k, x, k, &beta, out,
                     m) != HIPBLAS_STATUS_SUCCESS) {
      AssignError(error_msg, "hipBLAS GEMM failed");
      return false;
    }
    return true;
  }
  const bool bf16 = w.type == GgmlType::kBF16;
  const hipDataType type = bf16 ? HIP_R_16BF : HIP_R_16F;
  if (!(half_src_ == x && half_rows_ == n_tokens && half_cols_ == w.cols &&
        half_bf16_ == bf16)) {
    NarrowActivations(x, s_.x_half, bf16, static_cast<std::size_t>(n) * k,
                      stream_);
    half_src_ = x;
    half_rows_ = n_tokens;
    half_cols_ = w.cols;
    half_bf16_ = bf16;
  }
  return blaslt_->Gemm(w.data, s_.x_half, out, type, m, n, k, error_msg);
}

bool Executor::LoraAdd(const DeviceLoopLora& l, const float* x, float* dst,
                       std::uint32_t n, std::uint32_t dst_row_stride,
                       std::string* error_msg) const {
  // (x @ a^T) * (gate * alpha/rank) @ b^T, then added into dst's leading
  // b.rows floats per row. Rank space and output rows live in fixed scratch.
  if (!Dense(l.a, x, s_.lora_y, n, error_msg)) {
    return false;
  }
  LoopRankGate(s_.lora_y, l.gates, loop_pass_, n, stream_);
  if (!Dense(l.b, s_.lora_y, s_.lora_delta, n, error_msg)) {
    return false;
  }
  LoopAddInto(dst, s_.lora_delta, n, l.b.rows, dst_row_stride, stream_);
  return true;
}

void Executor::RoutedHints(const DeviceTensor& w,
                           std::uint32_t n_tokens) const {
  // The column grid is bounded by the largest expert bucket and the tile
  // width fitted to the whole distribution (see RouteHints); the fallback
  // bound is the token count with a tile near twice the mean bucket.
  if (routed_max_rows_ > 0) {
    qfn_mmq_set_routed_max_expert_rows(static_cast<int>(routed_max_rows_));
    qfn_mmq_set_routed_tile_cols(routed_tile_cols_);
    return;
  }
  qfn_mmq_set_routed_max_expert_rows(static_cast<int>(n_tokens));
  qfn_mmq_set_routed_tile_cols(
      RoutedTileCols(n_tokens, config().num_experts_used, w.experts));
}

bool Executor::RouteHints(std::uint32_t n_tokens,
                          std::string* error_msg) const {
  // Every column tile past an expert's bucket still costs a dispatch and a
  // full shared-memory reservation, so the grid is cut to the real largest
  // bucket. Counts are downloaded before the shared expert; wait only for
  // that download while the shared expert continues on the same stream.
  const Config& c = config();
  routed_max_rows_ = 0;
  routed_64_tiles_ = 0;
  routed_pair_tiles_ = 0;
  routed_pair_offset_ = 0;
  routed_pair_rows_ = 64;
  if (!ExpertMatrixRows(n_tokens)) {
    return true;
  }
  if (!Check(hipEventSynchronize(counts_ready_), "expert counts", error_msg)) {
    return false;
  }
  // The F16 expert GEMM launches one block per (expert, row tile of its
  // 16-padded bucket): the map is built here and uploaded ahead of the
  // launches on the same stream.
  std::uint32_t max_rows = 0;
  std::uint32_t n_tiles = 0;
  routed_tile_rows_ = RoutedTileRows(
      static_cast<std::size_t>(n_tokens) * c.num_experts_used, c);
  std::uint64_t routed = 0;
  for (std::uint32_t e = 0; e < c.num_experts; ++e) {
    const std::uint32_t padded = (counts_host_[e] + 15u) / 16u * 16u;
    max_rows = std::max(max_rows, counts_host_[e]);
    routed += counts_host_[e];
    for (std::uint32_t j = 0;
         j < (padded + routed_tile_rows_ - 1) / routed_tile_rows_; ++j) {
      tiles_host_[n_tiles++] = static_cast<std::int32_t>(e | (j << 16));
    }
  }
  // Top-k over softmax probabilities picks an expert for every slot unless a
  // token's router logits are not finite: then it picks none, and the expert
  // GEMMs would run without that token (or, for a whole pass, with no tiles at
  // all). Name the cause rather than a GEMM failure. A last-row catch-up reads
  // the counts of the whole batch it follows.
  const std::uint64_t slots =
      static_cast<std::uint64_t>(n_tokens) * c.num_experts_used;
  if (counts_tokens_ == n_tokens && routed != slots) {
    AssignError(error_msg, "router selected no expert for " +
                               std::to_string(slots - routed) + " of " +
                               std::to_string(slots) +
                               " token slots: non-finite router logits");
    return false;
  }
  routed_max_rows_ = std::max<std::uint32_t>(1, max_rows);
  routed_n_tiles_ = n_tiles;
  // Append the 64-token map for gate/up and eligible down projections.
  // Prefill expert buckets also get a 128-token gate/up map: it amortizes
  // weight decoding, while short buckets retain the cheaper 64-token tile.
  if (WidePrefill(n_tokens)) {
    for (std::uint32_t e = 0; e < c.num_experts; ++e) {
      const std::uint32_t padded = (counts_host_[e] + 15u) / 16u * 16u;
      for (std::uint32_t j = 0; j < (padded + 63u) / 64u; ++j)
        tiles_host_[n_tiles++] = static_cast<std::int32_t>(e | (j << 16));
    }
    routed_64_tiles_ = n_tiles - routed_n_tiles_;
    routed_pair_offset_ = routed_n_tiles_;
    routed_pair_tiles_ = routed_64_tiles_;
    std::uint32_t tiles_128 = 0;
    for (std::uint32_t e = 0; e < c.num_experts; ++e) {
      tiles_128 += (counts_host_[e] + 127u) / 128u;
    }
    if (tiles_128 * 4 <= routed_64_tiles_ * 3) {
      routed_pair_rows_ = 128;
      routed_pair_offset_ = n_tiles;
      routed_pair_tiles_ = tiles_128;
      for (std::uint32_t e = 0; e < c.num_experts; ++e) {
        for (std::uint32_t j = 0; j < (counts_host_[e] + 127u) / 128u; ++j) {
          tiles_host_[n_tiles++] = static_cast<std::int32_t>(e | (j << 16));
        }
      }
    }
  }
  routed_tile_cols_ = qfn_mmq_routed_tile_cols_for_counts(
      counts_host_, static_cast<int>(c.num_experts));
  return n_tiles == 0 || Check(hipMemcpyAsync(s_.routed_tiles, tiles_host_,
                                              n_tiles * sizeof(std::int32_t),
                                              hipMemcpyHostToDevice, stream_),
                               "routed tile map upload", error_msg);
}

bool Executor::Experts(const DeviceTensor& w, const float* x,
                       const std::int32_t* ids, float* out,
                       std::uint32_t n_rows, std::uint32_t n_used,
                       std::uint32_t n_tokens, std::string* error_msg) const {
  const int M = static_cast<int>(w.rows);
  const int K = static_cast<int>(w.cols);
  const int E = static_cast<int>(w.experts);
  const int T = static_cast<int>(n_rows);
  const int U = static_cast<int>(n_used);
  // The vector entries loop over column chunks, so the decode-time down
  // projection (top-k rows, one expert each) stays on them as well.
  // Verification keeps the same quantization and reduction as single-token
  // decoding even when top-k expansion produces more than 32 slot rows.
  const bool tiled =
      (prefill_phase || n_rows > 4 * kVecBatch) && MatrixRows(n_tokens);
  if (tiled) {
    RoutedHints(w, n_tokens);
  }
  int rc = -1;
  if (!tiled) {
    rc = qfn_mmq_moe_vec(static_cast<int>(w.type), w.data, x, ids, out, M, K, T,
                         E, U, stream_);
  } else {
    switch (w.type) {
      case GgmlType::kQ4_K:
        rc = qfn_mmq_q4_K_moe_raw(w.data, x, ids, out, M, K, T, E, U, stream_);
        break;
      case GgmlType::kQ5_K:
        rc = qfn_mmq_q5_K_moe_raw(w.data, x, ids, out, M, K, T, E, U, stream_);
        break;
      case GgmlType::kQ5_1:
        rc = qfn_mmq_q5_1_moe_raw(w.data, x, ids, out, M, K, T, E, U, stream_);
        break;
      case GgmlType::kQ8_0:
        rc = qfn_mmq_q8_0_moe_raw(w.data, x, ids, out, M, K, T, E, U, stream_);
        break;
      case GgmlType::kQ6_K:
        rc = qfn_mmq_q6_K_moe_raw(w.data, x, ids, out, M, K, T, E, U, stream_);
        break;
      case GgmlType::kIQ3_S:
        rc = qfn_mmq_iq3_s_moe_raw(w.data, x, ids, out, M, K, T, E, U, stream_);
        break;
      case GgmlType::kIQ4_XS:
        rc =
            qfn_mmq_iq4_xs_moe_raw(w.data, x, ids, out, M, K, T, E, U, stream_);
        break;
      case GgmlType::kIQ4_NL:
        rc =
            qfn_mmq_iq4_nl_moe_raw(w.data, x, ids, out, M, K, T, E, U, stream_);
        break;
      default:
        break;
    }
  }
  if (rc != 0) {
    AssignError(error_msg, "expert GEMM failed");
    return false;
  }
  return true;
}

bool Executor::GatedExperts(const DeviceTensor& a, const DeviceTensor& b,
                            const float* x, const std::int32_t* ids, float* out,
                            std::uint32_t n_tokens, std::uint32_t n_used,
                            std::string* error_msg) const {
  const bool same_shape = a.type == b.type && a.rows == b.rows &&
                          a.cols == b.cols && a.experts == b.experts;
  if (!MatrixRows(n_tokens) && n_used <= 32 && same_shape &&
      (a.type == GgmlType::kQ4_K || a.type == GgmlType::kQ5_K ||
       a.type == GgmlType::kQ8_0)) {
    // The shared expert quantized the same rows (or their producer did).
    const void* ready = ReadyQ8(x, n_tokens, a.cols);
    if ((ready != nullptr
             ? qfn_mmq_moe_gated_vec_preq(
                   static_cast<int>(a.type), a.data, b.data, ready, ids, out,
                   static_cast<int>(a.rows), static_cast<int>(a.cols),
                   static_cast<int>(n_tokens), static_cast<int>(a.experts),
                   static_cast<int>(n_used), stream_)
             : qfn_mmq_moe_gated_vec(
                   static_cast<int>(a.type), a.data, b.data, x, ids, out,
                   static_cast<int>(a.rows), static_cast<int>(a.cols),
                   static_cast<int>(n_tokens), static_cast<int>(a.experts),
                   static_cast<int>(n_used), stream_)) != 0) {
      AssignError(error_msg, "gated expert vector projection failed");
      return false;
    }
    return true;
  }
  if (!ExpertMatrixRows(n_tokens) && same_shape) {
    if (qfn_mmq_moe_vec(static_cast<int>(a.type), a.data, x, ids, out,
                        static_cast<int>(a.rows), static_cast<int>(a.cols),
                        static_cast<int>(n_tokens), static_cast<int>(a.experts),
                        static_cast<int>(n_used), stream_, b.data,
                        s_.up_e) != 0) {
      AssignError(error_msg, "expert vector pair GEMM failed");
      return false;
    }
  } else if (same_shape && a.type == GgmlType::kQ4_K) {
    // The wide Q4_K path shares its gather and tiled quantization as well.
    RoutedHints(a, n_tokens);
    if (qfn_mmq_q4_K_moe_pair_unique(
            a.data, b.data, x, ids, out, s_.up_e, static_cast<int>(a.rows),
            static_cast<int>(a.cols), static_cast<int>(n_tokens),
            static_cast<int>(a.experts), static_cast<int>(n_used),
            stream_) != 0) {
      AssignError(error_msg, "expert pair GEMM failed");
      return false;
    }
  } else if (!Experts(a, x, ids, out, n_tokens, n_used, n_tokens, error_msg) ||
             !Experts(b, x, ids, s_.up_e, n_tokens, n_used, n_tokens,
                      error_msg)) {
    return false;
  }
  Swiglu(out, s_.up_e, static_cast<std::size_t>(n_tokens) * n_used * a.rows,
         stream_);
  return true;
}

namespace {

/// A mixer's F32 inject weights, which its combine can apply (see Combine).
const float* InjectWeights(const DeviceMixer& m) {
  return !m.inject.empty() && m.inject.type == GgmlType::kF32 ? m.inject.f32()
                                                              : nullptr;
}

}  // namespace

bool Executor::FusedMixer(const DeviceMixer& m, std::uint32_t n_tokens) const {
  // Model geometry and Q8_0 projections only: a mixer in another format
  // keeps the separate kernels.
  const Config& c = config();
  return hc_fused_state_ != nullptr && !MatrixRows(n_tokens) &&
         n_tokens <= kVecBatch && c.hc_count == 4 &&
         ((c.hidden_size == 2560 && c.hc_low_rank == 320) ||
          (c.hidden_size == 2048 && c.hc_low_rank == 256)) &&
         m.down.type == GgmlType::kQ8_0 && m.down.rows == c.hc_low_rank &&
         m.down.cols == c.HcDim() && m.up.type == GgmlType::kQ8_0 &&
         m.up.rows == c.HcDim() && m.up.cols == c.hc_low_rank;
}

void Executor::Combine(float* res, const float* gamma, std::uint32_t n_tokens,
                       const float* inject_w, const DeviceMixer* next) const {
  const Config& c = config();
  inject_fused_ = nullptr;
  // Wide batches hand the next mixer an F16 norm for its epilogue and the
  // same norm quantized into the tiled Q8 layout for its W8A8 down
  // projection: half the bytes for the combine and the epilogue, and no
  // separate activation pass for the projection.
  xn_half_ = wide_mixer_ && MatrixRows(n_tokens) && gamma != nullptr;
  xn_q8_ready_ = {};  // s_.xn is rewritten (or left stale) below
  // The next mixer's inject pass reads only the F16 norm written here.
  const float* fused_inject = xn_half_ && n_tokens >= 96 ? inject_w : nullptr;
  const bool defer = defer_residual_;
  defer_residual_ = false;
  const bool deferred = res_deferred_;
  res_deferred_ = false;
  if (moe_pending_) {
    // The MoE epilogue was deferred to this combine (see Moe), and with it
    // the previous combine's residual update when that was deferred too.
    moe_pending_ = false;
    const auto* down = reinterpret_cast<const __half*>(s_.down_e);
    const float* fused_w = deferred ? fused_inject : nullptr;
    if (wide_mixer_ && MatrixRows(n_tokens) &&
        HcCombineMoeF16(
            res, down, s_.weights, s_.shexp_out, s_.router + c.num_experts,
            c.num_experts + 1, c.num_experts_used, s_.inject, inject_parts_,
            gamma, s_.xn_half, s_.xn_q8t, n_tokens, c.hidden_size, c.hc_count,
            c.rms_eps, stream_, deferred ? s_.block_out : nullptr,
            deferred ? s_.hc_defer_w : nullptr, s_.inject, fused_w,
            XnHalfPad(c), expert_stride_)) {
      inject_fused_ = fused_w;
      return;
    }
    if (deferred) {
      HcApplyDeferred(res, s_.block_out, s_.hc_defer_w, n_tokens, c.hidden_size,
                      stream_);
    }
    MoeEpilogueVec4F16(down, s_.weights, s_.shexp_out,
                       s_.router + c.num_experts, c.num_experts + 1,
                       s_.block_out, n_tokens, c.num_experts_used,
                       c.hidden_size, stream_, expert_stride_);
  }
  if (deferred) {
    // Only a fused MoE combine follows a deferring one; settle the update
    // before anything else reads the residual.
    HcApplyDeferred(res, s_.block_out, s_.hc_defer_w, n_tokens, c.hidden_size,
                    stream_);
  }
  if (xn_half_) {
    // The FFN combine that follows rereads this block output (42 MB at
    // 4,096 tokens) instead of this combine writing the residual and the
    // next reading it back (168 MB each).
    const bool defer_now = defer && c.hc_count == 4;
    res_deferred_ = HcCombineF16(
        res, s_.block_out, s_.inject, inject_parts_, gamma, s_.xn_half,
        s_.xn_q8t, n_tokens, c.hidden_size, c.hc_count, c.rms_eps, stream_,
        defer_now ? s_.hc_defer_w : nullptr, s_.inject,
        defer_now ? fused_inject : nullptr, XnHalfPad(c));
    if (res_deferred_)
      inject_fused_ = fused_inject;
    return;
  }
  // A decode batch's next mixer quantizes xn for its down projection: the
  // combine writes those rows as well, or joins that mixer's single launch.
  if (next != nullptr && gamma != nullptr && FusedMixer(*next, n_tokens)) {
    pending_combine_ = {next,         res,        gamma,
                        s_.block_out, s_.inject,  inject_parts_,
                        s_.xn,        s_.xn_q8_1, n_tokens};
    xn_q8_ready_ = {s_.xn, s_.xn_q8_1, n_tokens, c.HcDim()};
    return;
  }
  if (!MatrixRows(n_tokens) && UnpaddedQ8(c.HcDim()) &&
      HcCombineQ8_1(res, s_.block_out, s_.inject, inject_parts_, gamma, s_.xn,
                    s_.xn_q8_1, n_tokens, c.hidden_size, c.hc_count, c.rms_eps,
                    stream_)) {
    xn_q8_ready_ = {s_.xn, s_.xn_q8_1, n_tokens, c.HcDim()};
    return;
  }
  HcCombine(res, s_.block_out, s_.inject, inject_parts_, gamma, s_.xn, n_tokens,
            c.hidden_size, c.hc_count, c.rms_eps, stream_);
}

void Executor::CaptureDflash(std::uint32_t il, const float* res,
                             const float* mixed, std::uint32_t n,
                             bool wide) const {
  if (!DflashLayer(il) || n == 0)
    return;
  const int slot =
      static_cast<int>(std::find(options_.dflash2_layers.begin(),
                                 options_.dflash2_layers.end(), il) -
                       options_.dflash2_layers.begin());
  DflashFeatures f;
  f.data = wide ? dflash_wide_ : dflash_small_;
  f.ranges[0] = {
      wide ? (n > kDflashPrefillRows ? n - kDflashPrefillRows : 0U) : 0U,
      wide ? std::min(n, kDflashPrefillRows) : std::min(n, kWideRows), 0};
  f.count = 1;
  dflash_wide_last_ = wide;
  if (wide)
    dflash_last_[1] = f;
  const int first = static_cast<int>(f.ranges[0].first);
  const int rows = static_cast<int>(f.ranges[0].rows);
  _Float16* out =
      (wide ? dflash_wide_ : dflash_small_) +
      std::size_t{f.ranges[0].row} * d2::kFeatures * config().hidden_size;
  const int ld = static_cast<int>(d2::kFeatures * config().hidden_size);
  if (options_.dflash2_mixed)
    d2::MixedFeature(stream_, static_cast<int>(config().hidden_size), mixed,
                     first, rows, out, ld, slot);
  else
    d2::HcMean(stream_, static_cast<int>(config().hidden_size), res, first,
               rows, out, ld, slot);
}

bool Executor::HcMix(const DeviceMixer& m, const float* res, bool normed,
                     float* mixed, float* inject, std::uint32_t n_tokens,
                     std::string* error_msg, bool half_only,
                     bool no_f32) const {
  const Config& c = config();
  mixed_q8_ready_ = {};  // `mixed` is rewritten below
  if (pending_combine_.mixer != nullptr) {
    const PendingCombine p = pending_combine_;
    pending_combine_ = {};
    const bool fused_inject = inject != nullptr && !m.inject.empty() &&
                              m.inject.type == GgmlType::kF32;
    if (normed && p.mixer == &m && p.res == res && p.n == n_tokens &&
        !half_only && !no_f32) {
      // The combine, both projections, SiLU and the epilogue in one launch,
      // with the outputs and producer-written Q8_1 rows of the kernels below.
      const HcFusedMix mix{
          m.down.data,
          m.up.data,
          p.res,
          p.block_out,
          p.inject,
          p.inject_parts,
          p.gamma,
          p.xn,
          p.xn_q8,
          s_.lo,
          s_.lo_q8_1,
          static_cast<std::uint32_t>(
              qfn_mmq_q8_1_bytes(1, static_cast<int>(c.hc_low_rank)) / 36 * 32),
          fused_inject ? m.inject.f32() : nullptr,
          mixed,
          s_.mixed_q8_1,
          fused_inject ? inject : nullptr,
          c.hidden_size,
          c.hc_count,
          c.hc_low_rank,
          c.rms_eps,
          1.0F / static_cast<float>(c.hc_count)};
      if (!HcMixQ8Fused(hc_fused_state_, mix, n_tokens, stream_)) {
        AssignError(error_msg, "fused HC mixer failed");
        return false;
      }
      inject_fused_ = nullptr;
      q8t_src_ = nullptr;
      half_src_ = nullptr;
      mixed_q8_ready_ = {mixed, s_.mixed_q8_1, n_tokens, c.hidden_size};
      inject_parts_ = fused_inject ? HcInjectParts(c.hidden_size) : 1;
      return inject == nullptr || m.inject.empty() || fused_inject ||
             Dense(m.inject, s_.xn, inject, n_tokens, error_msg);
    }
    // Another mixer follows after all: run the combine Combine left.
    HcCombineQ8_1(p.res, p.block_out, p.inject, p.inject_parts, p.gamma, p.xn,
                  p.xn_q8, p.n, c.hidden_size, c.hc_count, c.rms_eps, stream_);
  }
  // Without `normed` this mixer's grouped norm of res is computed here (F32);
  // otherwise the previous combine produced it, as F16 plus tiled Q8 on the
  // wide route or as F32 in s_.xn (with its Q8_1 rows on a decode batch).
  if (!normed) {
    xn_half_ = false;
    xn_q8_ready_ = {};
    RmsNormRows(res, m.norm.f32(), s_.xn, n_tokens, c.HcDim(), c.hc_count,
                c.rms_eps, stream_);
  }
  const bool extras = n_tokens <= options_.max_batch &&
                      c.hidden_size <= model_->max_half_cols();
  const bool fused_projection =
      xn_half_ && n_tokens >= 96 && extras && c.hc_count == 4 &&
      ((c.hidden_size == 2560 && c.hc_low_rank == 320) ||
       (c.hidden_size == 2048 && c.hc_low_rank == 256)) &&
      m.up.type == GgmlType::kQ8_0 && m.up.rows == c.HcDim() &&
      m.up.cols == c.hc_low_rank;
  if (fused_projection) {
    // The up projection writes x_half; keep its input in the gate buffer.
    if (!HcDownF16Gemm(m.down.data, s_.xn_q8t,
                       reinterpret_cast<__half*>(s_.hc_gate), n_tokens,
                       c.hc_low_rank, c.HcDim(), stream_)) {
      AssignError(error_msg, "fused HC down projection failed");
      return false;
    }
  } else {
    // Decode sizes with Tuning::fused_hc_down: the down GEMV applies the
    // SiluScale in its write, saving a launch.
    // The fused decode kernel reads the Q8_0 weights; a Q4_1 decode copy must
    // take the same GEMV here that a batched row takes, or the two widths
    // differ in the last bits.
    const bool fused_silu =
        Tune().fused_hc_down && !xn_half_ && !MatrixRows(n_tokens) &&
        m.down.decode_data == nullptr && m.down.type == GgmlType::kQ8_0 &&
        m.down.rows == 320 && m.down.cols == 10240 && c.hc_low_rank == 320;
    if (xn_half_) {
      if (!W8A8Gemm(m.down.data, s_.xn_q8t, s_.lo, n_tokens, m.down.rows,
                    m.down.cols, stream_)) {
        AssignError(error_msg, "W8A8 mixer down projection failed");
        return false;
      }
    } else if (fused_silu) {
      Q8Input q;
      if (!Quantize(s_.xn, n_tokens, m.down.cols, &q, error_msg) ||
          qfn_mmq_q8_0_hc_down_silu(
              m.down.data, q.data, s_.lo, static_cast<int>(n_tokens),
              1.0F / static_cast<float>(c.hc_count), stream_) != 0) {
        AssignError(error_msg, "fused HC down projection failed");
        return false;
      }
    } else if (!Dense(m.down, s_.xn, s_.lo, n_tokens, error_msg)) {
      return false;
    }
    if (!fused_silu) {
      SiluScale(s_.lo, 1.0F / static_cast<float>(c.hc_count),
                static_cast<std::size_t>(n_tokens) * c.hc_low_rank, stream_);
    }
    if (!Dense(m.up, s_.lo, s_.hc_gate, n_tokens, error_msg)) {
      return false;
    }
  }
  const bool fused_inject =
      inject != nullptr && !m.inject.empty() && m.inject.type == GgmlType::kF32;
  // The previous combine already wrote these partials from the same norm.
  const bool inject_done = fused_inject && inject == s_.inject &&
                           inject_fused_ != nullptr &&
                           inject_fused_ == m.inject.f32();
  inject_fused_ = nullptr;
  // A separate inject projection (BF16 or F16 rows) narrows its own input
  // into the cached half buffer. Keep the full mixed row available for the
  // projections that follow in that case: they narrow it again.
  const bool separate_inject =
      inject != nullptr && !m.inject.empty() && !fused_inject;
  half_only = half_only && !separate_inject;
  no_f32 = no_f32 && !separate_inject;
  const float* xn = s_.xn;
  const bool vectorized =
      xn_half_ ||
      (MatrixRows(n_tokens) && c.hc_count == 4 && c.hidden_size % 4 == 0);
  // `mixed` is being rewritten: whatever the input caches held of it is
  // stale. The wide F16 route also emits the F16 and tiled Q8 copies the
  // projections that follow read.
  q8t_src_ = nullptr;
  half_src_ = nullptr;
  if (xn_half_) {
    if (fused_projection) {
      if (!HcMixF16Gemm(m.up.data, reinterpret_cast<const __half*>(s_.hc_gate),
                        s_.xn_half,
                        fused_inject && !inject_done ? m.inject.f32() : nullptr,
                        half_only || no_f32 ? nullptr : mixed,
                        static_cast<__half*>(s_.x_half),
                        half_only ? nullptr : s_.x_q8t, inject, n_tokens,
                        c.hidden_size, c.hc_low_rank, stream_, XnHalfPad(c))) {
        AssignError(error_msg, "fused HC projection failed");
        return false;
      }
    } else {
      HcMixEpilogueVec4F16(s_.xn_half, s_.hc_gate,
                           fused_inject ? m.inject.f32() : nullptr, mixed,
                           extras ? static_cast<__half*>(s_.x_half) : nullptr,
                           extras ? s_.x_q8t : nullptr, inject, n_tokens,
                           c.hidden_size, stream_, XnHalfPad(c));
    }
    if (extras) {
      half_src_ = mixed;
      half_rows_ = n_tokens;
      half_cols_ = c.hidden_size;
      half_bf16_ = false;
      if (!half_only || !fused_projection) {
        q8t_src_ = mixed;
        q8t_rows_ = n_tokens;
        q8t_cols_ = c.hidden_size;
      }
    }
  } else if (vectorized) {
    HcMixEpilogueVec4(xn, s_.hc_gate, fused_inject ? m.inject.f32() : nullptr,
                      mixed, inject, n_tokens, c.hidden_size, c.hc_count,
                      stream_);
  } else {
    // A decode batch's projections of `mixed` share its Q8_1 rows, which
    // the epilogue writes as it stores them.
    const bool q8 = !MatrixRows(n_tokens) && UnpaddedQ8(c.hidden_size);
    HcMixEpilogue(xn, s_.hc_gate, fused_inject ? m.inject.f32() : nullptr,
                  mixed, inject, n_tokens, c.hidden_size, c.hc_count, stream_,
                  q8 ? s_.mixed_q8_1 : nullptr);
    if (q8) {
      mixed_q8_ready_ = {mixed, s_.mixed_q8_1, n_tokens, c.hidden_size};
    }
  }
  inject_parts_ = fused_inject ? (vectorized ? HcInjectPartsVec4(c.hidden_size)
                                             : HcInjectParts(c.hidden_size))
                               : 1;
  if (inject != nullptr && !m.inject.empty() && !fused_inject) {
    // A quantized inject projection (the draft block's) reads an F32 norm;
    // on the wide route the combine only produced F16, so norm again.
    if (xn_half_) {
      xn_q8_ready_ = {};
      RmsNormRows(res, m.norm.f32(), s_.xn, n_tokens, c.HcDim(), c.hc_count,
                  c.rms_eps, stream_);
    }
    if (!Dense(m.inject, xn, inject, n_tokens, error_msg)) {
      return false;
    }
  }
  return true;
}

bool Executor::PleFetch(Session& session, std::span<const std::int32_t> tokens,
                        bool speculative, std::string* error_msg) const {
  if (ple_pending_ && !WaitPle(error_msg)) {
    return false;
  }
  const Config& c = config();
  const auto n = static_cast<std::uint32_t>(tokens.size());
  // Rows a previous pass prefetched are ready by the PLE layer; any others
  // are read now, and that layer waits for them.
  ple_cold_ = true;
  if ((prefetch_.pending || prefetch_.ready) && !speculative &&
      session.ngram_ == prefetch_.before) {
    // A cache checkpoint or another step budget can end this chunk before
    // or after the hinted one. Rows are per token, so a common prefix still
    // serves every token both cover.
    const auto shared = static_cast<std::size_t>(
        std::ranges::mismatch(tokens, prefetch_.tokens).in1 - tokens.begin());
    if (shared == tokens.size() || shared == prefetch_.tokens.size()) {
      prefetch_.claimed = shared;
      ple_pending_ = true;
      if (shared == prefetch_.tokens.size()) {
        session.ngram_ = prefetch_.after;
      } else {
        HashNgramRows(
            c, session.ngram_, tokens,
            std::span<std::uint32_t>(host_rows_.data(), n * c.ple_heads));
      }
      if (shared == tokens.size()) {
        // The rows came from a prefetch launched a chunk ago: the n-gram
        // table read is cold by now.
        ple_cold_ = false;
        return true;
      }
      // Only one table read runs at a time: finish the prefetch, which had a
      // whole chunk to complete, then read the rows past it.
      FinishPrefetch();
      const auto rest = tokens.subspan(shared);
      const auto rows = rest.size() * c.ple_heads;
      HashNgramRows(c, session.ngram_, rest,
                    std::span<std::uint32_t>(host_rows_.data(), rows));
      const NgramGatherOwner owner{rows, &session.ngram_counters_};
      prefetch_.tail = ngram_->StartRead(
          std::span<const std::uint32_t>(host_rows_.data(), rows),
          std::span<float>(host_emb_ + shared * c.PleEmbeddingDim(),
                           rest.size() * c.PleEmbeddingDim()),
          std::span(&owner, 1));
      if (!prefetch_.tail) {
        prefetch_.claimed = 0;
        prefetch_.ready = false;
        ple_pending_ = false;
        AssignError(error_msg, "n-gram table read could not start");
      }
      return prefetch_.tail;
    }
  }
  FinishPrefetch();
  // Only proper prefixes need snapshots; the full batch keeps its live state.
  if (speculative) {
    for (std::uint32_t i = 0; i < n; ++i) {
      HashNgramRows(c, session.ngram_, tokens.subspan(i, 1),
                    std::span<std::uint32_t>(
                        host_rows_.data() + i * c.ple_heads, c.ple_heads));
      if (i + 1 < n) {
        session.ngram_snapshots_[i] = session.ngram_;
      }
    }
  } else {
    HashNgramRows(c, session.ngram_, tokens,
                  std::span<std::uint32_t>(host_rows_.data(), n * c.ple_heads));
  }
  const NgramGatherOwner owner{n * c.ple_heads, &session.ngram_counters_};
  ple_pending_ = ngram_->StartRead(
      std::span<const std::uint32_t>(host_rows_.data(), n * c.ple_heads),
      std::span<float>(host_emb_,
                       static_cast<std::size_t>(n) * c.PleEmbeddingDim()),
      std::span(&owner, 1));
  if (!ple_pending_) {
    AssignError(error_msg, "n-gram table read could not start");
  }
  return ple_pending_;
}

bool Executor::Wait(const char* what, std::string* error_msg) const {
  // After a many-node graph, hipStreamSynchronize returns ~0.7 ms after the
  // last kernel on Windows (the runtime's completion bookkeeping); a flag
  // written by a kernel queued behind the work is seen after ~0.3 ms. The
  // flag exists with Tuning::flag_waits only.
  if (done_flag_ == nullptr) {
    return Check(hipStreamSynchronize(stream_), what, error_msg);
  }
  if (++done_counter_ == 0) {
    ++done_counter_;
  }
  const std::uint32_t want = done_counter_;
  SignalDone(done_flag_, want, stream_);
  if (!Check(hipGetLastError(), what, error_msg)) {
    return false;
  }
  return WaitFlag(want, what, error_msg);
}

bool Executor::WaitBumped(const char* what, std::string* error_msg) const {
  // The flag counts bumps and absolute signals alike (see Wait).
  return WaitFlag(++done_counter_, what, error_msg);
}

bool Executor::WaitFlag(std::uint32_t want, const char* what,
                        std::string* error_msg) const {
  (void)hipStreamQuery(stream_);  // submit: launches are batched until a flush
  const auto start = std::chrono::steady_clock::now();
  const volatile std::uint32_t* flag = done_flag_;
  while (*flag != want) {
    if (std::chrono::steady_clock::now() - start > std::chrono::seconds(1)) {
      return Check(hipStreamSynchronize(stream_), what, error_msg);
    }
    std::this_thread::yield();
  }
  ++waits_completed_;
  unwaited_ = false;
  // Everything launched so far has finished: the next launch goes to the
  // other stream, whose last submission retired long ago (see stream_).
  if (alt_stream_ != nullptr) {
    stream_ = stream_ == primary_stream_ ? alt_stream_ : primary_stream_;
  }
  return true;
}

bool Executor::WaitPle(std::string* error_msg) const {
  const double t_ple = ttft_probe::On() ? ttft_probe::NowMs() : 0.0;
  // Tuning::flush_before_wait: HIP on Windows batches launches until a
  // flush. Without one, the layers queued before this wait (the decode
  // prefix graph, eager prefill layers) would only start at the next
  // synchronization, leaving the GPU idle for the whole n-gram wait.
  // hipStreamQuery submits them without blocking; it is illegal while a
  // graph is being captured (it would invalidate it).
  hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
  if (Tune().flush_before_wait &&
      hipStreamIsCapturing(stream_, &capture) == hipSuccess &&
      capture == hipStreamCaptureStatusNone) {
    (void)hipStreamQuery(stream_);
  }
  bool ok = ple_pending_;
  if (ok && prefetch_.claimed != 0) {
    FinishPrefetch();
    ok = prefetch_.ready;
    if (ok) {
      std::copy_n(prefetch_.rows.data(),
                  prefetch_.claimed * config().PleEmbeddingDim(), host_emb_);
    }
    if (prefetch_.tail)
      ok = ngram_->WaitRead() && ok;
    prefetch_.ready = false;
    prefetch_.claimed = 0;
    prefetch_.tail = false;
  } else if (ok) {
    ok = ngram_->WaitRead();
  }
  ple_pending_ = false;
  if (ttft_probe::On()) {
    ++ple_waits_;
    ple_wait_ms_ += ttft_probe::NowMs() - t_ple;
  }
  if (!ok) {
    AssignError(error_msg, "n-gram table read failed");
  }
  return ok;
}

void Executor::PrefetchPle(const Session& session,
                           std::span<const std::int32_t> next) const {
  const Config& c = config();
  if (ple_pending_ || prefetch_.pending || next.empty() ||
      next.size() > options_.max_batch) {
    return;
  }
  // Hashed from the history after this batch, which PleFetch already
  // advanced; the session keeps it until the next batch claims the rows.
  prefetch_.ready = false;
  prefetch_.before = session.ngram_;
  prefetch_.after = session.ngram_;
  const std::span<std::uint32_t> rows(host_rows_.data(),
                                      next.size() * c.ple_heads);
  HashNgramRows(c, prefetch_.after, next, rows);
  prefetch_.tokens.assign(next.begin(), next.end());
  const std::size_t count = next.size() * c.PleEmbeddingDim();
  if (prefetch_.rows.size() < count) {
    prefetch_.rows.resize(count);
  }
  const NgramGatherOwner owner{rows.size(), &session.ngram_counters_};
  prefetch_.pending =
      ngram_->StartRead(rows, std::span<float>(prefetch_.rows.data(), count),
                        std::span(&owner, 1));
}

void Executor::FinishPrefetch() const {
  if (prefetch_.pending) {
    prefetch_.ready = ngram_->WaitRead();
    prefetch_.pending = false;
  }
}

void Executor::Prefetch(std::uint32_t n_tokens, const DeviceTensor* a,
                        std::size_t a_bytes, const DeviceTensor* b,
                        std::size_t b_bytes) const {
  if (!decode_prefetch_ || prefill_phase || n_tokens > kVecBatch) {
    return;
  }
  PrefetchRanges ranges{};
  auto add = [&ranges](const DeviceTensor* w, std::size_t bytes) {
    if (w == nullptr || w->data == nullptr || bytes == 0 ||
        ranges.count >= PrefetchRanges::kMax) {
      return;
    }
    bytes = std::min(bytes, WeightBytes(*w)) / 16 * 16;
    if (bytes == 0) {
      return;
    }
    ranges.data[ranges.count] = w->data;
    ranges.bytes[ranges.count] = bytes;
    ++ranges.count;
  };
  add(a, a_bytes);
  add(b, b_bytes);
  if (ranges.count == 0) {
    return;
  }
  Check(hipEventRecord(prefetch_fork_, stream_), "prefetch fork", nullptr);
  Check(hipStreamWaitEvent(prefetch_stream_, prefetch_fork_, 0),
        "prefetch stream wait", nullptr);
  PrefetchRangesKernelLaunch(ranges, kPrefetchBlocks, prefetch_stream_);
  prefetch_pending_ = true;
}

void Executor::JoinPrefetch() const {
  if (!prefetch_pending_) {
    return;
  }
  Check(hipEventRecord(prefetch_done_, prefetch_stream_), "prefetch done",
        nullptr);
  Check(hipStreamWaitEvent(stream_, prefetch_done_, 0), "prefetch join",
        nullptr);
  prefetch_pending_ = false;
}

bool Executor::Ple(const DeviceLayer& l, Session& session, std::uint32_t n,
                   float* res, bool speculative, std::string* error_msg,
                   bool embeddings_ready) const {
  const Config& c = config();
  if (!embeddings_ready && !WaitPle(error_msg)) {
    return false;
  }
  if (!embeddings_ready && !prefetch_next_.empty()) {
    // A decode between layer groups first finishes the table read in
    // flight, so a pass that yields starts this one after its first decode
    // round (RunLayerHook); it still has most of the pass to complete.
    if (hook_ && prefill_phase) {
      prefetch_deferred_ = true;
    } else {
      PrefetchPle(session, prefetch_next_);
      prefetch_next_ = {};
    }
  }
  const std::uint32_t hc_dim = c.HcDim();
  Q8Input emb;
  if (!Quantize(s_.ple_emb, n, c.PleEmbeddingDim(), &emb, error_msg) ||
      !Dense(l.ple_key, emb, s_.ple_key, error_msg) ||
      !Dense(l.ple_value, emb, s_.ple_value, error_msg)) {
    return false;
  }
  RmsNormRows(s_.ple_key, l.ple_norm_key.f32(), s_.ple_key, n, hc_dim,
              c.hc_count, c.rms_eps, stream_);
  RmsNormRows(res, l.ple_norm_query.f32(), s_.ple_query, n, hc_dim, c.hc_count,
              c.rms_eps, stream_);
  PleGate(s_.ple_key, s_.ple_query, s_.ple_value, s_.ple_gated, n,
          c.hidden_size, c.hc_count, stream_);
  RmsNormRows(s_.ple_gated, l.ple_norm_conv.f32(), s_.ple_norm, n, hc_dim,
              c.hc_count, c.rms_eps, stream_);
  PleConv(s_.ple_norm, l.ple_conv1d.f32(), session.ple_history_,
          s_.ple_history_scratch, s_.ple_conv,
          speculative ? session.ple_snapshots_ : RollbackRows{}, n, hc_dim,
          c.ple_conv_kernel, c.ple_ngram_size, stream_);
  PleInject(res, s_.ple_gated, s_.ple_conv,
            static_cast<std::size_t>(n) * hc_dim, stream_);
  return true;
}

void Executor::MarkPhase(std::uint32_t phase, std::uint32_t rows) const {
  if (Tl().Layers()) {
    Tl().Gpu(stream_, Timeline::kPhaseMark,
             (phase << 16) | std::min(rows, 255u));
  }
}

bool Executor::ApplyLptune(Session& s, const LptuneWeights& weights,
                           float strength, std::string* error_msg) const {
  if (!(strength > 0.0F))
    return true;  // 0 or NaN: exact no-op
  // A one-token prompt pass keeps its update row in the ring; replay it first
  // so the edit sees the fully materialized state (same arithmetic the next
  // pass would run). No-op when the ring is empty, i.e. the normal case.
  MaterializeGdn(s);
  if (hipStreamSynchronize(stream_) != hipSuccess) {
    if (error_msg != nullptr)
      *error_msg = "LPTune: stream sync failed";
    return false;
  }
  // shortcut: host round-trip edit (~120 MB per request on unified memory);
  // upgrade to an on-device kernel if per-turn latency ever matters.
  constexpr std::size_t kStateElems = 32 * 128 * 128;
  std::vector<float> scratch(kStateElems);
  for (std::size_t il = 0; il < s.linear_.size(); ++il) {
    Session::LinearState& ls = s.linear_[il];
    if (ls.state == nullptr)
      continue;  // not a GDN layer
    const int a = LptuneAdapterIndex(static_cast<int>(il));
    if (a < 0 ||
        static_cast<std::size_t>(a) * kStateElems > weights.bias.size()) {
      if (error_msg != nullptr)
        *error_msg = "LPTune: adapter index " + std::to_string(a) +
                     " out of range for trunk layer " + std::to_string(il);
      return false;
    }
    if (hipMemcpy(scratch.data(), ls.state, kStateElems * sizeof(float),
                  hipMemcpyDeviceToHost) != hipSuccess) {
      if (error_msg != nullptr)
        *error_msg = "LPTune: state download failed";
      return false;
    }
    ApplyLptuneEdit(weights, a, strength, scratch.data());
    if (hipMemcpy(ls.state, scratch.data(), kStateElems * sizeof(float),
                  hipMemcpyHostToDevice) != hipSuccess) {
      if (error_msg != nullptr)
        *error_msg = "LPTune: state upload failed";
      return false;
    }
  }
  return true;
}

bool Executor::LinearAttention(const DeviceLayer& l, Session::LinearState& s,
                               const float* x, float* out,
                               std::uint32_t n_tokens, bool speculative,
                               std::string* error_msg, bool projections_ready,
                               bool project_output,
                               const std::uint32_t* chain_words
#ifdef GUFO_NPU
                               ,
                               bool npu_prefill, int layer
#endif
) const {
  const Config& c = config();
  const std::uint32_t channels = c.SsmConvChannels();
  const float* qkv = s_.qkv;
  const float* z = s_.z;
  std::uint32_t qkv_stride = channels;
  std::uint32_t z_stride = c.SsmValueDim();
  bool convolved = false;
  // The Z rows' projection tiles may run on the side stream beside the
  // convolution boundary; GatedDeltaNet waits for them through z_ready, and
  // any early return joins them back through z_join.
  hipEvent_t z_ready = nullptr;
  struct ZJoin {
    const Executor* executor;
    hipEvent_t event;
    ~ZJoin() {
      if (event != nullptr &&
          hipStreamWaitEvent(executor->stream_, event, 0) != hipSuccess)
        (void)hipStreamSynchronize(executor->side_stream_);
    }
  } z_join{this, nullptr};
#ifdef GUFO_NPU
  std::unique_ptr<npu::HipLinearZTransfer> npu_transfer;
  std::unique_ptr<npu::LinearZWork> npu_work;
  const auto prefill = model_->npu_prefill();
#endif
  if (!l.ssm_in.empty()) {
    // Wide prefill convolves QKV in the projection's LDS tile. The raw
    // boundary rows remain available for the rolling history update.
    if (!projections_ready && !speculative && WidePrefill(n_tokens) &&
        n_tokens <= options_.max_batch && DenseF16Route(l.ssm_in, n_tokens) &&
        loop_layer_ == nullptr) {
      PrepareHalfInput(x, n_tokens, l.ssm_in.cols);
#ifdef GUFO_NPU
      if (prefill && prefill->lane_ready() &&
          npu::LinearZQualified(n_tokens, options_.max_batch, npu_prefill,
                                speculative, projections_ready,
                                l.npu_z.get())) {
        try {
          npu_transfer = std::make_unique<npu::HipLinearZTransfer>(
              prefill, static_cast<const std::uint16_t*>(s_.x_half), s_.qkvz,
              n_tokens, stream_, static_cast<unsigned>(l.ssm_in.rows),
              0xffffffffU, nullptr, static_cast<unsigned>(l.ssm_in.cols));
          npu_work = npu::BeginLinearZ(
              l.npu_z, *npu_transfer, layer,
              [prefill](auto a, auto b, auto info) {
                return prefill->session().Dispatch(a, b, std::move(info));
              },
              [prefill](std::string error) {
                prefill->Reject(std::move(error));
              },
              [prefill](auto a, const auto& b, const auto& consume) {
                return prefill->session().DispatchBatch(a, b, consume);
              });
        } catch (const std::exception& e) {
          prefill->Reject(e.what());
          npu_work.reset();
          npu_transfer.reset();
        }
      }
#endif
      convolved = DenseF16SsmGemm(
          l.ssm_in.data, static_cast<const __half*>(s_.x_half),
          l.ssm_conv1d.f32(), s.conv_state, s_.qkvz, s_.conv_scratch, n_tokens,
          l.ssm_in.rows, l.ssm_in.cols, channels, c.ssm_conv_kernel, stream_
#ifdef GUFO_NPU
          ,
          npu_work ? l.npu_z->gpu_rows : 0, npu_work ? nullptr : side_stream_,
          npu_work ? nullptr : side_start_
#else
          ,
          side_stream_, side_start_
#endif
      );
#ifdef GUFO_NPU
      if (npu_work) {
        if (!convolved) {
          prefill->Reject("NPU linear GPU prefix launch rejected");
          AssignError(error_msg, "NPU linear GPU prefix launch rejected");
          return false;
        }
        convolved = l.npu_z->gpu_rows >= channels;
      }
#endif
      if (convolved
#ifdef GUFO_NPU
          && npu_work == nullptr
#endif
      ) {
        // The Z tiles are queued on the side stream; GatedDeltaNet waits for
        // this event before it reads the Z rows.
        if (!Check(hipEventRecord(side_done_, side_stream_), "side stream join",
                   error_msg)) {
          if (!capturing_)
            (void)hipStreamSynchronize(side_stream_);
          return false;
        }
        z_ready = side_done_;
        z_join.event = side_done_;
      }
    }
    if (!projections_ready && !convolved &&
#ifdef GUFO_NPU
        !npu_work &&
#endif
        !Dense(l.ssm_in, x, s_.qkvz, n_tokens, error_msg)) {
      return false;
    }
    qkv = s_.qkvz;
    z = s_.qkvz + channels;
    qkv_stride = z_stride = l.ssm_in.rows;
  } else if (!projections_ready) {
    Q8Input xq;
    if (!Quantize(x, n_tokens, c.hidden_size, &xq, error_msg) ||
        !Dense(l.ssm_qkv, xq, s_.qkv, error_msg) ||
        !Dense(l.ssm_gate, xq, s_.z, error_msg)) {
      return false;
    }
  }
  if (!projections_ready &&
      !Dense(l.ssm_alpha_beta, x, s_.alpha_beta, n_tokens, error_msg)) {
#ifdef GUFO_NPU
    if (npu_work)
      prefill->Reject("GPU alpha/beta failed with linear NPU work pending");
#endif
    return false;
  }
  const DeviceLoopLayer* const ll = loop_layer_;
  if (ll != nullptr && !projections_ready) {
    // Loop adapter: add the pass's low-rank terms to the raw projections.
    const bool stacked = !l.ssm_in.empty();
    float* const qkv_dst = stacked ? s_.qkvz : s_.qkv;
    const std::uint32_t qkv_dst_stride = stacked ? l.ssm_in.rows : channels;
    float* const z_dst = stacked ? s_.qkvz + channels : s_.z;
    const std::uint32_t z_dst_stride =
        stacked ? l.ssm_in.rows : c.SsmValueDim();
    if ((!ll->in_qkv.a.empty() && !LoraAdd(ll->in_qkv, x, qkv_dst, n_tokens,
                                           qkv_dst_stride, error_msg)) ||
        (!ll->in_z.a.empty() &&
         !LoraAdd(ll->in_z, x, z_dst, n_tokens, z_dst_stride, error_msg)) ||
        (!ll->in_a.a.empty() && !LoraAdd(ll->in_a, x, s_.alpha_beta, n_tokens,
                                         2 * c.ssm_num_v_heads, error_msg)) ||
        (!ll->in_b.a.empty() &&
         !LoraAdd(ll->in_b, x, s_.alpha_beta + c.ssm_num_v_heads, n_tokens,
                  2 * c.ssm_num_v_heads, error_msg))) {
      return false;
    }
  }
  MarkPhase(Timeline::kPhGdnProj, n_tokens);
#ifdef GUFO_NPU
  if (npu_work) {
    // Stream wait, then mapped-C decode, then GDN. The CPU keeps enqueueing;
    // callback and sticky numerical failures are checked at chunk completion.
    auto result = npu::FinishLinearZ(
        *npu_work, *npu_transfer,
        static_cast<unsigned>(l.ssm_in.rows) - l.npu_z->gpu_rows);
    if (!result.valid) {
      prefill->Reject(result.error);
      AssignError(error_msg, result.error);
      return false;
    }
  }
#endif
  // Keep the same activation precision across prefill chunk boundaries.
  // The F16 epilogue reuses the F32 output allocation. Switching this
  // projection to Q8 for a short tail changes every subsequent layer.
  // A looped layer keeps the plain F32 route: its output LoRA reads the F32
  // GDN output.
  const bool tiled = MatrixRows(n_tokens) &&
                     l.ssm_out.type == GgmlType::kQ8_0 &&
                     n_tokens <= options_.max_batch && ll == nullptr;
  const bool half_output =
      tiled && l.ssm_out.rows == 2560 && l.ssm_out.cols == 6144;
  auto* out_half =
      half_output ? reinterpret_cast<__half*>(s_.gdn_out) : nullptr;
  // A decode batch's output projection reads the epilogue's Q8_1 rows.
  const std::uint32_t value_dim = c.SsmValueDim();
  const bool out_q8_1 =
      project_output && !tiled && !MatrixRows(n_tokens) &&
      c.ssm_head_dim == 128 && l.ssm_out.type == GgmlType::kQ8_0 &&
      l.ssm_out.cols == value_dim && UnpaddedQ8(value_dim) && ll == nullptr;
  GatedDeltaNet(qkv, qkv_stride, z, z_stride, s_.alpha_beta, l.ssm_conv1d.f32(),
                l.ssm_a.f32(), l.ssm_dt.f32(), l.ssm_norm.f32(), s.conv_state,
                s_.conv_scratch, s_.qn, s_.kn, s_.gdn_raw, s.state, s_.gdn_out,
                tiled && !half_output ? s_.x_q8t : nullptr,
                // Every pass snapshots its own recurrence: a rejected draft
                // rewinds all of them.
                speculative ? s.state_snapshots : RollbackRows{},
                speculative ? s.conv_snapshots : RollbackRows{}, n_tokens,
                c.ssm_num_k_heads, c.ssm_num_v_heads, c.ssm_head_dim,
                c.ssm_conv_kernel, MatrixRows(n_tokens) && !speculative,
                convolved, c.rms_eps, stream_, out_half,
                out_q8_1 ? s_.gdn_q8_1 : nullptr, z_ready, s.chain,
                ll == nullptr ? chain_words : nullptr);
  MarkPhase(Timeline::kPhGdnScan, n_tokens);
  if (project_output) {
    Prefetch(n_tokens, &l.hc_ffn.down, kPrefetchMixerBytes, &l.ssm_out,
             kPrefetchOutputBytes);
  }
  if (!project_output) {
    return true;
  }
  if (half_output) {
    if (!DenseF16Gemm(l.ssm_out.data, out_half, out, n_tokens, l.ssm_out.rows,
                      l.ssm_out.cols, stream_)) {
      AssignError(error_msg, "SSM output F16 GEMM failed");
      return false;
    }
    MarkPhase(Timeline::kPhGdnOut, n_tokens);
    return true;
  }
  if (tiled) {
    q8t_src_ = nullptr;
    if (!W8A8Gemm(l.ssm_out.data, s_.x_q8t, out, n_tokens, l.ssm_out.rows,
                  l.ssm_out.cols, stream_)) {
      AssignError(error_msg, "W8A8 GEMM failed");
      return false;
    }
    MarkPhase(Timeline::kPhGdnOut, n_tokens);
    return true;
  }
  if (out_q8_1) {
    return Dense(l.ssm_out,
                 Q8Input{s_.gdn_out, s_.gdn_q8_1, n_tokens, value_dim}, out,
                 error_msg);
  }
  if (!Dense(l.ssm_out, s_.gdn_out, out, n_tokens, error_msg)) {
    return false;
  }
  if (ll != nullptr && !ll->out_proj.a.empty()) {
    MarkPhase(Timeline::kPhGdnOut, n_tokens);
    return LoraAdd(ll->out_proj, s_.gdn_out, out, n_tokens, c.hidden_size,
                   error_msg);
  }
  MarkPhase(Timeline::kPhGdnOut, n_tokens);
  return true;
}

bool Executor::Attention(const DeviceLayer& l, Session::AttentionState& s,
                         const float* x, float* out, std::uint32_t n_tokens,
                         const std::uint32_t* pos,
                         const std::uint32_t* first_block,
                         std::uint32_t start_pos, std::uint32_t pool_grid,
                         std::uint32_t max_context, bool sparse,
                         std::string* error_msg, bool last_only,
                         bool projections_ready, bool project_output) const {
  const Config& c = config();
  const std::uint32_t kv_row = c.AttentionKvDim();
  const DeviceLoopLayer* const ll = loop_layer_;
  // A sparse pass writes no attention output: nothing to prefetch for it, and
  // its skipped reads free the prefetch stream's queue (tg64@d16K 29.32 ->
  // 29.67 upstream).
  if (project_output && !sparse) {
    Prefetch(n_tokens, &l.hc_attn.down, kPrefetchMixerBytes, &l.attn_out,
             kPrefetchOutputBytes);
  }
  const std::uint32_t index_capacity =
      IndexerCapacity(c, options_.max_batch, max_context);
  bool prepared = false;
  if (!l.attn_qkv.empty()) {
    const bool fused_projection =
        !projections_ready && WidePrefill(n_tokens) &&
        n_tokens <= options_.max_batch && DenseF16Route(l.attn_qkv, n_tokens) &&
        l.attn_qkv.rows == (2 * c.num_heads + 4) * c.head_dim &&
        l.attn_qkv.cols == c.hidden_size &&
        (c.num_heads == 24 || c.num_heads == 16) && c.num_kv_heads == 2 &&
        c.head_dim == 256 && c.rotary_dim == 64 && ll == nullptr;
    if (fused_projection) {
      PrepareHalfInput(x, n_tokens, l.attn_qkv.cols);
      prepared = AttentionF16Gemm(
          l.attn_qkv.data, static_cast<const __half*>(s_.x_half),
          l.attn_q_norm.f32(), l.attn_k_norm.f32(), s_.q, s_.attn_gate,
          s.k_cache, s.v_cache, n_tokens, pos, c.rope_theta, c.rms_eps,
          c.num_heads, c.hidden_size, stream_, s.rope);
      if (!prepared) {
        AssignError(error_msg, "fused attention projection failed");
        return false;
      }
    } else {
      if (!projections_ready &&
          !Dense(l.attn_qkv, x, s_.qg, n_tokens, error_msg)) {
        return false;
      }
      if (ll != nullptr && !projections_ready) {
        // Loop adapter: q/k/v low-rank terms join the packed qg rows before
        // normalization, RoPE and the KV store, so the pass's rows replace
        // the previous pass's at the current position.
        const std::uint32_t q_rows = 2 * c.AttentionQDim();
        const std::uint32_t qkv_row = l.attn_qkv.rows;
        if ((!ll->q.a.empty() &&
             !LoraAdd(ll->q, x, s_.qg, n_tokens, qkv_row, error_msg)) ||
            (!ll->k.a.empty() && !LoraAdd(ll->k, x, s_.qg + q_rows, n_tokens,
                                          qkv_row, error_msg)) ||
            (!ll->v.a.empty() && !LoraAdd(ll->v, x, s_.qg + q_rows + kv_row,
                                          n_tokens, qkv_row, error_msg))) {
          return false;
        }
      }
      prepared = PrepareAttention(
          s_.qg, l.attn_qkv.rows, l.attn_q_norm.f32(), l.attn_k_norm.f32(),
          s_.q, s_.attn_gate, s.k_cache, s.v_cache, n_tokens, c.num_heads,
          c.num_kv_heads, c.head_dim, c.rotary_dim, pos, c.rope_theta,
          c.rms_eps, stream_, s.rope, prefill_phase);
      if (!prepared) {
        UnpackQGate(s_.qg, l.attn_qkv.rows, s_.q, s_.attn_gate, s_.k, s_.v,
                    n_tokens, c.num_heads, c.head_dim, kv_row, stream_);
      }
    }
  } else {
    Q8Input xq;
    if (!projections_ready &&
        (!Quantize(x, n_tokens, c.hidden_size, &xq, error_msg) ||
         !Dense(l.attn_q, xq, s_.qg, error_msg) ||
         !Dense(l.attn_k, xq, s_.k, error_msg) ||
         !Dense(l.attn_v, xq, s_.v, error_msg))) {
      return false;
    }
    if (ll != nullptr && !projections_ready) {
      const std::uint32_t q_rows = 2 * c.AttentionQDim();
      if ((!ll->q.a.empty() &&
           !LoraAdd(ll->q, x, s_.qg, n_tokens, q_rows, error_msg)) ||
          (!ll->k.a.empty() &&
           !LoraAdd(ll->k, x, s_.k, n_tokens, kv_row, error_msg)) ||
          (!ll->v.a.empty() &&
           !LoraAdd(ll->v, x, s_.v, n_tokens, kv_row, error_msg))) {
        return false;
      }
    }
    UnpackQGate(s_.qg, 2 * c.AttentionQDim(), s_.q, s_.attn_gate, nullptr,
                nullptr, n_tokens, c.num_heads, c.head_dim, 0, stream_);
  }
  if (!prepared) {
    RmsNormRows(s_.q, l.attn_q_norm.f32(), s_.q, n_tokens * c.num_heads,
                c.head_dim, 1, c.rms_eps, stream_);
    RmsNormRows(s_.k, l.attn_k_norm.f32(), s_.k, n_tokens * c.num_kv_heads,
                c.head_dim, 1, c.rms_eps, stream_);
    Rope(s_.q, n_tokens, c.num_heads, c.head_dim, c.rotary_dim, pos,
         c.rope_theta, stream_, s.rope);
    Rope(s_.k, n_tokens, c.num_kv_heads, c.head_dim, c.rotary_dim, pos,
         c.rope_theta, stream_, s.rope);
    StoreKv(s_.k, s.k_cache, n_tokens, kv_row, pos, stream_);
    StoreKv(s_.v, s.v_cache, n_tokens, kv_row, pos, stream_);
  }

  // Raw keys survive only until pooling. The ring holds the initial
  // pre-budget backlog and a batch, independently for trunk and predictor.
  if (s.index_k != nullptr) {
    if (!Dense(l.indexer_k, x, s_.ik, n_tokens, error_msg)) {
      return false;
    }
    StoreRows(s_.ik, s.index_k, n_tokens, c.indexer_head_dim, pos,
              index_capacity, stream_);
  }
  const std::uint32_t* mask = nullptr;
  if (sparse) {
    if (!Dense(l.indexer_q, x, s_.iq, n_tokens, error_msg)) {
      return false;
    }
    RmsNormRows(s_.iq, l.indexer_q_norm.f32(), s_.iq,
                n_tokens * c.indexer_heads, c.indexer_head_dim, 1, c.rms_eps,
                stream_);
    Rope(s_.iq, n_tokens, c.indexer_heads, c.indexer_head_dim, c.rotary_dim,
         pos, c.rope_theta, stream_, s.rope);
    // Each pass pools its own block keys from its own raw-key ring.
    PoolIndexerBlocks(s.index_k, l.indexer_k_norm.f32(), s.block_k, first_block,
                      pos, n_tokens, pool_grid, c.compress_ratio,
                      c.indexer_head_dim, c.rotary_dim, c.rope_theta, c.rms_eps,
                      index_capacity, stream_, s.rope);
    // Align score rows to full cache lines. The selector still considers
    // only complete causal blocks, so padding cannot change the ranking.
    // Wide prefill is never captured: compact score rows to the populated
    // context. Graphs retain the maximum stride for replay at later positions.
    const auto score_context =
        n_tokens > kVecBatch ? start_pos + n_tokens : max_context;
    const std::uint32_t blocks =
        (score_context + c.compress_ratio - 1) / c.compress_ratio;
    const std::uint32_t max_blocks = (blocks + 31) / 32 * 32;
    // Query rows are independent; align wide chunks to 128 so every full
    // chunk holds whole 32-row WMMA scorer tiles.
    auto select_chunk = static_cast<std::uint32_t>(
        std::min(std::size_t{512}, select_score_floats_ / max_blocks));
    if (select_chunk >= 128)
      select_chunk = (select_chunk / 128) * 128;
    // Catch-up consumes only the final attention tile. Cover its masks even
    // when the dense/sparse boundary shifts the four-query sparse groups.
    const auto first_query = last_only && n_tokens > 16 ? n_tokens - 16 : 0U;
    for (std::uint32_t t0 = first_query; t0 < n_tokens; t0 += select_chunk) {
      const std::uint32_t n = std::min(select_chunk, n_tokens - t0);
      // Batches wider than kVecBatch are never captured, so the host
      // position bounds the scored range (a replayed graph must cover
      // max_blocks).
      const std::uint32_t live =
          n_tokens > kVecBatch ? (start_pos + t0 + n) / c.compress_ratio : 0;
      SelectBlocks(s_.iq + static_cast<std::size_t>(t0) * c.indexer_heads *
                               c.indexer_head_dim,
                   s.block_k,
                   s_.mask + static_cast<std::size_t>(t0) * mask_words_,
                   s_.scores, n, pos, t0, c.indexer_heads, c.indexer_head_dim,
                   c.compress_ratio, c.indexer_top_k / c.compress_ratio,
                   mask_words_, max_blocks, stream_, live);
    }
    mask = s_.mask;
  }
  // Wide batches run the fused WMMA kernel (never inside a graph: the kv
  // extent is a host value), output gate included, skipping the key tiles
  // no query of a block selected; the per-token kernel covers the rest.
  if (last_only &&
      !Check(hipMemsetAsync(s_.ctx, 0,
                            static_cast<std::size_t>(n_tokens) *
                                c.AttentionQDim() * sizeof(float),
                            stream_),
             "partial attention output initialization", error_msg)) {
    return false;
  }
  // Queries before the token budget always take the dense tiles, also in a
  // batch that crosses it, so each position's key sweep (and its rounding)
  // does not depend on where the prefill chunks fall. The sparse part goes
  // first: it is the launch that can be refused.
  const auto attend = [&](std::uint32_t first, std::uint32_t rows, bool last) {
    const std::uint32_t pos = start_pos + first;
    const std::uint32_t dense_rows =
        mask != nullptr && !last && pos < c.indexer_top_k
            ? std::min(rows, c.indexer_top_k - pos)
            : 0;
    const auto at = [&](std::uint32_t row) {
      return std::size_t{first + row} * c.AttentionQDim();
    };
    return (dense_rows == rows ||
            WmmaCausalAttention(
                s_.q + at(dense_rows), s_.attn_gate + at(dense_rows), s.k_cache,
                s.v_cache,
                mask ? mask + std::size_t{first + dense_rows} * mask_words_
                     : nullptr,
                mask_words_, s_.ctx + at(dense_rows), rows - dense_rows,
                pos + dense_rows, c.num_heads, c.num_kv_heads, c.head_dim,
                c.compress_ratio, stream_, last)) &&
           (dense_rows == 0 ||
            WmmaCausalAttention(s_.q + at(0), s_.attn_gate + at(0), s.k_cache,
                                s.v_cache, nullptr, mask_words_, s_.ctx + at(0),
                                dense_rows, pos, c.num_heads, c.num_kv_heads,
                                c.head_dim, c.compress_ratio, stream_, false));
  };
  MarkPhase(Timeline::kPhAttnProj, n_tokens);
  const bool has_o = ll != nullptr && !ll->o.a.empty();
  if (MatrixRows(n_tokens) && attend(0, n_tokens, last_only)) {
    MarkPhase(Timeline::kPhAttnCore, n_tokens);
    if (!project_output) {
      return true;
    }
    if (!Dense(l.attn_out, s_.ctx, out, n_tokens, error_msg)) {
      return false;
    }
    return !has_o ||
           LoraAdd(ll->o, s_.ctx, out, n_tokens, c.hidden_size, error_msg);
  }
  // Narrow batches split each row's key tiles over kAttnSplits blocks so a
  // decode step at depth fills the device.
  const bool split = !MatrixRows(n_tokens);
  rocm::Attention(s_.q, s.k_cache, s.v_cache, mask, mask_words_, s_.ctx,
                  split ? s_.attn_partials : nullptr, kAttnSplits, n_tokens,
                  pos, c.num_heads, c.num_kv_heads, c.head_dim,
                  c.compress_ratio, stream_, split ? s_.attn_lists : nullptr,
                  split ? s_.attn_counts : nullptr,
                  c.compress_ratio > 0 ? c.indexer_top_k / c.compress_ratio : 0,
                  c.indexer_top_k);
  const std::uint32_t q_dim = c.AttentionQDim();
  const std::size_t ctx_count = static_cast<std::size_t>(n_tokens) * q_dim;
  // A decode batch's output projection reads the gate's Q8_1 rows. A looped
  // layer keeps the F32 route: its output LoRA reads the gated F32 context.
  if (project_output && split && !has_o && ll == nullptr &&
      l.attn_out.type == GgmlType::kQ8_0 && l.attn_out.cols == q_dim &&
      UnpaddedQ8(q_dim) &&
      SigmoidMulQ8_1(s_.ctx, s_.attn_gate, ctx_count, s_.ctx_q8_1, stream_)) {
    return Dense(l.attn_out, Q8Input{s_.ctx, s_.ctx_q8_1, n_tokens, q_dim}, out,
                 error_msg);
  }
  SigmoidMul(s_.ctx, s_.attn_gate, ctx_count, stream_);
  if (!project_output) {
    return true;
  }
  if (!Dense(l.attn_out, s_.ctx, out, n_tokens, error_msg)) {
    return false;
  }
  return !has_o ||
         LoraAdd(ll->o, s_.ctx, out, n_tokens, c.hidden_size, error_msg);
}

bool Executor::Moe(const DeviceLayer& l, const float* x, float* out,
                   std::uint32_t n_tokens, std::string* error_msg,
                   bool last_only
#ifdef GUFO_NPU
                   ,
                   bool npu_prefill, int layer
#endif
) const {
  const Config& c = config();
  const std::uint32_t used = c.num_experts_used;
  // Router logits and the shared-expert gate come out of one GEMM.
  const bool fused_router =
      !MatrixRows(n_tokens) && n_tokens <= 8 &&
      (loop_layer_ == nullptr || loop_layer_->router.a.empty()) &&
      (l.router.type == GgmlType::kF32 || l.router.type == GgmlType::kF16 ||
       l.router.type == GgmlType::kBF16) &&
      RouterFused(l.router.data, SmallType(l.router.type), x, s_.router,
                  n_tokens, l.router.rows, l.router.cols, s_.ids, s_.weights,
                  c.num_experts, used, router_fused_state_, stream_);
  if (!fused_router) {
    if (!Dense(l.router, x, s_.router, n_tokens, error_msg)) {
      return false;
    }
    if (loop_layer_ != nullptr && !loop_layer_->router.a.empty() &&
        !LoraAdd(loop_layer_->router, x, s_.router, n_tokens, c.num_experts + 1,
                 error_msg)) {
      return false;
    }
    RouterTopK(s_.router, c.num_experts + 1, s_.ids, s_.weights, n_tokens,
               c.num_experts, used, stream_);
  }
  MarkPhase(Timeline::kPhMoeRouter, n_tokens);
  if (ExpertMatrixRows(n_tokens)) {
    ExpertCounts(s_.ids, s_.expert_counts, n_tokens, c.num_experts, used,
                 stream_);
    if (Tune().tail_skip) {
      // The skip moves ids, so the counts every later stage reads (the tile
      // map, the compaction, the epilogue weights) are taken again after it.
      // shortcut: MoeBatch's own router keeps every expert; add the skip there
      // if batched serving wants it.
      MoeSkipTail(s_.ids, s_.weights, s_.expert_counts, n_tokens, c.num_experts,
                  used, stream_);
      ExpertCounts(s_.ids, s_.expert_counts, n_tokens, c.num_experts, used,
                   stream_);
    }
    counts_tokens_ = n_tokens;
    if (!Check(hipMemcpyAsync(counts_host_, s_.expert_counts,
                              c.num_experts * sizeof(std::uint32_t),
                              hipMemcpyDeviceToHost, stream_),
               "expert counts download", error_msg) ||
        !Check(hipEventRecord(counts_ready_, stream_), "expert counts event",
               error_msg)) {
      return false;
    }
  }
  // The shared expert (gated by the last router row) does not depend on
  // routing. Queue its GEMMs after the count download, then prepare the
  // routed dispatch on the CPU without waiting for these GEMMs to finish.
  shexp_half_ready_ = false;
#ifdef GUFO_NPU
  const auto prefill = model_->npu_prefill();
  std::unique_ptr<npu::HipLinearZTransfer> transfer;
  std::unique_ptr<npu::ProjectionWork> work;
  if (prefill && prefill->lane_ready() && loop_layer_ == nullptr &&
      npu::ProjectionQualified(n_tokens, options_.max_batch, npu_prefill, false,
                               false, last_only, l.npu_shared.get())) {
    try {
      PrepareHalfInput(x, n_tokens, c.hidden_size);
      transfer = std::make_unique<npu::HipLinearZTransfer>(
          prefill, static_cast<const std::uint16_t*>(s_.x_half), s_.shexp_up,
          n_tokens, stream_, l.npu_shared->rows, 0, s_.shexp_gate);
      work = npu::BeginProjection(
          l.npu_shared, *transfer, layer,
          [prefill](auto a, auto b, auto info) {
            return prefill->session().Dispatch(a, b, info);
          },
          [prefill](auto error) { prefill->Reject(std::move(error)); },
          [prefill](auto a, const auto& b, const auto& consume) {
            return prefill->session().DispatchBatch(a, b, consume);
          });
    } catch (const std::exception& e) {
      prefill->Reject(e.what());
      work.reset();
      transfer.reset();
    }
  }
#endif  // GUFO_NPU
  // The side stream runs the shared expert beside the routed experts. Any
  // gain depends on the workload: both paths read weights and can contend
  // for DRAM. The shared expert writes its own scratch and may quantize x
  // into s_.x_q8t, so no main-stream work may use s_.x_q8t before JoinSide.
  // Only the Q8_0 shared expert overlaps: its kernels take stream_, while
  // the BF16, F16 and F32 routes go through BLAS handles bound to the main
  // stream. A decode pass replays from a captured graph, so the fork and
  // join below must stay inside the capture region: side_stream_ joins the
  // capture through side_start_, and the main stream joins back through
  // side_done_.
  // At n_tokens <= kVecBatch the shared expert is latency-bound, and forking
  // it costs more than the overlap saves on some runtimes (measured -18%
  // decode on Windows/TheRock 10.0), so Create measured whether it pays.
  bool overlap = (ExpertMatrixRows(n_tokens) ||
                  (decode_overlap_ && n_tokens <= kVecBatch)) &&
                 !last_only && l.shexp_gate.type == GgmlType::kQ8_0 &&
                 l.shexp_up.type == GgmlType::kQ8_0 &&
                 l.shexp_down.type == GgmlType::kQ8_0;
#ifdef GUFO_NPU
  // The NPU shared-expert path overlaps through finish_shared instead.
  overlap = overlap && !work;
#endif
  const hipStream_t main = stream_;
  if (overlap) {
    if (!Check(hipEventRecord(side_start_, main), "side stream fork",
               error_msg) ||
        !Check(hipStreamWaitEvent(side_stream_, side_start_, 0),
               "side stream wait", error_msg)) {
      return false;
    }
    // Waiting on an event recorded inside the capture is what makes the side
    // stream part of it. This checks the fork, not the replayed arithmetic.
    if (capturing_) {
      hipStreamCaptureStatus side_status = hipStreamCaptureStatusNone;
      if (!Check(hipStreamIsCapturing(side_stream_, &side_status),
                 "side stream capture query", error_msg) ||
          side_status != hipStreamCaptureStatusActive) {
        AssignError(error_msg,
                    "shared-expert overlap did not join the graph capture");
        return false;
      }
    }
  }
  // Restore the launch stream and publish any queued side work even when a
  // shared-expert launch throws. The join guard runs after this scope unwinds.
  struct JoinGuard {
    const Executor* executor;
    ~JoinGuard() { (void)executor->JoinSide(nullptr); }
  } join_guard{this};
  struct SharedScope {
    const Executor* executor;
    hipStream_t main;
    bool overlap;
    bool finished{false};
    bool Finish() noexcept {
      executor->stream_ = main;
      if (finished)
        return true;
      finished = true;
      if (!overlap)
        return true;
      const auto status =
          hipEventRecord(executor->side_done_, executor->side_stream_);
      if (status == hipSuccess) {
        executor->side_pending_ = true;
      } else if (!executor->capturing_) {
        // Capture cleanup discards recorded work; only eager work needs a
        // host wait when no completion event could be recorded.
        (void)hipStreamSynchronize(executor->side_stream_);
      }
      return status == hipSuccess;
    }
    ~SharedScope() { (void)Finish(); }
  } shared_scope{this, main, overlap};
  if (overlap)
    stream_ = side_stream_;
#ifdef GUFO_NPU
  if (!work) {
#endif
    if (loop_layer_ == nullptr) {
      if (!GatedDense(l.shexp_up, l.shexp_gate, x, s_.shexp_up, n_tokens,
                      &l.shexp_down, error_msg)) {
        return false;
      }
      if (shexp_half_ready_) {
        shexp_half_ready_ = false;
        if (!DenseF16Gemm(l.shexp_down.data, s_.shexp_half, s_.shexp_out,
                          n_tokens, l.shexp_down.rows, l.shexp_down.cols,
                          stream_)) {
          AssignError(error_msg, "shared expert F16 GEMM failed");
          return false;
        }
      } else if (!Dense(l.shexp_down, s_.shexp_up, s_.shexp_out, n_tokens,
                        error_msg)) {
        return false;
      }
    } else {
      // Loop adapter: separate projections so each shared-expert term can
      // take its low-rank add, then SwiGLU and down stay F32 (reference
      // Moe). shexp_up holds the gate projection, shexp_gate the up one.
      const DeviceLoopLayer& loop_l = *loop_layer_;
      if (!Dense(l.shexp_gate, x, s_.shexp_up, n_tokens, error_msg) ||
          !Dense(l.shexp_up, x, s_.shexp_gate, n_tokens, error_msg)) {
        return false;
      }
      if ((!loop_l.shexp_gate.a.empty() &&
           !LoraAdd(loop_l.shexp_gate, x, s_.shexp_up, n_tokens,
                    c.shared_expert_ff, error_msg)) ||
          (!loop_l.shexp_up.a.empty() &&
           !LoraAdd(loop_l.shexp_up, x, s_.shexp_gate, n_tokens,
                    c.shared_expert_ff, error_msg))) {
        return false;
      }
      Swiglu(s_.shexp_up, s_.shexp_gate,
             static_cast<std::size_t>(n_tokens) * c.shared_expert_ff, stream_);
      if (!Dense(l.shexp_down, s_.shexp_up, s_.shexp_out, n_tokens,
                 error_msg)) {
        return false;
      }
      if (!loop_l.shexp_down.a.empty() &&
          !LoraAdd(loop_l.shexp_down, s_.shexp_up, s_.shexp_out, n_tokens,
                   c.hidden_size, error_msg)) {
        return false;
      }
    }
#ifdef GUFO_NPU
  }
  const std::function<bool()> finish_shared = work ? std::function<bool()>([&] {
    const auto result =
        npu::FinishProjection(*work, *transfer, 2 * l.npu_shared->rows);
    if (!result.valid) {
      prefill->Reject(result.error);
      AssignError(error_msg, result.error);
      return false;
    }
    // Gate is decoded to shexp_up (the existing gated output scratch), up
    // to shexp_gate. The first consumer is SwiGLU, before the down projection.
    SwigluHalf(s_.shexp_up, s_.shexp_gate, s_.shexp_half,
               std::size_t{n_tokens} * l.npu_shared->rows, stream_);
    if (!DenseF16Gemm(l.shexp_down.data, s_.shexp_half, s_.shexp_out, n_tokens,
                      l.shexp_down.rows, l.shexp_down.cols, stream_)) {
      prefill->Reject("NPU shared down refused");
      AssignError(error_msg, "NPU shared down refused");
      return false;
    }
    return true;
  })
                                                   : std::function<bool()>{};
#endif
  if (!shared_scope.Finish()) {
    AssignError(error_msg, "side stream join event");
    return false;
  }
  MarkPhase(Timeline::kPhMoeShared, n_tokens);
  if (last_only && l.ffn_gate_exps.type == GgmlType::kQ8_0 &&
      l.ffn_up_exps.type == GgmlType::kQ8_0 &&
      l.ffn_down_exps.type == GgmlType::kQ8_0) {
    // Catch-up retains only the final predictor residual. Keep the router
    // and shared-expert shapes, then run its routed experts with the same
    // tiled quantization and accumulation as the complete prompt batch.
    const auto base = s_;
    UseScratch(RowScratch(base, n_tokens - 1));
    PrefillPhase phase(true);
    try {
      const std::size_t offset =
          static_cast<std::size_t>(n_tokens - 1) * c.hidden_size;
      const bool ok = MoeExperts(l, x + offset, out + offset, 1, error_msg);
      UseScratch(base);
      return ok;
    } catch (...) {
      UseScratch(base);
      throw;
    }
  }
  return MoeExperts(l, x, out, n_tokens, error_msg
#ifdef GUFO_NPU
                    ,
                    finish_shared
#endif
  );
}

bool Executor::WmmaExperts(const DeviceLayer& l, std::uint32_t n_tokens) const {
  const Config& c = config();
  return ExpertMatrixRows(n_tokens) &&
         (l.ffn_gate_exps.type == GgmlType::kQ4_K ||
          l.ffn_gate_exps.type == GgmlType::kQ5_K) &&
         l.ffn_up_exps.type == l.ffn_gate_exps.type &&
         (l.ffn_down_exps.type == GgmlType::kQ5_1 ||
          l.ffn_down_exps.type == GgmlType::kQ8_0 ||
          l.ffn_down_exps.type == GgmlType::kQ5_K ||
          l.ffn_down_exps.type == GgmlType::kQ6_K) &&
         c.hidden_size % 256 == 0 && c.expert_ff % 64 == 0 &&
         (l.ffn_down_exps.type != GgmlType::kQ6_K || c.expert_ff % 256 == 0);
}

bool Executor::MoeExperts(const DeviceLayer& l, const float* x, float* out,
                          std::uint32_t n_tokens, std::string* error_msg
#ifdef GUFO_NPU
                          ,
                          const std::function<bool()>& finish_shared
#endif
) const {
  const Config& c = config();
  const std::uint32_t used = c.num_experts_used;
  const std::uint32_t slots = n_tokens * used;
  expert_stride_ = c.hidden_size;
  if (!RouteHints(n_tokens, error_msg)) {
    return false;
  }
  // Tiled batches take the WMMA route: assignments compacted by expert
  // into 16-row padded buckets, token rows narrowed to F16 once, then the
  // F16 matrix-core GEMM per (expert, row tile).
  const bool wmma_experts = WmmaExperts(l, n_tokens);
#ifdef GUFO_NPU
  // The shared-expert NPU wait lands here, after the routed dispatch is
  // prepared on the CPU, so the two overlap instead of serialising.
  if (finish_shared && !finish_shared())
    return false;
#endif
  if (wmma_experts) {
    RoutedCompact(s_.ids, s_.expert_counts, s_.routed_bounds, s_.routed_cursors,
                  s_.rows_token, s_.rows_slot, n_tokens, used, c.num_experts,
                  stream_);
    // The GEMMs read F16 token rows: the router's F16 GEMM (or the mix)
    // usually left them in s_.x_half already.
    if (!(half_src_ == x && half_rows_ == n_tokens &&
          half_cols_ == c.hidden_size && !half_bf16_)) {
      NarrowActivations(x, s_.x_half, false,
                        static_cast<std::size_t>(n_tokens) * c.hidden_size,
                        stream_);
      half_src_ = x;
      half_rows_ = n_tokens;
      half_cols_ = c.hidden_size;
      half_bf16_ = false;
    }
    const auto* x_half = static_cast<const __half*>(s_.x_half);
    // Prefill pairs the gate/up projections and applies SwiGLU without
    // materializing the gate; decode-time batches keep separate projections.
    auto* up_half = reinterpret_cast<__half*>(s_.up_e);
    const WeightType gate_type = l.ffn_gate_exps.type == GgmlType::kQ5_K
                                     ? WeightType::kQ5_K
                                     : WeightType::kQ4_K;
    const bool gated_ok =
        routed_64_tiles_ != 0
            ? RoutedGatedF16Gemm(
                  l.ffn_gate_exps.data, l.ffn_up_exps.data, gate_type, x_half,
                  s_.routed_tiles + routed_pair_offset_, routed_pair_tiles_,
                  routed_pair_rows_, s_.routed_bounds, s_.rows_token,
                  s_.rows_slot, up_half, c.expert_ff, c.hidden_size, stream_)
            : (RoutedF16Gemm(l.ffn_gate_exps.data, gate_type, x_half,
                             s_.routed_tiles, routed_n_tiles_,
                             routed_tile_rows_, s_.routed_bounds, s_.rows_token,
                             s_.rows_slot, nullptr, s_.gate_e, nullptr,
                             c.expert_ff, c.hidden_size, stream_) &&
               RoutedF16Gemm(l.ffn_up_exps.data, gate_type, x_half,
                             s_.routed_tiles, routed_n_tiles_,
                             routed_tile_rows_, s_.routed_bounds, s_.rows_token,
                             s_.rows_slot, s_.gate_e, nullptr, up_half,
                             c.expert_ff, c.hidden_size, stream_));
    if (!gated_ok) {
      AssignError(error_msg, "routed F16 gate/up GEMM failed");
      return false;
    }
    const WeightType down_type =
        l.ffn_down_exps.type == GgmlType::kQ8_0   ? WeightType::kQ8_0
        : l.ffn_down_exps.type == GgmlType::kQ6_K ? WeightType::kQ6_K
        : l.ffn_down_exps.type == GgmlType::kQ5_K ? WeightType::kQ5_K
                                                  : WeightType::kQ5_1;
    // Prefill takes the 64-token down tiles: they decode each expert's
    // weights over more rows, also where narrower tiles would be fewer.
    const bool wide_down = routed_64_tiles_ != 0;
    expert_stride_ =
        wide_down ? PaddedExpertStride(c.hidden_size) : c.hidden_size;
    // The down projection's rows are F16 too: the epilogue reads half the
    // bytes of the largest routed intermediate.
    if (!RoutedF16Gemm(l.ffn_down_exps.data, down_type, up_half,
                       s_.routed_tiles + (wide_down ? routed_n_tiles_ : 0),
                       wide_down ? routed_64_tiles_ : routed_n_tiles_,
                       wide_down ? 64 : routed_tile_rows_, s_.routed_bounds,
                       s_.rows_slot, s_.rows_slot, nullptr, nullptr,
                       reinterpret_cast<__half*>(s_.down_e), c.hidden_size,
                       c.expert_ff, stream_, expert_stride_)) {
      AssignError(error_msg, "routed F16 down GEMM failed");
      return false;
    }
  } else {
    if (!GatedExperts(l.ffn_gate_exps, l.ffn_up_exps, x, s_.ids, s_.gate_e,
                      n_tokens, used, error_msg)) {
      return false;
    }
    // The down projection sees one (token, slot) row per expert id.
    if (!Experts(l.ffn_down_exps, s_.gate_e, s_.ids, s_.down_e, slots, 1,
                 n_tokens, error_msg)) {
      return false;
    }
  }
  // The epilogue (here or deferred into Combine by moe_pending_) reads the
  // shared expert's output, which may still be queued on the side stream.
  if (!JoinSide(error_msg)) {
    return false;
  }
  if (wmma_experts) {
    // The combine that follows folds this epilogue into its own pass when
    // it takes the F16 route (Combine); otherwise it runs here.
    moe_pending_ = out == s_.block_out;
    if (!moe_pending_) {
      MoeEpilogueVec4F16(reinterpret_cast<const __half*>(s_.down_e), s_.weights,
                         s_.shexp_out, s_.router + c.num_experts,
                         c.num_experts + 1, out, n_tokens, used, c.hidden_size,
                         stream_, expert_stride_);
    }
  } else if (MatrixRows(n_tokens)) {
    MoeEpilogueVec4(s_.down_e, s_.weights, s_.shexp_out,
                    s_.router + c.num_experts, c.num_experts + 1, out, n_tokens,
                    used, c.hidden_size, stream_);
  } else {
    MoeEpilogue(s_.down_e, s_.weights, s_.shexp_out, s_.router + c.num_experts,
                c.num_experts + 1, out, n_tokens, used, c.hidden_size, stream_);
  }
  return true;
}

bool Executor::KeepHiddenRow(Session& session, std::uint32_t row,
                             std::string* error_msg) const {
  if (!session.mtp_enabled_ || session.owner_ != this ||
      row >= std::max(options_.max_speculative, max_copy_rows())) {
    AssignError(error_msg, "invalid kept trunk hidden row");
    return false;
  }
  if (row == 0)
    return true;
  const auto dim = std::size_t{config().HcDim()};
  return Check(
      hipMemcpyAsync(session.mtp_.target_hidden,
                     session.mtp_.target_hidden + row * dim,
                     dim * sizeof(float), hipMemcpyDeviceToDevice, stream_),
      "kept hidden row", error_msg);
}

bool Executor::CopyTrunkHidden(const Session& session, std::span<float> hidden,
                               std::string* error_msg) const {
  if (!session.mtp_enabled_ || session.owner_ != this ||
      session.position_ == 0 || hidden.empty() ||
      hidden.size() % config().HcDim() != 0 ||
      hidden.size() / config().HcDim() >
          std::min(session.position_, options_.max_speculative)) {
    AssignError(error_msg, "invalid trunk hidden diagnostic input");
    return false;
  }
  return Check(hipMemcpyAsync(hidden.data(), session.mtp_.target_hidden,
                              hidden.size_bytes(), hipMemcpyDeviceToHost,
                              stream_),
               "trunk hidden download", error_msg) &&
         Check(hipStreamSynchronize(stream_), "trunk hidden", error_msg);
}

bool Executor::MtpHead(const DeviceMixer& head, const float* res, bool token,
                       bool candidates, const Session* draft,
                       std::string* error_msg) const {
  // A fixed draft vocabulary (Options::draft_vocab) scores its subset rows;
  // selected rows map back to token ids before the host reads them. A
  // request-scoped table (draft != nullptr) scores its own rows instead.
  const bool subset = draft == nullptr && draft_ids_ != nullptr;
  const DeviceTensor& output = subset ? draft_head_ : model_->output();
  const std::uint32_t prefix =
      draft != nullptr ? model_->draft_output().rows : output.rows;
  const std::uint32_t rows =
      draft != nullptr ? prefix + kMtpDraftExtraRows : output.rows;
  // The draft positions score their head through its 2-bit proxy and rescore
  // the rows it ranks best; a request table (draft != nullptr) keeps its own
  // two-part head.
  const bool screen = draft == nullptr && !draft_proxy_.empty();
  if (!HcMix(head, res, false, s_.mixed, nullptr, 1, error_msg) ||
      !(draft != nullptr
            ? DraftLogits(*draft, s_.mixed, s_.logits, error_msg)
            : (screen ? ScreenHead(output, s_.mixed, rows, error_msg)
                      : Dense(output, s_.mixed, s_.logits, 1, error_msg)))) {
    return false;
  }
  const auto count = std::min<std::uint32_t>(rows, kMtpCandidates);
  if (candidates) {
    MtpTopCandidates(s_.logits, s_.mtp_ids, s_.mtp_scratch_ids, s_.mtp_scores,
                     rows, stream_);
    if (draft != nullptr) {
      RemapDraftIds(s_.mtp_ids, count, prefix, draft->mtp_.draft_ids,
                    kMtpDraftExtraRows, stream_);
    } else if (subset) {
      RemapIds(s_.mtp_ids, count, draft_ids_, stream_);
    }
  }
  if (token) {
    Argmax(s_.logits, s_.mtp_argmax, s_.mtp_token, 1, rows, stream_);
    ArgmaxConfidence(s_.logits, s_.mtp_token, rows, stream_);
    if (draft != nullptr) {
      RemapDraftIds(reinterpret_cast<std::uint32_t*>(s_.mtp_token), 1, prefix,
                    draft->mtp_.draft_ids, kMtpDraftExtraRows, stream_);
    } else if (subset) {
      RemapIds(reinterpret_cast<std::uint32_t*>(s_.mtp_token), 1, draft_ids_,
               stream_);
    }
    if (!CopyPinned(s_.mtp_token, mtp_token_host_, 2 * sizeof(std::int32_t),
                    hipMemcpyDeviceToHost, stream_, "draft token download",
                    error_msg)) {
      return false;
    }
  }
  if (candidates) {
    static_assert(offsetof(MtpCandidateLogits, logits) ==
                  kMtpCandidates * sizeof(std::uint32_t));
    const auto bytes =
        offsetof(MtpCandidateLogits, logits) + count * sizeof(float);
    if (!CopyPinned(s_.mtp_ids, mtp_candidates_host_, bytes,
                    hipMemcpyDeviceToHost, stream_, "draft candidates download",
                    error_msg)) {
      return false;
    }
  }
  return true;
}

bool Executor::Run(Session& session, std::uint64_t key, bool graph,
                   const std::function<bool()>& body, std::string* error_msg,
                   bool synchronize, bool bump) const {
  // Every pass (and so every capture) ends with its weight prefetches joined.
  const auto pass = body;
  const auto run_body = [&] {
    struct Join {
      const Executor* executor;
      ~Join() { executor->JoinPrefetch(); }
    } join{this};
    if (!pass()) {
      return false;
    }
    if (bump) {
      BumpDone(done_flag_, stream_);
    }
    return true;
  };
  // A batch shape runs eagerly once before it is captured: the first pass
  // grows the GEMM tier's arena, which capture forbids.
  if (graph && session.warmed_.contains(key)) {
    hipGraphExec_t exec = nullptr;
    if (const auto it = session.graphs_.find(key);
        it != session.graphs_.end()) {
      exec = it->second;
    } else {
      hipGraph_t captured = nullptr;
      // Frozen peer sessions can copy snapshots on independent nonblocking
      // streams while the scheduler records this session's decode graph.
      if (!Check(
              hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal),
              "graph capture", error_msg)) {
        return false;
      }
      capturing_ = true;
      const bool ok = run_body();
      const bool ended = Check(hipStreamEndCapture(stream_, &captured),
                               "graph capture end", error_msg);
      capturing_ = false;
      if (!ended || !ok) {
        if (captured != nullptr) {
          (void)hipGraphDestroy(captured);
        }
        return false;
      }
      if (Tl().Enabled()) {
        std::size_t nodes = 0;
        (void)hipGraphGetNodes(captured, nullptr, &nodes);
        std::fprintf(stderr, "qwen38_flash_next: graph %016llx: %zu nodes\n",
                     static_cast<unsigned long long>(key), nodes);
      }
      const bool instantiated =
          Check(hipGraphInstantiate(&exec, captured, nullptr, nullptr, 0),
                "graph instantiate", error_msg);
      (void)hipGraphDestroy(captured);
      if (!instantiated) {
        return false;
      }
      session.graphs_.emplace(key, exec);
    }
    if (!Check(hipGraphLaunch(exec, stream_), "graph launch", error_msg)) {
      return false;
    }
  } else {
    if (!run_body()) {
      return false;
    }
    session.warmed_.insert(key);
    // WaitFlag may run later passes (and their graph captures) on the other
    // stream; grow its arena now, outside capture.
    qfn_mmq_equalize_stream_pools(
        0, stream_, stream_ == primary_stream_ ? alt_stream_ : primary_stream_);
  }
  return !synchronize ||
         Check(hipStreamSynchronize(stream_), "forward", error_msg);
}

void Executor::MaterializeGdn(const Session& session) const {
  if (session.gdn_chain_rows_ == 0) {
    return;
  }
  const Config& c = config();
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    if (!c.IsLinearLayer(il)) {
      continue;
    }
    const auto& l = session.linear_[il];
    GdnChainReplay(l.state, l.chain, session.gdn_chain_rows_, c.ssm_num_k_heads,
                   c.ssm_num_v_heads, stream_);
  }
  session.gdn_chain_rows_ = 0;
}

bool Executor::Forward(Session& session, std::span<const std::int32_t> tokens,
                       std::uint32_t n_logits, float* logits, ForwardMode mode,
                       std::string* error_msg, bool verify_candidates,
                       std::span<const std::int32_t> next) const {
  verify_candidates_ready_ = 0;
  // Only decode-sized passes may run on the alternate stream.
  if ((mode == ForwardMode::kPrefill || tokens.size() > kVecBatch) &&
      !UsePrimaryStream(error_msg)) {
    return false;
  }
  // Only this call's PLE layer, or its first layer hook, may start the
  // prefetch of `next`.
  struct NextHint {
    std::span<const std::int32_t>& hint;
    bool& deferred;
    ~NextHint() {
      hint = {};
      deferred = false;
    }
  } next_hint{prefetch_next_, prefetch_deferred_};
  if (mode == ForwardMode::kPrefill) {
    prefetch_next_ = next;
  }
#ifdef GUFO_NPU
  // Resets the per-chunk dispatch bookkeeping: the sticky invalid word is
  // cleared by the first transfer of each chunk, not once per process.
  if (mode == ForwardMode::kPrefill && model_->npu_prefill())
    model_->npu_prefill()->BeginChunk(static_cast<unsigned>(tokens.size()));
#endif
  const bool speculative =
      mode == ForwardMode::kVerify || mode == ForwardMode::kVerifyShared;
  PrefillPhase phase(mode == ForwardMode::kPrefill);
  selected_logits_ = nullptr;
  wide_rows_ = 0;
  DropReadyQ8();
  const Config& c = config();
  const auto n = static_cast<std::uint32_t>(tokens.size());
  if (n == 0 || n > options_.max_batch ||
      (speculative && n > options_.max_speculative)) {
    AssignError(error_msg, "token batch is empty or exceeds the batch limit");
    return false;
  }
  if (n_logits > n || n_logits > options_.max_logit_rows) {
    AssignError(error_msg, "requested logit rows exceed the batch or limit");
    return false;
  }
  if (session.owner_ != this || session.position_ + n > session.max_context_) {
    AssignError(error_msg, "session context is full");
    return false;
  }
  for (auto t : tokens) {
    if (t < 0 || static_cast<std::uint32_t>(t) >= c.vocab_size) {
      AssignError(error_msg, "token out of range");
      return false;
    }
  }
  const std::uint32_t start_pos = session.position_;
  if (!session.CheckCancellation(error_msg))
    return false;
  if (session.mtp_enabled_ && prefill_phase &&
      session.mtp_.position != start_pos) {
    AssignError(error_msg,
                "MTP must consume the preceding frontier before prefill");
    return false;
  }
  if (speculative && !EnsureRollback(session, n - 1, error_msg))
    return false;
  // Failed eager/captured work can still be reading pinned inputs, and the
  // n-gram reader can still be writing pinned rows. Drain both before another
  // request reuses those buffers, and drop the pass's deferred residual, MoE
  // and Q8 state so the next pass does not consume it. Successful forwards
  // already synchronize below and need no additional wait.
  struct PinnedInputGuard {
    const Executor* executor;
    hipStream_t stream;
    bool completed{false};
    ~PinnedInputGuard() {
      if (!completed) {
        if (executor->ple_pending_)
          (void)executor->WaitPle(nullptr);
        (void)hipStreamSynchronize(stream);
        // The next forward must not reuse this pass's deferred scratch.
        executor->defer_residual_ = false;
        executor->res_deferred_ = false;
        executor->moe_pending_ = false;
        executor->DropReadyQ8();
      }
    }
  } pinned_inputs{this, stream_};
  ++session.mutation_epoch_;
  session.spec_base_ = start_pos;
  session.spec_tokens_ = speculative ? n : 0;
  // Everything the launched work reads from the host sits in pinned
  // buffers the graph nodes point at: tokens, the control block (positions
  // the kernels read on the device) and the n-gram rows.
  std::copy(tokens.begin(), tokens.end(), tokens_host_);
  control_host_->position = start_pos;
  control_host_->blocks = session.blocks_;
  control_host_->mtp_position = session.mtp_.position;
  control_host_->mtp_blocks = session.mtp_.blocks;
  control_host_->hidden_row = -1;
  // A plain decode pass keeps its update row in the ring and leaves the state
  // alone; every other pass reads a state the ring rebuilds first. A looped
  // model re-reads the state every pass, so the ring stays disabled.
  if (n == 1 && !speculative && !MatrixRows(n) && model_->loop() == nullptr) {
    const std::uint32_t rows = session.gdn_chain_rows_;
    const bool flush = rows + 1 >= kGdnChainSlots;
    control_host_->gdn_chain_rows = rows;
    control_host_->gdn_chain_flush = flush ? 1 : 0;
    session.gdn_chain_rows_ = flush ? 0 : rows + 1;
  } else {
    MaterializeGdn(session);
    control_host_->gdn_chain_rows = 0;
    control_host_->gdn_chain_flush = 2;
  }
  if (c.ple_layer >= 0 && ngram_ == nullptr) {
    AssignError(error_msg, "n-gram table is not open");
    return false;
  }
  const auto ple_fetch = [&] {
    return c.ple_layer < 0 || PleFetch(session, tokens, speculative, error_msg);
  };
  // Submits queued launches (HIP on Windows batches them until a flush);
  // illegal while a graph is being captured.
  const auto flush = [&] {
    hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(stream_, &capture) == hipSuccess &&
        capture == hipStreamCaptureStatusNone) {
      (void)hipStreamQuery(stream_);
    }
  };
  // Sparse selection only changes the result once a query can see more
  // than the token budget; every layer of this model shares one ratio.
  const bool sparse = c.compress_ratio > 0 && start_pos + n > c.indexer_top_k;
  const std::uint32_t complete =
      c.compress_ratio > 0 ? (start_pos + n) / c.compress_ratio : 0;
  const std::uint32_t pool_grid =
      sparse && complete > session.blocks_ ? complete - session.blocks_ : 0;
  // Decode-sized batches replay as graphs; a pooling backlog (the first
  // batch past the budget) needs the wider eager grid.
  const std::uint32_t graph_pool_grid = n / std::max(c.compress_ratio, 1u) + 1;
  const bool graph =
      !prefill_phase && n <= kVecBatch && pool_grid <= graph_pool_grid &&
      session.position_ >= session.VisionLayout().PrefixLength() &&
      !Tl().Layers();
  // Tuning::verify_graph_candidates: a verify pass whose rows stay on the
  // GPU (null logits) also selects every row's candidate list inside its
  // own graph, saving VerifyCandidates' separate launch and wait.
  const bool candidates = Tune().verify_graph_candidates && verify_candidates &&
                          speculative && logits == nullptr && n_logits > 0 &&
                          n_logits <= options_.max_logit_rows &&
                          verify_candidates_host_ != nullptr;
  // Shared greedy verification: the logit rows land in the session's mapped
  // pinned frontier, so the host never stages them and the kept row is the
  // next cycle's anchor without a host scan.
  const bool shared = mode == ForwardMode::kVerifyShared &&
                      session.mapped_frontier_ != nullptr &&
                      logits == nullptr && n_logits == n && n >= 2 &&
                      n <= kVecBatch && n <= options_.max_speculative &&
                      !candidates;
  const std::uint64_t key = static_cast<std::uint64_t>(n) |
                            (static_cast<std::uint64_t>(n_logits) << 16) |
                            (static_cast<std::uint64_t>(speculative) << 32) |
                            (static_cast<std::uint64_t>(sparse) << 33) |
                            (std::uint64_t{logits != nullptr} << 34) |
                            (std::uint64_t{candidates} << 36) |
                            (std::uint64_t{shared} << 37);
  // PLE first consumes the disk rows at its injection layer. Queue the
  // preceding layers before waiting, including on captured graph replay.
  // Both pieces use the same stream and arithmetic as the unsplit graph.
  // A looped model runs one whole-body graph instead: its passes share the
  // per-call loop state and the anchor snapshots.
  const std::uint32_t first_layer =
      graph && c.ple_layer > 0 && model_->loop() == nullptr
          ? static_cast<std::uint32_t>(c.ple_layer)
          : 0;
  const bool traced = Tl().Enabled() && (graph || Tl().Layers());
  if (traced) {
    Tl().Gpu(stream_, Timeline::kVerifyBegin, n);
  }
  if (first_layer > 0) {
    const auto prefix = [&] {
      return ForwardBody(session, n, 0, false, speculative, sparse, start_pos,
                         graph_pool_grid, 0, first_layer, error_msg);
    };
    constexpr std::uint64_t kPrefixKey = std::uint64_t{1} << 35;
    if (!Run(session, key | kPrefixKey, graph, prefix, error_msg, false)) {
      return false;
    }
    // The prefix reads no n-gram rows: start it before hashing them, so the
    // host's row hashing and read submission overlap its GPU time.
    flush();
  }
  if (!ple_fetch()) {
    return false;
  }
  if (traced) {
    Tl().Gpu(stream_, Timeline::kPrefixEnd, n);
  }
  const auto body = [&] {
    return ForwardBody(session, n, n_logits, logits != nullptr, speculative,
                       sparse, start_pos, graph ? graph_pool_grid : pool_grid,
                       first_layer, c.num_layers, error_msg,
                       shared ? session.mapped_frontier_ : nullptr);
  };
  // Only the suffix waits for its pinned n-gram rows. During eager
  // execution and capture, Ple performs this wait at the same boundary.
  if (graph && session.graphs_.contains(key) && ple_pending_ &&
      !WaitPle(error_msg)) {
    return false;
  }
  // With Tuning::flag_waits a decode-sized pass waits on a completion flag
  // instead of synchronizing the stream (see Wait); the graph raises it as
  // its last node.
  const bool flag_wait = graph && done_flag_ != nullptr;
  if (traced) {
    Tl().Gpu(stream_, Timeline::kBodyBegin, n);
  }
  candidates_in_body_ = candidates;
  const bool ran =
      Run(session, key, graph, body, error_msg, !flag_wait, flag_wait);
  candidates_in_body_ = false;
  if (ran && traced) {
    Tl().Gpu(stream_, Timeline::kVerifyEnd, n);
  }
  if (!ran || (flag_wait && !WaitBumped("forward", error_msg))) {
    return false;
  }
#ifdef GUFO_NPU
  // Run already waited for this chunk's stream. Check before publishing
  // logits, advancing position or committing the engine's token frontier.
  if (mode == ForwardMode::kPrefill && model_->npu_prefill() &&
      !npu::CheckHipPrefillChunk(*model_->npu_prefill(), error_msg)) {
    pinned_inputs.completed = true;
    return false;
  }
#ifdef GUFO_NPU
  // Per-chunk NPU cost. finish_wait_ms is the time the forward path actually
  // blocked on the NPU; it is what decides whether the lane pays for itself.
  if (mode == ForwardMode::kPrefill && model_->npu_prefill()) {
    if (auto line = npu::TakeRequestLine(); !line.empty())
      server::Logger::Info("npu", line);
  }
#endif
#endif
  if (traced) {
    Tl().Host(Timeline::kSynced);
    Tl().MaybeReport(stream_);
  }
  // The pass has completed: its candidate lists are on the host.
  verify_candidates_ready_ = candidates ? n_logits : 0;
  if (shared) {
    selected_logits_ = session.mapped_frontier_;
  }
  if (n_logits > 0 && logits != nullptr) {
    std::copy_n(logits_host_, static_cast<std::size_t>(n_logits) * c.vocab_size,
                logits);
  }

  session.position_ += n;
  if (sparse) {
    session.blocks_ = complete;
  }
  if (session.mtp_enabled_ && prefill_phase && n > 1) {
    // Every successor except the last one is already known. Consume it while
    // the trunk residual is still in shared scratch. MtpBody reads that
    // residual into xn before reusing res for the predictor output.
    PrefillPhase draft_phase(false);
    if (!MtpForward(session, tokens.subspan(1), 0, {.kv_only = true}, error_msg,
                    s_.res))
      return false;
  }
  pinned_inputs.completed = true;
  return true;
}

std::vector<std::uint32_t> Executor::LayerHookBoundaries(
    std::size_t groups) const {
  const Config& c = config();
  // The pass reads its PLE rows at that layer; until then the table read's
  // pinned buffers belong to it.
  const std::uint32_t first =
      c.ple_layer >= 0 ? static_cast<std::uint32_t>(c.ple_layer) : 0;
  std::vector<std::uint32_t> after;
  for (std::size_t k = 1; k < groups; ++k) {
    const auto layer =
        static_cast<std::uint32_t>(k * c.num_layers / groups) - 1;
    if (layer >= first && layer + 1 < c.num_layers &&
        (after.empty() || after.back() != layer))
      after.push_back(layer);
  }
  return after;
}

bool Executor::RunLayerHook(Session& session, std::string* error_msg) const {
  // The host may read pinned buffers this pass still copies from (the PLE
  // rows), and `between` rewrites them: finish the queued layers first. The
  // pass's waits flip stream_ between primary_stream_ and alt_stream_, so
  // both must be drained: either can still hold layers writing the rows
  // about to be parked and handed to a decode.
  if (!Check(hipStreamSynchronize(primary_stream_), "layer hook sync",
             error_msg) ||
      (alt_stream_ != nullptr && !Check(hipStreamSynchronize(alt_stream_),
                                        "layer hook sync", error_msg))) {
    return false;
  }
  // Everything that carries one layer's output into the next: the scratch
  // views and the producer bookkeeping.
  const Scratch base = s_;
  const auto xn_half = xn_half_;
  const auto inject_parts = inject_parts_;
  const auto inject_fused = inject_fused_;
  const auto q8_slot = q8_slot_;
  const auto xn_ready = xn_q8_ready_;
  const auto mixed_ready = mixed_q8_ready_;
  const auto pending = pending_combine_;
  const auto moe_pending = moe_pending_;
  const auto defer = defer_residual_;
  const auto deferred = res_deferred_;
  const auto shexp_half = shexp_half_ready_;
  const auto selected = selected_logits_;
  const auto wide_rows = wide_rows_;
  const auto prefetch_next = prefetch_next_;
  // A decode's Forward clears both on return.
  const bool prefetch_deferred = prefetch_deferred_;
  const auto routed_max_rows = routed_max_rows_;
  const auto routed_n_tiles = routed_n_tiles_;
  const auto routed_tile_rows = routed_tile_rows_;
  const auto routed_tile_cols = routed_tile_cols_;
  const bool phase = prefill_phase;
  // Decode rows, MTP verification and batched chains included, stay below
  // kHookParkedRows of the shared scratch. Park those rows of the buffers
  // this pass still reads: the residual stream, the inject parts, the wide
  // combine's norm in xn_half/xn_q8t (otherwise xn), and a deferred residual
  // update in block_out/hc_defer_w.
  const Config& c = config();
  constexpr std::size_t kParked = kHookParkedRows;
  struct Parked {
    void* buffer;
    std::size_t bytes;
  };
  std::vector<Parked> parked{
      {s_.res, kParked * c.HcDim() * sizeof(float)},
      {s_.inject,
       kParked * c.hc_count * HcInjectParts(c.hidden_size) * sizeof(float)}};
  if (xn_half) {
    parked.push_back(
        {s_.xn_half, kParked * (c.HcDim() + XnHalfPad(c)) * sizeof(__half)});
    parked.push_back({s_.xn_q8t, Q8TiledBytes(kParked, c.HcDim())});
  } else {
    parked.push_back({s_.xn, kParked * c.HcDim() * sizeof(float)});
  }
  if (deferred) {
    parked.push_back({s_.block_out, kParked * c.hidden_size * sizeof(float)});
    parked.push_back({s_.hc_defer_w, kParked * c.hc_count * sizeof(float)});
  }
  if (hook_park_ == nullptr) {
    const std::size_t most =
        kParked * (c.HcDim() * sizeof(float) +
                   (c.HcDim() + XnHalfPad(c)) * sizeof(__half) +
                   c.hc_count * HcInjectParts(c.hidden_size) * sizeof(float) +
                   c.hidden_size * sizeof(float) + c.hc_count * sizeof(float)) +
        Q8TiledBytes(kParked, c.HcDim());
    if (!Check(hipMalloc(&hook_park_, most), "layer hook park", error_msg))
      return false;
  }
  auto* at = static_cast<std::uint8_t*>(hook_park_);
  for (const auto& p : parked) {
    if (!Check(hipMemcpyAsync(at, p.buffer, p.bytes, hipMemcpyDeviceToDevice,
                              stream_),
               "layer hook park", error_msg))
      return false;
    at += p.bytes;
  }
  // The fork runs decode-sized passes on alt_stream_: the parked rows must be
  // fully saved before `between` can launch decode kernels that rewrite them,
  // and its stream must be drained before they are restored.
  if (!Check(hipStreamSynchronize(stream_), "layer hook park sync", error_msg))
    return false;
  // A pass ends with no deferred work; hand `between` that state. Moving the
  // hook out also keeps a decode inside it from yielding again.
  inject_fused_ = nullptr;
  xn_q8_ready_ = {};
  mixed_q8_ready_ = {};
  pending_combine_ = {};
  defer_residual_ = false;
  res_deferred_ = false;
  shexp_half_ready_ = false;
  auto hook = std::move(hook_);
  hook_ = {};
  const auto restore = [&]() -> bool {
    // `between` ran decode work on either stream (its waits flip stream_);
    // drain both, then resume the pass on the primary stream.
    if (!Check(hipStreamSynchronize(primary_stream_), "layer hook sync",
               error_msg) ||
        (alt_stream_ != nullptr && !Check(hipStreamSynchronize(alt_stream_),
                                          "layer hook sync", error_msg))) {
      return false;
    }
    stream_ = primary_stream_;
    unwaited_ = false;
    hook_ = std::move(hook);
    prefill_phase = phase;
    UseScratch(base);
    auto* at = static_cast<std::uint8_t*>(hook_park_);
    for (const auto& p : parked) {
      if (!Check(hipMemcpyAsync(p.buffer, at, p.bytes, hipMemcpyDeviceToDevice,
                                stream_),
                 "layer hook unpark", error_msg))
        return false;
      at += p.bytes;
    }
    xn_half_ = xn_half;
    inject_parts_ = inject_parts;
    inject_fused_ = inject_fused;
    q8_slot_ = q8_slot;
    xn_q8_ready_ = xn_ready;
    mixed_q8_ready_ = mixed_ready;
    pending_combine_ = pending;
    moe_pending_ = moe_pending;
    defer_residual_ = defer;
    res_deferred_ = deferred;
    shexp_half_ready_ = shexp_half;
    selected_logits_ = selected;
    wide_rows_ = wide_rows;
    prefetch_next_ = prefetch_next;
    routed_max_rows_ = routed_max_rows;
    routed_n_tiles_ = routed_n_tiles;
    routed_tile_rows_ = routed_tile_rows;
    routed_tile_cols_ = routed_tile_cols;
    prefetch_deferred_ = false;
    return true;
  };
  {
    // Decode entry points other than Forward rely on the decode phase
    // outside any pass; prefill routes would also grow arenas a graph
    // capture forbids.
    PrefillPhase decode_phase(false);
    try {
      hook();
    } catch (...) {
      // A failed yield must still put the pass's rows and bookkeeping back:
      // later requests would inherit a corrupted executor.
      (void)restore();
      throw;
    }
  }
  if (!restore())
    return false;
  if (prefetch_deferred) {
    PrefetchPle(session, prefetch_next_);
    prefetch_next_ = {};
  }
  return true;
}

bool Executor::CopyStockLoopCaches(Session& session, std::uint32_t n,
                                   std::uint32_t start_pos,
                                   std::string* error_msg) const {
  const Config& c = config();
  const DeviceLoop* loop = model_->loop();
  const std::uint32_t extra = loop->passes - 1;
  const std::size_t kv_row = c.AttentionKvDim();
  const std::size_t conv_elems =
      static_cast<std::size_t>(c.ssm_conv_kernel - 1) * c.SsmConvChannels();
  const std::size_t state_elems = static_cast<std::size_t>(c.ssm_num_v_heads) *
                                  c.ssm_head_dim * c.ssm_head_dim;
  // k/v rows cover the whole prefix so later chunks refresh earlier rows;
  // rows past `rows` are never read. The indexer ring and blocks are small
  // enough to copy whole.
  const std::size_t rows = start_pos + n;
  const auto copy = [&](void* dst, const void* src, std::size_t bytes,
                        const char* what) {
    return Check(
        hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, stream_), what,
        error_msg);
  };
  for (std::uint32_t p = 0; p < extra; ++p) {
    for (std::uint32_t il = loop->core_start;
         il < loop->core_start + Loop4Hc::kCoreSteps; ++il) {
      if (c.IsLinearLayer(il)) {
        if (!copy(session.loop_linear_[p][il].conv_state,
                  session.linear_[il].conv_state, conv_elems * sizeof(float),
                  "loop4 GDN conv copy") ||
            !copy(session.loop_linear_[p][il].state, session.linear_[il].state,
                  state_elems * sizeof(float), "loop4 GDN state copy")) {
          return false;
        }
      } else if (!copy(session.loop_attention_[p][il].k_cache,
                       session.attention_[il].k_cache,
                       rows * kv_row * sizeof(__half), "loop4 KV copy") ||
                 !copy(session.loop_attention_[p][il].v_cache,
                       session.attention_[il].v_cache,
                       rows * kv_row * sizeof(__half), "loop4 KV copy") ||
                 !copy(session.loop_attention_[p][il].index_k,
                       session.attention_[il].index_k,
                       std::size_t{session.index_capacity_} *
                           c.indexer_head_dim * sizeof(float),
                       "loop4 indexer copy") ||
                 !copy(session.loop_attention_[p][il].block_k,
                       session.attention_[il].block_k,
                       std::size_t{session.blocks_} * c.indexer_head_dim *
                           sizeof(__half),
                       "loop4 block copy")) {
        return false;
      }
    }
  }
  return true;
}

bool Executor::ForwardBody(Session& session, std::uint32_t n,
                           std::uint32_t n_logits, bool download_logits,
                           bool speculative, bool sparse,
                           std::uint32_t start_pos, std::uint32_t pool_grid,
                           std::uint32_t first_layer, std::uint32_t end_layer,
                           std::string* error_msg, float* shared_logits) const {
  const Config& c = config();
  if (first_layer == 0) {
    if (!CopyPinned(control_host_, session.control_, sizeof(Session::Control),
                    hipMemcpyHostToDevice, stream_, "control upload",
                    error_msg) ||
        !CopyPinned(tokens_host_, s_.tokens, n * sizeof(std::int32_t),
                    hipMemcpyHostToDevice, stream_, "token upload",
                    error_msg)) {
      return false;
    }
    EmbedTokens(model_->token_embd().data, SmallType(model_->token_embd().type),
                s_.tokens, s_.res, n, c.hidden_size, c.hc_count, stream_);
    session.vision_input_.Inject(s_.res, start_pos, n, c.hidden_size,
                                 c.hc_count, stream_);
  }
  const auto& layers = model_->layers();
  const DeviceLoop* const loop = model_->loop();
  const bool looping = loop != nullptr;
  loop_layer_ = nullptr;
  loop_pass_ = 0;
  bool normed = false;  ///< xn holds the next mixer's grouped norm of res
  const auto run_layer = [&](std::uint32_t il) -> bool {
    if (Tl().Layers()) {
      Tl().Gpu(stream_, Timeline::kLayerMark, (il << 8) | std::min(n, 255u));
    }
    const auto mark_phase = [&](Timeline::LayerPhase phase,
                                std::uint32_t rows) { MarkPhase(phase, rows); };
    if (!session.CheckCancellation(error_msg))
      return false;
    const DeviceLayer& l = layers[il];
    // Loop passes after the first re-run the PLE layer's core without a new
    // PLE step: the n-gram injection belongs to the pass that saw the token.
    if (c.IsPleLayer(il) && loop_pass_ == 0 &&
        !Ple(l, session, n, s_.res, speculative, error_msg)) {
      return false;
    }
    // Both stacked SSM projections consume the same F16 input. Avoid writing
    // unused F32/Q8 copies when the wide mixer can supply that input
    // directly. A layer whose mixed read is a drafter feature keeps its
    // F32 copy.
    const bool half_only =
        !looping && WidePrefill(n) && !speculative && n <= options_.max_batch &&
        l.linear && !(options_.dflash2_mixed && DflashLayer(il)) &&
        DenseF16Route(l.ssm_in, n) && l.ssm_alpha_beta.type == GgmlType::kF16 &&
        l.ssm_alpha_beta.cols == l.ssm_in.cols;
    if (!HcMix(l.hc_attn, s_.res, normed, s_.mixed, s_.inject, n, error_msg,
               half_only)) {
      return false;
    }
    if (dflash2())
      CaptureDflash(il, s_.res, s_.mixed, n, WidePrefill(n));
    mark_phase(Timeline::kPhMixA, n);
    // The last target layer's query outputs have no later cache consumer.
    // Preserve all K/V/indexer rows and the final query's original tile.
    const bool last_attention = WidePrefill(n) && !session.mtp_enabled_ &&
                                il + 1 == c.num_layers && n_logits == 1;
    // Passes past the first run against their own recurrent/KV state; pass 0
    // and the coda share the stock layer state.
    Session::LinearState* lin = &session.linear_[il];
    Session::AttentionState* attn = &session.attention_[il];
    if (loop_pass_ > 0) {
      lin = &session.loop_linear_[loop_pass_ - 1][il];
      attn = &session.loop_attention_[loop_pass_ - 1][il];
      attn->rope = session.attention_[il].rope;
    }
    if (l.linear) {
      if (!LinearAttention(l, *lin, s_.mixed, s_.block_out, n, speculative,
                           error_msg, false, true,
                           &session.control_->gdn_chain_rows
#ifdef GUFO_NPU
                           ,
                           WidePrefill(n), static_cast<int>(il)
#endif
                               )) {
        return false;
      }
    } else if (!Attention(l, *attn, s_.mixed, s_.block_out, n,
                          &session.control_->position,
                          &session.control_->blocks, start_pos, pool_grid,
                          session.max_context_, sparse, error_msg,
                          last_attention, false, true)) {
      return false;
    }
    mark_phase(Timeline::kPhAttn, n);

    // Loop passes re-norm at every mixer: res changes per pass, so a cached
    // grouped norm never carries over.
    const float* next_norm =
        !looping && il + 1 < c.num_layers
            ? (c.IsPleLayer(il + 1) ? nullptr
                                    : layers[il + 1].hc_attn.norm.f32())
            : nullptr;
    const float* next_inject =
        next_norm != nullptr ? InjectWeights(layers[il + 1].hc_attn) : nullptr;
    // Cache updates precede the FFN. Without MTP, only requested head rows
    // and the checkpoint frontier consume the final layer's residual.
    // Keep aligned tiles and at least 96 rows to retain the wide arithmetic.
    const auto needed = std::max({96U, n_logits});
    const auto skipped = !looping && prefill_phase && !session.mtp_enabled_ &&
                                 il + 1 == c.num_layers && n > needed
                             ? (n - needed) / 128 * 128
                             : 0U;
    const auto finish = [&](std::uint32_t rows) {
      defer_residual_ = WmmaExperts(l, rows);
      // The wide FFN reads the mix only through its F16 rows (router, routed
      // experts) and tiled Q8 rows (shared expert). A looped layer's shared
      // expert consumes the plain F32 mix instead.
      const bool no_f32 = !looping && prefill_phase && defer_residual_ &&
                          rows <= options_.max_batch &&
                          l.router.type == GgmlType::kF16 &&
                          l.shexp_gate.type == GgmlType::kQ8_0 &&
                          l.shexp_up.type == GgmlType::kQ8_0;
      Combine(s_.res, l.hc_ffn.norm.f32(), rows, InjectWeights(l.hc_ffn),
              &l.hc_ffn);
      mark_phase(Timeline::kPhCombA, rows);
      if (!HcMix(l.hc_ffn, s_.res, true, s_.mixed, s_.inject, rows, error_msg,
                 false, no_f32)) {
        return false;
      }
      mark_phase(Timeline::kPhMixF, rows);
      if (!Moe(l, s_.mixed, s_.block_out, rows, error_msg
#ifdef GUFO_NPU
               ,
               /*last_only=*/false, WidePrefill(rows), static_cast<int>(il)
#endif
                   )) {
        return false;
      }
      mark_phase(Timeline::kPhMoe, rows);
      // The next layer's attention mixer follows the MoE epilogue.
      if (!looping && il + 1 < end_layer) {
        Prefetch(rows, &layers[il + 1].hc_attn.down, kPrefetchMixerBytes);
      }
      // No PLE step: next_norm is null right before a PLE layer, so no
      // combine is ever left pending across it.
      Combine(
          s_.res, next_norm, rows, next_inject,
          !looping && il + 1 < end_layer ? &layers[il + 1].hc_attn : nullptr);
      mark_phase(Timeline::kPhCombF, rows);
      return true;
    };
    if (skipped != 0) {
      struct RestoreScratch {
        const Executor* executor;
        Scratch scratch;
        ~RestoreScratch() { executor->UseScratch(scratch); }
      } restore{this, s_};
      auto tail = RowScratch(s_, skipped);
      tail.inject =
          s_.inject + std::size_t{skipped} * c.hc_count * inject_parts_;
      UseScratch(tail);
      if (!finish(n - skipped))
        return false;
    } else if (!finish(n)) {
      return false;
    }
    normed = next_norm != nullptr;
    // A pass whose n-gram rows were not prefetched (a prompt's first) waits
    // for the table read at the PLE layer: yield right after it as well.
    if (!looping && hook_ && prefill_phase && il + 1 < c.num_layers &&
        (std::ranges::binary_search(hook_layers_, il) ||
         (ple_cold_ && c.IsPleLayer(il))) &&
        !RunLayerHook(session, error_msg))
      return false;
    return true;
  };
  if (!looping) {
    for (std::uint32_t il = first_layer; il < end_layer; ++il) {
      if (!run_layer(il)) {
        return false;
      }
    }
  } else if (loop->loop4 != nullptr) {
    // Loop4-HC v3.0 driver: bridges replace the LoRA machinery. The entry
    // conditions pass p on the anchor plus the previous core exits (the
    // last mixer layer's taps); each mixer follows its own layer and blends
    // that layer's previous passes' outputs. The coda runs stock (v3.0
    // ships zero LoRA).
    const DeviceLoop4* l4 = loop->loop4.get();
    const std::uint32_t core_start = loop->core_start;
    const std::uint32_t core_end = core_start + Loop4Hc::kCoreSteps;
    const std::uint32_t extra = loop->passes - 1;
    const std::uint32_t tap_rows =
        l4->prompt_split != 0 ? kHookParkedRows : options_.max_batch;
    const std::size_t slot_stride =
        static_cast<std::size_t>(tap_rows) * loop->hc_dim;
    const auto slot = [&](std::uint32_t m, std::uint32_t j) {
      return s_.loop_taps + static_cast<std::size_t>(m) * extra * slot_stride +
             static_cast<std::size_t>(j) * slot_stride;
    };
    // Prompt split: prefill runs pass 0 only (the per-pass caches get the
    // stock prompt state by copy), so bridges never see a prefill batch.
    const bool split_prefill = l4->prompt_split != 0 && prefill_phase;
    if (!split_prefill && extra > 0 && n > tap_rows) {
      *error_msg = "loop4 bridge batch exceeds the tap scratch rows";
      return false;
    }
    // Pass 0: prelude + core stock; snapshot the anchor and the pass-0
    // mixer-layer taps.
    for (std::uint32_t il = 0; il < core_end; ++il) {
      if (il == core_start) {
        LoopCopyRows(s_.res, s_.loop_anchor, n, loop->hc_dim, stream_);
      }
      if (!run_layer(il)) {
        return false;
      }
      if (!split_prefill && extra > 0) {
        for (std::uint32_t m = 0; m < Loop4Hc::kMixers; ++m) {
          if (core_start + l4->mixer_steps[m] == il) {
            LoopCopyRows(s_.res, slot(m, 0), n, loop->hc_dim, stream_);
          }
        }
      }
    }
    if (split_prefill) {
      if (!CopyStockLoopCaches(session, n, start_pos, error_msg)) {
        return false;
      }
    } else {
      for (std::uint32_t p = 1; p < loop->passes; ++p) {
        loop_pass_ = p;
        loop_layer_ = nullptr;
        // Workspace entry: depth attention over the anchor and the exits
        // of passes 0..p-1 (the last mixer layer's tap slots), then the
        // packed two-norm low-rank delta, RMS-matched to the anchor.
        Loop4Bridge(s_.loop_anchor, slot(Loop4Hc::kMixers - 1, 0), s_.loop_cat,
                    s_.loop_m_prev, 2 * loop->hc_dim, p, slot_stride,
                    l4->entry.q_proj.f32(), l4->entry.k_proj.f32(),
                    l4->entry.q_horizon + static_cast<std::size_t>(p - 1) *
                                              c.hc_count * Loop4Hc::kQueryDim,
                    l4->entry.slot_bias + static_cast<std::size_t>(p - 1) *
                                              Loop4Hc::kMaxSlots * c.hc_count,
                    l4->entry.norm.f32(), l4->entry.norm2.f32(), n,
                    loop->hc_dim, c.hc_count, c.rms_eps, stream_);
        if (!Dense(l4->entry.a, s_.loop_cat, s_.loop_y, n, error_msg) ||
            !Dense(l4->entry.b, s_.loop_y, s_.loop_delta, n, error_msg)) {
          return false;
        }
        LoopRmsMatch(s_.loop_delta, s_.loop_anchor, n, loop->hc_dim, c.hc_count,
                     c.rms_eps, stream_);
        Loop4Out(
            s_.loop_anchor, s_.loop_m_prev, s_.loop_delta,
            l4->entry.gate1 + static_cast<std::size_t>(p - 1) * loop->hc_dim,
            l4->entry.gate2 + static_cast<std::size_t>(p - 1) * loop->hc_dim,
            s_.res, n, loop->hc_dim, c.hc_count, stream_);
        for (std::uint32_t step = 0; step < Loop4Hc::kCoreSteps; ++step) {
          loop_layer_ = nullptr;
          if (!run_layer(core_start + step)) {
            return false;
          }
          for (std::uint32_t m = 0; m < Loop4Hc::kMixers; ++m) {
            if (l4->mixer_steps[m] != step) {
              continue;
            }
            // Cross-pass mixer after its layer: depth attention over the
            // layer output and its taps, delta RMS-matched to it.
            const DeviceLoop4Bridge& b = l4->mixers[m];
            Loop4Bridge(s_.res, slot(m, 0), s_.loop_cat, s_.loop_m_prev,
                        loop->hc_dim, p, slot_stride, b.q_proj.f32(),
                        b.k_proj.f32(),
                        b.q_horizon + static_cast<std::size_t>(p - 1) *
                                          c.hc_count * Loop4Hc::kQueryDim,
                        b.slot_bias + static_cast<std::size_t>(p - 1) *
                                          Loop4Hc::kMaxSlots * c.hc_count,
                        b.norm.f32(), nullptr, n, loop->hc_dim, c.hc_count,
                        c.rms_eps, stream_);
            if (!Dense(b.a, s_.loop_cat, s_.loop_y, n, error_msg) ||
                !Dense(b.b, s_.loop_y, s_.loop_delta, n, error_msg)) {
              return false;
            }
            LoopRmsMatch(s_.loop_delta, s_.res, n, loop->hc_dim, c.hc_count,
                         c.rms_eps, stream_);
            Loop4Out(s_.res, s_.loop_m_prev, s_.loop_delta,
                     b.gate1 + static_cast<std::size_t>(p - 1) * loop->hc_dim,
                     b.gate2 + static_cast<std::size_t>(p - 1) * loop->hc_dim,
                     s_.res, n, loop->hc_dim, c.hc_count, stream_);
            if (p < extra) {
              LoopCopyRows(s_.res, slot(m, p), n, loop->hc_dim, stream_);
            }
          }
        }
      }
    }
    loop_pass_ = 0;
    for (std::uint32_t il = core_end; il < c.num_layers; ++il) {
      loop_layer_ = nullptr;
      if (!run_layer(il)) {
        return false;
      }
    }
  } else {
    // The loop driver runs the whole body; Forward passes a single range.
    assert(first_layer == 0 && end_layer == c.num_layers);
    // Prelude (0..core_start-1) and the core's first pass run with the stock
    // weights; the anchor snapshot is taken when the core begins.
    const std::uint32_t core_start = loop->core_start;
    const std::uint32_t core_end = core_start + LoopAdapter::kCoreSteps;
    for (std::uint32_t il = 0; il < core_end; ++il) {
      if (il == core_start) {
        LoopCopyRows(s_.res, s_.loop_anchor, n, loop->hc_dim, stream_);
      }
      if (!run_layer(il)) {
        return false;
      }
    }
    LoopCopyRows(s_.res, s_.loop_m_prev, n, loop->hc_dim, stream_);
    for (std::uint32_t p = 1; p < loop->passes; ++p) {
      loop_pass_ = p;
      loop_layer_ = nullptr;
      // Entry: res = anchor + gs * (ns * s_hat_scale - anchor) + gm *
      // (cat @ a^T @ b^T), with the plain normed ns in cat and the
      // delta_rms_match delta rescaled to the anchor's stream RMS.
      LoopEntryNorm(s_.loop_m_prev, loop->entry.norm_s.f32(), s_.loop_anchor,
                    loop->entry.norm_a.f32(), s_.loop_cat, s_.loop_scale, n,
                    loop->hc_dim, c.hc_count, c.rms_eps, loop->s_hat_rms_match,
                    stream_);
      if (!Dense(loop->entry.a, s_.loop_cat, s_.loop_y, n, error_msg) ||
          !Dense(loop->entry.b, s_.loop_y, s_.loop_delta, n, error_msg)) {
        return false;
      }
      if (loop->delta_rms_match != 0) {
        LoopRmsMatch(s_.loop_delta, s_.loop_anchor, n, loop->hc_dim, c.hc_count,
                     c.rms_eps, stream_);
      }
      LoopEntryOut(s_.loop_anchor, s_.loop_cat, s_.loop_delta, s_.loop_scale,
                   loop->entry.gs, loop->entry.gm, s_.res, n, loop->hc_dim,
                   c.hc_count, p, stream_);
      for (std::uint32_t step = 0; step < LoopAdapter::kCoreSteps; ++step) {
        const DeviceLoopMixer& m = loop->mixers[step];
        // Mixer: res = res * (1 + dk) + g * (GroupedNorm(m_prev) @ a^T @ b^T),
        // with delta_rms_match rescaling the delta to res's stream RMS.
        if (!m.norm.empty()) {
          RmsNormRows(s_.loop_m_prev, m.norm.f32(), s_.loop_cat, n,
                      loop->hc_dim, c.hc_count, c.rms_eps, stream_);
          if (!Dense(m.a, s_.loop_cat, s_.loop_y, n, error_msg) ||
              !Dense(m.b, s_.loop_y, s_.loop_delta, n, error_msg)) {
            return false;
          }
          if (loop->delta_rms_match != 0) {
            LoopRmsMatch(s_.loop_delta, s_.res, n, loop->hc_dim, c.hc_count,
                         c.rms_eps, stream_);
          }
          LoopMixerOut(s_.res, s_.loop_delta, loop->mixer_g, loop->mixer_dk,
                       s_.res, n, step, loop->hc_dim, LoopAdapter::kCoreSteps,
                       p, stream_);
        }
        loop_layer_ = &loop->core[step];
        if (!run_layer(core_start + step)) {
          return false;
        }
      }
      LoopCopyRows(s_.res, s_.loop_m_prev, n, loop->hc_dim, stream_);
    }
    loop_pass_ = 0;
    for (std::uint32_t il = core_end; il < c.num_layers; ++il) {
      loop_layer_ = il < core_end + LoopAdapter::kCodaLayers
                        ? &loop->coda[il - core_end]
                        : nullptr;
      if (!run_layer(il)) {
        return false;
      }
    }
    loop_layer_ = nullptr;
  }
  if (end_layer < c.num_layers) {
    return true;
  }
  // Prefill catches up immediately from shared scratch. Only the short tail
  // needed across calls belongs to this session.
  const auto kept = std::min(n, options_.max_speculative);
  if (session.mtp_enabled_ &&
      !CopyFloats(s_.res + static_cast<std::size_t>(n - kept) * c.HcDim(),
                  session.mtp_.target_hidden,
                  static_cast<std::size_t>(kept) * c.HcDim(), stream_,
                  "hidden keep", error_msg)) {
    return false;
  }
  if (n_logits > 0) {
    PrefillPhase head_phase(false);
    // The head mixer norms its tail rows itself: the last combine's norm is
    // laid out for the whole batch (and tiled on the wide route), so a row
    // offset into it is not addressable.
    const std::size_t skip = static_cast<std::size_t>(n - n_logits);
    const DeviceMixer& head = model_->hc_head();
    if (!HcMix(head, s_.res + skip * c.HcDim(), false, s_.mixed, nullptr,
               n_logits, error_msg) ||
        !Dense(model_->output(), s_.mixed,
               shared_logits != nullptr ? shared_logits : s_.logits, n_logits,
               error_msg)) {
      return false;
    }
    if (download_logits &&
        !CopyPinned(
            s_.logits, logits_host_,
            static_cast<std::size_t>(n_logits) * c.vocab_size * sizeof(float),
            hipMemcpyDeviceToHost, stream_, "logits download", error_msg)) {
      return false;
    }
    if (candidates_in_body_) {
      // Tuning::verify_graph_candidates: the selection and download
      // VerifyCandidates would otherwise issue after the pass, row by row.
      const auto bytes =
          offsetof(MtpCandidateLogits, logits) + kMtpCandidates * sizeof(float);
      for (std::uint32_t r = 0; r < n_logits; ++r) {
        MtpTopCandidates(s_.logits + static_cast<std::size_t>(r) * c.vocab_size,
                         s_.mtp_ids, s_.mtp_scratch_ids, s_.mtp_scores,
                         c.vocab_size, stream_);
        if (!CopyPinned(s_.mtp_ids, verify_candidates_host_ + r, bytes,
                        hipMemcpyDeviceToHost, stream_,
                        "verification candidates", error_msg)) {
          return false;
        }
      }
    }
  }
  return true;
}

bool Executor::UsePrimaryStream(std::string* error_msg) const {
  if (stream_ == primary_stream_) {
    return true;
  }
  if (unwaited_) {
    if (!Check(hipStreamSynchronize(stream_), "alternate stream", error_msg)) {
      return false;
    }
    unwaited_ = false;
    ++waits_completed_;  // covers a deferred frontier copy
  }
  stream_ = primary_stream_;
  return true;
}

bool Executor::JoinSide(std::string* error_msg) const {
  if (!side_pending_) {
    return true;
  }
  side_pending_ = false;
  if (hipStreamWaitEvent(stream_, side_done_, 0) != hipSuccess) {
    if (!capturing_) {
      (void)hipStreamSynchronize(side_stream_);
    }
    AssignError(error_msg, "side stream join failed");
    return false;
  }
  return true;
}

bool Executor::FinishFrontier(float* logits, std::string* error_msg) const {
  if (waits_completed_ == frontier_ticket_ && !Wait("frontier", error_msg)) {
    return false;
  }
  std::copy_n(frontier_host_, config().vocab_size, logits);
  return true;
}

bool Executor::Rollback(Session& session, std::uint32_t keep,
                        std::string* error_msg, float* logits,
                        bool defer_frontier) const {
  const Config& c = config();
  const std::uint32_t n = session.spec_tokens_;
  if (n == 0 || keep == 0 || keep > n) {
    AssignError(error_msg, "rollback outside the pending speculative batch");
    return false;
  }
  session.spec_tokens_ = 0;
  Tl().Gpu(stream_, Timeline::kRollBegin, keep);
  if (defer_frontier && logits == nullptr) {
    defer_frontier = false;
  }
  // Direct download: the kept row lands straight in the caller's pinned
  // frontier row, so no staging copy is needed after the drain.
  const bool direct = logits != nullptr && logits == session.pinned_frontier_ &&
                      !defer_frontier;
  const auto download = [&](float* dest) {
    return CopyPinned(VerificationLogits() +
                          static_cast<std::size_t>(keep - 1) * c.vocab_size,
                      dest, c.vocab_size * sizeof(float), hipMemcpyDeviceToHost,
                      stream_, "frontier download", error_msg);
  };
  if (logits != nullptr && !direct &&
      !download(defer_frontier ? frontier_host_ : logits_host_)) {
    return false;
  }
  if (keep == n && logits == nullptr) {
    Tl().Gpu(stream_, Timeline::kRollEnd, keep);
    return true;
  }
  if (keep < n) {
    const std::size_t conv_elems =
        static_cast<std::size_t>(c.ssm_conv_kernel - 1) * c.SsmConvChannels();
    const std::size_t slot = keep - 1;
    // A segmented verification ran consecutive segments of at most eight
    // rows. Cut back within the segment holding the last kept row;
    // keeping a whole segment restores the next one's starting state.
    constexpr std::uint32_t kSegment =
        static_cast<std::uint32_t>(sizeof(RollbackRows::rows) /
                                   sizeof(float*)) +
        1;
    const std::uint32_t segment = (keep - 1) / kSegment;
    const std::uint32_t local = keep - segment * kSegment;
    const bool whole = local == std::min(kSegment, n - segment * kSegment);
    if ((segment != 0 || whole) &&
        (n <= kSegment || wide_segments_.size() < (n - 1) / kSegment)) {
      AssignError(error_msg, "rollback outside the wide verification");
      return false;
    }
    const WideSegment* start = whole ? &wide_segments_[segment] : nullptr;
    const WideSegment* rows =
        !whole && segment != 0 ? &wide_segments_[segment - 1] : nullptr;
    const std::size_t wide_slot = local - 1;
    const auto restore = [&] {
      // The session's own snapshot rows let one launch restore every layer's
      // state and convolution history (RestoreGdnLayers); a whole-segment
      // start reads rows that differ per width, so it keeps the per-layer
      // copies, as does a misaligned layer.
      GdnRestoreLayers batch;
      bool batched = start == nullptr &&
                     session.linear_.size() <= GdnRestoreLayers::kMax &&
                     conv_elems <= 0xFFFFFFFFULL;
      for (std::size_t il = 0; batched && il < session.linear_.size(); ++il) {
        const auto& l = session.linear_[il];
        if (l.state == nullptr) {
          continue;
        }
        batch.state[batch.count] = l.state;
        batch.rows[batch.count] = rows ? rows->state[il] : l.state_snapshots;
        batch.conv[batch.count] = l.conv_state;
        batch.conv_src[batch.count] =
            (rows ? rows->conv[il] : l.conv_snapshots).rows[wide_slot];
        ++batch.count;
      }
      if (batched &&
          !RestoreGdnLayers(batch, local, c.ssm_num_k_heads, c.ssm_num_v_heads,
                            static_cast<std::uint32_t>(conv_elems), stream_)) {
        batched = false;
      }
      if (batched && !Check(hipGetLastError(), "state rollback", error_msg)) {
        return false;
      }
      for (std::size_t il = 0; !batched && il < session.linear_.size(); ++il) {
        auto& l = session.linear_[il];
        if (l.state == nullptr) {
          continue;
        }
        if (start != nullptr) {
          if (!CopyFloats(
                  start->state_start[il], l.state,
                  GdnRollbackRowFloats(0, c.ssm_num_k_heads, c.ssm_num_v_heads,
                                       c.ssm_head_dim),
                  stream_, "state rollback", error_msg) ||
              !CopyFloats(start->conv_start[il], l.conv_state, conv_elems,
                          stream_, "conv rollback", error_msg)) {
            return false;
          }
          continue;
        }
        const auto& state_rows = rows ? rows->state[il] : l.state_snapshots;
        const auto& conv_rows = rows ? rows->conv[il] : l.conv_snapshots;
        RestoreGdnState(l.state, state_rows, local, c.ssm_num_k_heads,
                        c.ssm_num_v_heads, stream_);
        if (!Check(hipGetLastError(), "state rollback", error_msg) ||
            !CopyFloats(conv_rows.rows[wide_slot], l.conv_state, conv_elems,
                        stream_, "conv rollback", error_msg)) {
          return false;
        }
      }
      // Extra loop passes snapshot their own recurrence; rewind them to the
      // same kept prefix.
      for (auto& pass : session.loop_linear_) {
        for (auto& l : pass) {
          if (l.state == nullptr) {
            continue;
          }
          RestoreGdnState(l.state, l.state_snapshots, local, c.ssm_num_k_heads,
                          c.ssm_num_v_heads, stream_);
          if (!Check(hipGetLastError(), "state rollback", error_msg) ||
              !CopyFloats(l.conv_snapshots.rows[wide_slot], l.conv_state,
                          conv_elems, stream_, "conv rollback", error_msg)) {
            return false;
          }
        }
      }
      if (session.ple_history_ == nullptr) {
        return true;
      }
      const float* source = start  ? start->ple_start
                            : rows ? rows->ple.rows[wide_slot]
                                   : session.ple_snapshots_.rows[slot];
      return CopyFloats(
          source, session.ple_history_,
          static_cast<std::size_t>(c.PleConvHistory()) * c.HcDim(), stream_,
          "PLE rollback", error_msg);
    };
    // Tuning::recorded_rollback: ~2 operations per linear layer issued one
    // by one cost ~9 ms on Windows, so they replay as one graph per kept
    // length (the snapshot rows they read stay put until TrimRollback drops
    // such graphs). A wide pass reads executor-owned rows that differ per
    // width at the same keep, so it always restores inline.
    if ((start == nullptr && rows == nullptr && Tune().recorded_rollback)
            ? !Run(session, kRollbackKey | keep, true, restore, error_msg,
                   false)
            : !restore()) {
      return false;
    }
    if (session.ple_history_ != nullptr) {
      session.ngram_ = session.ngram_snapshots_[keep - 1];
    }
    session.position_ = session.spec_base_ + keep;
    // Pooled block keys past the kept prefix are stale; they are rebuilt
    // from the raw keys when needed.
    session.blocks_ =
        c.compress_ratio == 0
            ? 0
            : std::min(session.blocks_, session.position_ / c.compress_ratio);
  }
  Tl().Gpu(stream_, Timeline::kRollEnd, keep);
  if (defer_frontier) {
    // Not flushed: the next draft joins this submission (a submission that
    // starts on its own waits for the previous one's retirement).
    frontier_ticket_ = waits_completed_;
    unwaited_ = true;
    return true;
  }
  // The session-owned transfer starts only when the remaining operation is
  // the drain: a failed restore must not leave a write in flight to session
  // memory that the caller already considers rolled back.
  if (direct && !download(logits)) {
    return false;
  }
  if (!Wait("rollback", error_msg)) {
    return false;
  }
  Tl().Host(Timeline::kSynced);
  if (logits != nullptr && !direct) {
    std::copy_n(logits_host_, c.vocab_size, logits);
  }
  return true;
}

constexpr std::array<char, 8> kSnapshotMagic{'Q', 'F', 'N', 'S',
                                             'N', 'A', 'P', '6'};

/// Fixed header ahead of the section bytes. It carries every geometry
/// value the section sizes derive from, so a payload of another artifact
/// or executor configuration is rejected before anything is copied.
struct SnapshotHeader {
  std::array<char, 8> magic;
  std::uint32_t num_layers;
  std::uint32_t full_attention_interval;
  std::uint32_t conv_elems;
  std::uint32_t state_elems;
  std::uint32_t kv_row;
  std::uint32_t indexer_head_dim;
  std::uint32_t compress_ratio;
  std::uint32_t hc_dim;
  std::uint32_t ple_elems;
  std::uint32_t has_mtp;
  std::uint32_t loop_passes;
  std::uint32_t loop_core_start;
  std::uint32_t position;
  std::uint32_t blocks;
  std::uint32_t mtp_position;
  std::uint32_t mtp_blocks;
  std::uint32_t hidden_rows;
  std::uint32_t image_count;
  std::array<std::int32_t, Config::kMaxPleNgram - 1> ngram_prev;
  std::uint64_t payload_bytes;
};
static_assert(std::is_trivially_copyable_v<SnapshotHeader>);

namespace {

SnapshotHeader MakeSnapshotHeader(const Config& c, bool has_mtp,
                                  const Session& session,
                                  const DeviceLoop* loop) {
  SnapshotHeader h{};
  h.magic = kSnapshotMagic;
  h.num_layers = c.num_layers;
  h.full_attention_interval = c.full_attention_interval;
  h.conv_elems = (c.ssm_conv_kernel - 1) * c.SsmConvChannels();
  h.state_elems = c.ssm_num_v_heads * c.ssm_head_dim * c.ssm_head_dim;
  h.kv_row = c.AttentionKvDim();
  h.indexer_head_dim = c.indexer_head_dim;
  h.compress_ratio = c.compress_ratio;
  h.hc_dim = c.HcDim();
  h.ple_elems = c.ple_layer >= 0 ? c.PleConvHistory() * c.HcDim() : 0;
  h.has_mtp = has_mtp ? 1 : 0;
  h.loop_passes = loop != nullptr ? loop->passes : 1;
  h.loop_core_start = loop != nullptr ? loop->core_start : 0;
  h.position = session.position();
  h.image_count = std::ranges::count_if(
      session.VisionLayout().images,
      [&](const auto& image) { return image.offset < h.position; });
  return h;
}

/// Whether `h` describes this executor's geometry (positions aside).
bool SameGeometry(const SnapshotHeader& h, const SnapshotHeader& mine) {
  return h.magic == mine.magic && h.num_layers == mine.num_layers &&
         h.full_attention_interval == mine.full_attention_interval &&
         h.conv_elems == mine.conv_elems && h.state_elems == mine.state_elems &&
         h.kv_row == mine.kv_row &&
         h.indexer_head_dim == mine.indexer_head_dim &&
         h.compress_ratio == mine.compress_ratio && h.hc_dim == mine.hc_dim &&
         h.ple_elems == mine.ple_elems && h.has_mtp == mine.has_mtp &&
         h.loop_passes == mine.loop_passes &&
         h.loop_core_start == mine.loop_core_start;
}

}  // namespace

template<typename Visit>
std::uint64_t Executor::WalkSnapshot(const SnapshotHeader& h,
                                     const Session* session, Visit&& visit) {
  std::uint64_t offset = sizeof(SnapshotHeader);
  // `append_only` marks rows written once at their own position: a restore into
  // a session that still holds the snapshot's token prefix keeps them as is.
  const auto region = [&](void* device, std::uint64_t bytes, const char* what,
                          bool append_only) {
    if (bytes != 0 && !visit(device, offset, bytes, what, append_only)) {
      return false;
    }
    offset += bytes;
    return true;
  };
  const auto linear = [&](std::uint32_t il) -> const Session::LinearState* {
    return session != nullptr ? &session->linear_[il] : nullptr;
  };
  const auto attention =
      [&](std::uint32_t il) -> const Session::AttentionState* {
    return session != nullptr ? &session->attention_[il] : nullptr;
  };
  for (std::uint32_t il = 0; il < h.num_layers; ++il) {
    if (((il + 1) % h.full_attention_interval) != 0) {
      const auto* l = linear(il);
      if (!region(l != nullptr ? l->conv_state : nullptr,
                  std::uint64_t{h.conv_elems} * sizeof(float), "conv state",
                  false) ||
          !region(l != nullptr ? l->state : nullptr,
                  std::uint64_t{h.state_elems} * sizeof(float),
                  "recurrent state", false)) {
        return 0;
      }
    }
  }
  // Extra loop passes keep their own recurrent state on the core layers.
  for (std::uint32_t p = 0; p + 1 < h.loop_passes; ++p) {
    for (std::uint32_t il = h.loop_core_start;
         il < h.loop_core_start + LoopAdapter::kCoreSteps && il < h.num_layers;
         ++il) {
      if (((il + 1) % h.full_attention_interval) != 0) {
        const auto* l = session != nullptr && p < session->loop_linear_.size()
                            ? &session->loop_linear_[p][il]
                            : nullptr;
        if (!region(l != nullptr ? l->conv_state : nullptr,
                    std::uint64_t{h.conv_elems} * sizeof(float),
                    "pass conv state", false) ||
            !region(l != nullptr ? l->state : nullptr,
                    std::uint64_t{h.state_elems} * sizeof(float),
                    "pass recurrent state", false)) {
          return 0;
        }
      }
    }
  }
  if (!region(session != nullptr ? session->ple_history_ : nullptr,
              std::uint64_t{h.ple_elems} * sizeof(float), "PLE history",
              false)) {
    return 0;
  }
  const std::uint64_t kv_bytes =
      std::uint64_t{h.position} * h.kv_row * sizeof(__half);
  const std::uint64_t index_row_bytes =
      std::uint64_t{h.indexer_head_dim} * sizeof(float);
  const std::uint32_t index_begin = h.blocks * h.compress_ratio;
  const std::uint32_t index_rows = h.position - index_begin;
  const std::uint64_t block_bytes =
      std::uint64_t{h.blocks} * h.indexer_head_dim * sizeof(__half);
  for (std::uint32_t il = 0; il < h.num_layers; ++il) {
    if (((il + 1) % h.full_attention_interval) == 0) {
      const auto* at = attention(il);
      if (!region(at != nullptr ? at->k_cache : nullptr, kv_bytes, "K cache",
                  true) ||
          !region(at != nullptr ? at->v_cache : nullptr, kv_bytes, "V cache",
                  true)) {
        return 0;
      }
      // Serialize only unpooled rows, in chronological order. The physical
      // ring may wrap, and a destination session may have another capacity.
      if (session == nullptr) {
        if (!region(nullptr, index_rows * index_row_bytes, "indexer keys",
                    false))
          return 0;
      } else {
        const auto first = index_begin & (session->index_capacity_ - 1);
        const auto tail =
            std::min(index_rows, session->index_capacity_ - first);
        if (!region(at->index_k + std::size_t{first} * h.indexer_head_dim,
                    tail * index_row_bytes, "indexer tail", false) ||
            !region(at->index_k, (index_rows - tail) * index_row_bytes,
                    "indexer wrap", false))
          return 0;
      }
      if (!region(at != nullptr ? at->block_k : nullptr, block_bytes,
                  "pooled block keys", false))
        return 0;
    }
  }
  // Extra loop passes own their QSA K/V, indexer rows and pooled blocks.
  for (std::uint32_t p = 0; p + 1 < h.loop_passes; ++p) {
    for (std::uint32_t il = h.loop_core_start;
         il < h.loop_core_start + LoopAdapter::kCoreSteps && il < h.num_layers;
         ++il) {
      if (((il + 1) % h.full_attention_interval) != 0)
        continue;
      const auto* at = session != nullptr && p < session->loop_attention_.size()
                           ? &session->loop_attention_[p][il]
                           : nullptr;
      if (!region(at != nullptr ? at->k_cache : nullptr, kv_bytes,
                  "pass K cache", true) ||
          !region(at != nullptr ? at->v_cache : nullptr, kv_bytes,
                  "pass V cache", true)) {
        return 0;
      }
      if (at == nullptr) {
        if (!region(nullptr, index_rows * index_row_bytes, "pass indexer keys",
                    false))
          return 0;
      } else {
        const auto first = index_begin & (session->index_capacity_ - 1);
        const auto tail =
            std::min(index_rows, session->index_capacity_ - first);
        if (!region(at->index_k + std::size_t{first} * h.indexer_head_dim,
                    tail * index_row_bytes, "pass indexer tail", false) ||
            !region(at->index_k, (index_rows - tail) * index_row_bytes,
                    "pass indexer wrap", false))
          return 0;
      }
      if (!region(at != nullptr ? at->block_k : nullptr, block_bytes,
                  "pass pooled block keys", false))
        return 0;
    }
  }
  if (h.has_mtp != 0) {
    const auto* mtp = session != nullptr ? &session->mtp_ : nullptr;
    const std::uint32_t begin = h.mtp_blocks * h.compress_ratio;
    const std::uint32_t rows = h.mtp_position - begin;
    if (session == nullptr) {
      if (!region(nullptr, rows * index_row_bytes, "draft indexer keys", false))
        return 0;
    } else {
      const auto first = begin & (session->index_capacity_ - 1);
      const auto tail = std::min(rows, session->index_capacity_ - first);
      if (!region(mtp->index_k + std::size_t{first} * h.indexer_head_dim,
                  tail * index_row_bytes, "draft indexer tail", false) ||
          !region(mtp->index_k, (rows - tail) * index_row_bytes,
                  "draft indexer wrap", false))
        return 0;
    }
    if (!region(
            mtp ? mtp->block_k : nullptr,
            std::uint64_t{h.mtp_blocks} * h.indexer_head_dim * sizeof(__half),
            "draft pooled keys", false))
      return 0;
    const std::uint64_t mtp_kv_bytes =
        std::uint64_t{h.mtp_position} * h.kv_row * sizeof(__half);
    if (!region(mtp != nullptr ? mtp->k_cache : nullptr, mtp_kv_bytes,
                "draft K cache", false) ||
        !region(mtp != nullptr ? mtp->v_cache : nullptr, mtp_kv_bytes,
                "draft V cache", false) ||
        !region(mtp != nullptr ? mtp->h : nullptr,
                std::uint64_t{h.hc_dim} * sizeof(float), "draft residual",
                false) ||
        !region(mtp != nullptr ? mtp->target_hidden : nullptr,
                std::uint64_t{h.hidden_rows} * h.hc_dim * sizeof(float),
                "kept trunk rows", false)) {
      return 0;
    }
  }
  return offset +
         std::uint64_t{h.image_count} * sizeof(qwen::vision::ImageGrid);
}

std::uint64_t Executor::SnapshotBytes(const Session& session,
                                      std::uint32_t hidden_rows) const {
  SnapshotHeader h = MakeSnapshotHeader(config(), session.mtp_enabled_, session,
                                        model_->loop());
  h.blocks = session.blocks_;
  h.mtp_blocks = session.mtp_.blocks;
  h.mtp_position = session.mtp_.position;
  h.hidden_rows = hidden_rows;
  return WalkSnapshot(
      h, nullptr, [](void*, std::uint64_t, std::uint64_t, const char*, bool) {
        return true;
      });
}

bool Executor::SaveSnapshot(const Session& session, std::uint32_t hidden_rows,
                            std::span<std::uint8_t> payload,
                            std::string* error_msg,
                            std::promise<void>* release) const {
  if (!UsePrimaryStream(error_msg)) {
    return false;
  }
  if (session.owner_ != this) {
    AssignError(error_msg, "session belongs to another executor");
    return false;
  }
  if (session.spec_tokens_ != 0) {
    AssignError(error_msg,
                "snapshot with a pending speculative batch; roll back first");
    return false;
  }
  if (hidden_rows > session.position_ ||
      hidden_rows > options_.max_speculative) {
    AssignError(error_msg, "kept trunk rows exceed the position or batch");
    return false;
  }
  SnapshotHeader h = MakeSnapshotHeader(config(), session.mtp_enabled_, session,
                                        model_->loop());
  h.blocks = session.blocks_;
  h.mtp_blocks = session.mtp_.blocks;
  h.mtp_position = session.mtp_.position;
  h.hidden_rows = hidden_rows;
  h.ngram_prev = session.ngram_.prev;
  h.payload_bytes = SnapshotBytes(session, hidden_rows);
  if (payload.size() != h.payload_bytes) {
    AssignError(error_msg, "snapshot buffer size does not match the payload");
    return false;
  }
  gufo::hip::SnapshotTransfer transfer;
  std::memcpy(payload.data(), &h, sizeof(h));
  const auto grid_bytes =
      std::size_t{h.image_count} * sizeof(qwen::vision::ImageGrid);
  if (grid_bytes != 0) {
    std::memcpy(payload.data() + payload.size() - grid_bytes,
                session.VisionLayout().images.data(), grid_bytes);
  }
  // TTFT anatomy probe (temporary): regions copied and per-region cost.
  static const bool s_dbg = std::getenv("GUFO_TTFT_DEBUG") != nullptr;
  const auto t_walk = std::chrono::steady_clock::now();
  // The replay lands on stream_ while the copies run on their own stream, so
  // without this drain the payload holds the pre-replay recurrent state. Only
  // a session with chained rows owes that drain: a frozen peer is captured
  // while another thread's graph holds stream_, where both the replay and the
  // sync would invalidate the capture.
  if (session.gdn_chain_rows_ != 0) {
    MaterializeGdn(session);
    if (!Check(hipStreamSynchronize(stream_), "snapshot drain", error_msg)) {
      return false;
    }
  }
  std::size_t regions = 0;
  bool walked = false;
  if (release == nullptr) {
    walked =
        WalkSnapshot(h, &session,
                     [&](void* device, std::uint64_t offset,
                         std::uint64_t bytes, const char*, bool) {
                       if (!session.CheckCancellation(error_msg))
                         return false;
                       transfer.Copy(payload.data() + offset, device, bytes);
                       ++regions;
                       return true;
                     }) != 0;
  } else {
    // Split-phase capture: copy the mutable regions (GDN conv and recurrent
    // state, PLE history, pooled keys, draft caches) first, make them
    // host-visible, then release the request for its next pass. The
    // append-only caches hold rows the request cannot overwrite.
    auto walk_pass = [&](bool append_only_pass) {
      return WalkSnapshot(
          h, &session,
          [&](void* device, std::uint64_t offset, std::uint64_t bytes,
              const char*, bool append_only) {
            if (append_only != append_only_pass)
              return true;
            if (!session.CheckCancellation(error_msg))
              return false;
            transfer.Stage(payload.data() + offset, device, bytes);
            ++regions;
            return true;
          });
    };
    const std::size_t first = walk_pass(false);
    transfer.Flush();
    try {
      release->set_value();
    } catch (const std::future_error&) {
    }
    const std::size_t second = first != 0 ? walk_pass(true) : 0;
    transfer.Flush();
    walked = first != 0 && second != 0;
  }
  if (s_dbg) {
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t_walk)
                          .count();
    std::fprintf(stderr, "[ttft-walk] regions=%zu ms=%.1f ms/region=%.2f\n",
                 regions, ms, regions ? ms / double(regions) : 0.0);
  }
  return walked;
}

bool Executor::RestoreSnapshot(Session& session,
                               std::span<const std::uint8_t> payload,
                               SnapshotInfo* info, std::string* error_msg,
                               std::uint32_t next_drafts,
                               bool reuse_resident_rows) const {
  if (!UsePrimaryStream(error_msg)) {
    return false;
  }
  if (session.owner_ != this) {
    AssignError(error_msg, "session belongs to another executor");
    return false;
  }
  if (payload.size() < sizeof(SnapshotHeader)) {
    AssignError(error_msg, "snapshot payload is truncated");
    return false;
  }
  SnapshotHeader h{};
  std::memcpy(&h, payload.data(), sizeof(h));
  const SnapshotHeader mine = MakeSnapshotHeader(config(), session.mtp_enabled_,
                                                 session, model_->loop());
  if (!SameGeometry(h, mine)) {
    AssignError(error_msg, "snapshot was taken with another model geometry");
    return false;
  }
  const std::uint32_t max_blocks =
      h.compress_ratio == 0 ? 0 : h.position / h.compress_ratio;
  if (h.image_count > 256 || h.position == 0 ||
      h.position > session.max_context_ || h.blocks > max_blocks ||
      h.mtp_position > h.position ||
      h.mtp_blocks > h.mtp_position / h.compress_ratio ||
      h.mtp_position - h.mtp_blocks * h.compress_ratio >
          session.index_capacity_ ||
      h.hidden_rows > h.position || h.hidden_rows > options_.max_speculative ||
      (h.has_mtp == 0 && (h.mtp_position != 0 || h.hidden_rows != 0))) {
    // Carry the header and session bounds: a poisoned checkpoint fails every
    // restore of its prefix, and the values say which bound diverged.
    AssignError(error_msg,
                std::string("snapshot positions do not fit this session: ") +
                    "position=" + std::to_string(h.position) +
                    " blocks=" + std::to_string(h.blocks) +
                    " max_blocks=" + std::to_string(max_blocks) +
                    " mtp_position=" + std::to_string(h.mtp_position) +
                    " mtp_blocks=" + std::to_string(h.mtp_blocks) +
                    " hidden_rows=" + std::to_string(h.hidden_rows) +
                    " image_count=" + std::to_string(h.image_count) +
                    " context=" + std::to_string(session.max_context_) +
                    " ring=" + std::to_string(session.index_capacity_) +
                    " max_spec=" + std::to_string(options_.max_speculative));
    return false;
  }
  if (h.position - h.blocks * h.compress_ratio > session.index_capacity_) {
    AssignError(
        error_msg,
        std::string("unpooled indexer rows exceed the ring capacity: ") +
            "rows=" + std::to_string(h.position - h.blocks * h.compress_ratio) +
            " ring=" + std::to_string(session.index_capacity_));
    return false;
  }
  if (h.payload_bytes != payload.size() ||
      WalkSnapshot(h, nullptr,
                   [](void*, std::uint64_t, std::uint64_t, const char*, bool) {
                     return true;
                   }) != payload.size()) {
    AssignError(error_msg, "snapshot payload size does not match its header");
    return false;
  }
  qwen::vision::RopeLayout layout;
  layout.images.resize(h.image_count);
  const auto grid_bytes =
      layout.images.size() * sizeof(qwen::vision::ImageGrid);
  if (grid_bytes != 0) {
    std::memcpy(layout.images.data(),
                payload.data() + payload.size() - grid_bytes, grid_bytes);
  }
  try {
    layout.Validate(session.max_context_);
  } catch (const std::exception& e) {
    AssignError(error_msg, e.what());
    return false;
  }
  if (!layout.images.empty() &&
      layout.Prefix(h.position) != session.VisionLayout().Prefix(h.position)) {
    AssignError(error_msg,
                "image snapshot layout does not match its prompt attachment");
    return false;
  }
  if (layout.images.empty())
    session.ConfigureVision(nullptr, nullptr, stream_);
  // The trunk K/V rows a session wrote at their own positions stay valid while
  // it holds the snapshot's lineage: decode only appends, so a row is rewritten
  // solely after a reset, a restore or a truncated sync.
  const bool reuse_resident = reuse_resident_rows &&
                              session.spec_tokens_ == 0 &&
                              session.position_ >= h.position;
  // The session's queued work targets buffers the copies overwrite.
  if (!Check(hipStreamSynchronize(stream_), "restore drain", error_msg)) {
    return false;
  }
  // Every live state region is overwritten below. Retain only scratch that
  // the restored operation can use; this never allocates new rollback rows.
  // Explicit reset and failed restoration still release all scratch. With
  // Tuning::keep_rollback_rows the rows stay (they are scratch the next
  // verify rewrites), so the session's recorded graphs remain valid.
  if (!Tune().keep_rollback_rows) {
    const auto remaining = session.max_context_ - h.position;
    session.TrimRollback(std::min({next_drafts, options_.max_speculative - 1,
                                   remaining ? remaining - 1 : 0}));
  }
  // The restore rewrites the recurrent state, so any chain it replaces is
  // gone: the ring starts empty over the restored rows.
  session.gdn_chain_rows_ = 0;
  // Queue every region copy on a dedicated stream and wait once. One blocking
  // copy per region serializes the walk and caps the transfer at a third of its
  // throughput (measured on this host: 24 regions x 7 MiB, 6.58 ms -> 2.32 ms).
  hipStream_t restore = nullptr;
  if (!Check(hipStreamCreateWithFlags(&restore, hipStreamNonBlocking),
             "restore stream", error_msg)) {
    return false;
  }
  const auto staged = WalkSnapshot(
      h, &session,
      [&](void* device, std::uint64_t offset, std::uint64_t bytes,
          const char* what, bool append_only) {
        if (!session.CheckCancellation(error_msg))
          return false;
        if (append_only && reuse_resident)
          return true;
        return Check(hipMemcpyAsync(device, payload.data() + offset, bytes,
                                    hipMemcpyHostToDevice, restore),
                     what, error_msg);
      });
  const auto drained = hipStreamSynchronize(restore);
  (void)hipStreamDestroy(restore);
  if (staged == 0 || !Check(drained, "restore flush", error_msg)) {
    session.Reset();
    return false;
  }
  session.RestoreVisionLayout(layout, stream_);
  session.position_ = h.position;
  session.blocks_ = h.blocks;
  session.mtp_.position = h.mtp_position;
  session.mtp_.blocks = h.mtp_blocks;
  session.spec_base_ = h.position;
  session.spec_tokens_ = 0;
  session.ngram_.prev = h.ngram_prev;
  if (info != nullptr) {
    info->position = h.position;
    info->hidden_rows = h.hidden_rows;
    info->reused_rows = reuse_resident;
  }
  return true;
}

bool Executor::GreedyMtpPredictions(std::span<ArgmaxCandidate> predictions,
                                    const sampling::SamplerState& sampler,
                                    std::span<const std::int32_t> drafts,
                                    std::string* error_msg,
                                    bool next_anchor) const {
  const auto rows = predictions.size();
  if (next_anchor &&
      (rows > 3 || !sampler.config().can_use_unmodified_argmax())) {
    AssignError(error_msg, "invalid greedy frontier selection");
    return false;
  }
  if (rows > 7 && rows < wide_rows_ && drafts.size() == rows &&
      selected_logits_ != nullptr) {
    // A wide copy verification: rows of at most seven at a time, each with
    // the penalty history of the drafts before it.
    const float* logits = selected_logits_;
    auto tentative = sampler;
    bool ok = true;
    for (std::size_t first = 0; ok && first < rows; first += 7) {
      const auto count = std::min<std::size_t>(7, rows - first);
      selected_logits_ = logits + first * config().vocab_size;
      ok = GreedyMtpPredictions(predictions.subspan(first, count), tentative,
                                drafts.subspan(first, count), error_msg);
      for (std::size_t i = first; ok && i < first + count; ++i)
        tentative.Accept(static_cast<sampling::TokenId>(drafts[i]));
    }
    selected_logits_ = logits;
    return ok;
  }
  if (rows == 0 || rows > options_.max_logit_rows || rows > 7 ||
      drafts.size() + (next_anchor ? 1 : 0) != rows || s_.mtp_ids == nullptr) {
    AssignError(error_msg, "invalid greedy MTP verification request");
    return false;
  }
  // Proposal selection has finished. Its two ID buffers and argmax scratch
  // can be reused until the next draft head overwrites them.
  const auto vocab = config().vocab_size;
  // Keep the host upload alive until the final stream synchronization. This
  // workspace is shared, never part of a session or its persistent snapshot.
  std::vector<sampling::TokenPenalty> penalties;
  if (sampler.config().penalties_enabled()) {
    penalties.reserve(rows * (sampler.penalties().size() + rows));
    // shortcut: no grammar constraints in this fork, so the sampler itself is
    // the tentative penalty state.
    auto tentative = sampler;
    GreedyPenaltyRows batch{};
    for (std::size_t row = 0; row < rows; ++row) {
      const auto counts = tentative.penalties();
      penalties.insert(penalties.end(), counts.begin(), counts.end());
      batch.offsets[row + 1] = static_cast<std::uint32_t>(penalties.size());
      if (row + 1 < rows)
        tentative.Accept(static_cast<sampling::TokenId>(drafts[row]));
    }
    if (penalties.size() > verification_penalty_capacity_) {
      const auto capacity =
          std::max(penalties.size(), 2 * verification_penalty_capacity_);
      sampling::TokenPenalty* allocated = nullptr;
      if (!Check(hipMalloc(&allocated, capacity * sizeof(*allocated)),
                 "verification penalty allocation", error_msg))
        return false;
      (void)hipFree(verification_penalties_);
      verification_penalties_ = allocated;
      verification_penalty_capacity_ = capacity;
    }
    batch.penalties = verification_penalties_;
    if (!penalties.empty() &&
        !Check(hipMemcpyAsync(verification_penalties_, penalties.data(),
                              penalties.size() * sizeof(penalties.front()),
                              hipMemcpyHostToDevice, stream_),
               "verification penalty upload", error_msg))
      return false;
    const auto& config = sampler.config();
    PenalizedArgmax(
        VerificationLogits(), batch, config.repeat_penalty,
        config.frequency_penalty, config.presence_penalty,
        reinterpret_cast<PenaltyArgmaxCandidate*>(s_.mtp_scratch_ids),
        s_.mtp_argmax, rows, vocab, stream_);
  } else {
    gufo::hip::LaunchBatchedGPUArgmax(
        VerificationLogits(), s_.mtp_ids, rows, vocab,
        {reinterpret_cast<float*>(s_.mtp_scratch_ids),
         MtpCandidateWorkspaceSize(vocab)},
        stream_);
    // The shared-verification gather writes the argmaxes straight into
    // pinned host memory; the host copies them after the drain.
    const bool direct = greedy_mapped_ != nullptr && !capturing_;
    GatherArgmaxCandidates(VerificationLogits(), s_.mtp_ids,
                           direct ? greedy_mapped_ : s_.mtp_argmax,
                           static_cast<std::uint32_t>(rows), vocab, stream_);
    if (direct) {
      if (!Check(hipStreamSynchronize(stream_), "greedy MTP verification",
                 error_msg)) {
        return false;
      }
      std::copy_n(greedy_host_, rows, predictions.data());
      return true;
    }
  }
  const bool copied = Check(
      hipMemcpyAsync(predictions.data(), s_.mtp_argmax,
                     predictions.size_bytes(), hipMemcpyDeviceToHost, stream_),
      "greedy MTP predictions download", error_msg);
  // Drain even after a failed download before releasing the upload source.
  const bool completed = Check(hipStreamSynchronize(stream_),
                               "greedy MTP verification", error_msg);
  return copied && completed;
}

bool Executor::DownloadVerification(std::uint32_t rows, float* logits,
                                    std::string* error_msg) const {
  if (rows == 0 || rows > options_.max_logit_rows || logits == nullptr) {
    AssignError(error_msg, "invalid verification row download");
    return false;
  }
  const std::size_t count =
      static_cast<std::size_t>(rows) * config().vocab_size;
  if (!CopyPinned(VerificationLogits(), logits_host_, count * sizeof(float),
                  hipMemcpyDeviceToHost, stream_, "verification rows download",
                  error_msg) ||
      !Check(hipStreamSynchronize(stream_), "verification rows", error_msg)) {
    return false;
  }
  std::copy_n(logits_host_, count, logits);
  return true;
}

bool Executor::VerifyCandidates(std::span<MtpCandidateLogits> rows,
                                std::string* error_msg) const {
  if (rows.empty() || rows.size() > options_.max_logit_rows ||
      s_.mtp_ids == nullptr || verify_candidates_host_ == nullptr) {
    AssignError(error_msg, "invalid verification candidate request");
    return false;
  }
  // The verified rows are still in the logits buffer, and the draft
  // selection buffers are free until the next draft head (see
  // GreedyMtpPredictions). Rows run one after another on the stream.
  const auto vocab = config().vocab_size;
  if (verify_candidates_ready_ == rows.size()) {
    // The verify pass selected and downloaded these lists in its own graph
    // and has synchronized since.
    verify_candidates_ready_ = 0;
    for (std::size_t r = 0; r < rows.size(); ++r) {
      rows[r] = verify_candidates_host_[r];
      rows[r].size = std::min<std::size_t>(vocab, kMtpCandidates);
    }
    return true;
  }
  const auto bytes =
      offsetof(MtpCandidateLogits, logits) + kMtpCandidates * sizeof(float);
  for (std::size_t r = 0; r < rows.size(); ++r) {
    MtpTopCandidates(VerificationLogits() + r * vocab, s_.mtp_ids,
                     s_.mtp_scratch_ids, s_.mtp_scores, vocab, stream_);
    if (!CopyPinned(s_.mtp_ids, verify_candidates_host_ + r, bytes,
                    hipMemcpyDeviceToHost, stream_,
                    "verification candidates download", error_msg)) {
      return false;
    }
  }
  if (!Wait("verification candidates", error_msg)) {
    return false;
  }
  for (std::size_t r = 0; r < rows.size(); ++r) {
    rows[r] = verify_candidates_host_[r];
    rows[r].size = std::min<std::size_t>(vocab, kMtpCandidates);
  }
  return true;
}

bool Executor::MtpForward(Session& session,
                          std::span<const std::int32_t> tokens,
                          std::int32_t hidden_row, MtpOutput output,
                          std::string* error_msg,
                          const float* hidden_source) const {
  verify_candidates_ready_ = 0;
  DropReadyQ8();
  const auto n = static_cast<std::uint32_t>(tokens.size());
  if (session.owner_ != this ||
      std::any_of(tokens.begin(), tokens.end(), [&](auto t) {
        return t < 0 || static_cast<std::uint32_t>(t) >= config().vocab_size;
      })) {
    AssignError(error_msg, "invalid MTP session or token");
    return false;
  }
  if (!session.CheckCancellation(error_msg))
    return false;
  if (!session.mtp_enabled_) {
    AssignError(error_msg, "no MTP block loaded");
    return false;
  }

  if (n == 0 || n > options_.max_batch || (hidden_row < 0 && n != 1) ||
      (hidden_row >= 0 &&
       static_cast<std::uint32_t>(hidden_row) + n >
           (hidden_source
                ? options_.max_batch
                : std::max(options_.max_speculative, max_copy_rows())))) {
    AssignError(error_msg, "MTP batch outside the kept hidden rows");
    return false;
  }
  if (output.trace != nullptr &&
      !output.trace->Valid(config().hidden_size, config().HcDim())) {
    AssignError(error_msg, "invalid MTP trace destinations");
    return false;
  }
  if (output.kv_only &&
      (hidden_row < 0 || output.token != nullptr ||
       output.candidates != nullptr || output.trace != nullptr)) {
    AssignError(error_msg,
                "MTP cache-only forward requires a known hidden row and no "
                "outputs");
    return false;
  }
  const std::uint32_t pos = session.mtp_.position;
  if (pos + n > session.max_context_) {
    AssignError(error_msg, "MTP context is full");
    return false;
  }
  ++session.mutation_epoch_;
  std::copy(tokens.begin(), tokens.end(), tokens_host_);
  control_host_->position = session.position_;
  control_host_->blocks = session.blocks_;
  control_host_->mtp_position = pos;
  control_host_->hidden_row = hidden_row;
  control_host_->mtp_blocks = session.mtp_.blocks;
  const auto& c = config();
  const bool sparse = pos + n > c.indexer_top_k;
  const auto complete = (pos + n) / c.compress_ratio;
  const auto pool = sparse ? complete - session.mtp_.blocks : 0;
  const auto graph_pool = n / c.compress_ratio + 1;
  const bool graph = output.trace == nullptr && hidden_source == nullptr &&
                     n <= kVecBatch && pool <= graph_pool &&
                     pos + 1 >= session.VisionLayout().PrefixLength();
  // Captured graphs bake in the head; key on the one this draft reads.
  const bool subset = UseDraftSubset(session, output.draft_subset) &&
                      (output.token != nullptr || output.candidates != nullptr);
  const std::uint64_t key =
      static_cast<std::uint64_t>(n) |
      (static_cast<std::uint64_t>(hidden_row < 0) << 32) |
      (std::uint64_t{1} << 40) |
      (std::uint64_t{output.token != nullptr} << 41) |
      (std::uint64_t{output.candidates != nullptr} << 43) |
      (std::uint64_t{sparse} << 44) | (std::uint64_t{output.kv_only} << 45) |
      (std::uint64_t{subset} << 46);
  const auto body = [&] {
    return MtpBody(session, n, pos, output.token != nullptr,
                   output.candidates != nullptr, error_msg,
                   graph ? graph_pool : pool, hidden_source, output.trace,
                   output.kv_only, subset);
  };
  // With Tuning::flag_waits a draft step waits on a completion flag instead
  // of synchronizing the stream (see Wait).
  const bool flag_wait = graph && done_flag_ != nullptr;
  const bool traced = Tl().Enabled() && graph;
  if (traced) {
    Tl().Gpu(stream_, Timeline::kMtpBegin, n);
  }
  if (!Run(session, key, graph, body, error_msg, !flag_wait, flag_wait)) {
    return false;
  }
  if (traced) {
    Tl().Gpu(stream_, Timeline::kMtpEnd, n);
  }
  if (flag_wait && !WaitBumped("MTP forward", error_msg)) {
    return false;
  }
  if (traced) {
    Tl().Host(Timeline::kSynced);
  }
  if (output.token != nullptr) {
    *output.token = mtp_token_host_[0];
    if (output.confidence != nullptr)
      *output.confidence = std::bit_cast<float>(mtp_token_host_[1]);
  }
  if (output.candidates != nullptr) {
    *output.candidates = *mtp_candidates_host_;
  }
  session.mtp_.position = pos + n;
  if (sparse)
    session.mtp_.blocks = complete;
  return true;
}

bool Executor::MtpBody(Session& session, std::uint32_t n, std::uint32_t pos,
                       bool token, bool candidates, std::string* error_msg,
                       std::uint32_t pool_grid, const float* hidden_source,
                       MtpTrace* trace, bool kv_only, bool draft_subset) const {
  const Config& c = config();
  // The draft layer is stock: clear any trunk loop context so the attention
  // and GDN hooks treat it as a pass-0, unlooped layer.
  loop_layer_ = nullptr;
  loop_pass_ = 0;
  const DeviceLayer& l = model_->mtp();
  const std::uint32_t hc_dim = c.HcDim();
  const std::size_t final_row = static_cast<std::size_t>(n - 1) * hc_dim;
  const auto copy_trace = [&](const float* source,
                              std::span<float> destination) {
    return destination.empty() ||
           Check(hipMemcpyAsync(destination.data(), source,
                                destination.size_bytes(), hipMemcpyDeviceToHost,
                                stream_),
                 "MTP trace download", error_msg);
  };
  if (!CopyPinned(control_host_, session.control_, sizeof(Session::Control),
                  hipMemcpyHostToDevice, stream_, "control upload",
                  error_msg) ||
      !CopyPinned(tokens_host_, s_.tokens, n * sizeof(std::int32_t),
                  hipMemcpyHostToDevice, stream_, "token upload", error_msg)) {
    return false;
  }
  EmbedTokens(model_->token_embd().data, SmallType(model_->token_embd().type),
              s_.tokens, s_.mtp_embd, n, c.hidden_size, 1, stream_);
  // MTP embeds shifted token IDs. Visual information arrives in the trunk
  // hidden stream; image embeddings belong only to the target input.
  RmsNormRows(s_.mtp_embd, l.nextn_enorm.f32(), s_.mtp_embd, n, c.hidden_size,
              1, c.rms_eps, stream_);
  // The hidden input: kept trunk rows from `hidden_row`, or the block's
  // own carried residual.
  if (halo_mtp_ && hc_dim == kMtpHiddenNormDim && !hidden_source &&
      n <= kVecBatch) {
    // gfx1151: fuse the device-row select and the norm into one pass. The
    // intermediate s_.mtp_h copy is exact, so selecting then normalizing in
    // one kernel is bit-identical to MtpHidden followed by RmsNormRows.
    MtpHiddenNorm(session.mtp_.target_hidden, session.mtp_.h,
                  &session.control_->hidden_row, l.nextn_hnorm.f32(), s_.mtp_h,
                  n, c.rms_eps, stream_);
  } else {
    const float* hidden = s_.mtp_h;
    if (hidden_source && control_host_->hidden_row >= 0) {
      // Eager catch-up can normalize the trunk rows directly. Graphs use the
      // device-selected source below because their hidden-row index can change
      // on replay. Neither path modifies the trunk residual.
      hidden = hidden_source +
               static_cast<std::size_t>(control_host_->hidden_row) * hc_dim;
    } else {
      MtpHidden(hidden_source ? hidden_source : session.mtp_.target_hidden,
                session.mtp_.h, &session.control_->hidden_row, s_.mtp_h, n,
                hc_dim, stream_);
    }
    // Unlike the HC mixers, this normalization spans the complete HC * H row.
    RmsNormRows(hidden, l.nextn_hnorm.f32(), s_.mtp_h, n, hc_dim, 1, c.rms_eps,
                stream_);
  }
  if (trace && !copy_trace(s_.mtp_h + final_row, trace->normalized_hidden))
    return false;
  if (!Dense(l.nextn_fc_embedding, s_.mtp_embd, s_.mtp_eproj, n, error_msg) ||
      !Dense(l.nextn_fc_hidden, s_.mtp_h, s_.mtp_res, n * c.hc_count,
             error_msg)) {
    return false;
  }
  MtpAddEmbedding(s_.mtp_eproj, s_.mtp_res, n, c.hidden_size, c.hc_count,
                  stream_);
  if (trace && !copy_trace(s_.mtp_res + final_row, trace->fused))
    return false;
  Session::AttentionState attn;
  attn.rope = session.vision_input_.rope();
  attn.k_cache = session.mtp_.k_cache;
  attn.v_cache = session.mtp_.v_cache;
  attn.index_k = session.mtp_.index_k;
  attn.block_k = session.mtp_.block_k;
  // The draft block's attention runs at its own position.
  // Catch-up exports KV for every row but only carries its final residual.
  // Preserve that row's original query tile; earlier attention results
  // never contribute to the carried state.
  const bool last_only =
      !token && !candidates && n > 32 && control_host_->hidden_row >= 0;
  // Keep the final 128-column tile (and its predecessor for short tails).
  // At least 96 rows retain the wide mixer/projection arithmetic. Attention
  // still writes every KV/indexer row before the scratch view is narrowed.
  const auto skipped = last_only && n >= 224 ? (n - 96) / 128 * 128 : 0U;
  const bool cache_only = kv_only && !l.attn_qkv.empty();
  if (!HcMix(l.hc_attn, s_.mtp_res, false, s_.mixed,
             cache_only ? nullptr : s_.inject, n, error_msg)) {
    return false;
  }
  if (cache_only) {
    // Known trunk rows replace the predictor residual on the next forward.
    // Only K/V and pooled indexer keys survive this catch-up. Slice the
    // packed Q/gate/K/V weight without copying or changing its arithmetic.
    auto kv = l.attn_qkv;
    kv.data = static_cast<std::uint8_t*>(kv.data) +
              std::size_t{2} * c.AttentionQDim() * RowBytes(kv.type, kv.cols);
    kv.rows = 2 * c.AttentionKvDim();
    const auto capacity =
        IndexerCapacity(c, options_.max_batch, session.max_context_);
    if (!Dense(kv, s_.mixed, s_.qg, n, error_msg) ||
        !PrepareAttention(s_.qg, static_cast<std::uint32_t>(kv.rows), nullptr,
                          l.attn_k_norm.f32(), nullptr, nullptr, attn.k_cache,
                          attn.v_cache, n, 0, c.num_kv_heads, c.head_dim,
                          c.rotary_dim, &session.control_->mtp_position,
                          c.rope_theta, c.rms_eps, stream_, attn.rope) ||
        !Dense(l.indexer_k, s_.mixed, s_.ik, n, error_msg)) {
      AssignError(error_msg, "MTP cache projection failed");
      return false;
    }
    StoreRows(s_.ik, attn.index_k, n, c.indexer_head_dim,
              &session.control_->mtp_position, capacity, stream_);
    if (pos + n > c.indexer_top_k) {
      PoolIndexerBlocks(attn.index_k, l.indexer_k_norm.f32(), attn.block_k,
                        &session.control_->mtp_blocks,
                        &session.control_->mtp_position, n, pool_grid,
                        c.compress_ratio, c.indexer_head_dim, c.rotary_dim,
                        c.rope_theta, c.rms_eps, capacity, stream_, attn.rope);
    }
    return true;
  }
  if (!Attention(l, attn, s_.mixed, s_.block_out, n,
                 &session.control_->mtp_position, &session.control_->mtp_blocks,
                 pos, pool_grid, session.max_context_,
                 pos + n > c.indexer_top_k, error_msg, last_only, false,
                 skipped == 0)) {
    return false;
  }
  struct RestoreScratch {
    const Executor* executor;
    Scratch scratch;
    bool changed;
    ~RestoreScratch() {
      if (changed)
        executor->UseScratch(scratch);
    }
  } restore{this, s_, skipped != 0};
  const auto tail_rows = n - skipped;
  const auto tail_last = static_cast<std::size_t>(tail_rows - 1) * hc_dim;
  if (skipped != 0) {
    auto tail = RowScratch(s_, skipped);
    // Keep the producer's inject stride: it may use vectorized partials or
    // a single quantized projection rather than RowScratch's scalar layout.
    tail.inject = s_.inject + static_cast<std::size_t>(skipped) * c.hc_count *
                                  inject_parts_;
    UseScratch(tail);
    if (!Dense(l.attn_out, s_.ctx, s_.block_out, tail_rows, error_msg))
      return false;
  }
  // A trace reads the residual before the mixer, so only an untraced pass
  // may fold this combine into the mixer's launch.
  Combine(s_.mtp_res, l.hc_ffn.norm.f32(), tail_rows, nullptr,
          trace == nullptr ? &l.hc_ffn : nullptr);
  if (trace && !copy_trace(s_.mtp_res + tail_last, trace->attention))
    return false;
  if (!session.CheckCancellation(error_msg))
    return false;
  if (!HcMix(l.hc_ffn, s_.mtp_res, true, s_.mixed, s_.inject, tail_rows,
             error_msg) ||
      (trace && !copy_trace(s_.mixed + static_cast<std::size_t>(tail_rows - 1) *
                                           c.hidden_size,
                            trace->ffn_input)) ||
      !Moe(l, s_.mixed, s_.block_out, tail_rows, error_msg, last_only)) {
    return false;
  }
  Combine(s_.mtp_res, nullptr, tail_rows);
  if (trace &&
      !copy_trace(s_.block_out +
                      static_cast<std::size_t>(tail_rows - 1) * c.hidden_size,
                  trace->ffn_output))
    return false;
  if (trace && !copy_trace(s_.mtp_res + tail_last, trace->hidden))
    return false;
  if (trace && !trace->head.empty()) {
    if (!HcMix(l.nextn_head, s_.mtp_res + tail_last, false, s_.mixed, nullptr,
               1, error_msg) ||
        !copy_trace(s_.mixed, trace->head))
      return false;
  }
  const float* last = s_.mtp_res + tail_last;
  if (!CopyFloats(last, session.mtp_.h, hc_dim, stream_, "MTP hidden carry",
                  error_msg)) {
    return false;
  }
  return (!token && !candidates) ||
         MtpHead(l.nextn_head, last, token, candidates,
                 draft_subset ? &session : nullptr, error_msg);
}

}  // namespace gufo::models::qwen38_flash_next::rocm
