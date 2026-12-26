#ifndef GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_EXECUTOR_HPP_
#define GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_EXECUTOR_HPP_

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "src/core/session_mode.hpp"
#include "src/models/qwen/hip/ops/token.hpp"
#include "src/models/qwen/vision/device_input.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/blaslt.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/device_model.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "src/models/qwen38_flash_next/lptune.hpp"
#include "src/models/qwen38_flash_next/mtp_sampling.hpp"
#include "src/models/qwen38_flash_next/ngram.hpp"
#include "src/models/qwen38_flash_next/npu_retry.hpp"

namespace gufo::models::qwen38_flash_next::rocm {

class Executor;
struct ArgmaxCandidate;
struct SnapshotHeader;

/// xn_half rows leave 128 halves per token so the mixer's four whole-4KiB
/// streams land on separate L2 sets when the next mixer gathers 64 columns
/// at a time (1.55 -> 1.21 ms at 4,096 tokens); only the widths whose
/// combine fast path reads the pitched rows.
inline std::size_t XnHalfPad(const Config& c) noexcept {
  return c.hc_count == 4 && c.hidden_size % 128 == 0 && c.hidden_size <= 2560
             ? 128
             : 0;
}

/// Per-sequence state on the device: recurrent SSM state, KV and indexer
/// caches, PLE conv history, plus the host-side n-gram window. A
/// speculative forward additionally keeps per-token snapshots of every
/// recurrent buffer so the batch can be cut back to its accepted prefix.
class Session {
public:
  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  [[nodiscard]] bool mtp_enabled() const noexcept { return mtp_enabled_; }
  /// Host base of the pinned verify-frontier rows, or nullptr when this
  /// session has no mapped frontier (callers fall back to host staging).
  [[nodiscard]] float* pinned_frontier() const noexcept {
    return pinned_frontier_;
  }
  [[nodiscard]] std::uint32_t position() const noexcept { return position_; }
  [[nodiscard]] std::uint32_t max_context() const noexcept {
    return max_context_;
  }
  /// Drops every token; the next Forward starts at position 0.
  void Reset();
  void SetCancellationCheck(std::function<bool()> check);
  [[nodiscard]] bool CheckCancellation(std::string* error) const;
  [[nodiscard]] bool Cancelled() const noexcept { return cancelled_; }
  [[nodiscard]] std::uint64_t MutationEpoch() const noexcept {
    return mutation_epoch_;
  }
  [[nodiscard]] std::size_t AllocatedBytes() const noexcept;
  /// PLE rows this session has gathered, including prefetches, since creation.
  [[nodiscard]] NgramTotals NgramRowTotals() const noexcept {
    return ngram_counters_.Load();
  }
  void ConfigureVision(std::shared_ptr<const qwen::vision::Prompt> prompt,
                       std::shared_ptr<qwen::vision::Encoder> encoder,
                       hipStream_t stream);
  void PrepareVision(hipStream_t stream);
  void RestoreVisionLayout(const qwen::vision::RopeLayout& layout,
                           hipStream_t stream);
  [[nodiscard]] const qwen::vision::RopeLayout& VisionLayout() const noexcept {
    return vision_input_.layout();
  }

private:
  friend class Executor;
  Session() = default;

  struct LinearState {
    float* conv_state{nullptr};    ///< [kernel-1][channels]
    float* state{nullptr};         ///< [v_heads][d][d]
    RollbackRows conv_snapshots;   ///< [max_spec-1][kernel-1][channels]
    RollbackRows state_snapshots;  ///< [max_spec-1][v_heads][d][d]
    float* chain{nullptr};  ///< [kGdnChainSlots][chain row], the update ring
  };
  struct AttentionState {
    const qwen::vision::DeviceRope* rope{nullptr};
    __half* k_cache{nullptr};  ///< [max_context][kv_heads*d]
    __half* v_cache{nullptr};  ///< [max_context][kv_heads*d]
    float* index_k{nullptr};   ///< [index_capacity_][indexer_dim] raw ring
    __half* block_k{nullptr};  ///< [max_context/ratio][indexer_dim]
  };
  /// Per-launch values the kernels read from device memory, so a captured
  /// graph replays at any position.
  struct Control {
    std::uint32_t position;         ///< first position of the trunk batch
    std::uint32_t blocks;           ///< indexer blocks pooled so far
    std::uint32_t mtp_position;     ///< first position of the draft batch
    std::int32_t hidden_row;        ///< kept trunk row the draft reads, or -1
    std::uint32_t mtp_blocks;       ///< complete predictor indexer blocks
    std::uint32_t gdn_chain_rows;   ///< update rows the ring already holds
    std::uint32_t gdn_chain_flush;  ///< 0 chain, 1 flush after, 2 no chain
  };
  struct MtpState {
    __half* k_cache{nullptr};
    __half* v_cache{nullptr};
    float* index_k{nullptr};
    __half* block_k{nullptr};
    std::uint32_t blocks{0};
    float* h{nullptr};  ///< [hc_dim] wide residual handed to the next draft
    float* target_hidden{nullptr};  ///< last max_speculative trunk rows
    std::uint32_t position{0};
    bool residual_valid{false};
    /// The request's draft table (draft_vocab.hpp): kMtpDraftExtraRows
    /// output() rows and their token IDs, -1 for an empty slot.
    std::uint8_t* draft_rows{nullptr};
    std::int32_t* draft_ids{nullptr};
  };

  mutable bool cancelled_{false};
  std::uint64_t mutation_epoch_{0};
  const Executor* owner_{nullptr};
  qwen::vision::DeviceInput vision_input_;
  std::uint32_t max_context_{0};
  bool mtp_enabled_{false};
  std::uint32_t index_capacity_{0};  ///< power-of-two raw indexer ring rows
  std::uint32_t position_{0};
  std::vector<LinearState> linear_;
  std::vector<AttentionState> attention_;
  /// Loop passes 1..T-1 keep their own GDN recurrence and QSA KV/indexer
  /// state, indexed [pass-1][layer]; only core layers are populated.
  std::vector<std::vector<LinearState>> loop_linear_;
  std::vector<std::vector<AttentionState>> loop_attention_;
  float* ple_history_{nullptr};  ///< [PleConvHistory()][hc_dim]
  RollbackRows ple_snapshots_;   ///< [max_spec-1][PleConvHistory()][hc_dim]
  NgramHistory ngram_;
  std::vector<NgramHistory> ngram_snapshots_;
  // Prefetches count against the const session that will consume them.
  mutable NgramCounters ngram_counters_;
  std::uint32_t spec_base_{0};    ///< position before the speculative batch
  std::uint32_t spec_tokens_{0};  ///< tokens of the pending speculative batch
  MtpState mtp_;
  Control* control_{nullptr};
  std::uint32_t blocks_{0};                  ///< host shadow of Control::blocks
  mutable std::uint32_t gdn_chain_rows_{0};  ///< shadow of Control field
  /// Captured decode graphs by batch shape, and the shapes that ran eagerly
  /// once (the GEMM tier's arena must be grown before capture).
  std::unordered_map<std::uint64_t, hipGraphExec_t> graphs_;
  std::unordered_set<std::uint64_t> warmed_;
  std::vector<void*> allocations_;
  /// Pinned verify-frontier rows: host base plus the mapped device pointer.
  /// mapped_frontier_ stays null for the one-row fallback (never shared).
  float* pinned_frontier_{nullptr};
  float* mapped_frontier_{nullptr};
  std::size_t allocated_bytes_{0};
  std::size_t rollback_bytes_{0};
  std::function<bool()> is_cancelled_;
  std::vector<float*> rollback_allocations_;
  std::uint32_t rollback_depth_{0};
  void TrimRollback(std::uint32_t depth) noexcept;
};

/// Runs the trunk graph on the GPU for one session at a time. Buffers are
/// sized once for `max_batch` tokens; longer prompts are fed in chunks.
class Executor {
public:
  struct Options {
    std::uint32_t max_batch{1};
    /// Rows of logits (and hidden states) a Forward call may return.
    std::uint32_t max_logit_rows{1};
    /// Longest speculative batch; bounds the recurrent snapshot storage.
    std::uint32_t max_speculative{1};
    /// Optional draft vocabulary: token ids the MTP draft head may propose
    /// (it scores only these rows of the output head). Empty = every token.
    std::vector<std::int32_t> draft_vocab;
    /// Build the Q2_K head proxy the draft positions screen with (off = the
    /// draft reads the full Q8_0 head every step).
    bool head_proxy{true};
    /// DFlash2: the trunk layers whose features the drafter reads
    /// (Dflash2::TargetLayers; all 0: no drafter) and whether that feature
    /// is the layer's mixed read (else the hyper-connection stream mean).
    std::array<std::uint32_t, 5> dflash2_layers{};
    bool dflash2_mixed{false};
  };

  ~Executor();
  [[nodiscard]] hipStream_t stream() const noexcept { return primary_stream_; }
  Executor(const Executor&) = delete;
  Executor& operator=(const Executor&) = delete;

  [[nodiscard]] static std::unique_ptr<Executor> Create(
      const DeviceModel& model, NgramTable* ngram, Options options,
      std::string* error_msg = nullptr);

  [[nodiscard]] std::unique_ptr<Session> CreateSession(
      core::SessionMode mode, std::uint32_t max_context,
      std::string* error_msg = nullptr) const;
  [[nodiscard]] bool EnsureRollback(Session& session, std::uint32_t depth,
                                    std::string* error_msg) const;
  [[nodiscard]] std::size_t SessionBytes(
      core::SessionMode mode, std::uint32_t max_context,
      std::uint32_t rollback_depth) const noexcept;
  /// Bytes of the pinned verify frontier a speculative session allocates, or
  /// 0 when the frontier fast path does not apply.
  [[nodiscard]] std::size_t FrontierBytes() const noexcept;
  [[nodiscard]] std::size_t DeferredScratchBytes() const;

  /// L-REL-2: before an NPU prefill chunk, copies the state the chunk adds to
  /// (see npu_retry.hpp) into one executor-owned device buffer, allocated at
  /// the first call. The copy is enqueued on the stream the chunk runs on; its
  /// time is read afterwards by NpuRetryBackupMs without a new sync point.
  /// A failure to set up the buffer is remembered: later calls fail at once
  /// (retry stays off) and the runtime's sticky error is cleared.
  [[nodiscard]] bool SaveNpuRetryBackup(Session& session,
                                        std::string* error_msg) const;
  /// Puts that state back after a failed chunk of the same session. The copy
  /// is stream-ordered before the next Forward.
  [[nodiscard]] bool RestoreNpuRetryBackup(Session& session,
                                           std::string* error_msg) const;
  /// Device time of the last SaveNpuRetryBackup copy, once the chunk that
  /// followed it has synchronized; false if it is not available.
  [[nodiscard]] bool NpuRetryBackupMs(double* ms) const;
  /// Bytes of the backup buffer while allocated (0 before the first save and
  /// after the release).
  [[nodiscard]] std::size_t NpuRetryBackupAllocatedBytes() const noexcept {
    return retry_backup_.bytes();
  }
  /// Gives the buffer and events back once the NPU is off for the process.
  /// Drains the stream first; a no-op when nothing is allocated.
  void ReleaseNpuRetryBackup() const;

  enum class ForwardMode { kDecode, kVerify, kPrefill, kVerifyShared };

  /// Appends `tokens` (at most max_batch) to the session and returns the
  /// logits of the last `n_logits` tokens in `logits` (n_logits * vocab
  /// floats, host memory). A null `logits` keeps the rows on the GPU for
  /// verification. The final wide residual of those tokens stays on
  /// the device for MtpForward. kVerify permits Rollback (at most
  /// max_speculative rows). kPrefill uses consistent prompt arithmetic at
  /// every chunk width. A kPrefill call may name the `next` chunk of the same
  /// prompt: once its own n-gram rows have arrived it starts reading the
  /// next chunk's, so that read overlaps this chunk's layers. The rows are
  /// used only if the next batch has exactly those tokens.
  /// `verify_candidates` (kVerify with null logits): the pass also selects
  /// every row's candidate list for VerifyCandidates inside its own graph,
  /// saving the separate launch and synchronization afterwards.
  [[nodiscard]] bool Forward(Session& session,
                             std::span<const std::int32_t> tokens,
                             std::uint32_t n_logits, float* logits,
                             ForwardMode mode, std::string* error_msg,
                             bool verify_candidates = false,
                             std::span<const std::int32_t> next = {}) const;

  /// Layer boundaries for splitting a prefill pass into at most `groups`
  /// groups of about equal depth, never before the PLE layer has read its
  /// n-gram rows: its table read uses buffers a decode would reuse.
  [[nodiscard]] std::vector<std::uint32_t> LayerHookBoundaries(
      std::size_t groups) const;
  /// During kPrefill passes, after each layer in `after_layers` (ascending,
  /// from LayerHookBoundaries), call `between` with the pass's cross-layer
  /// rows parked and its deferred work set aside. `between` may decode other
  /// sessions; every layer of the pass keeps its unsplit arithmetic. An
  /// empty hook disables the split.
  void SetLayerHook(std::vector<std::uint32_t> after_layers,
                    std::function<void()> between) const {
    hook_layers_ = std::move(after_layers);
    hook_ = std::move(between);
  }

  struct BatchItem {
    Session* session;
    std::span<const std::int32_t> tokens;
    bool speculative;
  };
  /// Packs independent decode chains for shared projections. Every chain
  /// keeps its own recurrent/KV state and the decode arithmetic (<=8 rows).
  /// Logit rows remain in batch order until SelectBatchLogits is called.
  [[nodiscard]] bool ForwardBatch(std::span<const BatchItem> items,
                                  std::string* error_msg) const;
  [[nodiscard]] bool SelectBatchLogits(std::uint32_t offset, std::uint32_t rows,
                                       float* logits,
                                       std::string* error_msg) const;
  /// Rows a single session may verify at once when every proposal after the
  /// anchor is copied from its history, or 0 without MTP.
  static constexpr std::uint32_t kWideRows = 64;
  /// Rows one decode batch may carry at once: at or below this width every
  /// request keeps the decode-route bits of its own lone step, so batched
  /// and serial decode agree exactly (batch.cpp delegates here).
  static constexpr std::uint32_t kDecodeRows = 8;
  /// Every decode route, wide copy verification and batched MTP chains
  /// included, stays below this row of the shared scratch; a layer hook
  /// parks these rows of the prefill pass it interrupts.
  static constexpr std::uint32_t kHookParkedRows = kWideRows;
  [[nodiscard]] std::uint32_t max_copy_rows() const noexcept {
    return has_mtp() ? std::min({kWideRows, options_.max_batch, copy_rows_cap_})
                     : 0;
  }
  /// Caps max_copy_rows() before any session is created, so the wide
  /// rollback rows fit beside the sessions.
  void LimitCopyRows(std::uint32_t rows) noexcept { copy_rows_cap_ = rows; }
  /// Width of the shared (mapped pinned) verification frontier. Matches the
  /// decode batch width, so one greedy kVerifyShared pass fills it exactly.
  static constexpr std::uint32_t kMaxFrontierRows = 8;
  /// Caps the frontier rows before any session is created. The mapped pinned
  /// frontier is allocated only when a session's output head writes it.
  void LimitFrontierRows(std::uint32_t rows) noexcept {
    frontier_rows_cap_ = rows;
  }
  /// Verifies one MTP session's chain of 1..max_copy_rows() rows as
  /// consecutive decode-route segments of at most kDecodeRows rows: shared
  /// projections span the whole chain through the batch route, every
  /// per-item state kernel runs per segment, and Rollback restores the
  /// segment state. Logit rows stay in the batch buffer until
  /// SelectBatchLogits is called.
  [[nodiscard]] bool ForwardWide(Session& session,
                                 std::span<const std::int32_t> tokens,
                                 std::string* error_msg) const {
    const BatchItem item{&session, tokens, true};
    return ForwardBatchImpl(std::span(&item, 1), true, error_msg);
  }
  /// Moves kept trunk hidden row `row` to row 0 (the draft block caught up
  /// to it, so the rows before it are no longer needed).
  [[nodiscard]] bool KeepHiddenRow(Session& session, std::uint32_t row,
                                   std::string* error_msg) const;
  /// True when VerificationLogits() is this session's mapped pinned frontier,
  /// i.e. the last forward was a shared greedy verification.
  [[nodiscard]] bool SharedVerification(const Session& session) const noexcept {
    return session.mapped_frontier_ != nullptr &&
           selected_logits_ == session.mapped_frontier_;
  }

  /// Keeps the first `keep` (1..n) tokens of the last speculative batch and
  /// discards the rest. If `logits` is supplied, copies the kept frontier
  /// into it using the same synchronization as rollback.
  /// `defer_frontier`: the frontier row goes to a private pinned buffer and
  /// nothing is waited for; FinishFrontier later delivers it.
  [[nodiscard]] bool Rollback(Session& session, std::uint32_t keep,
                              std::string* error_msg, float* logits = nullptr,
                              bool defer_frontier = false) const;
  /// Completes a deferred frontier download (Rollback) into `logits`.
  [[nodiscard]] bool FinishFrontier(float* logits,
                                    std::string* error_msg) const;

  /// Runs the draft block over `tokens` (at most max_batch) at the session's
  /// MTP position. The hidden input of token i is the trunk residual of row
  /// `hidden_row + i` of the last Forward batch, or, with hidden_row < 0
  /// (single token), the draft block's own residual from the previous call.
  /// Only requested outputs are computed. Production requests a greedy
  /// token or compact candidate logits. Catch-up skips the output head
  /// when only the draft state is needed.
  struct MtpOutput {
    std::int32_t* token{nullptr};
    /// With `token`: the draft head's softmax probability of it.
    float* confidence{nullptr};
    MtpCandidateLogits* candidates{nullptr};
    MtpTrace* trace{nullptr};  ///< final-row diagnostic; disables graph capture
    /// Prefill needs only persistent KV. A subsequent full forward with
    /// known trunk hidden rows is required before heads/recursive proposals.
    bool kv_only{false};
    /// Draft through the small head (the output() prefix plus the
    /// session's draft table) when the model has one.
    bool draft_subset{false};
  };
  struct MtpHeadItem {
    Session* session;
    MtpOutput output;
  };
  struct MtpBatchItem {
    Session* session;
    std::span<const std::int32_t> tokens;
    std::int32_t hidden_row;
    /// Store only the persistent KV (see MtpOutput::kv_only).
    bool kv_only{false};
  };
  /// Copies output() rows `ids` into the session's draft table from slot
  /// `first` on. Enqueued on stream(); never during graph capture.
  [[nodiscard]] bool AppendDraftRows(Session& session, std::uint32_t first,
                                     std::span<const std::int32_t> ids,
                                     std::string* error_msg) const;
  /// Empties the session's draft table from slot `first` on.
  [[nodiscard]] bool ClearDraftRows(Session& session, std::uint32_t first,
                                    std::string* error_msg) const;
  /// Runs independent short predictor chains with shared projections and
  /// private attention caches, positions and carried hidden states.
  [[nodiscard]] bool MtpForwardBatch(std::span<const MtpBatchItem> items,
                                     std::string* error_msg) const;
  /// Projects each session's carried draft hidden state with shared weights.
  [[nodiscard]] bool MtpHeads(std::span<const MtpHeadItem> items,
                              std::string* error_msg) const;
  [[nodiscard]] bool MtpForward(Session& session,
                                std::span<const std::int32_t> tokens,
                                std::int32_t hidden_row, MtpOutput output,
                                std::string* error_msg,
                                const float* hidden_source = nullptr) const;
  /// Leading kept trunk rows, for independent predictor qualification.
  [[nodiscard]] bool CopyTrunkHidden(const Session& session,
                                     std::span<float> hidden,
                                     std::string* error_msg) const;

  /// Greedy verification keeps full logit rows on the GPU, including penalties.
  /// With next_anchor, predictions holds one row more than drafts: the final
  /// row predicts the token after the last draft (the next-cycle anchor).
  [[nodiscard]] bool GreedyMtpPredictions(
      std::span<ArgmaxCandidate> predictions,
      const sampling::SamplerState& sampler,
      std::span<const std::int32_t> drafts, std::string* error_msg,
      bool next_anchor = false) const;

  /// The top kMtpCandidates logits of each of the last forward's first
  /// rows.size() rows, selected on the GPU like the draft candidates. Lets
  /// sampled verification build exact target distributions without
  /// scanning full rows on the host (SamplerState::DistributionFromTop).
  [[nodiscard]] bool VerifyCandidates(std::span<MtpCandidateLogits> rows,
                                      std::string* error_msg) const;
  /// Copies the first `rows` logit rows of the last verify pass that kept
  /// them on the GPU (Forward with null logits) into `logits`. Valid until
  /// the next forward.
  [[nodiscard]] bool DownloadVerification(std::uint32_t rows, float* logits,
                                          std::string* error_msg) const;

  /// A session's complete context as one host byte payload: recurrent and
  /// PLE state, KV and indexer caches up to the position, and the draft
  /// block's caches plus the `hidden_rows` most recent kept trunk rows.
  /// The payload restores into any session of this executor whose context
  /// holds the position; the pending speculative batch must be empty.
  struct SnapshotInfo {
    std::uint32_t position{0};
    std::uint32_t hidden_rows{0};
    /// The restore kept the resident cache rows instead of copying them.
    bool reused_rows{false};
  };
  [[nodiscard]] std::uint64_t SnapshotBytes(const Session& session,
                                            std::uint32_t hidden_rows) const;
  [[nodiscard]] bool SaveSnapshot(const Session& session,
                                  std::uint32_t hidden_rows,
                                  std::span<std::uint8_t> payload,
                                  std::string* error_msg,
                                  std::promise<void>* release = nullptr) const;
  /// Reuse at most the rollback rows needed by the restored operation;
  /// restoration never grows scratch. Callers derive this bound from the
  /// restored policy (or the concrete verifier width in a diagnostic).
  /// `reuse_resident_rows` lets a session that still holds the payload's token
  /// prefix keep its appended caches instead of copying them back from host.
  [[nodiscard]] bool RestoreSnapshot(Session& session,
                                     std::span<const std::uint8_t> payload,
                                     SnapshotInfo* info, std::string* error_msg,
                                     std::uint32_t next_drafts = 0,
                                     bool reuse_resident_rows = false) const;

  /// Rewinds the draft block's own context.
  void MtpRewind(Session& session, std::uint32_t position) const noexcept {
    session.mtp_.position = position;
    session.mtp_.blocks =
        std::min(session.mtp_.blocks, position / config().compress_ratio);
  }
  [[nodiscard]] std::uint32_t MtpPosition(
      const Session& session) const noexcept {
    return session.mtp_.position;
  }

  [[nodiscard]] const Config& config() const noexcept {
    return model_->config();
  }
  [[nodiscard]] std::uint32_t max_batch() const noexcept {
    return options_.max_batch;
  }
  [[nodiscard]] std::uint32_t max_speculative() const noexcept {
    return options_.max_speculative;
  }
  [[nodiscard]] bool has_mtp() const noexcept { return model_->has_mtp(); }

  /// Target feature rows of the last pass (DFlash2): F16 [rows][5 x hidden].
  struct DflashRange {
    std::uint32_t first{0};  ///< pass row
    std::uint32_t rows{0};
    std::uint32_t row{0};  ///< buffer row
  };
  struct DflashFeatures {
    const _Float16* data{nullptr};
    std::array<DflashRange, 1> ranges{};
    std::uint32_t count{0};
    /// The buffer row of pass row `r`, or -1 when it was not captured.
    [[nodiscard]] std::int64_t Row(std::uint32_t r) const noexcept {
      for (std::uint32_t i = 0; i < count; ++i)
        if (r >= ranges[i].first && r < ranges[i].first + ranges[i].rows)
          return ranges[i].row + (r - ranges[i].first);
      return -1;
    }
  };
  /// A prompt pass keeps the rows of the drafter's context window
  /// (Dflash2::kWindow) ending at the pass.
  static constexpr std::uint32_t kDflashPrefillRows = 2048;
  [[nodiscard]] bool dflash2() const noexcept {
    return options_.dflash2_layers[0] != 0;
  }
  /// Whether speculative sessions are possible (MTP or DFlash2).
  [[nodiscard]] bool speculative() const noexcept {
    return has_mtp() || dflash2();
  }
  /// The last pass's features; a wide prompt pass keeps its last
  /// kDflashPrefillRows rows until overwritten, any other pass keeps rows
  /// [0, n) at the start of the small buffer so a graph replay writes them
  /// where the engine reads them.
  [[nodiscard]] DflashFeatures LastDflashFeatures() const noexcept {
    if (dflash_wide_last_)
      return dflash_last_[1];
    DflashFeatures f;
    f.data = dflash_small_;
    f.ranges[0] = {0, kWideRows, 0};
    f.count = 1;
    return f;
  }
  void ClearDflashFeatures() const noexcept {
    dflash_last_ = {};
    dflash_wide_last_ = false;
  }

  /// Reads the n-gram row waits blocked since the last drain (milliseconds and
  /// count); consumed by the TTFT probe only.
  void DrainPleWait(double* ms, std::uint32_t* n) const {
    *ms = ple_wait_ms_;
    *n = ple_waits_;
    ple_wait_ms_ = 0.0;
    ple_waits_ = 0;
  }

  /// One-shot LPTune edit of a session's live GDN recurrent state. Layers
  /// without state (the 10 full-attention trunk layers) are skipped;
  /// strength <= 0 or NaN is an exact no-op.
  bool ApplyLptune(Session& s, const LptuneWeights& weights, float strength,
                   std::string* error_msg) const;

private:
  Executor() = default;

  /// Visits every device region of a snapshot in payload order with
  /// (device pointer or null when sizing, payload offset, bytes, name).
  /// Returns the payload size, or 0 once a visit failed.
  template<typename Visit>
  static std::uint64_t WalkSnapshot(const SnapshotHeader& h,
                                    const Session* session, Visit&& visit);

  /// An activation batch quantized once for the decode GEMVs; `data` is
  /// null when the batch is wide enough for the tiled path.
  struct Q8Input {
    const float* x;
    const void* data;
    std::uint32_t n;
    std::uint32_t k;
  };
  bool Quantize(const float* x, std::uint32_t n_tokens, std::uint32_t k,
                Q8Input* q, std::string* error_msg) const;
  /// Q8_1 rows of a small-batch input that its producer kernel already
  /// wrote (byte-identical to Quantize's), or null.
  const void* ReadyQ8(const float* x, std::uint32_t n_tokens,
                      std::uint32_t k) const;
  /// Forgets the producer-written Q8_1 rows (their sources are rewritten).
  void DropReadyQ8() const;
  bool Dense(const DeviceTensor& w, const Q8Input& q, float* out,
             std::string* error_msg) const;
  bool Dense(const DeviceTensor& w, const float* x, float* out,
             std::uint32_t n_tokens, std::string* error_msg) const;
  /// out = (up . x) * silu(gate . x); s_.shexp_gate is scratch.
  /// With `down` (the projection that consumes the result), a wide batch
  /// leaves only that projection's staged input form (F16 rows in
  /// s_.x_half or the tiled Q8 layout in s_.x_q8t, registered in the input
  /// cache); `out` then holds the gate projection, not the result.
  bool GatedDense(const DeviceTensor& up, const DeviceTensor& gate,
                  const float* x, float* out, std::uint32_t n_tokens,
                  const DeviceTensor* down, std::string* error_msg) const;
  /// Adds one loop-adapter LoRA pair (x @ a^T) gated for `pass` @ b^T into
  /// the first `l.b.rows` floats of each `dst_row_stride`-strided dst row.
  /// Uses s_.lora_y / s_.lora_delta; the caller owns stream ordering.
  bool LoraAdd(const DeviceLoopLora& l, const float* x, float* dst,
               std::uint32_t n, std::uint32_t dst_row_stride,
               std::string* error_msg) const;
  /// Reuse or populate the F16 activation staging buffer.
  void PrepareHalfInput(const float* x, std::uint32_t rows,
                        std::uint32_t cols) const;
  /// Whether a wide dense Q8_0 projection takes the F16 WMMA GEMM.
  bool DenseF16Route(const DeviceTensor& w, std::uint32_t n_tokens) const;
  void RoutedHints(const DeviceTensor& w, std::uint32_t n_tokens) const;
  /// Reads the routing of the current batch back and derives the tile
  /// hints for its expert GEMMs (tiled batches only).
  bool RouteHints(std::uint32_t n_tokens, std::string* error_msg) const;
  /// Routed gate/up projections followed by SwiGLU.
  bool GatedExperts(const DeviceTensor& a, const DeviceTensor& b,
                    const float* x, const std::int32_t* ids, float* out,
                    std::uint32_t n_tokens, std::uint32_t n_used,
                    std::string* error_msg) const;
  bool Experts(const DeviceTensor& w, const float* x, const std::int32_t* ids,
               float* out, std::uint32_t n_rows, std::uint32_t n_used,
               std::uint32_t n_tokens, std::string* error_msg) const;
  /// `normed` says the previous Combine already produced m's grouped norm
  /// of res (F32 in s_.xn, or F16 plus tiled Q8 on the wide route).
  /// `half_only` leaves only the F16 copy of `mixed`; `no_f32` keeps its
  /// F16 and tiled Q8 copies but skips the F32 rows nothing reads.
  bool HcMix(const DeviceMixer& m, const float* res, bool normed, float* mixed,
             float* inject, std::uint32_t n_tokens, std::string* error_msg,
             bool half_only = false, bool no_f32 = false) const;
  /// Share mixer projections across decode requests without selecting the
  /// prefill arithmetic. Injection rows are compact across the whole batch.
  bool HcMixBatch(const DeviceMixer& m, const float* res, bool normed,
                  float* mixed, float* inject, std::uint32_t rows,
                  std::string* error) const;
  /// DFlash2 feature rows: decode and verification passes, and the last
  /// kDflashPrefillRows rows of a prompt pass (see LastDflashFeatures).
  _Float16* dflash_small_{nullptr};
  _Float16* dflash_wide_{nullptr};
  mutable std::array<DflashFeatures, 2> dflash_last_{};
  mutable bool dflash_wide_last_{false};
  /// Captures layer `il`'s features of an n-row pass when it is a capture
  /// layer; a prompt pass (`wide`) keeps its last kDflashPrefillRows rows.
  void CaptureDflash(std::uint32_t il, const float* res, const float* mixed,
                     std::uint32_t n, bool wide) const;
  [[nodiscard]] bool DflashLayer(std::uint32_t il) const noexcept {
    const auto& l = options_.dflash2_layers;
    return dflash2() && std::find(l.begin(), l.end(), il) != l.end();
  }
  void CombineBatch(float* res, const float* gamma, std::uint32_t rows,
                    const float* inject_w = nullptr,
                    const DeviceMixer* next = nullptr) const;
  /// Residual update by the block output plus the grouped norm for the next
  /// mixer (`gamma`); wide batches write it as F16 and tiled Q8. With that
  /// mixer's F32 `inject_w`, the fused MoE combine also leaves its inject
  /// partials in s_.inject (inject_fused_). A decode combine whose `next`
  /// mixer HcMix runs immediately after, with nothing reading res or xn in
  /// between, is left to that mixer's single launch (FusedMixer).
  void Combine(float* res, const float* gamma, std::uint32_t n_tokens,
               const float* inject_w = nullptr,
               const DeviceMixer* next = nullptr) const;
  /// Whether HcMix runs a decode batch of `m` as one HcMixQ8Fused launch.
  bool FusedMixer(const DeviceMixer& m, std::uint32_t n_tokens) const;
  /// Hashes the batch's n-gram rows and starts reading them from disk, so
  /// the read overlaps the layers before the PLE one.
  bool PleFetch(Session& s, std::span<const std::int32_t> tokens,
                bool speculative, std::string* error_msg) const;
  bool WaitPle(std::string* error_msg) const;
  /// Starts reading `next`'s rows into the prefetch buffer. Best effort: a
  /// prefetch that cannot start is skipped.
  void PrefetchPle(const Session& s, std::span<const std::int32_t> next) const;
  /// Waits for a prefetch in flight before another read; its rows stay
  /// claimable.
  void FinishPrefetch() const;
  bool Ple(const DeviceLayer& l, Session& s, std::uint32_t n_tokens, float* res,
           bool speculative, std::string* error_msg,
           bool embeddings_ready = false) const;
  /// Records an intra-layer phase boundary (Timeline::LayerPhase) on the
  /// compute stream when GUFO_TRACE_LAYERS is on; a no-op otherwise.
  void MarkPhase(std::uint32_t phase, std::uint32_t rows) const;
  bool LinearAttention(const DeviceLayer& l, Session::LinearState& s,
                       const float* x, float* out, std::uint32_t n_tokens,
                       bool speculative, std::string* error_msg,
                       bool projections_ready = false,
                       bool project_output = true,
                       const std::uint32_t* chain_words = nullptr
#ifdef GUFO_NPU
                       ,
                       bool npu_prefill = false, int layer = -1
#endif
  ) const;
  /// `pos`/`first_block` are device values; `start_pos` and `pool_grid`
  /// are their host-side counterparts for the eager-only decisions.
  bool Attention(const DeviceLayer& l, Session::AttentionState& s,
                 const float* x, float* out, std::uint32_t n_tokens,
                 const std::uint32_t* pos, const std::uint32_t* first_block,
                 std::uint32_t start_pos, std::uint32_t pool_grid,
                 std::uint32_t max_context, bool sparse, std::string* error_msg,
                 bool last_only = false, bool projections_ready = false,
                 bool project_output = true) const;
  /// Queues reads of the first `bytes` of each weight on prefetch_stream_
  /// once the main stream reaches this point (decode passes only).
  void Prefetch(std::uint32_t n_tokens, const DeviceTensor* a,
                std::size_t a_bytes, const DeviceTensor* b = nullptr,
                std::size_t b_bytes = 0) const;
  /// Orders the main stream after the queued prefetches.
  void JoinPrefetch() const;
  bool Moe(const DeviceLayer& l, const float* x, float* out,
           std::uint32_t n_tokens, std::string* error_msg,
           bool last_only = false
#ifdef GUFO_NPU
           ,
           bool npu_prefill = false, int layer = -1
#endif
  ) const;
  /// Whether MoeExperts takes the routed F16 WMMA route, whose epilogue the
  /// following combine absorbs (see Moe).
  bool WmmaExperts(const DeviceLayer& l, std::uint32_t n_tokens) const;
  /// Runs routed experts after the router and shared expert are ready.
  bool MoeExperts(const DeviceLayer& l, const float* x, float* out,
                  std::uint32_t n_tokens, std::string* error_msg
#ifdef GUFO_NPU
                  ,
                  const std::function<bool()>& finish_shared = {}
#endif
  ) const;
  bool MoeBatch(const DeviceLayer& l, const float* x, float* out,
                std::uint32_t rows, std::string* error) const;
  /// Whether a draft of `session` requesting the small head gets it.
  bool UseDraftSubset(const Session& session, bool requested) const noexcept {
    return requested && !model_->draft_output().empty() &&
           session.mtp_.draft_rows != nullptr;
  }
  /// The session's draft table as a weight of kMtpDraftExtraRows rows.
  DeviceTensor DraftTable(const Session& session) const noexcept;
  /// Small-head draft logits: prefix rows, then the table rows with empty
  /// slots at -infinity.
  bool DraftLogits(const Session& session, const float* x, float* logits,
                   std::string* error_msg) const;
  /// Draft logits of `output` through the 2-bit proxy: every row is ranked
  /// from the proxy copy, then the best kMtpCandidates rows are scored exactly
  /// and written back into `logits`.
  bool ScreenHead(const DeviceTensor& output, const float* x,
                  std::uint32_t rows, std::string* error_msg) const;
  /// Selects the greedy token or compact candidates from MTP draft logits.
  /// With `draft`, the logits come from that session's small head and the
  /// returned IDs are remapped to token IDs.
  bool MtpHead(const DeviceMixer& head, const float* res, bool token,
               bool candidates, const Session* draft,
               std::string* error_msg) const;
  /// Enqueues one trunk batch (control and token upload through logits).
  bool ForwardBody(Session& session, std::uint32_t n, std::uint32_t n_logits,
                   bool download_logits, bool speculative, bool sparse,
                   std::uint32_t start_pos, std::uint32_t pool_grid,
                   std::uint32_t first_layer, std::uint32_t end_layer,
                   std::string* error_msg,
                   float* shared_logits = nullptr) const;
  /// Applies the session's chained GDN update rows to its state, so a path
  /// that is not chaining reads the state the last pass left behind.
  void MaterializeGdn(const Session& session) const;
  bool MtpBody(Session& session, std::uint32_t n, std::uint32_t pos, bool token,
               bool candidates, std::string* error_msg, std::uint32_t pool_grid,
               const float* hidden_source, MtpTrace* trace, bool kv_only,
               bool draft_subset) const;
  /// Runs `body` eagerly, or as the session's captured graph for `key`
  /// when `graph` is set. A prefix may leave its work queued so the host
  /// can wait for disk reads while the GPU computes it.
  /// `bump`: the body ends with BumpDone (inside a captured graph), and the
  /// caller waits with WaitBumped instead of Wait.
  bool Run(Session& session, std::uint64_t key, bool graph,
           const std::function<bool()>& body, std::string* error_msg,
           bool synchronize = true, bool bump = false) const;
  /// Times every layer's one-row MoE with and without the shared-expert
  /// overlap and keeps the faster layout in decode_overlap_. Create calls it
  /// once, after allocating scratch (about 120 ms). Touches only scratch and
  /// restores the dispatch state: no session or model state.
  bool CalibrateDecodeOverlap(std::string* error_msg);

  const DeviceModel* model_{nullptr};
  NgramTable* ngram_{nullptr};
  Options options_;
  /// The stream launches go to. On Windows a submission waits for the
  /// retirement of the previous submission on its own stream (~0.45 us per
  /// node: ~0.8 ms after a verify body), while another stream starts at
  /// once. So decode-sized work alternates between two streams: every
  /// completed flag wait (the host has seen all earlier launches finish)
  /// hands the next launch to the other stream, and the two never overlap.
  /// Prefill, batched decoding and snapshots use the primary stream (the
  /// BLAS handles are bound to it).
  mutable hipStream_t stream_{nullptr};
  hipStream_t primary_stream_{nullptr};
  hipStream_t alt_stream_{nullptr};
  /// stream_ holds launches no wait has covered yet (a deferred rollback).
  mutable bool unwaited_{false};
  /// Back to the primary stream, after draining the current one if needed.
  [[nodiscard]] bool UsePrimaryStream(std::string* error_msg) const;
  /// The main stream waits for the side stream's queued overlap, if any.
  [[nodiscard]] bool JoinSide(std::string* error_msg) const;
  /// The accumulative state of a session to or from the retry backup buffer
  /// (npu_retry.hpp lists the regions), in a few batched launches.
  [[nodiscard]] bool CopyNpuRetryState(Session& session, bool save,
                                       std::string* error_msg) const;

  hipEvent_t counts_ready_{nullptr};
  /// Side stream running the shared expert / Z-row tiles beside the main
  /// stream; forked through side_start_, joined back through side_done_.
  hipStream_t side_stream_{nullptr};
  hipEvent_t side_start_{nullptr};
  hipEvent_t side_done_{nullptr};
  mutable bool side_pending_{false};
  /// Stream running the decode weight prefetches; forked through
  /// prefetch_fork_, joined back through prefetch_done_.
  hipStream_t prefetch_stream_{nullptr};
  hipEvent_t prefetch_fork_{nullptr};
  hipEvent_t prefetch_done_{nullptr};
  mutable bool prefetch_pending_{false};
  /// Whether decode passes prefetch their output projections' weights.
  bool decode_prefetch_{false};
  /// Whether 1-8-row decode passes run the shared expert on side_stream_.
  /// The fork/join costs depend on the runtime: cheap on Linux/ROCm 10.1
  /// (+1.5% decode), ~50 us per layer on Windows/TheRock 10.0, more than the
  /// whole shared expert takes (#1107). Create measures both layouts.
  /// Wide and prefill passes always overlap.
  bool decode_overlap_{false};
  /// True between BeginCapture and EndCapture: overlap guards must keep the
  /// side stream's forks/joins inside the capture.
  mutable bool capturing_{false};
  hipblasHandle_t blas_{nullptr};
  std::unique_ptr<BlasLt> blaslt_;

  // Scratch, sized for max_batch tokens. Names follow reference.cpp.
  struct Scratch {
    std::int32_t* tokens;
    void* x_half;   ///< activations narrowed to the weight's 16-bit type
    void* x_q8[2];  ///< Q8_1 activations of a decode batch, alternating
    /// Q8_1 rows of a decode batch written by the kernel that produces
    /// them: xn by HcCombine, mixed by the mix epilogue.
    void* xn_q8_1;
    void* mixed_q8_1;
    void* gdn_q8_1;  ///< by the GDN epilogue (ssm_out's input)
    void* ctx_q8_1;  ///< by the attention output gate (attn_out's input)
    void* x_q8t;     ///< tiled Q8 activations of a wide batch (W8A8 route)
    float* res;
    float* xn;
    __half* xn_half;  ///< xn as F16 on the F16 mixer input route
    void* xn_q8t;     ///< xn as tiled Q8 for the W8A8 mixer down projection
    float* lo;
    void* lo_q8_1;  ///< lo's Q8_1 rows, by the fused mixer's down projection
    float* hc_gate;
    float* mixed;
    float* inject;
    float* block_out;
    float* hc_defer_w;  ///< [t][4] stream weights of a deferred combine
    // linear attention
    float* qkv;
    float* z;
    float* qkvz;  ///< [t][qkv | z] from the stacked projection
    float* alpha_beta;
    float* conv_scratch;
    float* qn;
    float* kn;
    float* gdn_raw;
    float* gdn_out;
    // attention
    float* qg;  ///< [t][q|gate (; k ; v)]
    float* q;
    float* attn_gate;
    float* k;
    float* v;
    float* iq;
    float* ik;
    std::uint32_t* mask;
    float* scores;
    float* ctx;
    float* attn_partials;        ///< split-key partials of a narrow batch
    std::uint32_t* attn_lists;   ///< compacted key blocks per token
    std::uint32_t* attn_counts;  ///< compacted list lengths
    // ple
    float* ple_emb;
    float* ple_key;
    float* ple_value;
    float* ple_query;
    float* ple_gated;
    float* ple_norm;
    float* ple_conv;
    float* ple_history_scratch;
    // moe
    float* router;
    std::int32_t* ids;
    std::uint32_t* expert_counts;
    // Routed WMMA route: 16-row padded bucket bounds, scatter cursors, the
    // compact row -> (token, slot) maps and the tiled Q8 gathered rows.
    std::int32_t* routed_bounds;
    std::int32_t* routed_cursors;
    std::int32_t* rows_token;
    std::int32_t* rows_slot;
    std::int32_t* routed_tiles;  ///< (expert | tile << 16) per launched tile
    float* weights;
    float* gate_e;
    float* up_e;
    float* down_e;
    float* shexp_gate;
    float* shexp_up;
    float* shexp_out;
    /// Shared-expert SwiGLU rows narrowed for the F16 down projection, so
    /// s_.x_half keeps the routed experts' token rows.
    __half* shexp_half;
    // head and hidden rows kept for the draft block
    float* logits;
    // mtp
    float* mtp_h;
    float* mtp_embd;
    float* mtp_eproj;
    float* mtp_res;
    ArgmaxCandidate* mtp_argmax;
    std::int32_t* mtp_token;
    std::int32_t* draft_head_ids;
    std::uint32_t* mtp_ids;
    std::uint32_t* mtp_scratch_ids;
    float* mtp_scores;
    /// The screened head's exact rescores: kMtpCandidates gathered rows and
    /// their scores.
    float* mtp_rescore;
    std::uint8_t* mtp_rescore_rows;
    // loop adapter (allocated only when the overlay is resident)
    float* loop_anchor{nullptr};  ///< res snapshot before the loop passes
    float* loop_m_prev{nullptr};  ///< res snapshot of the previous pass
    float* loop_cat{
        nullptr};  ///< [t][2*hc] entry norm input / [t][hc] mixer norm
    float* loop_delta{nullptr};  ///< entry/mixer rank output (b @ y)
    float* loop_y{nullptr};      ///< [t][128] entry/mixer rank space
    float* loop_scale{nullptr};  ///< [t][hc] s_hat / delta match scales
    float* lora_y{nullptr};      ///< [t][16] LoRA rank space
    float* lora_delta{nullptr};  ///< [t][max lora out] LoRA output rows
    /// Loop4-HC taps: [4 mixer steps][passes-1 slots][rows][hc]. Uniform
    /// mode covers max_batch rows (bridges run during prefill); prompt
    /// split only bridges decode batches, which stay small.
    float* loop_taps{nullptr};
  };
  mutable Scratch s_{};
  [[nodiscard]] Scratch RowScratch(const Scratch& base,
                                   std::uint32_t offset) const;
  void UseScratch(const Scratch& scratch) const;
  bool DenseBatch(const DeviceTensor& w, const float* x, float* out,
                  std::uint32_t rows, std::string* error_msg) const;
  bool GatedDenseBatch(const DeviceTensor& up, const DeviceTensor& gate,
                       const float* x, float* out, std::uint32_t rows,
                       std::string* error) const;
  bool QuantizeBatch(const float* x, std::uint32_t rows, std::uint32_t cols,
                     std::string* error) const;
  bool AllocateBatch(std::string* error_msg) const;
  /// Shared transient storage, grown only for penalty-aware verification.
  mutable sampling::TokenPenalty* verification_penalties_{nullptr};
  mutable std::size_t verification_penalty_capacity_{0};
  /// L-REL-2 backup of one session's accumulative state, shared like the
  /// forward scratch (one chunk at a time). The host window and the owner
  /// belong to the backup in the same way.
  mutable NpuRetryBackupResources retry_backup_;
  mutable NgramHistory retry_ngram_;
  mutable const Session* retry_owner_{nullptr};
  /// Allocated only when concurrent decoding is first requested.
  mutable float* batch_logits_{nullptr};
  mutable Session::Control* batch_controls_{nullptr};
  mutable MtpCandidateLogits* batch_candidates_host_{nullptr};
  // Mapped descriptors, one slice per layer: GPU reads cannot race the host
  // preparing the next layer. ForwardBatch drains before reusing this table.
  mutable GdnBatchItem* batch_gdn_host_{nullptr};
  mutable GdnBatchItem* batch_gdn_{nullptr};
  mutable std::uint32_t batch_rows_{0};
  /// Rollback rows of a wide verification's later segments. Only one wide
  /// pass is pending at a time (Forward/Rollback of the session decoding
  /// alone), so the executor owns them. Segment s >= 1 keeps the state at
  /// its start (restored when every row before it is kept) and its own
  /// snapshot rows.
  struct WideSegment {
    std::vector<RollbackRows> conv;   ///< per layer, linear layers only
    std::vector<RollbackRows> state;  ///< per layer, linear layers only
    std::vector<float*> conv_start;   ///< per layer
    std::vector<float*> state_start;  ///< per layer
    RollbackRows ple;
    float* ple_start{nullptr};
  };
  mutable std::vector<WideSegment> wide_segments_;
  mutable std::vector<float*> wide_allocations_;
  mutable Session::Control* wide_controls_{nullptr};
  /// Rows of the pending wide verification, or 0.
  mutable std::uint32_t wide_rows_{0};
  std::uint32_t copy_rows_cap_{kWideRows};
  std::uint32_t frontier_rows_cap_{kMaxFrontierRows};
  /// True on Strix Halo (gfx1151, wave32): the MTP fast paths below apply.
  bool halo_wave32_{false};
  /// halo_wave32_ and the model speculates: enables shared verification, the
  /// mapped pinned frontier and the predictor embedding cache.
  bool halo_mtp_{false};
  /// Pinned greedy-argmax results: host base and mapped device pointer. The
  /// shared-verification gather writes here; the host copies after a drain.
  ArgmaxCandidate* greedy_host_{nullptr};
  ArgmaxCandidate* greedy_mapped_{nullptr};
  bool EnsureWideSegments(std::uint32_t segments, std::string* error) const;
  [[nodiscard]] std::size_t WideSegmentFloats() const;
  bool ForwardBatchImpl(std::span<const BatchItem> items, bool wide,
                        std::string* error) const;
  mutable const float* selected_logits_{nullptr};
  [[nodiscard]] const float* VerificationLogits() const {
    return selected_logits_ != nullptr ? selected_logits_ : s_.logits;
  }
  std::uint32_t mask_words_{0};
  /// Bounded score scratch, shared by sequential selector chunks.
  std::size_t select_score_floats_{0};
  std::vector<void*> allocations_;
  /// Pinned: the n-gram rows go up with hipMemcpyAsync, and a pageable
  /// source would not be ordered against the kernels behind it.
  float* host_emb_{nullptr};
  mutable std::vector<std::uint32_t> host_rows_;
  mutable std::vector<NgramGatherOwner> ngram_owners_;
  mutable bool ple_pending_{false};
  mutable double ple_wait_ms_{0.0};
  mutable std::uint32_t ple_waits_{0};
  /// The rows a prefill chunk reads are a pure function of its tokens and
  /// the n-gram history before them, so prefetched rows are claimed only by
  /// a batch with that history whose tokens extend, or are extended by, the
  /// prefetched ones, whichever session it belongs to. A claim copies them
  /// into host_emb_, whose stable address is retained by captured graphs.
  struct PlePrefetch {
    bool pending{false};  ///< read in flight
    bool ready{false};    ///< rows complete in `rows`
    /// Leading batch tokens whose rows WaitPle collects from `rows`.
    std::size_t claimed{0};
    /// The batch extends past `tokens`; the table reads its remaining rows.
    bool tail{false};
    NgramHistory before;
    NgramHistory after;
    std::vector<std::int32_t> tokens;
    std::vector<float> rows;
  };
  mutable PlePrefetch prefetch_;
  mutable std::span<const std::int32_t> prefetch_next_;
  // Pinned host staging the launched (or captured) work reads and writes.
  Session::Control* control_host_{nullptr};
  std::int32_t* tokens_host_{nullptr};
  std::uint32_t* counts_host_{nullptr};
  /// Token rows the last expert-count download covers.
  mutable std::uint32_t counts_tokens_{0};
  std::int32_t* tiles_host_{nullptr};         ///< routed tile map staging
  mutable std::uint32_t routed_max_rows_{0};  ///< 0 = no readback yet
  mutable std::uint32_t routed_n_tiles_{0};   ///< down projection tiles
  mutable std::uint32_t routed_64_tiles_{0};  ///< appended 64-token tiles
  mutable std::uint32_t routed_pair_offset_{0};
  mutable std::uint32_t routed_pair_tiles_{0};
  mutable std::uint32_t routed_pair_rows_{64};
  mutable std::uint32_t routed_tile_rows_{48};  ///< token rows per tile
  mutable int routed_tile_cols_{0};
  float* logits_host_{nullptr};
  float* frontier_host_{nullptr};  ///< deferred rollback frontier row
  /// Successful flag waits so far, and the count when the frontier copy was
  /// queued: any later wait means the copy has landed.
  mutable std::uint64_t waits_completed_{0};
  mutable std::uint64_t frontier_ticket_{0};
  /// Options::draft_vocab: the draft head scores only these output rows (a copy
  /// of the selected rows of the output head); draft_ids_ maps a subset row
  /// back to its token id. Empty = the full vocabulary.
  DeviceTensor draft_head_{};
  std::int32_t* draft_ids_{nullptr};
  /// A Q2_K copy of whichever head the draft positions score (draft_head_ or
  /// the output head): a third of the bytes per position, used to rank rows.
  DeviceTensor draft_proxy_{};
  std::int32_t* mtp_token_host_{nullptr};
  MtpCandidateLogits* mtp_candidates_host_{nullptr};
  /// max_logit_rows candidate lists for VerifyCandidates.
  MtpCandidateLogits* verify_candidates_host_{nullptr};
  /// Completion flag for Wait (coherent pinned memory) and its sequence.
  std::uint32_t* done_flag_{nullptr};
  mutable std::uint32_t done_counter_{0};
  /// Waits for the stream: spins on a completion kernel's flag, which
  /// returns ~0.4 ms sooner than hipStreamSynchronize after a large graph
  /// on Windows. Falls back to hipStreamSynchronize after 1 s (and so still
  /// reports a failed launch).
  [[nodiscard]] bool Wait(const char* what, std::string* error_msg) const;
  /// Waits for work that ended with BumpDone (see Run).
  [[nodiscard]] bool WaitBumped(const char* what, std::string* error_msg) const;
  [[nodiscard]] bool WaitFlag(std::uint32_t want, const char* what,
                              std::string* error_msg) const;
  /// While capturing or running a verify body: append the candidate
  /// selection of every logit row (Forward's verify_candidates).
  mutable bool candidates_in_body_{false};
  /// Rows whose candidate lists the last verify pass already downloaded;
  /// any later forward invalidates them.
  mutable std::uint32_t verify_candidates_ready_{0};
  /// The model geometry allows the wide mixer route (see Combine).
  bool wide_mixer_{false};
  /// Set by Moe when its epilogue is left for the combine that follows.
  mutable bool moe_pending_{false};
  /// Set before an attention-side combine whose FFN combine fuses the MoE
  /// epilogue: that combine may then leave its residual update to the next
  /// one (res_deferred_), which reads s_.block_out and s_.hc_defer_w.
  mutable bool defer_residual_{false};
  mutable bool res_deferred_{false};
  /// Set by GatedDense when s_.shexp_half holds the SwiGLU rows its F16
  /// down projection reads.
  mutable bool shexp_half_ready_{false};
  // What s_.x_q8t / s_.x_half currently hold (input pointer, rows, cols,
  // and the half type), so a projection over the same rows skips its
  // activation pass. Cleared whenever the source buffer is rewritten.
  mutable const float* q8t_src_{nullptr};
  mutable std::uint32_t q8t_rows_{0};
  mutable std::size_t q8t_cols_{0};
  mutable const float* half_src_{nullptr};
  mutable std::uint32_t half_rows_{0};
  mutable std::size_t half_cols_{0};
  mutable bool half_bf16_{false};
  /// Set by a combine that wrote s_.xn_half / s_.xn_q8t instead of s_.xn.
  mutable bool xn_half_{false};
  /// Partial sums per inject logit the last HcMix left in s_.inject.
  mutable std::uint32_t inject_parts_{1};
  /// Inject weights whose partials the last combine already wrote to
  /// s_.inject, so the following HcMix skips its inject pass.
  mutable const float* inject_fused_{nullptr};
  mutable unsigned q8_slot_{0};
  /// Half elements per routed down_e row the pending MoeExperts staged:
  /// hidden, or hidden + 128 when the wide F16 down GEMM padded its rows.
  mutable std::size_t expert_stride_{0};
  /// Producer-written Q8_1 rows (see ReadyQ8): source, rows and width.
  struct ReadyRows {
    const float* src{nullptr};
    const void* data{nullptr};
    std::uint32_t n{0};
    std::uint32_t k{0};
  };
  mutable ReadyRows xn_q8_ready_;
  mutable ReadyRows mixed_q8_ready_;
  /// A decode combine left to the next mixer's one-launch HcMixQ8Fused
  /// (see Combine): HcCombineQ8_1's operands when Combine ran.
  struct PendingCombine {
    const DeviceMixer* mixer{nullptr};
    float* res{nullptr};
    const float* gamma{nullptr};
    const float* block_out{nullptr};
    const float* inject{nullptr};
    std::uint32_t inject_parts{1};
    float* xn{nullptr};
    void* xn_q8{nullptr};
    std::uint32_t n{0};
  };
  mutable PendingCombine pending_combine_;
  /// Loop-adapter context for the layer being run: its LoRA set, the pass
  /// index (0 = stock), and whether this pass may write state snapshots.
  /// Null layer = no overlay work; set by ForwardBody per layer.
  mutable const DeviceLoopLayer* loop_layer_{nullptr};
  mutable std::uint32_t loop_pass_{0};
  /// Layer hook (SetLayerHook): the callback, its layer boundaries, and the
  /// device buffer used to park shared scratch rows around a yield.
  mutable std::function<void()> hook_;
  mutable std::vector<std::uint32_t> hook_layers_;
  mutable void* hook_park_{nullptr};
  mutable bool ple_cold_{false};  ///< this pass's PLE read was a prefetch
  mutable bool prefetch_deferred_{false};  ///< prefetch waits for a yield
  [[nodiscard]] bool RunLayerHook(Session& session,
                                  std::string* error_msg) const;
  /// Loop4 prompt split: copies the stock core-layer caches into every
  /// extra pass's slots after a prefill chunk (their pass-p prompt values
  /// are identical by construction).
  [[nodiscard]] bool CopyStockLoopCaches(Session& session, std::uint32_t n,
                                         std::uint32_t start_pos,
                                         std::string* error_msg) const;
  void* hc_fused_state_{nullptr};      ///< HcMixQ8Fused's counters (zeroed)
  void* router_fused_state_{nullptr};  ///< RouterFused's counters (zeroed)
};

}  // namespace gufo::models::qwen38_flash_next::rocm

#endif  // GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_EXECUTOR_HPP_
