#ifndef GUFO_MODELS_QWEN38_FLASH_NEXT_ENGINE_HPP_
#define GUFO_MODELS_QWEN38_FLASH_NEXT_ENGINE_HPP_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/sampling.hpp"
#include "src/core/session_mode.hpp"
#include "src/core/speculative/prompt_views.hpp"
#include "src/models/qwen/tokenizer.hpp"
#include "src/models/qwen/vision/encoder.hpp"
#include "src/models/qwen/vision/prompt.hpp"
#include "src/models/qwen38_flash_next/config.hpp"
#include "src/models/qwen38_flash_next/copy_width.hpp"
#include "src/models/qwen38_flash_next/dflash2.hpp"
#include "src/models/qwen38_flash_next/dflash2_policy.hpp"
#include "src/models/qwen38_flash_next/draft_vocab.hpp"
#include "src/models/qwen38_flash_next/lptune.hpp"
#include "src/models/qwen38_flash_next/mtp_policy.hpp"
#include "src/models/qwen38_flash_next/mtp_sampling.hpp"
#include "src/models/qwen38_flash_next/ngram.hpp"
#include "src/models/qwen38_flash_next/prompt_lookup.hpp"
#include "src/models/qwen38_flash_next/timed_router.hpp"

namespace gufo::core {
class GgufReader;
}

namespace gufo::models::qwen38_flash_next {

struct ModelWeights;
struct MtpWeights;
struct MtpCandidateLogits;
namespace rocm {
class DeviceModel;
class Executor;
class Session;
}  // namespace rocm

/// Tokens the MTP draft head may propose.
enum class DraftVocabulary {
  kFull,
  /// Special tokens plus every token whose text is ASCII (English, code,
  /// numbers, markup and the unaccented pieces of Latin-script languages)
  /// or ASCII with common typographic marks: about half of the vocabulary,
  /// so each draft step reads half of the output head.
  kLatinText,
};

struct ModelOptions {
  std::uint32_t max_context = 4096;
  /// Prompt tokens per prefill pass, capped by max_context.
  /// gfx1151, served repository prompts: 4096-token chunks prefill 24K-102K
  /// tokens 6-11% faster than 2048 (pp4096 +5% at d0, +6% at d32K); 8192
  /// against 4096 at d0 is +2.2% at pp8192 and +2.6% at pp32768 for -1.6% at
  /// pp4096, decode unchanged. Each chunk's n-gram gather doubles; next-chunk
  /// prefetch overlaps that read. Prefill logits do not depend on the chunk
  /// size (pre-budget queries always take the dense attention tiles).
  // 16,384-row default per upstream #933: experts amortize weight reads
  // over ~320 rows; dense GEMMs keep activations cached via the 4,096-row
  // grouped raster. Costs about 4 GiB more scratch.
  static constexpr std::uint32_t kDefaultPrefillChunkTokens = 16384;
  std::uint32_t prefill_chunk_tokens = kDefaultPrefillChunkTokens;
  /// Optional MTP draft sidecar (`mtp-...-shared-*.gguf`). Empty leaves
  /// speculative decoding off.
  std::string mtp_model_path;
  /// Optional DFlash2 drafter (RadixArk `*-DFlash2-*.gguf`); exclusive with
  /// mtp_model_path unless timed_routing loads both.
  std::string dflash_model_path;
  /// Route solo decode cycles between the resident MTP and DFlash2 drafters
  /// by measured cost (timed_router.hpp). Requires both model paths. Default
  /// off: the session keeps its single configured drafter.
  bool timed_routing{false};
  /// Maximum proposals per cycle; acceptance history selects the length.
  std::uint32_t max_draft_tokens = kMaxMtpDraftTokens;
  std::string vision_model_path;
  /// Fixed serving capacity used by the calibrated MTP cost model. Keeping
  /// it independent of scheduler timing preserves seeded request replay.
  std::uint32_t decode_concurrency = 1;
  /// MTP draft policies. Verification is unchanged, so outputs keep
  /// the target distribution (greedy text is byte-identical); they change
  /// how many tokens a cycle proposes and how cheaply.
  /// Sampled single-session drafting stops on a chain-survival estimate
  /// from the draft head's own confidence instead of the length controller.
  bool mtp_survival = false;
  /// False keeps the session speculative -- the MTP rows stay allocated
  /// and current through the per-step KV-only catch-up -- but forces purely
  /// autoregressive decoding. The `--spec-mode target` surface.
  bool mtp_drafting = true;
  /// Lossy opt-in: under sampling, a draft the exact test would reject is
  /// kept when the target gives it at least this probability (0 = exact).
  /// Greedy, penalty and logit_bias requests stay exact.
  float mtp_relaxed = 0.0F;
  /// Single-session prompt lookup: after an MTP draft, a match of 12+ tokens
  /// in the conversation proposes the tokens that followed it (PromptLookup).
  bool prompt_lookup = true;
  DraftVocabulary draft_vocabulary = DraftVocabulary::kFull;
  /// Draft positions rank the output head through a resident Q2_K copy and
  /// rescore the near-best rows exactly (head read ~3.2x smaller). On by
  /// default; off reads the full Q8_0 head every draft step.
  bool mtp_head_proxy = true;
  /// Loop adapter overlay (alesha-pro/Looped-Qwen3.8-Flash-Next
  /// `ckpt_final.safetensors`). Empty leaves the stock forward. The loaded
  /// pass count is fixed for the process lifetime.
  std::string loop_adapter_path;
  /// 0 uses the checkpoint's `num_passes`. 1 is the stock forward.
  std::uint32_t loop_passes = 0;
  /// Loop4-HC v3.0 prompt split: prefill keeps the stock single-pass
  /// caches, the loop passes run on decode tokens only.
  bool loop_prompt_split = false;
  /// LPTune adapter safetensors (latentport/LPTune-Qwen4-35b-Efficient);
  /// empty leaves the GDN state untouched. MTP/DFlash2 speculation may
  /// coexist (the edit touches target state only); timed routing and the
  /// loop adapter must be off (pending measurement; the LatentPort
  /// reference forbids speculation outright).
  std::string lptune_model_path;
  /// One-shot recurrent-state edit strength; 0 (default) keeps outputs
  /// bit-identical. >0 requires lptune_model_path.
  float lptune_strength = 0.0F;
};

class Session;
class SessionSnapshot;

/// Gufo-owned API over the ROCm runtime: one resident model, any number of
/// sessions with shared projection batches and independent context state.
class Model final : public std::enable_shared_from_this<Model> {
public:
  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  [[nodiscard]] static std::shared_ptr<Model> Load(
      const std::string& model_path, const ModelOptions& options,
      std::string* error_msg = nullptr);

  [[nodiscard]] std::unique_ptr<Session> CreateSession(
      core::SessionMode mode, std::uint32_t max_context,
      std::string* error_msg = nullptr);

  [[nodiscard]] std::vector<std::int32_t> Tokenize(std::string_view text) const;
  [[nodiscard]] std::string Decode(std::span<const std::int32_t> tokens) const;
  [[nodiscard]] std::string TokenText(std::int32_t token) const;
  [[nodiscard]] std::int32_t EosToken() const noexcept;
  [[nodiscard]] bool IsStopToken(std::int32_t token) const noexcept;
  [[nodiscard]] std::uint32_t VocabSize() const noexcept;
  [[nodiscard]] std::uint32_t PrefillCapacity() const noexcept;
  /// Ends a non-final prefill step on a selection-block boundary so the next
  /// step resumes from an aligned frontier, the way Sync's single pass does.
  [[nodiscard]] std::size_t ClampPrefillStep(
      std::size_t offset, std::size_t count,
      std::size_t remaining) const noexcept;
  [[nodiscard]] std::uint32_t MaxContext() const noexcept {
    return options_.max_context;
  }
  [[nodiscard]] bool HasMtp() const noexcept;
  /// Trunk tensors the official GGUF keeps in F32 but this artifact stores
  /// as Q8_0 (see `ExpandedQ8_0Tensors`). The official MTP sidecar ships its
  /// inject as Q8_0, so the draft block is not counted.
  [[nodiscard]] std::size_t ExpandedQ8_0Tensors() const noexcept;
  [[nodiscard]] std::uint32_t DecodeConcurrency() const noexcept {
    return options_.decode_concurrency;
  }
  /// Caps the shared (mapped pinned) verification frontier width before any
  /// session is created; a zero-row cap forces the host-staging fallback.
  void LimitFrontierRows(std::uint32_t rows) noexcept;
  [[nodiscard]] std::string ModelName() const;
  [[nodiscard]] const Config& config() const noexcept;
  [[nodiscard]] const tokenization::QwenTokenizer& tokenizer() const noexcept {
    return *tokenizer_;
  }
  [[nodiscard]] std::size_t ResidentBytes() const noexcept;
  /// Worst-case private device state, including the configured rollback cap.
  [[nodiscard]] std::size_t SessionBytes(core::SessionMode mode,
                                         std::uint32_t context) const noexcept;
  [[nodiscard]] std::size_t DeferredScratchBytes() const;
  /// During kPrefill passes, yield to `yield` after each of the layer
  /// boundaries that split the pass into `groups` groups, so other sessions
  /// can decode; every layer keeps its unsplit arithmetic. `groups < 2` or an
  /// empty callback disables the split.
  void SetPrefillYield(std::size_t groups, std::function<void()> yield) const;
  [[nodiscard]] const std::shared_ptr<qwen::vision::Encoder>& VisionEncoder()
      const noexcept {
    return vision_;
  }

private:
  Model() = default;

  ModelOptions options_;
  std::shared_ptr<core::GgufReader> reader_;
  std::shared_ptr<core::GgufReader> mtp_reader_;
  std::unique_ptr<ModelWeights> weights_;
  std::unique_ptr<MtpWeights> mtp_weights_;
  /// The DFlash2 drafter; it reads the trunk's own embedding and head.
  std::unique_ptr<Dflash2> dflash_;
  /// LPTune adapter weights (host-resident); engaged only when
  /// ModelOptions::lptune_strength > 0.
  std::optional<LptuneWeights> lptune_weights_;
  std::unique_ptr<tokenization::QwenTokenizer> tokenizer_;
  std::unique_ptr<NgramTable> ngram_;
  std::unique_ptr<rocm::DeviceModel> device_;
  std::unique_ptr<rocm::Executor> executor_;
  std::shared_ptr<qwen::vision::Encoder> vision_;
  MtpBatchController batch_policy_;
  /// MTP drafts may use the small head (draft_vocab.hpp).
  bool draft_subset_{false};
  /// Special tokens at the start of every session's draft table.
  std::uint32_t draft_specials_{0};
  /// Prefix and special tokens: always in the small head.
  [[nodiscard]] bool InDraftSubset(std::int32_t token) const;
  /// Expert caching pool for Q8_0 tensor residency management.
  /// (defined in src/core/pool.h; full integration deferred to follow-up).
  void* pool_;

  friend class Session;
};

/// One conversation's context. Sync feeds a prompt (reusing whatever prefix
/// the session already holds), Evaluate appends one token, DecodeStep
/// runs a draft-verify cycle. The logits of the last token are kept.
class Session final {
public:
  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  /// Makes the session state equal to `prompt`: keeps the longest common
  /// prefix with the current tokens, reprocesses the rest. `next` may name
  /// the tokens the following Sync will append, so their n-gram rows can be
  /// read during this one; it never changes the result.
  [[nodiscard]] bool Sync(std::span<const std::int32_t> prompt,
                          std::string* error_msg = nullptr,
                          std::span<const std::int32_t> next = {});
  [[nodiscard]] bool Evaluate(std::int32_t token,
                              std::string* error_msg = nullptr);
  /// Appends `tokens` through the decode arithmetic: one token as a decode
  /// step, more as a fully accepted speculative verification (at most
  /// MaxVerifyWidth()). With `prefill`, through the prompt arithmetic
  /// instead (a session without MTP). `rows` receives every token's
  /// next-token logits (tokens.size() * vocab). For numerical A/B of the
  /// kernels.
  [[nodiscard]] bool TeacherForce(std::span<const std::int32_t> tokens,
                                  std::vector<float>* rows,
                                  std::string* error_msg = nullptr,
                                  bool prefill = false);
  [[nodiscard]] std::uint32_t MaxVerifyWidth() const noexcept;
  struct DecodeResult {
    std::vector<std::int32_t> tokens;
    bool stop{false};
  };
  /// Greedy decoding verifies deterministic drafts. Sampled decoding draws
  /// compact MTP proposals and uses target/draft rejection with a residual
  /// correction. History contains only committed tokens; stochastic RNG
  /// consumption includes proposal and verification draws. A
  /// one-token budget or a model without MTP uses ordinary decoding.
  /// Benchmarks may continue past EOS by setting stop_at_eos to false.
  /// A greedy step prices its drafts as one of `occupancy` decoding requests,
  /// as DecodeBatch does for an unplanned cohort of that width.
  [[nodiscard]] bool DecodeStep(std::size_t max_tokens,
                                sampling::SamplerState& sampler,
                                DecodeResult* result,
                                std::string* error_msg = nullptr,
                                bool stop_at_eos = true,
                                std::uint32_t occupancy = 1);
  struct BatchOutcome {
    bool completed{false};
    std::string error{};
  };
  struct DecodeRequest {
    Session* session;
    std::size_t max_tokens;
    sampling::SamplerState* sampler;
    DecodeResult* result;
    bool stop_at_eos{true};
    BatchOutcome* outcome{nullptr};
  };
  /// A false return may include completed peers. Inspect each outcome; only
  /// sessions whose persistent state was partly mutated become invalid.
  [[nodiscard]] static bool DecodeBatch(std::span<const DecodeRequest> requests,
                                        std::string* error_msg = nullptr);
  struct AdvanceRequest {
    Session* session;
    std::int32_t token;
    BatchOutcome* outcome{nullptr};
  };
  [[nodiscard]] static bool EvaluateBatch(
      std::span<const AdvanceRequest> requests,
      std::string* error_msg = nullptr);
  [[nodiscard]] std::span<const float> Logits() const noexcept {
    return valid_ && EnsureFrontier() ? std::span<const float>(logits_)
                                      : std::span<const float>{};
  }
  [[nodiscard]] std::uint32_t Position() const noexcept;
  [[nodiscard]] std::uint32_t ContextSize() const noexcept;
  [[nodiscard]] std::span<const std::int32_t> Tokens() const noexcept {
    return valid_ ? std::span<const std::int32_t>(tokens_)
                  : std::span<const std::int32_t>{};
  }
  void Reset();
  /// Cancellation is checked at model, layer and snapshot-copy boundaries.
  void SetCancellationCheck(std::function<bool()> check);
  [[nodiscard]] bool IsValid() const noexcept { return valid_; }
  [[nodiscard]] std::size_t AllocatedBytes() const noexcept;
  void ConfigureVision(std::shared_ptr<const qwen::vision::Prompt> prompt);
  /// A new request reusing cached context starts its own acceptance history.
  void ResetDraftPolicy() noexcept {
    draft_length_.Reset();
    accept_table_ = {};
    // A fully reused prompt skips SyncImpl; it still starts a new request, so
    // do not inherit a copy cursor or widen its first step.
    lookup_.BeginRequest();
    copy_width_.Reset();
  }

  struct SpeculativeStats {
    std::uint64_t cycles{0};
    std::uint64_t drafted{0};
    std::uint64_t accepted{0};
    /// Of drafted/accepted: proposals copied from the context.
    std::uint64_t lookup{0};
    std::uint64_t lookup_accepted{0};
    /// Cycles whose draft scored the small head (draft_vocab.hpp).
    std::uint64_t small_head_cycles{0};
  };
  [[nodiscard]] const SpeculativeStats& Statistics() const noexcept {
    return stats_;
  }
  /// PLE rows gathered by this execution slot since creation; zero without
  /// a PLE table.
  [[nodiscard]] NgramTotals NgramRowTotals() const noexcept;

  /// Compatibility version; bump on payload or inference arithmetic changes.
  static constexpr std::uint32_t kSnapshotPayloadVersion = 18;
  /// Bytes a snapshot of the current context occupies.
  [[nodiscard]] std::uint64_t SnapshotBytes() const;
  /// Captures the whole context (tokens, device caches and recurrent
  /// state, draft-block state, last logits) into host memory. The
  /// speculative length controller is preserved for stochastic replay.
  /// When `release` is set, it is fulfilled once the mutable regions of the
  /// capture have reached host memory; the returned snapshot completes later
  /// on the capture worker.
  [[nodiscard]] std::unique_ptr<SessionSnapshot> SaveSnapshot(
      std::string* error_msg = nullptr,
      std::promise<void>* release = nullptr) const;
  /// Replaces this session's context with a snapshot of the same model.
  /// Image snapshots require matching consumed images via ConfigureVision;
  /// the attached prompt may append future images. Pixels are not serialized.
  /// Text snapshots clear images; reattach the request after restoring.
  [[nodiscard]] bool RestoreSnapshot(const SessionSnapshot& snapshot,
                                     std::string* error_msg = nullptr);
  [[nodiscard]] bool RestoreSnapshot(std::span<const std::uint8_t> payload,
                                     std::string* error_msg = nullptr);

private:
  friend class Model;
  Session(std::shared_ptr<Model> model, std::unique_ptr<rocm::Session> session);

  /// `allow_reuse` keeps appended cache rows the caller proved unchanged.
  bool RestorePayload(std::span<const std::uint8_t> payload, bool allow_reuse,
                      std::string* error_msg);
  bool Feed(std::span<const std::int32_t> tokens, std::string* error_msg,
            bool prefill = false, std::span<const std::int32_t> after = {});
  /// Trunk rows the draft block may still read: [hidden_base_, size).
  [[nodiscard]] std::uint32_t KeptHiddenRows() const noexcept;
  bool DraftCatchUp(std::int32_t next_token, bool propose,
                    std::string* error_msg,
                    MtpCandidateLogits* candidates = nullptr,
                    bool draft_subset = false);
  bool DraftReplay(std::int32_t next_token, std::vector<std::int32_t>* replay,
                   std::int32_t* hidden_row, std::string* error_msg) const;
  /// `propose` selects, per request, whether the catch-up also computes the
  /// next neural proposal. A false entry keeps only the predictor's KV.
  static bool DraftCatchUpBatch(std::span<const AdvanceRequest> requests,
                                std::string* error_msg,
                                std::span<const std::uint8_t> propose = {});
  template<class Request>
  static bool RunIsolatedBatch(std::span<const Request> requests,
                               std::string* error_msg);
  static bool DecodeBatchImpl(std::span<const DecodeRequest> requests,
                              std::string* error_msg);
  static bool EvaluateBatchImpl(std::span<const AdvanceRequest> requests,
                                std::string* error_msg);
  struct PendingDecode;
  bool PrepareDecode(const DecodeRequest& request, PendingDecode* pending,
                     std::string* error_msg, bool defer_head = false,
                     std::optional<std::uint32_t> batch_drafts = {},
                     std::uint32_t occupancy = 1);
  static void AppendDraft(PendingDecode& pending);
  /// Whether the chain ends after its latest neural proposal.
  static bool GateStops(const PendingDecode& pending);
  /// Appends copies within the prepared budget, stopping at EOG when enabled.
  /// `require_resume` copies only from an established source with a full
  /// match: the caller then skips the neural proposal entirely.
  bool AppendLookup(PendingDecode& pending, bool stop_at_eos,
                    std::size_t minimum = 1, bool require_resume = false);
  /// Appends one copied token to the chain, with its point-mass proposal when
  /// the request samples; true when the token stops the request.
  bool AppendCopied(PendingDecode& pending, std::int32_t token,
                    bool stop_at_eos);
  /// Starts the views of this request's prompt (ModelOptions::prompt_lookup).
  void StartPromptViews();
  bool FinishDecode(const DecodeRequest& request, const PendingDecode& pending,
                    std::string* error_msg);
  /// Whether this speculative session has DFlash2 drafter rows.
  [[nodiscard]] bool D2Enabled() const noexcept {
    return d2_.memory != nullptr;
  }
  /// Replays the committed context rows [pos0 + offset, pos0 + offset + keep)
  /// into the drafter from the last captured pass (`offset`: the row of
  /// `pos0` in that pass).
  void D2Commit(std::size_t pos0, std::uint32_t keep, std::uint32_t offset = 0);
  Dflash2::Request D2Request(const PendingDecode& pending,
                             const sampling::SamplerState& sampler,
                             std::int32_t anchor);
  void D2Append(PendingDecode& pending, const Dflash2::Request& rq, int width,
                bool stop_at_eos);
  /// One drafter pass for every proposing session of a batched cycle.
  static void D2ProposeBatch(std::span<const DecodeRequest> requests,
                             std::vector<PendingDecode>& pending);

  std::shared_ptr<Model> model_;
  std::unique_ptr<rocm::Session> session_;
  /// LPTune one-shot edit applied to this session's GDN state; Reset()
  /// re-arms it, Sync continuations keep the edited state.
  bool lptune_applied_{false};
  /// Snapshot lineage: only this session's own rows are bit-identical to the
  /// copy it saved. Epoch changes whenever the engine rewrites them.
  std::uint64_t id_{0};
  std::uint64_t epoch_{0};
  std::vector<std::int32_t> tokens_;
  /// The live frontier row of target logits. Points into the session's
  /// mapped pinned frontier when it has one (host_logits_ then stays
  /// empty), else into host_logits_. Every write goes through
  /// MutableLogits(), which also clears frontier_argmax_.
  mutable std::span<float> logits_;
  mutable std::vector<float> host_logits_;
  /// Greedy anchor reuse: the model argmax of the kept frontier row from the
  /// last greedy cycle, valid only while the sampler can use an unmodified
  /// argmax (PrepareDecode checks before reusing it).
  mutable std::optional<std::int32_t> frontier_argmax_;
  /// A sampled cycle's rollback left the frontier row in flight (see
  /// FinishDecode): logits_ is stale until EnsureFrontier fetches it.
  mutable bool frontier_pending_{false};
  bool EnsureFrontier(std::string* error_msg = nullptr) const;
  /// Rebinds logits_ to the current frontier row and returns its base;
  /// clears frontier_argmax_ because the row's content is about to change.
  float* MutableLogits() const noexcept;
  /// GPU-selected top candidates of logits_, valid only from a sampled MTP
  /// cycle's FinishDecode until the next PrepareDecode consumes them.
  MtpCandidateLogits anchor_candidates_{};
  bool anchor_candidates_valid_{false};
  std::int32_t draft_token_{0};
  float draft_confidence_{1.0F};  ///< the head's probability of draft_token_
  std::vector<float> verify_logits_;
  std::uint32_t hidden_base_{0};  ///< first position whose hidden row is kept
  MtpLengthController draft_length_;
  MtpAcceptTable accept_table_;
  /// Index of tokens_ for ModelOptions::prompt_lookup.
  PromptLookup lookup_;
  /// The prompt's text as a reply may copy it (numbered lines without their
  /// numbers, JSON bodies); built per request, used only where proposals do
  /// not depend on the build's timing.
  speculative::ViewLookup views_;
  /// Adaptive width for history-copy verify rounds; the GUFO_WIDE_SPAN
  /// ceiling is fixed at construction (unset keeps the 8-row cap).
  CopyWidthPolicy copy_width_;
  /// Timed drafter routing (ModelOptions::timed_routing); empty unless both
  /// drafters are resident in this session. Solo cycles follow its choice
  /// between the MTP and DFlash2 drafters; batches keep the configured one.
  std::optional<TimedRouter> timed_router_;
  SpeculativeStats stats_;
  std::shared_ptr<const qwen::vision::Prompt> image_prompt_;
  [[nodiscard]] std::span<const std::uint8_t> ImageIdentity(
      std::size_t token_count) const;
  bool valid_{true};
  /// This request's draft vocabulary; the device table follows it.
  MtpDraftVocab draft_vocab_;
  bool draft_vocab_stale_{false};
  std::vector<std::int32_t> draft_added_;
  /// After the token history is replaced: the table restarts from it.
  void ForgetDraftVocab() noexcept { draft_vocab_stale_ = true; }
  /// Brings the draft table up to the committed tokens.
  bool SyncDraftVocab(std::string* error_msg);
  /// DFlash2 drafter rows and this session's width policy (greedy / sampled).
  Dflash2::State d2_{};
  Dflash2Calibration d2_cal_{kDflash2Policy, false};
  Dflash2Calibration d2_cal_sampled_{kDflash2Policy, true};
  Dflash2Costs d2_costs_{kDflash2Policy};
  Dflash2Rate d2_rate_{d2_costs_};
  Dflash2Rate d2_rate_sampled_{d2_costs_};
  [[nodiscard]] bool MtpEnabled() const noexcept;
};

/// Immutable host copy of a session context. The same bytes restore in
/// memory and persist to disk.
class SessionSnapshot final {
public:
  ~SessionSnapshot();
  SessionSnapshot(const SessionSnapshot&) = delete;
  SessionSnapshot& operator=(const SessionSnapshot&) = delete;
  SessionSnapshot(SessionSnapshot&&) = delete;
  SessionSnapshot& operator=(SessionSnapshot&&) = delete;

  [[nodiscard]] std::uint64_t SizeBytes() const noexcept { return size_; }
  [[nodiscard]] std::span<const std::uint8_t> bytes() const noexcept {
    return {data_, size_};
  }
  [[nodiscard]] bool CopyTo(std::span<std::uint8_t> destination) const noexcept;

private:
  explicit SessionSnapshot(std::uint64_t size);

  std::uint8_t* data_{nullptr};
  /// Device-pinned allocation; see the destructor.
  bool pinned_{false};
  std::uint64_t size_{0};
  /// Allocated buffer size, rounded to a block for recycling; >= size_.
  std::uint64_t capacity_{0};
  /// Session that wrote this snapshot; never serialized.
  std::uint64_t source_id_{0};
  std::uint64_t source_epoch_{0};

  friend class Session;
};

}  // namespace gufo::models::qwen38_flash_next

#endif  // GUFO_MODELS_QWEN38_FLASH_NEXT_ENGINE_HPP_
