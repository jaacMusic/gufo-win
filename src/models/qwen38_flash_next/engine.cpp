#include "src/models/qwen38_flash_next/engine.hpp"

#include <hip/hip_runtime.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <type_traits>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/platform/tuning.hpp"
#include "src/core/ttft_probe.hpp"
#include "src/models/qwen38_flash_next/draft_vocab.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/device_model.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/executor.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "src/models/qwen38_flash_next/mtp_sampling.hpp"
#include "src/models/qwen38_flash_next/ngram.hpp"
#include "src/models/qwen38_flash_next/npu_retry.hpp"
#include "src/models/qwen38_flash_next/weights.hpp"
#ifdef GUFO_NPU
#include <map>
#include <string_view>

#include "src/cli/serve/logging.hpp"
#include "src/core/experimental_authorization.hpp"
#include "src/models/qwen38_flash_next/npu/chunk_retry.hpp"
#include "src/models/qwen38_flash_next/npu/request_stats.hpp"
#include "src/models/qwen38_flash_next/npu/server_prefill.hpp"
#include "src/models/qwen38_flash_next/npu/staging.hpp"
#endif

namespace gufo::models::qwen38_flash_next {
namespace {

// Park early-size snapshot blocks at load so the first capture of a session
// does not pay a fresh hipHostMalloc on the request path. Defined with the
// pinned block pool below.
void PrewarmSnapshotPool();

// Process-local session identity for snapshot lineage. In-memory snapshots
// never cross a process, so a counter is enough.
std::atomic<std::uint64_t> next_session_id{1};

// Wide-copy-span ceiling: GUFO_WIDE_SPAN (9..kWideRows) is the most the
// adaptive CopyWidthPolicy may reach; unset keeps the 8-row decode cap, so
// the wide path stays opt-in. Only copies may pass the cap (neural drafts
// keep their own width), and DecodeStep verifies wider chains through
// ForwardWide. The policy widens only while copy rounds keep committing
// their full width; see copy_width.hpp.
std::size_t WideCopySpan() {
  static const std::size_t rows = [] {
    const char* value = std::getenv("GUFO_WIDE_SPAN");
    if (value == nullptr)
      return std::size_t{0};
    const long parsed = std::strtol(value, nullptr, 10);
    if (parsed < 9 || parsed > rocm::Executor::kWideRows)
      return std::size_t{0};
    return static_cast<std::size_t>(parsed);
  }();
  return rows;
}

// Sampled drafting stops once the chain is unlikely to survive: each
// proposal multiplies an acceptance estimate looked up from the draft head's
// own top probability, and drafting ends when the product falls below
// kMtpSurvivalFloor (the dropped proposal is not verified). The decision
// uses only draft-side probabilities, so rejection-sampling verification
// keeps the target distribution exact. 0.25 drafts deeper, but the added
// rows are mostly rejected and throughput is flat (measured 2026-11-22);
// 0.40 stays. Prior table: P(accept | reached) by
// draft depth (first, later) and top-probability bin, measured over 2130
// full 7-draft cycles on Windows (2026-09-25); replayed offline it beat the
// per-cycle length controller by ~7.7% on held-out cycles. The runtime
// estimate comes from Session::accept_table_, seeded with this prior and
// refined online from every verified cycle.
inline constexpr std::array<float, 8> kMtpTopBins = {0.30F, 0.50F, 0.70F, 0.80F,
                                                     0.90F, 0.95F, 0.99F, 2.0F};
inline constexpr std::array<std::array<float, 8>, 2> kMtpAcceptByTop = {{
    {0.400F, 0.506F, 0.615F, 0.595F, 0.635F, 0.774F, 0.825F, 0.947F},
    {0.337F, 0.484F, 0.522F, 0.584F, 0.640F, 0.711F, 0.702F, 0.935F},
}};
constexpr float kMtpSurvivalFloor = 0.40F;

std::size_t MtpTopBin(const MtpProposal& proposal) {
  float top = 0;
  for (std::size_t i = 0; i < proposal.size; ++i) {
    top = std::max(top, proposal.probabilities[i]);
  }
  std::size_t bin = 0;
  while (top >= kMtpTopBins[bin]) {
    ++bin;
  }
  return bin;
}

// gfx1151, served repository prompts: 16,384-row chunks give each of the
// 512 routed experts about 320 rows instead of 80 at 4,096, so the gate/up
// and down tiles decode each expert's weights for far more tokens:
// 26.5K-token HTTP prompts +3%, about 4 GiB more scratch (upstream #933).
// The dense GEMMs launch their tiles in 4,096-row groups (GroupedRasterTile)
// so their activations stay cached. Prefill logits do not depend on the
// chunk size (pre-budget queries always take the dense attention tiles).
constexpr std::uint32_t kPrefillTailTokens = 128;

void AssignError(std::string* error_msg, std::string_view message) {
  if (error_msg != nullptr) {
    *error_msg = message;
  }
}

/// DraftVocabulary::kLatinText: special tokens, tokens whose bytes are
/// printable ASCII (or tab / newline / carriage return), and tokens that are
/// complete UTF-8 made of ASCII plus common typographic marks. Pieces of
/// multi-byte characters (most CJK, Cyrillic, accented letters) are left out.
std::vector<std::int32_t> LatinTextVocabulary(
    const tokenization::QwenTokenizer& tokenizer) {
  constexpr char32_t kTypographic[] = {
      0x2014, 0x2013, 0x201C, 0x201D, 0x2018, 0x2019, 0x2026, 0x2022, 0x2192,
      0x2190, 0x2248, 0x00D7, 0x00F7, 0x00B1, 0x00B0, 0x00B7, 0x00E9};
  const auto ascii = [](unsigned char b) {
    return (b >= 0x20 && b < 0x7F) || b == '\t' || b == '\n' || b == '\r';
  };
  std::vector<std::int32_t> ids;
  for (std::size_t id = 0; id < tokenizer.GetVocabSize(); ++id) {
    const auto token = static_cast<tokenization::TokenId>(id);
    if (tokenizer.IsSpecialToken(token)) {
      ids.push_back(static_cast<std::int32_t>(id));
      continue;
    }
    const std::string text = tokenizer.DecodeTokenCopy(token);
    bool keep = !text.empty();
    for (std::size_t i = 0; keep && i < text.size();) {
      const auto b = static_cast<unsigned char>(text[i]);
      if (b < 0x80) {
        keep = ascii(b);
        ++i;
        continue;
      }
      // A complete 2- or 3-byte UTF-8 sequence for an allowed mark.
      const std::size_t length = (b & 0xE0) == 0xC0   ? 2
                                 : (b & 0xF0) == 0xE0 ? 3
                                                      : 0;
      if (length == 0 || i + length > text.size()) {
        keep = false;
        break;
      }
      char32_t cp = length == 2 ? (b & 0x1F) : (b & 0x0F);
      for (std::size_t j = 1; j < length; ++j) {
        const auto c = static_cast<unsigned char>(text[i + j]);
        if ((c & 0xC0) != 0x80) {
          keep = false;
          break;
        }
        cp = (cp << 6) | (c & 0x3F);
      }
      keep = keep && std::find(std::begin(kTypographic), std::end(kTypographic),
                               cp) != std::end(kTypographic);
      i += length;
    }
    if (keep) {
      ids.push_back(static_cast<std::int32_t>(id));
    }
  }
  return ids;
}

constexpr std::array<char, 8> kSessionSnapshotMagic{'Q', 'F', 'N', 'S',
                                                    'E', 'S', 'S', '1'};

/// Host-side session fields ahead of the executor payload: the token
/// history and the logits of the last token.
struct SessionSnapshotHeader {
  std::array<char, 8> magic;
  std::uint32_t version;
  std::uint32_t vocab_size;
  std::uint32_t token_count;
  std::uint32_t hidden_rows;
  std::uint64_t executor_bytes;
  MtpLengthState draft_policy;
  std::uint32_t image_identity_bytes;
  std::uint32_t policy_concurrency;
  std::uint32_t reserved{0};
  PromptLookup::State lookup;
};
static_assert(std::is_trivially_copyable_v<SessionSnapshotHeader>);

std::uint64_t SessionSnapshotHostBytes(std::uint32_t token_count,
                                       std::uint32_t vocab_size,
                                       std::size_t image_bytes) {
  return sizeof(SessionSnapshotHeader) + image_bytes +
         std::uint64_t{token_count} * sizeof(std::int32_t) +
         std::uint64_t{vocab_size} * sizeof(float);
}

}  // namespace

Model::~Model() = default;

std::shared_ptr<Model> Model::Load(const std::string& model_path,
                                   const ModelOptions& options,
                                   std::string* error_msg) {
  std::shared_ptr<Model> m(new Model());
  if (options.decode_concurrency == 0 || options.decode_concurrency > 8) {
    AssignError(error_msg, "decode concurrency must be between one and eight");
    return nullptr;
  }
  if (options.max_draft_tokens == 0) {
    AssignError(error_msg, "draft token limit must be positive");
    return nullptr;
  }
  if (options.prefill_chunk_tokens == 0) {
    AssignError(error_msg, "prefill chunk must be positive");
    return nullptr;
  }
  if (!options.mtp_model_path.empty() &&
      options.max_draft_tokens > kMaxMtpDraftTokens) {
    AssignError(error_msg,
                "Flash-Next MTP supports at most seven draft tokens");
    return nullptr;
  }
  if (!options.mtp_model_path.empty() && !options.dflash_model_path.empty() &&
      !options.timed_routing) {
    AssignError(error_msg, "MTP and DFlash2 drafters are exclusive");
    return nullptr;
  }
  if (options.timed_routing &&
      (options.mtp_model_path.empty() || options.dflash_model_path.empty())) {
    AssignError(error_msg,
                "timed drafter routing needs both the MTP sidecar and the "
                "DFlash2 drafter");
    return nullptr;
  }
  if (options.lptune_strength > 0.0F) {
    if (options.lptune_model_path.empty()) {
      AssignError(error_msg, "LPTune strength requires a model path");
      return nullptr;
    }
    // MTP/DFlash2 drafters coexist with the one-shot target-state edit:
    // the edit touches target state only, before the first decode step.
    // Timed routing and the loop adapter stay off pending measurement.
    if (options.timed_routing || !options.loop_adapter_path.empty()) {
      AssignError(error_msg,
                  "LPTune v1 requires timed routing and the loop adapter "
                  "to be off");
      return nullptr;
    }
    LptuneWeights lptune;
    if (!LoadLptuneWeights(options.lptune_model_path, &lptune, error_msg))
      return nullptr;
    m->lptune_weights_ = std::move(lptune);
  }
  m->options_ = options;
  m->reader_ = core::GgufReader::OpenFile(model_path, error_msg);
  if (!m->reader_) {
    return nullptr;
  }
  auto weights = ModelWeights::Bind(*m->reader_, error_msg);
  if (!weights) {
    return nullptr;
  }
  m->weights_ = std::make_unique<ModelWeights>(std::move(*weights));
  const Config& c = m->weights_->config;
  if (options.max_context == 0 || options.max_context > c.context_length) {
    AssignError(error_msg, "context exceeds the model's " +
                               std::to_string(c.context_length) + " tokens");
    return nullptr;
  }
  try {
    m->vision_ = qwen::vision::Encoder::Open(
        model_path, options.vision_model_path, c.hidden_size);
  } catch (const std::exception& e) {
    AssignError(error_msg, e.what());
    return nullptr;
  }
  m->tokenizer_ =
      tokenization::QwenTokenizer::CreateFromGguf(*m->reader_, error_msg);
  if (!m->tokenizer_) {
    return nullptr;
  }
  if (c.ple_layer >= 0) {
    const auto& t = m->weights_->ple_table;
    m->ngram_ = NgramTable::Open(
        m->reader_->GetMappedRegions()[t.shard].file_descriptor, t.file_offset,
        t.rows, c.ple_head_dim, t.type, error_msg);
    if (!m->ngram_) {
      return nullptr;
    }
  }
  if (!options.mtp_model_path.empty()) {
    m->mtp_reader_ =
        core::GgufReader::OpenFile(options.mtp_model_path, error_msg);
    if (!m->mtp_reader_) {
      return nullptr;
    }
    auto mtp = MtpWeights::Bind(*m->mtp_reader_, c, error_msg);
    if (!mtp) {
      return nullptr;
    }
    m->mtp_weights_ = std::make_unique<MtpWeights>(std::move(*mtp));
  }
#ifdef GUFO_NPU
  // Opt-in only: the NPU path computes in 8-bit block floating point and is
  // not byte-exact, so it starts only for an explicit authorizing switch.
  std::shared_ptr<npu::ServerPrefill> npu_prefill;
  if (const char* on = std::getenv("GUFO_NPU_PREFILL");
      on != nullptr && std::string_view(on) == "1") {
    try {
      const auto authorization = core::ExperimentalAuthorization::Granted(
          core::ExperimentalFeature::Prefill, "GUFO_NPU_PREFILL=1");
      std::map<std::string, std::string> values;
      for (const char* name :
           {"GUFO_NPU_DIR", "GUFO_NPU_SLICES", "GUFO_NPU_GATE_SLICES",
            "GUFO_NPU_SHEXP", "GUFO_NPU_TIMEOUT_MS", "GUFO_NPU_KEEPALIVE",
            "GUFO_NPU_KEEPALIVE_MS", "GUFO_NPU_GUARD", "GUFO_NPU_HAL_MONITOR",
            "GUFO_NPU_CHIP_POWER", "GUFO_NPU_MEM_TRACE"}) {
        if (const char* value = std::getenv(name))
          values.emplace(name, value);
      }
      npu_prefill = std::make_shared<npu::ServerPrefill>(
          authorization, npu::ParseKnobs(authorization, values));
      if (!npu_prefill->Start())
        npu_prefill.reset();
    } catch (const std::exception& e) {
      server::Logger::Warn("npu", e.what());
      npu_prefill.reset();
    }
  }
#endif
  std::optional<LoopAdapter> loop;
  std::optional<Loop4Hc> loop4;
  if (!options.loop_adapter_path.empty()) {
    if (Loop4Hc::IsSidecar(options.loop_adapter_path)) {
      loop4 = Loop4Hc::Load(c, options.loop_adapter_path, options.loop_passes,
                            options.loop_prompt_split, error_msg);
      if (!loop4) {
        return nullptr;
      }
    } else {
      loop = LoopAdapter::Load(c, options.loop_adapter_path,
                               options.loop_passes, error_msg);
      if (!loop) {
        return nullptr;
      }
    }
  }
  m->device_ = rocm::DeviceModel::Upload(
      *m->weights_, *m->reader_, m->mtp_weights_.get(), m->mtp_reader_.get(),
      loop ? &*loop : nullptr, error_msg, loop4 ? &*loop4 : nullptr
#ifdef GUFO_NPU
      ,
      npu_prefill
#endif
  );
  if (!m->device_) {
    return nullptr;
  }
  if (m->mtp_weights_ && m->device_->output().rows > kMtpDraftVocab) {
    std::vector<std::int32_t> specials;
    for (std::uint32_t id = kMtpDraftVocab; id < m->device_->output().rows;
         ++id)
      if (m->tokenizer_->IsSpecialToken(id))
        specials.push_back(static_cast<std::int32_t>(id));
    // A vocabulary with more special tokens than table rows drafts over the
    // full head.
    if (specials.size() < kMtpDraftExtraRows) {
      m->draft_specials_ = static_cast<std::uint32_t>(specials.size());
      if (!m->device_->SetDraftVocab(kMtpDraftVocab, std::move(specials),
                                     error_msg))
        return nullptr;
      m->draft_subset_ = true;
    }
  }
  if (!options.dflash_model_path.empty()) {
    // The trunk's Q6_K head and IQ4_NL embedding were re-encoded to Q8_0 at
    // upload; the drafter reads those resident rows.
    const auto& embd = m->device_->token_embd();
    const auto& head = m->device_->output();
    if (embd.type != core::GgmlType::kQ8_0 ||
        head.type != core::GgmlType::kQ8_0 || embd.cols != c.hidden_size ||
        head.cols != c.hidden_size) {
      AssignError(error_msg,
                  "DFlash2 needs a Q8_0 token embedding and output head");
      return nullptr;
    }
    m->dflash_ = Dflash2::Open(options.dflash_model_path,
                               {.token_embd = embd.data,
                                .output = head.data,
                                .width = static_cast<int>(c.hidden_size),
                                .layers = static_cast<int>(c.num_layers),
                                .vocab = static_cast<int>(c.vocab_size)},
                               error_msg);
    if (!m->dflash_)
      return nullptr;
  }
  rocm::Executor::Options exec;
  exec.max_batch = m->PrefillCapacity();
  exec.max_logit_rows =
      (m->mtp_weights_ || m->dflash_)
          ? static_cast<std::uint32_t>(std::min<std::uint64_t>(
                exec.max_batch, std::uint64_t{options.max_draft_tokens} + 1))
          : 1;
  exec.max_speculative = exec.max_logit_rows;
  if (m->mtp_weights_ &&
      options.draft_vocabulary == DraftVocabulary::kLatinText) {
    exec.draft_vocab = LatinTextVocabulary(*m->tokenizer_);
  }
  exec.head_proxy = options.mtp_head_proxy;
  if (m->dflash_) {
    exec.dflash2_layers = m->dflash_->TargetLayers();
    exec.dflash2_mixed = m->dflash_->feature() == Dflash2::Feature::kMixedRead;
  }
  m->executor_ =
      rocm::Executor::Create(*m->device_, m->ngram_.get(), exec, error_msg);
  if (!m->executor_) {
    return nullptr;
  }
  /* initialize expert caching pool for Q8_0 tensor residency.
       (full unit setup and budget integration deferred to follow-up task). */
  m->pool_ = NULL;
  (void)m->pool_; /* silencing unused warning; pool is part of model state for
                     future use */
  PrewarmSnapshotPool();
  return m;
}

std::unique_ptr<Session> Model::CreateSession(core::SessionMode mode,
                                              std::uint32_t max_context,
                                              std::string* error_msg) {
  if (max_context == 0 || max_context > options_.max_context) {
    AssignError(error_msg, "session context is outside the model limits");
    return nullptr;
  }
  auto native = executor_->CreateSession(mode, max_context, error_msg);
  if (!native) {
    return nullptr;
  }
  if (vision_) {
    // Image-capable slots can first serve text. Prepare the stable RoPE
    // descriptor before any graphs capture a null pointer: replacing it
    // later destroys those graphs during image admission.
    try {
      native->PrepareVision(executor_->stream());
    } catch (const std::exception& exception) {
      AssignError(error_msg, exception.what());
      return nullptr;
    }
  }
  auto out = std::unique_ptr<Session>(
      new Session(shared_from_this(), std::move(native)));
  if (dflash_ && mode == core::SessionMode::kSpeculative &&
      !dflash_->NewState(&out->d2_, error_msg))
    return nullptr;
  // Timed routing needs both drafters resident in this session; anything
  // else leaves the router empty and the configured drafter in charge.
  if (options_.timed_routing && out->MtpEnabled() && out->D2Enabled())
    out->timed_router_.emplace();
  return out;
}

std::vector<std::int32_t> Model::Tokenize(std::string_view text) const {
  std::vector<std::int32_t> out;
  for (auto id : tokenizer_->Encode(text)) {
    out.push_back(static_cast<std::int32_t>(id));
  }
  return out;
}

std::string Model::Decode(std::span<const std::int32_t> tokens) const {
  std::vector<tokenization::TokenId> ids(tokens.begin(), tokens.end());
  return tokenizer_->Decode(ids);
}

std::string Model::TokenText(std::int32_t token) const {
  return tokenizer_->DecodeTokenCopy(static_cast<tokenization::TokenId>(token));
}

std::int32_t Model::EosToken() const noexcept {
  return static_cast<std::int32_t>(tokenizer_->GetEosTokenId());
}

bool Model::IsStopToken(std::int32_t token) const noexcept {
  return tokenizer_->IsStopToken(static_cast<tokenization::TokenId>(token));
}

std::uint32_t Model::VocabSize() const noexcept {
  return weights_->config.vocab_size;
}

std::uint32_t Model::PrefillCapacity() const noexcept {
  return std::min(options_.prefill_chunk_tokens, options_.max_context);
}

std::size_t Model::ClampPrefillStep(std::size_t offset, std::size_t count,
                                    std::size_t remaining) const noexcept {
  const std::size_t ratio =
      std::max<std::uint32_t>(1, weights_->config.compress_ratio);
  if (const auto over = (offset + count) % ratio;
      count < remaining && count > over)
    count -= over;
  return count;
}

bool Model::HasMtp() const noexcept {
  return device_->has_mtp();
}

void Model::LimitFrontierRows(std::uint32_t rows) noexcept {
  if (executor_ != nullptr)
    executor_->LimitFrontierRows(rows);
}

std::size_t Model::ExpandedQ8_0Tensors() const noexcept {
  std::size_t count = 0;
  for (const LayerWeights& layer : weights_->layers) {
    count += qwen38_flash_next::ExpandedQ8_0Tensors(layer);
  }
  return count;
}

bool Model::InDraftSubset(std::int32_t token) const {
  return token >= 0 && (static_cast<std::uint32_t>(token) < kMtpDraftVocab ||
                        tokenizer_->IsSpecialToken(
                            static_cast<tokenization::TokenId>(token)));
}

std::string Model::ModelName() const {
  return std::string(reader_->GetMetadataString("general.name")
                         .value_or("Qwen3.8-Flash-Next"));
}

const Config& Model::config() const noexcept {
  return weights_->config;
}

std::size_t Model::ResidentBytes() const noexcept {
  return device_->resident_bytes() + (vision_ ? vision_->ResidentBytes() : 0);
}

std::size_t Model::SessionBytes(core::SessionMode mode,
                                std::uint32_t context) const noexcept {
  const std::size_t vision =
      vision_ ? std::size_t{context} * (config().hidden_size * sizeof(float) +
                                        3 * sizeof(std::int32_t)) +
                    64
              : 0;
  return executor_->SessionBytes(mode, context,
                                 mode == core::SessionMode::kSpeculative
                                     ? executor_->max_speculative() - 1
                                     : 0) +
         (dflash_ && mode == core::SessionMode::kSpeculative
              ? dflash_->StateBytes()
              : 0) +
         vision;
}

std::size_t Model::DeferredScratchBytes() const {
  return executor_->DeferredScratchBytes();
}

void Model::SetPrefillYield(std::size_t groups,
                            std::function<void()> yield) const {
  if (groups < 2 || !yield) {
    executor_->SetLayerHook({}, {});
    return;
  }
  executor_->SetLayerHook(executor_->LayerHookBoundaries(groups),
                          std::move(yield));
}

std::size_t Session::AllocatedBytes() const noexcept {
  return session_->AllocatedBytes();
}

NgramTotals Session::NgramRowTotals() const noexcept {
  return session_->NgramRowTotals();
}

bool Session::MtpEnabled() const noexcept {
  return session_->mtp_enabled();
}

Session::Session(std::shared_ptr<Model> model,
                 std::unique_ptr<rocm::Session> session)
    : model_(std::move(model)),
      session_(std::move(session)),
      id_(next_session_id.fetch_add(1)),
      draft_length_(model_->options_.max_draft_tokens,
                    model_->DecodeConcurrency()),
      // GUFO_WIDE_SPAN is the adaptive ceiling; unset (0) keeps the 8-row cap.
      copy_width_(WideCopySpan()),
      draft_vocab_(kMtpDraftExtraRows - model_->draft_specials_) {
  if (session_->pinned_frontier() == nullptr)
    host_logits_.resize(model_->VocabSize());
  (void)MutableLogits();
  accept_table_.Seed(kMtpAcceptByTop, 32.0F);
}

bool Session::SyncDraftVocab(std::string* error_msg) {
  if (!model_->draft_subset_ || !MtpEnabled())
    return true;
  auto& exec = *model_->executor_;
  const auto first = model_->draft_specials_;
  if (draft_vocab_stale_ || draft_vocab_.scanned() > tokens_.size()) {
    if (!exec.ClearDraftRows(*session_, first, error_msg))
      return false;
    draft_vocab_.Reset();
    draft_vocab_stale_ = false;
  }
  const auto tabled = static_cast<std::uint32_t>(draft_vocab_.rare().size());
  draft_added_.clear();
  draft_vocab_.CatchUp(
      tokens_, [&](std::int32_t token) { return model_->InDraftSubset(token); },
      &draft_added_);
  return exec.AppendDraftRows(*session_, first + tabled, draft_added_,
                              error_msg);
}

Session::~Session() {
  Dflash2::FreeState(d2_);
}

std::uint32_t Session::Position() const noexcept {
  return session_->position();
}
std::uint32_t Session::ContextSize() const noexcept {
  return session_->max_context();
}

bool Session::EnsureFrontier(std::string* error_msg) const {
  if (!frontier_pending_) {
    return true;
  }
  frontier_pending_ = false;
  return model_->executor_->FinishFrontier(MutableLogits(), error_msg);
}

float* Session::MutableLogits() const noexcept {
  frontier_argmax_.reset();
  float* row = session_->pinned_frontier();
  if (row == nullptr)
    row = host_logits_.data();
  logits_ = {row, static_cast<std::size_t>(model_->VocabSize())};
  return row;
}

void Session::Reset() {
  (void)EnsureFrontier();
  valid_ = false;
  frontier_argmax_.reset();
  session_->Reset();
  lptune_applied_ = false;
  tokens_.clear();
  lookup_.Clear();
  views_.Clear();
  ForgetDraftVocab();
  hidden_base_ = 0;
  draft_length_.Reset();
  d2_.first = d2_.valid = d2_.pending = d2_.pending_end = 0;
  model_->executor_->MtpRewind(*session_, 0);
  ++epoch_;
  valid_ = true;
}

void Session::SetCancellationCheck(std::function<bool()> check) {
  session_->SetCancellationCheck(std::move(check));
}

void Session::ConfigureVision(
    std::shared_ptr<const qwen::vision::Prompt> prompt) {
  const auto identity = prompt ? prompt->IdentityForPrefix(tokens_.size())
                               : std::span<const std::uint8_t>{};
  if (!tokens_.empty() &&
      !std::ranges::equal(identity, ImageIdentity(tokens_.size())))
    Reset();
  const bool was_valid = valid_;
  valid_ = false;
  session_->ConfigureVision(prompt, model_->vision_,
                            model_->executor_->stream());
  image_prompt_ = std::move(prompt);
  valid_ = was_valid;
}

std::span<const std::uint8_t> Session::ImageIdentity(
    std::size_t token_count) const {
  return image_prompt_ ? image_prompt_->IdentityForPrefix(token_count)
                       : std::span<const std::uint8_t>{};
}

std::uint32_t Session::KeptHiddenRows() const noexcept {
  return MtpEnabled()
             ? static_cast<std::uint32_t>(tokens_.size() - hidden_base_)
             : 0;
}

std::uint64_t Session::SnapshotBytes() const {
  if (!valid_)
    return 0;
  return SessionSnapshotHostBytes(static_cast<std::uint32_t>(tokens_.size()),
                                  model_->VocabSize(),
                                  ImageIdentity(tokens_.size()).size()) +
         model_->executor_->SnapshotBytes(*session_, KeptHiddenRows());
}

std::unique_ptr<SessionSnapshot> Session::SaveSnapshot(
    std::string* error_msg, std::promise<void>* release) const {
  // TTFT anatomy probe (temporary): splits capture into frontier, block
  // allocation and device-copy walk. GUFO_TTFT_DEBUG=1.
  static const bool s_dbg = std::getenv("GUFO_TTFT_DEBUG") != nullptr;
  const auto t_entry = std::chrono::steady_clock::now();
  if (!valid_ || tokens_.empty() || tokens_.size() != session_->position() ||
      tokens_.size() > std::numeric_limits<std::uint32_t>::max()) {
    AssignError(error_msg, "snapshot needs a synced, non-empty context");
    return nullptr;
  }
  if (!EnsureFrontier(error_msg)) {
    return nullptr;
  }
  const auto t_frontier = std::chrono::steady_clock::now();
  const auto token_count = static_cast<std::uint32_t>(tokens_.size());
  const auto identity = ImageIdentity(token_count);
  const std::uint32_t hidden_rows = KeptHiddenRows();
  const std::uint64_t executor_bytes =
      model_->executor_->SnapshotBytes(*session_, hidden_rows);
  const std::uint64_t host_bytes = SessionSnapshotHostBytes(
      token_count, model_->VocabSize(), identity.size());
  std::unique_ptr<SessionSnapshot> snapshot(
      new SessionSnapshot(host_bytes + executor_bytes));
  const auto t_alloc = std::chrono::steady_clock::now();
  snapshot->source_id_ = id_;
  snapshot->source_epoch_ = epoch_;
  std::uint8_t* out = snapshot->data_;
  const SessionSnapshotHeader header{
      .magic = kSessionSnapshotMagic,
      .version = kSnapshotPayloadVersion,
      .vocab_size = model_->VocabSize(),
      .token_count = token_count,
      .hidden_rows = hidden_rows,
      .executor_bytes = executor_bytes,
      .draft_policy = draft_length_.State(),
      .image_identity_bytes = static_cast<std::uint32_t>(identity.size()),
      .policy_concurrency = model_->DecodeConcurrency(),
      .lookup = lookup_.Save(),
  };
  std::memcpy(out, &header, sizeof(header));
  out += sizeof(header);
  if (!identity.empty())
    std::memcpy(out, identity.data(), identity.size());
  out += identity.size();
  std::memcpy(out, tokens_.data(), tokens_.size() * sizeof(std::int32_t));
  out += tokens_.size() * sizeof(std::int32_t);
  std::memcpy(out, logits_.data(), logits_.size() * sizeof(float));
  out += logits_.size() * sizeof(float);
  if (!model_->executor_->SaveSnapshot(
          *session_, hidden_rows,
          std::span<std::uint8_t>(out,
                                  static_cast<std::size_t>(executor_bytes)),
          error_msg, release)) {
    return nullptr;
  }
  if (s_dbg) {
    const auto ms = [](std::chrono::steady_clock::time_point a,
                       std::chrono::steady_clock::time_point b) {
      return std::chrono::duration<double, std::milli>(b - a).count();
    };
    std::fprintf(stderr,
                 "[ttft-save] frontier=%.1f alloc=%.1f walk=%.1f mb=%.0f\n",
                 ms(t_entry, t_frontier), ms(t_frontier, t_alloc),
                 ms(t_alloc, std::chrono::steady_clock::now()),
                 double(executor_bytes) / (1024.0 * 1024.0));
  }
  return snapshot;
}

bool Session::RestoreSnapshot(const SessionSnapshot& snapshot,
                              std::string* error_msg) {
  // Resident rows are bit-identical only for the session that wrote them:
  // another session decodes with a different batch shape and rounding.
  const bool same_lineage =
      valid_ && snapshot.source_id_ == id_ && snapshot.source_epoch_ == epoch_;
  return RestorePayload(snapshot.bytes(), same_lineage, error_msg);
}

bool Session::RestoreSnapshot(std::span<const std::uint8_t> payload,
                              std::string* error_msg) {
  return RestorePayload(payload, false, error_msg);
}

bool Session::RestorePayload(std::span<const std::uint8_t> payload,
                             bool allow_reuse, std::string* error_msg) {
  if (!EnsureFrontier(error_msg)) {
    return false;
  }
  SessionSnapshotHeader header{};
  if (payload.size() < sizeof(header)) {
    AssignError(error_msg, "session snapshot is truncated");
    return false;
  }
  std::memcpy(&header, payload.data(), sizeof(header));
  if (header.magic != kSessionSnapshotMagic ||
      header.version != kSnapshotPayloadVersion) {
    AssignError(error_msg, "session snapshot format is not supported");
    return false;
  }
  if (header.vocab_size != model_->VocabSize() || header.token_count == 0 ||
      header.policy_concurrency != model_->DecodeConcurrency() ||
      header.token_count > ContextSize() ||
      (header.image_identity_bytes != 0 && header.image_identity_bytes != 32) ||
      payload.size() != SessionSnapshotHostBytes(header.token_count,
                                                 header.vocab_size,
                                                 header.image_identity_bytes) +
                            header.executor_bytes) {
    AssignError(error_msg, "session snapshot does not fit this session");
    return false;
  }
  auto restored_policy = draft_length_;
  if (!restored_policy.Restore(header.draft_policy)) {
    AssignError(error_msg, "session snapshot draft policy is invalid");
    return false;
  }
  const std::uint8_t* in = payload.data() + sizeof(header);
  std::vector<std::uint8_t> image_identity(in,
                                           in + header.image_identity_bytes);
  if (!image_identity.empty() &&
      !std::ranges::equal(image_identity, ImageIdentity(header.token_count))) {
    AssignError(error_msg,
                "image snapshot requires its matching prompt attachment");
    return false;
  }
  in += header.image_identity_bytes;
  std::vector<std::int32_t> tokens(header.token_count);
  std::memcpy(tokens.data(), in, tokens.size() * sizeof(std::int32_t));
  in += tokens.size() * sizeof(std::int32_t);
  std::vector<float> logits(header.vocab_size);
  std::memcpy(logits.data(), in, logits.size() * sizeof(float));
  in += logits.size() * sizeof(float);

  // The live session keeps every cache row behind a token prefix it already
  // holds; the restore then copies only the mutable state. Set before
  // ConfigureVision, which may reset a session that carried images.
  const bool prefix_matches =
      allow_reuse && valid_ && tokens.size() <= tokens_.size() &&
      std::equal(tokens.begin(), tokens.end(), tokens_.begin());
  if (image_identity.empty())
    ConfigureVision(nullptr);
  valid_ = false;
  rocm::Executor::SnapshotInfo info;
  const auto remaining = ContextSize() - header.token_count;
  auto next_drafts = MtpEnabled()
                         ? restored_policy.Choose(remaining ? remaining - 1 : 0,
                                                  header.token_count)
                         : 0;
  if (MtpEnabled() && model_->draft_subset_) {
    // The next request's sampler/head is not known yet. Avoid discarding
    // existing scratch that either eligible policy can use after restore.
    next_drafts = std::max(next_drafts,
                           restored_policy.Choose(remaining ? remaining - 1 : 0,
                                                  header.token_count, 0, true));
  }
  if (!model_->executor_->RestoreSnapshot(
          *session_,
          std::span<const std::uint8_t>(
              in, static_cast<std::size_t>(header.executor_bytes)),
          &info, error_msg, next_drafts, prefix_matches)) {
    Reset();
    return false;
  }
  if (info.position != header.token_count ||
      info.hidden_rows != header.hidden_rows) {
    Reset();
    AssignError(error_msg, "session snapshot positions are inconsistent");
    return false;
  }
  tokens_ = std::move(tokens);
  // Reject malformed lookup state outright (it would misalign the cursor).
  if (!PromptLookup::Valid(header.lookup, tokens_.size())) {
    Reset();
    AssignError(error_msg, "session snapshot lookup state is inconsistent");
    return false;
  }
  lookup_.Restore(header.lookup);
  // Views are rebuilt from the restored prompt on the next request; a
  // restored session copies from its context until then.
  views_.Clear();
  ForgetDraftVocab();
  std::copy_n(logits.data(), logits.size(), MutableLogits());
  anchor_candidates_valid_ = false;
  hidden_base_ = info.position - info.hidden_rows;
  draft_token_ = 0;
  draft_length_ = restored_policy;
  d2_.first = d2_.valid = d2_.pending = d2_.pending_end = 0;
  stats_ = {};
  // A copying restore rewrote the resident rows with another path's bytes.
  if (!info.reused_rows)
    ++epoch_;
  valid_ = true;
  return true;
}

namespace {

// A device copy reads resident host pages at full bandwidth; pageable pages
// fault in 4 KiB at a time. Pin within a bounded lifetime budget; overflow
// uses the heap, which returns memory to the OS on free.
constexpr std::uint64_t kPinnedSnapshotBytes = 2ULL << 30;
std::atomic<std::uint64_t> pinned_snapshot_bytes{0};

// The HIP runtime on Windows caches every hipHostFree'd pinned block by size
// class and keeps it committed, so distinct allocation sizes accumulate
// forever. A growing conversation snapshots a new maximum every turn, which
// would add one cached block per turn. Round to a sparse power-of-two ladder
// (few classes, reused by the runtime's cache) so cached blocks are recycled.
// Charge the budget per live allocation: serve holds several snapshots at
// once, so charging once per class would pin unbounded memory.
constexpr std::uint64_t kMinSnapshotBlockBytes = 64ULL << 20;

// The runtime does not hand a freed block back cheaply: a capture re-locking
// a fresh 256 MiB block pays ~34 ms of page fault and zero-fill every turn.
// Keep freed blocks on a free list instead and hand them out again; locked,
// resident pages are reused at zero cost. Parked blocks stay charged to the
// budget; when it is exhausted they are evicted (unlocked) for the new block.
struct PinnedBlockPool {
  std::mutex mu;
  std::vector<std::pair<std::uint8_t*, std::uint64_t>> parked;
};

PinnedBlockPool& BlockPool() {
  static PinnedBlockPool pool;
  return pool;
}

std::uint8_t* AllocateSnapshotBytes(std::uint64_t size, std::uint64_t* capacity,
                                    bool* pinned) {
  std::uint64_t block = kMinSnapshotBlockBytes;
  while (block < size) {
    block <<= 1;
  }
  auto& pool = BlockPool();
  {
    const std::lock_guard lock(pool.mu);
    size_t best = pool.parked.size();
    for (size_t i = 0; i < pool.parked.size(); ++i) {
      if (pool.parked[i].second >= block &&
          (best == pool.parked.size() ||
           pool.parked[i].second < pool.parked[best].second))
        best = i;
    }
    if (best != pool.parked.size()) {
      auto* data = pool.parked[best].first;
      *capacity = pool.parked[best].second;
      pool.parked.erase(pool.parked.begin() + best);
      *pinned = true;
      return data;
    }
  }
  bool charged = false;
  if (block <= kPinnedSnapshotBytes) {
    for (bool retry = true; retry;) {
      const auto used =
          pinned_snapshot_bytes.fetch_add(block, std::memory_order_relaxed);
      if (used + block <= kPinnedSnapshotBytes) {
        charged = true;
        break;
      }
      pinned_snapshot_bytes.fetch_sub(block, std::memory_order_relaxed);
      std::pair<std::uint8_t*, std::uint64_t> victim{nullptr, 0};
      {
        const std::lock_guard lock(pool.mu);
        if (pool.parked.empty())
          break;
        victim = pool.parked.back();
        pool.parked.pop_back();
      }
      (void)hipHostFree(victim.first);
      pinned_snapshot_bytes.fetch_sub(victim.second, std::memory_order_relaxed);
    }
  }
  if (charged) {
    void* memory = nullptr;
    if (hipHostMalloc(&memory, block) == hipSuccess) {
      *capacity = block;
      *pinned = true;
      return static_cast<std::uint8_t*>(memory);
    }
    pinned_snapshot_bytes.fetch_sub(block, std::memory_order_relaxed);
  }
  *capacity = size;
  *pinned = false;
  return new std::uint8_t[size];
}

void ReleaseSnapshotBytes(std::uint8_t* data, bool pinned,
                          std::uint64_t capacity) {
  if (pinned) {
    auto& pool = BlockPool();
    const std::lock_guard lock(pool.mu);
    pool.parked.emplace_back(data, capacity);
    return;
  }
  delete[] data;
}

void PrewarmSnapshotPool() {
  // Park one early-size block at load: turn one's boundary capture then starts
  // from a locked, resident block. A fresh hipHostMalloc of this size faults
  // and zero-fills for ~35-40 ms, which would otherwise sit on the first
  // request's critical path between the two prefill passes.
  // Two blocks: one per live snapshot on a turn. A boundary capture holds
  // its block until the post-token snapshot replaces it, so a single
  // parked block left every post-token capture paying a fresh
  // hipHostMalloc (~38 ms) that stalls the first decode step.
  constexpr std::uint64_t kPrewarmBlockBytes = 256ULL << 20;
  auto& pool = BlockPool();
  for (int i = 0; i < 2; ++i) {
    void* memory = nullptr;
    if (hipHostMalloc(&memory, kPrewarmBlockBytes) != hipSuccess) {
      return;
    }
    pinned_snapshot_bytes.fetch_add(kPrewarmBlockBytes,
                                    std::memory_order_relaxed);
    const std::lock_guard lock(pool.mu);
    pool.parked.emplace_back(static_cast<std::uint8_t*>(memory),
                             kPrewarmBlockBytes);
  }
}

}  // namespace

SessionSnapshot::SessionSnapshot(std::uint64_t size) : size_(size) {
  data_ = AllocateSnapshotBytes(size, &capacity_, &pinned_);
  if (pinned_)
    return;
  // Snapshot copies first-touch hundreds of MiB. Let Linux back the interior
  // with transparent huge pages instead of faulting one 4 KiB page at a time.
  // Advise only complete pages belonging to this allocation; this is optional
  // and does not pin memory or change the serialized payload.
  const long page = sysconf(_SC_PAGESIZE);
  if (page > 0) {
    const auto address = reinterpret_cast<std::uintptr_t>(data_);
    const auto skip = (page - address % page) % page;
    if (capacity_ > skip) {
      const auto length = (capacity_ - skip) / page * page;
      if (length != 0)
        (void)madvise(data_ + skip, length, MADV_HUGEPAGE);
    }
  }
}

SessionSnapshot::~SessionSnapshot() {
  ReleaseSnapshotBytes(data_, pinned_, capacity_);
}

bool SessionSnapshot::CopyTo(
    std::span<std::uint8_t> destination) const noexcept {
  if (destination.size() != size_) {
    return false;
  }
  std::memcpy(destination.data(), data_, size_);
  return true;
}

bool Session::DraftReplay(std::int32_t next_token,
                          std::vector<std::int32_t>* replay,
                          std::int32_t* hidden_row,
                          std::string* error_msg) const {
  // The draft block trails the trunk: MTP position i consumes token i+1 and
  // the trunk's hidden of position i, so positions up to the current one are
  // replayed once their successor token is known. The session keeps hidden
  // rows of positions [hidden_base_, tokens_.size()).
  rocm::Executor& exec = *model_->executor_;
  const auto size = static_cast<std::uint32_t>(tokens_.size());
  const std::uint32_t mp = exec.MtpPosition(*session_);
  if (mp >= size) {
    return true;
  }
  if (mp < hidden_base_) {
    AssignError(error_msg, "draft block fell behind the kept hidden rows");
    return false;
  }
  replay->assign(tokens_.begin() + mp + 1, tokens_.end());
  replay->push_back(next_token);
  *hidden_row = static_cast<std::int32_t>(mp - hidden_base_);
  return true;
}

bool Session::DraftCatchUp(std::int32_t next_token, bool propose,
                           std::string* error_msg,
                           MtpCandidateLogits* candidates, bool draft_subset) {
  std::vector<std::int32_t> replay;
  std::int32_t hidden_row = 0;
  if (!DraftReplay(next_token, &replay, &hidden_row, error_msg))
    return false;
  if (replay.empty())
    return true;
  auto& exec = *model_->executor_;
  if (!exec.MtpForward(
          *session_, replay, hidden_row,
          {.token = propose && candidates == nullptr ? &draft_token_ : nullptr,
           .confidence = &draft_confidence_,
           .candidates = candidates,
           .kv_only = !propose,
           .draft_subset = draft_subset},
          error_msg)) {
    return false;
  }
  return true;
}

bool Session::DraftCatchUpBatch(std::span<const AdvanceRequest> requests,
                                std::string* error_msg,
                                std::span<const std::uint8_t> propose) {
  if (requests.empty())
    return true;
  if (!propose.empty() && propose.size() != requests.size()) {
    AssignError(error_msg, "draft catch-up head count differs from requests");
    return false;
  }
  auto& exec = *requests.front().session->model_->executor_;
  std::vector<std::vector<std::int32_t>> replays(requests.size());
  std::vector<rocm::Executor::MtpBatchItem> items;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    auto& session = *requests[i].session;
    if (!session.MtpEnabled())
      continue;
    std::int32_t hidden_row = 0;
    if (!session.DraftReplay(requests[i].token, &replays[i], &hidden_row,
                             error_msg))
      return false;
    if (replays[i].empty())
      continue;
    items.push_back({session.session_.get(), replays[i], hidden_row,
                     propose.empty() || !propose[i]});
  }
  return items.empty() || exec.MtpForwardBatch(items, error_msg);
}

bool Session::Feed(std::span<const std::int32_t> tokens, std::string* error_msg,
                   bool prefill, std::span<const std::int32_t> after) {
  const bool dbg = ttft_probe::On();
  if (dbg)
    ttft_probe::Log("feed-enter", ttft_probe::NowMs(), tokens.size());
  if (!EnsureFrontier(error_msg)) {
    return false;
  }
  rocm::Executor& exec = *model_->executor_;
#ifdef GUFO_NPU
  if (npu::ProcessFailed()) {
    exec.ReleaseNpuRetryBackup();
  }
#endif
  for (std::size_t off = 0; off < tokens.size();) {
    const auto remaining = tokens.size() - off;
    // Fits-through capacity lets a final chunk absorb the 128-token tail.
    const auto capacity = remaining <= exec.max_batch()
                              ? exec.max_batch()
                              : model_->PrefillCapacity();
    bool npu_on = false;
#ifdef GUFO_NPU
    const auto npu_prefill = model_->device_->npu_prefill();
    npu_on = prefill && npu_prefill && npu_prefill->ready();
#endif
    // A lane takes whole 4096-token groups, so a chunk keeps the wider GPU
    // batching and the lane takes every group in it (up to four).
    const std::size_t room = std::min<std::size_t>(capacity, remaining);
    std::size_t n = npu_on && room > 4096 ? room - room % 4096 : room;
    n = model_->ClampPrefillStep(off, n, remaining);
    const double t_fwd = ttft_probe::NowMs();
    const auto chunk = tokens.subspan(off, n);
    if (MtpEnabled() && !tokens_.empty() &&
        !DraftCatchUp(chunk[0], false, error_msg)) {
      return false;
    }
    const auto mode = prefill ? rocm::Executor::ForwardMode::kPrefill
                              : rocm::Executor::ForwardMode::kDecode;
    // The chunk this loop, or the following Sync, takes next.
    const auto rest = off + n < tokens.size() ? tokens.subspan(off + n) : after;
    const auto next = rest.first(std::min<std::size_t>(
        rest.size() <= exec.max_batch() ? exec.max_batch()
                                        : model_->PrefillCapacity(),
        rest.size()));
    anchor_candidates_valid_ = false;
#ifdef GUFO_NPU
    // L-REL-2: a chunk the NPU may take is backed up so it can run again on the
    // GPU. Chunks that cannot use a lane (not whole 4096 groups, a hold that
    // stays on) are not.
    const auto* pref = npu_on ? npu_prefill.get() : nullptr;
    bool backed_up = false;
    if (pref &&
        npu::ShouldBackupChunk(
            true,
            npu::QualifiedChunk(static_cast<unsigned>(n), exec.max_batch()),
            pref->HoldWillStay())) {
      std::string backup_error;
      backed_up = exec.SaveNpuRetryBackup(*session_, &backup_error);
      static std::atomic<bool> unavailable_logged{false};
      if (!backed_up && !unavailable_logged.exchange(true)) {
        server::Logger::Warn(
            "npu",
            "GPU retry of a faulted NPU chunk is unavailable: " + backup_error);
      }
    }
    const bool failed_before = npu::ProcessFailed();
    const auto serial_before = pref ? pref->chunk_serial() : 0;
    const auto noted_before = npu::RequestChunksNoted();
#endif
    bool forwarded = exec.Forward(*session_, chunk, 1, MutableLogits(), mode,
                                  error_msg, /*verify_candidates=*/false, next);
    if (ttft_probe::On()) {
      double ple_ms = 0.0;
      std::uint32_t ple_n = 0;
      exec.DrainPleWait(&ple_ms, &ple_n);
      ttft_probe::Log("forward", ttft_probe::NowMs(), n,
                      ttft_probe::NowMs() - t_fwd);
      ttft_probe::Log("ple-wait", ttft_probe::NowMs(), ple_n, ple_ms);
    }
#ifdef GUFO_NPU
    if (backed_up) {
      double copy_ms = -1;
      if (!exec.NpuRetryBackupMs(&copy_ms))
        copy_ms = -1;
      const bool used = npu::ChunkUsedThisAttempt(
          serial_before, pref->chunk_serial(), pref->ChunkUsed());
      if (used &&
          npu::BackupBelongsToChunk(noted_before, npu::RequestChunksNoted()))
        npu::NoteChunkBackup(copy_ms);
      if (!forwarded && npu::ShouldRetryChunk(
                            failed_before, npu::ProcessFailed(), used, true)) {
        const auto chunk_number =
            npu::Stats().chunks.load(std::memory_order_relaxed);
        const auto started = std::chrono::steady_clock::now();
        std::string retry_error;
        forwarded = exec.RestoreNpuRetryBackup(*session_, &retry_error);
        forwarded =
            forwarded && exec.Forward(*session_, chunk, 1, MutableLogits(),
                                      mode, &retry_error,
                                      /*verify_candidates=*/false, next);
        if (forwarded) {
          npu::Faults().gpu_retries.fetch_add(1, std::memory_order_relaxed);
          server::Logger::Warn(
              "npu", npu::FormatChunkRetryWarning(
                         chunk_number, copy_ms,
                         std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - started)
                             .count()));
        } else if (error_msg) {
          *error_msg += "; GPU retry failed: " + retry_error;
        }
      }
    }
    // The NPU is off for the process once it failed: the buffer is dead weight.
    if (npu::ProcessFailed())
      exec.ReleaseNpuRetryBackup();
#endif
    if (!forwarded) {
      return false;
    }
    if (D2Enabled())
      D2Commit(tokens_.size(), static_cast<std::uint32_t>(n));
    hidden_base_ = static_cast<std::uint32_t>(
        tokens_.size() + n - std::min<std::size_t>(n, exec.max_speculative()));
    tokens_.insert(tokens_.end(), chunk.begin(), chunk.end());
    off += n;
  }
  return true;
}

bool Session::Sync(std::span<const std::int32_t> prompt, std::string* error_msg,
                   std::span<const std::int32_t> next) {
  if (prompt.empty()) {
    AssignError(error_msg, "prompt is empty");
    return false;
  }
  if (prompt.size() > ContextSize()) {
    AssignError(error_msg, "prompt exceeds the session context");
    return false;
  }
  // Every Sync starts a new request: reset the copy cursor so the first
  // speculative step does not copy across the request boundary.
  lookup_.BeginRequest();
  views_.Clear();
  if (!valid_)
    Reset();
  // Recurrent state cannot be rewound, so any divergence restarts the
  // session; an extension only feeds the new tail.
  std::size_t common = 0;
  while (common < tokens_.size() && common < prompt.size() &&
         tokens_[common] == prompt[common]) {
    ++common;
  }
  if (common == prompt.size() && common == tokens_.size()) {
    return true;
  }
  if (common != tokens_.size()) {
    Reset();
    common = 0;
  }
  valid_ = false;
  const bool ok = Feed(prompt.subspan(common), error_msg, true, next);
  valid_ = ok;
  if (ok && model_->options_.lptune_strength > 0.0F && !lptune_applied_ &&
      model_->lptune_weights_) {
    // LPTune: one-shot GDN state edit after prefill, before the first decode
    // token is processed. Once per conversation; Session::Reset clears the
    // guard so a divergent restart re-edits the fresh state.
    if (!model_->executor_->ApplyLptune(*session_, *model_->lptune_weights_,
                                        model_->options_.lptune_strength,
                                        error_msg))
      return false;
    lptune_applied_ = true;
  }
  return ok;
}

bool Session::Evaluate(std::int32_t token, std::string* error_msg) {
  if (!valid_) {
    AssignError(error_msg,
                "session needs a successful Sync after a failed operation");
    return false;
  }
  if (tokens_.size() >= ContextSize()) {
    AssignError(error_msg, "session context is full");
    return false;
  }
  valid_ = false;
  const bool ok = Feed(std::span<const std::int32_t>(&token, 1), error_msg);
  valid_ = ok;
  return ok;
}

std::uint32_t Session::MaxVerifyWidth() const noexcept {
  return MtpEnabled() ? model_->executor_->max_speculative() : 1;
}

bool Session::TeacherForce(std::span<const std::int32_t> tokens,
                           std::vector<float>* rows, std::string* error_msg,
                           bool prefill) {
  if (!valid_ || tokens_.empty()) {
    AssignError(error_msg, "teacher forcing needs a synced session");
    return false;
  }
  if (!EnsureFrontier(error_msg)) {
    return false;
  }
  const std::size_t n = tokens.size();
  if (n == 0 || (prefill ? MtpEnabled() : n > MaxVerifyWidth()) ||
      tokens_.size() + n > ContextSize()) {
    AssignError(error_msg, "teacher forcing width or context out of range");
    return false;
  }
  rocm::Executor& exec = *model_->executor_;
  const std::size_t vocab = model_->VocabSize();
  rows->resize(n * vocab);
  valid_ = false;
  anchor_candidates_valid_ = false;
  // The same Forward calls DecodeStep makes: a one-token decode, or a verify
  // pass whose every row is kept (the draft head is never consulted).
  // Prefill arithmetic is the same at every chunk width.
  const auto mode = prefill  ? rocm::Executor::ForwardMode::kPrefill
                    : n == 1 ? rocm::Executor::ForwardMode::kDecode
                             : rocm::Executor::ForwardMode::kVerify;
  if (!exec.Forward(*session_, tokens, static_cast<std::uint32_t>(n),
                    rows->data(), mode, error_msg) ||
      (mode == rocm::Executor::ForwardMode::kVerify &&
       !exec.Rollback(*session_, static_cast<std::uint32_t>(n), error_msg))) {
    return false;
  }
  const std::size_t pos0 = tokens_.size();
  std::copy_n(rows->data() + (n - 1) * vocab, vocab, MutableLogits());
  tokens_.insert(tokens_.end(), tokens.begin(), tokens.end());
  if (D2Enabled() && mode != rocm::Executor::ForwardMode::kVerify)
    D2Commit(pos0, static_cast<std::uint32_t>(n));
  valid_ = true;
  return true;
}

struct Session::PendingDecode {
  std::vector<std::int32_t> chain;
  std::vector<MtpProposal> proposals;
  std::uint32_t base{0};
  bool speculative{false};
  bool sampled{false};
  bool gpu_greedy{false};
  bool gpu_verification{false};
  // Sampled verification reads candidate lists, so the verified rows stay on
  // the GPU; FinishDecode fetches them only for a fallback.
  bool rows_on_device{false};
  std::size_t width{0};
  /// The chain stops after a proposal below its gate (GateStops).
  bool gated{false};
  float draft_confidence{1.0F};
  std::optional<sampling::SamplerState> draft_sampler;
  std::uint64_t draft_rng{0};
  MtpCandidateLogits candidates;
  std::int32_t draft{0};
  /// Trailing chain tokens copied by prompt lookup (after the MTP drafts).
  std::uint32_t lookup{0};
  /// Copy budget for this cycle (0 disables copying for the step).
  std::size_t lookup_cap{0};
  /// Committed index the copied tokens continue.
  std::size_t lookup_start{0};
  /// Where this cycle's copy continues in the prompt's views; set when the
  /// copy came from a view rather than the committed tokens.
  std::optional<speculative::ViewResume> view_resume;
  /// This cycle's chain used the adaptive wide-copy width (solo greedy).
  bool wide_cap{false};
  bool draft_subset{false};  ///< this cycle drafts through the subset head
  bool sampled_subset_cost{false};
  MtpBackoff backoff_mode{MtpBackoff::kDefault};
  std::uint32_t policy_concurrency{0};
  /// ModelOptions::mtp_survival for this cycle (sampled, unplanned).
  bool survival{false};
  /// Product of the kept proposals' acceptance estimates this cycle so far.
  float alive{1.0F};
  /// DFlash2: this cycle drafts with the DFlash2 drafter.
  bool d2{false};
  bool d2_proposed{false};
  std::uint32_t d2_drafts{0};
  /// The drafts' top-candidate probabilities (calibration).
  std::array<float, Dflash2::kMaxDraft> d2_top{};
  /// Row of `base` in the verifying batch pass.
  std::uint32_t batch_offset{0};
  /// Timed drafter routing: this cycle is router-eligible (solo) and when it
  /// started. FinishDecode prices the whole cycle against the router.
  bool timed{false};
  std::chrono::steady_clock::time_point timed_start{};
};

namespace {

/// The exact target distribution of `row` from its candidate list, or
/// nothing when the list cannot prove it (then the caller uses the row).
std::optional<sampling::SamplingDistribution> FastDistribution(
    const sampling::SamplerState& sampler, const MtpCandidateLogits& list,
    std::span<const float> row) {
  return sampler.DistributionFromTop(std::span(list.logits).first(list.size),
                                     std::span(list.ids).first(list.size),
                                     row.size());
}

/// True when every finite candidate still matches `row` bit for bit: the
/// list was selected from this very row.
bool CandidatesMatch(const MtpCandidateLogits& list,
                     std::span<const float> row) {
  for (std::size_t i = 0; i < list.size; ++i) {
    if (!std::isfinite(list.logits[i])) {
      continue;
    }
    if (list.ids[i] >= row.size() ||
        std::memcmp(&list.logits[i], &row[list.ids[i]], sizeof(float)) != 0) {
      return false;
    }
  }
  return true;
}

/// Views propose from the build thread's timing, so a seeded sampled request
/// (whose output must replay) keeps to the context's own copies.
bool ViewsMayVary(bool sampled, const sampling::SamplerState& sampler) {
  return !sampled || sampler.config().seed < 0;
}

}  // namespace

bool Session::GateStops(const PendingDecode& pending) {
  if (!pending.gated)
    return false;
  return pending.sampled
             ? pending.proposals.back().probability < kMtpSampledGateProbability
             : pending.draft_confidence < kMtpGateProbability;
}

void Session::AppendDraft(PendingDecode& pending) {
  if (pending.sampled) {
    pending.proposals.push_back(SampleMtpProposal(
        pending.candidates, *pending.draft_sampler, &pending.draft_rng));
    pending.draft = static_cast<std::int32_t>(pending.proposals.back().token);
    pending.draft_sampler->Accept(pending.proposals.back().token);
  }
  pending.chain.push_back(pending.draft);
}

bool Session::AppendCopied(PendingDecode& pending, std::int32_t token,
                           bool stop_at_eos) {
  pending.chain.push_back(token);
  if (pending.sampled) {
    // A point-mass proposal: accepted with the target's p(token), and a
    // rejection resamples from the target with the token removed.
    MtpProposal proposal;
    proposal.ids[0] = static_cast<sampling::TokenId>(token);
    proposal.probabilities[0] = 1.0F;
    proposal.size = 1;
    proposal.token = proposal.ids[0];
    proposal.probability = 1.0F;
    pending.proposals.push_back(proposal);
  }
  return stop_at_eos && model_->IsStopToken(token);
}

void Session::StartPromptViews() {
  const auto state = lookup_.Save();
  if (state.request_start == PromptLookup::kNoState)
    return;
  speculative::ViewTokenizer tokenizer;
  const auto model = model_;
  tokenizer.append = [model](std::uint32_t id, std::string& text) {
    const auto& tok = model->tokenizer();
    if (id >= tok.GetVocabSize() || tok.IsSpecialToken(id))
      return false;
    text += tok.DecodeTokenCopy(id);
    return true;
  };
  tokenizer.encode = [model](std::string_view text,
                             std::vector<std::uint32_t>& ids) {
    const auto more =
        model->tokenizer().Encode(text, {.parse_special_tokens = false});
    ids.insert(ids.end(), more.begin(), more.end());
  };
  std::vector<std::uint32_t> prompt(state.request_start);
  for (std::size_t i = 0; i < prompt.size(); ++i)
    prompt[i] = static_cast<std::uint32_t>(tokens_[i]);
  views_.Build(prompt, std::move(tokenizer));
}

bool Session::AppendLookup(PendingDecode& pending, bool stop_at_eos,
                           std::size_t minimum, bool require_resume) {
  const auto cap = pending.lookup_cap;
  if (pending.chain.size() >= cap) {
    return false;
  }
  if (stop_at_eos && model_->IsStopToken(pending.chain.back())) {
    return false;
  }
  const std::size_t key_minimum = pending.sampled
                                      ? PromptLookup::kSampledMinMatch
                                      : PromptLookup::kMinMatch;
  const auto match =
      lookup_.Find(tokens_, pending.chain, key_minimum, require_resume);
  // The prompt as a reply may write it back (numbered lines without their
  // numbers, a JSON string's content): a view copy must hold what the prompt
  // itself does not, and match longer than the context's own.
  speculative::ViewCopy view{};
  if (views_.built()) {
    const auto state = lookup_.Save();
    if (state.request_start != PromptLookup::kNoState) {
      view = views_.Find(std::span(tokens_).subspan(state.request_start),
                         pending.chain, key_minimum, match.length,
                         cap - pending.chain.size(), false);
    }
  }
  if (match.length == 0 && view.match == 0) {
    return false;
  }
  if (view.match != 0) {
    // The view's continuation is the copy, to its end and the cycle's budget.
    const std::size_t room = cap - pending.chain.size();
    std::size_t count = 0;
    for (; count < std::min(room, view.tokens.size()); ++count) {
      if (AppendCopied(pending, view.tokens[count], stop_at_eos)) {
        ++count;
        break;
      }
    }
    pending.lookup = static_cast<std::uint32_t>(count);
    pending.lookup_start = 0;
    pending.view_resume =
        speculative::ViewResume{.json = view.json, .start = view.start};
    pending.width = pending.chain.size();
    return count != 0;
  }
  pending.view_resume.reset();
  // A source that ends where the context does repeats it with period
  // context - match.start: past the committed history, the copy continues
  // from the chain and its own proposals. Within a repeated token or short
  // cycle (padding, separators) the newest, longest match is one period
  // back; capped at the history, it copied one period a cycle and never
  // reached the copy-first or wide-copy widths. A sampled request indexes
  // only its prompt, and its copies stay within that source.
  const std::size_t history = tokens_.size();
  const std::size_t indexed = lookup_.IndexedTokens();
  const std::size_t room = cap - pending.chain.size();
  const std::size_t available = pending.sampled || indexed < history
                                    ? std::min(room, indexed - match.start)
                                    : room;
  if (available < minimum)
    return false;
  std::size_t count = 0;
  for (; count < available; ++count) {
    const std::size_t at = match.start + count;
    const std::int32_t token =
        at < history ? tokens_[at] : pending.chain[at - history];
    if (AppendCopied(pending, token, stop_at_eos)) {
      ++count;
      break;
    }
  }
  pending.lookup = static_cast<std::uint32_t>(count);
  pending.lookup_start = match.start;
  pending.width = pending.chain.size();
  return count != 0;
}

void Session::D2Commit(std::size_t pos0, std::uint32_t keep,
                       std::uint32_t offset) {
  if (!D2Enabled() || keep == 0)
    return;
  auto& exec = *model_->executor_;
  model_->dflash_->Rebuild(exec.stream(), d2_);
  const auto f = exec.LastDflashFeatures();
  // the captured range holding the last kept row, from its start
  const std::uint32_t end = offset + keep;
  const rocm::Executor::DflashRange* range = nullptr;
  for (std::uint32_t i = 0; i < f.count; ++i)
    if (end - 1 >= f.ranges[i].first &&
        end - 1 < f.ranges[i].first + f.ranges[i].rows)
      range = &f.ranges[i];
  if (f.data == nullptr || range == nullptr) {
    // no features: the context restarts after these rows
    d2_.first = d2_.valid = pos0 + keep;
    return;
  }
  // only the last window of rows is ever read
  const std::uint32_t lo =
      std::max({offset, range->first,
                end > Dflash2::kWindow
                    ? end - static_cast<std::uint32_t>(Dflash2::kWindow)
                    : 0U});
  model_->dflash_->Inject(
      exec.stream(), d2_,
      f.data + static_cast<std::size_t>(range->row + (lo - range->first)) *
                   model_->dflash_->FeatureValues(),
      pos0 + (lo - offset), static_cast<int>(end - lo));
}

Dflash2::Request Session::D2Request(const PendingDecode& pending,
                                    const sampling::SamplerState& sampler,
                                    std::int32_t anchor) {
  Dflash2::Request rq;
  rq.st = &d2_;
  rq.anchor = anchor;
  rq.pos = pending.base;
  rq.n = static_cast<int>(pending.width) - 1;
  rq.sampled = pending.sampled;
  if (pending.sampled) {
    const auto& cfg = sampler.config();
    rq.temperature = cfg.temperature;
    rq.top_p = cfg.top_p > 0 && cfg.top_p < 1 ? cfg.top_p : 1.0F;
    rq.min_p = cfg.min_p > 0 ? cfg.min_p : 0.0F;
    // the proposal stream's own uniforms (PrepareDecode's draft_rng)
    std::uint64_t rng = pending.draft_rng;
    for (auto& u : rq.u)
      u = static_cast<float>(sampling::Uniform(&rng));
    for (auto& u : rq.redraw)
      u = static_cast<float>(sampling::Uniform(&rng));
  }
  return rq;
}

void Session::D2Append(PendingDecode& pending, const Dflash2::Request& rq,
                       int width, bool stop_at_eos) {
  pending.d2_proposed = true;
  pending.d2_drafts = 0;
  for (int j = 0; j < width && j < rq.n; ++j) {
    const std::int32_t token = rq.tokens[j];
    pending.chain.push_back(token);
    pending.d2_top[pending.d2_drafts++] = rq.top[j];
    if (pending.sampled) {
      MtpProposal proposal;
      proposal.size = Dflash2::kTopK;
      for (int c = 0; c < Dflash2::kTopK; ++c) {
        proposal.ids[c] = static_cast<sampling::TokenId>(rq.ids[j][c]);
        proposal.probabilities[c] =
            static_cast<float>(rq.mass[j][c]) / static_cast<float>(1U << 24);
      }
      proposal.token = static_cast<sampling::TokenId>(token);
      proposal.probability = rq.confidence[j];
      pending.proposals.push_back(proposal);
      pending.draft_sampler->Accept(proposal.token);
    }
    if (stop_at_eos && model_->IsStopToken(token))
      break;
  }
  pending.width = static_cast<std::uint32_t>(pending.chain.size());
  // copies may continue a fully drafted chain
  if (pending.chain.size() < pending.lookup_cap &&
      !(stop_at_eos && model_->IsStopToken(pending.chain.back())))
    (void)AppendLookup(pending, stop_at_eos);
  // without drafts the anchor decodes as an ordinary step
  pending.speculative = pending.chain.size() > 1;
}

void Session::D2ProposeBatch(std::span<const DecodeRequest> requests,
                             std::vector<PendingDecode>& pending) {
  std::array<Dflash2::Request, Dflash2::kMaxSessions> rq{};
  std::array<std::size_t, Dflash2::kMaxSessions> who{};
  int n = 0;
  int fixed_rows = 0, fixed_sessions = 0;
  for (std::size_t i = 0; i < requests.size() && i < pending.size(); ++i) {
    auto& p = pending[i];
    auto& session = *requests[i].session;
    if (p.chain.empty())
      continue;
    if (!p.d2 || p.chain.size() != 1 || p.width < 2 ||
        session.session_->Cancelled()) {
      if (p.d2) {  // nothing to propose: the chain stays as it is
        p.width = static_cast<std::uint32_t>(p.chain.size());
        p.speculative = p.chain.size() > 1;
      }
      fixed_rows += static_cast<int>(p.chain.size());
      ++fixed_sessions;
      continue;
    }
    who[n] = i;
    rq[n++] = session.D2Request(p, *requests[i].sampler,
                                static_cast<std::int32_t>(p.chain.front()));
  }
  if (n == 0)
    return;
  // shortcut: draft-vocabulary (subset) requests are dormant here (the target
  // prefix is 0), so one whole-head pass serves every session's candidates
  // exactly as when its session drafts alone.
  requests.front().session->model_->dflash_->Propose(
      requests.front().session->model_->executor_->stream(),
      std::span(rq).first(static_cast<std::size_t>(n)));
  // A seeded session's width depends on its own drafts alone, as when it
  // decodes alone: it then replays the same text in any batch. Its rows are
  // fixed rows of the other sessions' joint widths. Without a seed a sampled
  // session is planned jointly too: priced as if it decoded alone, a draft
  // costs a batch about twice what it returns at the margin.
  std::array<int, Dflash2::kMaxSessions> widths{}, shared{};
  int joint = 0;
  bool draws = false;
  for (int g = 0; g < n; ++g) {
    const auto& p = pending[who[g]];
    if (!p.sampled || requests[who[g]].sampler->config().seed < 0) {
      draws |= p.sampled;
      shared[joint++] = g;
      continue;
    }
    // The rule it takes alone, with its own calibration and rate.
    const auto& own = *requests[who[g]].session;
    widths[g] = ChooseDflash2SessionWidth(rq[g].top.data(), rq[g].n,
                                          own.d2_cal_sampled_, own.d2_costs_,
                                          own.d2_rate_sampled_, p.base, false);
    fixed_rows += 1 + widths[g];
    ++fixed_sessions;
  }
  if (joint != 0) {
    // Greedy sessions with the same history and drafts (identical requests
    // arriving together) are planned as one, at the calibration of the
    // first: copies on slots with different histories would otherwise take
    // different widths and stop sharing their work (#2170).
    std::array<const float*, Dflash2::kMaxSessions> conf{};
    std::array<int, Dflash2::kMaxSessions> count{}, joint_widths{}, copies{},
        leader{}, slot{};
    std::array<const Dflash2Calibration*, Dflash2::kMaxSessions> cal{};
    const auto session_of = [&](int j) -> const Session& {
      return *requests[who[shared[j]]].session;
    };
    const int planned = GroupDflash2Copies(
        joint,
        [&](int a, int b) {
          const auto& x = session_of(a);
          const auto& y = session_of(b);
          return !pending[who[shared[a]]].sampled &&
                 !pending[who[shared[b]]].sampled &&
                 SameDflash2Drafts(rq[shared[a]], rq[shared[b]]) &&
                 std::ranges::equal(x.tokens_, y.tokens_);
        },
        leader.data(), slot.data(), copies.data());
    std::uint32_t context = 0;
    for (int j = 0; j < joint; ++j)
      context = std::max<std::uint32_t>(context, pending[who[shared[j]]].base);
    for (int k = 0; k < planned; ++k) {
      const int g = shared[leader[k]];
      conf[k] = rq[g].top.data();
      count[k] = rq[g].n;
      auto& own = *requests[who[g]].session;
      cal[k] = pending[who[g]].sampled ? &own.d2_cal_sampled_ : &own.d2_cal_;
    }
    const Dflash2Costs& costs = requests[who[shared[0]]].session->d2_costs_;
    ChooseDflash2BatchWidths(planned, conf.data(), count.data(), cal.data(),
                             costs, context, costs.Draft(n), !draws,
                             joint_widths.data(), fixed_rows, fixed_sessions,
                             copies.data());
    for (int j = 0; j < joint; ++j)
      widths[shared[j]] = joint_widths[slot[j]];
  }
  for (int g = 0; g < n; ++g) {
    auto& session = *requests[who[g]].session;
    session.D2Append(pending[who[g]], rq[g], widths[g],
                     requests[who[g]].stop_at_eos);
  }
}

bool Session::PrepareDecode(const DecodeRequest& request,
                            PendingDecode* pending, std::string* error_msg,
                            bool defer_head,
                            std::optional<std::uint32_t> batch_drafts,
                            std::uint32_t occupancy) {
  const auto max_tokens = request.max_tokens;
  auto& sampler = *request.sampler;
  auto* result = request.result;
  const bool stop_at_eos = request.stop_at_eos;
  if (result == nullptr || max_tokens == 0 || tokens_.empty()) {
    AssignError(
        error_msg,
        "decode needs an output, a positive budget and a synced prompt");
    return false;
  }
  *result = {};
  const auto is_stop = [&](std::int32_t token) {
    return stop_at_eos && model_->IsStopToken(token);
  };
  // Timed drafter routing (ModelOptions::timed_routing): solo cycles follow
  // the router's choice between the two resident drafters; batches and an
  // aborted trial keep the configured drafter (DFlash2 when resident).
  const bool timed = timed_router_.has_value() && !batch_drafts.has_value();
  TimedRoute route = D2Enabled() ? TimedRoute::kDFlash : TimedRoute::kMtp;
  if (timed) {
    auto next = timed_router_->NextRoute();
    if (!next)
      next = timed_router_->LockedRoute();
    if (next)
      route = *next;
    pending->timed_start = std::chrono::steady_clock::now();
  }
  pending->timed = timed;
  rocm::Executor& exec = *model_->executor_;
  const std::size_t room = ContextSize() - tokens_.size();
  const std::size_t cap = std::min<std::size_t>(
      {max_tokens, room, exec.max_speculative(),
       D2Enabled() ? std::size_t{Dflash2::kMaxDraft + 1}
                   : std::numeric_limits<std::size_t>::max()});
  // ModelOptions::mtp_survival: sampled unplanned decoding (alone or beside
  // peers) drafts up to the limit and stops on the survival estimate
  // (see kMtpSurvivalFloor); the width is an upper bound.
  const bool survival = model_->options_.mtp_survival && !batch_drafts &&
                        sampler.config().uses_random_sampling();
  const auto concurrency = model_->DecodeConcurrency();
  // Head eligibility is MtpDraftSubsetAllowed. Sampled cohorts are never
  // jointly planned (DecodeBatchImpl), so a sampled request decides the same
  // way alone and in any batch. Greedy requests draft small whenever they
  // cannot collide with another request's table. Every request keeps the
  // established length controller and AR backoff.
  const bool allow_subset =
      MtpDraftSubsetAllowed(sampler.config().uses_random_sampling(),
                            concurrency, occupancy, batch_drafts.has_value());
  // Unplanned greedy and unseeded sampled cycles are priced at the requests
  // decoding now; seeded sampled ones keep the configured concurrency so they
  // replay the same widths, and a planned batch keeps the row its plan used.
  pending->policy_concurrency = MtpPolicyConcurrency(
      sampler.config().uses_random_sampling(), sampler.config().seed >= 0,
      batch_drafts.has_value(), occupancy);
  if (batch_drafts && !sampler.config().uses_random_sampling())
    pending->backoff_mode = MtpBackoff::kPlannedGreedy;
  // Every chain ends after its first proposal below the gate (greedy: the
  // head's confidence, read back with each draft token in every path;
  // sampled: host-side q). An unplanned cycle drafts to its budget; a jointly
  // planned greedy batch keeps the planned width as its cap. The controller
  // still backs off to AR.
  std::uint32_t drafts = 0;
  if (route == TimedRoute::kMtp && MtpEnabled() && cap > 1 &&
      model_->options_.mtp_drafting) {
    drafts =
        batch_drafts ? std::min<std::uint32_t>(*batch_drafts, cap - 1)
        : survival
            ? std::min<std::uint32_t>(kMaxMtpDraftTokens,
                                      static_cast<std::uint32_t>(cap - 1))
            : draft_length_.Choose(static_cast<std::uint32_t>(cap - 1),
                                   static_cast<std::uint32_t>(tokens_.size()),
                                   pending->policy_concurrency);
    if (!batch_drafts && drafts != 0)
      drafts = std::min<std::uint32_t>(static_cast<std::uint32_t>(cap - 1),
                                       model_->options_.max_draft_tokens);
  }
  // Not const: sampled_subset_cost re-prices the width below (fork-only).
  std::size_t width = MtpEnabled() && cap > 1 ? 1 + drafts : cap;
  if (width == 0) {
    result->stop = true;
    return true;
  }
  // After a sampled MTP cycle logits_ is the kept verification row, whose
  // candidate list FinishDecode left behind: sample it without a full scan.
  std::optional<sampling::TokenId> fast_anchor;
  // Greedy anchor reuse: FinishDecode already computed the model argmax of
  // the kept frontier row; reuse it while the sampler takes unmodified
  // argmaxes (no penalties, no pending draw, nothing suppressed).
  if (frontier_argmax_ && sampler.CanUsePlainArgmax())
    fast_anchor = *frontier_argmax_;
  if (!fast_anchor && anchor_candidates_valid_) {
    anchor_candidates_valid_ = false;
    // A frontier row still in flight is the very row the verify graph
    // selected these candidates from (FinishDecode).
    if (frontier_pending_ || CandidatesMatch(anchor_candidates_, logits_)) {
      fast_anchor = sampler.SampleFromTop(
          std::span(anchor_candidates_.logits).first(anchor_candidates_.size),
          std::span(anchor_candidates_.ids).first(anchor_candidates_.size),
          logits_.size());
    }
  }
  if (!fast_anchor && !EnsureFrontier(error_msg)) {
    return false;
  }
  const auto anchor = static_cast<std::int32_t>(
      fast_anchor ? *fast_anchor : sampler.Sample(logits_));
  if (is_stop(anchor)) {
    result->stop = true;
    return true;
  }
  if (D2Enabled() && cap > 1 && route == TimedRoute::kDFlash) {
    const std::uint32_t base = static_cast<std::uint32_t>(tokens_.size());
    const bool sampled = sampler.config().uses_random_sampling();
    const bool gpu_greedy = sampler.config().temperature == 0.0F;
    pending->d2 = true;
    pending->gated = false;
    pending->chain = {anchor};
    pending->base = base;
    pending->width = cap;
    pending->sampled = sampled;
    pending->gpu_greedy = gpu_greedy;
    pending->gpu_verification = gpu_greedy;
    // A cycle-local proposal stream (see the MTP path).
    pending->draft_rng =
        sampled ? sampling::NextRandom(sampler.mutable_rng_state()) : 0;
    pending->draft_sampler = sampler;
    pending->draft_sampler->Accept(static_cast<sampling::TokenId>(anchor));
    if (!gpu_greedy && verify_logits_.empty())
      verify_logits_.resize(exec.max_speculative() * model_->VocabSize());
    const bool lookup = model_->options_.prompt_lookup && !batch_drafts;
    if (lookup) {
      pending->lookup_cap = lookup_.Step(base) ? cap : 0;
      if (pending->lookup_cap != 0) {
        lookup_.Extend(tokens_, sampled);
      } else if (!views_.built() && ViewsMayVary(sampled, sampler)) {
        StartPromptViews();
      }
    }
    model_->dflash_->Rebuild(exec.stream(), d2_);
    // A restored or reused context without drafter rows restarts it here.
    if (!Dflash2::Ready(d2_, base))
      d2_.first = d2_.valid = base;
    if (lookup && AppendLookup(*pending, stop_at_eos, 3, sampled) &&
        !defer_head) {
      pending->speculative = pending->chain.size() > 1;
      return true;
    }
    if (defer_head)
      return true;
    Dflash2::Request rq = D2Request(*pending, sampler, anchor);
    model_->dflash_->Propose(exec.stream(), std::span(&rq, 1));
    const int w = ChooseDflash2SessionWidth(
        rq.top.data(), rq.n, sampled ? d2_cal_sampled_ : d2_cal_, d2_costs_,
        sampled ? d2_rate_sampled_ : d2_rate_, base, !sampled);
    D2Append(*pending, rq, w, stop_at_eos);
    return true;
  }
  if (!MtpEnabled() || width < 2) {
    if (MtpEnabled() && !defer_head &&
        !DraftCatchUp(anchor, false, error_msg)) {
      return false;
    }
    pending->chain = {anchor};
    pending->base = static_cast<std::uint32_t>(tokens_.size());
    return true;
  }

  const std::uint32_t base = static_cast<std::uint32_t>(tokens_.size());
  const bool sampled = sampler.config().uses_random_sampling();
  // #332: GPU greedy now applies penalties, so temperature alone gates it.
  const bool gpu_greedy = sampler.config().temperature == 0.0F;
  const bool gpu_verification = gpu_greedy;
  if (allow_subset && !SyncDraftVocab(error_msg))
    return false;
  pending->draft_subset = allow_subset && model_->draft_subset_ &&
                          draft_vocab_.Fits(anchor, [&](std::int32_t token) {
                            return model_->InDraftSubset(token);
                          });
  // Wider verification slowed short resumed replies in matched controls.
  // Keep the established costs within two blocks of the remaining budget.
  // Full target rows (for example, active tool constraints) also keep their
  // original costs; the smaller-head curve does not price their transfers.
  // The fork prices sampled cycles whose verification reads GPU candidate
  // lists (the fast_sampling gate in FinishDecode); upstream's
  // CanCompactMtpVerification is not ported. The confidence gate already
  // sets the chain length, so the curve only prices the controller's AR
  // backoff (FinishDecode).
  const bool compact_sampled =
      sampled && platform::PlatformTuning().fast_sampling &&
      sampler.config().top_k > 0 && !sampler.config().penalties_enabled();
  pending->sampled_subset_cost =
      compact_sampled && pending->draft_subset &&
      std::min(max_tokens, room) > 2 * exec.max_speculative();
  if (pending->sampled_subset_cost && !batch_drafts) {
    // Price the head actually used, after vocabulary fallback and the copy
    // bypass. The policy depends only on committed history, not timings.
    width = 1 + draft_length_.Choose(static_cast<std::uint32_t>(cap - 1), base,
                                     pending->policy_concurrency, true);
  }
  if (!defer_head && !DraftCatchUp(anchor, true, error_msg,
                                   sampled ? &pending->candidates : nullptr,
                                   pending->draft_subset)) {
    return false;
  }
  // A cycle-local proposal stream needs no pending RNG state in snapshots.
  // Target verification keeps its own draws after this independent seed.
  pending->draft_rng =
      sampled ? sampling::NextRandom(sampler.mutable_rng_state()) : 0;
  pending->draft_sampler = sampler;
  pending->draft_sampler->Accept(static_cast<sampling::TokenId>(anchor));
  pending->chain = {anchor};
  pending->draft = draft_token_;
  pending->width = width;
  pending->gated = true;
  // Let a solo greedy cycle keep probing past its first AR backoff while one
  // draft still beats plain decoding (see MtpBackoff in Observe). The shared
  // frontier is what makes the solo greedy route the fast path.
  if (!batch_drafts && occupancy <= 1 &&
      session_->pinned_frontier() != nullptr &&
      sampler.config().can_use_unmodified_argmax())
    pending->backoff_mode = MtpBackoff::kSoloGreedy;
  pending->draft_confidence = draft_confidence_;
  pending->base = base;
  pending->speculative = true;
  pending->sampled = sampled;
  pending->gpu_greedy = gpu_greedy;
  pending->gpu_verification = gpu_verification;
  if (!gpu_verification && verify_logits_.empty()) {
    verify_logits_.resize(exec.max_speculative() * model_->VocabSize());
  }
  // ModelOptions::prompt_lookup: after each kept MTP draft, a long enough
  // match in the committed tokens fills the rest of the chain up to the
  // verify width and ends drafting. A request's first speculative step
  // copies nothing (see PromptLookup), so scheduling a peer cannot change a
  // sampled request's proposals or RNG sequence.
  const bool lookup = model_->options_.prompt_lookup && !batch_drafts;
  if (lookup) {
    // Adaptive wide-copy width: a solo greedy chain may exceed the 8-row
    // decode width when history copies fill it; only copies may pass the
    // cap, so the neural draft width (and its draft cost) stays put. The
    // span grows only while copy rounds commit their full width
    // (copy_width.hpp). The chain still may not exceed the request's token
    // budget or the context room: the serve runner rejects a step returning
    // more tokens than its budget, and cap only priced those into the
    // 8-row width.
    std::size_t copy_cap = cap;
    if (gpu_greedy) {
      const std::size_t span =
          std::min(copy_width_.Span(), std::min(max_tokens, room));
      if (span > copy_cap) {
        copy_cap = span;
        pending->wide_cap = true;
      }
    }
    // A chain past the decode rows verifies wide (ForwardWide), but a chain
    // in (max_speculative, kDecodeRows] reaches the ordinary verify, which
    // rejects it (executor.cpp's Forward). A copy cycle may end at any
    // length up to the cap, so below the decode cap the copies stay within
    // the ordinary width; the wide span applies only where max_speculative
    // already covers the decode rows.
    if (exec.max_speculative() < rocm::Executor::kDecodeRows)
      copy_cap = std::min<std::size_t>(copy_cap, exec.max_speculative());
    pending->lookup_cap = lookup_.Step(base) ? copy_cap : 0;
    if (pending->lookup_cap != 0) {
      lookup_.Extend(tokens_, sampled);
    } else if (!views_.built() && ViewsMayVary(sampled, sampler)) {
      StartPromptViews();
    }
  }
  pending->survival = survival;
  pending->alive = 1.0F;
  // Copies can supply the whole chain without the neural head. A sampled
  // copy needs an established source and a full match: replacing the
  // proposal on shared syntax alone regressed copying at temperature.
  if (lookup && AppendLookup(*pending, request.stop_at_eos, 3, sampled) &&
      !defer_head) {
    return true;
  }
  if (!defer_head) {
    // After keeping only the anchor, probe once before extending a
    // moderately confident chain again. Use the saved hidden-row count,
    // not the transient argmax hint, so checkpoint replay prices it alike.
    // Sparse verification still benefits from longer chains.
    const bool dense_solo =
        pending->backoff_mode == MtpBackoff::kSoloGreedy &&
        base + pending->width <= model_->config().indexer_top_k;
    if (dense_solo && pending->width > 2 &&
        pending->draft_confidence >= kMtpGateProbability &&
        pending->draft_confidence < 0.90F && KeptHiddenRows() == 1 &&
        draft_length_.State().explored_depth != 0)
      width = pending->width = 2;
    const auto prompt_end = lookup_.Save().request_start;
    while (pending->chain.size() < width) {
      AppendDraft(*pending);
      if (request.stop_at_eos && model_->IsStopToken(pending->chain.back())) {
        pending->width = pending->chain.size();
        break;
      }
      if (survival && !pending->proposals.empty()) {
        const std::size_t depth = pending->proposals.size() - 1;
        pending->alive *= accept_table_.Estimate(
            depth == 0 ? 0 : 1, MtpTopBin(pending->proposals.back()));
        // The first proposal is always kept (a speculative cycle).
        if (depth > 0 && pending->alive < kMtpSurvivalFloor) {
          pending->chain.pop_back();
          pending->proposals.pop_back();
          pending->width = pending->chain.size();
          break;
        }
      }
      if (lookup && AppendLookup(*pending, request.stop_at_eos, 1)) {
        break;
      }
      if (GateStops(*pending)) {
        pending->width = pending->chain.size();
        break;
      }
      // Still verify the conflicting proposal. Only skip the recursive
      // predictions beyond it; strong drafts retain their normal width.
      if (dense_solo && pending->chain.size() < pending->width &&
          pending->draft_confidence < 0.95F && prompt_end <= base &&
          MtpPromptConflict(std::span(tokens_).first(prompt_end),
                            pending->chain)) {
        pending->width = pending->chain.size();
        break;
      }
      if (pending->chain.size() < pending->width &&
          !exec.MtpForward(
              *session_, std::span<const std::int32_t>(&pending->draft, 1), -1,
              {.token = sampled ? nullptr : &pending->draft,
               .confidence = &pending->draft_confidence,
               .candidates = sampled ? &pending->candidates : nullptr,
               .draft_subset = pending->draft_subset},
              error_msg)) {
        return false;
      }
    }
  }
  return true;
}

bool Session::FinishDecode(const DecodeRequest& request,
                           const PendingDecode& pending,
                           std::string* error_msg) {
  auto& sampler = *request.sampler;
  auto* result = request.result;
  auto& exec = *model_->executor_;
  const auto& chain = pending.chain;
  const auto& proposals = pending.proposals;
  const auto base = pending.base;
  const bool sampled = pending.sampled;
  const bool gpu_greedy = pending.gpu_greedy;
  // ModelOptions::mtp_relaxed: lossy sampled acceptance. Penalty and
  // logit_bias requests keep the exact test.
  const float relaxed = sampled && !sampler.config().penalties_enabled() &&
                                sampler.config().logit_bias.empty()
                            ? model_->options_.mtp_relaxed
                            : 0.0F;
  const bool gpu_verification = pending.gpu_verification;
  const auto anchor = chain.front();
  const auto k = static_cast<std::uint32_t>(chain.size());
  const auto vocab = model_->VocabSize();
  const auto is_stop = [&](std::int32_t token) {
    return request.stop_at_eos && model_->IsStopToken(token);
  };
  if (!pending.speculative) {
    draft_length_.ObserveArToken();
    if (pending.d2_proposed)  // a completed DFlash2 cycle with no drafts kept
      (sampled ? d2_rate_sampled_ : d2_rate_).Observe(1, 0, base);
    D2Commit(base, 1, pending.batch_offset);
    hidden_base_ = base;
    tokens_.push_back(anchor);
    sampler.Accept(static_cast<sampling::TokenId>(anchor));
    result->tokens.push_back(anchor);
    return true;
  }
  sampler.Accept(static_cast<sampling::TokenId>(anchor));
  // Shared greedy verification keeps the frontier rows in the session's
  // pinned memory; a short chain also verifies the row past the last
  // draft, whose argmax becomes the next cycle's anchor without a scan.
  const bool shared = exec.SharedVerification(*session_);
  const bool next_anchor = shared && k <= 3;
  // Wide copy chains propose up to the span minus the anchor, beyond the
  // neural draft cap; size the candidate buffer to the chain itself.
  std::vector<rocm::ArgmaxCandidate> greedy(next_anchor ? k : k - 1);
  if (gpu_greedy &&
      !exec.GreedyMtpPredictions(greedy, sampler, std::span(chain).subspan(1),
                                 error_msg, next_anchor)) {
    return false;
  }
  // Tuning::fast_sampling: sampled verification reads GPU-selected
  // candidate lists instead of scanning full host rows (exact, see
  // FastDistribution); without them it falls back to the rows.
  std::array<MtpCandidateLogits, kMaxMtpDraftTokens + 1> candidates{};
  std::string candidate_error;
  const bool have_candidates =
      sampled && platform::PlatformTuning().fast_sampling &&
      k <= candidates.size() && sampler.config().top_k > 0 &&
      !sampler.config().penalties_enabled() &&
      exec.VerifyCandidates(std::span(candidates).first(k), &candidate_error);
  // Full rows kept on the GPU are fetched once, only when a row is needed.
  bool rows_ready = !pending.rows_on_device;
  const auto ensure_rows = [&] {
    if (!rows_ready) {
      rows_ready =
          exec.DownloadVerification(k, verify_logits_.data(), error_msg);
    }
    return rows_ready;
  };
  if (sampled && !have_candidates && !ensure_rows()) {
    return false;
  }
  std::uint32_t keep = 1;
  std::optional<std::int32_t> correction;
  if (sampled && relaxed <= 0.0F && k > 1) {
    // Block verification decides the kept prefix jointly (Sun et al., ICLR
    // 2025). The relaxed opt-in stays token-wise below: it is lossy anyway.
    auto walk = sampler;
    const auto target =
        [&](std::size_t i) -> std::optional<sampling::SamplingDistribution> {
      if (i > 0)
        walk.Accept(static_cast<sampling::TokenId>(chain[i]));
      const auto row =
          std::span<const float>(verify_logits_).subspan(i * vocab, vocab);
      if (have_candidates) {
        const auto compact = FastDistribution(walk, candidates[i], row);
        if (compact)
          return compact;
      }
      if (!ensure_rows())
        return std::nullopt;
      return walk.Distribution(row);
    };
    const auto verified = VerifyMtpBlock(
        vocab, std::span(proposals).first(k - 1), sampler, target);
    if (!verified)
      return false;
    for (std::size_t j = 1; j <= verified->accepted; ++j) {
      if (is_stop(chain[j])) {
        result->stop = true;
        break;
      }
      sampler.Accept(static_cast<sampling::TokenId>(chain[j]));
      ++keep;
    }
    if (!result->stop && verified->residual) {
      const auto token = static_cast<std::int32_t>(*verified->residual);
      if (is_stop(token)) {
        result->stop = true;
      } else {
        correction = token;
      }
    }
  }
  while (keep < k && !result->stop && !correction) {
    if (gpu_greedy) {
      const auto& prediction = greedy[keep - 1];
      if (!std::isfinite(prediction.value)) {
        AssignError(error_msg, "logit distribution contains no finite values");
        return false;
      }
      if (is_stop(prediction.index)) {
        result->stop = true;
        break;
      }
      if (prediction.index != chain[keep]) {
        break;
      }
      sampler.Accept(static_cast<sampling::TokenId>(prediction.index));
      ++keep;
      continue;
    }
    if (sampled) {
      const auto row = std::span<const float>(verify_logits_)
                           .subspan((keep - 1) * vocab, vocab);
      std::optional<sampling::SamplingDistribution> target;
      if (have_candidates) {
        target = FastDistribution(sampler, candidates[keep - 1], row);
      }
      if (!target && !ensure_rows()) {
        return false;
      }
      const auto verified =
          target
              ? VerifyMtpProposal(*target, vocab, proposals[keep - 1], sampler,
                                  relaxed)
              : VerifyMtpProposal(row, proposals[keep - 1], sampler, relaxed);
      const auto token = static_cast<std::int32_t>(verified.token);
      const bool accepted = verified.accepted;
      if (is_stop(token)) {
        result->stop = true;
        break;
      }
      if (!accepted) {
        correction = token;
        break;
      }
      sampler.Accept(static_cast<sampling::TokenId>(token));
      ++keep;
      continue;
    }
    const auto decision = VerifyDraft(std::span<const float>(verify_logits_)
                                          .subspan((keep - 1) * vocab, vocab),
                                      chain[keep], sampler, is_stop);
    if (decision != DraftDecision::kAccept) {
      result->stop = decision == DraftDecision::kStop;
      break;
    }
    ++keep;
  }
  // Sampled cycles with candidate lists sample the next anchor from those
  // lists, so the frontier row stays in flight (EnsureFrontier fetches it
  // when anything else needs it) and the rollback is not waited for: the
  // next draft queues behind it.
  const bool defer_frontier =
      !gpu_verification && pending.rows_on_device && have_candidates;
  frontier_pending_ = false;
  // The greedy/shared paths need the kept row on the host; the shared pass
  // already wrote it into the pinned frontier, so Rollback skips the
  // download there. MutableLogits() also clears any stale anchor reuse.
  float* row =
      gpu_verification || pending.rows_on_device ? MutableLogits() : nullptr;
  if (!exec.Rollback(*session_, keep, error_msg, shared ? nullptr : row,
                     defer_frontier)) {
    return false;
  }
  frontier_pending_ = defer_frontier;
  if (shared && row != nullptr)
    logits_ = {row + static_cast<std::size_t>(keep - 1) * vocab, vocab};
  frontier_argmax_.reset();
  if (session_->pinned_frontier() != nullptr && gpu_greedy && !result->stop &&
      (keep < k || next_anchor) && sampler.CanUsePlainArgmax() &&
      std::isfinite(greedy[keep - 1].value)) {
    frontier_argmax_ = greedy[keep - 1].index;
  }
  if (pending.d2) {
    // Calibrate on the observed drafts: those kept and the first rejected.
    auto& cal = sampled ? d2_cal_sampled_ : d2_cal_;
    const std::uint32_t seen =
        std::min(pending.d2_drafts, keep - 1 + (result->stop ? 0 : 1));
    for (std::uint32_t j = 0; j < seen; ++j)
      cal.Observe(pending.d2_top[j], j + 1 < keep);
    (sampled ? d2_rate_sampled_ : d2_rate_)
        .Observe(std::min(keep, 1 + pending.d2_drafts), pending.d2_drafts,
                 base);
  }
  D2Commit(base, keep, pending.batch_offset);
  if (!gpu_verification) {
    // Rows kept on the GPU: Rollback already wrote the frontier to logits_.
    if (!pending.rows_on_device) {
      std::copy_n(verify_logits_.data() + (keep - 1) * vocab, vocab,
                  MutableLogits());
    }
    // The next PrepareDecode samples its anchor from this row's list.
    anchor_candidates_valid_ = have_candidates;
    if (have_candidates) {
      anchor_candidates_ = candidates[keep - 1];
    }
  }
  hidden_base_ = base;
  tokens_.insert(tokens_.end(), chain.begin(), chain.begin() + keep);
  result->tokens.assign(chain.begin(), chain.begin() + keep);
  stats_.cycles += 1;
  stats_.drafted += k - 1;
  stats_.accepted += keep - 1;
  // Copied proposals trail the MTP drafts; the length controller sees only
  // the MTP part.
  const std::uint32_t mtp_drafts = k - 1 - pending.lookup;
  const std::uint32_t mtp_accepted = std::min(keep - 1, mtp_drafts);
  stats_.lookup += pending.lookup;
  stats_.lookup_accepted += keep - 1 - mtp_accepted;
  if (pending.lookup != 0) {
    // The copied text continues at lookup_start + accepted; a mostly
    // rejected copy keeps the next match long. A view copy resumes where
    // its view left off instead.
    if (pending.view_resume)
      views_.Observe(*pending.view_resume, pending.lookup,
                     keep - 1 - mtp_accepted);
    else
      lookup_.Observe(pending.lookup_start, pending.lookup,
                      keep - 1 - mtp_accepted);
    // Only rounds that used the adaptive wide width train its policy; a
    // full-width commit earns the next knot, a partial miss resets to 8.
    if (pending.wide_cap)
      copy_width_.Observe(pending.lookup, keep - 1 - mtp_accepted);
  }
  // A fully accepted neural tail is hidden behind the copies: observe the
  // full kept length so the controller does not over-draft after copies.
  const bool mtp_all = mtp_accepted == mtp_drafts;
  const std::uint32_t observed = mtp_all ? keep - 1 : mtp_accepted;
  stats_.small_head_cycles += pending.draft_subset;
  // A target stop ends the request; it does not classify the remaining
  // proposals as failed predictions.
  draft_length_.Observe(observed,
                        result->stop || mtp_all ? observed : mtp_drafts, base,
                        pending.policy_concurrency, pending.sampled_subset_cost,
                        pending.backoff_mode);
  // Same per-proposal evidence refines the online accept table. Bin each
  // proposal by its draft top-probability; every drafted MTP proposal up to
  // the kept prefix was accepted, the next one (if drafted) was rejected.
  if (!pending.proposals.empty()) {
    const std::size_t mtp_proposals = std::min(
        pending.proposals.size(), static_cast<std::size_t>(mtp_drafts));
    for (std::size_t i = 0; i < mtp_proposals; ++i) {
      accept_table_.Observe(i == 0 ? 0 : 1, MtpTopBin(pending.proposals[i]),
                            i < mtp_accepted);
    }
  }

  // The next call knows the next sampled anchor. Defer draft catch-up until
  // then, retaining this session's target hidden rows across interleaving.
  exec.MtpRewind(*session_, base);
  if (correction) {
    // Evaluate the residual as the next cycle's anchor, avoiding a separate
    // target pass. Preserve the actual draw: resampling p would be biased.
    sampler.DeferSample(static_cast<sampling::TokenId>(*correction));
  }
  if (pending.timed && timed_router_) {
    // Whole-cycle price: prepare + target verify + commit. `keep` includes
    // the anchor and the accepted tail is keep - 1, so the router's
    // accepted_spec + 1 == committed invariant holds by construction.
    const std::int64_t elapsed_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - pending.timed_start)
            .count();
    const TimedRoute route =
        pending.d2 ? TimedRoute::kDFlash : TimedRoute::kMtp;
    TimedSampleFlags flags;
    flags.speculative = pending.speculative;
    flags.copy = pending.lookup != 0;
    flags.stopped = result->stop;
    flags.partial = keep >= request.max_tokens;
    const auto obs =
        timed_router_->Observe(route, elapsed_ns, keep, keep - 1, flags);
    if (obs.aborted_now) {
      server::Logger::Warn(
          "draft", "timed drafter routing gave up; keeping the locked route");
    } else if (obs.decided_now) {
      server::Logger::Info("draft",
                           std::string("timed drafter routing decided: ") +
                               timed_router_->DecisionReason());
    } else if (obs.retrial_now) {
      // The locked side slipped past the measured band after the cooldown;
      // re-measure both sides (the lock persists if this trial aborts).
      server::Logger::Info(
          "draft", "timed drafter routing re-measuring: locked side slipped");
      timed_router_->Reset();
    }
  }
  return true;
}

bool Session::DecodeStep(std::size_t max_tokens,
                         sampling::SamplerState& sampler, DecodeResult* result,
                         std::string* error_msg, bool stop_at_eos,
                         std::uint32_t occupancy) {
  if (!valid_) {
    AssignError(error_msg,
                "session needs a successful Sync after a failed operation");
    return false;
  }
  valid_ = false;
  const DecodeRequest request{this, max_tokens, &sampler, result, stop_at_eos};
  PendingDecode pending;
  if (!PrepareDecode(request, &pending, error_msg, false, std::nullopt,
                     occupancy)) {
    return false;
  }
  if (pending.chain.empty()) {
    valid_ = true;
    return true;
  }
  // Tuning::fast_sampling: sampled verification rows stay on the GPU; the
  // candidate lists replace them unless a row is needed (DownloadVerification).
  pending.rows_on_device =
      pending.speculative && !pending.gpu_verification && pending.sampled &&
      platform::PlatformTuning().fast_sampling && sampler.config().top_k > 0 &&
      !sampler.config().penalties_enabled();
  float* logits = !pending.speculative ? MutableLogits()
                  : pending.gpu_verification || pending.rows_on_device
                      ? nullptr
                      : verify_logits_.data();
  if (!pending.speculative) {
    frontier_pending_ = false;  // the forward rewrites the whole row
  }
  // Wide-copy-span prototype: chains wider than the decode cap can only be
  // solo greedy history-copy chains (the span raises only the copy cap);
  // verify them as one wide pass of kDecodeRows-row segments.
  if (pending.gpu_verification &&
      pending.chain.size() > rocm::Executor::kDecodeRows) {
    if (!model_->executor_->ForwardWide(*session_, pending.chain, error_msg) ||
        !model_->executor_->SelectBatchLogits(0, pending.chain.size(), logits,
                                              error_msg)) {
      return false;
    }
  } else if (!model_->executor_->Forward(
                 *session_, pending.chain, pending.chain.size(), logits,
                 pending.speculative
                     ? (pending.d2 || !sampler.CanUsePlainArgmax()
                            ? rocm::Executor::ForwardMode::kVerify
                            : rocm::Executor::ForwardMode::kVerifyShared)
                     : rocm::Executor::ForwardMode::kDecode,
                 error_msg, pending.rows_on_device)) {
    return false;
  }
  const bool ok = FinishDecode(request, pending, error_msg);
  valid_ = ok;
  return ok;
}

template<class Request>
bool Session::RunIsolatedBatch(std::span<const Request> requests,
                               std::string* error_msg) {
  if (requests.empty() || requests.size() > 8) {
    AssignError(error_msg, "batch must contain 1..8 sessions");
    return false;
  }
  std::array<BatchOutcome, 8> outcomes{};
  std::array<std::uint64_t, 8> epochs{};
  std::array<sampling::SamplerState::DrawState, 8> draws{};
  std::vector<Request> active;
  active.reserve(requests.size());
  Model* model = nullptr;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& r = requests[i];
    auto& outcome = outcomes[i];
    if (r.session)
      epochs[i] = r.session->session_->MutationEpoch();
    bool valid = r.session && r.session->valid_;
    if constexpr (std::is_same_v<Request, DecodeRequest>) {
      valid = valid && r.sampler && r.result && r.max_tokens > 0 &&
              !r.session->tokens_.empty();
    } else {
      valid = valid && r.token >= 0 &&
              static_cast<std::uint32_t>(r.token) <
                  r.session->model_->VocabSize() &&
              r.session->Position() < r.session->ContextSize();
    }
    for (std::size_t j = 0; j < requests.size(); ++j) {
      if (i == j)
        continue;
      valid = valid && r.session != requests[j].session;
      if constexpr (std::is_same_v<Request, DecodeRequest>)
        valid = valid && r.sampler != requests[j].sampler &&
                r.result != requests[j].result;
    }
    if (valid && model && r.session->model_.get() != model)
      valid = false;
    if (!valid) {
      outcome.error = "invalid or non-independent batch request";
      continue;
    }
    if (!r.session->session_->CheckCancellation(&outcome.error))
      continue;
    model = r.session->model_.get();
    if constexpr (std::is_same_v<Request, DecodeRequest>) {
      draws[i] = r.sampler->SaveDrawState();
    }
    auto copy = r;
    copy.outcome = &outcome;
    active.push_back(copy);
  }
  std::string shared_error;
  try {
    if (!active.empty()) {
      if constexpr (std::is_same_v<Request, DecodeRequest>)
        (void)DecodeBatchImpl(active, &shared_error);
      else
        (void)EvaluateBatchImpl(active, &shared_error);
    }
  } catch (const std::exception& exception) {
    shared_error = exception.what();
  }
  bool success = true;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& r = requests[i];
    auto& outcome = outcomes[i];
    if (!outcome.completed && outcome.error.empty()) {
      auto& session = *r.session;
      if (session.session_->Cancelled()) {
        outcome.error = "generation cancelled";
      } else if (session.session_->MutationEpoch() == epochs[i]) {
        // A preparation/batch-allocation failure did not touch this peer.
        // Retry it independently, without changing its cached frontier.
        session.valid_ = true;
        if constexpr (std::is_same_v<Request, DecodeRequest>) {
          r.sampler->RestoreDrawState(draws[i]);
        }
        try {
          if constexpr (std::is_same_v<Request, DecodeRequest>)
            outcome.completed =
                session.DecodeStep(r.max_tokens, *r.sampler, r.result,
                                   &outcome.error, r.stop_at_eos);
          else
            outcome.completed = session.Evaluate(r.token, &outcome.error);
        } catch (const std::exception& exception) {
          outcome.error = exception.what();
        }
      } else {
        outcome.error =
            shared_error.empty() ? "batch execution failed" : shared_error;
      }
    }
    if (!outcome.completed) {
      if (outcome.error.empty())
        outcome.error = "batch request failed";
      if (r.session && r.session->session_->MutationEpoch() != epochs[i])
        r.session->valid_ = false;
      if (success)
        AssignError(error_msg, outcome.error);
      success = false;
    } else {
      r.session->valid_ = true;
    }
    if (r.outcome)
      *r.outcome = std::move(outcome);
  }
  return success;
}

bool Session::DecodeBatch(std::span<const DecodeRequest> requests,
                          std::string* error_msg) {
  return RunIsolatedBatch(requests, error_msg);
}

bool Session::EvaluateBatch(std::span<const AdvanceRequest> requests,
                            std::string* error_msg) {
  return RunIsolatedBatch(requests, error_msg);
}

bool Session::DecodeBatchImpl(std::span<const DecodeRequest> requests,
                              std::string* error_msg) {
  if (requests.size() == 1) {
    const auto& r = requests.front();
    r.outcome->completed = r.session->DecodeStep(
        r.max_tokens, *r.sampler, r.result, &r.outcome->error, r.stop_at_eos);
    return r.outcome->completed;
  }
  for (const auto& r : requests) {
    if (!r.session->EnsureFrontier(error_msg)) {
      return false;
    }
  }
  auto& exec = *requests.front().session->model_->executor_;
  std::optional<std::uint32_t> batch_drafts;
  std::uint32_t batch_context = 0;
  auto& policy = requests.front().session->model_->batch_policy_;
  if (std::ranges::all_of(
          requests, [](const auto& r) { return r.session->MtpEnabled(); }) &&
      std::ranges::none_of(requests, [](const auto& request) {
        return request.sampler->config().uses_random_sampling();
      })) {
    std::array<MtpBatchController::Row, 8> rows{};
    for (std::size_t i = 0; i < requests.size(); ++i) {
      const auto& r = requests[i];
      const auto cap = std::min<std::size_t>(
          r.max_tokens, r.session->ContextSize() - r.session->Position());
      rows[i] = {&r.session->draft_length_,
                 static_cast<std::uint32_t>(
                     std::min<std::size_t>(cap, exec.max_speculative())) -
                     (cap != 0)};
      batch_context = std::max(batch_context, r.session->Position());
    }
    batch_drafts =
        policy.Choose(std::span(rows).first(requests.size()), batch_context);
  }
  const auto cycle_start = std::chrono::steady_clock::now();
  std::vector<PendingDecode> pending(requests.size());
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& r = requests[i];
    try {
      if (!r.session->PrepareDecode(
              r, &pending[i], &r.outcome->error, true, batch_drafts,
              static_cast<std::uint32_t>(requests.size())))
        pending[i] = {};
    } catch (const std::exception& exception) {
      r.outcome->error = exception.what();
      pending[i] = {};
    }
  }
  std::vector<AdvanceRequest> catchup;
  std::vector<std::uint8_t> propose;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    if (!pending[i].chain.empty()) {
      catchup.push_back({requests[i].session, pending[i].chain.front()});
      // A lone session always catches up with its predictor row for a
      // speculative cycle, even when prompt lookup already filled the chain:
      // that row is the draft carry its snapshot keeps.
      propose.push_back(pending[i].speculative);
    }
  }
  if (!DraftCatchUpBatch(catchup, error_msg, propose))
    return false;
  D2ProposeBatch(requests, pending);
  // Each round shares predictor projections across ready sessions.
  // Attention state, proposal distributions and RNG streams stay private.
  std::vector<rocm::Executor::MtpHeadItem> heads;
  std::vector<rocm::Executor::MtpBatchItem> bodies;
  for (;;) {
    heads.clear();
    bodies.clear();
    for (std::size_t i = 0; i < requests.size(); ++i) {
      auto& p = pending[i];
      if (!requests[i].session->session_->Cancelled() && p.speculative &&
          p.chain.size() < p.width) {
        heads.push_back(
            {requests[i].session->session_.get(),
             {.token = p.sampled ? nullptr : &p.draft,
              .confidence = p.sampled ? nullptr : &p.draft_confidence,
              .candidates = p.sampled ? &p.candidates : nullptr,
              .draft_subset = p.draft_subset}});
      }
    }
    if (heads.empty())
      break;
    if (!exec.MtpHeads(heads, error_msg))
      return false;
    for (std::size_t i = 0; i < requests.size(); ++i) {
      auto& p = pending[i];
      if (requests[i].session->session_->Cancelled() || !p.speculative ||
          p.chain.size() >= p.width)
        continue;
      AppendDraft(p);
      if (requests[i].stop_at_eos &&
          requests[i].session->model_->IsStopToken(p.chain.back())) {
        p.width = p.chain.size();
        continue;
      }
      if (p.survival && !p.proposals.empty()) {
        const std::size_t depth = p.proposals.size() - 1;
        p.alive *= requests[i].session->accept_table_.Estimate(
            depth == 0 ? 0 : 1, MtpTopBin(p.proposals.back()));
        // The first proposal is always kept (a speculative cycle).
        if (depth > 0 && p.alive < kMtpSurvivalFloor) {
          p.chain.pop_back();
          p.proposals.pop_back();
          p.width = p.chain.size();
          continue;
        }
      }
      if (p.lookup_cap != 0 &&
          requests[i].session->AppendLookup(p, requests[i].stop_at_eos, 1)) {
        // A copied prompt row ends the chain, as it does for a lone session:
        // running the predictor again would leave the draft carry one row deep
        // of where the session's own step stopped.
        p.width = p.chain.size();
        continue;
      }
      if (GateStops(p)) {
        if (batch_drafts && !p.sampled &&
            p.draft_confidence < kMtpBatchDropProbability) {
          // Without proposals left the anchor decodes as an ordinary step;
          // the catch-up already wrote its predictor row.
          p.chain.pop_back();
          p.speculative = p.chain.size() > 1;
        }
        p.width = p.chain.size();
        continue;
      }
      if (p.chain.size() < p.width)
        bodies.push_back({requests[i].session->session_.get(),
                          std::span<const std::int32_t>(&p.draft, 1), -1});
    }
    if (!bodies.empty() && !exec.MtpForwardBatch(bodies, error_msg))
      return false;
  }
  // Lookup-only chains (no neural drafts) are longer than the shared width;
  // trim them so one batch verify stays shape-compatible with the rest.
  if (batch_drafts) {
    const bool mixed_lookup = std::ranges::any_of(pending, [](const auto& p) {
      return !p.chain.empty() && p.lookup == 0;
    });
    if (mixed_lookup) {
      for (auto& p : pending) {
        if (p.lookup == 0)
          continue;
        const auto cap =
            std::max<std::size_t>(1 + *batch_drafts, (p.lookup_cap + 1) / 2);
        if (p.chain.size() > cap) {
          p.lookup -= static_cast<std::uint32_t>(p.chain.size() - cap);
          p.chain.resize(cap);
          p.width = cap;
        }
      }
    }
  }
  std::vector<rocm::Executor::BatchItem> items;
  std::vector<std::size_t> request_of;
  std::vector<bool> included(requests.size(), false);
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& r = requests[i];
    if (!r.session->session_->Cancelled() && !pending[i].chain.empty()) {
      items.push_back({r.session->session_.get(), pending[i].chain,
                       pending[i].speculative});
      request_of.push_back(i);
      included[i] = true;
    }
  }
  // Verify in waves of at most kDecodeRows rows: at that width every request
  // runs the decode route, whose bits match what the same request verifies
  // on its own, so batched and serial decode agree exactly. Above it the
  // tiled route reassociates, so a batch would drift from its serial runs.
  for (std::size_t begin = 0; begin < items.size();) {
    std::size_t end = begin, rows = 0;
    for (; end < items.size(); ++end) {
      const auto size = items[end].tokens.size();
      if (rows + size > rocm::Executor::kDecodeRows && end != begin)
        break;
      rows += size;
    }
    if (!exec.ForwardBatch(std::span(items).subspan(begin, end - begin),
                           error_msg))
      return false;
    std::uint32_t row_offset = 0;
    for (std::size_t k = begin; k < end; ++k) {
      auto& p = pending[request_of[k]];
      const auto& r = requests[request_of[k]];
      auto& session = *r.session;
      const auto row_start = row_offset;
      row_offset += static_cast<std::uint32_t>(p.chain.size());
      p.batch_offset = row_start;
      if (session.session_->Cancelled()) {
        r.outcome->error = "generation cancelled";
        continue;
      }
      session.anchor_candidates_valid_ = false;
      float* logits = !p.speculative       ? session.MutableLogits()
                      : p.gpu_verification ? nullptr
                                           : session.verify_logits_.data();
      try {
        r.outcome->completed =
            exec.SelectBatchLogits(row_start, p.chain.size(), logits,
                                   &r.outcome->error) &&
            session.FinishDecode(r, p, &r.outcome->error);
      } catch (const std::exception& exception) {
        r.outcome->error = exception.what();
      }
    }
    begin = end;
  }
  for (std::size_t i = 0; i < requests.size(); ++i) {
    if (included[i])
      continue;
    const auto& r = requests[i];
    if (!r.outcome->error.empty())
      continue;
    if (r.session->session_->Cancelled()) {
      r.outcome->error = "generation cancelled";
      continue;
    }
    if (pending[i].chain.empty())
      r.outcome->completed = true;
  }
  const bool used_lookup =
      std::ranges::any_of(pending, [](const auto& p) { return p.lookup != 0; });
  if (used_lookup)
    policy.SkipCycle();
  if (!used_lookup && batch_drafts && items.size() == requests.size() &&
      std::ranges::all_of(requests,
                          [](const auto& r) { return r.outcome->completed; })) {
    const auto ms = std::chrono::duration<float, std::milli>(
                        std::chrono::steady_clock::now() - cycle_start)
                        .count();
    policy.Observe(requests.size(), batch_context, *batch_drafts, ms);
  }
  return true;
}

bool Session::EvaluateBatchImpl(std::span<const AdvanceRequest> requests,
                                std::string* error_msg) {
  if (requests.size() == 1) {
    const auto& r = requests.front();
    r.outcome->completed = r.session->Evaluate(r.token, &r.outcome->error);
    return r.outcome->completed;
  }
  for (const auto& r : requests) {
    if (!r.session->EnsureFrontier(error_msg)) {
      return false;
    }
  }
  auto& exec = *requests.front().session->model_->executor_;
  if (!DraftCatchUpBatch(requests, error_msg))
    return false;
  std::vector<rocm::Executor::BatchItem> items;
  for (const auto& r : requests) {
    items.push_back({r.session->session_.get(), {&r.token, 1}, false});
  }
  if (!exec.ForwardBatch(items, error_msg)) {
    return false;
  }
  for (std::size_t i = 0; i < requests.size(); ++i) {
    auto& session = *requests[i].session;
    auto& outcome = *requests[i].outcome;
    if (session.session_->Cancelled()) {
      outcome.error = "generation cancelled";
      continue;
    }
    try {
      session.anchor_candidates_valid_ = false;
      if (!exec.SelectBatchLogits(i, 1, session.MutableLogits(),
                                  &outcome.error))
        continue;
      session.hidden_base_ = static_cast<std::uint32_t>(session.tokens_.size());
      session.tokens_.push_back(requests[i].token);
      session.D2Commit(static_cast<std::size_t>(session.hidden_base_), 1,
                       static_cast<std::uint32_t>(i));
      outcome.completed = true;
    } catch (const std::exception& exception) {
      outcome.error = exception.what();
    }
  }
  return true;
}

}  // namespace gufo::models::qwen38_flash_next
