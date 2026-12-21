// gufo serve's text runner for Muse-Glimmer-1.5-30B (see text_runner.hpp).
//
// Stage 1: the inkling2 tokenizer, the Harmony/ATEM chat renderer and the
// VRAM-resident trunk runtime are wired into the TextModelRunner contract.
// One session, chunked prefill (kPrefillChunk tokens per call), single-token
// decode; structural special tokens (<|eom|> and friends) are consumed
// without leaking their markup into the streamed text, <|eot|>/eos stop.
// DFlash-2 drafting and vision arrive in later stages
// (docs/models/muse-glimmer/PORT-PLAN.md).
#include "src/models/muse_glimmer/text_runner.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/models/muse_glimmer/dflash.hpp"
#include "src/models/muse_glimmer/engine.hpp"
#include "src/models/muse_glimmer/harmony.hpp"
#include "src/models/muse_glimmer/runtime.hpp"
#include "src/models/qwen/tokenizer.hpp"

namespace gufo::models::muse_glimmer {
namespace {

using server::TextRunnerToken;

std::string ToLower(std::string s) {
  for (char& c : s)
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

constexpr std::uint32_t kDefaultContext = 131072;
constexpr std::string_view kStateAbi = "muse-glimmer-gfx1151-state-v1";

/// The template's four reasoning levels; xhigh is the default and there is
/// no "off" — a disabled request falls back to the floor (low).
int StrengthFor(const server::ChatRequest& request) {
  if (request.reasoning.enabled.has_value() && !*request.reasoning.enabled)
    return 8;
  switch (request.reasoning.effort.value_or(ReasoningEffort::kXHigh)) {
    case ReasoningEffort::kMinimal:
    case ReasoningEffort::kLow:
      return 8;
    case ReasoningEffort::kMedium:
      return 32;
    case ReasoningEffort::kHigh:
      return 256;
    case ReasoningEffort::kXHigh:
    case ReasoningEffort::kMax:
      return 512;
  }
  return 512;
}

struct Model {
  ServeConfig config;
  Config geometry;
  std::unique_ptr<Runtime> runtime;
  std::shared_ptr<DFlash> dflash;  // null: plain single-token decode
  std::unique_ptr<tokenization::QwenTokenizer> tokenizer;
  /// <|eot|> ends the assistant turn; the GGUF carries its id explicitly.
  tokenization::TokenId eot{tokenization::kInvalidTokenId};
  tokenization::TokenId start{tokenization::kInvalidTokenId};
  tokenization::TokenId message{tokenization::kInvalidTokenId};
  tokenization::TokenId eom{tokenization::kInvalidTokenId};
  tokenization::TokenId assistant{tokenization::kInvalidTokenId};
  std::uint32_t limit{0};  // usable context
  std::string model_id;
};

class State final : public server::TextRunnerState {
 public:
  explicit State(std::shared_ptr<Model> model) : model(std::move(model)) {}

  enum class Channel { kHeader, kReasoning, kContent };

  void Invalidate() noexcept override {
    position_ = 0;
    chat_ = false;
    channel_ = Channel::kContent;
    header_.clear();
    logits_row_ = 0;
    tokens.clear();
    model->runtime->Reset();
    if (model->dflash) model->dflash->injected = 0;
  }

  [[nodiscard]] std::uint32_t position() const noexcept { return position_; }

  void AddPosition(std::uint32_t tokens) noexcept { position_ += tokens; }

  /// Logits() row that samples the next token (verify scores several rows).
  std::size_t logits_row_{0};
  bool chat_{false};
  Channel channel_{Channel::kContent};
  std::string header_;
  /// Committed token history; size() == position(). Keys snapshot restores.
  std::vector<std::int32_t> tokens;

 private:
  std::shared_ptr<Model> model;
  std::uint32_t position_{0};
};

State& Require(server::TextRunnerState& state) {
  auto* concrete = dynamic_cast<State*>(&state);
  if (concrete == nullptr)
    throw std::logic_error("Muse-Glimmer state type mismatch");
  return *concrete;
}

const State& Require(const server::TextRunnerState& state) {
  const auto* concrete = dynamic_cast<const State*>(&state);
  if (concrete == nullptr)
    throw std::logic_error("Muse-Glimmer state type mismatch");
  return *concrete;
}

/// Immutable exact continuation at a prefill checkpoint: trunk KV valid
/// region + drafter rings + frontier logits + the committed token history.
class StateSnapshot final : public server::TextRunnerSnapshot {
 public:
  [[nodiscard]] std::size_t PayloadBytes() const noexcept override {
    return state.size() + drafter.size() +
           tokens.size() * sizeof(std::int32_t) +
           logits.size() * sizeof(float) + header.size() + 64;
  }
  const Model* owner{nullptr};
  std::vector<std::int32_t> tokens;
  std::vector<std::uint8_t> state;   ///< Runtime::SaveState KV blob.
  std::vector<std::uint8_t> drafter; ///< DFlash ring blob (empty: no drafter).
  std::uint32_t injected{0};
  std::vector<float> logits;  ///< The frontier logits row.
  std::uint32_t logits_row{0};
  bool chat{false};
  State::Channel channel{State::Channel::kContent};
  std::string header;
};

class Runner final : public server::TextModelRunner {
 public:
  explicit Runner(std::shared_ptr<Model> model) : m_(std::move(model)) {}

  [[nodiscard]] server::TextRunnerDescriptor Descriptor() const override {
    return {
        .model_id = m_->model_id,
        .state_abi = std::string(kStateAbi),
        .max_context = m_->limit,
        .capabilities =
            server::TextRunnerCapabilities{
                .incremental_prefill = true,
                .snapshot = true,
                .fork = true,
                .final_token_advance_required = true,
                .incremental_text_is_exact = true,
                .multi_token_decode = m_->dflash != nullptr,
                .batched_multi_token_decode = false,
                .batched_multi_token_decode_max_width = 0,
                .prefix_reuse = true,
            },
        .persistence = std::nullopt,
    };
  }

  [[nodiscard]] server::TextRunnerResourceClaim ResourceClaim() const
      override {
    return {
        .resident_weights_bytes = m_->runtime->weights_bytes(),
        .state_capacity_bytes = m_->runtime->kv_bytes(),
        .per_request_state_bytes = 0,
        .temporary_scratch_bytes = m_->runtime->scratch_bytes(),
        .retained_snapshot_capacity_bytes =
            server::HostSnapshotBudgetBytes(),
        .prompt_state_bytes_per_token = std::nullopt,
        .prompt_admission_budget_bytes = std::nullopt,
        .requires_device_runtime_lock = true,
    };
  }

  [[nodiscard]] std::vector<server::TextExecutionPlan> SupportedPlans()
      const override {
    return {{.kind = server::TextExecutionPlanKind::kSerial,
             .physical_width = 1}};
  }

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    return m_->tokenizer->Encode(text);
  }

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>>
  RenderAndTokenize(const server::ChatRequest& request) const override {
    std::string error;
    auto prompt = RenderHarmony(request, StrengthFor(request), &error);
    if (!prompt.has_value())
      throw std::invalid_argument("Muse-Glimmer chat render: " +
                                  (error.empty() ? std::string("rejected")
                                                 : error));
    return m_->tokenizer->Encode(*prompt);
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    return m_->tokenizer->Decode(tokens);
  }

  [[nodiscard]] std::unique_ptr<server::TextRunnerState> CreateState()
      const override {
    if (states_.fetch_add(1) != 0)
      throw std::invalid_argument(
          "Muse-Glimmer serves one-session (--sessions 1)");
    return std::make_unique<State>(m_);
  }

  [[nodiscard]] server::TextPrefillStep Prefill(
      server::TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& s = Require(state);
    if (offset != s.position())
      throw std::logic_error("Muse-Glimmer prefill offset does not match its state");
    if (offset >= prompt.size())
      throw std::logic_error("Muse-Glimmer prefill has no remaining input");
    if (prompt.size() > m_->limit)
      throw std::invalid_argument("prompt exceeds the context");
    if (offset == 0) {
      // Chat prompts end with <|start|>assistant; raw completions do not.
      s.chat_ = prompt.size() >= 2 &&
                prompt[prompt.size() - 2] == m_->start &&
                prompt[prompt.size() - 1] == m_->assistant;
      s.channel_ = s.chat_ ? State::Channel::kHeader
                           : State::Channel::kContent;
      s.header_.clear();
    }
    const std::size_t n = std::min<std::size_t>(
        {max_input_tokens, prompt.size() - offset, kPrefillChunk});
    std::vector<std::int32_t> chunk(n);
    for (std::size_t i = 0; i < n; ++i) {
      if (prompt[offset + i] >= m_->runtime->Vocab())
        throw std::invalid_argument("prompt token id is outside the vocabulary");
      chunk[i] = static_cast<std::int32_t>(prompt[offset + i]);
    }
    std::string error;
    if (!m_->runtime->Forward(chunk.data(), n, s.position(), &error)) {
      s.Invalidate();
      throw std::runtime_error("Muse-Glimmer prefill: " + error);
    }
    s.AddPosition(static_cast<std::uint32_t>(n));
    s.tokens.insert(s.tokens.end(), chunk.begin(), chunk.end());
    s.logits_row_ = 0;
    Inject(s, n);
    return {.consumed_tokens = n, .decode_ready = offset + n == prompt.size()};
  }

  [[nodiscard]] server::TextDecodeStep DecodeStep(
      server::TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    auto& s = Require(state);
    if (max_tokens == 0) throw std::invalid_argument("max_tokens is zero");
    server::TextDecodeStep step;
    if (s.position() >= m_->limit) {
      step.stop = true;
      return step;
    }
    if (m_->dflash == nullptr || m_->dflash->injected != s.position()) {
      // No usable draft ring: one token through the plain path.
      auto sel = SelectNext(s, sampler);
      step.stop = sel.stop;
      step.selections.push_back(std::move(sel));
      if (!step.stop) Advance(s, step.selections.back().token);
      return step;
    }
    auto working = sampler;
    const std::size_t room =
        std::min({max_tokens, static_cast<std::size_t>(m_->limit - s.position()),
                  static_cast<std::size_t>(kMaxVerifyRows)});
    const float* logits = m_->runtime->Logits();
    const auto vocab = m_->runtime->Vocab();
    const auto x = working.Sample(
        std::span<const float>(logits + s.logits_row_ * vocab, vocab));
    if (IsStop(x)) {
      sampler.CopyDrawStateFrom(working);
      step.stop = true;
      return step;
    }
    std::vector<std::uint32_t> drafts;
    std::string error;
    // Adaptive width: fixed MaxDrafts is a net loss on low-acceptance
    // workloads (prose measures 10-15% accept, 6 t/s drafted vs 10.5 plain).
    // Shrink to a quarter once the acceptance EMA confirms it; the 0.15/0.20
    // hysteresis band keeps effort-like cells (~35%) at full width. Width
    // cannot change the output: emitted tokens are always trunk samples and
    // a rejected draft defers the trunk's own token to the next step.
    if (draft_rounds_ >= 2) {
      if (draft_ema_ < 0.15F) draft_shrunk_ = true;
      else if (draft_ema_ > 0.20F) draft_shrunk_ = false;
    }
    const std::size_t want = draft_shrunk_
                                 ? std::max<std::size_t>(4, MaxDrafts() / 4)
                                 : static_cast<std::size_t>(MaxDrafts());
    if (!m_->dflash->Draft(x, static_cast<std::uint32_t>(
                                  std::min<std::size_t>(room - 1, want)),
                           &drafts, &error))
      throw std::runtime_error("Muse-Glimmer draft: " + error);
    // Verify: the trunk scores the anchor plus every draft in one pass.
    std::vector<std::int32_t> tokens{static_cast<std::int32_t>(x)};
    for (const auto d : drafts) tokens.push_back(static_cast<std::int32_t>(d));
    if (!m_->runtime->Forward(tokens.data(), tokens.size(), s.position(),
                              &error, tokens.size())) {
      s.Invalidate();
      throw std::runtime_error("Muse-Glimmer verify: " + error);
    }
    logits = m_->runtime->Logits();
    step.selections.push_back(SelectionFor(s, x));
    Observe(s, x);
    working.Accept(x);
    std::size_t keep = 1;  // anchor + accepted drafts
    for (std::size_t j = 0; j < drafts.size(); ++j) {
      const auto rng = working.rng_state();
      const auto t = working.Sample(
          std::span<const float>(logits + j * vocab, vocab));
      if (IsStop(t)) {
        // The stop token ends the turn as soon as it is sampled; the rows
        // after it are not part of the output.
        keep = j + 1;
        step.stop = true;
        break;
      }
      if (t != drafts[j]) {
        // The draft is wrong: the trunk's own token for row j is left to
        // the next step (frontier = row j, draw not consumed).
        working.SetRngState(rng);
        keep = j + 1;
        break;
      }
      working.Accept(t);
      ++step.draft_accepted_tokens;
      step.selections.push_back(SelectionFor(s, t));
      Observe(s, t);
      keep = j + 2;
    }
    step.draft_tokens = drafts.size();
    if (!drafts.empty()) {
      const float acc = static_cast<float>(step.draft_accepted_tokens) /
                        static_cast<float>(drafts.size());
      draft_ema_ = draft_rounds_ == 0
                       ? acc
                       : 0.7F * draft_ema_ + 0.3F * acc;
      ++draft_rounds_;
    }
    // Rows >= keep were computed over rejected drafts: their KV and taps are
    // simply rewritten by the next committed pass.
    s.AddPosition(static_cast<std::uint32_t>(keep));
    s.tokens.insert(s.tokens.end(), tokens.begin(),
                    tokens.begin() + static_cast<std::ptrdiff_t>(keep));
    s.logits_row_ = keep - 1;
    Inject(s, keep);
    sampler.CopyDrawStateFrom(working);
    return step;
  }

  [[nodiscard]] server::TextDecodeSelection SelectNext(
      server::TextRunnerState& state,
      sampling::SamplerState& sampler) const override {
    auto& s = Require(state);
    if (s.position() >= m_->limit) return {.stop = true, .piece = {}};
    const auto token = SampleRow(s, sampler, s.logits_row_);
    if (IsStop(token)) return {.stop = true, .token = 0, .piece = {}};
    return SelectionFor(s, token);
  }

 private:
  std::uint32_t MaxDrafts() const { return m_->dflash->MaxDrafts(); }

  tokenization::TokenId SampleRow(State& s, sampling::SamplerState& sampler,
                                  std::size_t row) const {
    (void)s;
    return sampler.Sample(std::span<const float>(
        m_->runtime->Logits() + row * m_->runtime->Vocab(),
        m_->runtime->Vocab()));
  }

  /// Keeps the drafter's ring in step with the committed rows of the last
  /// Forward. A ring that lost sync disables drafting for the state (the
  /// plain path still runs); it never fails the request.
  void Inject(State& s, std::size_t n) const {
    if (m_->dflash == nullptr) return;
    std::string error;
    (void)m_->dflash->Inject(n, s.position() - static_cast<std::uint32_t>(n),
                             &error);
  }

  /// Piece + channel bookkeeping of one sampled token (never a stop token).
  [[nodiscard]] server::TextDecodeSelection SelectionFor(
      State& s, tokenization::TokenId token) const {
    const auto t = static_cast<TextRunnerToken>(token);
    if (m_->tokenizer->IsSpecialToken(token)) {
      // Harmony channel markers become the reasoning brackets the server's
      // ParseGeneration splits on; all other structural tokens are dropped.
      std::string piece;
      if (s.chat_) {
        if (token == m_->start && s.channel_ == State::Channel::kReasoning)
          piece = "</think>";
        else if (token == m_->eom && s.channel_ == State::Channel::kReasoning)
          piece = "</think>";
        else if (token == m_->message && s.channel_ == State::Channel::kHeader &&
                 ToLower(s.header_).find("to=self") != std::string::npos)
          piece = "<think>";
      }
      return {.stop = false, .token = t, .piece = std::move(piece)};
    }
    if (s.chat_ && s.channel_ == State::Channel::kHeader)
      // Recipient header (e.g. " to=self") is not user-visible text.
      return {.stop = false, .token = t, .piece = {}};
    return {.stop = false,
            .token = t,
            .piece = m_->tokenizer->DecodeTokenCopy(token)};
  }

  /// Harmony channel state after a committed token.
  void Observe(State& s, tokenization::TokenId id) const {
    if (!s.chat_) return;
    if (id == m_->start || id == m_->eom) {
      s.channel_ = State::Channel::kHeader;
      s.header_.clear();
    } else if (id == m_->message) {
      if (s.channel_ == State::Channel::kHeader) {
        s.channel_ = ToLower(s.header_).find("to=self") != std::string::npos
                         ? State::Channel::kReasoning
                         : State::Channel::kContent;
        s.header_.clear();
      }
    } else if (!m_->tokenizer->IsSpecialToken(id) &&
               s.channel_ == State::Channel::kHeader) {
      s.header_ += m_->tokenizer->DecodeTokenCopy(id);
    }
  }

  [[nodiscard]] std::optional<server::TextDecodeSelection> PreviewFirstToken(
      server::TextRunnerState& state,
      sampling::SamplerState& sampler) const override {
    return SelectNext(state, sampler);
  }

  void Advance(server::TextRunnerState& state, TextRunnerToken token)
      const override {
    auto& s = Require(state);
    if (token >= m_->runtime->Vocab())
      throw std::invalid_argument("token id is outside the vocabulary");
    const std::int32_t x = static_cast<std::int32_t>(token);
    std::string error;
    if (!m_->runtime->Forward(&x, 1, s.position(), &error)) {
      s.Invalidate();
      throw std::runtime_error("Muse-Glimmer decode: " + error);
    }
    s.AddPosition(1);
    s.tokens.push_back(x);
    Inject(s, 1);
    Observe(s, static_cast<tokenization::TokenId>(token));
  }

  [[nodiscard]] std::size_t CheckpointPosition(
      const server::TextRunnerState& state) const override {
    return Require(state).position();
  }

  [[nodiscard]] std::size_t SnapshotPayloadBytes(
      const server::TextRunnerState& state) const override {
    const auto& s = Require(state);
    std::uint64_t bytes = m_->runtime->StatePayloadBytes(s.position());
    if (m_->dflash != nullptr) bytes += m_->dflash->RingPayloadBytes();
    bytes += s.tokens.size() * sizeof(std::int32_t) +
             std::uint64_t{m_->runtime->Vocab()} * sizeof(float) +
             s.header_.size() + 64;
    return static_cast<std::size_t>(bytes);
  }

  [[nodiscard]] std::unique_ptr<server::TextRunnerSnapshot> Snapshot(
      const server::TextRunnerState& state) const override {
    const auto& s = Require(state);
    if (s.position() == 0)
      throw std::logic_error("Muse-Glimmer snapshot before the prompt");
    auto snap = std::make_unique<StateSnapshot>();
    snap->owner = m_.get();
    snap->tokens = s.tokens;
    snap->injected = m_->dflash != nullptr ? m_->dflash->injected : 0;
    snap->logits_row = s.logits_row_;
    snap->chat = s.chat_;
    snap->channel = s.channel_;
    snap->header = s.header_;
    const std::size_t vocab = m_->runtime->Vocab();
    snap->logits.resize(vocab);
    std::copy(m_->runtime->Logits() + s.logits_row_ * vocab,
              m_->runtime->Logits() + (s.logits_row_ + 1) * vocab,
              snap->logits.begin());
    std::string error;
    if (!m_->runtime->SaveState(snap->state, s.position(), &error))
      throw std::runtime_error("Muse-Glimmer snapshot: " + error);
    if (m_->dflash != nullptr && !m_->dflash->SaveRing(&snap->drafter, &error))
      throw std::runtime_error("Muse-Glimmer snapshot ring: " + error);
    return snap;
  }

  void RestoreOrFork(
      server::TextRunnerState& state,
      const server::TextRunnerSnapshot& snapshot) const override {
    const auto* snap = dynamic_cast<const StateSnapshot*>(&snapshot);
    if (snap == nullptr || snap->owner != m_.get() || snap->tokens.empty())
      throw std::invalid_argument("snapshot does not belong to this model");
    auto& s = Require(state);
    const bool rows_valid = s.tokens == snap->tokens;
    std::string error;
    if (rows_valid) {
      // The pooled state still holds exactly the snapshot's prefix: write the
      // captured rows back instead of replaying the trunk.
      if (!m_->runtime->LoadState(
              snap->state, static_cast<std::uint32_t>(snap->tokens.size()),
              &error)) {
        s.Invalidate();
        throw std::runtime_error("Muse-Glimmer snapshot restore: " + error);
      }
      if (m_->dflash != nullptr) {
        if (!snap->drafter.empty() &&
            !m_->dflash->LoadRing(snap->drafter, &error)) {
          s.Invalidate();
          throw std::runtime_error("Muse-Glimmer snapshot ring: " + error);
        }
        m_->dflash->injected = snap->injected;
      }
      m_->runtime->RestoreLogits(snap->logits_row, snap->logits);
      s.logits_row_ = snap->logits_row;
      s.chat_ = snap->chat;
      s.channel_ = snap->channel;
      s.header_ = snap->header;
      return;
    }
    // The state diverged: replay the snapshot's tokens through the trunk.
    // Forward is deterministic, so KV, taps and the draft ring come back
    // exact and the final chunk leaves the frontier logits in the mirror.
    s.Invalidate();
    for (std::size_t off = 0; off < snap->tokens.size();
         off += kPrefillChunk) {
      const std::size_t n =
          std::min<std::size_t>(kPrefillChunk, snap->tokens.size() - off);
      if (!m_->runtime->Forward(snap->tokens.data() + off, n, s.position(),
                                &error)) {
        s.Invalidate();
        throw std::runtime_error("Muse-Glimmer snapshot replay: " + error);
      }
      s.AddPosition(static_cast<std::uint32_t>(n));
      s.tokens.insert(s.tokens.end(), snap->tokens.begin() + off,
                      snap->tokens.begin() + off + n);
      Inject(s, n);
    }
    s.logits_row_ = 0;
    s.chat_ = snap->chat;
    s.channel_ = snap->channel;
    s.header_ = snap->header;
  }

 private:
  bool IsStop(tokenization::TokenId token) const {
    return m_->tokenizer->IsStopToken(token) ||
           (m_->eot != tokenization::kInvalidTokenId && token == m_->eot);
  }

  std::shared_ptr<Model> m_;
  // Adaptive draft-width state (DecodeStep is const; single session).
  mutable float draft_ema_ = 0.0F;
  mutable unsigned draft_rounds_ = 0;
  mutable bool draft_shrunk_ = false;
  mutable std::atomic<std::uint32_t> states_{0};
};

}  // namespace

std::shared_ptr<server::TextModelRunner> CreateTextRunner(
    const std::string& model_path, const ServeConfig& config,
    std::string* error) {
  auto model = std::make_shared<Model>();
  model->config = config;
  const std::uint32_t context =
      config.max_context != 0 ? config.max_context : kDefaultContext;

  std::unique_ptr<core::GgufReader> reader;
  try {
    reader = core::GgufReader::OpenFile(model_path, error);
  } catch (const std::exception& e) {
    if (error != nullptr)
      *error = std::string("Muse-Glimmer GGUF open failed: ") + e.what();
    return nullptr;
  }
  if (reader == nullptr)
    return nullptr;

  if (!LoadGeometry(*reader, &model->geometry, error))
    return nullptr;

  const bool dflash = config.drafting == ServeConfig::Drafting::kDFlash;
  if (dflash && config.dflash_model_path.empty()) {
    if (error != nullptr)
      *error = "--speculative dflash2 needs --dflash-model";
    return nullptr;
  }

  model->tokenizer = tokenization::QwenTokenizer::CreateFromGguf(*reader,
                                                                 error);
  if (model->tokenizer == nullptr)
    return nullptr;
  if (model->tokenizer->GetVocabSize() != model->geometry.vocab) {
    if (error != nullptr)
      *error = "tokenizer vocabulary (" +
               std::to_string(model->tokenizer->GetVocabSize()) +
               ") does not match token_embd.weight (" +
               std::to_string(model->geometry.vocab) + ")";
    return nullptr;
  }
  model->eot = reader->GetMetadataUint32("tokenizer.ggml.eot_token_id")
                   .value_or(tokenization::kInvalidTokenId);
  const auto special = [&](std::string_view spelling) {
    return model->tokenizer->FindSpecialToken(spelling)
        .value_or(tokenization::kInvalidTokenId);
  };
  model->start = special("<|start|>");
  model->message = special("<|message|>");
  model->eom = special("<|eom|>");
  const auto assistant = model->tokenizer->Encode("assistant");
  model->assistant =
      assistant.size() == 1 ? assistant.front() : tokenization::kInvalidTokenId;

  model->runtime = std::make_unique<Runtime>();
  // Verify scores a few rows past the last committed position.
  if (!model->runtime->Init(*reader, model->geometry,
                            context + static_cast<std::uint32_t>(kMaxVerifyRows),
                            error))
    return nullptr;
  if (dflash) {
    std::unique_ptr<core::GgufReader> draft_reader;
    try {
      draft_reader = core::GgufReader::OpenFile(config.dflash_model_path, error);
    } catch (const std::exception& e) {
      if (error != nullptr)
        *error = std::string("DFlash GGUF open failed: ") + e.what();
      return nullptr;
    }
    if (draft_reader == nullptr) return nullptr;
    model->dflash = DFlash::Load(*draft_reader, model->runtime.get(), context,
                                 error);
    if (model->dflash == nullptr) return nullptr;
  }

  model->limit = context;
  model->model_id = reader->GetMetadataString("general.name")
                        .value_or("muse-glimmer-1.5-30b");
  // The weights are bound; the mmap can go.
  reader.reset();
  return std::make_shared<Runner>(std::move(model));
}

}  // namespace gufo::models::muse_glimmer