// gufo serve's text runner for Muse-Glimmer-1.5-30B (see text_runner.hpp).
//
// Stage 0 is the scaffold: the GGUF geometry binds, the runner contract is
// complete and one state is servable, but no forward pass exists yet — every
// generation entry point throws a clear Stage-1 error. The inkling2
// tokenizer, the gated SWA/global attention trunk, logit soft-capping and
// the DFlash-2 drafter follow (docs/models/muse-glimmer/PORT-PLAN.md).
#include "src/models/muse_glimmer/text_runner.hpp"

#include <atomic>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/models/muse_glimmer/engine.hpp"

namespace gufo::models::muse_glimmer {
namespace {

using server::TextRunnerToken;

constexpr std::uint32_t kDefaultContext = 131072;
constexpr std::string_view kStateAbi = "muse-glimmer-gfx1151-state-v1";

[[noreturn]] void NotImplemented(const char* what) {
  throw std::logic_error(std::string("Muse-Glimmer ") + what +
                         " is not implemented yet (Stage 1; see "
                         "docs/models/muse-glimmer/PORT-PLAN.md)");
}

struct Model {
  ServeConfig config;
  Config geometry;
  std::uint32_t limit{0};  // usable context
  std::string model_id;
};

class State final : public server::TextRunnerState {
 public:
  explicit State(std::shared_ptr<Model> model) : model(std::move(model)) {}

  void Invalidate() noexcept override {
    position_ = 0;
    kv.clear();
  }

  [[nodiscard]] std::uint32_t position() const noexcept { return position_; }

 private:
  std::shared_ptr<Model> model;
  /// Token ids behind the (Stage 1) KV rows; Stage 0 never fills them.
  std::vector<std::int32_t> kv;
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
                // Stage 0 computes nothing: every capability stays off.
                .incremental_prefill = false,
                .snapshot = false,
                .fork = false,
                .final_token_advance_required = true,
                .incremental_text_is_exact = false,
                .multi_token_decode = false,
                .batched_multi_token_decode = false,
                .batched_multi_token_decode_max_width = 0,
                .prefix_reuse = false,
            },
        .persistence = std::nullopt,
    };
  }

  [[nodiscard]] server::TextRunnerResourceClaim ResourceClaim() const override {
    return {
        .resident_weights_bytes = std::nullopt,
        .state_capacity_bytes = std::nullopt,
        .per_request_state_bytes = std::nullopt,
        .temporary_scratch_bytes = std::nullopt,
        .retained_snapshot_capacity_bytes = server::HostSnapshotBudgetBytes(),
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
    (void)text;
    NotImplemented("Tokenize (inkling2 tokenizer)");
  }

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>>
  RenderAndTokenize(const server::ChatRequest& request) const override {
    (void)request;
    NotImplemented("chat rendering (inkling2 + Harmony)");
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    (void)tokens;
    NotImplemented("Decode (inkling2 tokenizer)");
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
    (void)state;
    (void)prompt;
    (void)offset;
    (void)max_input_tokens;
    NotImplemented("Prefill (forward pass)");
  }

  [[nodiscard]] server::TextDecodeSelection SelectNext(
      server::TextRunnerState& state, sampling::SamplerState& sampler)
      const override {
    (void)state;
    (void)sampler;
    NotImplemented("SelectNext (forward pass)");
  }

  void Advance(server::TextRunnerState& state, TextRunnerToken token)
      const override {
    (void)state;
    (void)token;
    NotImplemented("Advance (forward pass)");
  }

  [[nodiscard]] std::size_t CheckpointPosition(
      const server::TextRunnerState& state) const override {
    return Require(state).position();
  }

 private:
  std::shared_ptr<Model> m_;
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

  if (config.drafting == ServeConfig::Drafting::kDFlash &&
      config.dflash_model_path.empty()) {
    if (error != nullptr)
      *error = "--speculative dflash2 needs --draft-model <path>";
    return nullptr;
  }

  model->limit = context;
  model->model_id = reader->GetMetadataString("general.name")
                        .value_or("muse-glimmer-1.5-30b");
  return std::make_shared<Runner>(std::move(model));
}

}  // namespace gufo::models::muse_glimmer
