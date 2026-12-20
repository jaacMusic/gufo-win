#ifndef GUFO_MODELS_MUSE_GLIMMER_TEXT_RUNNER_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_TEXT_RUNNER_HPP_

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

#include "src/cli/serve/text_model_runner.hpp"

/// `gufo serve` for Muse-Glimmer-1.5-30B (muse-glimmer) GGUFs. Stage 0 is
/// the scaffold: the GGUF geometry binds and the TextModelRunner contract is
/// in place; generation arrives in Stage 1 (see
/// docs/models/muse-glimmer/PORT-PLAN.md).
namespace gufo::models::muse_glimmer {

/// Serve settings, mapped from gufo serve's flags (inference_backend.cpp).
struct ServeConfig {
  enum class Drafting { kOff, kDFlash };
  /// Context tokens (0 = 131072).
  std::uint32_t max_context{0};
  /// Muse-Glimmer drafts with DFlash-2 only; there is no in-GGUF MTP block.
  Drafting drafting{Drafting::kOff};
  std::string dflash_model_path;
  /// Most drafts per step (the DFlash-2 block size is 16).
  std::uint32_t max_draft_tokens{16};
};

/// True for the GGUF architecture this runtime serves.
[[nodiscard]] inline bool IsMuseArchitecture(std::string_view architecture) {
  return architecture == "muse-glimmer";
}

/// Loads the model and returns its runner (one session).
[[nodiscard]] std::shared_ptr<server::TextModelRunner> CreateTextRunner(
    const std::string& model_path, const ServeConfig& config,
    std::string* error);

}  // namespace gufo::models::muse_glimmer

#endif  // GUFO_MODELS_MUSE_GLIMMER_TEXT_RUNNER_HPP_
