#ifndef GUFO_MODELS_MUSE_GLIMMER_HARMONY_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_HARMONY_HPP_

#include <optional>
#include <string>

#include "src/cli/serve/text_generation_backend.hpp"

// Muse-Glimmer Harmony/ATEM chat rendering. The hand-coded renderer matches
// the jinja template embedded in the GGUF (tokenizer.chat_template) so the
// served prompt is the one the model was trained with. See
// docs/models/muse-glimmer/PORT-PLAN.md.
namespace gufo::models::muse_glimmer {

/// Renders a chat request into the Harmony prompt, starting with the BOS
/// token and ending with the generation prompt (`<|start|>assistant`).
/// `reasoning_strength` is one of the template's four levels: 8 (low),
/// 32 (medium), 256 (high), 512 (xhigh, the default). Returns nullopt and
/// sets *error on input the template would reject.
[[nodiscard]] std::optional<std::string> RenderHarmony(
    const server::ChatRequest& request, int reasoning_strength,
    std::string* error);

}  // namespace gufo::models::muse_glimmer

#endif  // GUFO_MODELS_MUSE_GLIMMER_HARMONY_HPP_