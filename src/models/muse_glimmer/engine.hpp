#ifndef GUFO_MODELS_MUSE_GLIMMER_ENGINE_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_ENGINE_HPP_

#include <cstdint>
#include <string>
#include <string_view>

#include "src/core/gguf_reader.hpp"

/// Muse-Glimmer-1.5-30B (GGUF arch muse-glimmer): Stage-0 geometry bind.
/// The trunk is a dense transformer with gated attention and a
/// [T,T,T,F]x13 layer pattern — 39 SWA-2048 layers (RoPE theta 500k) plus
/// 13 global NoPE layers — logit soft-capping and an inkling2 tokenizer.
/// The inference engine lands in Stage 1; see
/// docs/models/muse-glimmer/PORT-PLAN.md.
namespace gufo::models::muse_glimmer {

/// Trunk geometry, read from the GGUF `muse-glimmer.*` metadata keys.
struct Config {
  std::uint32_t layers{0};
  std::uint32_t hidden{0};
  std::uint32_t ffn{0};
  std::uint32_t heads{0};
  std::uint32_t kv_heads{0};
  std::uint32_t head_dim{0};
  std::uint32_t context{0};
  /// RoPE base of the SWA layers only; the global layers are NoPE.
  float rope_freq_base{0.0f};
  std::uint32_t sliding_window{0};
  float norm_epsilon{0.0f};
  float logit_softcapping{0.0f};
  float logit_scale{0.0f};
  /// Tokenizer pre-tokenizer; this port supports "inkling2" only.
  std::string pre_tokenizer;
};

/// Reads and validates the trunk geometry from an open GGUF. Returns false
/// and sets *error when a key is missing or the shape is inconsistent.
bool LoadGeometry(const core::GgufReader& reader, Config* config,
                  std::string* error);

}  // namespace gufo::models::muse_glimmer

#endif  // GUFO_MODELS_MUSE_GLIMMER_ENGINE_HPP_
