// Muse-Glimmer-1.5-30B geometry bind (see engine.hpp).
#include "src/models/muse_glimmer/engine.hpp"

#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace gufo::models::muse_glimmer {
namespace {

bool MetaUint32(const core::GgufReader& reader, std::string_view key,
                std::uint32_t* out, std::string* error) {
  const auto value = reader.GetMetadataUint32(key);
  if (!value.has_value()) {
    if (error != nullptr)
      *error = "Muse-Glimmer GGUF is missing key: " + std::string(key);
    return false;
  }
  *out = *value;
  return true;
}

bool MetaFloat32(const core::GgufReader& reader, std::string_view key,
                 float* out, std::string* error) {
  const auto value = reader.GetMetadataFloat32(key);
  if (!value.has_value()) {
    if (error != nullptr)
      *error = "Muse-Glimmer GGUF is missing key: " + std::string(key);
    return false;
  }
  *out = *value;
  return true;
}

}  // namespace

bool LoadGeometry(const core::GgufReader& reader, Config* config,
                  std::string* error) {
  auto fail = [&error](const std::string& message) {
    if (error != nullptr)
      *error = message;
    return false;
  };

  const auto arch = reader.GetMetadataString("general.architecture");
  if (!arch.has_value() || *arch != "muse-glimmer")
    return fail("not a Muse-Glimmer GGUF (general.architecture='" +
                std::string(arch.value_or("")) + "')");

  std::uint32_t value_length = 0;
  if (!MetaUint32(reader, "muse-glimmer.block_count", &config->layers, error) ||
      !MetaUint32(reader, "muse-glimmer.embedding_length", &config->hidden,
                  error) ||
      !MetaUint32(reader, "muse-glimmer.feed_forward_length", &config->ffn,
                  error) ||
      !MetaUint32(reader, "muse-glimmer.attention.head_count", &config->heads,
                  error) ||
      !MetaUint32(reader, "muse-glimmer.attention.head_count_kv",
                  &config->kv_heads, error) ||
      !MetaUint32(reader, "muse-glimmer.attention.key_length",
                  &config->head_dim, error) ||
      !MetaUint32(reader, "muse-glimmer.attention.value_length",
                  &value_length, error) ||
      !MetaUint32(reader, "muse-glimmer.context_length", &config->context,
                  error) ||
      !MetaUint32(reader, "muse-glimmer.attention.sliding_window",
                  &config->sliding_window, error) ||
      !MetaFloat32(reader, "muse-glimmer.rope.freq_base",
                   &config->rope_freq_base, error) ||
      !MetaFloat32(reader, "muse-glimmer.attention.layer_norm_rms_epsilon",
                   &config->norm_epsilon, error) ||
      !MetaFloat32(reader, "muse-glimmer.final_logit_softcapping",
                   &config->logit_softcapping, error) ||
      !MetaFloat32(reader, "muse-glimmer.logit_scale", &config->logit_scale,
                   error))
    return false;

  config->pre_tokenizer =
      std::string(reader.GetMetadataString("tokenizer.ggml.pre").value_or(""));

  // Vocabulary: no metadata key carries it; the embedding tensor does.
  // GGUF 2-D dims are [contiguous, slow]: token_embd.weight is
  // [hidden, vocab] with each vocabulary row contiguous.
  const auto* embd = reader.FindTensor("token_embd.weight");
  if (embd == nullptr || embd->dimensions.size() != 2)
    return fail("missing token_embd.weight [hidden, vocab]");
  config->vocab = static_cast<std::uint32_t>(embd->dimensions[1]);
  const auto* head = reader.FindTensor("output.weight");
  if (head == nullptr || head->dimensions.size() != 2 ||
      head->dimensions[0] != embd->dimensions[0] ||
      head->dimensions[1] != embd->dimensions[1])
    return fail("output.weight is missing or does not match token_embd.weight");

  // Layer pattern: a bool array ([T,T,T,F] x 13 on this model). The reader
  // parses bool arrays into vector<uint64_t> of 0/1.
  const auto* pattern =
      reader.FindMetadata("muse-glimmer.attention.sliding_window_pattern");
  if (pattern == nullptr || pattern->type != core::GgufValueType::kArray)
    return fail("missing muse-glimmer.attention.sliding_window_pattern");
  const auto* values =
      std::get_if<std::vector<std::uint64_t>>(&pattern->value);
  if (values == nullptr || values->size() != config->layers)
    return fail("sliding_window_pattern length does not match block_count");
  config->swa.assign(values->begin(), values->end());

  if (config->layers == 0 || config->hidden == 0 || config->heads == 0 ||
      config->kv_heads == 0 || config->head_dim == 0)
    return fail("muse-glimmer geometry has an empty dimension");
  if (config->vocab == 0)
    return fail("token_embd.weight has an empty vocabulary");
  if (config->heads % config->kv_heads != 0)
    return fail("head_count must be divisible by head_count_kv");
  if (value_length != config->head_dim)
    return fail("key_length and value_length differ");
  if (config->sliding_window == 0 || config->sliding_window > config->context)
    return fail("sliding_window is out of range");
  if (config->pre_tokenizer != "inkling2")
    return fail("tokenizer pre '" + config->pre_tokenizer +
                "' is not inkling2 (Stage 1 supports inkling2 only)");
  return true;
}

}  // namespace gufo::models::muse_glimmer
