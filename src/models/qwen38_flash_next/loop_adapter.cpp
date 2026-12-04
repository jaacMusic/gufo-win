#include "src/models/qwen38_flash_next/loop_adapter.hpp"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <istream>
#include <unordered_map>
#include <unordered_set>

#include "src/core/json.hpp"

namespace gufo::models::qwen38_flash_next {

namespace fs = std::filesystem;

namespace {

// lora_alpha 32 over lora_rank 16, both validated against the checkpoint.
constexpr float kLoraScale = 2.0F;
constexpr std::uint32_t kSlotRows = 7;  ///< pass/rem delta rows per module.

std::optional<json::Value> ParseJsonFile(const std::string& path,
                                         std::string* error) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    *error = "cannot open " + path;
    return std::nullopt;
  }
  const std::string text((std::istreambuf_iterator<char>(in)),
                         std::istreambuf_iterator<char>());
  try {
    return json::parse(text);
  } catch (const std::exception& e) {
    *error = "invalid JSON in " + path + ": " + e.what();
    return std::nullopt;
  }
}

bool RequireNumber(const json::Value& object, const std::string& key,
                   double expected, const char* what, std::string* error) {
  const json::Value* value = object.find(key);
  if (value == nullptr || !value->is_number() ||
      value->as_double() != expected) {
    *error = std::string("unsupported ") + what + " " + key;
    return false;
  }
  return true;
}

bool RequireString(const json::Value& object, const std::string& key,
                   const std::string& expected, const char* what,
                   std::string* error) {
  const json::Value* value = object.find(key);
  if (value == nullptr || !value->is_string() || value->str() != expected) {
    *error = std::string("unsupported ") + what + " " + key;
    return false;
  }
  return true;
}

bool RequireBool(const json::Value& object, const std::string& key,
                 bool expected, const char* what, std::string* error) {
  const json::Value* value = object.find(key);
  if (value == nullptr || !value->is_bool() || value->as_bool() != expected) {
    *error = std::string("unsupported ") + what + " " + key;
    return false;
  }
  return true;
}

/// Reads F32 tensors out of an open safetensors file, by name.
class TensorFile {
public:
  TensorFile(const std::string& path, std::string* error)
      : in_(path, std::ios::binary) {
    if (!in_) {
      *error = "cannot open " + path;
      return;
    }
    in_.seekg(0, std::ios::end);
    const auto end = in_.tellg();
    in_.seekg(0);
    std::array<char, 8> length_bytes{};
    if (!in_.read(length_bytes.data(), 8) || end < 8) {
      *error = "invalid safetensors header length in " + path;
      return;
    }
    std::uint64_t header_length = 0;
    std::memcpy(&header_length, length_bytes.data(), 8);
    if (header_length == 0 ||
        header_length > static_cast<std::uint64_t>(end) - 8) {
      *error = "invalid safetensors header size in " + path;
      return;
    }
    std::string header_text(header_length, '\0');
    if (!in_.read(header_text.data(),
                  static_cast<std::streamsize>(header_length))) {
      *error = "cannot read safetensors header in " + path;
      return;
    }
    try {
      header_ = json::parse(header_text);
    } catch (const std::exception& e) {
      *error = std::string("invalid safetensors header JSON: ") + e.what();
      return;
    }
    data_base_ = 8 + header_length;
    for (const auto& [name, value] : header_.members()) {
      if (name == "__metadata__" || !value.is_object()) {
        continue;
      }
      const json::Value* dtype = value.find("dtype");
      const json::Value* offsets = value.find("data_offsets");
      if (dtype == nullptr || !dtype->is_string() || dtype->str() != "F32" ||
          offsets == nullptr || !offsets->is_array() || offsets->size() != 2 ||
          !offsets->items()[0].is_number() ||
          !offsets->items()[1].is_number()) {
        *error = "unsupported safetensors tensor " + name;
        return;
      }
      tensors_[name] = {offsets->items()[0].as_size(),
                        offsets->items()[1].as_size()};
    }
    ok_ = error->empty();
  }

  [[nodiscard]] bool Ok() const noexcept { return ok_; }

  /// Marks `name` consumed so the completeness check can skip it.
  void Skip(const std::string& name) { seen_.insert(name); }

  [[nodiscard]] std::vector<float> Read(const std::string& name,
                                        std::size_t count, std::string* error) {
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) {
      *error = "missing safetensors tensor " + name;
      return {};
    }
    seen_.insert(name);
    const std::uint64_t begin = data_base_ + it->second.first;
    const std::uint64_t bytes = it->second.second - it->second.first;
    if (it->second.second <= it->second.first || bytes != count * 4) {
      *error = "unexpected shape of safetensors tensor " + name;
      return {};
    }
    std::vector<float> values(count);
    in_.clear();
    in_.seekg(static_cast<std::streamoff>(begin));
    if (!in_.read(reinterpret_cast<char*>(values.data()),
                  static_cast<std::streamsize>(bytes))) {
      *error = "cannot read safetensors tensor " + name;
      return {};
    }
    return values;
  }

  /// Fails when the file carries tensors this loader never consumed.
  [[nodiscard]] bool AllConsumed(std::string* error) const {
    for (const auto& [name, offsets] : tensors_) {
      (void)offsets;
      if (seen_.count(name) == 0) {
        *error = "unknown loop adapter tensor " + name;
        return false;
      }
    }
    return true;
  }

private:
  std::ifstream in_;
  json::Value header_;
  std::unordered_map<std::string, std::pair<std::uint64_t, std::uint64_t>>
      tensors_;
  std::unordered_set<std::string> seen_;
  std::uint64_t data_base_{0};
  bool ok_{false};
};

struct Dims {
  std::uint32_t in;
  std::uint32_t out;
};

[[nodiscard]] std::optional<Dims> ExpectedDims(const Config& c,
                                               std::string_view module) {
  const std::uint32_t hidden = c.hidden_size;
  const std::uint32_t value = c.SsmValueDim();
  if (module == "linear_attn.in_proj_qkv")
    return Dims{hidden, 2 * c.SsmKeyDim() + value};
  if (module == "linear_attn.in_proj_z")
    return Dims{hidden, value};
  if (module == "linear_attn.in_proj_a" || module == "linear_attn.in_proj_b")
    return Dims{hidden, c.ssm_num_v_heads};
  if (module == "linear_attn.out_proj")
    return Dims{value, hidden};
  if (module == "self_attn.q_proj")
    return Dims{hidden, 2 * c.AttentionQDim()};
  if (module == "self_attn.k_proj" || module == "self_attn.v_proj")
    return Dims{hidden, c.AttentionKvDim()};
  if (module == "self_attn.o_proj")
    return Dims{c.AttentionQDim(), hidden};
  if (module == "mlp.gate")
    return Dims{hidden, c.num_experts};
  if (module == "mlp.shared_expert.gate_proj" ||
      module == "mlp.shared_expert.up_proj")
    return Dims{hidden, c.shared_expert_ff};
  if (module == "mlp.shared_expert.down_proj")
    return Dims{c.shared_expert_ff, hidden};
  return std::nullopt;
}

using LoraMember =
    std::optional<LoopAdapter::LoopLora> LoopAdapter::LayerLoras::*;

struct ModuleSpec {
  std::string_view name;
  LoraMember member;
  bool attention_only;  ///< absent from GDN (linear) layers
  bool linear_only;     ///< absent from full-attention layers
};

constexpr ModuleSpec kModules[] = {
    {"linear_attn.in_proj_qkv", &LoopAdapter::LayerLoras::in_qkv, false, true},
    {"linear_attn.in_proj_z", &LoopAdapter::LayerLoras::in_z, false, true},
    {"linear_attn.in_proj_a", &LoopAdapter::LayerLoras::in_a, false, true},
    {"linear_attn.in_proj_b", &LoopAdapter::LayerLoras::in_b, false, true},
    {"linear_attn.out_proj", &LoopAdapter::LayerLoras::out_proj, false, true},
    {"self_attn.q_proj", &LoopAdapter::LayerLoras::q, true, false},
    {"self_attn.k_proj", &LoopAdapter::LayerLoras::k, true, false},
    {"self_attn.v_proj", &LoopAdapter::LayerLoras::v, true, false},
    {"self_attn.o_proj", &LoopAdapter::LayerLoras::o, true, false},
    {"mlp.gate", &LoopAdapter::LayerLoras::router, false, false},
    {"mlp.shared_expert.gate_proj", &LoopAdapter::LayerLoras::shexp_gate, false,
     false},
    {"mlp.shared_expert.up_proj", &LoopAdapter::LayerLoras::shexp_up, false,
     false},
    {"mlp.shared_expert.down_proj", &LoopAdapter::LayerLoras::shexp_down, false,
     false},
};

// Loads one module's LoRA pair into `target` (and per-pass gate rows when
// `per_pass`; the rows are still consumed at T=1 so nothing is left unread).
bool LoadModule(const Config& config, TensorFile& file,
                const std::string& prefix, const ModuleSpec& spec,
                LoopAdapter::LayerLoras& target, std::uint32_t passes,
                bool per_pass, std::string* error) {
  const auto dims = ExpectedDims(config, spec.name);
  if (!dims) {
    *error = "unknown loop adapter module " + std::string(spec.name);
    return false;
  }
  LoopAdapter::LoopLora lora;
  lora.in = dims->in;
  lora.out = dims->out;
  lora.a =
      file.Read(prefix + ".lora_a", LoopAdapter::kLoraRank * dims->in, error);
  if (!error->empty())
    return false;
  lora.b = file.Read(
      prefix + ".lora_b",
      static_cast<std::size_t>(dims->out) * LoopAdapter::kLoraRank, error);
  if (!error->empty())
    return false;
  // Consume the per-pass rows even at T=1 so AllConsumed stays satisfied.
  std::vector<float> pass_delta;
  std::vector<float> rem_delta;
  if (per_pass) {
    pass_delta = file.Read(prefix + ".pass_delta",
                           kSlotRows * LoopAdapter::kLoraRank, error);
    if (!error->empty())
      return false;
    rem_delta = file.Read(prefix + ".rem_delta",
                          kSlotRows * LoopAdapter::kLoraRank, error);
    if (!error->empty())
      return false;
  }
  if (passes > 1) {
    lora.gates.resize(static_cast<std::size_t>(passes - 1) *
                      LoopAdapter::kLoraRank);
    for (std::uint32_t p = 1; p < passes; ++p) {
      const std::size_t row =
          static_cast<std::size_t>(p - 1) * LoopAdapter::kLoraRank;
      const std::size_t rem =
          static_cast<std::size_t>(passes - 1 - p) * LoopAdapter::kLoraRank;
      for (std::uint32_t r = 0; r < LoopAdapter::kLoraRank; ++r) {
        lora.gates[row + r] = 1.0F + pass_delta[row + r] + rem_delta[rem + r];
      }
    }
  }
  target.*spec.member = std::move(lora);
  return true;
}

}  // namespace

void LoopAdapter::LoopLora::Apply(std::span<const float> x,
                                  std::span<float> dst,
                                  std::uint32_t pass) const {
  const float* gate =
      gates.empty()
          ? nullptr
          : gates.data() + static_cast<std::size_t>(pass - 1) * kLoraRank;
  float y[kLoraRank];
  for (std::uint32_t r = 0; r < kLoraRank; ++r) {
    const float* row = a.data() + static_cast<std::size_t>(r) * in;
    float acc = 0.0F;
    for (std::uint32_t j = 0; j < in; ++j) {
      acc += x[j] * row[j];
    }
    y[r] = acc * (gate == nullptr ? 1.0F : gate[r]) * kLoraScale;
  }
  for (std::uint32_t i = 0; i < out; ++i) {
    const float* row = b.data() + static_cast<std::size_t>(i) * kLoraRank;
    float acc = 0.0F;
    for (std::uint32_t r = 0; r < kLoraRank; ++r) {
      acc += y[r] * row[r];
    }
    dst[i] += acc;
  }
}

std::optional<LoopAdapter> LoopAdapter::Load(const Config& config,
                                             const std::string& path,
                                             std::uint32_t passes,
                                             std::string* error) {
  if (error != nullptr) {
    error->clear();
  }
  const fs::path file(path);

  // The sidecar JSON pins the semantics this loader implements.
  const auto sidecar =
      ParseJsonFile((file.parent_path() / "ckpt_final.json").string(), error);
  if (!sidecar) {
    return std::nullopt;
  }
  // The v3.1 merged adapter omits `arch`; its tensor layout still pins
  // qwen4_exp, so accept an absent field but reject a different one.
  const json::Value* arch = sidecar->find("arch");
  if (!RequireNumber(*sidecar, "version", 3, "loop adapter", error) ||
      (arch != nullptr &&
       !RequireString(*sidecar, "arch", "qwen4_exp", "loop adapter", error))) {
    return std::nullopt;
  }
  const json::Value* loop = sidecar->find("loop_config");
  if (loop == nullptr || !loop->is_object()) {
    *error = "loop adapter config missing loop_config";
    return std::nullopt;
  }
  const json::Value* num_passes = loop->find("num_passes");
  const json::Value* max_passes = loop->find("max_passes");
  if (num_passes == nullptr || !num_passes->is_number() ||
      max_passes == nullptr || !max_passes->is_number()) {
    *error = "loop adapter config missing pass counts";
    return std::nullopt;
  }
  if (passes == 0) {
    // HF README / VLLM_LOOPED_NUM_PASSES: T=2 is the verified default.
    const auto trained = static_cast<std::uint32_t>(num_passes->as_size());
    passes = trained < 2 ? trained : 2;
  }
  if (passes < 1 || passes > kMaxPasses ||
      passes > static_cast<std::uint32_t>(max_passes->as_size())) {
    *error = "loop pass count out of range";
    return std::nullopt;
  }
  // Strata clamps p_idx/rem_idx to [0, min(slots - 1, t_max - 2)]; without the
  // clamp a pass above t_max reads a different gate slot than the reference.
  if (const json::Value* t_max = loop->find("t_max");
      t_max != nullptr && t_max->is_number() &&
      passes > static_cast<std::uint32_t>(t_max->as_size())) {
    *error = "loop pass count exceeds the checkpoint's t_max";
    return std::nullopt;
  }
  if (!RequireNumber(*loop, "core_start", 16, "loop config", error) ||
      !RequireNumber(*loop, "core_end", 32, "loop config", error) ||
      !RequireNumber(*loop, "lora_rank", kLoraRank, "loop config", error) ||
      !RequireNumber(*loop, "lora_alpha", 32.0, "loop config", error) ||
      !RequireNumber(*loop, "router_lora_rank", kLoraRank, "loop config",
                     error) ||
      !RequireNumber(*loop, "coda_lora_rank", kLoraRank, "loop config",
                     error) ||
      !RequireNumber(*loop, "coda_lora_layers", kCodaLayers, "loop config",
                     error) ||
      !RequireNumber(*loop, "mixer_rank", 128, "loop config", error) ||
      !RequireNumber(*loop, "entry_rank", 128, "loop config", error) ||
      !RequireNumber(*loop, "loop_cd_omega", 0.0, "loop config", error) ||
      !RequireBool(*loop, "per_pass_conditioning", true, "loop config",
                   error) ||
      (loop->find("fp32_lora_eval") != nullptr &&
       !RequireBool(*loop, "fp32_lora_eval", false, "loop config", error)) ||
      !RequireString(*loop, "mode", "gated_workspace", "loop config", error)) {
    return std::nullopt;
  }
  // The trunk must carry the prelude, the looped core and the coda range.
  if (config.num_layers < 32 + kCodaLayers) {
    *error = "trunk has no room for the looped core and coda";
    return std::nullopt;
  }

  TensorFile tensors(path, error);
  if (!tensors.Ok()) {
    return std::nullopt;
  }

  LoopAdapter adapter;
  adapter.passes_ = passes;
  const std::uint32_t hc_dim = config.HcDim();
  const std::size_t per_pass = static_cast<std::size_t>(passes - 1);

  // workspace_entry + per-pass folded gs/gm.
  adapter.entry.norm_s =
      tensors.Read("workspace_entry.norm_s.weight", hc_dim, error);
  adapter.entry.norm_a =
      tensors.Read("workspace_entry.norm_a.weight", hc_dim, error);
  adapter.entry.a =
      tensors.Read("workspace_entry.entry_a",
                   2 * static_cast<std::size_t>(hc_dim) * 128, error);
  adapter.entry.b = tensors.Read("workspace_entry.entry_b",
                                 static_cast<std::size_t>(hc_dim) * 128, error);
  const std::vector<float> g_state_base =
      tensors.Read("workspace_entry.g_state_base", hc_dim, error);
  const std::vector<float> g_mix_base =
      tensors.Read("workspace_entry.g_mix_base", hc_dim, error);
  const std::vector<float> g_state_pass =
      tensors.Read("workspace_entry.g_state_pass", kSlotRows * hc_dim, error);
  const std::vector<float> g_state_rem =
      tensors.Read("workspace_entry.g_state_rem", kSlotRows * hc_dim, error);
  const std::vector<float> g_mix_pass =
      tensors.Read("workspace_entry.g_mix_pass", kSlotRows * hc_dim, error);
  const std::vector<float> g_mix_rem =
      tensors.Read("workspace_entry.g_mix_rem", kSlotRows * hc_dim, error);
  if (!error->empty()) {
    return std::nullopt;
  }
  adapter.entry_gs.resize(per_pass * hc_dim);
  adapter.entry_gm.resize(per_pass * hc_dim);
  for (std::uint32_t p = 1; p < passes; ++p) {
    const std::size_t dst = static_cast<std::size_t>(p - 1) * hc_dim;
    const std::size_t pi = static_cast<std::size_t>(p - 1) * hc_dim;
    const std::size_t ri = static_cast<std::size_t>(passes - 1 - p) * hc_dim;
    for (std::uint32_t i = 0; i < hc_dim; ++i) {
      adapter.entry_gs[dst + i] = std::tanh(
          g_state_base[i] + g_state_pass[pi + i] + g_state_rem[ri + i]);
      adapter.entry_gm[dst + i] =
          g_mix_base[i] + g_mix_pass[pi + i] + g_mix_rem[ri + i];
    }
  }

  // Core steps: mixer + LoRA modules per layer type.
  adapter.mixer_g.resize(per_pass * kCoreSteps * hc_dim);
  adapter.mixer_dk.resize(per_pass * kCoreSteps * hc_dim);
  for (std::uint32_t step = 0; step < kCoreSteps; ++step) {
    const std::string pfx = "core_steps." + std::to_string(step) + ".";
    const std::uint32_t layer = 16 + step;
    Mixer& mixer = adapter.mixers[step];
    mixer.norm = tensors.Read(pfx + "mixer.norm.weight", hc_dim, error);
    mixer.a = tensors.Read(pfx + "mixer.mix_a",
                           static_cast<std::size_t>(hc_dim) * 128, error);
    mixer.b = tensors.Read(pfx + "mixer.mix_b",
                           static_cast<std::size_t>(hc_dim) * 128, error);
    const std::vector<float> gamma =
        tensors.Read(pfx + "mixer.gamma", hc_dim, error);
    const std::vector<float> kappa =
        tensors.Read(pfx + "mixer.delta_kappa", hc_dim, error);
    const std::vector<float> gamma_pass =
        tensors.Read(pfx + "mixer.gamma_pass", kSlotRows * hc_dim, error);
    const std::vector<float> gamma_rem =
        tensors.Read(pfx + "mixer.gamma_rem", kSlotRows * hc_dim, error);
    const std::vector<float> dkappa_pass =
        tensors.Read(pfx + "mixer.dkappa_pass", kSlotRows * hc_dim, error);
    const std::vector<float> dkappa_rem =
        tensors.Read(pfx + "mixer.dkappa_rem", kSlotRows * hc_dim, error);
    if (!error->empty()) {
      return std::nullopt;
    }
    for (std::uint32_t p = 1; p < passes; ++p) {
      const std::size_t dst =
          (static_cast<std::size_t>(p - 1) * kCoreSteps + step) * hc_dim;
      const std::size_t pi = static_cast<std::size_t>(p - 1) * hc_dim;
      const std::size_t ri = static_cast<std::size_t>(passes - 1 - p) * hc_dim;
      for (std::uint32_t i = 0; i < hc_dim; ++i) {
        adapter.mixer_g[dst + i] =
            gamma[i] + gamma_pass[pi + i] + gamma_rem[ri + i];
        adapter.mixer_dk[dst + i] =
            kappa[i] + dkappa_pass[pi + i] + dkappa_rem[ri + i];
      }
    }
    const bool linear = config.IsLinearLayer(layer);
    for (const ModuleSpec& spec : kModules) {
      if ((linear && spec.attention_only) || (!linear && spec.linear_only)) {
        continue;
      }
      if (!LoadModule(config, tensors, pfx + "layer." + std::string(spec.name),
                      spec, adapter.core[step], passes, true, error)) {
        return std::nullopt;
      }
    }
  }

  // Coda LoRAs: static, no per-pass rows.
  for (std::uint32_t j = 0; j < kCodaLayers; ++j) {
    const std::string pfx = "coda." + std::to_string(j) + ".";
    const bool linear = config.IsLinearLayer(32 + j);
    for (const ModuleSpec& spec : kModules) {
      if ((linear && spec.attention_only) || (!linear && spec.linear_only)) {
        continue;
      }
      if (!LoadModule(config, tensors, pfx + std::string(spec.name), spec,
                      adapter.coda[j], 1, false, error)) {
        return std::nullopt;
      }
    }
  }

  // Draft-alignment bridges are unused: gufo drafts from the post-loop
  // hidden state via the MTP sidecar.
  for (std::uint32_t layer : {25, 35, 45}) {
    for (const std::string suffix : {"proj_a", "proj_b", "norm.weight"}) {
      tensors.Skip("dflash_bridges.layer_" + std::to_string(layer) + "." +
                   suffix);
    }
  }
  if (!tensors.AllConsumed(error)) {
    return std::nullopt;
  }
  return adapter;
}

}  // namespace gufo::models::qwen38_flash_next