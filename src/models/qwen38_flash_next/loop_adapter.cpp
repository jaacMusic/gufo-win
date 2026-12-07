#include "src/models/qwen38_flash_next/loop_adapter.hpp"

#include <algorithm>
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

/// Strata's gate-row clamp: reuse the last trained slot instead of reading past
/// it when T exceeds the checkpoint's t_max (or the 7 stored rows).
std::size_t SlotRow(std::uint32_t index, std::uint32_t cap) {
  return index < cap ? index : cap;
}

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

bool ReadUnsigned(const json::Value& object, const std::string& key,
                  std::uint32_t* out) {
  const json::Value* value = object.find(key);
  if (value == nullptr || !value->is_number()) {
    return false;
  }
  const std::size_t number = value->as_size();
  if (number > 0xFFFFFFFFu ||
      static_cast<double>(number) != value->as_double()) {
    return false;
  }
  *out = static_cast<std::uint32_t>(number);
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

  [[nodiscard]] bool Has(const std::string& name) const {
    return tensors_.find(name) != tensors_.end();
  }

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
      // Draft-alignment bridges are unused: gufo drafts from the post-loop
      // hidden state via the MTP sidecar.
      if (seen_.count(name) == 0 && !name.starts_with("dflash_bridges.")) {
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
                std::uint32_t slot_cap, bool per_pass, std::string* error) {
  const auto dims = ExpectedDims(config, spec.name);
  if (!dims) {
    *error = "unknown loop adapter module " + std::string(spec.name);
    return false;
  }
  // Modules the checkpoint never trained are stored absent (slider v3 ships
  // no router/attention LoRAs); a lone lora_b still fails AllConsumed.
  if (!file.Has(prefix + ".lora_a")) {
    return true;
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
      const std::size_t dst =
          static_cast<std::size_t>(p - 1) * LoopAdapter::kLoraRank;
      const std::size_t row = SlotRow(p - 1, slot_cap) * LoopAdapter::kLoraRank;
      const std::size_t rem =
          SlotRow(passes - 1 - p, slot_cap) * LoopAdapter::kLoraRank;
      for (std::uint32_t r = 0; r < LoopAdapter::kLoraRank; ++r) {
        lora.gates[dst + r] = 1.0F + pass_delta[row + r] + rem_delta[rem + r];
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

  // The sidecar JSON pins the semantics this loader implements. It shares the
  // checkpoint's base name; `ckpt_final.json` is kept as a fallback for
  // checkpoints distributed under that name.
  fs::path sidecar_path = file;
  sidecar_path.replace_extension(".json");
  if (!fs::exists(sidecar_path)) {
    sidecar_path = file.parent_path() / "ckpt_final.json";
  }
  const auto sidecar = ParseJsonFile(sidecar_path.string(), error);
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
    // Checkpoint's trained horizon: its scorecard is the default T to use
    // (slider v3 num_passes=3 is its winning arm; T=2 gains ~nothing).
    passes = static_cast<std::uint32_t>(num_passes->as_size());
  }
  if (passes < 1 || passes > kMaxPasses ||
      passes > static_cast<std::uint32_t>(max_passes->as_size())) {
    *error = "loop pass count out of range";
    return std::nullopt;
  }
  // Strata clamps p_idx/rem_idx to [0, min(slots - 1, t_max - 2)], so a pass
  // above the trained count reuses the last slot instead of reading past it.
  // The v3 trainer names the same limit `max_trained_passes`.
  std::uint32_t slot_cap = kSlotRows - 1;
  std::uint32_t trained = 0;
  if (const json::Value* value = loop->find("max_trained_passes");
      value != nullptr && value->is_number()) {
    trained = static_cast<std::uint32_t>(value->as_size());
  } else if (const json::Value* value = loop->find("t_max");
             value != nullptr && value->is_number()) {
    trained = static_cast<std::uint32_t>(value->as_size());
  }
  if (trained >= 2) {
    slot_cap = std::min(slot_cap, trained - 2);
  }
  std::uint32_t core_start = 0;
  std::uint32_t core_end = 0;
  if (!ReadUnsigned(*loop, "core_start", &core_start) ||
      !ReadUnsigned(*loop, "core_end", &core_end) ||
      core_end != core_start + kCoreSteps) {
    *error = "unsupported loop config core range";
    return std::nullopt;
  }
  // The v3 trainer's default is a mixer on every core layer; newer sidecars
  // list only the QSA boundaries (Qwen4: 15, 19, 23, 27).
  std::array<bool, kCoreSteps> has_mixer{};
  if (const json::Value* layers = loop->find("mixer_layers");
      layers != nullptr) {
    if (!layers->is_array()) {
      *error = "unsupported loop config mixer_layers";
      return std::nullopt;
    }
    for (const json::Value& item : layers->items()) {
      if (!item.is_number()) {
        *error = "unsupported loop config mixer_layers";
        return std::nullopt;
      }
      const std::size_t layer = item.as_size();
      if (layer < core_start || layer >= core_end) {
        *error = "loop mixer layer outside the core";
        return std::nullopt;
      }
      has_mixer[layer - core_start] = true;
    }
  } else {
    has_mixer.fill(true);
  }
  // Only the v3 default is implemented: each mixer reads the previous pass's
  // core exit. A layer_tap source would silently compute different math.
  if (const json::Value* source = loop->find("mixer_source");
      source != nullptr &&
      (!source->is_string() || source->str() != "core_exit")) {
    *error = "unsupported loop config mixer_source";
    return std::nullopt;
  }
  // LoopCD is inference-time only and off in the trainer's default forward;
  // accept the field but do not apply it.
  if (const json::Value* omega = loop->find("loop_cd_omega");
      omega != nullptr && (!omega->is_number() || omega->as_double() < 0.0)) {
    *error = "unsupported loop config loop_cd_omega";
    return std::nullopt;
  }
  bool s_hat_rms_match = false;
  if (const json::Value* value = loop->find("s_hat_mode"); value != nullptr) {
    if (!value->is_string() ||
        (value->str() != "rms_match" && value->str() != "mul_ref_rms")) {
      *error = "unsupported loop config s_hat_mode";
      return std::nullopt;
    }
    s_hat_rms_match = value->str() == "rms_match";
  }
  bool delta_rms_match = false;
  if (const json::Value* value = loop->find("delta_rms_match");
      value != nullptr) {
    if (!value->is_bool()) {
      *error = "unsupported loop config delta_rms_match";
      return std::nullopt;
    }
    delta_rms_match = value->as_bool();
  }
  if (!RequireNumber(*loop, "lora_rank", kLoraRank, "loop config", error) ||
      !RequireNumber(*loop, "lora_alpha", 32.0, "loop config", error) ||
      !RequireNumber(*loop, "router_lora_rank", kLoraRank, "loop config",
                     error) ||
      !RequireNumber(*loop, "coda_lora_rank", kLoraRank, "loop config",
                     error) ||
      !RequireNumber(*loop, "coda_lora_layers", kCodaLayers, "loop config",
                     error) ||
      !RequireNumber(*loop, "mixer_rank", 128, "loop config", error) ||
      !RequireNumber(*loop, "entry_rank", 128, "loop config", error) ||
      !RequireBool(*loop, "per_pass_conditioning", true, "loop config",
                   error) ||
      (loop->find("fp32_lora_eval") != nullptr &&
       !RequireBool(*loop, "fp32_lora_eval", false, "loop config", error)) ||
      !RequireString(*loop, "mode", "gated_workspace", "loop config", error)) {
    return std::nullopt;
  }
  // The trunk must carry the prelude, the looped core and the coda range.
  if (config.num_layers < core_end + kCodaLayers) {
    *error = "trunk has no room for the looped core and coda";
    return std::nullopt;
  }

  TensorFile tensors(path, error);
  if (!tensors.Ok()) {
    return std::nullopt;
  }

  LoopAdapter adapter;
  adapter.passes_ = passes;
  adapter.core_start_ = core_start;
  adapter.s_hat_rms_match_ = s_hat_rms_match;
  adapter.delta_rms_match_ = delta_rms_match;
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
    const std::size_t pi = SlotRow(p - 1, slot_cap) * hc_dim;
    const std::size_t ri = SlotRow(passes - 1 - p, slot_cap) * hc_dim;
    for (std::uint32_t i = 0; i < hc_dim; ++i) {
      adapter.entry_gs[dst + i] = std::tanh(
          g_state_base[i] + g_state_pass[pi + i] + g_state_rem[ri + i]);
      const float gm = g_mix_base[i] + g_mix_pass[pi + i] + g_mix_rem[ri + i];
      adapter.entry_gm[dst + i] = delta_rms_match ? std::tanh(gm) : gm;
    }
  }

  // Core steps: mixer + LoRA modules per layer type.
  adapter.mixer_g.resize(per_pass * kCoreSteps * hc_dim);
  adapter.mixer_dk.resize(per_pass * kCoreSteps * hc_dim);
  for (std::uint32_t step = 0; step < kCoreSteps; ++step) {
    const std::string pfx = "core_steps." + std::to_string(step) + ".";
    const std::uint32_t layer = core_start + step;
    Mixer& mixer = adapter.mixers[step];
    if (has_mixer[step]) {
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
        const std::size_t pi = SlotRow(p - 1, slot_cap) * hc_dim;
        const std::size_t ri = SlotRow(passes - 1 - p, slot_cap) * hc_dim;
        for (std::uint32_t i = 0; i < hc_dim; ++i) {
          const float g = gamma[i] + gamma_pass[pi + i] + gamma_rem[ri + i];
          const float dk = kappa[i] + dkappa_pass[pi + i] + dkappa_rem[ri + i];
          adapter.mixer_g[dst + i] = delta_rms_match ? std::tanh(g) : g;
          adapter.mixer_dk[dst + i] = delta_rms_match ? std::tanh(dk) : dk;
        }
      }
    }
    const bool linear = config.IsLinearLayer(layer);
    for (const ModuleSpec& spec : kModules) {
      if ((linear && spec.attention_only) || (!linear && spec.linear_only)) {
        continue;
      }
      if (!LoadModule(config, tensors, pfx + "layer." + std::string(spec.name),
                      spec, adapter.core[step], passes, slot_cap, true,
                      error)) {
        return std::nullopt;
      }
    }
  }

  // Coda LoRAs: static, no per-pass rows. The v3 exporter numbers coda.N for
  // trunk layer core_end + N, so the coda begins where the core ends.
  for (std::uint32_t j = 0; j < kCodaLayers; ++j) {
    const std::string pfx = "coda." + std::to_string(j) + ".";
    const bool linear = config.IsLinearLayer(core_end + j);
    for (const ModuleSpec& spec : kModules) {
      if ((linear && spec.attention_only) || (!linear && spec.linear_only)) {
        continue;
      }
      if (!LoadModule(config, tensors, pfx + std::string(spec.name), spec,
                      adapter.coda[j], 1, slot_cap, false, error)) {
        return std::nullopt;
      }
    }
  }

  // Draft-alignment bridges are skipped by AllConsumed.
  if (!tensors.AllConsumed(error)) {
    return std::nullopt;
  }
  return adapter;
}

}  // namespace gufo::models::qwen38_flash_next