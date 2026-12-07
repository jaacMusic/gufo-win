#include "src/models/qwen38_flash_next/loop4hc.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <unordered_map>
#include <unordered_set>

#include "src/core/json.hpp"

namespace gufo::models::qwen38_flash_next {

namespace fs = std::filesystem;

namespace {

/// The sidecar JSON sits next to the safetensors with the same basename.
std::string SidecarPath(const std::string& safetensors_path) {
  fs::path p(safetensors_path);
  p.replace_extension(".json");
  return p.string();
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

bool ReadNumber(const json::Value& object, const std::string& key,
                double* out) {
  const json::Value* value = object.find(key);
  if (value == nullptr || !value->is_number()) {
    return false;
  }
  *out = value->as_double();
  return true;
}

/// Reads F32 or BF16 tensors out of an open safetensors file, widening
/// BF16 (the truncated upper half of an F32) to F32.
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
      if (dtype == nullptr || !dtype->is_string() ||
          (dtype->str() != "F32" && dtype->str() != "BF16") ||
          offsets == nullptr || !offsets->is_array() || offsets->size() != 2 ||
          !offsets->items()[0].is_number() ||
          !offsets->items()[1].is_number()) {
        *error = "unsupported safetensors tensor " + name;
        return;
      }
      tensors_[name] = {dtype->str() == "F32" ? 4U : 2U,
                        offsets->items()[0].as_size(),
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
    const Entry& e = it->second;
    const std::uint64_t begin = data_base_ + e.begin;
    const std::uint64_t bytes = e.end - e.begin;
    if (e.end <= e.begin || bytes != count * e.width) {
      *error = "unexpected shape of safetensors tensor " + name;
      return {};
    }
    std::vector<float> values(count);
    in_.clear();
    in_.seekg(static_cast<std::streamoff>(begin));
    if (e.width == 4) {
      if (!in_.read(reinterpret_cast<char*>(values.data()),
                    static_cast<std::streamsize>(bytes))) {
        *error = "cannot read safetensors tensor " + name;
        return {};
      }
    } else {
      std::vector<std::uint16_t> raw(count);
      if (!in_.read(reinterpret_cast<char*>(raw.data()),
                    static_cast<std::streamsize>(bytes))) {
        *error = "cannot read safetensors tensor " + name;
        return {};
      }
      for (std::size_t i = 0; i < count; ++i) {
        values[i] = WidenBF16(raw[i]);
      }
    }
    return values;
  }

  /// Fails when the file carries tensors this loader never consumed.
  [[nodiscard]] bool AllConsumed(std::string* error) const {
    for (const auto& [name, entry] : tensors_) {
      (void)entry;
      if (seen_.count(name) == 0) {
        *error = "unknown loop4 tensor " + name;
        return false;
      }
    }
    return true;
  }

private:
  struct Entry {
    std::uint32_t width;
    std::uint64_t begin;
    std::uint64_t end;
  };

  static float WidenBF16(std::uint16_t v) {
    std::uint32_t bits = static_cast<std::uint32_t>(v) << 16;
    float out;
    std::memcpy(&out, &bits, 4);
    return out;
  }

  std::ifstream in_;
  json::Value header_;
  std::unordered_map<std::string, Entry> tensors_;
  std::unordered_set<std::string> seen_;
  std::uint64_t data_base_{0};
  bool ok_{false};
};

/// Folds the pass/rem conditioning rows for pass `p` of `passes`:
/// q_horizon, slot_bias (row 0 = `self_bias`, rows 1..K-1 from `slots`,
/// clamped like the reference loader) and the tanh gates.
struct Folded {
  std::vector<float> q_horizon;
  std::vector<float> slot_bias;
  std::vector<float> gate1;
  std::vector<float> gate2;
};

Folded FoldPass(
    const std::vector<float>& q_pass, const std::vector<float>& q_rem,
    const std::vector<float>& self_bias, const std::vector<float>& slots,
    std::uint32_t max_ep, const std::vector<float>& g1_base,
    const std::vector<float>& g1_pass, const std::vector<float>& g1_rem,
    const std::vector<float>& g2_base, const std::vector<float>& g2_pass,
    const std::vector<float>& g2_rem, std::uint32_t p, std::uint32_t passes,
    std::uint32_t row, std::uint32_t width) {
  Folded f;
  const std::uint32_t pi = std::min(p - 1, max_ep - 1);
  const std::uint32_t ri = std::min(passes - 1 - p, max_ep - 1);
  const std::uint32_t candidates = p + 1;
  f.q_horizon.resize(row * Loop4Hc::kQueryDim);
  for (std::uint32_t i = 0; i < row * Loop4Hc::kQueryDim; ++i) {
    f.q_horizon[i] = q_pass[std::size_t{pi} * row * Loop4Hc::kQueryDim + i] +
                     q_rem[std::size_t{ri} * row * Loop4Hc::kQueryDim + i];
  }
  f.slot_bias.assign(Loop4Hc::kMaxSlots * row, 0.0F);
  for (std::uint32_t s = 0; s < row; ++s) {
    f.slot_bias[s] = self_bias[s];
  }
  for (std::uint32_t k = 1; k < candidates; ++k) {
    const std::uint32_t src = std::min(k - 1, max_ep - 1);
    for (std::uint32_t s = 0; s < row; ++s) {
      f.slot_bias[std::size_t{k} * row + s] = slots[std::size_t{src} * row + s];
    }
  }
  f.gate1.resize(row * width);
  f.gate2.resize(row * width);
  const std::size_t plane = std::size_t{row} * width;
  for (std::size_t i = 0; i < plane; ++i) {
    f.gate1[i] = std::tanh(g1_base[i] + g1_pass[std::size_t{pi} * plane + i] +
                           g1_rem[std::size_t{ri} * plane + i]);
    f.gate2[i] = std::tanh(g2_base[i] + g2_pass[std::size_t{pi} * plane + i] +
                           g2_rem[std::size_t{ri} * plane + i]);
  }
  return f;
}

/// Loads one bridge. The entry reads workspace_entry.* and two norms;
/// mixers read cross_pass_mixers.<layer>.* and one norm.
bool LoadBridge(TensorFile& file, const std::string& prefix, bool entry,
                std::uint32_t hc, std::uint32_t hidden, std::uint32_t hc_dim,
                std::uint32_t max_ep, std::uint32_t passes,
                Loop4Hc::Bridge* out, std::string* error) {
  const std::size_t q = Loop4Hc::kQueryDim;
  const std::size_t rank = Loop4Hc::kRank;
  const std::size_t cols = entry ? 2 * std::size_t{hc_dim} : hc_dim;
  const std::string gate1 = entry ? "g_open" : "g_state";
  const std::string gate2 = entry ? "g_mix" : "gamma";
  const std::string self_bias =
      entry ? "workspace_entry.anchor_logit_bias" : prefix + ".self_logit_bias";
  const std::string norm2 = entry ? "workspace_entry.norm_a.weight" : "";
  out->q_proj = file.Read(prefix + ".q_proj", hc * hidden * q, error);
  out->k_proj = file.Read(prefix + ".k_proj", hc * hidden * q, error);
  const std::vector<float> q_pass =
      file.Read(prefix + ".q_pass_emb", max_ep * hc * q, error);
  const std::vector<float> q_rem =
      file.Read(prefix + ".q_rem_emb", max_ep * hc * q, error);
  const std::vector<float> bias = file.Read(self_bias, hc, error);
  const std::vector<float> slots =
      file.Read(prefix + ".slot_bias", max_ep * hc, error);
  out->norm = file.Read(
      entry ? "workspace_entry.norm_s.weight" : prefix + ".norm.weight",
      hc * hidden, error);
  for (float& v : out->norm) {
    v += 1.0F;
  }
  if (entry) {
    out->norm2 = file.Read(norm2, hc * hidden, error);
    for (float& v : out->norm2) {
      v += 1.0F;
    }
  }
  out->a = file.Read(entry ? "workspace_entry.entry_a" : prefix + ".mix_a",
                     rank * cols, error);
  out->b = file.Read(entry ? "workspace_entry.entry_b" : prefix + ".mix_b",
                     hc_dim * rank, error);
  const std::vector<float> g1_base =
      file.Read(prefix + "." + gate1 + "_base", hc * hidden, error);
  const std::vector<float> g1_pass =
      file.Read(prefix + "." + gate1 + "_pass", max_ep * hc * hidden, error);
  const std::vector<float> g1_rem =
      file.Read(prefix + "." + gate1 + "_rem", max_ep * hc * hidden, error);
  const std::vector<float> g2_base =
      file.Read(prefix + "." + gate2 + "_base", hc * hidden, error);
  const std::vector<float> g2_pass =
      file.Read(prefix + "." + gate2 + "_pass", max_ep * hc * hidden, error);
  const std::vector<float> g2_rem =
      file.Read(prefix + "." + gate2 + "_rem", max_ep * hc * hidden, error);
  if (!error->empty()) {
    return false;
  }
  for (std::uint32_t p = 1; p < passes; ++p) {
    const Folded f =
        FoldPass(q_pass, q_rem, bias, slots, max_ep, g1_base, g1_pass, g1_rem,
                 g2_base, g2_pass, g2_rem, p, passes, hc, hidden);
    out->q_horizon.insert(out->q_horizon.end(), f.q_horizon.begin(),
                          f.q_horizon.end());
    out->slot_bias.insert(out->slot_bias.end(), f.slot_bias.begin(),
                          f.slot_bias.end());
    out->gate1.insert(out->gate1.end(), f.gate1.begin(), f.gate1.end());
    out->gate2.insert(out->gate2.end(), f.gate2.begin(), f.gate2.end());
  }
  return true;
}

}  // namespace

bool Loop4Hc::IsSidecar(const std::string& safetensors_path) {
  std::string error;
  const auto sidecar = ParseJsonFile(SidecarPath(safetensors_path), &error);
  if (!sidecar) {
    return false;
  }
  const json::Value* version = sidecar->find("version");
  return version != nullptr && version->is_string() &&
         version->str().starts_with("loop4-hc");
}

std::optional<Loop4Hc> Loop4Hc::Load(const Config& config,
                                     const std::string& safetensors_path,
                                     std::uint32_t passes, bool prompt_split,
                                     std::string* error) {
  const auto sidecar = ParseJsonFile(SidecarPath(safetensors_path), error);
  if (!sidecar) {
    return std::nullopt;
  }
  const json::Value* version = sidecar->find("version");
  if (version == nullptr || !version->is_string() ||
      !version->str().starts_with("loop4-hc")) {
    *error = "not a loop4-hc sidecar: " + SidecarPath(safetensors_path);
    return std::nullopt;
  }

  std::uint32_t num_layers = 0, hidden = 0, hc = 0, experts = 0;
  std::uint32_t core_start = 0, core_end = 0, coda_layers = 0;
  std::uint32_t entry_rank = 0, mixer_rank = 0, query_dim = 0;
  std::uint32_t max_trained = 0, lora_rank = 0, coda_rank = 0, router_rank = 0;
  double lora_alpha = 0.0, router_alpha = 0.0, anchor_init = 0.0, rms_eps = 0.0;
  bool per_pass = false;
  if (!ReadUnsigned(*sidecar, "num_hidden_layers", &num_layers) ||
      !ReadUnsigned(*sidecar, "hidden_size", &hidden) ||
      !ReadUnsigned(*sidecar, "hc_count", &hc) ||
      !ReadUnsigned(*sidecar, "num_experts", &experts) ||
      !ReadUnsigned(*sidecar, "core_start", &core_start) ||
      !ReadUnsigned(*sidecar, "core_end", &core_end) ||
      !ReadUnsigned(*sidecar, "coda_lora_layers", &coda_layers) ||
      !ReadUnsigned(*sidecar, "entry_rank", &entry_rank) ||
      !ReadUnsigned(*sidecar, "mixer_rank", &mixer_rank) ||
      !ReadUnsigned(*sidecar, "query_dim", &query_dim) ||
      !ReadUnsigned(*sidecar, "max_trained_passes", &max_trained) ||
      !ReadUnsigned(*sidecar, "lora_rank", &lora_rank) ||
      !ReadUnsigned(*sidecar, "coda_lora_rank", &coda_rank) ||
      !ReadUnsigned(*sidecar, "router_lora_rank", &router_rank) ||
      !ReadNumber(*sidecar, "lora_alpha", &lora_alpha) ||
      !ReadNumber(*sidecar, "router_lora_alpha", &router_alpha) ||
      !ReadNumber(*sidecar, "anchor_logit_init", &anchor_init) ||
      !ReadNumber(*sidecar, "rms_eps", &rms_eps) ||
      sidecar->find("per_pass_conditioning") == nullptr ||
      !sidecar->find("per_pass_conditioning")->is_bool() ||
      !(per_pass = sidecar->find("per_pass_conditioning")->as_bool())) {
    *error = "unsupported loop4 sidecar fields";
    return std::nullopt;
  }
  (void)lora_alpha;
  (void)router_alpha;
  (void)anchor_init;

  if (num_layers != config.num_layers || hidden != config.hidden_size ||
      hc != config.hc_count || experts != config.num_experts) {
    *error = "loop4 sidecar does not match the trunk config";
    return std::nullopt;
  }
  if (entry_rank != kRank || mixer_rank != kRank || query_dim != kQueryDim) {
    *error = "unsupported loop4 bridge rank";
    return std::nullopt;
  }
  if (lora_rank != 0 || coda_rank != 0 || router_rank != 0) {
    *error = "loop4 v3.0 requires zero LoRA";
    return std::nullopt;
  }
  if (core_start == 0 || core_end != core_start + kCoreSteps ||
      core_end > num_layers || coda_layers != kCoreSteps / 2) {
    *error = "unsupported loop4 core range";
    return std::nullopt;
  }
  if (std::fabs(rms_eps - config.rms_eps) > 1e-9) {
    *error = "loop4 rms_eps does not match the trunk config";
    return std::nullopt;
  }
  if (max_trained < 2 || max_trained > kMaxSlots) {
    *error = "unsupported loop4 max_trained_passes";
    return std::nullopt;
  }

  const json::Value* mixers = sidecar->find("mixer_layers");
  if (mixers == nullptr || !mixers->is_array() || mixers->size() != kMixers) {
    *error = "unsupported loop4 mixer_layers";
    return std::nullopt;
  }
  std::array<std::uint32_t, kMixers> layers{};
  for (std::uint32_t i = 0; i < kMixers; ++i) {
    const json::Value& v = mixers->items()[i];
    if (!v.is_number()) {
      *error = "unsupported loop4 mixer_layers";
      return std::nullopt;
    }
    layers[i] = static_cast<std::uint32_t>(v.as_size());
  }
  for (std::uint32_t i = 0; i < kMixers; ++i) {
    const std::uint32_t l = layers[i];
    // The 3 GDN + 1 QSA block structure puts every mixer on a QSA layer.
    if (l < core_start || l >= core_end || config.IsLinearLayer(l) ||
        (i > 0 && layers[i] <= layers[i - 1])) {
      *error = "unsupported loop4 mixer_layers";
      return std::nullopt;
    }
  }

  if (passes == 0) {
    passes = kDefaultPasses;
  }
  if (passes < 1 || passes > max_trained) {
    *error = "loop4 passes outside 1..max_trained_passes";
    return std::nullopt;
  }

  TensorFile file(safetensors_path, error);
  if (!file.Ok()) {
    return std::nullopt;
  }
  const std::uint32_t hc_dim = config.HcDim();
  Loop4Hc out;
  out.passes_ = passes;
  out.core_start_ = core_start;
  out.prompt_split_ = prompt_split && passes > 1;
  for (std::uint32_t i = 0; i < kMixers; ++i) {
    out.mixer_steps_[i] = layers[i] - core_start;
  }
  if (!LoadBridge(file, "workspace_entry", true, hc, hidden, hc_dim,
                  max_trained - 1, passes, &out.entry, error)) {
    return std::nullopt;
  }
  for (std::uint32_t i = 0; i < kMixers; ++i) {
    if (!LoadBridge(file, "cross_pass_mixers." + std::to_string(layers[i]),
                    false, hc, hidden, hc_dim, max_trained - 1, passes,
                    &out.mixers[i], error)) {
      return std::nullopt;
    }
  }
  if (!file.AllConsumed(error)) {
    return std::nullopt;
  }
  return out;
}

}  // namespace gufo::models::qwen38_flash_next