#include "src/models/qwen38_flash_next/loop4hc.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace qfn = gufo::models::qwen38_flash_next;
namespace fs = std::filesystem;

namespace {

// Miniature trunk constants: the loader only derives dimensions from the
// Config, so a tiny model exercises the same load and fold paths.
qfn::Config MiniConfig() {
  qfn::Config c;
  c.num_layers = 40;
  c.hidden_size = 8;
  c.hc_count = 2;
  c.rms_eps = 1e-6F;
  c.full_attention_interval = 4;
  c.num_heads = 1;
  c.num_kv_heads = 1;
  c.head_dim = 4;
  c.ssm_conv_kernel = 4;
  c.ssm_head_dim = 2;
  c.ssm_num_k_heads = 1;
  c.ssm_num_v_heads = 1;
  c.num_experts = 4;
  c.num_experts_used = 2;
  c.expert_ff = 4;
  c.shared_expert_ff = 4;
  return c;
}

// Deterministic per-tensor payload: value depends on name and index.
float Value(const std::string& name, std::size_t i) {
  std::uint32_t x = static_cast<std::uint32_t>(std::hash<std::string>{}(name) ^
                                               (i * 0x9E3779B9u));
  x ^= x >> 15;
  x *= 0x85EBCA6Bu;
  x ^= x >> 13;
  return static_cast<float>(x % 2001u) / 1000.0F - 1.0F;
}

std::uint16_t TruncateBF16(float v) {
  std::uint32_t bits;
  std::memcpy(&bits, &v, 4);
  return static_cast<std::uint16_t>(bits >> 16);
}

float WidenBF16(std::uint16_t raw) {
  const std::uint32_t bits = static_cast<std::uint32_t>(raw) << 16;
  float out;
  std::memcpy(&out, &bits, 4);
  return out;
}

struct Tensor {
  std::string name;
  std::size_t count;
  std::string dtype = "F32";
};

/// The full tensor set of a synthetic Loop4-HC v3.0 sidecar checkpoint.
std::vector<Tensor> TensorSet(const qfn::Config& c) {
  const std::size_t hidden = c.hidden_size;
  const std::size_t hc = c.hc_count;
  const std::size_t d = c.HcDim();
  const std::size_t rank = qfn::Loop4Hc::kRank;
  const std::size_t q = qfn::Loop4Hc::kQueryDim;
  const std::size_t max_ep = 3;  // max_trained_passes - 1
  std::vector<Tensor> tensors;
  const auto add = [&](const std::string& name, std::size_t count) {
    tensors.push_back({name, count});
  };

  const std::vector<std::uint32_t> layers{15, 19, 23, 27};
  for (std::size_t i = 0; i <= layers.size(); ++i) {
    const bool entry = i == layers.size();
    const std::string pfx =
        entry ? "workspace_entry"
              : "cross_pass_mixers." + std::to_string(layers[i]);
    const std::string self_bias =
        entry ? pfx + ".anchor_logit_bias" : pfx + ".self_logit_bias";
    const std::string norm =
        entry ? "workspace_entry.norm_s.weight" : pfx + ".norm.weight";
    const std::string a_name =
        entry ? "workspace_entry.entry_a" : pfx + ".mix_a";
    const std::string b_name =
        entry ? "workspace_entry.entry_b" : pfx + ".mix_b";
    const std::string g1 = entry ? "g_open" : "g_state";
    const std::string g2 = entry ? "g_mix" : "gamma";

    add(pfx + ".q_proj", hc * hidden * q);
    add(pfx + ".k_proj", hc * hidden * q);
    add(pfx + ".q_pass_emb", max_ep * hc * q);
    add(pfx + ".q_rem_emb", max_ep * hc * q);
    add(self_bias, hc);
    add(pfx + ".slot_bias", max_ep * hc);
    add(norm, hc * hidden);
    if (entry) {
      add("workspace_entry.norm_a.weight", hc * hidden);
    }
    add(a_name, rank * (entry ? 2 * d : d));
    add(b_name, d * rank);
    add(pfx + "." + g1 + "_base", hc * hidden);
    add(pfx + "." + g1 + "_pass", max_ep * hc * hidden);
    add(pfx + "." + g1 + "_rem", max_ep * hc * hidden);
    add(pfx + "." + g2 + "_base", hc * hidden);
    add(pfx + "." + g2 + "_pass", max_ep * hc * hidden);
    add(pfx + "." + g2 + "_rem", max_ep * hc * hidden);
  }
  return tensors;
}

std::string SidecarJson(const char* from = nullptr, const char* to = nullptr) {
  const std::string body = R"({
  "version": "loop4-hc-v3.0-zero-lora",
  "num_hidden_layers": 40,
  "hidden_size": 8,
  "hc_count": 2,
  "num_experts": 4,
  "core_start": 12,
  "core_end": 28,
  "coda_lora_layers": 8,
  "entry_rank": 128,
  "mixer_rank": 128,
  "query_dim": 64,
  "max_trained_passes": 4,
  "lora_rank": 0,
  "lora_alpha": 32.0,
  "coda_lora_rank": 0,
  "router_lora_rank": 0,
  "router_lora_alpha": 16.0,
  "anchor_logit_init": -1.1,
  "rms_eps": 1e-06,
  "per_pass_conditioning": true,
  "mixer_layers": [15, 19, 23, 27]
})";
  if (from == nullptr || to == nullptr) {
    return body;
  }
  const std::size_t cut = body.find(from);
  if (cut == std::string::npos) {
    throw std::runtime_error("override target not in sidecar");
  }
  std::string out = body;
  out.replace(cut, std::string(from).size(), to);
  return out;
}

/// Writes `tensors` as one safetensors file and a same-basename sidecar JSON.
fs::path WriteCheckpoint(const fs::path& dir,
                         const std::vector<Tensor>& tensors,
                         const std::string& sidecar,
                         const std::string& dtype = "F32") {
  fs::create_directories(dir);
  std::string header = "{";
  std::uint64_t offset = 0;
  std::vector<std::vector<char>> payloads;
  for (const Tensor& t : tensors) {
    const std::size_t width = dtype == "BF16" ? 2 : 4;
    std::vector<char> bytes(t.count * width);
    for (std::size_t i = 0; i < t.count; ++i) {
      const float value = Value(t.name, i);
      if (dtype == "BF16") {
        const std::uint16_t raw = TruncateBF16(value);
        std::memcpy(bytes.data() + i * 2, &raw, 2);
      } else {
        std::memcpy(bytes.data() + i * 4, &value, 4);
      }
    }
    payloads.push_back(std::move(bytes));
    header += "\"" + t.name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[" +
              std::to_string(t.count) + "],\"data_offsets\":[" +
              std::to_string(offset) + "," +
              std::to_string(offset + t.count * width) + "]},";
    offset += t.count * width;
  }
  header += "\"__metadata__\":{}}";
  while ((8 + header.size()) % 8 != 0) {
    header += ' ';
  }
  const fs::path file = dir / "loop4.safetensors";
  {
    std::ofstream out(file, std::ios::binary);
    const std::uint64_t length = header.size();
    out.write(reinterpret_cast<const char*>(&length), 8);
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    for (const auto& payload : payloads) {
      out.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    }
  }
  {
    std::ofstream out(dir / "loop4.json", std::ios::binary);
    out << sidecar;
  }
  return file;
}

void Require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

float Near(float a, float b) {
  return std::fabs(a - b);
}

void CheckLoadAndFold() {
  const qfn::Config c = MiniConfig();
  const auto tensors = TensorSet(c);
  const fs::path dir = fs::temp_directory_path() / "gufo_loop4hc_test";
  const auto file = WriteCheckpoint(dir, tensors, SidecarJson());

  Require(qfn::Loop4Hc::IsSidecar(file.string()), "IsSidecar false");
  {
    // The old v3 sidecar must not be mistaken for a loop4-hc one.
    const auto old =
        WriteCheckpoint(dir / "old", tensors,
                        SidecarJson("\"version\": \"loop4-hc-v3.0-zero-lora\"",
                                    "\"version\": 3"));
    Require(!qfn::Loop4Hc::IsSidecar(old.string()),
            "IsSidecar accepted a numeric version");
  }

  std::string error;
  const auto by_default =
      qfn::Loop4Hc::Load(c, file.string(), 0, false, &error);
  Require(by_default.has_value(), error.c_str());
  Require(by_default->Passes() == qfn::Loop4Hc::kDefaultPasses,
          "default pass count not kDefaultPasses");
  Require(by_default->Active(), "default passes reported inactive");
  Require(!by_default->PromptSplit(), "prompt split leaked in");
  Require(by_default->CoreStart() == 12 && by_default->CoreEnd() == 28,
          "core range wrong");
  const std::array<std::uint32_t, qfn::Loop4Hc::kMixers> expect_steps{3, 7, 11,
                                                                      15};
  Require(by_default->MixerSteps() == expect_steps, "mixer steps wrong");

  const std::size_t hidden = c.hidden_size;
  const std::size_t hc = c.hc_count;
  const std::size_t passes = 3;
  Require(by_default->entry.gate1.size() == (passes - 1) * hc * hidden,
          "entry gate1 size");
  Require(by_default->entry.slot_bias.size() ==
              (passes - 1) * qfn::Loop4Hc::kMaxSlots * hc,
          "entry slot_bias size");
  Require(by_default->mixers[0].gate2.size() == (passes - 1) * hc * hidden,
          "mixer gate2 size");
  Require(by_default->mixers[0].norm2.empty(), "mixer norm2 not empty");
  Require(!by_default->entry.norm2.empty(), "entry norm2 empty");

  // Norms store (1 + w).
  Require(Near(by_default->entry.norm[0],
               Value("workspace_entry.norm_s.weight", 0) + 1.0F) < 1e-6F,
          "entry norm not 1+w");
  Require(Near(by_default->entry.norm2[0],
               Value("workspace_entry.norm_a.weight", 0) + 1.0F) < 1e-6F,
          "entry norm_a not 1+w");
  Require(Near(by_default->mixers[2].norm[0],
               Value("cross_pass_mixers.23.norm.weight", 0) + 1.0F) < 1e-6F,
          "mixer norm not 1+w");

  // Fold checks per pass: pi = min(p-1, 2), ri = min(passes-1-p, 2).
  for (std::uint32_t p = 1; p < passes; ++p) {
    const std::uint32_t pi = std::min(p - 1, 3u - 1);
    const std::uint32_t ri = std::min<std::uint32_t>(passes - 1 - p, 3u - 1);
    for (std::size_t i :
         {std::size_t{0}, std::size_t{5}, std::size_t{hc * hidden - 1}}) {
      const float g1 =
          std::tanh(Value("workspace_entry.g_open_base", i) +
                    Value("workspace_entry.g_open_pass", pi * hc * hidden + i) +
                    Value("workspace_entry.g_open_rem", ri * hc * hidden + i));
      Require(
          Near(by_default->entry.gate1[(p - 1) * hc * hidden + i], g1) < 1e-6F,
          "entry gate1 fold mismatch");
      const float q = Value("workspace_entry.q_pass_emb",
                            pi * hc * qfn::Loop4Hc::kQueryDim + i) +
                      Value("workspace_entry.q_rem_emb",
                            ri * hc * qfn::Loop4Hc::kQueryDim + i);
      Require(Near(by_default->entry
                       .q_horizon[(p - 1) * hc * qfn::Loop4Hc::kQueryDim + i],
                   q) < 1e-6F,
              "entry q_horizon fold mismatch");
    }
    // slot_bias: row 0 self, rows 1..p from slots 0..p-1, rest zero.
    for (std::size_t k = 0; k < qfn::Loop4Hc::kMaxSlots; ++k) {
      const float expect =
          k == 0   ? Value("workspace_entry.anchor_logit_bias", 0)
          : k <= p ? Value("workspace_entry.slot_bias", (k - 1) * hc + 0)
                   : 0.0F;
      Require(Near(by_default->entry
                       .slot_bias[(p - 1) * qfn::Loop4Hc::kMaxSlots * hc +
                                  k * hc + 0],
                   expect) < 1e-6F,
              "entry slot_bias fold mismatch");
    }
  }

  // Mixer fold of layer 19 (step 7) at pass 2.
  for (std::size_t i : {std::size_t{0}, std::size_t{hc * hidden - 1}}) {
    const std::uint32_t pi = 1, ri = 0;
    const float g = std::tanh(
        Value("cross_pass_mixers.19.g_state_base", i) +
        Value("cross_pass_mixers.19.g_state_pass", pi * hc * hidden + i) +
        Value("cross_pass_mixers.19.g_state_rem", ri * hc * hidden + i));
    Require(Near(by_default->mixers[1].gate1[1 * hc * hidden + i], g) < 1e-6F,
            "mixer gate1 fold mismatch");
  }

  // Single pass: stock forward, split coerced off.
  const auto single = qfn::Loop4Hc::Load(c, file.string(), 1, true, &error);
  Require(single.has_value(), error.c_str());
  Require(!single->Active(), "T=1 reported active");
  Require(!single->PromptSplit(), "T=1 kept prompt split");
  Require(single->entry.gate1.empty(), "T=1 folded gates not empty");

  const auto split = qfn::Loop4Hc::Load(c, file.string(), 3, true, &error);
  Require(split.has_value(), error.c_str());
  Require(split->PromptSplit(), "prompt split not applied");
}

void CheckBF16() {
  const qfn::Config c = MiniConfig();
  const auto tensors = TensorSet(c);
  const fs::path dir = fs::temp_directory_path() / "gufo_loop4hc_test" / "bf16";
  const auto file = WriteCheckpoint(dir, tensors, SidecarJson(), "BF16");

  std::string error;
  const auto adapter = qfn::Loop4Hc::Load(c, file.string(), 2, false, &error);
  Require(adapter.has_value(), error.c_str());
  // BF16 tensors widen exactly; the fold is computed over widened
  // values, so spot-check one norm and one gate entry.
  const float norm_w =
      WidenBF16(TruncateBF16(Value("workspace_entry.norm_s.weight", 0)));
  Require(Near(adapter->entry.norm[0], norm_w + 1.0F) < 1e-6F,
          "BF16 norm widening mismatch");
  const float gate_w = std::tanh(
      WidenBF16(TruncateBF16(Value("workspace_entry.g_mix_base", 0))) +
      WidenBF16(TruncateBF16(Value("workspace_entry.g_mix_pass", 0))) +
      WidenBF16(TruncateBF16(Value("workspace_entry.g_mix_rem", 0))));
  Require(Near(adapter->entry.gate2[0], gate_w) < 1e-6F,
          "BF16 gate fold mismatch");
}

void CheckRejections() {
  const qfn::Config c = MiniConfig();
  const auto tensors = TensorSet(c);
  const fs::path dir =
      fs::temp_directory_path() / "gufo_loop4hc_test" / "reject";
  const auto file = WriteCheckpoint(dir, tensors, SidecarJson());
  std::string error;

  // passes beyond max_trained_passes.
  Require(!qfn::Loop4Hc::Load(c, file.string(), 5, false, &error).has_value() &&
              !error.empty(),
          "passes 5 accepted");
  // Non-zero LoRA ranks are not this checkpoint.
  {
    const auto bad_rank =
        WriteCheckpoint(dir / "rank", tensors,
                        SidecarJson("\"lora_rank\": 0", "\"lora_rank\": 15"));
    Require(
        !qfn::Loop4Hc::Load(c, bad_rank.string(), 3, false, &error).has_value(),
        "LoRA rank accepted");
  }
  // Mixer on a GDN layer.
  {
    const auto bad_mixer =
        WriteCheckpoint(dir / "mixer", tensors,
                        SidecarJson("\"mixer_layers\": [15, 19, 23, 27]",
                                    "\"mixer_layers\": [15, 18, 23, 27]"));
    Require(!qfn::Loop4Hc::Load(c, bad_mixer.string(), 3, false, &error)
                 .has_value(),
            "GDN mixer layer accepted");
  }
  // Missing tensor: rewrite without it.
  {
    std::vector<Tensor> kept;
    for (const auto& t : tensors) {
      if (t.name != "workspace_entry.norm_a.weight") {
        kept.push_back(t);
      }
    }
    const auto bad = WriteCheckpoint(dir / "missing", kept, SidecarJson());
    Require(!qfn::Loop4Hc::Load(c, bad.string(), 3, false, &error).has_value(),
            "missing tensor accepted");
  }
  // Extra tensor the loader never reads.
  {
    auto extra = tensors;
    extra.push_back({"extra.tensor", 4});
    const auto bad = WriteCheckpoint(dir / "extra", extra, SidecarJson());
    Require(!qfn::Loop4Hc::Load(c, bad.string(), 3, false, &error).has_value(),
            "extra tensor accepted");
  }
}

}  // namespace

int main() {
  try {
    CheckLoadAndFold();
    CheckBF16();
    CheckRejections();
  } catch (const std::exception& e) {
    std::cerr << "loop4hc_test: " << e.what() << "\n";
    return 1;
  }
  std::cout << "loop4hc_test: ok\n";
  return 0;
}
