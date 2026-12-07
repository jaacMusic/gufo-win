#include "src/models/qwen38_flash_next/loop_adapter.hpp"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace qfn = gufo::models::qwen38_flash_next;
namespace fs = std::filesystem;

namespace {

// Miniature trunk constants: the adapter only derives dimensions from the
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

/// Module input/output widths, mirroring the loader's expectations.
std::pair<std::uint32_t, std::uint32_t> ModuleDims(const qfn::Config& c,
                                                   const std::string& name) {
  const std::uint32_t hidden = c.hidden_size;
  const std::uint32_t value = c.SsmValueDim();
  if (name == "linear_attn.in_proj_qkv")
    return {hidden, 2 * c.SsmKeyDim() + value};
  if (name == "linear_attn.in_proj_z")
    return {hidden, value};
  if (name == "linear_attn.in_proj_a" || name == "linear_attn.in_proj_b")
    return {hidden, c.ssm_num_v_heads};
  if (name == "linear_attn.out_proj")
    return {value, hidden};
  if (name == "self_attn.q_proj")
    return {hidden, 2 * c.AttentionQDim()};
  if (name == "self_attn.k_proj" || name == "self_attn.v_proj")
    return {hidden, c.AttentionKvDim()};
  if (name == "self_attn.o_proj")
    return {c.AttentionQDim(), hidden};
  if (name == "mlp.gate")
    return {hidden, c.num_experts};
  if (name == "mlp.shared_expert.gate_proj" ||
      name == "mlp.shared_expert.up_proj")
    return {hidden, c.shared_expert_ff};
  if (name == "mlp.shared_expert.down_proj")
    return {c.shared_expert_ff, hidden};
  throw std::runtime_error("unknown module " + name);
}

struct Tensor {
  std::string name;
  std::size_t count;
};

/// The full tensor set of a synthetic checkpoint.
std::vector<Tensor> TensorSet(const qfn::Config& c,
                              std::uint32_t core_start = 16) {
  const std::size_t d = c.HcDim();
  const std::size_t rank = qfn::LoopAdapter::kLoraRank;
  const std::size_t slots = 7;
  std::vector<Tensor> tensors;
  const auto add = [&](const std::string& name, std::size_t count) {
    tensors.push_back({name, count});
  };
  add("workspace_entry.norm_s.weight", d);
  add("workspace_entry.norm_a.weight", d);
  add("workspace_entry.entry_a", 2 * d * 128);
  add("workspace_entry.entry_b", d * 128);
  add("workspace_entry.g_state_base", d);
  add("workspace_entry.g_mix_base", d);
  add("workspace_entry.g_state_pass", slots * d);
  add("workspace_entry.g_state_rem", slots * d);
  add("workspace_entry.g_mix_pass", slots * d);
  add("workspace_entry.g_mix_rem", slots * d);
  const std::string modules[] = {"linear_attn.in_proj_qkv",
                                 "linear_attn.in_proj_z",
                                 "linear_attn.in_proj_a",
                                 "linear_attn.in_proj_b",
                                 "linear_attn.out_proj",
                                 "self_attn.q_proj",
                                 "self_attn.k_proj",
                                 "self_attn.v_proj",
                                 "self_attn.o_proj",
                                 "mlp.gate",
                                 "mlp.shared_expert.gate_proj",
                                 "mlp.shared_expert.up_proj",
                                 "mlp.shared_expert.down_proj"};
  for (std::uint32_t step = 0; step < qfn::LoopAdapter::kCoreSteps; ++step) {
    const std::string pfx = "core_steps." + std::to_string(step) + ".";
    add(pfx + "mixer.norm.weight", d);
    add(pfx + "mixer.mix_a", d * 128);
    add(pfx + "mixer.mix_b", d * 128);
    add(pfx + "mixer.gamma", d);
    add(pfx + "mixer.delta_kappa", d);
    add(pfx + "mixer.gamma_pass", slots * d);
    add(pfx + "mixer.gamma_rem", slots * d);
    add(pfx + "mixer.dkappa_pass", slots * d);
    add(pfx + "mixer.dkappa_rem", slots * d);
    const bool linear = c.IsLinearLayer(core_start + step);
    for (const std::string& module : modules) {
      const auto dims = ModuleDims(c, module);
      const bool attention_side = module.rfind("self_attn.", 0) == 0;
      const bool linear_side = module.rfind("linear_attn.", 0) == 0;
      if ((linear && attention_side) || (!linear && linear_side)) {
        continue;
      }
      const std::string lpfx = pfx + "layer." + module + ".";
      add(lpfx + "lora_a", rank * dims.first);
      add(lpfx + "lora_b", static_cast<std::size_t>(dims.second) * rank);
      add(lpfx + "pass_delta", slots * rank);
      add(lpfx + "rem_delta", slots * rank);
    }
  }
  for (std::uint32_t j = 0; j < qfn::LoopAdapter::kCodaLayers; ++j) {
    const std::string pfx = "coda." + std::to_string(j) + ".";
    const bool linear =
        c.IsLinearLayer(core_start + qfn::LoopAdapter::kCoreSteps + j);
    for (const std::string& module : modules) {
      const auto dims = ModuleDims(c, module);
      const bool attention_side = module.rfind("self_attn.", 0) == 0;
      const bool linear_side = module.rfind("linear_attn.", 0) == 0;
      if ((linear && attention_side) || (!linear && linear_side)) {
        continue;
      }
      const std::string lpfx = pfx + module + ".";
      add(lpfx + "lora_a", rank * dims.first);
      add(lpfx + "lora_b", static_cast<std::size_t>(dims.second) * rank);
    }
  }
  return tensors;
}

std::string SidecarJson(const char* from = nullptr, const char* to = nullptr) {
  const std::string body = R"({
  "version": 3,
  "arch": "qwen4_exp",
  "loop_config": {
    "core_start": 16, "core_end": 32, "num_passes": 4,
    "mode": "gated_workspace", "mixer_source": "core_exit",
    "mixer_rank": 128, "entry_rank": 128, "lora_rank": 16,
    "lora_alpha": 32.0, "lora_targets": "routing_and_out",
    "lora_moe_router": true, "router_lora_rank": 16,
    "coda_lora_rank": 16, "coda_lora_layers": 8,
    "per_pass_conditioning": true, "fp32_lora_eval": false,
    "enable_dflash_bridges": true, "max_passes": 8,
    "loop_cd_omega": 0.0
  }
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

/// Writes `tensors` as one safetensors file and a sidecar JSON next to it.
fs::path WriteCheckpoint(const fs::path& dir,
                         const std::vector<Tensor>& tensors,
                         const std::string& sidecar) {
  fs::create_directories(dir);
  std::string header = "{";
  std::uint64_t offset = 0;
  std::vector<std::vector<float>> payloads;
  for (const Tensor& t : tensors) {
    std::vector<float> values(t.count);
    for (std::size_t i = 0; i < t.count; ++i) {
      values[i] = Value(t.name, i);
    }
    payloads.push_back(std::move(values));
    header += "\"" + t.name + "\":{\"dtype\":\"F32\",\"shape\":[" +
              std::to_string(t.count) + "],\"data_offsets\":[" +
              std::to_string(offset) + "," +
              std::to_string(offset + t.count * 4) + "]},";
    offset += t.count * 4;
  }
  header += "\"__metadata__\":{}}";
  while ((8 + header.size()) % 8 != 0) {
    header += ' ';
  }
  const fs::path file = dir / "ckpt_final.safetensors";
  {
    std::ofstream out(file, std::ios::binary);
    const std::uint64_t length = header.size();
    out.write(reinterpret_cast<const char*>(&length), 8);
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    for (const auto& values : payloads) {
      out.write(reinterpret_cast<const char*>(values.data()),
                static_cast<std::streamsize>(values.size() * 4));
    }
  }
  {
    std::ofstream out(dir / "ckpt_final.json", std::ios::binary);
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
  const fs::path dir = fs::temp_directory_path() / "gufo_loop_adapter_test";
  const auto file = WriteCheckpoint(dir, tensors, SidecarJson());

  std::string error;
  const auto by_default = qfn::LoopAdapter::Load(c, file.string(), 0, &error);
  Require(by_default.has_value(), error.c_str());
  Require(by_default->Passes() == 4, "default pass count not num_passes");
  Require(by_default->Active(), "default passes reported inactive");

  const auto adapter = qfn::LoopAdapter::Load(c, file.string(), 4, &error);
  Require(adapter.has_value(), error.c_str());
  Require(adapter->Passes() == 4, "explicit pass count not applied");
  const std::size_t d = c.HcDim();
  const std::size_t passes = 4;
  Require(adapter->entry_gs.size() == (passes - 1) * d, "entry_gs size");
  Require(adapter->mixer_g.size() ==
              (passes - 1) * qfn::LoopAdapter::kCoreSteps * d,
          "mixer_g size");
  // The safetensors store 1-centered norms; the runtime uses them as-is.
  Require(Near(adapter->entry.norm_s[0],
               Value("workspace_entry.norm_s.weight", 0)) < 1e-6F,
          "entry norm_s changed at load");
  Require(Near(adapter->entry.norm_a[0],
               Value("workspace_entry.norm_a.weight", 0)) < 1e-6F,
          "entry norm_a changed at load");
  Require(Near(adapter->mixers[0].norm[0],
               Value("core_steps.0.mixer.norm.weight", 0)) < 1e-6F,
          "mixer norm changed at load");

  // Entry fold: gs = tanh(base + pass[p-1] + rem[T-1-p]), gm without tanh.
  for (std::uint32_t p = 1; p < passes; ++p) {
    for (std::uint32_t i : {0u, 1u, 5u, static_cast<std::uint32_t>(d - 1)}) {
      const float expect = std::tanh(
          Value("workspace_entry.g_state_base", i) +
          Value("workspace_entry.g_state_pass", (p - 1) * d + i) +
          Value("workspace_entry.g_state_rem", (passes - 1 - p) * d + i));
      Require(Near(adapter->entry_gs[(p - 1) * d + i], expect) < 1e-6F,
              "entry_gs fold mismatch");
      const float expect_gm =
          Value("workspace_entry.g_mix_base", i) +
          Value("workspace_entry.g_mix_pass", (p - 1) * d + i) +
          Value("workspace_entry.g_mix_rem", (passes - 1 - p) * d + i);
      Require(Near(adapter->entry_gm[(p - 1) * d + i], expect_gm) < 1e-6F,
              "entry_gm fold mismatch");
    }
  }

  // Mixer fold of step 5 at pass 2.
  for (std::uint32_t i : {0u, 3u, static_cast<std::uint32_t>(d - 1)}) {
    const float g = Value("core_steps.5.mixer.gamma", i) +
                    Value("core_steps.5.mixer.gamma_pass", d + i) +
                    Value("core_steps.5.mixer.gamma_rem", d + i);
    const float dk = Value("core_steps.5.mixer.delta_kappa", i) +
                     Value("core_steps.5.mixer.dkappa_pass", d + i) +
                     Value("core_steps.5.mixer.dkappa_rem", d + i);
    const std::size_t off = (1 * qfn::LoopAdapter::kCoreSteps + 5) * d + i;
    Require(Near(adapter->mixer_g[off], g) < 1e-6F, "mixer_g fold mismatch");
    Require(Near(adapter->mixer_dk[off], dk) < 1e-6F, "mixer_dk fold mismatch");
  }

  // Module presence follows the layer type; coda pairs are static.
  Require(adapter->core[0].in_qkv.has_value(), "linear module missing");
  Require(!adapter->core[0].q.has_value(), "attention module on GDN step");
  Require(adapter->core[3].q.has_value(), "attention module missing");
  Require(!adapter->core[3].in_qkv.has_value(), "GDN module on attention step");
  Require(adapter->core[5].router.has_value(), "router LoRA missing");
  Require(adapter->coda[0].in_qkv.has_value(), "coda module missing");
  Require(adapter->coda[3].q.has_value(), "coda attention module missing");
  Require(adapter->coda[0].in_qkv->gates.empty(), "coda gates not static");

  // Per-pass LoRA gate fold of core step 0 in_proj_a at pass 3.
  const auto& lora = *adapter->core[0].in_a;
  const std::string base = "core_steps.0.layer.linear_attn.in_proj_a.";
  for (std::uint32_t r : {0u, 7u, 15u}) {
    const float gate = 1.0F + Value(base + "pass_delta", 2 * 16 + r) +
                       Value(base + "rem_delta", 0 * 16 + r);
    Require(Near(lora.gates[2 * 16 + r], gate) < 1e-6F,
            "LoRA gate fold mismatch");
  }

  // Apply: rank-wise outer-product oracle for in_qkv of step 0, pass 2.
  const auto& target = *adapter->core[0].in_qkv;
  const std::uint32_t in = target.in, out = target.out;
  std::vector<float> x(in);
  for (std::uint32_t j = 0; j < in; ++j) {
    x[j] = Value("x", j);
  }
  std::vector<float> out_vec(out, 3.0F);
  target.Apply(x, out_vec, 2);
  const std::string tb = "core_steps.0.layer.linear_attn.in_proj_qkv.";
  for (std::uint32_t i = 0; i < out; ++i) {
    float expect = 3.0F;
    for (std::uint32_t r = 0; r < qfn::LoopAdapter::kLoraRank; ++r) {
      float dot = 0.0F;
      for (std::uint32_t j = 0; j < in; ++j) {
        dot += x[j] * Value(tb + "lora_a", r * in + j);
      }
      const float gate = 1.0F + Value(tb + "pass_delta", 16 + r) +
                         Value(tb + "rem_delta", 16 + r);
      expect += dot * gate * 2.0F * Value(tb + "lora_b", i * 16 + r);
    }
    Require(Near(out_vec[i], expect) < 1e-4F, "LoRA Apply mismatch");
  }
}

void CheckTMaxClamp() {
  const qfn::Config c = MiniConfig();
  const auto tensors = TensorSet(c);
  const fs::path dir = fs::temp_directory_path() / "gufo_loop_adapter_tmax";
  const auto file = WriteCheckpoint(
      dir, tensors,
      SidecarJson("\"max_passes\": 8", "\"max_passes\": 8, \"t_max\": 2"));
  std::string error;
  const auto adapter = qfn::LoopAdapter::Load(c, file.string(), 4, &error);
  Require(adapter.has_value(), error.c_str());
  const std::size_t d = c.HcDim();
  // p=3 above t_max=2: Strata reuses the last trained slot (0) for both rows.
  const float expect = std::tanh(Value("workspace_entry.g_state_base", 0) +
                                 Value("workspace_entry.g_state_pass", 0) +
                                 Value("workspace_entry.g_state_rem", 0));
  Require(Near(adapter->entry_gs[2 * d], expect) < 1e-6F,
          "t_max pass slot not clamped");
  const auto& lora = *adapter->core[0].in_a;
  const std::string base = "core_steps.0.layer.linear_attn.in_proj_a.";
  const float gate =
      1.0F + Value(base + "pass_delta", 0) + Value(base + "rem_delta", 0);
  Require(Near(lora.gates[2 * 16], gate) < 1e-6F,
          "t_max LoRA slot not clamped");
}

/// sliderforthewin v3: mixers only on the four QSA core layers.
void CheckSparseMixers() {
  const qfn::Config c = MiniConfig();
  auto tensors = TensorSet(c, 12);
  for (std::uint32_t step = 0; step < qfn::LoopAdapter::kCoreSteps; ++step) {
    if (step % 4 == 3) {
      continue;
    }
    const std::string pfx = "core_steps." + std::to_string(step) + ".mixer.";
    for (auto it = tensors.begin(); it != tensors.end();) {
      it = it->name.starts_with(pfx) ? tensors.erase(it) : it + 1;
    }
  }
  // slider v3 ships no router LoRA: absent modules must load as nullopt.
  for (auto it = tensors.begin(); it != tensors.end();) {
    it = it->name.starts_with("coda.0.mlp.gate.") ? tensors.erase(it) : it + 1;
  }
  const fs::path dir = fs::temp_directory_path() / "gufo_loop_adapter_sparse";
  std::string sidecar = SidecarJson("\"core_start\": 16, \"core_end\": 32",
                                    "\"core_start\": 12, \"core_end\": 28");
  const std::string maxp = "\"max_passes\": 8,";
  sidecar.replace(sidecar.find(maxp), maxp.size(),
                  maxp +
                      " \"max_trained_passes\": 3,"
                      " \"mixer_layers\": [15, 19, 23, 27],"
                      " \"s_hat_mode\": \"rms_match\","
                      " \"delta_rms_match\": true,");
  const auto file = WriteCheckpoint(dir, tensors, sidecar);
  std::string error;
  const auto adapter = qfn::LoopAdapter::Load(c, file.string(), 4, &error);
  Require(adapter.has_value(), error.c_str());
  Require(adapter->mixers[0].norm.empty(), "absent mixer was loaded");
  Require(adapter->mixers[3].norm.size() == c.HcDim(),
          "QSA mixer was not loaded");
  Require(adapter->S_hatRmsMatch(), "s_hat_mode rms_match ignored");
  Require(adapter->DeltaRmsMatch(), "delta_rms_match ignored");
  Require(!adapter->coda[0].router.has_value(),
          "absent router LoRA was loaded");
  // max_trained_passes=3 caps at slot 1; p=3 reads row 1.
  const std::size_t d = c.HcDim();
  const float expect = std::tanh(Value("workspace_entry.g_state_base", 0) +
                                 Value("workspace_entry.g_state_pass", d) +
                                 Value("workspace_entry.g_state_rem", 0));
  Require(Near(adapter->entry_gs[2 * d], expect) < 1e-6F,
          "max_trained_passes slot not clamped");
  // delta_rms_match tanh-folds gm and the mixer g/dk.
  const float gm = Value("workspace_entry.g_mix_base", 0) +
                   Value("workspace_entry.g_mix_pass", d) +
                   Value("workspace_entry.g_mix_rem", 0);
  Require(Near(adapter->entry_gm[2 * d], std::tanh(gm)) < 1e-6F,
          "delta_rms_match did not tanh the entry gm");
  const std::string pfx = "core_steps.3.mixer.";
  const float dk = Value(pfx + "delta_kappa", 0) +
                   Value(pfx + "dkappa_pass", d) + Value(pfx + "dkappa_rem", 0);
  Require(Near(adapter->mixer_dk[2 * 16 * d + 3 * d], std::tanh(dk)) < 1e-6F,
          "delta_rms_match did not tanh the mixer dk");
}

void CheckPassOverrideAndStock() {
  const qfn::Config c = MiniConfig();
  const auto tensors = TensorSet(c);
  const fs::path dir = fs::temp_directory_path() / "gufo_loop_adapter_test_p2";
  const auto file = WriteCheckpoint(dir, tensors, SidecarJson());
  std::string error;
  const auto adapter = qfn::LoopAdapter::Load(c, file.string(), 2, &error);
  Require(adapter.has_value(), error.c_str());
  Require(adapter->Passes() == 2, "pass override ignored");
  Require(adapter->core[0].in_qkv->gates.size() == 16, "gate rows for T=2");

  const auto stock = qfn::LoopAdapter::Load(c, file.string(), 1, &error);
  Require(stock.has_value(), error.c_str());
  Require(!stock->Active(), "T=1 reported active");
  Require(stock->entry_gs.empty() && stock->mixer_dk.empty(),
          "T=1 folded gates present");
}

std::string Without(const std::string& text, const std::string& part) {
  std::string out = text;
  const std::size_t at = out.find(part);
  if (at == std::string::npos) {
    throw std::runtime_error("sidecar key not found: " + part);
  }
  out.erase(at, part.size());
  return out;
}

/// Qwen4-35B-A3B: core 12..27, coda LoRAs from core_end (28..35).
void CheckQwen4Geometry() {
  const qfn::Config c = MiniConfig();
  auto tensors = TensorSet(c, 12);
  // Bridge tensors are consumed without shape checks.
  tensors.push_back({"dflash_bridges.layer_35.proj_a", 4});
  const fs::path dir = fs::temp_directory_path() / "gufo_loop_adapter_qwen4";
  std::string sidecar = SidecarJson("\"core_start\": 16, \"core_end\": 32",
                                    "\"core_start\": 12, \"core_end\": 28");
  // Qwen4 enables LoopCD; the loader accepts it and leaves it unapplied.
  sidecar.replace(sidecar.find("\"loop_cd_omega\": 0.0"),
                  std::string("\"loop_cd_omega\": 0.0").size(),
                  "\"loop_cd_omega\": 0.15");
  const auto file = WriteCheckpoint(dir, tensors, sidecar);
  std::string error;
  const auto adapter = qfn::LoopAdapter::Load(c, file.string(), 2, &error);
  Require(adapter.has_value(), error.c_str());
  Require(adapter->CoreStart() == 12 && adapter->CoreEnd() == 28,
          "sidecar core range not applied");
  Require(adapter->core[0].in_qkv.has_value(), "Qwen4 core module missing");
  Require(adapter->coda[0].in_qkv.has_value(), "Qwen4 coda module missing");
  Require(adapter->coda[3].q.has_value(),
          "Qwen4 coda attention module missing");
}

void CheckMergedV31Sidecar() {
  const qfn::Config c = MiniConfig();
  std::string sidecar = SidecarJson();
  sidecar = Without(sidecar, "\"arch\": \"qwen4_exp\",");
  sidecar = Without(sidecar, "\"fp32_lora_eval\": false,");
  const fs::path dir = fs::temp_directory_path() / "gufo_loop_adapter_v31";
  const auto file = WriteCheckpoint(dir, TensorSet(c), sidecar);
  std::string error;
  const auto adapter = qfn::LoopAdapter::Load(c, file.string(), 2, &error);
  Require(adapter.has_value(), error.c_str());
  Require(adapter->Passes() == 2, "v3.1 pass count");
}

void CheckRejections() {
  const qfn::Config c = MiniConfig();
  const auto tensors = TensorSet(c);
  const fs::path root = fs::temp_directory_path() / "gufo_loop_adapter_bad";
  const auto load = [&](const fs::path& dir, std::uint32_t passes,
                        const std::string& sidecar) {
    const auto file = WriteCheckpoint(dir, tensors, sidecar);
    std::string error;
    const auto adapter =
        qfn::LoopAdapter::Load(c, file.string(), passes, &error);
    Require(!adapter.has_value(), "invalid checkpoint accepted");
    Require(!error.empty(), "rejection without a reason");
  };
  load(root / "omega", 0,
       SidecarJson("\"loop_cd_omega\": 0.0", "\"loop_cd_omega\": \"nope\""));
  load(root / "s_hat", 0,
       SidecarJson("\"loop_cd_omega\": 0.0", "\"s_hat_mode\": \"layer_tap\""));
  load(root / "drms", 0,
       SidecarJson("\"loop_cd_omega\": 0.0", "\"delta_rms_match\": \"yes\""));
  load(root / "mixer_source", 0,
       SidecarJson("\"mixer_source\": \"core_exit\"",
                   "\"mixer_source\": \"layer_tap\""));
  load(root / "mode", 0,
       SidecarJson("\"gated_workspace\"", "\"recurrent_deltas\""));
  load(root / "rank", 0, SidecarJson("\"lora_rank\": 16", "\"lora_rank\": 32"));
  load(root / "arch", 0, SidecarJson("\"qwen4_exp\"", "\"other_arch\""));
  load(root / "passes", 9, SidecarJson());
  load(root / "zero", 0, SidecarJson("\"num_passes\": 4", "\"num_passes\": 0"));
  // core_end must cover exactly kCoreSteps layers from core_start.
  load(root / "core_range", 0,
       SidecarJson("\"core_start\": 16", "\"core_start\": 12"));
  // Explicit 4 passes above a declared t_max of 2 is handled by CheckTMaxClamp.
  // Missing tensor: a checkpoint without one LoRA pair must fail.
  auto missing = tensors;
  for (std::size_t i = 0; i < missing.size(); ++i) {
    if (missing[i].name.rfind("lora_b") != std::string::npos) {
      missing.erase(missing.begin() + static_cast<std::ptrdiff_t>(i));
      break;
    }
  }
  const auto file = WriteCheckpoint(root / "missing", missing, SidecarJson());
  std::string error;
  Require(!qfn::LoopAdapter::Load(c, file.string(), 0, &error).has_value(),
          "missing tensor accepted");

  // Unknown extra tensor: the loader must not silently ignore new fields.
  auto extra = tensors;
  extra.push_back({"surprise.new_module", 16});
  const auto extra_file = WriteCheckpoint(root / "extra", extra, SidecarJson());
  Require(
      !qfn::LoopAdapter::Load(c, extra_file.string(), 0, &error).has_value(),
      "unknown tensor accepted");
}

}  // namespace

int main() {
  CheckLoadAndFold();
  CheckPassOverrideAndStock();
  CheckTMaxClamp();
  CheckSparseMixers();
  CheckQwen4Geometry();
  CheckMergedV31Sidecar();
  CheckRejections();
  std::cout << "Loop adapter checks passed.\n";
}