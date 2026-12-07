#ifndef GUFO_MODELS_QWEN38_FLASH_NEXT_LOOP_ADAPTER_HPP_
#define GUFO_MODELS_QWEN38_FLASH_NEXT_LOOP_ADAPTER_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "src/models/qwen38_flash_next/config.hpp"

namespace gufo::models::qwen38_flash_next {

/// Looped recurrent-depth overlay for a frozen qwen4exp trunk (Qwen3.8-Flash-
/// Next and Qwen4-35B-A3B; loop_config version 3, mode "gated_workspace").
/// All tensors are float32; per-pass gate rows are folded at load time, and
/// pass 0 always runs the stock weights.
///
/// Layout (trunk layer ids, from the sidecar): prelude 0..core_start-1 stock,
/// core core_start..core_end-1 looped, coda LoRAs on
/// core_end..core_end+kCodaLayers-1. `passes == 1` reproduces the stock
/// forward exactly.
class LoopAdapter {
public:
  static constexpr std::uint32_t kMaxPasses = 8;
  static constexpr std::uint32_t kCoreSteps = 16;
  static constexpr std::uint32_t kCodaLayers = 8;
  static constexpr std::uint32_t kLoraRank = 16;

  /// One rank-16 LoRA pair. `a` is [16][in], `b` is [out][16]; `gates` holds
  /// one [16] row per loop pass p >= 1 (empty for the static coda pairs).
  /// `Apply` adds (x @ a^T) * (gate * alpha/rank) @ b^T to `out`.
  struct LoopLora {
    std::uint32_t in{0};
    std::uint32_t out{0};
    std::vector<float> a;
    std::vector<float> b;
    std::vector<float> gates;
    void Apply(std::span<const float> x, std::span<float> dst,
               std::uint32_t pass) const;
  };

  /// LoRA pairs of one core/coda layer, by Gufo projection name.
  struct LayerLoras {
    std::optional<LoopLora> in_qkv;    ///< ssm_qkv (in_proj_qkv)
    std::optional<LoopLora> in_z;      ///< ssm_gate (in_proj_z)
    std::optional<LoopLora> in_a;      ///< ssm_alpha (in_proj_a)
    std::optional<LoopLora> in_b;      ///< ssm_beta (in_proj_b)
    std::optional<LoopLora> out_proj;  ///< ssm_out
    std::optional<LoopLora> q;         ///< attn_q, [heads*2*head_dim]
    std::optional<LoopLora> k;         ///< attn_k
    std::optional<LoopLora> v;         ///< attn_v
    std::optional<LoopLora> o;         ///< attn_out
    std::optional<LoopLora> router;    ///< mlp.gate
    std::optional<LoopLora> shexp_gate;
    std::optional<LoopLora> shexp_up;
    std::optional<LoopLora> shexp_down;
  };

  /// HCWorkspaceEntry: x = anchor + gs_eff * (norm_s(s_prev) *
  /// rms_per_stream(anchor) - anchor) + gm_eff * (cat[ns;na] @ a^T @ b^T).
  /// gs/gm are per-pass; `a` is [128][2*hc_dim], `b` is [hc_dim][128].
  struct Entry {
    std::vector<float> norm_s;
    std::vector<float> norm_a;
    std::vector<float> a;
    std::vector<float> b;
  };

  /// HCCrossPassMixer of one core step: x = x*(1 + dk_eff) + g_eff *
  /// (norm(m_prev) @ a^T @ b^T). `a` is [128][hc_dim], `b` [hc_dim][128].
  struct Mixer {
    std::vector<float> norm;
    std::vector<float> a;
    std::vector<float> b;
  };

  /// Loads and validates `ckpt_final.safetensors` next to its
  /// `ckpt_final.json`. `passes == 0` uses the checkpoint's `num_passes`.
  /// `error` receives a reason on failure. `config` must be the trunk's.
  [[nodiscard]] static std::optional<LoopAdapter> Load(
      const Config& config, const std::string& safetensors_path,
      std::uint32_t passes, std::string* error);

  [[nodiscard]] std::uint32_t Passes() const noexcept { return passes_; }
  [[nodiscard]] std::uint32_t CoreStart() const noexcept { return core_start_; }
  [[nodiscard]] std::uint32_t CoreEnd() const noexcept {
    return core_start_ + kCoreSteps;
  }
  /// `s_hat_mode: "rms_match"`; the default `"mul_ref_rms"` rescales by the
  /// anchor RMS instead of matching both sides.
  [[nodiscard]] bool S_hatRmsMatch() const noexcept { return s_hat_rms_match_; }
  /// `delta_rms_match`: RMS-match each low-rank delta to its input and tanh
  /// the entry/mixer gates (v4 math; some v3 key layouts set it).
  [[nodiscard]] bool DeltaRmsMatch() const noexcept { return delta_rms_match_; }
  /// Whether the loop actually changes the forward computation.
  [[nodiscard]] bool Active() const noexcept { return passes_ > 1; }

  Entry entry;
  std::array<Mixer, kCoreSteps> mixers;
  std::array<LayerLoras, kCoreSteps> core;
  std::array<LayerLoras, kCodaLayers> coda;

  /// Per-pass folded gates, indexed [(pass - 1) * n + element]:
  /// entry_gs/entry_gm are [hc_dim] per pass, tanh already applied to gs;
  /// mixer_g/mixer_dk are [kCoreSteps * hc_dim] per pass.
  std::vector<float> entry_gs;
  std::vector<float> entry_gm;
  std::vector<float> mixer_g;
  std::vector<float> mixer_dk;

private:
  std::uint32_t passes_{1};
  std::uint32_t core_start_{0};
  bool s_hat_rms_match_{false};
  bool delta_rms_match_{false};
};

}  // namespace gufo::models::qwen38_flash_next

#endif  // GUFO_MODELS_QWEN38_FLASH_NEXT_LOOP_ADAPTER_HPP_