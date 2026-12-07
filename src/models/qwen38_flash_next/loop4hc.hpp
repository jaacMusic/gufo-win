#ifndef GUFO_MODELS_QWEN38_FLASH_NEXT_LOOP4HC_HPP_
#define GUFO_MODELS_QWEN38_FLASH_NEXT_LOOP4HC_HPP_

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "src/models/qwen38_flash_next/config.hpp"

namespace gufo::models::qwen38_flash_next {

/// Loop4-HC v3.0 zero-LoRA recurrent-depth sidecar (0xBakeer
/// Loop4-HC-v3.0-Qwen4-35B-A3B): a workspace entry and four cross-pass
/// mixers that re-run the 16-layer core T times with independent per-pass
/// GDN/KV state. All trunk weights run stock (lora_rank 0); the bridges act
/// on the [n][4 * hidden] hyper-connection residual in F32.
///
/// `passes == 1` is the stock forward. `prompt_split` keeps the stock
/// prompt path: prefill runs pass 0 only and the per-pass caches receive
/// the stock prompt state, so generation starts the recurrence from clean
/// KV/GDN slots (gufo does not mix prefill and decode tokens in one
/// forward, so the per-token decode mask the reference model uses reduces
/// to this phase split).
class Loop4Hc {
public:
  static constexpr std::uint32_t kCoreSteps = 16;
  static constexpr std::uint32_t kMixers = 4;
  static constexpr std::uint32_t kQueryDim = 64;
  static constexpr std::uint32_t kRank = 128;
  /// Candidate slots stored per pass: anchor + up to 3 previous exits.
  static constexpr std::uint32_t kMaxSlots = 4;
  /// Default pass count when the caller passes 0 (the card uniform T=3).
  static constexpr std::uint32_t kDefaultPasses = 3;

  /// One bridge (workspace entry or cross-pass mixer), per-pass tensors
  /// folded at load. Row-major layouts:
  /// q_proj/k_proj [hc][hidden][qdim] per stream; a [rank][cols],
  /// b [hc_dim][rank]; norm/norm2 [hc][hidden] stored as (1 + w);
  /// q_horizon [(passes-1) * hc * qdim]; slot_bias
  /// [(passes-1) * kMaxSlots * hc]; gate1/gate2
  /// [(passes-1) * hc * hidden], tanh applied.
  struct Bridge {
    std::vector<float> q_proj;
    std::vector<float> k_proj;
    std::vector<float> a;
    std::vector<float> b;
    std::vector<float> norm;
    std::vector<float> norm2;  ///< entry only (norm_a); mixers leave empty
    std::vector<float> q_horizon;
    std::vector<float> slot_bias;
    std::vector<float> gate1;  ///< entry g_open / mixer g_state
    std::vector<float> gate2;  ///< entry g_mix / mixer gamma
  };

  /// True when the sidecar JSON next to `safetensors_path` is a loop4-hc
  /// checkpoint (version string prefix). False on any read/parse failure.
  [[nodiscard]] static bool IsSidecar(const std::string& safetensors_path);

  /// Loads and validates the sidecar (F32 or BF16 safetensors) next to its
  /// same-basename JSON. `passes == 0` uses kDefaultPasses; valid range is
  /// 1..max_trained_passes. `config` must be the trunk's.
  [[nodiscard]] static std::optional<Loop4Hc> Load(
      const Config& config, const std::string& safetensors_path,
      std::uint32_t passes, bool prompt_split, std::string* error);

  [[nodiscard]] std::uint32_t Passes() const noexcept { return passes_; }
  [[nodiscard]] std::uint32_t CoreStart() const noexcept { return core_start_; }
  [[nodiscard]] std::uint32_t CoreEnd() const noexcept {
    return core_start_ + kCoreSteps;
  }
  [[nodiscard]] bool PromptSplit() const noexcept { return prompt_split_; }
  /// The loop only changes the forward when passes > 1.
  [[nodiscard]] bool Active() const noexcept { return passes_ > 1; }
  /// Core step indices (0..15) of the four mixers, ascending.
  [[nodiscard]] const std::array<std::uint32_t, kMixers>& MixerSteps()
      const noexcept {
    return mixer_steps_;
  }

  Bridge entry;
  std::array<Bridge, kMixers> mixers;

private:
  std::uint32_t passes_{1};
  std::uint32_t core_start_{0};
  bool prompt_split_{false};
  std::array<std::uint32_t, kMixers> mixer_steps_{};
};

}  // namespace gufo::models::qwen38_flash_next

#endif  // GUFO_MODELS_QWEN38_FLASH_NEXT_LOOP4HC_HPP_