#ifndef GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_DEVICE_MODEL_HPP_
#define GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_DEVICE_MODEL_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen38_flash_next/loop4hc.hpp"
#include "src/models/qwen38_flash_next/loop_adapter.hpp"
#include "src/models/qwen38_flash_next/weights.hpp"

#ifdef GUFO_NPU
namespace gufo::npu {
struct LinearZWeights;
struct ProjectionWeights;
class ServerPrefill;
}  // namespace gufo::npu
#endif

namespace gufo::models::qwen38_flash_next::rocm {

/// One weight resident in device memory, still in its GGUF encoding.
struct DeviceTensor {
  void* data{nullptr};
  core::GgmlType type{core::GgmlType::kF32};
  std::uint32_t cols{0};
  std::uint32_t rows{0};
  std::uint32_t experts{1};

  /// Optional requantized decode-only copy (GUFO_DECODE_COPY); null unless
  /// created at upload. Type of decode_data: kQ4_1 (fitted requant).
  void* decode_data{nullptr};
  core::GgmlType decode_type{core::GgmlType::kQ4_1};

  [[nodiscard]] bool empty() const noexcept { return data == nullptr; }
  [[nodiscard]] const float* f32() const noexcept {
    return static_cast<const float*>(data);
  }
};

struct DeviceMixer {
  DeviceTensor norm;
  DeviceTensor down;
  DeviceTensor up;
  DeviceTensor inject;
};

struct DeviceLayer {
  bool linear{false};
  DeviceMixer hc_attn;
  DeviceMixer hc_ffn;

  DeviceTensor ssm_qkv, ssm_gate, ssm_conv1d, ssm_dt, ssm_a, ssm_norm, ssm_out;
  /// qkv and gate rows stacked ([hidden -> conv channels + value dim]) when
  /// both are Q8_0; then ssm_qkv/ssm_gate are empty.
  DeviceTensor ssm_in;
#ifdef GUFO_NPU
  /// XDNA2-resident copy prepared once at upload (see src/npu); null when the
  /// layer or weights did not qualify.
  std::shared_ptr<const npu::LinearZWeights> npu_z;
  std::shared_ptr<const npu::ProjectionWeights> npu_shared;
#endif
  /// alpha and beta rows stacked: [hidden -> 2 * v_heads] F16.
  DeviceTensor ssm_alpha_beta;
  DeviceTensor attn_q, attn_k, attn_v, attn_out, attn_q_norm, attn_k_norm,
      indexer_q, indexer_k, indexer_q_norm, indexer_k_norm;
  /// [q|gate ; k ; v] rows stacked when all are Q8_0; then attn_q/k/v are
  /// empty.
  DeviceTensor attn_qkv;
  DeviceTensor ple_key, ple_value, ple_norm_key, ple_norm_query, ple_norm_conv,
      ple_conv1d;
  /// Router rows followed by the shared-expert gate row:
  /// [hidden -> num_experts + 1] F16.
  DeviceTensor router;
  DeviceTensor ffn_gate_exps, ffn_up_exps, ffn_down_exps, shexp_gate, shexp_up,
      shexp_down;
  DeviceTensor nextn_enorm, nextn_hnorm, nextn_fc_embedding, nextn_fc_hidden;
  DeviceMixer nextn_head;
};

/// The looped-recurrent-depth overlay (see loop_adapter.hpp) uploaded as
/// F32. Pass 0 always runs the stock weights, so the overlay only matters
/// when passes > 1. All tensors are plain F32 [rows][cols] row-major;
/// per-pass gate vectors cover passes 1..T-1.
struct DeviceLoopLora {
  DeviceTensor a;  ///< [16][in]
  DeviceTensor b;  ///< [out][16]
  /// (passes - 1) * 16 folded gates, or null when the pair is static.
  const float* gates{nullptr};
};

struct DeviceLoopLayer {
  DeviceLoopLora in_qkv, in_z, in_a, in_b, out_proj;
  DeviceLoopLora q, k, v, o;
  DeviceLoopLora router, shexp_gate, shexp_up, shexp_down;
};

struct DeviceLoopEntry {
  DeviceTensor norm_s, norm_a;
  DeviceTensor a;  ///< [128][2 * hc_dim]
  DeviceTensor b;  ///< [hc_dim][128]
  /// (passes - 1) * hc_dim per-pass gates; gs is tanh-folded.
  const float* gs{nullptr};
  const float* gm{nullptr};
};

struct DeviceLoopMixer {
  DeviceTensor norm;
  DeviceTensor a;  ///< [128][hc_dim]
  DeviceTensor b;  ///< [hc_dim][128]
};

/// Loop4-HC v3.0 bridge (loop4hc.hpp): the depth-attention entry/mixer
/// uploaded as F32, per-pass vectors folded at load and uploaded raw.
struct DeviceLoop4Bridge {
  DeviceTensor q_proj;  ///< [hc * hidden][qdim] rows stacked per stream
  DeviceTensor k_proj;
  DeviceTensor a;      ///< [128][cols] (entry: 2 * hc_dim; mixer: hc_dim)
  DeviceTensor b;      ///< [hc_dim][128]
  DeviceTensor norm;   ///< [1][hc * hidden], (1 + w)
  DeviceTensor norm2;  ///< [1][hc * hidden], entry only
  const float* q_horizon{nullptr};  ///< (passes-1) * hc * qdim
  const float* slot_bias{nullptr};  ///< (passes-1) * kMaxSlots * hc
  const float* gate1{nullptr};      ///< (passes-1) * hc * hidden
  const float* gate2{nullptr};
};

struct DeviceLoop4 {
  std::uint32_t prompt_split{0};
  std::array<std::uint32_t, 4> mixer_steps{};
  DeviceLoop4Bridge entry;
  std::array<DeviceLoop4Bridge, 4> mixers;
};

struct DeviceLoop {
  std::uint32_t passes{1};
  std::uint32_t core_start{0};
  std::uint32_t s_hat_rms_match{0};
  std::uint32_t delta_rms_match{0};
  std::uint32_t hc_dim{0};
  DeviceLoopEntry entry;
  std::array<DeviceLoopMixer, LoopAdapter::kCoreSteps> mixers;
  std::array<DeviceLoopLayer, LoopAdapter::kCoreSteps> core;
  std::array<DeviceLoopLayer, LoopAdapter::kCodaLayers> coda;
  /// (passes - 1) * kCoreSteps * hc_dim per-pass mixer g / delta-kappa.
  const float* mixer_g{nullptr};
  const float* mixer_dk{nullptr};
  /// Loop4-HC v3.0 sidecar; null for the v3 gated_workspace adapters.
  std::unique_ptr<DeviceLoop4> loop4;
};

/// How Upload stores a hyper-connection inject projection read in `disk`
/// format. The binder accepts F32, Q8_0, BF16 and Q5_K rows, and each
/// reaches the device as F32 rows for the fused inject kernels, which
/// compute a prompt row the same way at any pass width. A separate 16-bit
/// projection would take the library GEMM, whose sums depend on the pass
/// width, and on the wide HC route it shares the half staging buffer with
/// the mixed row.
enum class HcInjectUpload { kCopy, kExpandQ8_0, kWidenBF16, kDequantQ5_K };

[[nodiscard]] constexpr HcInjectUpload HcInjectUploadFor(
    core::GgmlType disk) noexcept {
  switch (disk) {
    case core::GgmlType::kQ8_0:
      return HcInjectUpload::kExpandQ8_0;
    case core::GgmlType::kBF16:
      return HcInjectUpload::kWidenBF16;
    case core::GgmlType::kQ5_K:
      return HcInjectUpload::kDequantQ5_K;
    default:
      return HcInjectUpload::kCopy;
  }
}

/// Widens `count` BF16 values to F32 exactly: a BF16 value is the upper half
/// of an F32.
void WidenBF16(const std::uint16_t* src, float* dst,
               std::size_t count) noexcept;

/// The trunk (and optionally the MTP draft block) uploaded to the GPU. The
/// n-gram table is never uploaded: it is read from disk per token.
class DeviceModel {
public:
  ~DeviceModel();
  DeviceModel(const DeviceModel&) = delete;
  DeviceModel& operator=(const DeviceModel&) = delete;

  /// Streams tensors from the same open files used to bind their metadata.
  [[nodiscard]] static std::unique_ptr<DeviceModel> Upload(
      const ModelWeights& weights, const core::GgufReader& reader,
      const MtpWeights* mtp, const core::GgufReader* mtp_reader,
      const LoopAdapter* loop = nullptr, std::string* error_msg = nullptr,
      const Loop4Hc* loop4 = nullptr
#ifdef GUFO_NPU
      ,
      std::shared_ptr<npu::ServerPrefill> prefill = {}
#endif
  );

#ifdef GUFO_NPU
  const std::shared_ptr<npu::ServerPrefill>& npu_prefill() const noexcept {
    return npu_prefill_;
  }
#endif

  const Config& config() const noexcept { return config_; }
  const DeviceTensor& token_embd() const noexcept { return token_embd_; }
  const DeviceTensor& output() const noexcept { return output_; }
  /// The leading output() rows the MTP draft head scores in place (see
  /// draft_vocab.hpp); empty when the draft projects the full vocabulary.
  const DeviceTensor& draft_output() const noexcept { return draft_output_; }
  /// Special tokens above the prefix: the first rows of each session's
  /// draft table.
  std::span<const std::int32_t> draft_specials() const noexcept {
    return draft_specials_;
  }
  /// Bytes of one output() row.
  std::size_t output_row_bytes() const noexcept {
    return output_.rows == 0 ? 0 : output_bytes_ / output_.rows;
  }
  /// Drafts score output() rows [0, prefix_rows) in place plus a
  /// per-session table that starts with `specials`. Draft proposals only
  /// steer speculation: the target still verifies every token, so greedy
  /// text is unchanged. Sampled text can differ: a smaller head changes
  /// acceptance, and so the later random draws.
  [[nodiscard]] bool SetDraftVocab(std::uint32_t prefix_rows,
                                   std::vector<std::int32_t> specials,
                                   std::string* error_msg);
  const DeviceMixer& hc_head() const noexcept { return hc_head_; }
  const std::vector<DeviceLayer>& layers() const noexcept { return layers_; }
  /// The looped-recurrent-depth overlay; null when none was uploaded.
  const DeviceLoop* loop() const noexcept { return loop_.get(); }
  [[nodiscard]] bool has_mtp() const noexcept { return has_mtp_; }
  const DeviceLayer& mtp() const noexcept { return mtp_; }
  [[nodiscard]] std::size_t resident_bytes() const noexcept { return bytes_; }
  /// Widest K among the BF16/F16 matrices (activation staging for hipBLAS).
  [[nodiscard]] std::size_t max_half_cols() const noexcept {
    return max_half_cols_;
  }
  /// Widest K among the Q8_0 matrices (decode activation quantization).
  [[nodiscard]] std::size_t max_q8_cols() const noexcept {
    return max_q8_cols_;
  }

private:
  DeviceModel() = default;

  Config config_;
  DeviceTensor token_embd_;
  DeviceTensor output_;
  std::size_t output_bytes_{0};
  DeviceTensor draft_output_;
  std::vector<std::int32_t> draft_specials_;
  DeviceMixer hc_head_;
  std::vector<DeviceLayer> layers_;
  DeviceLayer mtp_;
  std::unique_ptr<DeviceLoop> loop_;
  bool has_mtp_{false};
  std::vector<void*> allocations_;
  std::size_t bytes_{0};
  std::size_t max_half_cols_{1};
  std::size_t max_q8_cols_{32};
#ifdef GUFO_NPU
  std::shared_ptr<npu::ServerPrefill> npu_prefill_;
#endif
};

}  // namespace gufo::models::qwen38_flash_next::rocm

#endif  // GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_DEVICE_MODEL_HPP_
