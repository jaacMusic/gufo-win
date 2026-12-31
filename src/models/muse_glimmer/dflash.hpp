#ifndef GUFO_MODELS_MUSE_GLIMMER_DFLASH_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_DFLASH_HPP_

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/models/muse_glimmer/runtime.hpp"

namespace gufo::core {
class GgufReader;
}

// DFlash-2 block drafter for the Muse-Glimmer runtime (GGUF arch `dflash`):
// every committed target position contributes the trunk residuals after its
// `dflash.target_layers`, projected by `fc`, normed, and each draft layer's
// K (normed, rotated) and V go to a ring of `capacity` slots. A draft block
// (anchor + mask tokens) attends to that ring bidirectionally; the selector
// picks the proposals. Drafts only propose: the trunk verifies them, so the
// output never depends on the drafter.
namespace gufo::models::muse_glimmer {

class DFlash {
public:
  ~DFlash();
  DFlash(const DFlash&) = delete;
  DFlash& operator=(const DFlash&) = delete;

  /// `max_context` is the runtime's usable context.
  static std::shared_ptr<DFlash> Load(const core::GgufReader& reader,
                                      Runtime* runtime,
                                      std::uint32_t max_context,
                                      std::string* error);

  /// Feeds the last Forward's first `n` rows (positions pos0..) to the ring.
  /// Only the last `capacity` positions are kept. Rows must be committed
  /// tokens: call it again after a verify with the accepted prefix only.
  bool Inject(std::size_t n, std::uint32_t pos0, std::string* error);

  /// Proposes up to MaxDrafts() tokens after `anchor`, which is the token at
  /// position `injected`... `injected` must equal the anchor's position.
  bool Draft(std::uint32_t anchor, std::uint32_t count,
             std::vector<std::uint32_t>* drafts, std::string* error);

  [[nodiscard]] std::uint32_t MaxDrafts() const noexcept {
    return block_size_ - 1 < kMaxVerifyRows - 1 ? block_size_ - 1
                                                : kMaxVerifyRows - 1;
  }

  /// Positions [0, injected) are in the ring.
  std::uint32_t injected{0};

  /// Raw drafter ring bytes (per layer ring_k then ring_v): the continuation
  /// cache restores them so drafts keep full context fidelity after a fork.
  [[nodiscard]] std::uint64_t RingPayloadBytes() const noexcept {
    return std::uint64_t{layers_.size()} * 2 * capacity_ * kv_heads_ *
           head_dim_ * sizeof(float);
  }
  bool SaveRing(std::vector<std::uint8_t>* out, std::string* error) const;
  bool LoadRing(std::span<const std::uint8_t> in, std::string* error);

private:
  // Bit-identity gate for the drafter loader: reads the bound buffers back
  // (tests/models/muse_glimmer/runtime_load_test.cpp).
  friend class RuntimeLoadTest;

  DFlash(Runtime* runtime, hipStream_t stream) : rt_(runtime), s_(stream) {}
  struct Layer {
    Mat q, k, v, o, gate, up, down, attn_conv_proj, ffn_conv_proj;
    const float *attn_norm = nullptr, *ffn_norm = nullptr, *q_norm = nullptr,
                *k_norm = nullptr, *attn_conv_base = nullptr,
                *ffn_conv_base = nullptr;
    void* ring_k = nullptr;  // [capacity][kv_heads * head_dim] F32
    void* ring_v = nullptr;
  };
  bool Gemm(const Mat& w, const float* x, float* y, std::uint32_t m,
            std::size_t rows, std::uint32_t k, std::string* error) const;

  Runtime* rt_;
  hipStream_t s_;
  std::uint32_t hidden_{0}, heads_{0}, kv_heads_{0}, head_dim_{0}, ff_{0},
      block_size_{0}, mask_token_{0}, conv_k_{0}, conv_g_{0}, sel_rank_{0},
      sel_topk_{0}, window_{0}, capacity_{0}, dyn_{0};
  float eps_{0}, scale_{0};
  std::vector<std::unique_ptr<Layer>> layers_;
  Mat fc_, sel_hidden_;
  const float *enc_norm_{nullptr}, *out_norm_{nullptr}, *rope_inv_{nullptr};
  void *pred_{nullptr}, *succ_{nullptr};  // [vocab][sel_rank] BF16
  std::vector<void*> ring_k_, ring_v_;
  std::vector<void*> owned_;   // every hipMalloc this object made
  void* scratch_{nullptr};     // Scratch (dflash.cpp)
  void* aq_scratch_{nullptr};  // Scratch::aq, the shared Q8_1 activation buffer
  std::uint32_t feat_{0};      // tap feature width = ntaps * hidden
};

}  // namespace gufo::models::muse_glimmer

#endif  // GUFO_MODELS_MUSE_GLIMMER_DFLASH_HPP_
