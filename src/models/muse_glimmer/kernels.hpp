#ifndef GUFO_MODELS_MUSE_GLIMMER_KERNELS_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_KERNELS_HPP_

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

// Muse-Glimmer-1.5-30B Stage-1 kernels. All activations are F32 on device
// (the quantized GEMM path consumes them directly); the only F16 tensor is the
// embedding table, which KEmbedRmsNorm dequantizes row-wise.
// Row layouts: h/xn [rows][hidden]; q/gate/att [rows][heads*head_dim];
// k/v [rows][kv_heads*head_dim]; ga/up/act [rows][ffn].
namespace gufo::models::muse_glimmer {

/// h[i] = embed[tokens[i]] * rsqrt(mean(embed^2) + eps)  (weightless).
void KEmbedRmsNorm(const std::int32_t* tokens, const void* embd_f16, float* h,
                   float eps, std::uint32_t n, std::uint32_t hidden,
                   hipStream_t stream);

/// out[i] = h[i] * rsqrt(mean(h^2) + eps) (* w when w != null).
void KRmsNorm32(const float* h, const float* w, float* out, float eps,
                std::uint32_t rows, std::uint32_t cols, hipStream_t stream);

/// Per-head QK RMSNorm (eps, weight) in place on q [n][heads*hd] and
/// k [n][kv_heads*hd]; then, when apply_rope, adjacent-pair RoPE
/// (2d, 2d+1) at absolute position pos_base+i with invfreq[j] from
/// rope_inv[hd/2]. head_dim must equal the 128-thread block size.
void KQkNormRope(float* q, float* k, const float* q_norm, const float* k_norm,
                 const float* rope_inv, float eps, std::uint32_t pos_base,
                 int apply_rope, std::uint32_t n, std::uint32_t heads,
                 std::uint32_t kv_heads, std::uint32_t head_dim,
                 hipStream_t stream);

/// Append the chunk's k/v rows to a layer's cache at positions
/// [pos_base, pos_base+n). ring: row = position % ring_rows (SWA layers);
/// otherwise row = position (global layers). Caches are F32
/// [rows][kv_heads*head_dim].
void KKvWrite(const float* k, const float* v, void* k_base, void* v_base,
              int ring, std::uint32_t ring_rows, std::uint32_t pos_base,
              std::uint32_t n, std::uint32_t kv_dim, hipStream_t stream);

/// Gated GQA attention. att[i][h*hd+d] =
///   (sum_t softmax(q.k/sqrt(hd)) * v)[d] * sigmoid(gate[i][h*hd+d]).
/// SWA layers attend [pos-window+1, pos]; global layers [0, pos].
/// `scratch`/`scratch_bytes` size the WMMA core's split-chunk partial pool
/// (null keeps the scalar kernels); the pinned 32/2/128 geometry at n >= 32
/// runs the ported libosmos GQA-16 WMMA kernel when scratch is given.
void KAttn(const float* q, const void* k_base, const void* v_base,
           const float* gate, float* att, int swa, std::uint32_t ring_rows,
           std::uint32_t window, std::uint32_t pos_base, std::uint32_t n,
           std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t head_dim,
           float scale, void* scratch, std::uint64_t scratch_bytes,
           hipStream_t stream);

/// Partial-pool bytes the WMMA attention core wants for a step of `max_tokens`
/// queries over `max_keys` (capped by the caller; a smaller pool still runs,
/// flushing more often).
std::uint64_t KAttnWmmaScratchBytes(std::uint32_t max_tokens,
                                    std::uint32_t heads, std::uint32_t max_keys,
                                    std::uint32_t window);

/// One KAttn step on the WMMA core; false when the geometry is unsupported or
/// the launch failed (nothing written).
bool KAttnWmma(const float* q, const float* k_base, const float* v_base,
               const float* gate, float* att, int swa, std::uint32_t ring_rows,
               std::uint32_t window, std::uint32_t pos_base, std::uint32_t n,
               std::uint32_t heads, std::uint32_t kv_heads,
               std::uint32_t head_dim, float scale, void* scratch,
               std::uint64_t scratch_bytes, hipStream_t stream);

/// out[i] = silu(ga[i]) * up[i].
void KSwiGLU(const float* ga, const float* up, float* out, std::uint64_t n_elem,
             hipStream_t stream);

/// h_out[i] = h[i] + rmsnorm(y, w, eps)[i]  (post-norm residual add).
void KAddNorm(const float* y, const float* h, const float* w, float* h_out,
              float eps, std::uint32_t rows, std::uint32_t cols,
              hipStream_t stream);

/// logits[i] = cap * tanh(logits[i] * scale / cap)  (in place).
void KSoftcap(float* logits, float scale, float cap, std::uint64_t n,
              hipStream_t stream);

// --- DFlash-2 drafter (dflash.cpp) -----------------------------------------
/// h[i] = embed[tokens[i]] (raw F16 table, no norm).
void KDfGatherEmbed(const std::int32_t* tokens, const void* embd_f16, float* h,
                    std::uint32_t rows, std::uint32_t hidden,
                    hipStream_t stream);

/// In place: h[i] += add[i] (when add != null); then
/// xn[i] = rmsnorm(h[i], eps) * w.  xn may alias h.
void KDfAddRmsNorm(float* h, const float* add, const float* w, float* xn,
                   float eps, std::uint32_t rows, std::uint32_t cols,
                   hipStream_t stream);

/// KDfQkNormRope without q: k only, position pos_base + i*pos_step.
void KDfKRope(float* k, const float* k_norm, const float* rope_inv, float eps,
              std::uint32_t pos_base, std::uint32_t pos_step,
              std::uint32_t rows, std::uint32_t kv_heads,
              std::uint32_t head_dim, hipStream_t stream);

/// Per-head QK RMSNorm in place (q [rows][heads*hd] or null, k
/// [rows][kv_heads*hd]) then adjacent-pair RoPE at position
/// pos_base + i*pos_step (pos_step 0: a whole draft block shares one
/// position). head_dim must equal the 128-thread block size.
void KDfQkNormRope(float* q, float* k, const float* q_norm, const float* k_norm,
                   const float* rope_inv, float eps, std::uint32_t pos_base,
                   std::uint32_t pos_step, std::uint32_t rows,
                   std::uint32_t heads, std::uint32_t kv_heads,
                   std::uint32_t head_dim, hipStream_t stream);

}  // namespace gufo::models::muse_glimmer

#endif  // GUFO_MODELS_MUSE_GLIMMER_KERNELS_HPP_