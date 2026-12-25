#ifndef GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_KERNELS_HPP_
#define GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_KERNELS_HPP_

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/core/sampling.hpp"
#include "src/models/qwen/vision/rope.hpp"

/// Model-private HIP launchers for everything outside the quantized GEMM
/// tier. Activations are row-major float32 [tokens][dim] unless noted; every
/// launch is asynchronous on `stream`. Weights referenced here are device
/// pointers in their GGUF encoding.
namespace gufo::models::qwen38_flash_next::rocm {

/// Stable per-prefix rollback addresses. Growing the depth does not move
/// existing buffers or invalidate graphs captured for a smaller batch.
struct RollbackRows {
  float* rows[7]{};
};

// Recurrent rollback keeps the state after the first token, then exact
// FP32 keys/decays/betas/errors for later tokens. No inverse or quantization.
constexpr std::size_t GdnRollbackRowFloats(std::uint32_t row,
                                           std::uint32_t k_heads,
                                           std::uint32_t v_heads,
                                           std::uint32_t dim) {
  return row == 0 ? std::size_t{v_heads} * dim * dim
                  : std::size_t{k_heads} * dim + v_heads * (dim + 2);
}
/// Chained decode: a pass appends its update row to a ring of this many slots
/// instead of writing the whole state row; the caller flushes before it wraps.
constexpr unsigned kGdnChainSlots = 16;
/// Floats in one chained update row: the tuple a rollback row holds.
constexpr std::size_t GdnChainRowFloats(std::uint32_t k_heads,
                                        std::uint32_t v_heads,
                                        std::uint32_t dim) {
  return GdnRollbackRowFloats(1, k_heads, v_heads, dim);
}
/// Rollback inputs of every linear-attention layer (RestoreGdnLayers).
struct GdnRestoreLayers {
  static constexpr int kMax = 40;
  float* state[kMax]{};
  RollbackRows rows[kMax]{};
  float* conv[kMax]{};
  const float* conv_src[kMax]{};
  int count{0};
};

/// RestoreGdnState of every layer plus its convolution history copy
/// (conv_src to conv, conv_elems floats) in one launch. False, with nothing
/// queued, when an address is not 16-byte aligned or there are too many
/// layers; the caller then restores the layers one by one.
bool RestoreGdnLayers(const GdnRestoreLayers& layers, std::uint32_t keep,
                      std::uint32_t k_heads, std::uint32_t v_heads,
                      std::uint32_t conv_elems, hipStream_t stream);

void RestoreGdnState(float* state, RollbackRows snapshots, std::uint32_t keep,
                     std::uint32_t k_heads, std::uint32_t v_heads,
                     hipStream_t stream);
/// Applies a layer's chained update rows to its state, the arithmetic the
/// pass would have run, so paths that do not chain see the same state.
void GdnChainReplay(float* state, const float* chain, std::uint32_t rows,
                    std::uint32_t k_heads, std::uint32_t v_heads,
                    hipStream_t stream);
/// Device-to-device float copy as a kernel on `stream`. A hipMemcpyAsync
/// between device buffers runs on the copy engine, and every switch between
/// it and the compute queue costs a cross-engine wait.
void CopyDevice(const float* src, float* dst, std::size_t count,
                hipStream_t stream);
/// One region of a batched device-to-device float copy.
struct CopyRegion {
  const float* src;
  float* dst;
  std::uint64_t count;  ///< floats
};
constexpr unsigned kCopyRegionsPerLaunch = 64;
/// Copies up to kCopyRegionsPerLaunch regions with ONE launch. The region table
/// travels as kernel arguments (24 bytes a region), so nothing is allocated or
/// uploaded. Regions are copied 16 bytes at a time when both pointers are
/// 16-byte aligned, element by element otherwise; they must not overlap.
void CopyRegions(const CopyRegion* regions, unsigned count, hipStream_t stream);
/// Copies `bytes` between device memory and pinned host memory
/// (hipHostMalloc) with a kernel: on this APU the GPU reads and writes the
/// pinned pages directly, while a host<->device hipMemcpyAsync costs a copy
/// engine hand-off (~30 us per graph node).
void CopyMapped(const void* src, void* dst, std::size_t bytes,
                hipStream_t stream);
/// Writes `value` to `flag` (coherent pinned memory) with system-scope
/// fences once the stream reaches this point: a completion signal the host
/// can spin on instead of hipStreamSynchronize.
void SignalDone(std::uint32_t* flag, std::uint32_t value, hipStream_t stream);
/// Increments the completion flag; captured as a graph's last node, it
/// signals the graph's end without a separate launch after it.
void BumpDone(std::uint32_t* flag, hipStream_t stream);
/// Holds the stream until the host writes `want` into coherent `flag`.
void WaitHost(std::uint32_t* flag, std::uint32_t want, hipStream_t stream);
/// Diagnostics: writes the GPU wall clock to `slot` when the stream gets here.
void GpuStamp(std::uint64_t* slot, hipStream_t stream);
/// Copies rows `ids[0..rows)` of `src` (row_bytes each, a multiple of 4)
/// into consecutive rows of `dst`.
void GatherRows(const void* src, void* dst, const std::int32_t* ids,
                std::uint32_t rows, std::size_t row_bytes, hipStream_t stream);
/// ids[i] = map[ids[i]] for i < count (subset index -> token id).
void RemapIds(std::uint32_t* ids, std::uint32_t count, const std::int32_t* map,
              hipStream_t stream);

/// GGUF type ids the runtime accepts for the small-matrix and lookup paths.
enum class WeightType : std::uint32_t {
  kF32 = 0,
  kF16 = 1,
  kQ5_1 = 7,
  kQ8_0 = 8,
  kQ4_K = 12,
  kQ5_K = 13,
  kQ6_K = 14,
  kBF16 = 30,
};

/// Byte ranges a decode pass reads soon (weights): PrefetchRanges reads them
/// so that their later reads hit the last-level cache (MALL).
struct PrefetchRanges {
  static constexpr int kMax = 4;
  const void* data[kMax]{};
  std::size_t bytes[kMax]{};
  int count{0};
};

/// Reads every range of `ranges` with `blocks` blocks; the values are
/// discarded. Only the cache state changes.
void PrefetchRangesKernelLaunch(const PrefetchRanges& ranges,
                                std::uint32_t blocks, hipStream_t stream);

/// res[t][s][hidden] = table[tokens[t]] for every stream s (Q8_0 rows).
void EmbedTokens(const void* table, WeightType type, const std::int32_t* tokens,
                 float* res, std::uint32_t n_tokens, std::uint32_t hidden,
                 std::uint32_t streams, hipStream_t stream);

/// Least-squares-refit Q8_0 -> Q4_1 conversion for decode weight copies.
void RequantQ8_0ToQ4_1(const void* src, void* dst, std::size_t blocks,
                       hipStream_t stream);
void RequantQ8_0ToQ2_K(const void* src, void* dst, std::size_t blocks,
                       hipStream_t stream);

/// out[t][d] = rmsnorm(x[t][d]) * gamma[d]; `groups` independent norms of
/// `dim/groups` elements each share the gamma row. gamma may be null.
void RmsNormRows(const float* x, const float* gamma, float* out,
                 std::uint32_t n_rows, std::uint32_t dim, std::uint32_t groups,
                 float eps, hipStream_t stream);

/// Hyper-connection mix epilogue: mixed[t][i] = mean_s xn[t][s][i] *
/// sigmoid(gate[t][s][i]); with `inject_w` ([streams][hc_dim] f32) also
/// inject[t][s] = dot(inject_w[s], xn[t]).
/// Partial sums per inject logit the fused epilogue emits; `inject` holds
/// n_tokens * streams * HcInjectParts(hidden) floats.
std::uint32_t HcInjectParts(std::uint32_t hidden);
std::uint32_t HcInjectPartsVec4(std::uint32_t hidden);
void HcMixEpilogue(const float* xn, const float* gate, const float* inject_w,
                   float* mixed, float* inject, std::uint32_t n_tokens,
                   std::uint32_t hidden, std::uint32_t streams,
                   hipStream_t stream, void* mixed_q8 = nullptr);
/// Four adjacent hidden lanes per thread. The model's four-stream geometry
/// emits HcInjectPartsVec4(hidden) partial sums per inject logit.
void HcMixEpilogueVec4(const float* xn, const float* gate,
                       const float* inject_w, float* mixed, float* inject,
                       std::uint32_t n_tokens, std::uint32_t hidden,
                       std::uint32_t streams, hipStream_t stream);
/// The vec4 epilogue over an F16 `xn` (the F16 mixer input route); the
/// four-stream geometry is the caller's contract. Non-null `mixed_half` /
/// `mixed_q8` also receive the mixed rows as F16 and in the W8A8 tiled Q8
/// layout (K = hidden).
/// `xn_pad` halves follow each `xn` norm row (see XnHalfPad in executor.cpp).
void HcMixEpilogueVec4F16(const __half* xn, const float* gate,
                          const float* inject_w, float* mixed,
                          __half* mixed_half, void* mixed_q8, float* inject,
                          std::uint32_t n_tokens, std::uint32_t hidden,
                          hipStream_t stream, std::size_t xn_pad = 0);

/// res[t][s][i] += block_out[t][i] * 2*sigmoid(inject[t][s] / streams), and
/// when `gamma` is non-null also the next mixer's grouped RMSNorm of the
/// updated residual into `xn`.
/// `inject` is [t][s][inject_parts] partial sums (1 part for a plain GEMM).
/// Concatenated decode requests retain scalar reduction with `decode=true`.
void HcCombine(float* res, const float* block_out, const float* inject,
               std::uint32_t inject_parts, const float* gamma, float* xn,
               std::uint32_t n_tokens, std::uint32_t hidden,
               std::uint32_t streams, float eps, hipStream_t stream,
               bool decode = false);
/// HcCombine writing the normalized output as F16, the width the next
/// mixer's projection and epilogue consume on the F16 mixer input route.
/// A non-null `xn_q8` also receives the norm quantized into the tiled Q8
/// layout (`Q8TiledBytes(n_tokens, streams * hidden)`) for the W8A8 down
/// projection; hidden must be a multiple of 32. A non-null `defer_w`
/// ([tokens][streams]) defers the residual update: res is left unchanged,
/// the stream weights land in defer_w, and true is returned. The update is
/// then owed by HcCombineMoeF16 (prior_out, prior_w) or HcApplyDeferred.
/// A deferring combine given `inject_w` also writes the next mixer's
/// inject partials to `inject_out` (see HcCombineMoeF16).
bool HcCombineF16(float* res, const float* block_out, const float* inject,
                  std::uint32_t inject_parts, const float* gamma, __half* xn,
                  void* xn_q8, std::uint32_t n_tokens, std::uint32_t hidden,
                  std::uint32_t streams, float eps, hipStream_t stream,
                  float* defer_w = nullptr, float* inject_out = nullptr,
                  const float* inject_w = nullptr, std::size_t xn_pad = 0);
/// HcCombine that also writes the norm's unpadded Q8_1 rows to `xn_q8`
/// (`qfn_mmq_q8_1_bytes(tokens, streams * hidden)`), byte-identical to
/// quantizing `xn` afterwards. False (nothing launched) without a gamma or
/// when hidden % 32 != 0.
bool HcCombineQ8_1(float* res, const float* block_out, const float* inject,
                   std::uint32_t inject_parts, const float* gamma, float* xn,
                   void* xn_q8, std::uint32_t n_tokens, std::uint32_t hidden,
                   std::uint32_t streams, float eps, hipStream_t stream);

/// Operands of HcMixQ8Fused: the decode combine HcCombineQ8_1 would run
/// (res, block_out, inject, gamma, xn, xn_q8), the next mixer's Q8_0
/// projections with its SiluScaleQ8_1 rows (lo, lo_q8 of `lo_q8_cols`), and
/// HcMixEpilogue's outputs; a null `inject_w` writes no inject partials.
struct HcFusedMix {
  const void* down;  ///< Q8_0 [rank][streams * hidden]
  const void* up;    ///< Q8_0 [streams * hidden][rank]
  float* res;
  const float* block_out;
  const float* inject;
  std::uint32_t inject_parts;
  const float* gamma;
  float* xn;
  void* xn_q8;
  float* lo;
  void* lo_q8;
  std::uint32_t lo_q8_cols;
  const float* inject_w;
  float* mixed;
  void* mixed_q8;     ///< optional Q8_1 rows of mixed
  float* inject_out;  ///< HcInjectParts(hidden) partials per logit
  std::uint32_t hidden;
  std::uint32_t streams;
  std::uint32_t rank;
  float eps;
  float scale;  ///< the SiLU input scale, 1 / streams
};
/// Device bytes of HcMixQ8Fused's counters and intermediates. Allocate them
/// zeroed once; every launch leaves its counters zero again, so captured
/// graphs replay it. Launches sharing one state must be stream-ordered.
std::size_t HcMixQ8FusedStateBytes();
/// A decode batch's (1..8 tokens) HcCombineQ8_1, down projection, SiLU
/// scale, up projection and HcMixEpilogue in one launch, byte for byte their
/// outputs (the up projection's gate rows are not stored). Only the model's
/// 4 x 2560 streams and rank 320; false, with nothing launched, otherwise.
bool HcMixQ8Fused(void* state, const HcFusedMix& mix, std::uint32_t n_tokens,
                  hipStream_t stream);
/// HcCombine writing the normalized output as F16, the width the next
/// mixer's projection and epilogue consume on the F16 mixer input route.
/// A non-null `xn_q8` also receives the norm quantized into the tiled Q8
/// Applies the residual update a deferring HcCombineF16 left out (four
/// streams), with the same arithmetic.
void HcApplyDeferred(float* res, const float* block_out, const float* w,
                     std::uint32_t n_tokens, std::uint32_t hidden,
                     hipStream_t stream);
/// HcCombineF16 with the MoE epilogue fused in: the block output is
/// MoeEpilogueVec4F16's result over `expert_out` ([tokens][used][hidden]
/// F16 rows), `weights`, the gated shared expert; it is formed in
/// registers and never written. Returns false (launching nothing) for a
/// geometry the fused kernel does not cover (four 2,560-wide streams).
/// A null gamma updates only the residual; otherwise xn_q8 is required.
/// A non-null `prior_out` first applies a deferred HcCombineF16 update
/// (its block output and `prior_w` stream weights). A non-null `inject_w`
/// (with gamma and `prior_out`) also writes the next mixer's inject partials
/// to `inject_out`, as HcMixF16Gemm would from the F16 norm; they may
/// replace this combine's own `inject` logits.
bool HcCombineMoeF16(
    float* res, const __half* expert_out, const float* weights,
    const float* shared_out, const float* gate, std::uint32_t gate_stride,
    std::uint32_t used, const float* inject, std::uint32_t inject_parts,
    const float* gamma, __half* xn, void* xn_q8, std::uint32_t n_tokens,
    std::uint32_t hidden, std::uint32_t streams, float eps, hipStream_t stream,
    const float* prior_out = nullptr, const float* prior_w = nullptr,
    float* inject_out = nullptr, const float* inject_w = nullptr,
    std::size_t xn_pad = 0, std::size_t expert_stride = 0);

/// x[i] = silu(x[i] * scale), in place over `count` floats.
void SiluScale(float* x, float scale, std::size_t count, hipStream_t stream);
/// SiluScale that also writes Q8_1 rows of `k_padded` floats per row
/// (k_padded >= k, both multiples of 32). False without a valid padding.
bool SiluScaleQ8_1(float* x, float scale, std::uint32_t rows, std::uint32_t k,
                   std::uint32_t k_padded, void* x_q8, hipStream_t stream);
/// gate[i] = silu(gate[i]) * up[i], in place in `gate`.
void Swiglu(float* gate, const float* up, std::size_t count,
            hipStream_t stream);
/// out[i] = silu(gate[i]) * up[i] as F16 (`count` elements).
void SwigluHalf(const float* gate, const float* up, __half* out,
                std::size_t count, hipStream_t stream);
/// silu(gate) * up over n_rows rows of k elements, written only into the
/// W8A8 tiled Q8 layout `out_q8`; false (nothing launched) unless k % 32 == 0.
bool SwigluQ8Tiled(const float* gate, const float* up, void* out_q8,
                   std::size_t n_rows, std::size_t k, hipStream_t stream);
/// x[i] *= sigmoid(g[i]).
void SigmoidMul(float* x, const float* g, std::size_t count,
                hipStream_t stream);
/// SigmoidMul that also writes x's unpadded Q8_1 rows; false (nothing
/// launched) unless count % 32 == 0.
bool SigmoidMulQ8_1(float* x, const float* g, std::size_t count, void* x_q8,
                    hipStream_t stream);

/// out[t][m] = sum_k W[m][k] * x[t][k] for F32/BF16/F16 weights; meant for
/// the narrow projections (routers, alpha/beta, indexer, inject) that the
/// quantized tier does not cover.
/// Converts `count` floats to BF16 (or F16) for a 16-bit hipBLAS GEMM.
void NarrowActivations(const float* x, void* out, bool bf16, std::size_t count,
                       hipStream_t stream);

/// Expands `count` Q8_0 weights (whole 32-element blocks) to F32.
void ExpandQ8_0(const void* q8, float* out, std::size_t count,
                hipStream_t stream);

/// W8A8 route for wide batches over Q8_0 weights: activations quantized per
/// 32-wide block into the tiled fragment layout (`Q8TiledBytes(batch, k)`
/// bytes, padded to the GEMM's 128-token macro tile), then an int8 WMMA
/// GEMM. out is [batch][m]. W8A8Gemm returns false, launching nothing, when
/// k is not a multiple of 32.
std::size_t Q8TiledBytes(std::size_t batch, std::size_t k);
void QuantizeQ8Tiled(const float* x, void* out, std::size_t batch,
                     std::size_t k, hipStream_t stream);
bool W8A8Gemm(const void* w, const void* x_tiled, float* out, std::size_t batch,
              std::size_t m, std::size_t k, hipStream_t stream);
/// Native wave64 launch, selected by W8A8Gemm for wide output projections.
void W8A8GemmWave64(const void* w, const void* x_tiled, float* out,
                    std::size_t batch, std::size_t m, std::size_t k,
                    hipStream_t stream);

/// Q8_0 HC down projection [rank,4*hidden], SiLU(x / 4), then F16 output.
/// Matches the separate operators' rounding. Supports at least 96 tokens.
bool HcDownF16Gemm(const void* w, const void* x_tiled, __half* out,
                   std::uint32_t n_tokens, std::uint32_t rank,
                   std::uint32_t hc_dim, hipStream_t stream);

/// Stacked Q8_0 QKV projection [(2*heads+4)*256,hidden], head normalization
/// and RoPE. Writes Q/gates in F32 and K/V caches in F16, preserving separate
/// rounding. Geometry: 24 or 16 query heads, two KV heads, 256 dimensions,
/// 64 rotary. Requires at least 1024 tokens; cache capacity must include
/// position + tokens.
bool AttentionF16Gemm(const void* weights, const __half* input,
                      const float* q_gamma, const float* k_gamma, float* query,
                      float* gate, __half* keys, __half* values,
                      std::uint32_t n_tokens, const std::uint32_t* position,
                      float theta, float eps, std::uint32_t heads,
                      std::uint32_t hidden, hipStream_t stream,
                      const qwen::vision::DeviceRope* rope = nullptr);

/// Exact Q8_0 HC up projection and F16-input mixer for 2560-hidden/rank-320
/// (Flash Next) and 2048-hidden/rank-256 (Qwen4-35B-A3B) geometries. Returns
/// false below 96 tokens or for other shapes. low_rank must not overlap
/// mixed_half; side outputs are optional.
/// `xn_pad` halves follow each `xn` norm row.
bool HcMixF16Gemm(const void* up, const __half* low_rank, const __half* xn,
                  const float* inject_w, float* mixed, __half* mixed_half,
                  void* mixed_q8, float* inject, std::uint32_t n_tokens,
                  std::uint32_t hidden, std::uint32_t rank, hipStream_t stream,
                  std::size_t xn_pad = 0);

/// F16 activation rows [batch][k], Q8_0 weights dequantized to F16 in LDS,
/// F32 accumulation. out is [batch][m]. Unsupported shapes launch nothing.
bool UnquantizedF16Gemm(const void* w, const __half* x, float* out,
                        std::size_t batch, std::size_t m, std::size_t k,
                        hipStream_t stream);
bool DenseF16Gemm(const void* w, const __half* x, float* out, std::size_t batch,
                  std::size_t m, std::size_t k, hipStream_t stream);
/// BF16 weight rows [m][k] times BF16 activation rows [batch][k] with one
/// F32 K16 chain per output, in K order for every token: a row's result does
/// not depend on its position in the batch (BlasLt::Gemm). out is [batch][m].
bool DenseBf16Gemm(const void* w, const void* x, float* out, std::size_t batch,
                   std::size_t m, std::size_t k, hipStream_t stream);

/// SSM Q8_0 projection fused with its four-tap convolution. Supports
/// [m=16384,k=2560,channels=10240] and at least 1024 tokens. qkvz retains
/// every Z row plus the QKV rows required for tile boundaries and rolling
/// history; other QKV rows are not written. convolved is [tokens][channels].
/// history is read only; pass convolved=true to GatedDeltaNet to consume
/// this result and update history. Speculative snapshots need all raw QKV
/// rows and must use DenseF16Gemm instead. Unsupported shapes launch nothing.
bool DenseF16SsmGemm(const void* w, const __half* x, const float* conv_w,
                     const float* history, float* qkvz, float* convolved,
                     std::uint32_t n_tokens, std::uint32_t m, std::uint32_t k,
                     std::uint32_t channels, std::uint32_t kernel,
                     hipStream_t stream
#ifdef GUFO_NPU
                     ,
                     std::uint32_t gpu_rows = 0
#endif
                     ,
                     hipStream_t z_stream = nullptr,
                     hipEvent_t z_start = nullptr);

/// Routed expert GEMMs. RoutedCompact sorts the (token, slot) assignments
/// by expert into `rows_token`/`rows_slot` (RoutedCompactRows(slots,
/// experts) entries, -1 for padding) with every bucket padded to 16 rows
/// (`pad_bounds`, experts + 1 entries) from the per-expert `counts`.
std::size_t RoutedCompactRows(std::size_t slots, std::size_t n_experts);
void RoutedCompact(const std::int32_t* ids, const std::uint32_t* counts,
                   std::int32_t* pad_bounds, std::int32_t* cursors,
                   std::int32_t* rows_token, std::int32_t* rows_slot,
                   std::uint32_t n_tokens, std::uint32_t k,
                   std::uint32_t n_experts, hipStream_t stream);

/// Routed expert GEMM on the F16 WMMA cores over F16 activation rows
/// `x` ([rows][k]): the weights are dequantized to F16 after the LDS read
/// and the whole K extent accumulates in F32. `tiles` (n_tiles entries)
/// packs each launched (expert, 48-row token tile) as expert | tile << 16,
/// so empty tiles cost nothing. Exactly one of `out` (F32) and `out_half`
/// (F16) receives the result; a non-null `swiglu_gate` (the gate
/// projection's F32 output over the same rows) turns it into
/// silu(gate) * result.
/// `tile_rows` is the token rows per tile the map was built with: 16 or 48,
/// or 64 for Q5_1/Q8_0/Q6_K.
/// Q4_K, Q5_K and Q6_K need k % 256 == 0, Q5_1 and Q8_0 k % 64 == 0; other
/// types and tile widths return false.
bool RoutedF16Gemm(const void* w, WeightType type, const __half* x,
                   const std::int32_t* tiles, std::uint32_t n_tiles,
                   std::uint32_t tile_rows, const std::int32_t* pad_bounds,
                   const std::int32_t* rows_in, const std::int32_t* rows_out,
                   const float* swiglu_gate, float* out, __half* out_half,
                   std::size_t m, std::size_t k, hipStream_t stream,
                   std::size_t out_stride = 0);

/// Paired Q4_K/Q5_K gate/up GEMM with SwiGLU and F16 output. Uses the same
/// routing layout as RoutedF16Gemm, with 64 or 128 token rows per tile. The two
/// projections share one launch and never materialize the gate output.
bool RoutedGatedF16Gemm(const void* gate, const void* up, WeightType type,
                        const __half* x, const std::int32_t* tiles,
                        std::uint32_t n_tiles, std::uint32_t tile_rows,
                        const std::int32_t* pad_bounds,
                        const std::int32_t* rows_in,
                        const std::int32_t* rows_out, __half* out,
                        std::size_t m, std::size_t k, hipStream_t stream);

/// F32/BF16/F16 projection in groups of up to eight token rows. Each token
/// keeps the same accumulation order at every batch width.
void SmallGemm(const void* w, WeightType type, const float* x, float* out,
               std::uint32_t n_tokens, std::uint32_t m, std::uint32_t k,
               hipStream_t stream);

/// PLE gate: for every stream s, sc = dot(key_n[t][s], query_n[t][s]) /
/// sqrt(hidden); gated[t][s][i] = value[t][i] * sigmoid(sgn(sc) *
/// sqrt(max(|sc|, 1e-6))).
void PleGate(const float* key_n, const float* query_n, const float* value,
             float* gated, std::uint32_t n_tokens, std::uint32_t hidden,
             std::uint32_t streams, hipStream_t stream);

/// Dilated depthwise causal conv over tokens with SiLU:
/// out[t][c] = silu(sum_k w[c*kernel+k] * in[t - (kernel-1-k)*dilation][c]),
/// where tokens before the chunk come from `history` ([hist][channels],
/// oldest first). `history` is then advanced past the chunk.
/// `snapshots`, when populated, receives the history as it stands after
/// each proper prefix: [n_tokens-1][hist][channels]. The full batch's
/// history remains in `history`.
void PleConv(const float* in, const float* w, float* history,
             float* history_scratch, float* out, RollbackRows snapshots,
             std::uint32_t n_tokens, std::uint32_t channels,
             std::uint32_t kernel, std::uint32_t dilation, hipStream_t stream);

/// res[t][c] += gated[t][c] + conv[t][c] over hc_dim channels.
void PleInject(float* res, const float* gated, const float* conv,
               std::size_t count, hipStream_t stream);

/// Gated DeltaNet over a chunk of tokens for one layer. Runs the causal
/// conv (with rolling `conv_state`, [kernel-1][channels]) and the recurrence
/// on `state` ([v_heads][d][d]) sequentially over tokens, parallel over heads
/// and value dims. `alpha_beta` holds both projections per token:
/// [t][alpha(v_heads) | beta(v_heads)]. Outputs the normalized,
/// sigmoid-gated attention rows [tokens][v_heads*d] ready for the output
/// projection.
/// `state_snapshots` ([n_tokens-1][v_heads*d*d]) and `conv_snapshots`
/// ([n_tokens-1][(kernel-1)*channels]), when populated, receive the state after
/// each proper prefix. The live state already holds the full batch.
/// Scratch: `conv_scratch` ((n_tokens + kernel) * channels), `qn`/`kn`
/// (n_tokens * k_heads * d), `raw` (n_tokens * v_heads * d).
/// `qkv` rows are `qkv_stride` floats apart and `z` rows `z_stride`, so a
/// stacked [qkv|z] projection feeds both without unpacking. A non-null
/// `out_q8` receives the rows quantized into the W8A8 tiled layout
/// (K = v_heads * d) instead of `out`. With null `out_q8`, a non-null
/// `out_half` receives F16 rows instead of `out`, and a non-null `out_q8_1`
/// also receives the F32 rows' unpadded Q8_1 rows. The epilogue, the reader
/// of `z`, waits for `z_ready` when it is set. Returns false when that wait
/// cannot be queued. `convolved`
/// consumes convolution rows already in conv_scratch; it requires null
/// speculative snapshots.
bool GatedDeltaNet(const float* qkv, std::uint32_t qkv_stride, const float* z,
                   std::uint32_t z_stride, const float* alpha_beta,
                   const float* conv_w, const float* a, const float* dt,
                   const float* norm_w, float* conv_state, float* conv_scratch,
                   float* qn, float* kn, float* raw, float* state, float* out,
                   void* out_q8, RollbackRows state_snapshots,
                   RollbackRows conv_snapshots, std::uint32_t n_tokens,
                   std::uint32_t k_heads, std::uint32_t v_heads,
                   std::uint32_t d, std::uint32_t kernel, bool row_split,
                   bool convolved, float eps, hipStream_t stream,
                   __half* out_half = nullptr, void* out_q8_1 = nullptr,
                   hipEvent_t z_ready = nullptr, float* chain = nullptr,
                   const std::uint32_t* chain_words = nullptr);

/// Private rows for one request in a decode batch. Scratch regions and all
/// recurrent/history/rollback buffers must be disjoint between requests.
struct GdnBatchItem {
  const float* qkv;
  const float* z;
  const float* alpha_beta;
  float* conv_state;
  float* conv_scratch;
  float* qn;
  float* kn;
  float* raw;
  float* state;
  float* out;
  RollbackRows state_snapshots;
  RollbackRows conv_snapshots;
  std::uint32_t n_tokens;
};

/// Runs the decode arithmetic for 1Ã¢â‚¬â€œ8 independent requests of 1Ã¢â‚¬â€œ8
/// rows, 128-wide heads and four convolution taps. `items` is
/// device-accessible; inactive requests are untouched. The caller zeros their
/// output rows.
bool GatedDeltaNetBatch(const GdnBatchItem* items, std::uint32_t count,
                        std::uint32_t max_tokens, std::uint32_t active,
                        std::uint32_t qkv_stride, std::uint32_t z_stride,
                        const float* conv_w, const float* a, const float* dt,
                        const float* norm_w, std::uint32_t k_heads,
                        std::uint32_t v_heads, float eps, hipStream_t stream);

/// Splits the interleaved [q|gate] projection (rows `qg_stride` apart) into
/// q [t][heads][d] and gate [t][heads*d]. With non-null `k`, the row
/// continues with k and v (`kv_width` each), copied out contiguously.
void UnpackQGate(const float* qg, std::uint32_t qg_stride, float* q,
                 float* gate, float* k, float* v, std::uint32_t n_tokens,
                 std::uint32_t heads, std::uint32_t d, std::uint32_t kv_width,
                 hipStream_t stream);

/// Unpacks a stacked Q/gate/K/V projection, normalizes and rotates Q/K,
/// and writes the F16 caches. Returns false for heads wider than 256.
bool PrepareAttention(const float* packed, std::uint32_t stride,
                      const float* q_gamma, const float* k_gamma, float* q,
                      float* gate, __half* k_cache, __half* v_cache,
                      std::uint32_t n_tokens, std::uint32_t heads,
                      std::uint32_t kv_heads, std::uint32_t d,
                      std::uint32_t rotary_dim, const std::uint32_t* start_pos,
                      float theta, float eps, hipStream_t stream,
                      const qwen::vision::DeviceRope* rope = nullptr,
                      bool prefill = false);

/// NEOX partial rotary on x [t][heads][d] at positions start_pos + t.
/// Positions are read from device memory (`start_pos` points at the
/// session's control block) so a captured decode graph replays at any
/// position.
void Rope(float* x, std::uint32_t n_tokens, std::uint32_t heads,
          std::uint32_t d, std::uint32_t rotary_dim,
          const std::uint32_t* start_pos, float theta, hipStream_t stream,
          const qwen::vision::DeviceRope* rope = nullptr);

/// Stores f32 rows into the f16 cache at positions start_pos + t:
/// cache[(start_pos + t)][row_dim].
void StoreKv(const float* src, __half* cache, std::uint32_t n_tokens,
             std::uint32_t row_dim, const std::uint32_t* start_pos,
             hipStream_t stream);
/// Stores raw indexer rows in a power-of-two ring of `capacity` rows.
void StoreRows(const float* src, float* dst, std::uint32_t n_tokens,
               std::uint32_t row_dim, const std::uint32_t* start_pos,
               std::uint32_t capacity, hipStream_t stream);

/// Pools raw indexer keys ([pos % capacity][dim] f32) of the blocks the batch
/// completes, [*first_block, (*start_pos + n_tokens) / ratio), into block
/// keys: mean over `ratio` positions, RMSNorm with gamma, rotary at the
/// block start position, then round once to F16 for scoring.
/// `grid_blocks` bounds how many blocks one launch
/// can pool (a device-side bound is not available at launch time).
void PoolIndexerBlocks(const float* raw_keys, const float* gamma,
                       __half* blocks, const std::uint32_t* first_block,
                       const std::uint32_t* start_pos, std::uint32_t n_tokens,
                       std::uint32_t grid_blocks, std::uint32_t ratio,
                       std::uint32_t dim, std::uint32_t rotary_dim, float theta,
                       float eps, std::uint32_t capacity, hipStream_t stream,
                       const qwen::vision::DeviceRope* rope = nullptr);

/// Per query t (position *start_pos + first_token + t): scores every
/// complete block below its own tail, keeps the `budget` highest, and
/// writes a visibility bitmap (`mask_words` uint32 per query, bit b = block
/// b visible). Every block is visible when the count fits the budget.
/// Queries retain F32 precision; pooled cache keys are F16. Scores
/// still accumulate in FP32. `scores` holds n_tokens * max_blocks floats
/// plus kSelectScoreExtraFloats (the matrix-core path's key magnitudes);
/// the selection equals the exact F32 scorer's for every batch width;
/// blocks past max_blocks are neither scored nor selected, whatever the
/// device position (`mask_words` * 32 must cover max_blocks).
/// `live_blocks`, when nonzero, bounds the complete blocks of the last
/// query (eager launches only: a captured graph must cover max_blocks).
inline constexpr std::size_t kSelectScoreExtraFloats = 128;
void SelectBlocks(const float* q, const __half* blocks, std::uint32_t* mask,
                  float* scores, std::uint32_t n_tokens,
                  const std::uint32_t* start_pos, std::uint32_t first_token,
                  std::uint32_t heads, std::uint32_t dim, std::uint32_t ratio,
                  std::uint32_t budget, std::uint32_t mask_words,
                  std::uint32_t max_blocks, hipStream_t stream,
                  std::uint32_t live_blocks = 0);

/// Per-token attention (decode and narrow batches). With `partials`
/// (n_tokens * heads * splits * (d + 2) floats) the key tiles are split
/// across `splits` blocks per row and merged in a second launch.
/// With `lists` (n_tokens * list_capacity entries), `counts` (n_tokens) and a
/// mask at ratio 4, each row's selected blocks are first compacted once into
/// `lists`; `list_capacity` is the selection budget (blocks per row). The
/// output is bitwise identical to the mask walk. Null lists use the mask walk.
/// `dense_extent` (tokens) is the block-budget boundary of the selection
/// policy (the indexer top-k): rows whose sweep stays inside it ignore the
/// mask and take the dense route, exactly like a mask-free call, so a batch
/// that crosses the boundary matches a run entirely below it token for token.
void Attention(const float* q, const __half* k_cache, const __half* v_cache,
               const std::uint32_t* mask, std::uint32_t mask_words, float* out,
               float* partials, std::uint32_t splits, std::uint32_t n_tokens,
               const std::uint32_t* start_pos, std::uint32_t heads,
               std::uint32_t kv_heads, std::uint32_t d, std::uint32_t ratio,
               hipStream_t stream, std::uint32_t* lists = nullptr,
               std::uint32_t* counts = nullptr, std::uint32_t list_capacity = 0,
               std::uint32_t dense_extent = 0);

/// Fused causal attention on the WMMA cores for wide batches: scores, online
/// softmax, PV and the sigmoid output gate in one launch. `mask` follows
/// Attention's block-selection contract (null for the dense window). Returns
/// false, launching nothing, when the geometry is not the model's 24 x 256
/// heads over two KV heads. `last_only` computes only the final dense query
/// tile, retaining its key sweep and leaving earlier output rows untouched.
bool WmmaCausalAttention(const float* q, const float* gate,
                         const __half* k_cache, const __half* v_cache,
                         const std::uint32_t* mask, std::uint32_t mask_words,
                         float* out, std::uint32_t n_tokens,
                         std::uint32_t start_pos, std::uint32_t heads,
                         std::uint32_t kv_heads, std::uint32_t d,
                         std::uint32_t ratio, hipStream_t stream,
                         bool last_only = false);

/// counts[e] = number of (token, slot) pairs routed to expert e.
void ExpertCounts(const std::int32_t* ids, std::uint32_t* counts,
                  std::uint32_t n_tokens, std::uint32_t n_experts,
                  std::uint32_t k, hipStream_t stream);

/// Moves every assignment whose expert holds under a tenth of the busiest
/// expert's count to the busiest expert with weight 0, so the tile map, the
/// compaction and the epilogue stay consistent and the cold expert's weights
/// are never fetched. Counts must then be recomputed from the moved ids.
void MoeSkipTail(std::int32_t* ids, float* weights, const std::uint32_t* counts,
                 std::uint32_t n_tokens, std::uint32_t n_experts,
                 std::uint32_t k, hipStream_t stream);

/// Softmax over `n_experts` logits per token (rows `stride` apart), top-k
/// selection, renormalized weights. ids [t][k] int32, weights [t][k] f32.
void RouterTopK(const float* logits, std::uint32_t stride, std::int32_t* ids,
                float* weights, std::uint32_t n_tokens, std::uint32_t n_experts,
                std::uint32_t k, hipStream_t stream);
/// Bytes of the zeroed device state RouterFused's `state` points to.
std::size_t RouterFusedStateBytes();
/// One to eight rows of the router projection and its top-k in one launch;
/// logits are [tokens][m] with the first n_experts columns softmaxed.
/// False (nothing launched) when the shape or weight type is not covered.
bool RouterFused(const void* w, WeightType type, const float* x, float* logits,
                 std::uint32_t tokens, std::uint32_t m, std::uint32_t k,
                 std::int32_t* ids, float* weights, std::uint32_t n_experts,
                 std::uint32_t top_k, void* state, hipStream_t stream);

/// out[t][i] = sum_s weights[t][s] * expert_out[t*k + s][i]
///           + sigmoid(gate[t * gate_stride]) * shared[t][i].
void MoeEpilogue(const float* expert_out, const float* weights,
                 const float* shared, const float* gate,
                 std::uint32_t gate_stride, float* out, std::uint32_t n_tokens,
                 std::uint32_t k, std::uint32_t dim, hipStream_t stream);
/// Same contract, four adjacent lanes per thread (`dim % 4 == 0`, else the
/// scalar kernel runs).
void MoeEpilogueVec4(const float* expert_out, const float* weights,
                     const float* shared, const float* gate,
                     std::uint32_t gate_stride, float* out,
                     std::uint32_t n_tokens, std::uint32_t k, std::uint32_t dim,
                     hipStream_t stream);
/// MoeEpilogueVec4 over F16 expert rows.
void MoeEpilogueVec4F16(const __half* expert_out, const float* weights,
                        const float* shared, const float* gate,
                        std::uint32_t gate_stride, float* out,
                        std::uint32_t n_tokens, std::uint32_t k,
                        std::uint32_t dim, hipStream_t stream,
                        std::size_t expert_stride = 0);

/// dst[t] = *row < 0 ? alt[t] : base[*row + t] (rows of `width` floats).
void MtpHidden(const float* base, const float* alt, const std::int32_t* row,
               float* dst, std::uint32_t n_tokens, std::uint32_t width,
               hipStream_t stream);

/// Width of the MTP hidden row the fused norm below covers (hc_dim = hc_count
/// * hidden for the HC trunk). gfx1151 Qwen4-35B-A3B: 4 * 2048 = 8192.
inline constexpr std::uint32_t kMtpHiddenNormDim = 8192;

/// dst[t] = RmsNorm(*row < 0 ? alt[t] : base[*row + t], gamma) over
/// kMtpHiddenNormDim floats, gamma indexed from 0 (groups = 1). Fuses MtpHidden
/// row-select with the RMS-norm the MTP predictor applies to its hidden input;
/// bit-identical to MtpHidden followed by RmsNormRows(..., groups=1) but skips
/// the intermediate copy. Reads `row` on the device every launch (graph-safe).
void MtpHiddenNorm(const float* base, const float* alt, const std::int32_t* row,
                   const float* gamma, float* dst, std::uint32_t n_tokens,
                   float eps, hipStream_t stream);

/// Add the projected embedding once to each projected hidden branch.
void MtpAddEmbedding(const float* embedding, float* residual,
                     std::uint32_t n_tokens, std::uint32_t hidden,
                     std::uint32_t streams, hipStream_t stream);

inline constexpr std::uint32_t kArgmaxParts = 64;
struct ArgmaxCandidate {
  float value;
  std::int32_t index;
};
/// Full-vocabulary argmax into out[t], with the lowest index winning ties.
/// Matches std::max_element, including NaNs. Scratch holds
/// n_tokens * kArgmaxParts candidates.
void Argmax(const float* logits, ArgmaxCandidate* scratch, std::int32_t* out,
            std::uint32_t n_tokens, std::uint32_t vocab, hipStream_t stream);
/// row[1] = float bits of softmax(logits)[row[0]] over `vocab` entries.
void ArgmaxConfidence(const float* logits, std::int32_t* row,
                      std::uint32_t vocab, hipStream_t stream);

/// Gather selected IDs and their original logits from independent rows.
/// The caller checks finite values only for the verification prefix it visits.
// Sorted sparse histories, one per verification row. Penalty arithmetic is
// FP64, matching SamplerState; output values remain the original logits.
struct GreedyPenaltyRows {
  const sampling::TokenPenalty* penalties;
  std::uint32_t offsets[8]{};
};
struct PenaltyArgmaxCandidate {
  double value;
  std::int32_t index;
};
void PenalizedArgmax(const float* logits, GreedyPenaltyRows penalties,
                     float repeat, float frequency, float presence,
                     PenaltyArgmaxCandidate* partial, ArgmaxCandidate* out,
                     std::uint32_t rows, std::uint32_t vocab,
                     hipStream_t stream);

void GatherArgmaxCandidates(const float* logits, const std::uint32_t* ids,
                            ArgmaxCandidate* out, std::uint32_t rows,
                            std::uint32_t vocab, hipStream_t stream);

/// logits[ids[i]] = scores[i] for i < n: the exact rescores of the screened
/// picks land in the row the selection and confidence kernels read.
void ScatterLogits(float* logits, const std::uint32_t* ids, const float* scores,
                   std::uint32_t n, hipStream_t stream);

/// cap[0] = min(scores[0..n)) - 1: the highest value an unscreened proxy
/// logit may hold without outranking a screened row's exact rescore.
void ScreenCap(const float* scores, std::uint32_t n, float* cap,
               hipStream_t stream);

/// logits[i] = min(logits[i], cap[0]) for i < n.
void CapLogits(float* logits, std::uint32_t n, const float* cap,
               hipStream_t stream);

/// Draft logits of empty table slots (table[i] < 0) become -infinity.
void MaskDraftLogits(float* logits, const std::int32_t* table, std::uint32_t n,
                     hipStream_t stream);

/// Full-vocabulary logits to the small-head layout, in place: row
/// prefix + i becomes logits[table[i]], or -infinity for an empty slot
/// (table[i] < 0). n is at most 1024 (one block).
void GatherDraftLogits(float* logits, const std::int32_t* table,
                       std::uint32_t prefix, std::uint32_t n,
                       hipStream_t stream);

/// Draft head rows back to token IDs: ids[i] >= prefix (a row of the
/// table_rows-row table) becomes table[ids[i] - prefix]; prefix rows are
/// already token IDs. A row past the table becomes UINT32_MAX, as an empty
/// slot (-1) does.
void RemapDraftIds(std::uint32_t* ids, std::uint32_t n, std::uint32_t prefix,
                   const std::int32_t* table, std::uint32_t table_rows,
                   hipStream_t stream);

/// Number of IDs in each of the two selection buffers.
std::uint32_t MtpCandidateWorkspaceSize(std::uint32_t vocab);

/// Exact MTP top-64 selection, descending score with lowest-token-ID ties.
/// Nonfinite scores become -infinity. Both ID buffers have room for
/// MtpCandidateWorkspaceSize(vocab); scores receives min(vocab, 64) values.
/// Scores may reuse the ID workspace starting at offset 64.
/// All candidate operations are graph-safe.
void MtpTopCandidates(const float* logits, std::uint32_t* ids,
                      std::uint32_t* scratch_ids, float* scores,
                      std::uint32_t vocab, hipStream_t stream);

/// Loop-adapter helpers (loop_adapter.hpp). All graph-safe elementwise ops.
/// Entry norm into the packed GEMM input [t][2*hc]: cat[t][0:hc] =
/// GroupedNorm(m_prev) (the delta GEMM reads it plain),
/// cat[t][hc:2hc] = GroupedNorm(anchor); scale[t][s] rescales the normed
/// m_prev half into the s_hat combine term (mul_ref_rms anchor RMS, or
/// rms_match divided by its own RMS).
void LoopEntryNorm(const float* m_prev, const float* norm_s,
                   const float* anchor, const float* norm_a, float* cat,
                   float* scale, std::uint32_t n, std::uint32_t hc_dim,
                   std::uint32_t streams, float eps,
                   std::uint32_t s_hat_rms_match, hipStream_t stream);
/// y[t][r] *= gate[r] * (alpha / rank) for loop pass `pass`; null gates use
/// the static scale (coda pairs).
void LoopRankGate(float* y, const float* gates, std::uint32_t pass,
                  std::uint32_t n, hipStream_t stream);
/// dst[t][i] += src[t][i] over n rows of `rows` floats; `dst_row_stride`
/// may exceed `rows` (projections stacked in one buffer).
void LoopAddInto(float* dst, const float* src, std::uint32_t n,
                 std::uint32_t rows, std::uint32_t dst_row_stride,
                 hipStream_t stream);
/// Loop entry: out = anchor + gs * (ns * scale - anchor) + gm * delta, with
/// the plain normed ns from LoopEntryNorm and the per-(token, stream)
/// s_hat scale; gs/gm indexed [(pass - 1) * hc_dim + i].
void LoopEntryOut(const float* anchor, const float* ns, const float* delta,
                  const float* scale, const float* gs, const float* gm,
                  float* out, std::uint32_t n, std::uint32_t hc_dim,
                  std::uint32_t streams, std::uint32_t pass,
                  hipStream_t stream);
/// RMS-matches each (token, stream) row of dst to ref in place
/// (delta_rms_match entry/mixer deltas).
void LoopRmsMatch(float* dst, const float* ref, std::uint32_t n,
                  std::uint32_t hc_dim, std::uint32_t streams, float eps,
                  hipStream_t stream);
/// Loop mixer: out = x * (1 + dk) + g * delta, g/dk indexed
/// [(pass - 1) * kCoreSteps * hc_dim + step * hc_dim + i]. In-place safe.
void LoopMixerOut(const float* x, const float* delta, const float* g,
                  const float* dk, float* out, std::uint32_t n,
                  std::uint32_t step, std::uint32_t hc_dim,
                  std::uint32_t core_steps, std::uint32_t pass,
                  hipStream_t stream);
/// Copies n rows of hc_dim floats (anchor / m_prev snapshots).
void LoopCopyRows(const float* src, float* dst, std::uint32_t n,
                  std::uint32_t hc_dim, hipStream_t stream);

/// Loop4-HC v3.0 bridges (loop4hc.hpp). Depth attention over the candidate
/// set (x plus `num_prev` previous-pass rows `slot_stride` floats apart):
/// per (token, stream), q and k come from the unweighted RMS-normed rows
/// projected by q_proj/k_proj [stream][dim][64], logits add `slot_bias`
/// rows (kMaxSlots per pass, host-offset), the softmax blends the
/// RMS-matched candidates into `tilde` (row stride hc_dim), and the
/// low-rank GEMM input `cat` (row stride `cat_stride`) receives
/// norm(s_tilde) * norm; a non-null `norm2` also appends norm(x) * norm2
/// at column offset hc_dim (the entry's packed two-norm input). All
/// graph-safe.
void Loop4Bridge(const float* x, const float* taps, float* cat, float* tilde,
                 std::uint32_t cat_stride, std::uint32_t num_prev,
                 std::uint32_t slot_stride, const float* q_proj,
                 const float* k_proj, const float* q_horizon,
                 const float* slot_bias, const float* norm, const float* norm2,
                 std::uint32_t n, std::uint32_t hc_dim, std::uint32_t streams,
                 float eps, hipStream_t stream);
/// Loop4 entry/mixer output: out = x + g1 * (tilde - x) + g2 * delta, with
/// g1/g2 rows [streams][dim] (g_open/g_state and g_mix/gamma, host-offset
/// per pass). In-place safe in x. Graph-safe.
void Loop4Out(const float* x, const float* tilde, const float* delta,
              const float* g1, const float* g2, float* out, std::uint32_t n,
              std::uint32_t hc_dim, std::uint32_t streams, hipStream_t stream);

}  // namespace gufo::models::qwen38_flash_next::rocm

#endif  // GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_KERNELS_HPP_
