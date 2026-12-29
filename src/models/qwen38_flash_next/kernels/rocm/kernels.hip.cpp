#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>

#include <cmath>
#include <cstdint>
#include <hipcub/block/block_radix_sort.hpp>
#include <stdexcept>
#include <type_traits>

#include "src/models/qwen38_flash_next/loop_adapter.hpp"
#include "src/models/qwen38_flash_next/mtp_sampling.hpp"
#ifdef GUFO_NPU
#include "src/models/qwen38_flash_next/npu/linear_z_geometry.hpp"
#endif

// HIP kernels follow the layouts and operator formulas in reference.cpp.

namespace gufo::models::qwen38_flash_next::rocm {
namespace {

constexpr unsigned kThreads = 256;

__device__ __forceinline__ float SigmoidF(float x) {
  return 1.0f / (1.0f + __expf(-x));
}
__device__ __forceinline__ float SoftplusF(float x) {
  return x > 20.0f ? x : log1pf(__expf(x));
}
__device__ __forceinline__ float SiluF(float x) {
  return x * SigmoidF(x);
}
__device__ __forceinline__ float Bf16ToF32(std::uint16_t h) {
  return __uint_as_float(static_cast<std::uint32_t>(h) << 16);
}

/// Lane i receives lane (i ^ offset)'s value, as XorLane(v, offset) does
/// across a wave32. On gfx1151 it is a DPP row_xmask (offsets below 16) or
/// v_permlanex16 (16): a register move instead of an LDS crossbar round trip
/// (ds_bpermute). Only the transport differs, so reductions stay bitwise;
/// every lane must be active, as the shuffle's callers already require.
/// The fetch-inactive bit says the swap never reads the old value, so the
/// compiler drops the register copy that used to precede it.
__device__ __forceinline__ int XorLane(int v, int offset) {
#if defined(__gfx1151__)
  switch (offset) {
    case 1:
      return __builtin_amdgcn_update_dpp(0, v, 0x161, 0xF, 0xF, false);
    case 2:
      return __builtin_amdgcn_update_dpp(0, v, 0x162, 0xF, 0xF, false);
    case 4:
      return __builtin_amdgcn_update_dpp(0, v, 0x164, 0xF, 0xF, false);
    case 8:
      return __builtin_amdgcn_update_dpp(0, v, 0x168, 0xF, 0xF, false);
    case 16:
      return __builtin_amdgcn_permlanex16(0, v, 0x76543210, 0xfedcba98, true,
                                          false);
  }
#endif
  return __shfl_xor(v, offset);
}

__device__ __forceinline__ unsigned XorLane(unsigned v, int offset) {
  return static_cast<unsigned>(XorLane(static_cast<int>(v), offset));
}

__device__ __forceinline__ float XorLane(float v, int offset) {
  return __builtin_bit_cast(float, XorLane(__builtin_bit_cast(int, v), offset));
}

/// One block_q8_1 (mmq's decode activation format): d and the row sum, then
/// the 32 codes.
struct Q8_1Block {
  __half2 ds;
  std::int8_t qs[32];
};
static_assert(sizeof(Q8_1Block) == 36);

/// Keeps fast-math from folding a stored value's arithmetic into what
/// follows: the quantization must see exactly the float that was stored.
__device__ __forceinline__ float Materialize(float v) {
  asm volatile("" : "+v"(v));
  return v;
}

/// mmq's quantize_q8_1 for element `i` of contiguous rows (row width a
/// multiple of 32), byte for byte: lane i % 32 of an aligned 32-lane group
/// holds element i, and all 32 lanes call this together. A producer that
/// stores `v` and calls this saves the separate quantization launch while
/// handing the projection identical codes.
__device__ __forceinline__ void QuantizeQ8_1Lane(float v, void* y,
                                                 std::size_t i) {
  const float xi = Materialize(v);
  float amax = fabsf(xi);
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    amax = fmaxf(amax, XorLane(amax, offset));
  }
  const float d = amax / 127.0f;
  const std::int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
  // The block sum is d*sum(q), as in quantize_q8_1. The steps are spelled
  // out: after the divergent `q`, a `#pragma unroll` loop stays rolled and
  // dispatches XorLane's switch at run time, doubling HcCombineKernel.
  int sumq = q;
  sumq += XorLane(sumq, 16);
  sumq += XorLane(sumq, 8);
  sumq += XorLane(sumq, 4);
  sumq += XorLane(sumq, 2);
  sumq += XorLane(sumq, 1);
  Q8_1Block* blocks = static_cast<Q8_1Block*>(y);
  blocks[i / 32].qs[i % 32] = q;
  if (i % 32 == 0) {
    blocks[i / 32].ds = __floats2half2_rn(d, d * sumq);
  }
}

/// Reads element i of a Q8_0 / F32 / BF16 / F16 row.
__device__ __forceinline__ float RowElement(const void* row, WeightType type,
                                            std::uint32_t i) {
  switch (type) {
    case WeightType::kF32:
      return static_cast<const float*>(row)[i];
    case WeightType::kBF16:
      return Bf16ToF32(static_cast<const std::uint16_t*>(row)[i]);
    case WeightType::kF16:
      return __half2float(static_cast<const __half*>(row)[i]);
    case WeightType::kQ8_0: {
      const auto* blk = static_cast<const std::uint8_t*>(row) + (i / 32) * 34;
      const __half d = *reinterpret_cast<const __half*>(blk);
      const auto q = static_cast<const std::int8_t*>(
          static_cast<const void*>(blk + 2))[i % 32];
      return __half2float(d) * static_cast<float>(q);
    }
  }
  return 0.0f;
}

__device__ __forceinline__ std::size_t RowBytes(WeightType type,
                                                std::uint32_t k) {
  switch (type) {
    case WeightType::kF32:
      return static_cast<std::size_t>(k) * 4;
    case WeightType::kBF16:
    case WeightType::kF16:
      return static_cast<std::size_t>(k) * 2;
    case WeightType::kQ8_0:
      return static_cast<std::size_t>(k / 32) * 34;
  }
  return 0;
}

/// Sum over one wave; every lane receives the total. The wave-per-row
/// kernels split rows across lanes (gfx1151 runs wave32).
__device__ __forceinline__ float WaveSum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += XorLane(v, offset);
  }
  return v;
}

/// Block-wide sum over kThreads threads; every thread receives the total.
template<bool kOrdered = false>
__device__ float BlockSum(float v, float* shared) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += XorLane(v, offset);
  }
  const int lane = threadIdx.x % warpSize;
  const int warp = threadIdx.x / warpSize;
  __syncthreads();
  if (lane == 0) {
    shared[warp] = v;
  }
  __syncthreads();
  float total = 0.0f;
  for (int w = 0; w < static_cast<int>(blockDim.x / warpSize); ++w) {
    total += shared[w];
    if constexpr (kOrdered)
      total = Materialize(total);
  }
  return total;
}

__device__ float BlockMax(float v, float* shared) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = fmaxf(v, XorLane(v, offset));
  }
  const int lane = threadIdx.x % warpSize;
  const int warp = threadIdx.x / warpSize;
  __syncthreads();
  if (lane == 0) {
    shared[warp] = v;
  }
  __syncthreads();
  float total = -INFINITY;
  for (int w = 0; w < static_cast<int>(blockDim.x / warpSize); ++w) {
    total = fmaxf(total, shared[w]);
  }
  return total;
}

__global__ void EmbedKernel(const void* table, WeightType type,
                            const std::int32_t* tokens, float* res,
                            std::uint32_t hidden, std::uint32_t streams) {
  const std::uint32_t t = blockIdx.x;
  const auto* row = static_cast<const std::uint8_t*>(table) +
                    RowBytes(type, hidden) * tokens[t];
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    const float v = RowElement(row, type, i);
    for (std::uint32_t s = 0; s < streams; ++s) {
      res[(static_cast<std::size_t>(t) * streams + s) * hidden + i] = v;
    }
  }
}

__global__ void RmsNormKernel(const float* x, const float* gamma, float* out,
                              std::uint32_t group_dim, std::uint32_t groups,
                              float eps) {
  __shared__ float shared[32];
  const std::size_t row = blockIdx.x;
  const float* src = x + row * group_dim;
  float* dst = out + row * group_dim;
  float ss = 0.0f;
  for (std::uint32_t i = threadIdx.x; i < group_dim; i += blockDim.x) {
    ss += src[i] * src[i];
  }
  // Keep the cross-wave sum in source order across HIP compiler versions.
  ss = BlockSum<true>(ss, shared);
  const float scale = rsqrtf(ss / static_cast<float>(group_dim) + eps);
  // A grouped norm shares one gamma row across the groups of a token.
  const float* g =
      gamma == nullptr ? nullptr : gamma + (row % groups) * group_dim;
  for (std::uint32_t i = threadIdx.x; i < group_dim; i += blockDim.x) {
    dst[i] = src[i] * scale * (g != nullptr ? g[i] : 1.0f);
  }
}

/// grid (tokens, hidden chunks of kThreads): the stream loop stays inside
/// the thread. With `inject_w` every block also contributes its slice of the
/// inject dot products, written as partial sums [t][stream][chunk] that
/// HcCombine totals (a fixed-order reduction, so the result is stable).
/// `kStreams` fixes the stream count (0: the `streams` argument, up to 8) so
/// the stream loops unroll: every read is issued up front, the inject
/// weights before the `mixed` store, and the sums still run stream by
/// stream in order.
template<std::uint32_t kStreams>
__global__ void HcMixEpilogueKernel(const float* xn, const float* gate,
                                    const float* inject_w, float* mixed,
                                    float* inject, std::uint32_t hidden,
                                    std::uint32_t streams, void* mixed_q8) {
  constexpr std::uint32_t kMaxStreams = 8;
  constexpr std::uint32_t kSlots = kStreams != 0 ? kStreams : kMaxStreams;
  if constexpr (kStreams != 0) {
    streams = kStreams;
  }
  // Chunks vary fastest: consecutive blocks read one token's rows.
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const std::size_t hc_dim = static_cast<std::size_t>(streams) * hidden;
  const float* x = xn + static_cast<std::size_t>(t) * hc_dim;
  const float* g = gate + static_cast<std::size_t>(t) * hc_dim;
  const bool live = i < hidden;
  float v[kSlots];
  float gv[kSlots];
#pragma unroll
  for (std::uint32_t s = 0; s < kSlots; ++s) {
    const std::size_t idx = static_cast<std::size_t>(s) * hidden + i;
    v[s] = live && s < streams ? x[idx] : 0.0f;
    gv[s] = live && s < streams ? g[idx] : 0.0f;
  }
  float wv[kSlots][kSlots];
#pragma unroll
  for (std::uint32_t o = 0; o < kSlots; ++o) {
#pragma unroll
    for (std::uint32_t s = 0; s < kSlots; ++s) {
      wv[o][s] =
          inject_w != nullptr && live && o < streams && s < streams
              ? inject_w[o * hc_dim + static_cast<std::size_t>(s) * hidden + i]
              : 0.0f;
    }
  }
  float acc = 0.0f;
#pragma unroll
  for (std::uint32_t s = 0; s < kSlots; ++s) {
    if (live && s < streams) {
      acc = Materialize(acc + v[s] * SigmoidF(gv[s]));
    }
  }
  if (live) {
    const float out = acc / static_cast<float>(streams);
    mixed[static_cast<std::size_t>(t) * hidden + i] = out;
    // hidden % 32 == 0, so whole 32-lane groups take this branch together.
    if (mixed_q8 != nullptr) {
      QuantizeQ8_1Lane(out, mixed_q8, static_cast<std::size_t>(t) * hidden + i);
    }
  }
  if (inject_w == nullptr) {
    return;
  }
  // All inject dots reduce through one shared pass: wave sums first, then
  // one thread per logit totals the waves.
  __shared__ float partial[kMaxStreams][kThreads / 32];
  const std::uint32_t lane = threadIdx.x % warpSize;
  const std::uint32_t wave = threadIdx.x / warpSize;
#pragma unroll
  for (std::uint32_t o = 0; o < kSlots; ++o) {
    if (o >= streams) {
      break;
    }
    float dot = 0.0f;
    if (live) {
#pragma unroll
      for (std::uint32_t s = 0; s < kSlots; ++s) {
        if (s < streams) {
          dot = Materialize(dot + wv[o][s] * v[s]);
        }
      }
    }
    dot = WaveSum(dot);
    if (lane == 0) {
      partial[o][wave] = dot;
    }
  }
  __syncthreads();
  if (threadIdx.x < streams) {
    float total = 0.0f;
    for (std::uint32_t w = 0; w < blockDim.x / warpSize; ++w) {
      total += partial[threadIdx.x][w];
    }
    inject[(static_cast<std::size_t>(t) * streams + threadIdx.x) * gridDim.x +
           blockIdx.x] = total;
  }
}

/// Four adjacent hidden lanes per thread. This keeps the stream arithmetic in
/// registers while cutting the number of blocks and inject partials by almost
/// four for the model's 2,560-wide, four-stream rows.
__device__ __forceinline__ float4 Load4(const float* p) {
  return *reinterpret_cast<const float4*>(p);
}
__device__ __forceinline__ float4 Load4(const __half* p) {
  const auto packed = *reinterpret_cast<const __half2*>(p);
  const auto packed_hi = *reinterpret_cast<const __half2*>(p + 2);
  const float2 lo = __half22float2(packed);
  const float2 hi = __half22float2(packed_hi);
  return float4{lo.x, lo.y, hi.x, hi.y};
}

template<typename XnT>
__global__ void HcMixEpilogueVec4Kernel(const XnT* xn, const float* gate,
                                        const float* inject_w, float* mixed,
                                        float* inject, std::uint32_t hidden,
                                        std::size_t xn_pad = 0) {
  constexpr std::uint32_t kStreams = 4;
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
  const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;
  const XnT* x = xn + static_cast<std::size_t>(t) * (hc_dim + xn_pad);
  float4 v[kStreams];
  float4 acc{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
  for (std::uint32_t s = 0; s < kStreams; ++s) {
    const std::size_t idx = static_cast<std::size_t>(s) * hidden + i;
    v[s] = i < hidden ? Load4(x + idx) : float4{0.0F, 0.0F, 0.0F, 0.0F};
    if (i < hidden) {
      const float4 g = *reinterpret_cast<const float4*>(
          gate + static_cast<std::size_t>(t) * hc_dim + idx);
      acc.x += v[s].x * SigmoidF(g.x);
      acc.y += v[s].y * SigmoidF(g.y);
      acc.z += v[s].z * SigmoidF(g.z);
      acc.w += v[s].w * SigmoidF(g.w);
    }
  }
  if (i < hidden) {
    constexpr float kInvStreams = 1.0F / static_cast<float>(kStreams);
    acc.x *= kInvStreams;
    acc.y *= kInvStreams;
    acc.z *= kInvStreams;
    acc.w *= kInvStreams;
    *reinterpret_cast<float4*>(mixed + static_cast<std::size_t>(t) * hidden +
                               i) = acc;
  }
  if (inject_w == nullptr) {
    return;
  }
  __shared__ float partial[kStreams][kThreads / 32];
  const std::uint32_t lane = threadIdx.x % warpSize;
  const std::uint32_t wave = threadIdx.x / warpSize;
#pragma unroll
  for (std::uint32_t o = 0; o < kStreams; ++o) {
    const float* w = inject_w + static_cast<std::size_t>(o) * hc_dim;
    float dot = 0.0F;
    if (i < hidden) {
#pragma unroll
      for (std::uint32_t s = 0; s < kStreams; ++s) {
        const float4 q = *reinterpret_cast<const float4*>(
            w + static_cast<std::size_t>(s) * hidden + i);
        dot += q.x * v[s].x;
        dot += q.y * v[s].y;
        dot += q.z * v[s].z;
        dot += q.w * v[s].w;
      }
    }
    dot = WaveSum(dot);
    if (lane == 0) {
      partial[o][wave] = dot;
    }
  }
  __syncthreads();
  if (threadIdx.x < kStreams) {
    float total = 0.0F;
    for (std::uint32_t w = 0; w < blockDim.x / warpSize; ++w) {
      total += partial[threadIdx.x][w];
    }
    inject[(static_cast<std::size_t>(t) * kStreams + threadIdx.x) * gridDim.x +
           blockIdx.x] = total;
  }
}

/// The W8A8 GEMM's activation tiles: 16 tokens x one 32-wide K block,
/// codes in fragment order (two 256-byte halves of 16 tokens x 16 codes)
/// followed by the sixteen per-token scales.
constexpr std::size_t kQ8ActTileTokens = 16;
constexpr std::size_t kQ8ActTileBytes = 576;
constexpr std::size_t kQ8ActScaleOffset = 512;
__device__ __forceinline__ std::int8_t* Q8ActTile(void* base,
                                                  std::size_t num_blocks,
                                                  std::size_t tt,
                                                  std::size_t kb) {
  return static_cast<std::int8_t*>(base) +
         (((tt * num_blocks) + kb) * kQ8ActTileBytes);
}

/// One token per block keeps independent rows in flight. The FP32 mixed
/// row, optional F16/Q8 projection inputs and inject partials share one
/// read of the four residual streams. Grid: (inject parts, tokens).
template<bool kMix = true>
__global__ void HcMixEpilogueF16Kernel(const __half* xn, const float* gate,
                                       const float* inject_w, float* mixed,
                                       __half* mixed_half, void* mixed_q8,
                                       float* inject, std::uint32_t hidden,
                                       std::size_t xn_pad = 0) {
  constexpr std::uint32_t kStreams = 4;
  const std::uint32_t part = blockIdx.x;
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t i = (part * blockDim.x + threadIdx.x) * 4;
  const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;
  const bool live = i < hidden;
  float4 wq[kStreams][kStreams];
#pragma unroll
  for (std::uint32_t o = 0; o < kStreams; ++o) {
#pragma unroll
    for (std::uint32_t s = 0; s < kStreams; ++s) {
      wq[o][s] = live && inject_w != nullptr
                     ? *reinterpret_cast<const float4*>(
                           inject_w + (static_cast<std::size_t>(o) * hc_dim) +
                           (static_cast<std::size_t>(s) * hidden) + i)
                     : float4{0.0F, 0.0F, 0.0F, 0.0F};
    }
  }
  __shared__ float partial[kStreams][kThreads / 32];
  const std::uint32_t lane = threadIdx.x % warpSize;
  const std::uint32_t wave = threadIdx.x / warpSize;
  constexpr float kInvStreams = 1.0F / static_cast<float>(kStreams);
  float4 v[kStreams];
  float4 acc{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
  for (std::uint32_t s = 0; s < kStreams; ++s) {
    const std::size_t idx = (static_cast<std::size_t>(t) * hc_dim) +
                            (static_cast<std::size_t>(s) * hidden) + i;
    v[s] = live ? Load4(xn + idx + static_cast<std::size_t>(t) * xn_pad)
                : float4{0.0F, 0.0F, 0.0F, 0.0F};
    if (kMix && live) {
      const float4 g = *reinterpret_cast<const float4*>(gate + idx);
      acc.x += v[s].x * SigmoidF(g.x);
      acc.y += v[s].y * SigmoidF(g.y);
      acc.z += v[s].z * SigmoidF(g.z);
      acc.w += v[s].w * SigmoidF(g.w);
    }
  }
  if (kMix && live) {
    acc.x *= kInvStreams;
    acc.y *= kInvStreams;
    acc.z *= kInvStreams;
    acc.w *= kInvStreams;
    *reinterpret_cast<float4*>(mixed + static_cast<std::size_t>(t) * hidden +
                               i) = acc;
    if (mixed_half != nullptr) {
      __half* out = mixed_half + (static_cast<std::size_t>(t) * hidden) + i;
      *reinterpret_cast<__half2*>(out) = __floats2half2_rn(acc.x, acc.y);
      *reinterpret_cast<__half2*>(out + 2) = __floats2half2_rn(acc.z, acc.w);
    }
  }
  if (kMix && mixed_q8 != nullptr) {
    // Eight lanes hold one 32-wide block (every lane joins the reduction).
    float max_abs = fmaxf(fmaxf(fabsf(acc.x), fabsf(acc.y)),
                          fmaxf(fabsf(acc.z), fabsf(acc.w)));
    for (int off = 4; off > 0; off >>= 1) {
      max_abs = fmaxf(max_abs, XorLane(max_abs, off));
    }
    if (live) {
      const float d = max_abs / 127.0F;
      const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
      const auto q0 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
          static_cast<std::int8_t>(roundf(acc.x * id))));
      const auto q1 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
          static_cast<std::int8_t>(roundf(acc.y * id))));
      const auto q2 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
          static_cast<std::int8_t>(roundf(acc.z * id))));
      const auto q3 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
          static_cast<std::int8_t>(roundf(acc.w * id))));
      const std::size_t kb = i / 32;
      const std::uint32_t pos = i % 32;  // 0, 4, ..., 28
      std::int8_t* tile =
          Q8ActTile(mixed_q8, hidden / 32, t / kQ8ActTileTokens, kb);
      const std::size_t tl = t % kQ8ActTileTokens;
      *reinterpret_cast<std::uint32_t*>(tile + ((pos >> 4u) * 256) + (tl * 16) +
                                        (pos & 15u)) =
          q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
      if (pos == 0) {
        *reinterpret_cast<float*>(tile + kQ8ActScaleOffset +
                                  (tl * sizeof(float))) = d;
      }
    }
  }
  if (inject_w == nullptr) {
    return;
  }
#pragma unroll
  for (std::uint32_t o = 0; o < kStreams; ++o) {
    // HcInjectPart's order, pinned: one product, then FMAs in stream and
    // component order. A plain `dot +=` chain is contracted and reassociated
    // differently per instantiation under fast-math, so a short prefill
    // pass (this epilogue) and a wide one (the combine's fused partials)
    // gave the same token different inject logits in the last bit.
    float dot = __fmul_rn(wq[o][0].x, v[0].x);
    dot = __fmaf_rn(wq[o][0].y, v[0].y, dot);
    dot = __fmaf_rn(wq[o][0].z, v[0].z, dot);
    dot = __fmaf_rn(wq[o][0].w, v[0].w, dot);
#pragma unroll
    for (std::uint32_t s = 1; s < kStreams; ++s) {
      dot = __fmaf_rn(wq[o][s].x, v[s].x, dot);
      dot = __fmaf_rn(wq[o][s].y, v[s].y, dot);
      dot = __fmaf_rn(wq[o][s].z, v[s].z, dot);
      dot = __fmaf_rn(wq[o][s].w, v[s].w, dot);
    }
    dot = WaveSum(dot);
    if (lane == 0) {
      partial[o][wave] = dot;
    }
  }

  __syncthreads();
  if (threadIdx.x < kStreams) {
    float total = 0.0F;
    for (std::uint32_t w = 0; w < kThreads / 32; ++w) {
      total = __fadd_rn(total, partial[threadIdx.x][w]);
    }
    inject[(static_cast<std::size_t>(t) * kStreams + threadIdx.x) * gridDim.x +
           part] = total;
  }
}

/// grid (tokens, streams): one block owns one residual stream, so the
/// grouped norm of the next mixer reduces over exactly its own elements.
/// `XnT` is float for the reference route and __half for the F16 mixer
/// input route; a non-null `xn_q8` also receives the norm quantized into
/// the tiled Q8 layout (hidden % 32 == 0) for the W8A8 down projection, and
/// a non-null `xn_q8_1` receives its unpadded Q8_1 rows.
template<typename XnT>
__global__ void HcCombineKernel(float* res, const float* block_out,
                                const float* inject, std::uint32_t inject_parts,
                                const float* gamma, XnT* xn, void* xn_q8,
                                std::uint32_t hidden, std::uint32_t streams,
                                float eps, void* xn_q8_1) {
  __shared__ float shared[32];
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t s = blockIdx.y;
  float logit = 0.0f;
  for (std::uint32_t p = 0; p < inject_parts; ++p) {
    logit +=
        inject[(static_cast<std::size_t>(t) * streams + s) * inject_parts + p];
  }
  const float w = 2.0f * SigmoidF(logit / static_cast<float>(streams));
  const std::size_t base = (static_cast<std::size_t>(t) * streams + s) * hidden;
  float* dst = res + base;
  const float* src = block_out + static_cast<std::size_t>(t) * hidden;
  float ss = 0.0f;
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    const float v = dst[i] + src[i] * w;
    dst[i] = v;
    ss += v * v;
  }
  if (gamma == nullptr) {
    return;
  }
  // Keep the residual RMS reduction in source order across HIP compilers.
  ss = BlockSum<true>(ss, shared);
  const float scale = rsqrtf(ss / static_cast<float>(hidden) + eps);
  const float* g = gamma + static_cast<std::size_t>(s) * hidden;
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    const float v = dst[i] * scale * g[i];
    xn[base + i] = static_cast<XnT>(v);
    if (xn_q8_1 != nullptr) {
      QuantizeQ8_1Lane(v, xn_q8_1, base + i);
    }
    if (xn_q8 != nullptr) {
      // A wave holds one 32-wide block of the row per iteration: quantize
      // it for the next mixer's W8A8 down projection, K = streams * hidden.
      float max_abs = fabsf(v);
      for (int off = 16; off > 0; off >>= 1) {
        max_abs = fmaxf(max_abs, XorLane(max_abs, off));
      }
      const float d = max_abs / 127.0F;
      const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
      const auto q = static_cast<std::int8_t>(roundf(v * id));
      const std::size_t num_blocks =
          (static_cast<std::size_t>(streams) * hidden) / 32;
      const std::size_t kb = (static_cast<std::size_t>(s) * hidden + i) / 32;
      const std::size_t lane = threadIdx.x & 31u;
      std::int8_t* tile =
          Q8ActTile(xn_q8, num_blocks, t / kQ8ActTileTokens, kb);
      const std::size_t tl = t % kQ8ActTileTokens;
      tile[((lane >> 4u) * 256) + (tl * 16) + (lane & 15u)] = q;
      if (lane == 0) {
        *reinterpret_cast<float*>(tile + kQ8ActScaleOffset +
                                  (tl * sizeof(float))) = d;
      }
    }
  }
}

/// Writes inject partial `part` of token t (HcMixEpilogueF16Kernel<false>'s
/// grid (part, t)): `xh` holds this thread's four F16-rounded norm streams
/// at element (part * kThreads + threadIdx.x) * 4, zero past the row.
/// Reuses `shared` behind a barrier.
__device__ __forceinline__ void HcInjectPart(
    const float4 (&xh)[4], const float* inject_w, float* inject,
    float (*shared)[8], std::uint32_t t, std::uint32_t part,
    std::uint32_t parts, std::uint32_t hidden, std::uint32_t tx = threadIdx.x,
    bool store = true) {
  constexpr std::uint32_t kStreams = 4;
  const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;
  const std::uint32_t i = (part * kThreads + tx) * 4;
  const bool live = i < hidden;
  const std::uint32_t lane = tx & 31u;
  const std::uint32_t wave = tx >> 5u;
  float dots[kStreams];
#pragma unroll
  for (std::uint32_t o = 0; o < kStreams; ++o) {
    float4 wq[kStreams];
#pragma unroll
    for (std::uint32_t s = 0; s < kStreams; ++s) {
      wq[s] = live ? *reinterpret_cast<const float4*>(
                         inject_w + (static_cast<std::size_t>(o) * hc_dim) +
                         (static_cast<std::size_t>(s) * hidden) + i)
                   : float4{0.0F, 0.0F, 0.0F, 0.0F};
    }
    // The separate kernel's sum from zero: one product, then FMAs in stream
    // and component order.
    float dot = __fmul_rn(wq[0].x, xh[0].x);
    dot = __fmaf_rn(wq[0].y, xh[0].y, dot);
    dot = __fmaf_rn(wq[0].z, xh[0].z, dot);
    dot = __fmaf_rn(wq[0].w, xh[0].w, dot);
#pragma unroll
    for (std::uint32_t s = 1; s < kStreams; ++s) {
      dot = __fmaf_rn(wq[s].x, xh[s].x, dot);
      dot = __fmaf_rn(wq[s].y, xh[s].y, dot);
      dot = __fmaf_rn(wq[s].z, xh[s].z, dot);
      dot = __fmaf_rn(wq[s].w, xh[s].w, dot);
    }
    dots[o] = WaveSum(dot);
  }
  __syncthreads();  // earlier readers of `shared`
  if (lane == 0) {
#pragma unroll
    for (std::uint32_t o = 0; o < kStreams; ++o)
      shared[o][wave] = dots[o];
  }
  __syncthreads();
  if (store && tx < kStreams) {
    float total = 0.0F;
    for (std::uint32_t q = 0; q < kThreads / 32; ++q) {
      total = __fadd_rn(total, shared[tx][q]);
    }
    inject[(static_cast<std::size_t>(t) * kStreams + tx) * parts + part] =
        total;
  }
}

/// HcCombineKernel over one token's whole hyper-connection row (all streams,
/// float4 lanes): a block owns streams * hidden elements in up to
/// kMaxChunks float4 per thread, keeps the updated residual in registers
/// between the two passes, reduces the four stream norms in one block
/// reduction, and quantizes each 32-wide block over its eight lanes with a
/// four-code store. Rows of four streams up to 2,560 wide.
template<typename XnT, bool kDefer = false, bool kInject = false,
         std::uint32_t kMaxChunks = 10, std::uint32_t kHalves = 1>
__global__ void HcCombineVec4Kernel(
    float* res, const float* block_out, const float* inject,
    std::uint32_t inject_parts, const float* gamma, XnT* xn, void* xn_q8,
    std::uint32_t hidden, float eps, float* defer_w, const float* inject_w,
    float* inject_out, std::uint32_t n_tokens, std::size_t xn_pad = 0) {
  constexpr std::uint32_t kStreams = 4;
  // kHalves tokens per block, one per 256-thread part, as in
  // HcCombineMoeF16Kernel: the parts share the gamma and inject reads.
  __shared__ float shared_parts[kHalves][kStreams][kThreads / 32];
  // The F16 norm row, regathered for the next mixer's inject partials.
  __shared__ __half2
      s_xn_parts[kHalves][kInject ? kMaxChunks * kThreads * 2 : 1];
  const std::uint32_t tx = threadIdx.x % kThreads;
  const std::uint32_t half = threadIdx.x / kThreads;
  auto& shared = shared_parts[half];
  auto& s_xn = s_xn_parts[half];
  const std::uint32_t t_raw = blockIdx.x * kHalves + half;
  const bool tok_live = t_raw < n_tokens;
  // A part past the last token reads that token and stores nothing.
  const std::uint32_t t = tok_live ? t_raw : n_tokens - 1;
  const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;
  const std::size_t limit = tok_live ? hc_dim : 0;
  float w[kStreams];
#pragma unroll
  for (std::uint32_t s = 0; s < kStreams; ++s) {
    // The partials in order from zero, pinned like InjectParts::Sum: every
    // instantiation (deferring, inject-writing, MoE-fused) must give a token
    // the same stream weights whichever pass route computes it.
    float logit = 0.0f;
    for (std::uint32_t p = 0; p < inject_parts; ++p) {
      logit = __fadd_rn(
          logit,
          inject[(static_cast<std::size_t>(t) * kStreams + s) * inject_parts +
                 p]);
    }
    w[s] = 2.0f * SigmoidF(logit / static_cast<float>(kStreams));
  }
  // A deferred update leaves the residual as it was and keeps the stream
  // weights; the next combine reapplies it (HcCombineMoeF16Kernel).
  if constexpr (kDefer) {
    if (tok_live && tx < kStreams) {
      defer_w[static_cast<std::size_t>(t) * kStreams + tx] = w[tx];
    }
  }
  float* dst = res + static_cast<std::size_t>(t) * hc_dim;
  const float* src = block_out + static_cast<std::size_t>(t) * hidden;
  const std::uint32_t chunks = static_cast<std::uint32_t>(hc_dim / 4);
  float4 v[kMaxChunks];
  float ss[kStreams] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
  for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
    const std::uint32_t e = (c * kThreads + tx) * 4;
    v[c] = float4{0.0F, 0.0F, 0.0F, 0.0F};
    if (e < limit) {
      const std::uint32_t s = e / hidden;
      const std::uint32_t i = e - (s * hidden);
      const float ws = w[s];
      const float4 r = *reinterpret_cast<const float4*>(dst + e);
      const float4 b = *reinterpret_cast<const float4*>(src + i);
      v[c] = float4{r.x + b.x * ws, r.y + b.y * ws, r.z + b.z * ws,
                    r.w + b.w * ws};
      if constexpr (!kDefer) {
        *reinterpret_cast<float4*>(dst + e) = v[c];
      }
      const float sq =
          v[c].x * v[c].x + v[c].y * v[c].y + v[c].z * v[c].z + v[c].w * v[c].w;
#pragma unroll
      for (std::uint32_t k = 0; k < kStreams; ++k) {
        ss[k] += (k == s) ? sq : 0.0F;
      }
    }
  }
  if (gamma == nullptr) {
    return;
  }
  const std::uint32_t lane = tx & 31u;
  const std::uint32_t wave = tx >> 5u;
#pragma unroll
  for (std::uint32_t k = 0; k < kStreams; ++k) {
    ss[k] = WaveSum(ss[k]);
    if (lane == 0) {
      shared[k][wave] = ss[k];
    }
  }
  __syncthreads();
  float scale[kStreams];
#pragma unroll
  for (std::uint32_t k = 0; k < kStreams; ++k) {
    float total = 0.0F;
    for (std::uint32_t q = 0; q < kThreads / 32; ++q) {
      total += shared[k][q];
    }
    scale[k] = rsqrtf(total / static_cast<float>(hidden) + eps);
  }
  const std::size_t num_blocks = hc_dim / 32;
#pragma unroll
  for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
    const std::uint32_t e = (c * kThreads + tx) * 4;
    // Every lane of the wave takes part in the block reductions below, so
    // lanes past the row carry zeros instead of leaving.
    float4 n{0.0F, 0.0F, 0.0F, 0.0F};
    if (e < limit) {
      const std::uint32_t s = e / hidden;
      const float sc = scale[s];
      const float4 gm = *reinterpret_cast<const float4*>(gamma + e);
      n = float4{v[c].x * sc * gm.x, v[c].y * sc * gm.y, v[c].z * sc * gm.z,
                 v[c].w * sc * gm.w};
      XnT* out = xn + (static_cast<std::size_t>(t) * (hc_dim + xn_pad)) + e;
      if constexpr (std::is_same_v<XnT, float>) {
        *reinterpret_cast<float4*>(out) = n;
      } else {
        const __half2 lo = __floats2half2_rn(n.x, n.y);
        const __half2 hi = __floats2half2_rn(n.z, n.w);
        *reinterpret_cast<__half2*>(out) = lo;
        *reinterpret_cast<__half2*>(out + 2) = hi;
        if constexpr (kInject) {
          s_xn[e / 2] = lo;
          s_xn[e / 2 + 1] = hi;
        }
      }
    }
    if (xn_q8 == nullptr) {
      continue;
    }
    // Eight lanes hold one 32-wide block: absmax over them, then each lane
    // stores its four codes as one word.
    float max_abs =
        fmaxf(fmaxf(fabsf(n.x), fabsf(n.y)), fmaxf(fabsf(n.z), fabsf(n.w)));
    for (int off = 4; off > 0; off >>= 1) {
      max_abs = fmaxf(max_abs, XorLane(max_abs, off));
    }
    if (e < limit) {
      const float d = max_abs / 127.0F;
      const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
      const auto q0 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
          static_cast<std::int8_t>(roundf(n.x * id))));
      const auto q1 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
          static_cast<std::int8_t>(roundf(n.y * id))));
      const auto q2 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
          static_cast<std::int8_t>(roundf(n.z * id))));
      const auto q3 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
          static_cast<std::int8_t>(roundf(n.w * id))));
      const std::size_t kb = e / 32;
      const std::uint32_t pos = e % 32;  // 0, 4, ..., 28
      std::int8_t* tile =
          Q8ActTile(xn_q8, num_blocks, t / kQ8ActTileTokens, kb);
      const std::size_t tl = t % kQ8ActTileTokens;
      *reinterpret_cast<std::uint32_t*>(tile + ((pos >> 4u) * 256) + (tl * 16) +
                                        (pos & 15u)) =
          q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
      if (pos == 0) {
        *reinterpret_cast<float*>(tile + kQ8ActScaleOffset +
                                  (tl * sizeof(float))) = d;
      }
    }
  }
  if constexpr (kInject) {
    const std::uint32_t parts = (hidden + kThreads * 4 - 1) / (kThreads * 4);
    __syncthreads();
    for (std::uint32_t c = 0; c < parts; ++c) {
      const std::uint32_t i = (c * kThreads + tx) * 4;
      float4 part[kStreams];
#pragma unroll
      for (std::uint32_t s = 0; s < kStreams; ++s) {
        part[s] = float4{0.0F, 0.0F, 0.0F, 0.0F};
        if (i < hidden) {
          const std::size_t e = static_cast<std::size_t>(s) * hidden + i;
          const __half2 lo = s_xn[e / 2];
          const __half2 hi = s_xn[e / 2 + 1];
          part[s] = float4{__low2float(lo), __high2float(lo), __low2float(hi),
                           __high2float(hi)};
        }
      }
      HcInjectPart(part, inject_w, inject_out, shared, t, c, parts, hidden, tx,
                   tok_live);
    }
  }
}

/// HcCombineVec4Kernel<__half> with the MoE epilogue fused in: the block
/// output row is formed in registers from the routed experts' F16 rows,
/// their weights and the gated shared expert (MoeEpilogueVec4Kernel), so the
/// block output never round-trips memory. Threads own hidden lanes (up to
/// three float4 each) across the four streams.
template<bool kNormalize, bool kPrior = false, bool kInject = false,
         std::uint32_t kMaxChunks = 3, std::uint32_t kHalves = 1>
__global__ void HcCombineMoeF16Kernel(
    float* res, const __half* expert_out, const float* weights,
    const float* shared_out, const float* gate, std::uint32_t gate_stride,
    std::uint32_t used, const float* inject, std::uint32_t inject_parts,
    const float* gamma, __half* xn, void* xn_q8, std::uint32_t hidden,
    float eps, const float* prior_out, const float* prior_w,
    const float* inject_w, float* inject_out, std::uint32_t n_tokens,
    std::size_t xn_pad = 0, std::size_t expert_stride = 0) {
  constexpr std::uint32_t kStreams = 4;
  // kHalves tokens per block, one per 256-thread part: the parts read the
  // same gamma and inject weights at the same time, so all but the first
  // read hit the CU's caches. Each part runs the one-token code.
  __shared__ float shared_parts[kHalves][kStreams][kThreads / 32];
  const std::uint32_t tx = threadIdx.x % kThreads;
  const std::uint32_t half = threadIdx.x / kThreads;
  auto& shared = shared_parts[half];
  const std::uint32_t t_raw = blockIdx.x * kHalves + half;
  const bool tok_live = t_raw < n_tokens;
  // A part past the last token reads that token and stores nothing.
  const std::uint32_t t = tok_live ? t_raw : n_tokens - 1;
  const std::uint32_t limit = tok_live ? hidden : 0;
  const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;
  float w[kStreams];
#pragma unroll
  for (std::uint32_t s = 0; s < kStreams; ++s) {
    // The partials in order from zero, pinned like InjectParts::Sum: every
    // instantiation (deferring, inject-writing, MoE-fused) must give a token
    // the same stream weights whichever pass route computes it.
    float logit = 0.0f;
    for (std::uint32_t p = 0; p < inject_parts; ++p) {
      logit = __fadd_rn(
          logit,
          inject[(static_cast<std::size_t>(t) * kStreams + s) * inject_parts +
                 p]);
    }
    w[s] = 2.0f * SigmoidF(logit / static_cast<float>(kStreams));
  }
  float* dst = res + static_cast<std::size_t>(t) * hc_dim;
  // The block output: sum of the weighted expert rows plus the gated shared
  // expert, per hidden chunk.
  const float g = SigmoidF(gate[static_cast<std::size_t>(t) * gate_stride]);
  const __half* rows =
      expert_out + static_cast<std::size_t>(t) * used *
                       (expert_stride != 0 ? expert_stride : hidden);
  float4 v[kStreams][kMaxChunks];
  float ss[kStreams] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
  for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
    const std::uint32_t i = (c * kThreads + tx) * 4;
    float4 prior{0.0F, 0.0F, 0.0F, 0.0F};
    if constexpr (kPrior) {
      if (i < limit)
        prior = *reinterpret_cast<const float4*>(
            prior_out + static_cast<std::size_t>(t) * hidden + i);
    }
    float4 b{0.0F, 0.0F, 0.0F, 0.0F};
    if (i < limit) {
      for (std::uint32_t k = 0; k < used; ++k) {
        const float wk = weights[t * used + k];
        const float4 e =
            Load4(rows +
                  static_cast<std::size_t>(k) *
                      (expert_stride != 0 ? expert_stride : hidden) +
                  i);
        b.x += wk * e.x;
        b.y += wk * e.y;
        b.z += wk * e.z;
        b.w += wk * e.w;
      }
      const float4 sh = *reinterpret_cast<const float4*>(
          shared_out + static_cast<std::size_t>(t) * hidden + i);
      b.x += g * sh.x;
      b.y += g * sh.y;
      b.z += g * sh.z;
      b.w += g * sh.w;
    }
#pragma unroll
    for (std::uint32_t s = 0; s < kStreams; ++s) {
      v[s][c] = float4{0.0F, 0.0F, 0.0F, 0.0F};
      if (i < limit) {
        const std::size_t e = (static_cast<std::size_t>(s) * hidden) + i;
        float4 r = *reinterpret_cast<const float4*>(dst + e);
        if constexpr (kPrior) {
          const float pw = prior_w[static_cast<std::size_t>(t) * kStreams + s];
          r = float4{__fmaf_rn(prior.x, pw, r.x), __fmaf_rn(prior.y, pw, r.y),
                     __fmaf_rn(prior.z, pw, r.z), __fmaf_rn(prior.w, pw, r.w)};
          // Retain the previous combine's F32 rounding boundary without
          // storing and reloading the intermediate residual.
          asm volatile("" : "+v"(r.x), "+v"(r.y), "+v"(r.z), "+v"(r.w));
        }
        v[s][c] = float4{r.x + b.x * w[s], r.y + b.y * w[s], r.z + b.z * w[s],
                         r.w + b.w * w[s]};
        *reinterpret_cast<float4*>(dst + e) = v[s][c];
        if constexpr (kPrior) {
          // Keep the existing compiled square-accumulation order when the
          // preceding residual FMA stays in registers instead of memory.
          const float4 n = v[s][c];
          if (s == 3) {
            ss[s] = __fmaf_rn(n.w, n.w, ss[s]);
            ss[s] = __fmaf_rn(n.y, n.y, ss[s]);
            ss[s] = __fmaf_rn(n.z, n.z, ss[s]);
            ss[s] = __fmaf_rn(n.x, n.x, ss[s]);
          } else {
            if (s == 0 && c == 0) {
              ss[s] = __fmul_rn(n.y, n.y);
              ss[s] = __fmaf_rn(n.x, n.x, ss[s]);
            } else {
              ss[s] = __fmaf_rn(n.x, n.x, ss[s]);
              ss[s] = __fmaf_rn(n.y, n.y, ss[s]);
            }
            ss[s] = __fmaf_rn(n.z, n.z, ss[s]);
            ss[s] = __fmaf_rn(n.w, n.w, ss[s]);
          }
        } else {
          ss[s] += v[s][c].x * v[s][c].x + v[s][c].y * v[s][c].y +
                   v[s][c].z * v[s][c].z + v[s][c].w * v[s][c].w;
        }
      }
    }
  }
  if constexpr (!kNormalize)
    return;
  const std::uint32_t lane = tx & 31u;
  const std::uint32_t wave = tx >> 5u;
#pragma unroll
  for (std::uint32_t k = 0; k < kStreams; ++k) {
    ss[k] = WaveSum(ss[k]);
    if (lane == 0) {
      shared[k][wave] = ss[k];
    }
  }
  __syncthreads();
  float scale[kStreams];
#pragma unroll
  for (std::uint32_t k = 0; k < kStreams; ++k) {
    float total = 0.0F;
    for (std::uint32_t q = 0; q < kThreads / 32; ++q) {
      total += shared[k][q];
    }
    scale[k] = rsqrtf(total / static_cast<float>(hidden) + eps);
  }
  const std::size_t num_blocks = hc_dim / 32;
  const std::size_t tl = t % kQ8ActTileTokens;
  const std::uint32_t parts = (hidden + kThreads * 4 - 1) / (kThreads * 4);
#pragma unroll
  for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
    const std::uint32_t i = (c * kThreads + tx) * 4;
    // The next mixer's inject partials (HcMixEpilogueF16Kernel<false>): its
    // part c gives thread x the four streams of the elements this thread
    // holds, so the F16 norm is read back from registers. Each chunk is
    // consumed before the next one loads, so the array stays kStreams wide
    // instead of streams x chunks.
    float4 part[kInject ? kStreams : 1] = {};
#pragma unroll
    for (std::uint32_t s = 0; s < kStreams; ++s) {
      const std::size_t e = (static_cast<std::size_t>(s) * hidden) + i;
      // Every lane of the wave takes part in the block reductions below,
      // so lanes past the row carry zeros instead of leaving.
      float4 n{0.0F, 0.0F, 0.0F, 0.0F};
      if (i < limit) {
        const float4 gm = *reinterpret_cast<const float4*>(gamma + e);
        if constexpr (kPrior) {
          const float4 g =
              float4{__fmul_rn(gm.x, scale[s]), __fmul_rn(gm.y, scale[s]),
                     __fmul_rn(gm.z, scale[s]), __fmul_rn(gm.w, scale[s])};
          n = float4{v[s][c].x * g.x, v[s][c].y * g.y, v[s][c].z * g.z,
                     v[s][c].w * g.w};
        } else {
          n = float4{v[s][c].x * scale[s] * gm.x, v[s][c].y * scale[s] * gm.y,
                     v[s][c].z * scale[s] * gm.z, v[s][c].w * scale[s] * gm.w};
        }
        __half* out =
            xn + (static_cast<std::size_t>(t) * (hc_dim + xn_pad)) + e;
        const __half2 lo = __floats2half2_rn(n.x, n.y);
        const __half2 hi = __floats2half2_rn(n.z, n.w);
        *reinterpret_cast<__half2*>(out) = lo;
        *reinterpret_cast<__half2*>(out + 2) = hi;
        if constexpr (kInject) {
          part[s] = float4{__low2float(lo), __high2float(lo), __low2float(hi),
                           __high2float(hi)};
        }
      }
      // Eight lanes hold one 32-wide block: absmax over them, then each
      // lane stores its four codes as one word.
      float max_abs =
          fmaxf(fmaxf(fabsf(n.x), fabsf(n.y)), fmaxf(fabsf(n.z), fabsf(n.w)));
      for (int off = 4; off > 0; off >>= 1) {
        max_abs = fmaxf(max_abs, XorLane(max_abs, off));
      }
      if (i < limit) {
        const float d = max_abs / 127.0F;
        const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
        const auto q0 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
            static_cast<std::int8_t>(roundf(n.x * id))));
        const auto q1 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
            static_cast<std::int8_t>(roundf(n.y * id))));
        const auto q2 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
            static_cast<std::int8_t>(roundf(n.z * id))));
        const auto q3 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
            static_cast<std::int8_t>(roundf(n.w * id))));
        const std::size_t kb = e / 32;
        const std::uint32_t pos = e % 32;  // 0, 4, ..., 28
        std::int8_t* tile =
            Q8ActTile(xn_q8, num_blocks, t / kQ8ActTileTokens, kb);
        *reinterpret_cast<std::uint32_t*>(tile + ((pos >> 4u) * 256) +
                                          (tl * 16) + (pos & 15u)) =
            q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        if (pos == 0) {
          *reinterpret_cast<float*>(tile + kQ8ActScaleOffset +
                                    (tl * sizeof(float))) = d;
        }
      }
    }
    if constexpr (kInject) {
      if (c < parts) {
        HcInjectPart(part, inject_w, inject_out, shared, t, c, parts, hidden,
                     tx, tok_live);
      }
    }
  }
}

__global__ void SiluScaleKernel(float* x, float scale, std::size_t count) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < count) {
    x[i] = SiluF(x[i] * scale);
  }
}

/// SiluScaleKernel over rows of `k` that also quantizes its output for the
/// next projection into Q8_1 rows of `k_padded` (k % 32 == 0, so 32-lane
/// groups are whole and stay within a row).
__global__ void SiluScaleQ8Kernel(float* x, float scale, std::size_t count,
                                  std::uint32_t k, std::uint32_t k_padded,
                                  void* x_q8) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i >= count) {
    return;
  }
  const float v = SiluF(x[i] * scale);
  x[i] = v;
  QuantizeQ8_1Lane(v, x_q8, (i / k) * k_padded + i % k);
}

/// out = silu(gate) * up as F16, four elements per thread.
__global__ void SwigluHalfKernel(const float* __restrict__ gate,
                                 const float* __restrict__ up,
                                 __half* __restrict__ out, std::size_t count) {
  const std::size_t i =
      (blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x) * 4;
  if (i + 4 > count) {
    for (std::size_t j = i; j < count; ++j) {
      out[j] = __float2half(SiluF(gate[j]) * up[j]);
    }
    return;
  }
  const float4 g = *reinterpret_cast<const float4*>(gate + i);
  const float4 u = *reinterpret_cast<const float4*>(up + i);
  const __half2 lo = __floats2half2_rn(SiluF(g.x) * u.x, SiluF(g.y) * u.y);
  const __half2 hi = __floats2half2_rn(SiluF(g.z) * u.z, SiluF(g.w) * u.w);
  *reinterpret_cast<__half2*>(out + i) = lo;
  *reinterpret_cast<__half2*>(out + i + 2) = hi;
}

/// silu(gate) * up over rows of `k` elements, written only as the W8A8
/// tiled Q8 layout: four elements per lane, eight lanes per K block.
__global__ void SwigluQ8Kernel(const float* gate, const float* up, void* out_q8,
                               std::size_t n_rows, std::size_t k) {
  const std::size_t chunk =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  const std::size_t chunks_per_row = k / 4;
  const std::size_t row = chunk / chunks_per_row;
  const std::size_t i = (chunk % chunks_per_row) * 4;
  // Rows past the batch still join the wave reduction below.
  const bool live = row < n_rows;
  float4 v{0.0F, 0.0F, 0.0F, 0.0F};
  if (live) {
    const std::size_t idx = (row * k) + i;
    const float4 g = *reinterpret_cast<const float4*>(gate + idx);
    const float4 u = *reinterpret_cast<const float4*>(up + idx);
    v = float4{SiluF(g.x) * u.x, SiluF(g.y) * u.y, SiluF(g.z) * u.z,
               SiluF(g.w) * u.w};
  }
  float max_abs =
      fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
  for (int off = 4; off > 0; off >>= 1) {
    max_abs = fmaxf(max_abs, XorLane(max_abs, off));
  }
  if (!live) {
    return;
  }
  const float d = max_abs / 127.0F;
  const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
  const auto q0 = static_cast<std::uint32_t>(
      static_cast<std::uint8_t>(static_cast<std::int8_t>(roundf(v.x * id))));
  const auto q1 = static_cast<std::uint32_t>(
      static_cast<std::uint8_t>(static_cast<std::int8_t>(roundf(v.y * id))));
  const auto q2 = static_cast<std::uint32_t>(
      static_cast<std::uint8_t>(static_cast<std::int8_t>(roundf(v.z * id))));
  const auto q3 = static_cast<std::uint32_t>(
      static_cast<std::uint8_t>(static_cast<std::int8_t>(roundf(v.w * id))));
  const std::size_t tl = row % kQ8ActTileTokens;
  const std::uint32_t pos = static_cast<std::uint32_t>(i % 32);
  std::int8_t* tile = Q8ActTile(out_q8, k / 32, row / kQ8ActTileTokens, i / 32);
  *reinterpret_cast<std::uint32_t*>(tile + ((pos >> 4u) * 256) + (tl * 16) +
                                    (pos & 15u)) =
      q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
  if (pos == 0) {
    *reinterpret_cast<float*>(tile + kQ8ActScaleOffset + (tl * sizeof(float))) =
        d;
  }
}

__global__ void SwigluKernel(float* gate, const float* up, std::size_t count) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < count) {
    gate[i] = SiluF(gate[i]) * up[i];
  }
}

__global__ void SigmoidMulKernel(float* x, const float* g, std::size_t count) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < count) {
    x[i] *= SigmoidF(g[i]);
  }
}

/// SigmoidMulKernel that also writes x's unpadded Q8_1 rows (count % 32 == 0).
__global__ void SigmoidMulQ8Kernel(float* x, const float* g, std::size_t count,
                                   void* x_q8) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i >= count) {
    return;
  }
  const float v = x[i] * SigmoidF(g[i]);
  x[i] = v;
  QuantizeQ8_1Lane(v, x_q8, i);
}

template<typename T>
__global__ void NarrowKernel(const float* x, T* out, std::size_t count) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < count) {
    out[i] = T(x[i]);
  }
}

/// One wave per weight row, kSmallGemmRows rows per block: the row is read
/// once (four consecutive elements per lane per step) while up to eight
/// tokens accumulate in registers, then a wave reduction per token.
constexpr unsigned kSmallGemmRows = 4;
template<WeightType type, unsigned tokens, bool grouped = false,
         bool kWhole = false>
__device__ __forceinline__ void SmallGemmBody(std::uint32_t bx,
                                              std::uint32_t by, const void* w,
                                              const float* x, float* out,
                                              std::uint32_t m,
                                              std::uint32_t k) {
  if constexpr (grouped) {
    x += std::size_t{by} * tokens * k;
    out += std::size_t{by} * tokens * m;
  }
  const std::uint32_t lane = threadIdx.x % warpSize;
  const std::uint32_t row =
      bx * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  if (row >= m) {
    return;
  }
  const auto* wrow =
      static_cast<const std::uint8_t*>(w) + RowBytes(type, k) * row;
  // A lane's steps are loaded kSteps at a time so their reads overlap (one
  // step at a time leaves a decode-sized projection latency-bound); the
  // steps still accumulate one after another, in order.
  constexpr unsigned kSteps = kWhole || tokens <= 2 ? 4 : 2;
  const std::uint32_t stride = warpSize * 4;
  float acc[tokens] = {};
  for (std::uint32_t i_base = lane * 4; i_base < k; i_base += stride * kSteps) {
    float wv[kSteps][4];
    float xv[kSteps][tokens][4];
#pragma unroll
    for (unsigned st = 0; st < kSteps; ++st) {
      const std::uint32_t i0 = i_base + st * stride;
      if constexpr (kWhole) {
        // Rows of whole passes (k a multiple of stride * kSteps): every step
        // is in range, so the four elements arrive as one load: 16 bytes for
        // F32, 8 bytes for F16/BF16 (widened exactly, as RowElement does).
        if constexpr (type == WeightType::kF32) {
          const float4 w4 = reinterpret_cast<const float4*>(
              static_cast<const void*>(wrow))[i0 / 4];
          wv[st][0] = w4.x;
          wv[st][1] = w4.y;
          wv[st][2] = w4.z;
          wv[st][3] = w4.w;
        } else {
          static_assert(type == WeightType::kF16 || type == WeightType::kBF16);
          const ushort4 h4 = reinterpret_cast<const ushort4*>(
              static_cast<const void*>(wrow))[i0 / 4];
          if constexpr (type == WeightType::kBF16) {
            wv[st][0] = Bf16ToF32(h4.x);
            wv[st][1] = Bf16ToF32(h4.y);
            wv[st][2] = Bf16ToF32(h4.z);
            wv[st][3] = Bf16ToF32(h4.w);
          } else {
            wv[st][0] = __half2float(__ushort_as_half(h4.x));
            wv[st][1] = __half2float(__ushort_as_half(h4.y));
            wv[st][2] = __half2float(__ushort_as_half(h4.z));
            wv[st][3] = __half2float(__ushort_as_half(h4.w));
          }
        }
#pragma unroll
        for (unsigned j = 0; j < tokens; ++j) {
          const float4 x4 = reinterpret_cast<const float4*>(
              x + static_cast<std::size_t>(j) * k)[i0 / 4];
          xv[st][j][0] = x4.x;
          xv[st][j][1] = x4.y;
          xv[st][j][2] = x4.z;
          xv[st][j][3] = x4.w;
        }
        continue;
      }
#pragma unroll
      for (unsigned r = 0; r < 4; ++r) {
        wv[st][r] = i0 + r < k ? RowElement(wrow, type, i0 + r) : 0.0f;
      }
#pragma unroll
      for (unsigned j = 0; j < tokens; ++j) {
        const float* xr = x + static_cast<std::size_t>(j) * k + i0;
#pragma unroll
        for (unsigned r = 0; r < 4; ++r) {
          xv[st][j][r] = i0 + r < k ? xr[r] : 0.0f;
        }
      }
    }
#pragma unroll
    for (unsigned st = 0; st < kSteps; ++st) {
      const std::uint32_t i0 = i_base + st * stride;
      if (!kWhole && i0 >= k) {
        break;
      }
#pragma unroll
      for (unsigned j = 0; j < tokens; ++j) {
        // Four products per step, then added to acc: the exact grouping of
        // the one-step loop, so the sum stays bit for bit the same.
        float dot = 0.0f;
#pragma unroll
        for (unsigned r = 0; r < 4; ++r) {
          // Materialized per product: without this, contractions in the
          // unrolled chain varied between token-width instantiations and the
          // low bits of a row differed across batch widths.
          dot = Materialize(dot + wv[st][r] * xv[st][j][r]);
        }
        acc[j] = Materialize(acc[j] + dot);
      }
    }
  }
#pragma unroll
  for (unsigned j = 0; j < tokens; ++j) {
    const float total = WaveSum(acc[j]);
    if (lane == 0) {
      out[static_cast<std::size_t>(j) * m + row] = total;
    }
  }
}

template<WeightType type, unsigned tokens, bool grouped = false,
         bool kWhole = false>
__global__ void SmallGemmKernel(const void* w, const float* x, float* out,
                                std::uint32_t m, std::uint32_t k) {
  SmallGemmBody<type, tokens, grouped, kWhole>(blockIdx.x, blockIdx.y, w, x,
                                               out, m, k);
}

__global__ void PleGateKernel(const float* key_n, const float* query_n,
                              const float* value, float* gated,
                              std::uint32_t hidden, std::uint32_t streams) {
  __shared__ float shared[32];
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t s = blockIdx.y;
  const std::size_t base = (static_cast<std::size_t>(t) * streams + s) * hidden;
  float dot = 0.0f;
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    dot += key_n[base + i] * query_n[base + i];
  }
  dot = BlockSum<true>(dot, shared);
  const float sc = dot * rsqrtf(static_cast<float>(hidden));
  const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
  const float sign = sc < 0.0f ? -1.0f : (sc > 0.0f ? 1.0f : 0.0f);
  const float gate = SigmoidF(sign * mag);
  const float* v = value + static_cast<std::size_t>(t) * hidden;
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    gated[base + i] = v[i] * gate;
  }
}

__global__ void PleConvKernel(const float* in, const float* w,
                              const float* history, float* out,
                              std::uint32_t n_tokens, std::uint32_t channels,
                              std::uint32_t kernel, std::uint32_t dilation,
                              std::uint32_t hist) {
  const std::size_t idx =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (idx >= static_cast<std::size_t>(n_tokens) * channels) {
    return;
  }
  const std::uint32_t t = idx / channels;
  const std::uint32_t c = idx % channels;
  float acc = 0.0f;
  for (std::uint32_t k = 0; k < kernel; ++k) {
    const std::int32_t src_t =
        static_cast<std::int32_t>(t) -
        static_cast<std::int32_t>((kernel - 1 - k) * dilation);
    const float v =
        src_t >= 0
            ? in[static_cast<std::size_t>(src_t) * channels + c]
            : history[static_cast<std::size_t>(hist + src_t) * channels + c];
    acc += w[static_cast<std::size_t>(c) * kernel + k] * v;
  }
  out[idx] = SiluF(acc);
}

/// New history row j is row (n_tokens + j) of [history ; in].
__global__ void HistoryShiftKernel(const float* in, std::uint32_t in_stride,
                                   const float* history, float* scratch,
                                   std::uint32_t n_tokens,
                                   std::uint32_t channels, std::uint32_t hist) {
  const std::size_t idx =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (idx >= static_cast<std::size_t>(hist) * channels) {
    return;
  }
  const std::uint32_t j = idx / channels;
  const std::uint32_t c = idx % channels;
  const std::uint32_t src = n_tokens + j;
  scratch[idx] = src < hist
                     ? history[static_cast<std::size_t>(src) * channels + c]
                     : in[static_cast<std::size_t>(src - hist) * in_stride + c];
}

__global__ void PleInjectKernel(float* res, const float* gated,
                                const float* conv, std::size_t count) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < count) {
    res[i] += gated[i] + conv[i];
  }
}

/// L2-normalizes the convolved q and k of one (token, key head) into the
/// packed [t][kh][d] buffers the recurrence streams from, so the serial loop
/// carries no block-wide reductions. One wave per (token, head) row.
constexpr unsigned kGdnDim = 128;
template<bool kBatch>
__global__ void GdnPrepKernel(const float* conv_out, float* qn, float* kn,
                              std::uint32_t n_rows, std::uint32_t k_heads,
                              std::uint32_t channels, float eps,
                              const GdnBatchItem* batch, std::uint32_t active) {
  if constexpr (kBatch) {
    if ((active & (1U << blockIdx.z)) == 0)
      return;
    const auto& item = batch[blockIdx.z];
    conv_out = item.conv_scratch;
    qn = item.qn;
    kn = item.kn;
    n_rows = item.n_tokens * k_heads;
  }
  constexpr std::uint32_t d = kGdnDim;
  const std::uint32_t lane = threadIdx.x % warpSize;
  const std::uint32_t row =
      blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  if (row >= n_rows) {
    return;
  }
  const std::uint32_t t = row / k_heads;
  const std::uint32_t kh = row % k_heads;
  const float* conv = conv_out + static_cast<std::size_t>(t) * channels;
  const std::uint32_t per_lane = d / warpSize;
  float qv[d / 32];
  float kv[d / 32];
  float qs = 0.0f;
  float ks = 0.0f;
#pragma unroll
  for (std::uint32_t r = 0; r < per_lane; ++r) {
    const std::uint32_t i = r * warpSize + lane;
    qv[r] = conv[kh * d + i];
    kv[r] = conv[k_heads * d + kh * d + i];
    qs += qv[r] * qv[r];
    ks += kv[r] * kv[r];
  }
  qs = rsqrtf(WaveSum(qs) + eps);
  ks = rsqrtf(WaveSum(ks) + eps);
  float* q_out = qn + static_cast<std::size_t>(row) * d;
  float* k_out = kn + static_cast<std::size_t>(row) * d;
#pragma unroll
  for (std::uint32_t r = 0; r < per_lane; ++r) {
    const std::uint32_t i = r * warpSize + lane;
    q_out[i] = qv[r] * qs;
    k_out[i] = kv[r] * ks;
  }
}

__global__ void GdnPrepKqKernel(const float* conv_out, float* scales,
                                std::uint32_t n_tokens, std::uint32_t k_heads,
                                std::uint32_t channels, float eps) {
  constexpr std::uint32_t d = kGdnDim;
  const std::uint32_t lane = threadIdx.x;
  const std::uint32_t kh = blockIdx.x;
  const std::uint32_t t = blockIdx.y;
  if (t >= n_tokens || kh >= k_heads) {
    return;
  }
  const float* row = conv_out + static_cast<std::size_t>(t) * channels;
  const auto* q = reinterpret_cast<const float4*>(row + kh * d);
  const auto* k = reinterpret_cast<const float4*>(row + (k_heads + kh) * d);
  const float4 q4 = q[lane];
  const float4 k4 = k[lane];
  float qs = q4.x * q4.x + q4.y * q4.y + q4.z * q4.z + q4.w * q4.w;
  float ks = k4.x * k4.x + k4.y * k4.y + k4.z * k4.z + k4.w * k4.w;
  float kq = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
  for (unsigned offset = 16; offset > 0; offset >>= 1) {
    qs += XorLane(qs, offset);
    ks += XorLane(ks, offset);
    kq += XorLane(kq, offset);
  }
  if (lane == 0) {
    float* dst = scales + (static_cast<std::size_t>(t) * k_heads + kh) * 3;
    dst[0] = rsqrtf(ks + eps);
    dst[1] = rsqrtf(qs + eps) * rsqrtf(static_cast<float>(d));
    dst[2] = kq;
  }
}

__global__ void GdnPrepAbKernel(const float* alpha_beta, const float* a,
                                const float* dt, float* ab, std::size_t count,
                                std::uint32_t v_heads) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i >= count) {
    return;
  }
  const std::uint32_t h = i % v_heads;
  const std::size_t t = i / v_heads;
  const float alpha = alpha_beta[t * 2 * v_heads + h];
  const float beta = alpha_beta[t * 2 * v_heads + v_heads + h];
  ab[i * 2] = __expf(a[h] * SoftplusF(alpha + dt[h]));
  ab[i * 2 + 1] = SigmoidF(beta);
}

template<int kMask>
__device__ __forceinline__ float GdnXorAddDpp(float x) {
  const int y = __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, x),
                                            0x160 | kMask, 0xF, 0xF, false);
  return x + __builtin_bit_cast(float, y);
}

__device__ __forceinline__ void GdnRowReduce(float& u, float& p) {
  u = GdnXorAddDpp<1>(u);
  p = GdnXorAddDpp<1>(p);
  u = GdnXorAddDpp<2>(u);
  p = GdnXorAddDpp<2>(p);
}

// Two-row LDS reuse adapted from mikealanni/gufo f450218743bc (MIT).
/// Qwen row-split recurrence specialized to the model's 128x128 state. Four
/// lanes own the 32-key slices of a row, eight row groups share a wave and
/// each lane carries kRows state rows. The q/k slices of a token are read from
/// LDS once per lane and applied to all of its rows: with one row per lane
/// the kernel re-read the same 16 float4 for every row and saturated LDS
/// bandwidth. Every row keeps its original per-lane summation order and
/// DPP reduction. A block of kWaves waves covers 8 * kRows * kWaves rows of one
/// head. The block stages four tokens at a time through LDS and keeps three
/// such windows of loads in flight, one window ahead of the one being
/// committed (the conv output is far larger than the caches).
constexpr int kGdnWindow = 4;
constexpr int kGdnWindowsAhead = 3;
constexpr int kGdnRows = 2;   // state rows per lane
constexpr int kGdnWaves = 4;  // waves per block
constexpr int kGdnRowSplitRowsPerBlock = 8 * kGdnRows * kGdnWaves;

__launch_bounds__(kGdnWaves * 32) __global__
    void GdnRowSplitKernel(const float* conv_out, const float* scales,
                           const float* ab, float* state, float* raw,
                           std::uint32_t n_tokens, std::uint32_t k_heads,
                           std::uint32_t v_heads) {
  constexpr int kRows = kGdnRows;
  constexpr int kWaves = kGdnWaves;
  constexpr int d = kGdnDim;
  constexpr int kThreadsPerBlock = kWaves * 32;
  constexpr int kKeysPerLane = 32;
  constexpr int kVec = kKeysPerLane / 4;
  constexpr int kLanesPerRow = d / kKeysPerLane;
  constexpr int kRowsPerWave = (32 / kLanesPerRow) * kRows;
  constexpr int kRowsPerBlock = kRowsPerWave * kWaves;
  constexpr int kW = kGdnWindow;
  constexpr int kQkChunks = kW * (d / 4) * 2;  // q and k float4 per window
  constexpr int kQkPerThread = kQkChunks / kThreadsPerBlock;
  constexpr int kVChunks = kW * kRowsPerBlock;
  constexpr int kVPerThread = kVChunks / kThreadsPerBlock;
  static_assert(kQkChunks % kThreadsPerBlock == 0);
  static_assert(kVChunks % kThreadsPerBlock == 0);
  static_assert(kW * 5 <= kThreadsPerBlock, "scales and decays per window");
  const int h = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int segment = lane % kLanesPerRow;
  const int row_group = lane / kLanesPerRow;
  const int kh = h % k_heads;
  const int vec0 = segment * kVec;
  const int channels = 2 * k_heads * d + v_heads * d;

  // Row rr of this lane within the block.
  const auto row_local = [&](int rr) {
    return wave * kRowsPerWave + rr * (32 / kLanesPerRow) + row_group;
  };

  // Two window slots: q and k rows, the block's v rows, the three scales
  // and two decays per token.
  __shared__ float4 s_qk[2][2][kW][d / 4];
  __shared__ float s_v[2][kW][kRowsPerBlock];
  __shared__ float s_misc[2][kW][5];

  float4 s[kRows][kVec];
#pragma unroll
  for (int rr = 0; rr < kRows; ++rr) {
    const int row = blockIdx.x * kRowsPerBlock + row_local(rr);
    const auto* state4 = reinterpret_cast<const float4*>(
        state + (static_cast<std::size_t>(h) * d + row) * d);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      s[rr][i] = state4[vec0 + i];
    }
  }

  // Window loads: chunk c of the q/k plane is (q or k, token, float4 index),
  // laid out so a token's 128 floats are 32 consecutive chunks.
  const float* qk_src[kQkPerThread];
  int qk_tok[kQkPerThread];
  int qk_which[kQkPerThread];
  int qk_slot[kQkPerThread];
#pragma unroll
  for (int j = 0; j < kQkPerThread; ++j) {
    const int c = tid + j * kThreadsPerBlock;
    qk_which[j] = c >> 7;
    qk_tok[j] = (c >> 5) & 3;
    const int qk_vec = c & 31;
    qk_src[j] =
        conv_out + (qk_which[j] == 0 ? kh : k_heads + kh) * d + (qk_vec * 4);
    // A token's 32 float4 are stored [i][segment] so the four segments of
    // a row's lanes read adjacent 16-byte chunks.
    qk_slot[j] = ((qk_vec % kVec) * kLanesPerRow) + (qk_vec / kVec);
  }
  const float* v_src[kVPerThread];
  int v_tok[kVPerThread];
  int v_row[kVPerThread];
#pragma unroll
  for (int j = 0; j < kVPerThread; ++j) {
    const int e = tid + j * kThreadsPerBlock;
    v_tok[j] = e / kRowsPerBlock;
    v_row[j] = e % kRowsPerBlock;
    v_src[j] = conv_out + 2 * k_heads * d + h * d + blockIdx.x * kRowsPerBlock +
               v_row[j];
  }
  const int m_tok = tid / 5;
  const int m_idx = tid % 5;
  const float* m_src =
      m_idx < 3 ? scales + kh * 3 + m_idx : ab + h * 2 + (m_idx - 3);
  const std::size_t m_stride = m_idx < 3 ? k_heads * 3 : v_heads * 2;

  // Three windows of loads in flight, as named registers (a ring array
  // lands in scratch).
  // Two named q/k vectors: an array of them stayed in private memory
  // (112 B of scratch, reloaded every window).
  static_assert(kQkPerThread == 2, "named q/k window vectors");
  struct Window {
    float4 qk0;
    float4 qk1;
    float v[kVPerThread];
    float m;
  };
  Window r0;
  Window r1;
  Window r2;
  const auto load_window = [&](int w, Window& r) {
    const int last = static_cast<int>(n_tokens) - 1;
    const auto qk_row = [&](int j) {
      const int t_qk = min((w * kW) + qk_tok[j], last);
      return *reinterpret_cast<const float4*>(
          qk_src[j] + static_cast<std::size_t>(t_qk) * channels);
    };
    r.qk0 = qk_row(0);
    r.qk1 = qk_row(1);
#pragma unroll
    for (int j = 0; j < kVPerThread; ++j) {
      const int t_v = min((w * kW) + v_tok[j], last);
      r.v[j] = v_src[j][static_cast<std::size_t>(t_v) * channels];
    }
    if (tid < 5 * kW) {
      const int t_m = min((w * kW) + m_tok, last);
      r.m = m_src[static_cast<std::size_t>(t_m) * m_stride];
    }
  };
  const auto commit_window = [&](const Window& r, int lds) {
    s_qk[lds][qk_which[0]][qk_tok[0]][qk_slot[0]] = r.qk0;
    s_qk[lds][qk_which[1]][qk_tok[1]][qk_slot[1]] = r.qk1;
#pragma unroll
    for (int j = 0; j < kVPerThread; ++j) {
      s_v[lds][v_tok[j]][v_row[j]] = r.v[j];
    }
    if (tid < 5 * kW) {
      s_misc[lds][m_tok][m_idx] = r.m;
    }
  };

  const int n_windows = (static_cast<int>(n_tokens) + kW - 1) / kW;
  load_window(0, r0);
  if (n_windows > 1) {
    load_window(1, r1);
  }
  if (n_windows > 2) {
    load_window(2, r2);
  }
  commit_window(r0, 0);
  __syncthreads();
  float* out_base = raw + h * d;
  // `cur` held window w (committed already) and takes window w + 3;
  // `next` holds window w + 1, committed after this window's tokens.
  const auto window = [&](int w, Window& cur, const Window& next) {
    if (w >= n_windows) {
      return;
    }
    const int lds = w & 1;
    if (w + kGdnWindowsAhead < n_windows) {
      load_window(w + kGdnWindowsAhead, cur);
    }
    const int t_end = min(kW, static_cast<int>(n_tokens) - (w * kW));
    for (int tl = 0; tl < t_end; ++tl) {
      const float4* q4 = s_qk[lds][0][tl];
      const float4* k4 = s_qk[lds][1][tl];
      const float decay = s_misc[lds][tl][3];
      float u[kRows] = {};
      float p[kRows] = {};
      float4 kc[kVec];
      // The per-token expressions are the single-row kernel's, unchanged:
      // two rows per lane are independent scalar chains, so keeping the
      // source form keeps the compiled arithmetic bit-identical.
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        const float4 qv = q4[(i * kLanesPerRow) + segment];
        kc[i] = k4[(i * kLanesPerRow) + segment];
#pragma unroll
        for (int rr = 0; rr < kRows; ++rr) {
          s[rr][i].x *= decay;
          s[rr][i].y *= decay;
          s[rr][i].z *= decay;
          s[rr][i].w *= decay;
          u[rr] += s[rr][i].x * kc[i].x + s[rr][i].y * kc[i].y +
                   s[rr][i].z * kc[i].z + s[rr][i].w * kc[i].w;
          p[rr] += s[rr][i].x * qv.x + s[rr][i].y * qv.y + s[rr][i].z * qv.z +
                   s[rr][i].w * qv.w;
        }
      }
      const float inv_k = s_misc[lds][tl][0];
      const float q_scale = s_misc[lds][tl][1];
      const float kq = s_misc[lds][tl][2];
      const float beta = s_misc[lds][tl][4];
#pragma unroll
      for (int rr = 0; rr < kRows; ++rr) {
        GdnRowReduce(u[rr], p[rr]);
        const float delta =
            (s_v[lds][tl][row_local(rr)] - u[rr] * inv_k) * beta;
        if (segment == 0) {
          out_base[blockIdx.x * kRowsPerBlock + row_local(rr)] =
              p[rr] * q_scale + delta * inv_k * q_scale * kq;
        }
        const float update = delta * inv_k;
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
          s[rr][i].x += update * kc[i].x;
          s[rr][i].y += update * kc[i].y;
          s[rr][i].z += update * kc[i].z;
          s[rr][i].w += update * kc[i].w;
        }
      }
      out_base += v_heads * d;
    }
    // The other slot was last read one window ago (before the previous
    // barrier), so window w + 1 goes in without a second barrier.
    if (w + 1 < n_windows) {
      commit_window(next, lds ^ 1);
    }
    __syncthreads();
  };
  for (int w = 0; w < n_windows; w += kGdnWindowsAhead) {
    window(w, r0, r1);
    window(w + 1, r1, r2);
    window(w + 2, r2, r0);
  }
#pragma unroll
  for (int rr = 0; rr < kRows; ++rr) {
    const int row = blockIdx.x * kRowsPerBlock + row_local(rr);
    auto* state4 = reinterpret_cast<float4*>(
        state + (static_cast<std::size_t>(h) * d + row) * d);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      state4[vec0 + i] = s[rr][i];
    }
  }
}

/// grid (value heads, row groups): each block owns kGdnRowsPerBlock state
/// rows of one head, kGdnLanes threads per row, each lane a contiguous
/// slice of the key dimension. Rows of the delta rule are independent, so
/// splitting a head over blocks only re-reads its q/k. The token loop is
/// serial; every reduction stays inside a lane group, so the loop runs
/// barrier-free. The raw attention rows go out unnormalized;
/// GdnEpilogueKernel finishes them.
constexpr unsigned kGdnLanes = 4;
constexpr unsigned kGdnRowsPerBlock = 32;

// The original vector kernel rounds error*key and then beta*correction for
// the last element of each lane, fusing the state decay into that result.
// HIP's FP intrinsics alone still permit reassociation of this three-product
// expression under fast-math. Keep its actual instruction sequence explicit.
__device__ __forceinline__ float GdnLastUpdate(float state, float decay,
                                               float error, float key,
                                               float beta) {
  float value;
  asm volatile(
      "v_mul_f32 %0, %1, %2\n\t"
      "v_mul_f32 %0, %0, %3\n\t"
      "v_fma_f32 %0, %4, %5, %0"
      : "=&v"(value)
      : "v"(error), "v"(key), "v"(beta), "v"(state), "v"(decay));
  return value;
}

/// Applies the chained update rows a layer still holds to one state slice,
/// the arithmetic RestoreGdnStateKernel replays from a rollback row.
template<std::uint32_t kSlice>
__device__ __forceinline__ void GdnApplyChainRows(
    float (&row)[kSlice], const float* chain, std::uint32_t rows,
    std::uint32_t tuple, std::uint32_t k_heads, std::uint32_t v_heads,
    std::uint32_t h, std::uint32_t kh, std::uint32_t j, std::uint32_t i0) {
  for (std::uint32_t slot = 0; slot < rows; ++slot) {
    const float* update = chain + static_cast<std::size_t>(slot) * tuple;
    const float decay = update[k_heads * kGdnDim + h];
    const float beta = update[k_heads * kGdnDim + v_heads + h];
    const float error =
        update[k_heads * kGdnDim + 2 * v_heads + h * kGdnDim + j];
    const float last = row[kSlice - 1];
#pragma unroll
    for (std::uint32_t i = 0; i < kSlice; ++i) {
      const float key = update[kh * kGdnDim + i0 + i];
      const float correction = __fmul_rn(error, key);
      row[i] = i + 1 == kSlice
                   ? GdnLastUpdate(last, decay, error, key, beta)
                   : __fmaf_rn(beta, correction, __fmul_rn(row[i], decay));
    }
  }
}

template<bool kBatch>
__global__ void GdnKernel(const float* conv_out, const float* qn,
                          const float* kn, const float* alpha_beta,
                          const float* a, const float* dt, float* state,
                          float* raw, RollbackRows snapshots,
                          std::uint32_t n_tokens, std::uint32_t k_heads,
                          std::uint32_t v_heads, const GdnBatchItem* batch,
                          std::uint32_t active, float* chain,
                          const std::uint32_t* chain_words) {
  if constexpr (kBatch) {
    if ((active & (1U << blockIdx.z)) == 0)
      return;
    const auto& item = batch[blockIdx.z];
    conv_out = item.conv_scratch;
    qn = item.qn;
    kn = item.kn;
    alpha_beta = item.alpha_beta;
    state = item.state;
    raw = item.raw;
    n_tokens = item.n_tokens;
  }
  constexpr std::uint32_t d = kGdnDim;
  constexpr std::uint32_t slice = d / kGdnLanes;
  const std::uint32_t h = blockIdx.x;
  const std::uint32_t kh = h % k_heads;
  const std::uint32_t j =
      blockIdx.y * kGdnRowsPerBlock + threadIdx.x / kGdnLanes;
  const std::uint32_t lane = threadIdx.x % kGdnLanes;
  const std::uint32_t i0 = lane * slice;
  const std::uint32_t channels = 2 * k_heads * d + v_heads * d;
  const float a_h = a[h];
  const float dt_h = dt[h];
  float* S = state + static_cast<std::size_t>(h) * d * d + j * d + i0;
  float row[slice];
#pragma unroll
  for (std::uint32_t i = 0; i < slice; ++i) {
    row[i] = S[i];
  }
  const float q_scale = rsqrtf(static_cast<float>(d));
  const std::uint32_t tuple = k_heads * d + 2 * v_heads + v_heads * d;
  std::uint32_t chain_rows = 0;
  std::uint32_t chain_flush = 1;
  const bool chained = chain != nullptr && chain_words != nullptr;
  if (chained) {
    chain_rows = chain_words[0];
    chain_flush = chain_words[1];
    if (chain_flush != 2) {
      // Replay the passes since the last flush: the state row in `S` is still
      // the chain's base.
      GdnApplyChainRows(row, chain, chain_rows, tuple, k_heads, v_heads, h, kh,
                        j, i0);
    }
  }
  for (std::uint32_t t = 0; t < n_tokens; ++t) {
    const float* q = qn + (static_cast<std::size_t>(t) * k_heads + kh) * d + i0;
    const float* k = kn + (static_cast<std::size_t>(t) * k_heads + kh) * d + i0;
    const float vv = conv_out[static_cast<std::size_t>(t) * channels +
                              2 * k_heads * d + h * d + j];
    const float alpha = alpha_beta[t * 2 * v_heads + h];
    const float beta = alpha_beta[t * 2 * v_heads + v_heads + h];
    const float decay = __expf(a_h * SoftplusF(alpha + dt_h));
    const float b = SigmoidF(beta);
    float kr[slice];
    float u = 0.0f;
    const float last = row[slice - 1];
#pragma unroll
    for (std::uint32_t i = 0; i < slice; ++i) {
      kr[i] = k[i];
      row[i] *= decay;
      u += row[i] * kr[i];
    }
#pragma unroll
    for (unsigned off = kGdnLanes / 2; off > 0; off >>= 1) {
      u += XorLane(u, off);
    }
    const float error = vv - u;
    float acc = 0.0f;
#pragma unroll
    for (std::uint32_t i = 0; i < slice; ++i) {
      // Preserve the original kernel's contraction: round error*key, then
      // fuse beta*correction into the decayed state. Materializing error*beta
      // for rollback would change this order under fast-math.
      const float correction = __fmul_rn(error, kr[i]);
      row[i] = i + 1 == slice ? GdnLastUpdate(last, decay, error, kr[i], b)
                              : __fmaf_rn(b, correction, row[i]);
      acc += row[i] * q[i];
    }
#pragma unroll
    for (unsigned off = kGdnLanes / 2; off > 0; off >>= 1) {
      acc += XorLane(acc, off);
    }
    if (lane == 0) {
      raw[static_cast<std::size_t>(t) * v_heads * d + h * d + j] =
          acc * q_scale;
    }
    if ((kBatch ? batch[blockIdx.z].state_snapshots.rows[0]
                : snapshots.rows[0]) != nullptr &&
        t + 1 < n_tokens) {
      float* snap = kBatch ? batch[blockIdx.z].state_snapshots.rows[t]
                           : snapshots.rows[t];
      if (t == 0) {
        snap += static_cast<std::size_t>(h) * d * d + j * d + i0;
#pragma unroll
        for (std::uint32_t i = 0; i < slice; ++i)
          snap[i] = row[i];
      } else {
        if (j == 0 && h < k_heads) {
#pragma unroll
          for (std::uint32_t i = 0; i < slice; ++i)
            snap[h * d + i0 + i] = kr[i];
        }
        if (lane == 0) {
          if (j == 0) {
            snap[k_heads * d + h] = decay;
            snap[k_heads * d + v_heads + h] = b;
          }
          snap[k_heads * d + 2 * v_heads + h * d + j] = error;
        }
      }
    }
    if (chained && chain_flush != 2) {
      float* update = chain + static_cast<std::size_t>(chain_rows + t) * tuple;
      if (j == 0 && h < k_heads) {
#pragma unroll
        for (std::uint32_t i = 0; i < slice; ++i)
          update[h * d + i0 + i] = kr[i];
      }
      if (lane == 0) {
        if (j == 0) {
          update[k_heads * d + h] = decay;
          update[k_heads * d + v_heads + h] = b;
        }
        update[k_heads * d + 2 * v_heads + h * d + j] = error;
      }
    }
  }
  if (!chained || chain_flush != 0) {
#pragma unroll
    for (std::uint32_t i = 0; i < slice; ++i) {
      S[i] = row[i];
    }
  }
}

/// RestoreGdnStateKernel's arithmetic for the four consecutive state
/// elements from `i` (a multiple of four); the loads and stores are 16 bytes.
__device__ __forceinline__ void RestoreGdnState4(
    float* state, const RollbackRows& snapshots, std::uint32_t keep,
    std::uint32_t k_heads, std::uint32_t v_heads, std::size_t i) {
  constexpr std::uint32_t d = kGdnDim;
  const auto h = i / (d * d);
  const auto j = (i / d) % d;
  const auto k0 = i % d;
  const float4 base = *reinterpret_cast<const float4*>(snapshots.rows[0] + i);
  float value[4] = {base.x, base.y, base.z, base.w};
  for (std::uint32_t t = 1; t < keep; ++t) {
    const auto* update = snapshots.rows[t];
    const float decay = update[k_heads * d + h];
    const float beta = update[k_heads * d + v_heads + h];
    const float error = update[k_heads * d + 2 * v_heads + h * d + j];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const auto k = k0 + e;
      const float key = update[(h % k_heads) * d + k];
      const float correction = __fmul_rn(error, key);
      value[e] = (k + 1) % (d / kGdnLanes) == 0
                     ? GdnLastUpdate(value[e], decay, error, key, beta)
                     : __fmaf_rn(beta, correction, __fmul_rn(value[e], decay));
    }
  }
  *reinterpret_cast<float4*>(state + i) =
      make_float4(value[0], value[1], value[2], value[3]);
}

/// Every layer's RestoreGdnState and convolution history copy in one launch:
/// grid row y is layer y; its threads cover the state, then the history, four
/// floats each.
__global__ void RestoreGdnLayersKernel(GdnRestoreLayers layers,
                                       std::uint32_t keep,
                                       std::uint32_t k_heads,
                                       std::uint32_t v_heads,
                                       std::uint32_t conv_elems) {
  const std::size_t state4 = std::size_t{v_heads} * kGdnDim * kGdnDim / 4;
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  const std::uint32_t l = blockIdx.y;
  if (i < state4) {
    RestoreGdnState4(layers.state[l], layers.rows[l], keep, k_heads, v_heads,
                     i * 4);
    return;
  }
  const std::size_t c = i - state4;
  if (c < conv_elems / 4) {
    reinterpret_cast<float4*>(layers.conv[l])[c] =
        reinterpret_cast<const float4*>(layers.conv_src[l])[c];
  }
}

__global__ void RestoreGdnStateKernel(float* state, RollbackRows snapshots,
                                      std::uint32_t keep, std::uint32_t k_heads,
                                      std::uint32_t v_heads) {
  constexpr std::uint32_t d = kGdnDim;
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i >= std::size_t{v_heads} * d * d)
    return;
  const auto h = i / (d * d);
  const auto j = (i / d) % d;
  const auto k = i % d;
  float value = snapshots.rows[0][i];
  for (std::uint32_t t = 1; t < keep; ++t) {
    const auto* update = snapshots.rows[t];
    const float key = update[(h % k_heads) * d + k];
    const float decay = update[k_heads * d + h];
    const float beta = update[k_heads * d + v_heads + h];
    const float error = update[k_heads * d + 2 * v_heads + h * d + j];
    const float correction = __fmul_rn(error, key);
    value = (k + 1) % (d / kGdnLanes) == 0
                ? GdnLastUpdate(value, decay, error, key, beta)
                : __fmaf_rn(beta, correction, __fmul_rn(value, decay));
  }
  state[i] = value;
}

/// Per-head RMSNorm of the raw attention rows and the sigmoid output gate,
/// one wave per (token, head) row.
/// A non-null `out_q8` receives the row quantized into the tiled Q8 layout
/// of the ssm_out projection (K = v_heads * d) in place of the F32 row:
/// each wave-wide slice of 32 lanes is one K block. Otherwise a non-null
/// `out_q8_1` also receives the F32 rows' unpadded Q8_1 rows.
template<bool kBatch>
__global__ void GdnEpilogueKernel(const float* raw, const float* z,
                                  std::uint32_t z_stride, const float* norm_w,
                                  float* out, void* out_q8, __half* out_half,
                                  std::uint32_t n_rows, std::uint32_t v_heads,
                                  float eps, const GdnBatchItem* batch,
                                  std::uint32_t active, void* out_q8_1) {
  if constexpr (kBatch) {
    if ((active & (1U << blockIdx.z)) == 0)
      return;
    const auto& item = batch[blockIdx.z];
    raw = item.raw;
    z = item.z;
    out = item.out;
    n_rows = item.n_tokens * v_heads;
  }
  constexpr std::uint32_t d = kGdnDim;
  const std::uint32_t lane = threadIdx.x % warpSize;
  const std::size_t row =
      blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  if (row >= n_rows) {
    return;
  }
  // z rows are [t][v_heads*d] with a caller-side row stride.
  const float* zrow = z + (row / v_heads) * z_stride + (row % v_heads) * d;
  const std::uint32_t per_lane = d / warpSize;
  const float* src = raw + row * d;
  float v[d / 32];
  float ss = 0.0f;
#pragma unroll
  for (std::uint32_t r = 0; r < per_lane; ++r) {
    v[r] = src[r * warpSize + lane];
    ss += v[r] * v[r];
  }
  const float scale = rsqrtf(WaveSum(ss) / static_cast<float>(d) + eps);
  if (out_q8 == nullptr) {
#pragma unroll
    for (std::uint32_t r = 0; r < per_lane; ++r) {
      const std::uint32_t i = r * warpSize + lane;
      const float value = v[r] * scale * norm_w[i] * SigmoidF(zrow[i]);
      if (out_half != nullptr) {
        out_half[row * d + i] = __float2half_rn(value);
      } else {
        out[row * d + i] = value;
        if (out_q8_1 != nullptr)
          QuantizeQ8_1Lane(value, out_q8_1, row * d + i);
      }
    }
    return;
  }
  const std::size_t tok = row / v_heads;
  const std::size_t head = row % v_heads;
  const std::size_t num_blocks = (static_cast<std::size_t>(v_heads) * d) / 32;
  const std::size_t tl = tok % kQ8ActTileTokens;
#pragma unroll
  for (std::uint32_t r = 0; r < per_lane; ++r) {
    const std::uint32_t i = r * warpSize + lane;
    const float n = v[r] * scale * norm_w[i] * SigmoidF(zrow[i]);
    float max_abs = fabsf(n);
    for (int off = 16; off > 0; off >>= 1) {
      max_abs = fmaxf(max_abs, XorLane(max_abs, off));
    }
    const float dq = max_abs / 127.0F;
    const float id = (dq != 0.0F) ? (1.0F / dq) : 0.0F;
    const auto q = static_cast<std::int8_t>(roundf(n * id));
    const std::size_t kb = ((head * d) + (r * warpSize)) / 32;
    std::int8_t* tile =
        Q8ActTile(out_q8, num_blocks, tok / kQ8ActTileTokens, kb);
    tile[((lane >> 4u) * 256) + (tl * 16) + (lane & 15u)] = q;
    if (lane == 0) {
      *reinterpret_cast<float*>(tile + kQ8ActScaleOffset +
                                (tl * sizeof(float))) = dq;
    }
  }
}

/// Per-head RMSNorm and sigmoid output gate of one (token, head) row of the
/// raw attention, `row` = token * v_heads + head, by one wave: lane `lane`
/// holds elements r * 32 + lane of the row in v[r], of z in zv[r] and of the
/// norm weights in nw[r]. Writes the layouts GdnEpilogueKernel documents,
/// with its arithmetic: the products, sums and FMA that kernel compiles to are
/// spelled out, since inlined elsewhere fast-math reorders them.
__device__ __forceinline__ void GdnEpilogueRow(
    const float (&v)[kGdnDim / 32], const float (&zv)[kGdnDim / 32],
    const float (&nw)[kGdnDim / 32], std::size_t row, std::uint32_t lane,
    std::uint32_t v_heads, float eps, float* out, void* out_q8,
    __half* out_half, void* out_q8_1) {
  constexpr std::uint32_t d = kGdnDim;
  const std::uint32_t per_lane = d / warpSize;
  float ss = v[0] * v[0];
#pragma unroll
  for (std::uint32_t r = 1; r < per_lane; ++r) {
    ss = __builtin_fmaf(v[r], v[r], ss);
  }
  const float total = Materialize(WaveSum(ss));
  const float scale =
      rsqrtf(__builtin_fmaf(total, 1.0F / static_cast<float>(d), eps));
  const auto normed = [&](std::uint32_t r) {
    return Materialize(Materialize(v[r] * scale) * nw[r]) * SigmoidF(zv[r]);
  };
  if (out_q8 == nullptr) {
#pragma unroll
    for (std::uint32_t r = 0; r < per_lane; ++r) {
      const std::uint32_t i = r * warpSize + lane;
      const float value = normed(r);
      if (out_half != nullptr) {
        out_half[row * d + i] = __float2half_rn(value);
      } else {
        out[row * d + i] = value;
        if (out_q8_1 != nullptr)
          QuantizeQ8_1Lane(value, out_q8_1, row * d + i);
      }
    }
    return;
  }
  const std::size_t tok = row / v_heads;
  const std::size_t head = row % v_heads;
  const std::size_t num_blocks = (static_cast<std::size_t>(v_heads) * d) / 32;
  const std::size_t tl = tok % kQ8ActTileTokens;
#pragma unroll
  for (std::uint32_t r = 0; r < per_lane; ++r) {
    const float n = normed(r);
    float max_abs = fabsf(n);
    for (int off = 16; off > 0; off >>= 1) {
      max_abs = fmaxf(max_abs, XorLane(max_abs, off));
    }
    const float dq = max_abs / 127.0F;
    const float id = (dq != 0.0F) ? (1.0F / dq) : 0.0F;
    const auto q = static_cast<std::int8_t>(roundf(n * id));
    const std::size_t kb = ((head * d) + (r * warpSize)) / 32;
    std::int8_t* tile =
        Q8ActTile(out_q8, num_blocks, tok / kQ8ActTileTokens, kb);
    tile[((lane >> 4u) * 256) + (tl * 16) + (lane & 15u)] = q;
    if (lane == 0) {
      *reinterpret_cast<float*>(tile + kQ8ActScaleOffset +
                                (tl * sizeof(float))) = dq;
    }
  }
}

// Two-row LDS reuse adapted from mikealanni/gufo f450218743bc (MIT).
/// Prefill Gated DeltaNet of one value head per block over convolved rows:
/// the q/k norms and gates, the row-split recurrence and the epilogue in one
/// launch, each value by the expressions the separate kernels used, so the
/// recurrent state and every row still depend only on the rows before them
/// (any split of a prompt into passes gives the same bytes).
///
/// Recurrence: four lanes own the 32-key slices of a row, eight row groups
/// share a wave and each lane carries kGdnRows state rows; eight waves cover
/// the head's 128 rows. A token's q/k slices are read from LDS once per lane
/// and applied to both rows. Every row keeps its per-lane summation order and
/// DPP reduction.
///
/// Windows of four tokens pass through LDS slots; loads run three windows
/// ahead (the conv output is far larger than the caches). Every thread issues
/// the same three loads per window, so the compiler's in-order wait for a
/// window's registers does not also drain the later windows' loads: waves
/// 0-3 load one token's q and k (lane l: float4 l), whose norms and q.k they
/// reduce at commit; waves 4-7 one token's v rows and z; every lane a gate,
/// which lanes 0 and 1 of the v waves keep. The finished rows of a window
/// wait in LDS for the epilogue, which waves 0-3 run after even windows and
/// 4-7 after odd ones (wave w takes token w % 4). Each instance writes one
/// GdnOutput layout.
constexpr int kGdnPrefillWaves = 8;

enum class GdnOutput { kF32, kF32Q8_1, kHalf, kQ8 };

template<GdnOutput kOutput>
__launch_bounds__(kGdnPrefillWaves * 32) __global__
    void GdnPrefillKernel(const float* conv_out, const float* alpha_beta,
                          const float* a, const float* dt, const float* z,
                          std::uint32_t z_stride, const float* norm_w,
                          float* state, float* out, void* out_q8,
                          __half* out_half, void* out_q8_1,
                          std::uint32_t n_tokens, std::uint32_t k_heads,
                          std::uint32_t v_heads, float eps) {
  constexpr int kRows = kGdnRows;
  constexpr int kWaves = kGdnPrefillWaves;
  constexpr int d = kGdnDim;
  constexpr int kKeysPerLane = 32;
  constexpr int kVec = kKeysPerLane / 4;
  constexpr int kLanesPerRow = d / kKeysPerLane;
  constexpr int kRowsPerWave = (32 / kLanesPerRow) * kRows;
  constexpr int kW = kGdnWindow;
  constexpr int kAhead = kGdnWindowsAhead;
  constexpr int kPerLane = d / 32;
  static_assert(kRowsPerWave * kWaves == d, "one head per block");
  static_assert(2 * kW == kWaves, "one load wave per token for q/k and v");
  static_assert(d == 32 * 4, "one float4 of q, k, v or z per lane and token");
  const int h = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int segment = lane % kLanesPerRow;
  const int row_group = lane / kLanesPerRow;
  const int kh = h % k_heads;
  const int vec0 = segment * kVec;
  const int channels = 2 * k_heads * d + v_heads * d;
  const int last = static_cast<int>(n_tokens) - 1;
  const int n_windows = (static_cast<int>(n_tokens) + kW - 1) / kW;

  // Row rr of this lane within the head.
  const auto row_local = [&](int rr) {
    return wave * kRowsPerWave + rr * (32 / kLanesPerRow) + row_group;
  };

  // q and k rows, the head's v rows and the three scales and two gates per
  // token in two window slots; the raw output rows in two, and z in three:
  // a window's z is committed with it, while the previous window's epilogue
  // may still read its own.
  __shared__ float4 s_qk[2][2][kW][d / 4];
  __shared__ float4 s_v[2][kW][d / 4];
  __shared__ float s_misc[2][kW][5];
  __shared__ float s_o[2][kW][d];
  __shared__ float4 s_z[3][kW][d / 4];

  float4 s[kRows][kVec];
#pragma unroll
  for (int rr = 0; rr < kRows; ++rr) {
    const auto* state4 = reinterpret_cast<const float4*>(
        state + (static_cast<std::size_t>(h) * d + row_local(rr)) * d);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      s[rr][i] = state4[vec0 + i];
    }
  }

  const bool qk_wave = wave < kW;
  const int load_token = wave % kW;
  // q or v, then k or z: float4 `lane` of the token's rows.
  const float* src0 =
      conv_out + (qk_wave ? kh * d : (2 * k_heads + h) * d) + lane * 4;
  const float* src1 = qk_wave ? src0 + k_heads * d : z + h * d + lane * 4;
  const std::size_t stride1 = qk_wave ? channels : z_stride;
  // Even lanes load alpha, odd lanes beta.
  const float* gate_src = alpha_beta + h + (lane % 2 == 1 ? v_heads : 0);
  const float a_h = a[h];
  const float dt_h = dt[h];
  // A token's 32 q/k float4 are stored [i][segment] so the four segments of
  // a row's lanes read adjacent 16-byte chunks.
  const int qk_slot = ((lane % kVec) * kLanesPerRow) + (lane / kVec);

  struct Window {
    float4 x0;
    float4 x1;
    float gate;
  };
  Window r0;
  Window r1;
  Window r2;
  // Past the last token the rows are clamped to it and never used.
  const auto load_window = [&](int w, Window& r) {
    const auto t = static_cast<std::size_t>(min((w * kW) + load_token, last));
    r.x0 = *reinterpret_cast<const float4*>(src0 + t * channels);
    r.x1 = *reinterpret_cast<const float4*>(src1 + t * stride1);
    r.gate = gate_src[t * 2 * v_heads];
  };
  const auto commit_window = [&](const Window& r, int lds, int zslot) {
    if (qk_wave) {
      const float4 q4 = r.x0;
      const float4 k4 = r.x1;
      s_qk[lds][0][load_token][qk_slot] = q4;
      s_qk[lds][1][load_token][qk_slot] = k4;
      // The products and sums of the former standalone norm kernel, spelled
      // out: inlined here, fast-math reassociated them (and added eps before
      // the last butterfly step).
      const auto dot4 = [](float4 x, float4 y) {
        return Materialize(__builtin_fmaf(
            x.w, y.w,
            __builtin_fmaf(x.z, y.z, __builtin_fmaf(x.y, y.y, x.x * y.x))));
      };
      float qs = dot4(q4, q4);
      float ks = dot4(k4, k4);
      float kq = dot4(k4, q4);
#pragma unroll
      for (unsigned offset = 16; offset > 0; offset >>= 1) {
        qs = Materialize(qs + XorLane(qs, offset));
        ks = Materialize(ks + XorLane(ks, offset));
        kq = Materialize(kq + XorLane(kq, offset));
      }
      if (lane == 0) {
        s_misc[lds][load_token][0] = rsqrtf(ks + eps);
        s_misc[lds][load_token][1] =
            rsqrtf(qs + eps) * rsqrtf(static_cast<float>(d));
        s_misc[lds][load_token][2] = kq;
      }
    } else {
      s_v[lds][load_token][lane] = r.x0;
      s_z[zslot][load_token][lane] = r.x1;
      if (lane == 0) {
        s_misc[lds][load_token][3] = __expf(a_h * SoftplusF(r.gate + dt_h));
      } else if (lane == 1) {
        s_misc[lds][load_token][4] = SigmoidF(r.gate);
      }
    }
  };

  const int epilogue_group = wave / kW;
  float nw[kPerLane];
#pragma unroll
  for (int r = 0; r < kPerLane; ++r) {
    nw[r] = norm_w[r * 32 + lane];
  }
  const auto epilogue = [&](int w, int zslot) {
    const int t = (w * kW) + load_token;
    if (t >= static_cast<int>(n_tokens)) {
      return;
    }
    const auto* zrow = reinterpret_cast<const float*>(s_z[zslot][load_token]);
    float v[kPerLane];
    float zv[kPerLane];
#pragma unroll
    for (int r = 0; r < kPerLane; ++r) {
      v[r] = s_o[w & 1][load_token][r * 32 + lane];
      zv[r] = zrow[r * 32 + lane];
    }
    GdnEpilogueRow(v, zv, nw, (static_cast<std::size_t>(t) * v_heads) + h, lane,
                   v_heads, eps, out,
                   kOutput == GdnOutput::kQ8 ? out_q8 : nullptr,
                   kOutput == GdnOutput::kHalf ? out_half : nullptr,
                   kOutput == GdnOutput::kF32Q8_1 ? out_q8_1 : nullptr);
  };
  // Only LDS needs ordering at the window barriers; a full __syncthreads
  // would also drain the loads still in flight for later windows.
  const auto lds_barrier = [] {
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_s_barrier();
    asm volatile("" ::: "memory");
  };

  load_window(0, r0);
  load_window(1, r1);
  load_window(2, r2);
  commit_window(r0, 0, 0);
  lds_barrier();
  // Window w = 3m + k: `cur` held it (committed already) and takes window
  // w + 3; `next` holds window w + 1, committed after this window's tokens.
  const auto window = [&](int w, int k, Window& cur, const Window& next) {
    if (w >= n_windows) {
      return;
    }
    const int lds = w & 1;
    load_window(w + kAhead, cur);
    const int t_end = min(kW, static_cast<int>(n_tokens) - (w * kW));
    for (int tl = 0; tl < t_end; ++tl) {
      const float4* q4 = s_qk[lds][0][tl];
      const float4* k4 = s_qk[lds][1][tl];
      // Wave-uniform: from an SGPR, the decays pair into dual issues.
      const float decay = __builtin_bit_cast(
          float, __builtin_amdgcn_readfirstlane(
                     __builtin_bit_cast(int, s_misc[lds][tl][3])));
      float u[kRows];
      float p[kRows];
      float4 kc[kVec];
      // Each row's u and p are one sequential FMA chain over its 32 keys in
      // natural order, the first term a plain product: the order the
      // single-row kernel compiled to, written out so it cannot change.
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        const float4 qv = q4[(i * kLanesPerRow) + segment];
        kc[i] = k4[(i * kLanesPerRow) + segment];
#pragma unroll
        for (int rr = 0; rr < kRows; ++rr) {
          s[rr][i].x *= decay;
          s[rr][i].y *= decay;
          s[rr][i].z *= decay;
          s[rr][i].w *= decay;
          if (i == 0) {
            u[rr] = s[rr][i].x * kc[i].x;
            p[rr] = s[rr][i].x * qv.x;
          } else {
            u[rr] = __builtin_fmaf(s[rr][i].x, kc[i].x, u[rr]);
            p[rr] = __builtin_fmaf(s[rr][i].x, qv.x, p[rr]);
          }
          u[rr] = __builtin_fmaf(s[rr][i].y, kc[i].y, u[rr]);
          p[rr] = __builtin_fmaf(s[rr][i].y, qv.y, p[rr]);
          u[rr] = __builtin_fmaf(s[rr][i].z, kc[i].z, u[rr]);
          p[rr] = __builtin_fmaf(s[rr][i].z, qv.z, p[rr]);
          u[rr] = __builtin_fmaf(s[rr][i].w, kc[i].w, u[rr]);
          p[rr] = __builtin_fmaf(s[rr][i].w, qv.w, p[rr]);
        }
      }
      const float inv_k = s_misc[lds][tl][0];
      const float q_scale = s_misc[lds][tl][1];
      const float kq = s_misc[lds][tl][2];
      const float beta = s_misc[lds][tl][4];
#pragma unroll
      for (int rr = 0; rr < kRows; ++rr) {
        GdnRowReduce(u[rr], p[rr]);
        const int row = row_local(rr);
        const float v = reinterpret_cast<const float*>(s_v[lds][tl])[row];
        // (v - u * inv_k) * beta with the product fused into the subtract.
        float delta = __builtin_fmaf(-u[rr], inv_k, v) * beta;
        // Keeps fast-math from folding beta * inv_k across the two products.
        asm volatile("" : "+v"(delta));
        const float update = delta * inv_k;
        // The row's four lanes hold the same reduced value and store it
        // together: a branch here would split the rows' code into separate
        // blocks and serialize their FMA chains.
        s_o[lds][tl][row] = __builtin_fmaf(kq, update, p[rr]) * q_scale;
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
          s[rr][i].x = __builtin_fmaf(update, kc[i].x, s[rr][i].x);
          s[rr][i].y = __builtin_fmaf(update, kc[i].y, s[rr][i].y);
          s[rr][i].z = __builtin_fmaf(update, kc[i].z, s[rr][i].z);
          s[rr][i].w = __builtin_fmaf(update, kc[i].w, s[rr][i].w);
        }
      }
    }
    // The other q/k/v slot was last read one window ago (before the
    // previous barrier), so window w + 1 goes in without a second barrier.
    // Its output rows were read by the previous window's epilogue, which
    // finished before this window started.
    if (w + 1 < n_windows) {
      commit_window(next, lds ^ 1, (k + 1) % 3);
    }
    lds_barrier();
    if (epilogue_group == lds) {
      epilogue(w, k);
    }
  };
  for (int w = 0; w < n_windows; w += kAhead) {
    window(w, 0, r0, r1);
    window(w + 1, 1, r1, r2);
    window(w + 2, 2, r2, r0);
  }
#pragma unroll
  for (int rr = 0; rr < kRows; ++rr) {
    auto* state4 = reinterpret_cast<float4*>(
        state + (static_cast<std::size_t>(h) * d + row_local(rr)) * d);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      state4[vec0 + i] = s[rr][i];
    }
  }
}

/// Row j of the rolling state after token t is row (t + 1 + j) of the
/// concatenation [history ; rows], for any history depth `hist`.
__global__ void RollingSnapshotKernel(
    const float* rows, std::uint32_t row_stride, const float* history,
    RollbackRows snapshots, std::uint32_t n_tokens, std::uint32_t channels,
    std::uint32_t hist) {
  const std::size_t idx =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  const std::size_t per_token = static_cast<std::size_t>(hist) * channels;
  if (idx >= per_token * n_tokens) {
    return;
  }
  const std::uint32_t t = idx / per_token;
  const std::uint32_t j = (idx % per_token) / channels;
  const std::uint32_t c = idx % channels;
  const std::uint32_t src = t + 1 + j;
  snapshots.rows[t][idx % per_token] =
      src < hist ? history[static_cast<std::size_t>(src) * channels + c]
                 : rows[static_cast<std::size_t>(src - hist) * row_stride + c];
}

/// Causal conv over the chunk with the rolling state, SiLU applied.
__global__ void SsmConvKernel(const float* qkv, std::uint32_t qkv_stride,
                              const float* w, const float* conv_state,
                              float* out, std::uint32_t n_tokens,
                              std::uint32_t channels, std::uint32_t kernel) {
  const std::size_t idx =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (idx >= static_cast<std::size_t>(n_tokens) * channels) {
    return;
  }
  const std::uint32_t t = idx / channels;
  const std::uint32_t c = idx % channels;
  float acc = 0.0f;
  for (std::uint32_t k = 0; k < kernel; ++k) {
    const std::int32_t src_t = static_cast<std::int32_t>(t) -
                               static_cast<std::int32_t>(kernel - 1 - k);
    const float v =
        src_t >= 0 ? qkv[static_cast<std::size_t>(src_t) * qkv_stride + c]
                   : conv_state[static_cast<std::size_t>(kernel - 1 + src_t) *
                                    channels +
                                c];
    acc += w[static_cast<std::size_t>(c) * kernel + k] * v;
  }
  out[idx] = SiluF(acc);
}

/// SsmConvKernel with one thread per (channel, kTokensPerThread tokens) for
/// the 4-tap kernel: the taps stay in one float4 and the window slides in
/// registers, so a token costs one load and one store instead of eight
/// loads. Lanes run along channels, so every access is a contiguous row.
constexpr std::uint32_t kSsmConvTaps = 4;
constexpr std::uint32_t kSsmConvTokensPerThread = 8;
/// The four-tap convolution of one channel, SiLU applied, in one pinned
/// F32 order. Every route uses it: a prefill pass of eight rows or fewer
/// (SsmConv4Kernel<true, ...>), a wider one (SsmConv4Kernel<false, ...>) and
/// the fused projection over its LDS tile, so a token's convolution does not
/// depend on the pass width.
__device__ __forceinline__ float SsmConv4Value(float4 w, float x0, float x1,
                                               float x2, float x3) {
  float acc = __fmaf_rn(w.x, x0, __fmul_rn(w.y, x1));
  acc = __fmaf_rn(w.z, x2, acc);
  acc = __fmaf_rn(w.w, x3, acc);
  return SiluF(acc);
}

template<bool kSaveHistory, bool kBatch>
__global__ void SsmConv4Kernel(const float* qkv, std::uint32_t qkv_stride,
                               const float* w, float* conv_state, float* out,
                               std::uint32_t n_tokens, std::uint32_t channels,
                               RollbackRows snapshots,
                               const GdnBatchItem* batch,
                               std::uint32_t active) {
  if constexpr (kBatch) {
    if ((active & (1U << blockIdx.z)) == 0)
      return;
    const auto& item = batch[blockIdx.z];
    qkv = item.qkv;
    conv_state = item.conv_state;
    out = item.conv_scratch;
    n_tokens = item.n_tokens;
  }
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels) {
    return;
  }
  const std::uint32_t t0 = blockIdx.y * kSsmConvTokensPerThread;
  const float4 taps = *reinterpret_cast<const float4*>(w + c * kSsmConvTaps);
  // window[i] holds token t0 - 3 + i.
  float window[kSsmConvTaps - 1];
#pragma unroll
  for (std::uint32_t i = 0; i < kSsmConvTaps - 1; ++i) {
    const std::int32_t src_t =
        static_cast<std::int32_t>(t0) - 3 + static_cast<std::int32_t>(i);
    window[i] =
        src_t >= 0
            ? qkv[static_cast<std::size_t>(src_t) * qkv_stride + c]
            : conv_state[static_cast<std::size_t>(kSsmConvTaps - 1 + src_t) *
                             channels +
                         c];
  }
#pragma unroll
  for (std::uint32_t i = 0; i < kSsmConvTokensPerThread; ++i) {
    const std::uint32_t t = t0 + i;
    if (t >= n_tokens) {
      break;
    }
    const float v = qkv[static_cast<std::size_t>(t) * qkv_stride + c];
    out[static_cast<std::size_t>(t) * channels + c] =
        SsmConv4Value(taps, window[0], window[1], window[2], v);
    window[0] = window[1];
    window[1] = window[2];
    window[2] = v;
    if constexpr (kSaveHistory) {
      if ((kBatch ? batch[blockIdx.z].conv_snapshots.rows[0]
                  : snapshots.rows[0]) != nullptr &&
          t + 1 < n_tokens) {
        float* snapshot = kBatch ? batch[blockIdx.z].conv_snapshots.rows[t]
                                 : snapshots.rows[t];
#pragma unroll
        for (std::uint32_t j = 0; j < kSsmConvTaps - 1; ++j)
          snapshot[std::size_t{j} * channels + c] = window[j];
      }
    }
  }
  if constexpr (kSaveHistory) {
    // Only one token tile may update history: each channel then has one
    // owner, which has already consumed all three original history values.
#pragma unroll
    for (std::uint32_t j = 0; j < kSsmConvTaps - 1; ++j)
      conv_state[std::size_t{j} * channels + c] = window[j];
  }
}

__global__ void UnpackQGateKernel(const float* qg, std::uint32_t qg_stride,
                                  float* q, float* gate, float* k, float* v,
                                  std::uint32_t heads, std::uint32_t d,
                                  std::uint32_t kv_width) {
  const std::uint32_t t = blockIdx.x;
  const std::size_t width = static_cast<std::size_t>(heads) * d;
  const float* row = qg + static_cast<std::size_t>(t) * qg_stride;
  for (std::size_t i = threadIdx.x; i < width; i += blockDim.x) {
    const std::uint32_t h = i / d;
    const std::uint32_t j = i % d;
    q[t * width + i] = row[h * 2 * d + j];
    gate[t * width + i] = row[h * 2 * d + d + j];
  }
  // A stacked [q|gate ; k ; v] projection carries k and v after the heads.
  if (k != nullptr) {
    for (std::size_t i = threadIdx.x; i < kv_width; i += blockDim.x) {
      k[t * kv_width + i] = row[2 * width + i];
      v[t * kv_width + i] = row[2 * width + kv_width + i];
    }
  }
}

// Keep each head's original eight-wave reduction. Heads in a block share
// rotary angles; normalization statistics remain independent.
template<std::uint32_t kHeadsPerBlock>
__global__ void PrepareAttentionKernel(
    const float* __restrict__ packed, std::uint32_t stride,
    const float* __restrict__ q_gamma, const float* __restrict__ k_gamma,
    float* __restrict__ q, float* __restrict__ gate,
    __half* __restrict__ k_cache, __half* __restrict__ v_cache,
    std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t d,
    std::uint32_t rotary, const std::uint32_t* start_pos, float theta,
    float eps, const qwen::vision::DeviceRope* rope) {
  __shared__ float partial[kHeadsPerBlock][8];
  __shared__ float norm[kHeadsPerBlock][256];
  const std::uint32_t t = blockIdx.x, first = blockIdx.y * kHeadsPerBlock,
                      tid = threadIdx.x;
  const std::uint32_t lane = tid % 32, wave = tid / 32;
  const std::uint32_t live = min(kHeadsPerBlock, heads + kv_heads - first);
  const std::size_t width = std::size_t(heads) * d,
                    kv_width = std::size_t(kv_heads) * d;
  const float* row = packed + std::size_t(t) * stride;
  float values[kHeadsPerBlock];
#pragma unroll
  for (std::uint32_t j = 0; j < kHeadsPerBlock; ++j) {
    const std::uint32_t h = first + j;
    const bool query = h < heads;
    const std::uint32_t head = query ? h : h - heads;
    values[j] = j < live && tid < d
                    ? row[(query ? head * 2 * d : 2 * width + head * d) + tid]
                    : 0.0f;
    float ss = values[j] * values[j];
    // Match the separate RMS kernel's rounded square before its reduction.
    // Otherwise fast-math can contract it with the first shuffle addition.
    asm volatile("" : "+v"(ss));
    ss = WaveSum(ss);
    if (lane == 0)
      partial[j][wave] = ss;
  }
  __syncthreads();
#pragma unroll
  for (std::uint32_t j = 0; j < kHeadsPerBlock; ++j) {
    if (j >= live)
      continue;
    const std::uint32_t h = first + j;
    const bool query = h < heads;
    const std::uint32_t head = query ? h : h - heads;
    float total = 0.0f;
    for (int w = 0; w < static_cast<int>(blockDim.x / warpSize); ++w)
      total = Materialize(total + partial[j][w]);
    const float scale = rsqrtf(total / static_cast<float>(d) + eps);
    const float* gamma = query ? q_gamma : k_gamma;
    if (tid < d) {
      norm[j][tid] = values[j] * scale * (gamma != nullptr ? gamma[tid] : 1.0f);
      if (query)
        gate[std::size_t(t) * width + head * d + tid] =
            row[head * 2 * d + d + tid];
      else
        v_cache[std::size_t(*start_pos + t) * kv_width + head * d + tid] =
            __float2half(row[2 * width + kv_width + head * d + tid]);
    }
  }
  __syncthreads();
  const std::uint32_t half = rotary / 2;
  float sine = 0.0f, cosine = 0.0f;
  if (tid < half) {
    const float freq = powf(
        theta, -2.0f * static_cast<float>(tid) / static_cast<float>(rotary));
    sincosf(qwen::vision::RopePosition(rope, *start_pos + t, tid) * freq, &sine,
            &cosine);
  }
#pragma unroll
  for (std::uint32_t j = 0; j < kHeadsPerBlock; ++j) {
    if (j >= live)
      continue;
    const std::uint32_t h = first + j;
    const bool query = h < heads;
    const std::uint32_t head = query ? h : h - heads;
    if (tid < half) {
      const float a = norm[j][tid], b = norm[j][tid + half];
      const float lo = __fmaf_rn(a, cosine, -__fmul_rn(b, sine)),
                  hi = __fmaf_rn(a, sine, __fmul_rn(b, cosine));
      if (query) {
        q[std::size_t(t) * width + head * d + tid] = lo;
        q[std::size_t(t) * width + head * d + tid + half] = hi;
      } else {
        k_cache[std::size_t(*start_pos + t) * kv_width + head * d + tid] =
            __float2half(lo);
        k_cache[std::size_t(*start_pos + t) * kv_width + head * d + tid +
                half] = __float2half(hi);
      }
    }
    if (tid >= rotary && tid < d) {
      if (query)
        q[std::size_t(t) * width + head * d + tid] = norm[j][tid];
      else
        k_cache[std::size_t(*start_pos + t) * kv_width + head * d + tid] =
            __float2half(norm[j][tid]);
    }
  }
}

__global__ void RopeKernel(float* x, std::uint32_t heads, std::uint32_t d,
                           std::uint32_t rotary_dim,
                           const std::uint32_t* start_pos, float theta,
                           const qwen::vision::DeviceRope* rope) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t half = rotary_dim / 2;
  // The (sin, cos) pair depends only on i, not the head: compute once per i
  // instead of heads times, and keep the original rounded FMA order.
  __shared__ float s_sin[128];
  __shared__ float s_cos[128];
  for (std::uint32_t i = threadIdx.x; i < half; i += blockDim.x) {
    const float freq = powf(
        theta, -2.0f * static_cast<float>(i) / static_cast<float>(rotary_dim));
    sincosf(qwen::vision::RopePosition(rope, *start_pos + t, i) * freq,
            &s_sin[i], &s_cos[i]);
  }
  __syncthreads();
  for (std::uint32_t idx = threadIdx.x; idx < heads * half; idx += blockDim.x) {
    const std::uint32_t h = idx / half;
    const std::uint32_t i = idx % half;
    float* v = x + (static_cast<std::size_t>(t) * heads + h) * d;
    const float s = s_sin[i];
    const float c = s_cos[i];
    const float a = v[i];
    const float b = v[i + half];
    // Same rounding as the fused PrepareAttentionKernel, so both routes are
    // bit-identical whatever the compiler contracts.
    v[i] = __fmaf_rn(a, c, -__fmul_rn(b, s));
    v[i + half] = __fmaf_rn(a, s, __fmul_rn(b, c));
  }
}

__global__ void StoreKvKernel(const float* src, __half* cache,
                              std::uint32_t row_dim,
                              const std::uint32_t* start_pos) {
  const std::uint32_t t = blockIdx.x;
  for (std::uint32_t i = threadIdx.x; i < row_dim; i += blockDim.x) {
    cache[static_cast<std::size_t>(*start_pos + t) * row_dim + i] =
        __float2half(src[static_cast<std::size_t>(t) * row_dim + i]);
  }
}

__global__ void StoreRowsKernel(const float* src, float* dst,
                                std::uint32_t row_dim,
                                const std::uint32_t* start_pos,
                                std::uint32_t capacity) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t row = (*start_pos + t) & (capacity - 1);
  for (std::uint32_t i = threadIdx.x; i < row_dim; i += blockDim.x) {
    dst[static_cast<std::size_t>(row) * row_dim + i] =
        src[static_cast<std::size_t>(t) * row_dim + i];
  }
}

/// grid: the most blocks a batch can complete. Block b pools raw keys
/// [b*ratio, (b+1)*ratio) once every one of them is stored, i.e. for
/// b in [*first_block, (*start_pos + n_tokens) / ratio).
__global__ void PoolBlocksKernel(const float* raw, const float* gamma,
                                 __half* blocks,
                                 const std::uint32_t* first_block,
                                 const std::uint32_t* start_pos,
                                 std::uint32_t n_tokens, std::uint32_t ratio,
                                 std::uint32_t dim, std::uint32_t rotary_dim,
                                 float theta, float eps, std::uint32_t capacity,
                                 const qwen::vision::DeviceRope* rope) {
  __shared__ float v[256];
  __shared__ float shared[32];
  const std::uint32_t b = *first_block + blockIdx.x;
  if (b >= (*start_pos + n_tokens) / ratio) {
    return;
  }
  const std::uint32_t i = threadIdx.x;
  float mean = 0.0f;
  if (i < dim) {
    for (std::uint32_t r = 0; r < ratio; ++r) {
      const std::uint32_t row = (b * ratio + r) & (capacity - 1);
      mean = Materialize(mean + raw[static_cast<std::size_t>(row) * dim + i]);
    }
    mean /= static_cast<float>(ratio);
  }
  const float ss = BlockSum<true>(i < dim ? mean * mean : 0.0f, shared);
  const float scale = rsqrtf(ss / static_cast<float>(dim) + eps);
  if (i < dim) {
    v[i] = mean * scale * gamma[i];
  }
  __syncthreads();
  const std::uint32_t half = rotary_dim / 2;
  float outv = i < dim ? v[i] : 0.0f;
  if (i < rotary_dim) {
    const std::uint32_t p = i < half ? i : i - half;
    const float freq = powf(
        theta, -2.0f * static_cast<float>(p) / static_cast<float>(rotary_dim));
    float s = 0.0f;
    float c = 0.0f;
    sincosf(qwen::vision::RopePosition(rope, b * ratio, p) * freq, &s, &c);
    const float a = v[p];
    const float bb = v[p + half];
    outv = i < half ? a * c - bb * s : a * s + bb * c;
  }
  if (i < dim) {
    blocks[static_cast<std::size_t>(b) * dim + i] = __float2half_rn(outv);
  }
}

// F16 WMMA fragments (wave32): sixteen halves per lane, eight F32
// accumulators per lane.
using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;

__device__ __forceinline__ v8f Wmma(v16h a, v16h b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

// BF16 fragments carry the same sixteen 16-bit lanes.
using v16bf = __attribute__((ext_vector_type(16))) __bf16;

__device__ __forceinline__ v8f WmmaBf16(v16h a, v16h b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
      __builtin_bit_cast(v16bf, a), __builtin_bit_cast(v16bf, b), c);
}

// Keep indexer queries in F32: narrowing them before ranking can swap blocks
// at the selection boundary. A thread scores one key, reusing it across all
// four heads. Preserve the original wave32 F32 accumulation and reduction
// tree: even tiny changes can exchange blocks at the top-k boundary.
constexpr std::uint32_t kSelectHeads = 4;
constexpr std::uint32_t kSelectDim = 128;

// F16 fragments are used by attention and projection kernels below.
__device__ __forceinline__ v16h LoadFrag(const __half* p) {
  union {
    v16h f;
    uint4 u[2];
  } cvt;
  cvt.u[0] = *reinterpret_cast<const uint4*>(p);
  cvt.u[1] = *reinterpret_cast<const uint4*>(p + 8);
  return cvt.f;
}

/// SelectScoreKernel's score of key block `b` for one query row (kSelectHeads
/// x kSelectDim F32 values). SelectMarkKernel<.., true> rescores boundary
/// blocks with the same function, so both produce bitwise the same sums.
__device__ __forceinline__ float SelectScoreBlock(const float* row_query,
                                                  const __half* blocks,
                                                  std::uint32_t b) {
#pragma clang fp reassociate(off)
  // Load both stored halves together. Unpacking preserves their exact F32
  // values while avoiding a separate narrow memory load for each component.
  std::uint32_t key[kSelectDim / 2];
#pragma unroll
  for (unsigned i = 0; i < kSelectDim / 2; ++i)
    key[i] = reinterpret_cast<const std::uint32_t*>(
        blocks)[std::size_t{b} * kSelectDim / 2 + i];
  float total = 0.0F;
#if __clang_major__ >= 23
  // Newer LLVM versions hoist queries from all four unrolled heads,
  // overflowing the scalar register file. LLVM 23 also spills into private
  // memory. Keep one head live without changing the FMA or reduction order.
#pragma unroll 1
#else
#pragma unroll
#endif
  for (unsigned h = 0; h < kSelectHeads; ++h) {
    __builtin_amdgcn_sched_barrier(0);
    const auto* query = row_query + std::size_t{h} * kSelectDim;
    float partial[32];
#pragma unroll
    for (unsigned lane = 0; lane < 32; ++lane) {
      float dot = 0.0F;
#pragma unroll
      for (unsigned i = 0; i < 4; ++i) {
        const auto bits = static_cast<unsigned short>(
            key[(lane + i * 32) / 2] >> ((lane & 1) * 16));
        dot = fmaf(query[lane + i * 32], __half2float(__ushort_as_half(bits)),
                   dot);
      }
      partial[lane] = dot;
      // Bound query-load hoisting: keeping all 128 scalar values live spills
      // registers on gfx1151. Scheduling groups retain every FMA and sum.
      if ((lane + 1) % 16 == 0)
        __builtin_amdgcn_sched_barrier(0);
    }
#pragma unroll
    for (unsigned delta = 16; delta; delta >>= 1) {
#pragma unroll
      for (unsigned lane = 0; lane < delta; ++lane)
        partial[lane] += partial[lane + delta];
    }
    total += fmaxf(partial[0], 0.0F);
  }
  return total;
}

__global__ void SelectScoreKernel(const float* q, const __half* blocks,
                                  float* scores, std::uint32_t n_tokens,
                                  const std::uint32_t* start_pos,
                                  std::uint32_t first_token,
                                  std::uint32_t ratio, std::uint32_t budget,
                                  std::uint32_t max_blocks) {
#pragma clang fp reassociate(off)
  const auto t0 = blockIdx.x;
  const auto complete = (*start_pos + first_token + t0 + 1) / ratio;
  const auto b = blockIdx.y * blockDim.x + threadIdx.x;
  // The position comes from the device, the row size from the host: a block
  // past max_blocks has no score slot in this row.
  if (t0 >= n_tokens || complete <= budget || b >= complete || b >= max_blocks)
    return;
  const float total = SelectScoreBlock(
      q + std::size_t{t0} * kSelectHeads * kSelectDim, blocks, b);
  scores[std::size_t{t0} * max_blocks + b] = total;
}

// Indexer scores on the matrix cores, for prompt passes (SelectBlocks picks it
// above 8 rows; decode and draft verification keep SelectScoreKernel). A
// workgroup takes 32 rows (8 waves x 16 query rows: 4 rows x 4 heads) and
// sweeps up to kSelChunks x 128 key blocks staged through LDS. Queries enter as
// one f16 product, accumulated in f32: within about 5e-3 (relative) of
// SelectScoreKernel's F32 sums, not bit-identical (blocks at the top-k boundary
// can swap). Each row's arithmetic is the same however rows are grouped into
// launches. SelectMarkKernel<.., true> restores the exact selection: the last
// row tile also records each key dimension's largest magnitude (F16 bits) in
// key_max, which bounds every score's error (see kSelErrAcc).
constexpr std::uint32_t kSelTok = 32;
constexpr std::uint32_t kSelKeys = 128;
constexpr std::uint32_t kSelKStride = kSelectDim + 8;
constexpr std::uint32_t kSelChunks = 8;

__global__ __launch_bounds__(256) void SelectScoreWmmaKernel(
    const float* q, const __half* blocks, float* scores, std::uint32_t n_tokens,
    const std::uint32_t* start_pos, std::uint32_t first_token,
    std::uint32_t ratio, std::uint32_t budget, std::uint32_t max_blocks,
    std::uint32_t grid_blocks, std::uint32_t* key_max) {
  __shared__ __attribute__((aligned(16))) __half k_lds[kSelKeys * kSelKStride];
  __shared__ std::uint32_t dim_max[kSelectDim];
  // The last row tile stages every key any row of this launch scores.
  const bool track_max = blockIdx.x + 1 == gridDim.x;
  if (track_max && threadIdx.x < kSelectDim)
    dim_max[threadIdx.x] = 0;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wave = tid >> 5U;
  const std::uint32_t sub = lane & 15U;
  const std::uint32_t half_id = lane >> 4U;
  const std::uint32_t tok0 = blockIdx.x * kSelTok;
  const std::uint32_t start = *start_pos + first_token;
  // A fragment: lane sub holds query row sub = (token sub / 4, head sub % 4).
  const std::uint32_t row_tok = tok0 + wave * 4U + sub / 4U;
  const bool row_live = row_tok < n_tokens;
  const float* q_row =
      q + ((static_cast<std::size_t>(row_live ? row_tok : 0) * kSelectHeads) +
           (sub % 4U)) *
              kSelectDim;
  v16h qh[kSelectDim / 16];
#pragma unroll
  for (std::uint32_t ks = 0; ks < kSelectDim / 16; ++ks) {
#pragma unroll
    for (std::uint32_t j = 0; j < 16; j += 4) {
      const float4 v =
          row_live ? *reinterpret_cast<const float4*>(q_row + (ks * 16) + j)
                   : float4{0, 0, 0, 0};
      const float f[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (std::uint32_t u = 0; u < 4; ++u) {
        qh[ks][j + u] = static_cast<_Float16>(f[u]);
      }
    }
  }
  const std::uint32_t last_tok = min(tok0 + kSelTok, n_tokens) - 1U;
  const std::uint32_t limit =
      min(min((start + last_tok + 1U) / ratio, max_blocks), grid_blocks);
  const std::uint32_t key_base = blockIdx.y * kSelKeys * kSelChunks;
  for (std::uint32_t c = 0; c < kSelChunks; ++c) {
    const std::uint32_t k0 = key_base + (c * kSelKeys);
    if (k0 >= limit)
      break;  // uniform over the workgroup
    __syncthreads();
    for (std::uint32_t i = tid; i < kSelKeys * (kSelectDim / 8); i += 256) {
      const std::uint32_t kb = i / (kSelectDim / 8);
      const std::uint32_t part = i % (kSelectDim / 8);
      uint4 v = {0, 0, 0, 0};
      if (k0 + kb < limit)
        v = reinterpret_cast<const uint4*>(
            blocks + (static_cast<std::size_t>(k0 + kb) * kSelectDim))[part];
      *reinterpret_cast<uint4*>(&k_lds[(kb * kSelKStride) + (part * 8)]) = v;
      if (track_max) {
        // F16 magnitude bits order like their values (NaN above infinity).
        const std::uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (std::uint32_t j = 0; j < 4; ++j) {
          atomicMax(&dim_max[(part * 8) + (2 * j)], w[j] & 0x7FFFU);
          atomicMax(&dim_max[(part * 8) + (2 * j) + 1], (w[j] >> 16) & 0x7FFFU);
        }
      }
    }
    __syncthreads();
#pragma unroll 1
    for (std::uint32_t ct = 0; ct < kSelKeys / 16; ++ct) {
      v8f acc = {};
      const __half* kr = k_lds + (((ct * 16) + sub) * kSelKStride);
#pragma unroll
      for (std::uint32_t ks = 0; ks < kSelectDim / 16; ++ks) {
        const v16h kf = LoadFrag(kr + (ks * 16));
        acc = Wmma(qh[ks], kf, acc);
      }
      // D fragment: acc[i] is row 2i + half_id, column sub. Token t holds
      // rows 4t..4t+3 (its four heads): two in each half of the wave.
      const std::uint32_t b = k0 + (ct * 16) + sub;
#pragma unroll
      for (std::uint32_t t = 0; t < 4; ++t) {
        float part_sum =
            fmaxf(acc[2 * t], 0.0F) + fmaxf(acc[(2 * t) + 1], 0.0F);
        part_sum += __shfl_xor(part_sum, 16, 32);
        const std::uint32_t tok = tok0 + (wave * 4U) + t;
        if (half_id == 0 && tok < n_tokens) {
          const std::uint32_t complete = (start + tok + 1U) / ratio;
          if (complete > budget && b < complete && b < max_blocks)
            scores[(static_cast<std::size_t>(tok) * max_blocks) + b] = part_sum;
        }
      }
    }
  }
  if (track_max) {
    __syncthreads();
    if (threadIdx.x < kSelectDim)
      atomicMax(&key_max[threadIdx.x], dim_max[threadIdx.x]);
  }
}

// Error bound of SelectScoreWmmaKernel against SelectScoreKernel, per head:
// |wmma - exact| <= sum_i (|q_i - f16(q_i)| + kSelErrAcc |q_i| + kSelErrAbs)
// kmax_i, where kmax_i bounds key dimension i. The first term is the F16
// query's own rounding; F16 x F16 products are exact in F32; each side's F32
// accumulation of 128 products, its head ReLU and the four-head sum add below
// 160 * 2^-24 relative even if the matrix cores truncate, under 270 * 2^-24.
// kSelErrAcc = 2^-15 keeps a margin over both.
constexpr float kSelErrAcc = 1.0F / 32768.0F;
constexpr float kSelErrAbs = 1.0F / 16777216.0F;
// Rows whose boundary band exceeds this many blocks rescore it in place and
// rank the whole row again.
constexpr std::uint32_t kSelBand = 1024;
// F16 queries overflow at 65520; rows reaching this magnitude rescore exactly.
constexpr float kSelQueryLimit = 65504.0F;

// Query rows staged for SelectScoreHead: one padding float per head keeps the
// four heads read together on distinct LDS banks.
constexpr std::uint32_t kSelQueryStride = kSelectDim + 1;

/// One head's ReLU term of SelectScoreBlock, with bitwise the same F32
/// operations: summing the four heads' terms onto 0 in head order reproduces
/// SelectScoreBlock's total. The pairwise tree (partial[l] += partial[l + d]
/// for d = 16 .. 1) is evaluated depth first, so few partial sums are live:
/// SelectMarkKernel keeps its occupancy.
__device__ __forceinline__ float SelectScoreHead(const float* query,
                                                 const __half* key) {
#pragma clang fp reassociate(off)
  const auto leaf = [&](unsigned lane) {
    float dot = 0.0F;
#pragma unroll
    for (unsigned i = 0; i < 4; ++i)
      dot = fmaf(query[lane + i * 32], __half2float(key[lane + i * 32]), dot);
    return dot;
  };
  const auto s16 = [&](unsigned l) { return leaf(l) + leaf(l + 16); };
  const auto s8 = [&](unsigned l) {
    const float a = s16(l);
    __builtin_amdgcn_sched_barrier(0);
    const float b = s16(l + 8);
    __builtin_amdgcn_sched_barrier(0);
    return a + b;
  };
  const auto s4 = [&](unsigned l) {
    const float a = s8(l);
    __builtin_amdgcn_sched_barrier(0);
    const float b = s8(l + 4);
    __builtin_amdgcn_sched_barrier(0);
    return a + b;
  };
  const float s2_0 = s4(0) + s4(2);
  const float s2_1 = s4(1) + s4(3);
  return fmaxf(s2_0 + s2_1, 0.0F);
}

/// Per-thread share of a row's score error bound (see kSelErrAcc), reduced
/// per wave into wave_sums; infinite for rows the matrix cores cannot score.
/// Also stages the row's queries for SelectScoreHead. Issued before the
/// threshold search so its loads overlap it.
template<std::uint32_t kBlock>
__device__ void StageRowBound(const float* row_q, const std::uint32_t* key_max,
                              float* query, float* wave_sums) {
  float bound = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < kSelectHeads * kSelectDim;
       i += kBlock) {
    const float value = row_q[i];
    query[(i / kSelectDim * kSelQueryStride) + (i % kSelectDim)] = value;
    const float a = fabsf(value);
    // The F16 query's own rounding error, then the accumulation terms.
    const float rounding =
        fabsf(value - static_cast<float>(static_cast<_Float16>(value)));
    const std::uint32_t bits = key_max[i % kSelectDim];
    const float k_mag =
        bits >= 0x7C00U
            ? INFINITY
            : __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
    bound += a < kSelQueryLimit
                 ? (rounding + (kSelErrAcc * a) + kSelErrAbs) * k_mag
                 : INFINITY;
  }
#pragma unroll
  for (int offset = 16; offset != 0; offset >>= 1)
    bound += XorLane(bound, offset);
  if ((threadIdx.x & 31U) == 0)
    wave_sums[threadIdx.x >> 5U] = bound;
}

/// SelectMarkKernel<.., true>'s band repair for one row (see there). Writes
/// the mask words and returns true, or, when the band exceeds kSelBand blocks,
/// stores the band's exact scores, clears the words and returns false.
template<std::uint32_t kBlock>
__device__ bool RepairSelection(std::uint32_t* words, float* row_scores,
                                const float* query, const __half* blocks,
                                std::uint32_t complete, std::uint32_t budget,
                                std::uint32_t threshold, std::uint32_t* band,
                                float* band_score, float* wave_sums,
                                std::uint32_t* band_count,
                                std::uint32_t* high_count, bool aligned) {
  // StageRowBound's wave sums; the threshold search synchronized since.
  float bound = 0.0F;
  for (std::uint32_t w = 0; w < kBlock / 32; ++w)
    bound += wave_sums[w];
  // Twice the per-score bound, widened for the bound's own F32 rounding.
  const float width = 2.0F * 1.001F * bound;
  const float center = __uint_as_float(threshold);
  float lo = center - width;
  float hi = center + width;
  if (!(width <= 3.0e38F)) {
    lo = -INFINITY;
    hi = INFINITY;
  }
  std::uint32_t highs = 0;
  const auto classify = [&](float v, std::uint32_t b, std::uint32_t& bits) {
    if (v > hi) {
      bits |= 1U << (b % 32);
    } else if (v >= lo) {
      const std::uint32_t slot = atomicAdd(band_count, 1U);
      if (slot < kSelBand)
        band[slot] = b;
    }
  };
  for (std::uint32_t w = threadIdx.x; w * 32 < complete; w += kBlock) {
    const std::uint32_t b0 = w * 32;
    std::uint32_t bits = 0;
    if (b0 + 31 < complete && aligned) {
      float4 v[8];
#pragma unroll
      for (std::uint32_t j = 0; j < 8; ++j)
        v[j] = reinterpret_cast<const float4*>(row_scores + b0)[j];
#pragma unroll
      for (std::uint32_t j = 0; j < 8; ++j) {
        classify(v[j].x, b0 + (4 * j), bits);
        classify(v[j].y, b0 + (4 * j) + 1, bits);
        classify(v[j].z, b0 + (4 * j) + 2, bits);
        classify(v[j].w, b0 + (4 * j) + 3, bits);
      }
    } else {
      for (std::uint32_t j = 0; j < 32 && b0 + j < complete; ++j)
        classify(row_scores[b0 + j], b0 + j, bits);
    }
    words[w] = bits;
    highs += __popc(bits);
  }
  if (highs != 0)
    atomicAdd(high_count, highs);
  __syncthreads();
  const std::uint32_t m = *band_count;
  if (m <= kSelBand) {
    // Four lanes per block, one head each, summed in head order.
    const std::uint32_t head = threadIdx.x % kSelectHeads;
    const std::uint32_t group = threadIdx.x & ~(kSelectHeads - 1);
    for (std::uint32_t i0 = 0; i0 < m; i0 += kBlock / kSelectHeads) {
      const std::uint32_t i = i0 + (threadIdx.x / kSelectHeads);
      const std::uint32_t b = band[min(i, m - 1)];
      const float term =
          SelectScoreHead(query + (head * kSelQueryStride),
                          blocks + (std::size_t{b} * kSelectDim));
      float total = 0.0F;
#pragma unroll
      for (std::uint32_t h = 0; h < kSelectHeads; ++h)
        total += __shfl(term, static_cast<int>((group + h) & 31U), 32);
      if (head == 0 && i < m) {
        band_score[i] = total;
        row_scores[b] = total;
      }
    }
    __syncthreads();
    // Fewer than `budget` scores exceed the threshold, so rank >= 1 remains.
    const std::uint32_t rank_limit = budget - *high_count;
    for (std::uint32_t i = threadIdx.x; i < m; i += kBlock) {
      const float s = band_score[i];
      const std::uint32_t b = band[i];
      std::uint32_t rank = 0;
      for (std::uint32_t j = 0; j < m; ++j) {
        const float other = band_score[j];
        rank += (other > s || (other == s && band[j] < b)) ? 1U : 0U;
      }
      if (rank < rank_limit)
        atomicOr(&words[b / 32], 1U << (b % 32));
    }
    return true;
  }
  for (std::uint32_t b = threadIdx.x; b < complete; b += kBlock) {
    const float v = row_scores[b];
    if (v >= lo && v <= hi) {
      float total = 0.0F;
      for (std::uint32_t h = 0; h < kSelectHeads; ++h)
        total += SelectScoreHead(query + (h * kSelQueryStride),
                                 blocks + (std::size_t{b} * kSelectDim));
      row_scores[b] = total;
    }
  }
  __threadfence_block();
  __syncthreads();
  for (std::uint32_t w = threadIdx.x; w * 32 < complete; w += kBlock)
    words[w] = 0;
  __syncthreads();
  return false;
}

/// Locate a descending histogram rank cooperatively over kBins bins with a
/// kBlock-thread block. Each thread owns consecutive bins (threads past the
/// bins own none); state receives the bin, its remaining rank and count.
template<std::uint32_t kBins, std::uint32_t kBlock>
__device__ void FindHistogramThreshold(const std::uint32_t* histogram,
                                       std::uint32_t wanted,
                                       std::uint32_t* wave_sums,
                                       std::uint32_t* state) {
  constexpr std::uint32_t kBinsPerThread = kBins >= kBlock ? kBins / kBlock : 1;
  static_assert(kBins % kBinsPerThread == 0, "bins split evenly");
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t wave = threadIdx.x >> 5;
  const bool owner = threadIdx.x < kBins / kBinsPerThread;
  const std::uint32_t first =
      owner ? kBins - 1 - threadIdx.x * kBinsPerThread : 0;
  std::uint32_t count = 0;
  if (owner) {
#pragma unroll
    for (std::uint32_t j = 0; j < kBinsPerThread; ++j)
      count += histogram[first - j];
  }
  std::uint32_t inclusive = count;
#pragma unroll
  for (std::uint32_t distance = 1; distance < 32; distance *= 2) {
    const std::uint32_t other = __shfl_up(inclusive, distance);
    if (lane >= distance)
      inclusive += other;
  }
  if (lane == 31)
    wave_sums[wave] = inclusive;
  __syncthreads();
  std::uint32_t before = inclusive - count;
  for (std::uint32_t w = 0; w < wave; ++w)
    before += wave_sums[w];
  if (before < wanted && before + count >= wanted) {
    for (std::uint32_t j = 0; j < kBinsPerThread; ++j) {
      const std::uint32_t bin = first - j;
      const std::uint32_t bin_count = histogram[bin];
      if (before + bin_count >= wanted) {
        state[0] = bin;
        state[1] = wanted - before;
        state[2] = bin_count;
        break;
      }
      before += bin_count;
    }
  }
  __syncthreads();
}

/// Exact top-k over non-negative score bits. A sample chooses a histogram
/// window; a clipped threshold falls back to the full key range. At most
/// 4096 candidates are refined in LDS; larger bins use the original scores.
/// Every score participates, and the final mask keeps lowest-index ties.
/// Narrow batches use 1,024 threads per row: a single row's passes over its
/// scores are bound by how much one block keeps in flight.
/// kRepair ranks SelectScoreWmmaKernel's scores, then rescores with
/// SelectScoreBlock every block within twice the error bound of the
/// threshold. Blocks above that band are in the exact top-k and blocks below
/// it are out, so ranking the band by exact score (lowest index first among
/// ties) reproduces SelectScoreKernel's selection bit for bit. Band scores are
/// written back, so the stored scores rank to the returned mask.
template<std::uint32_t kBlock, bool kRepair = false>
__launch_bounds__(kBlock) __global__
    void SelectMarkKernel(std::uint32_t* mask, float* scores,
                          const std::uint32_t* start_pos,
                          std::uint32_t first_token, std::uint32_t ratio,
                          std::uint32_t budget, std::uint32_t mask_words,
                          std::uint32_t max_blocks, const float* q = nullptr,
                          const __half* blocks = nullptr,
                          const std::uint32_t* key_max = nullptr) {
  __shared__ std::uint32_t candidates[4096];
  __shared__ std::uint32_t hist[256];
  __shared__ std::uint32_t candidate_count;
  __shared__ std::uint32_t wave_ties[kBlock / 32];
  __shared__ std::uint32_t state[3];  // threshold, remaining, bin count
  __shared__ std::uint32_t band_count;
  __shared__ std::uint32_t high_count;
  __shared__ float band_score[kRepair ? kSelBand : 1];
  __shared__ float wave_sums[kBlock / 32];
  __shared__ float row_query[kRepair ? kSelectHeads * kSelQueryStride : 1];
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t pos = *start_pos + first_token + t;
  // Only max_blocks scores exist per row (see SelectScoreKernel).
  const std::uint32_t complete = min((pos + 1) / ratio, max_blocks);
  std::uint32_t* words = mask + static_cast<std::size_t>(t) * mask_words;
  for (std::uint32_t w = threadIdx.x; w < mask_words; w += blockDim.x) {
    words[w] = complete <= budget ? 0xFFFFFFFFu : 0u;
  }
  if (complete <= budget) {
    return;
  }
  const auto* sc = reinterpret_cast<const std::uint32_t*>(
      scores + static_cast<std::size_t>(t) * max_blocks);
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t wave = threadIdx.x >> 5;
  // Short rows already fit the original histogram cheaply.
  const bool windowed = complete >= 4096;
  std::uint32_t threshold = 0;
  std::uint32_t remaining = 0;
  const auto find_threshold = [&] {
    __syncthreads();  // a second search reuses the shared state
    std::uint32_t maximum = 0;
    if (windowed) {
      maximum = threadIdx.x < min(complete, kThreads) ? sc[threadIdx.x] : 0u;
#pragma unroll
      for (unsigned offset = 16; offset > 0; offset /= 2)
        maximum = max(maximum, XorLane(maximum, offset));
      if (lane == 0)
        wave_ties[wave] = maximum;
      __syncthreads();
      for (unsigned w = 0; w < kBlock / 32; ++w)
        maximum = max(maximum, wave_ties[w]);
    }
    // Finer bins reduce contention among scores with similar exponents.
    // The sample only places the window: clipped tails are still counted.
    unsigned prefix_bits = windowed ? 14 : 20;
    unsigned base =
        (maximum >> prefix_bits) > 2047 ? (maximum >> prefix_bits) - 2047 : 0;
    if (threadIdx.x == 0)
      candidate_count = 0;
    // Visit every score of the row. Aligned rows give each thread four
    // 16-byte loads per step, issued before any of them is used.
    const auto for_each_score = [&](auto&& visit) {
      constexpr std::uint32_t kLoads = 4;
      constexpr std::uint32_t kStep = kLoads * 4;
      for (std::uint32_t b = threadIdx.x * kStep; b < complete;
           b += blockDim.x * kStep) {
        if (b + kStep - 1 < complete && max_blocks % 4 == 0) {
          uint4 v[kLoads];
#pragma unroll
          for (std::uint32_t j = 0; j < kLoads; ++j)
            v[j] = *reinterpret_cast<const uint4*>(sc + b + (j * 4));
#pragma unroll
          for (std::uint32_t j = 0; j < kLoads; ++j) {
            visit(v[j].x);
            visit(v[j].y);
            visit(v[j].z);
            visit(v[j].w);
          }
        } else {
          for (std::uint32_t j = 0; j < kStep && b + j < complete; ++j)
            visit(sc[b + j]);
        }
      }
    };
    for (unsigned attempt = 0; attempt < 2; ++attempt) {
      for (unsigned i = threadIdx.x; i < 4096; i += blockDim.x)
        candidates[i] = 0;
      __syncthreads();
      const auto bin = [&](std::uint32_t value) {
        const auto key = value >> prefix_bits;
        return key > base ? min(key - base, 4095u) : 0u;
      };
      for_each_score(
          [&](std::uint32_t v) { atomicAdd(&candidates[bin(v)], 1u); });
      __syncthreads();
      FindHistogramThreshold<4096, kBlock>(candidates, budget, wave_ties,
                                           state);
      if (!windowed || attempt != 0 ||
          (state[0] != 4095 && (state[0] != 0 || base == 0)))
        break;
      // A clipped threshold needs a histogram over the full 32-bit keys.
      prefix_bits = 20;
      base = 0;
    }
    std::uint32_t prefix = (base + state[0]) << prefix_bits;
    remaining = state[1];
    // Reuse the first histogram as a bounded candidate list. If its bin is
    // larger, later radix passes read the original scores instead.
    const bool compact = state[2] <= 4096 && remaining != state[2];
    const std::uint32_t input_count = compact ? state[2] : complete;
    if (compact) {
      // Candidate order is irrelevant: only their values are refined.
      const auto keep = [&](std::uint32_t v) {
        if ((v & (~0u << prefix_bits)) == prefix)
          candidates[atomicAdd(&candidate_count, 1u)] = v;
      };
      for_each_score(keep);
      __syncthreads();
    }
    // A whole bin can be accepted as soon as its count fills the remaining
    // budget. Otherwise refine the remaining bits, at most eight per pass.
    for (unsigned bits = prefix_bits; bits > 0 && remaining != state[2];) {
      const unsigned digit_bits = min(bits, 8u);
      const std::uint32_t prefix_mask = ~0u << bits;
      bits -= digit_bits;
      const std::uint32_t radix_mask = (1u << digit_bits) - 1;
      if (threadIdx.x < 256)
        hist[threadIdx.x] = 0;
      __syncthreads();
      const auto count_digit = [&](std::uint32_t v) {
        if ((v & prefix_mask) == prefix)
          atomicAdd(&hist[(v >> bits) & radix_mask], 1u);
      };
      if (compact) {
        for (std::uint32_t b = threadIdx.x; b < input_count; b += blockDim.x)
          count_digit(candidates[b]);
      } else {
        for_each_score(count_digit);
      }
      __syncthreads();
      FindHistogramThreshold<256, kBlock>(hist, remaining, wave_ties, state);
      prefix |= state[0] << bits;
      remaining = state[1];
      __syncthreads();
    }
    threshold = prefix;
  };
  if constexpr (kRepair) {
    StageRowBound<kBlock>(q + std::size_t{t} * kSelectHeads * kSelectDim,
                          key_max, row_query, wave_sums);
    if (threadIdx.x == 0) {
      band_count = 0;
      high_count = 0;
    }
  }
  find_threshold();
  if constexpr (kRepair) {
    if (RepairSelection<kBlock>(words, scores + std::size_t{t} * max_blocks,

                                row_query, blocks, complete, budget, threshold,
                                candidates, band_score, wave_sums, &band_count,
                                &high_count, max_blocks % 4 == 0)) {
      return;
    }
    // The band overflowed: its exact scores are stored, rank them again.
    find_threshold();
  }
  // Blocks strictly above the threshold are in; the first `remaining` ties
  // in index order fill the budget. Ties are ranked with a wave ballot and
  // a per-chunk scan over the eight waves.
  if (remaining == state[2]) {
    // Every threshold tie fits (in particular, a unique threshold). No
    // prefix scan is needed: each thread writes complete mask words.
    for (std::uint32_t w = threadIdx.x; w * 32 < complete; w += blockDim.x) {
      const std::uint32_t b0 = w * 32;
      std::uint32_t bits = 0;
      if (b0 + 31 < complete && max_blocks % 4 == 0) {
#pragma unroll
        for (std::uint32_t j = 0; j < 32; j += 4) {
          const uint4 v = *reinterpret_cast<const uint4*>(sc + b0 + j);
          bits |= (v.x >= threshold ? 1u : 0u) << j;
          bits |= (v.y >= threshold ? 1u : 0u) << (j + 1);
          bits |= (v.z >= threshold ? 1u : 0u) << (j + 2);
          bits |= (v.w >= threshold ? 1u : 0u) << (j + 3);
        }
      } else {
        for (std::uint32_t j = 0; j < 32 && b0 + j < complete; ++j)
          bits |= (sc[b0 + j] >= threshold ? 1u : 0u) << j;
      }
      words[w] = bits;
    }
    return;
  }
  std::uint32_t ties_before = 0;
  for (std::uint32_t chunk = 0; chunk < complete; chunk += blockDim.x) {
    const std::uint32_t b = chunk + threadIdx.x;
    const std::uint32_t v = b < complete ? sc[b] : 0u;
    const bool tie = b < complete && v == threshold;
    if (b < complete && v > threshold) {
      atomicOr(&words[b / 32], 1u << (b % 32));
    }
    const std::uint64_t ballot = __ballot(tie);
    if (lane == 0) {
      wave_ties[wave] = static_cast<std::uint32_t>(__popcll(ballot));
    }
    __syncthreads();
    std::uint32_t before = ties_before;
    for (std::uint32_t w = 0; w < wave; ++w) {
      before += wave_ties[w];
    }
    before += static_cast<std::uint32_t>(
        __popcll(ballot & ((std::uint64_t{1} << lane) - 1)));
    if (tie && before < remaining) {
      atomicOr(&words[b / 32], 1u << (b % 32));
    }
    std::uint32_t chunk_ties = 0;
    for (std::uint32_t w = 0; w < kBlock / 32; ++w) {
      chunk_ties += wave_ties[w];
    }
    ties_before += chunk_ties;
    __syncthreads();
  }
}

/// grid n_tokens rows, block 256. Writes row t's selected complete blocks, in
/// ascending order, to lists[t * capacity ..] and their number to counts[t].
/// AttentionKernel would otherwise rebuild this list in every (head, split)
/// block, walking all of the row's mask words each time.
/// Invariant: a row has at most `capacity` selected blocks. SelectMarkKernel
/// marks at most budget = indexer_top_k / compress_ratio blocks per row and
/// the executor passes that budget as `capacity`, so the guards below never
/// trigger; they only keep a broken invariant from writing out of bounds.
__global__ void CompactSelectionKernel(
    const std::uint32_t* mask, std::uint32_t mask_words,
    const std::uint32_t* start_pos, std::uint32_t ratio, std::uint32_t* lists,
    std::uint32_t* counts, std::uint32_t capacity) {
  constexpr std::uint32_t kWindow = 1024;  // blocks compacted per pass
  __shared__ std::uint32_t wave_total[8];
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t i = threadIdx.x;
  const std::uint32_t lane = i & 31u;
  const std::uint32_t wave = i >> 5u;
  const std::uint32_t n_kv = *start_pos + t + 1;
  // The mask row holds mask_words words; selection past it writes nothing
  // (the list slot guard below still bounds `capacity` entries).
  const std::uint32_t n_complete = min(n_kv / ratio, mask_words * 32u);
  const std::uint32_t* words = mask + static_cast<std::size_t>(t) * mask_words;
  std::uint32_t* out = lists + static_cast<std::size_t>(t) * capacity;
  std::uint32_t written = 0;  // selected blocks of the earlier windows
  for (std::uint32_t w0 = 0; w0 < n_complete; w0 += kWindow) {
    // Thread i owns blocks w0 + 4i .. +3 of the window, which share one mask
    // word; an exclusive block-wide scan gives each its output slot.
    std::uint32_t flags = 0;
    std::uint32_t count = 0;
    const std::uint32_t b0 = w0 + (i * 4);
    const std::uint32_t word = b0 < n_complete ? words[b0 / 32] : 0u;
    for (std::uint32_t k = 0; k < 4; ++k) {
      const std::uint32_t b = b0 + k;
      const bool set = b < n_complete && ((word >> (b % 32)) & 1u);
      flags |= (set ? 1u : 0u) << k;
      count += set ? 1u : 0u;
    }
    std::uint32_t incl = count;
    for (std::uint32_t off = 1; off < 32; off <<= 1) {
      const std::uint32_t v = __shfl_up(incl, off);
      incl += lane >= off ? v : 0u;
    }
    if (lane == 31) {
      wave_total[wave] = incl;
    }
    __syncthreads();
    std::uint32_t base = 0;
    for (std::uint32_t w = 0; w < wave; ++w) {
      base += wave_total[w];
    }
    std::uint32_t total = 0;
    for (std::uint32_t w = 0; w < 8; ++w) {
      total += wave_total[w];
    }
    std::uint32_t slot = written + base + incl - count;
    for (std::uint32_t k = 0; k < 4; ++k) {
      if ((flags >> k) & 1u) {
        if (slot < capacity) {
          out[slot] = w0 + (i * 4) + k;
        }
        ++slot;
      }
    }
    written += total;
    __syncthreads();  // wave_total is rewritten by the next window
  }
  if (i == 0) {
    counts[t] = min(written, capacity);
  }
}

/// grid (heads, queries), block 256 = head dim. Keys stream in tiles of 256
/// positions: lane j scores key j of the tile, then lane d accumulates
/// value column d with online softmax rescaling. In the sparse window the
/// tiles are gathered from the query's selected blocks (compacted through
/// LDS in windows of 1024 blocks), so the sweep costs the budget rather than
/// the context.
/// grid.z splits the key tiles round-robin across `gridDim.z` blocks; with
/// more than one split each block writes (max, sum, unnormalized acc) to
/// `partials[(t * heads + h) * splits + z]` and AttentionMergeKernel
/// combines them, otherwise the normalized row goes straight to `out`.
/// Query heads sharing a KV head share one block: every K and V row the
/// block loads serves kGroup heads, so the deep-context loads amortize.
/// Two heads per block keep enough blocks in flight for one or two rows;
/// four suit wider verification batches (measured at d32K/d128K).
/// With `lists`/`counts` (CompactSelectionKernel's output, ratio 4 only) the
/// selected blocks are read from the ready-made list instead of being
/// compacted from the mask. The tiles are the same ones the mask walk cuts,
/// so the output is bitwise identical.
/// `dense_extent` (tokens) is the block-budget boundary of the selection
/// policy: a query whose key sweep stays within it takes the dense route even
/// when a mask is present. The selection keeps every block below it anyway, so
/// a batch that crosses the boundary rounds exactly like a run entirely below
/// it (upstream #876).
template<std::uint32_t kGroup>
__global__ void AttentionKernel(
    const float* q, const __half* k_cache, const __half* v_cache,
    const std::uint32_t* mask, std::uint32_t mask_words, float* out,
    float* partials, const std::uint32_t* start_pos, std::uint32_t heads,
    std::uint32_t kv_heads, std::uint32_t d, std::uint32_t ratio,
    const std::uint32_t* lists, const std::uint32_t* counts,
    std::uint32_t capacity, std::uint32_t dense_extent) {
  constexpr std::uint32_t kTile = 256;
  constexpr std::uint32_t kWindow = 1024;  // blocks compacted per pass
  const std::uint32_t split = blockIdx.z;
  const std::uint32_t splits = gridDim.z;
  __shared__ float qs[kGroup][256];
  __shared__ float p[kGroup][kTile];
  __shared__ float shared[32];
  __shared__ std::uint32_t keys[kTile];
  __shared__ std::uint32_t list[kWindow];
  __shared__ std::uint32_t wave_total[8];
  const std::uint32_t h0 = blockIdx.x * kGroup;
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t pos = *start_pos + t;
  const std::uint32_t kvh = h0 / (heads / kv_heads);
  const std::uint32_t n_kv = pos + 1;
  const std::uint32_t tail_start = (n_kv / ratio) * ratio;
  // The mask only applies from the boundary on: a row that stays inside
  // dense_extent has every block below it selected anyway, so sweeping it
  // dense matches the mask-free route bit for bit and keeps a boundary-
  // crossing batch aligned with a run entirely below the boundary.
  const std::uint32_t* words =
      mask == nullptr || n_kv <= dense_extent
          ? nullptr
          : mask + static_cast<std::size_t>(t) * mask_words;
  const float scale = rsqrtf(static_cast<float>(d));
  const std::uint32_t i = threadIdx.x;
  const std::uint32_t lane = i & 31u;
  const std::uint32_t wave = i >> 5u;
#pragma unroll
  for (std::uint32_t g = 0; g < kGroup; ++g) {
    qs[g][i] = i < d ? q[(static_cast<std::size_t>(t) * heads + h0 + g) * d + i]
                     : 0.0f;
  }
  __syncthreads();
  float m[kGroup];
  float l[kGroup];
#pragma unroll
  for (std::uint32_t g = 0; g < kGroup; ++g) {
    m[g] = -INFINITY;
    l[g] = 0.0f;
  }
  // Every wave accumulates its own 32 keys of each tile into a partial
  // context row (eight dims per lane); the partials are summed at the end.
  float acc[kGroup][8] = {};
  const std::size_t kv_stride = static_cast<std::size_t>(kv_heads) * d;
  const __half* k_head = k_cache + kvh * d;
  const __half* v_head = v_cache + kvh * d;

  // Loads eight contiguous halves as floats: one 16-byte load per lane, so a
  // wave reads a whole 256-wide row at once.
  const auto load8 = [&](const __half* row, float* out8) {
    const uint4 packed = *reinterpret_cast<const uint4*>(row + (lane * 8));
    const auto* h2 = reinterpret_cast<const __half2*>(&packed);
#pragma unroll
    for (std::uint32_t j = 0; j < 4; ++j) {
      const float2 f = __half22float2(h2[j]);
      out8[2 * j] = f.x;
      out8[2 * j + 1] = f.y;
    }
  };

  // One tile: lane i holds key position keys[i] (n_kv marks an empty lane).
  // Scores: wave w takes keys 32w..32w+31, a wave-wide dot product per key
  // and per head of the group. Values: the same split, eight dims per lane.
  const auto tile_step = [&]() {
    float qv[kGroup][8];
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
#pragma unroll
      for (std::uint32_t j = 0; j < 8; ++j) {
        qv[g][j] = qs[g][(lane * 8) + j];
      }
    }
    float s_mine[kGroup];
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
      s_mine[g] = -INFINITY;
    }
    for (std::uint32_t kk = 0; kk < 32; ++kk) {
      const std::uint32_t slot = (wave * 32) + kk;
      const std::uint32_t j = keys[slot];
      float kv[8] = {};
      if (j < n_kv) {
        load8(k_head + (static_cast<std::size_t>(j) * kv_stride), kv);
      }
#pragma unroll
      for (std::uint32_t g = 0; g < kGroup; ++g) {
        float dot = 0.0f;
#pragma unroll
        for (std::uint32_t x = 0; x < 8; ++x) {
          dot += qv[g][x] * kv[x];
        }
        dot = WaveSum(dot);
        if (lane == kk) {
          s_mine[g] = j < n_kv ? dot * scale : -INFINITY;
        }
      }
    }
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
      const float tile_max = BlockMax(s_mine[g], shared);
      const float m_new = fmaxf(m[g], tile_max);
      const float rescale = m[g] == -INFINITY ? 0.0f : __expf(m[g] - m_new);
      const float pj =
          s_mine[g] == -INFINITY ? 0.0f : __expf(s_mine[g] - m_new);
      p[g][i] = pj;
      const float tile_sum = BlockSum(pj, shared);
      l[g] = l[g] * rescale + tile_sum;
#pragma unroll
      for (std::uint32_t x = 0; x < 8; ++x) {
        acc[g][x] *= rescale;
      }
      m[g] = m_new;
    }
    __syncthreads();
    for (std::uint32_t kk = 0; kk < 32; ++kk) {
      const std::uint32_t slot = (wave * 32) + kk;
      float w[kGroup];
      bool any = false;
#pragma unroll
      for (std::uint32_t g = 0; g < kGroup; ++g) {
        w[g] = p[g][slot];
        any = any || w[g] != 0.0f;
      }
      if (any) {
        float vv[8];
        load8(v_head + (static_cast<std::size_t>(keys[slot]) * kv_stride), vv);
#pragma unroll
        for (std::uint32_t g = 0; g < kGroup; ++g) {
          if (w[g] != 0.0f) {
#pragma unroll
            for (std::uint32_t x = 0; x < 8; ++x) {
              acc[g][x] += w[g] * vv[x];
            }
          }
        }
      }
    }
    __syncthreads();
  };

  if (words == nullptr) {
    for (std::uint32_t tile = split * kTile; tile < n_kv;
         tile += kTile * splits) {
      keys[i] = tile + i < n_kv ? tile + i : n_kv;
      __syncthreads();
      tile_step();
    }
  } else {
    // The mask row holds mask_words words; a position past it selects nothing.
    const std::uint32_t n_complete = min(tail_start / ratio, mask_words * 32u);
    const std::uint32_t* row =
        lists == nullptr ? nullptr
                         : lists + static_cast<std::size_t>(t) * capacity;
    const std::uint32_t ready = row == nullptr ? 0 : counts[t];
    std::uint32_t next = 0;  // list entries of the windows already passed
    for (std::uint32_t w0 = 0; w0 < n_complete; w0 += kWindow) {
      if (row != nullptr) {
        // The list is ascending, so this window's entries are the run below
        // the window's end: the same set the mask walk compacts here.
        std::uint32_t last = next;
        while (last < ready && row[last] < w0 + kWindow) {
          ++last;
        }
        const std::uint32_t total = last - next;
        const std::uint32_t base = next;
        next = last;
        for (std::uint32_t t0 = split * (kTile / ratio); t0 < total;
             t0 += (kTile / ratio) * splits) {
          const std::uint32_t entry = t0 + (i / ratio);
          keys[i] =
              entry < total ? (row[base + entry] * ratio) + (i % ratio) : n_kv;
          __syncthreads();
          tile_step();
        }
        continue;
      }
      // Thread i owns blocks w0 + 4i .. +3 of the window: flag the selected
      // ones and compact their indices with a block-wide exclusive scan.
      std::uint32_t flags = 0;
      std::uint32_t count = 0;
      for (std::uint32_t k = 0; k < 4; ++k) {
        const std::uint32_t b = w0 + (i * 4) + k;
        const bool set = b < n_complete && ((words[b / 32] >> (b % 32)) & 1u);
        flags |= (set ? 1u : 0u) << k;
        count += set ? 1u : 0u;
      }
      std::uint32_t incl = count;
      for (std::uint32_t off = 1; off < 32; off <<= 1) {
        const std::uint32_t v = __shfl_up(incl, off);
        incl += lane >= off ? v : 0u;
      }
      if (lane == 31) {
        wave_total[wave] = incl;
      }
      __syncthreads();
      std::uint32_t base = 0;
      for (std::uint32_t w = 0; w < wave; ++w) {
        base += wave_total[w];
      }
      std::uint32_t total = 0;
      for (std::uint32_t w = 0; w < 8; ++w) {
        total += wave_total[w];
      }
      std::uint32_t slot = base + incl - count;
      for (std::uint32_t k = 0; k < 4; ++k) {
        if ((flags >> k) & 1u) {
          list[slot++] = w0 + (i * 4) + k;
        }
      }
      __syncthreads();
      for (std::uint32_t t0 = split * (kTile / ratio); t0 < total;
           t0 += (kTile / ratio) * splits) {
        const std::uint32_t entry = t0 + (i / ratio);
        keys[i] = entry < total ? (list[entry] * ratio) + (i % ratio) : n_kv;
        __syncthreads();
        tile_step();
      }
      __syncthreads();
    }
    // The incomplete tail block is always visible.
    if (tail_start < n_kv && split == 0) {
      keys[i] = tail_start + i < n_kv ? tail_start + i : n_kv;
      __syncthreads();
      tile_step();
    }
  }
  // Sum the eight wave partials: wave w's lane holds dims 8*lane..+7.
  __shared__ float red[8][256];
#pragma unroll
  for (std::uint32_t g = 0; g < kGroup; ++g) {
#pragma unroll
    for (std::uint32_t x = 0; x < 8; ++x) {
      red[wave][(lane * 8) + x] = acc[g][x];
    }
    __syncthreads();
    float total = 0.0f;
    for (std::uint32_t w = 0; w < 8; ++w) {
      total += red[w][i];
    }
    if (splits == 1) {
      if (i < d) {
        out[(static_cast<std::size_t>(t) * heads + h0 + g) * d + i] =
            total / l[g];
      }
      __syncthreads();
      continue;
    }
    float* part =
        partials +
        ((static_cast<std::size_t>(t) * heads + h0 + g) * splits + split) *
            (d + 2);
    if (i < d) {
      part[2 + i] = total;
    }
    if (i == 0) {
      part[0] = m[g];
      part[1] = l[g];
    }
    __syncthreads();
  }
}

/// grid (heads, queries): merges the split partials of one row with the
/// usual log-sum-exp rescaling.
__global__ void AttentionMergeKernel(const float* partials, float* out,
                                     std::uint32_t heads, std::uint32_t d,
                                     std::uint32_t splits) {
  const std::uint32_t h = blockIdx.x;
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t i = threadIdx.x;
  const float* base =
      partials + (static_cast<std::size_t>(t) * heads + h) * splits * (d + 2);
  float m = -INFINITY;
  for (std::uint32_t s = 0; s < splits; ++s) {
    m = fmaxf(m, base[s * (d + 2)]);
  }
  float l = 0.0f;
  float acc = 0.0f;
  for (std::uint32_t s = 0; s < splits; ++s) {
    const float* part = base + s * (d + 2);
    const float ms = part[0];
    const float scale = ms == -INFINITY ? 0.0f : __expf(ms - m);
    l += part[1] * scale;
    if (i < d) {
      acc += part[2 + i] * scale;
    }
  }
  if (i < d) {
    out[(static_cast<std::size_t>(t) * heads + h) * d + i] = acc / l;
  }
}

// Keep the original block-wide softmax reduction. Selection then stays in
// one wave's registers, retaining probability ordering and lowest-index ties.
template<unsigned MaxExperts>
__device__ __forceinline__ void RouterTopKBody(
    std::uint32_t t, const float* logits, std::uint32_t stride,
    std::int32_t* ids, float* weights, std::uint32_t n_experts, std::uint32_t k,
    float* probs, float* shared, std::uint32_t* chosen, float* chosen_p) {
  const float* src = logits + static_cast<std::size_t>(t) * stride;
  float local_max = -INFINITY;
  for (std::uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
    local_max = fmaxf(local_max, src[e]);
  }
  const float max_logit = BlockMax(local_max, shared);
  float local_sum = 0.0f;
  for (std::uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
    probs[e] = __expf(src[e] - max_logit);
    local_sum += probs[e];
  }
  const float denom = BlockSum<true>(local_sum, shared);
  for (std::uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
    probs[e] /= denom;
  }
  __syncthreads();

  if (threadIdx.x >= 32)
    return;
  constexpr unsigned Items = MaxExperts / 32;
  float values[Items];
#pragma unroll
  for (unsigned j = 0; j < Items; ++j) {
    unsigned e = threadIdx.x + j * 32;
    values[j] = e < n_experts ? probs[e] : -1.0f;
  }
  for (unsigned slot = 0; slot < k; ++slot) {
    float best = -1.0f;
    unsigned index = 0xffffffffu;
#pragma unroll
    for (unsigned j = 0; j < Items; ++j) {
      unsigned e = threadIdx.x + j * 32;
      if (values[j] > best) {
        best = values[j];
        index = e;
      }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      float other = XorLane(best, offset);
      unsigned oi = XorLane(index, offset);
      if (other > best || (other == best && oi < index)) {
        best = other;
        index = oi;
      }
    }
    if (threadIdx.x == 0) {
      chosen[slot] = index;
      chosen_p[slot] = best;
    }
#pragma unroll
    for (unsigned j = 0; j < Items; ++j) {
      if (threadIdx.x + j * 32 == index)
        values[j] = -1.0f;
    }
  }
  if (threadIdx.x == 0) {
    float sum = 0.0f;
    for (std::uint32_t slot = 0; slot < k; ++slot) {
      sum = Materialize(sum + chosen_p[slot]);
    }
    sum = fmaxf(sum, 6.103515625e-5f);
    for (std::uint32_t slot = 0; slot < k; ++slot) {
      ids[t * k + slot] = static_cast<std::int32_t>(chosen[slot]);
      weights[t * k + slot] = chosen_p[slot] / sum;
    }
  }
}

template<unsigned MaxExperts>
__global__ void RouterTopKKernel(const float* logits, std::uint32_t stride,
                                 std::int32_t* ids, float* weights,
                                 std::uint32_t n_experts, std::uint32_t k) {
  __shared__ float probs[1024];
  __shared__ float shared[32];
  __shared__ std::uint32_t chosen[32];
  __shared__ float chosen_p[32];
  RouterTopKBody<MaxExperts>(blockIdx.x, logits, stride, ids, weights,
                             n_experts, k, probs, shared, chosen, chosen_p);
}

/// grid (dim chunks of kThreads, tokens): chunks vary fastest for L2.
__global__ void MoeEpilogueKernel(const float* expert_out, const float* weights,
                                  const float* shared_out, const float* gate,
                                  std::uint32_t gate_stride, float* out,
                                  std::uint32_t k, std::uint32_t dim) {
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= dim) {
    return;
  }
  float acc = 0.0f;
  for (std::uint32_t s = 0; s < k; ++s) {
    acc += weights[t * k + s] *
           expert_out[(static_cast<std::size_t>(t) * k + s) * dim + i];
  }
  const std::size_t idx = static_cast<std::size_t>(t) * dim + i;
  out[idx] = acc + SigmoidF(gate[static_cast<std::size_t>(t) * gate_stride]) *
                       shared_out[idx];
}

/// Four adjacent output lanes per thread: the same reduction over the top-k
/// slots with a quarter of the waves, so the per-wave issue overhead no
/// longer hides the streaming reads.
/// `ExpertT` is float, or __half when the routed down projection wrote its
/// rows as F16.
template<typename ExpertT>
__global__ void MoeEpilogueVec4Kernel(
    const ExpertT* expert_out, const float* weights, const float* shared_out,
    const float* gate, std::uint32_t gate_stride, float* out, std::uint32_t k,
    std::uint32_t dim, std::size_t expert_stride = 0) {
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
  if (i >= dim) {
    return;
  }
  const std::size_t estride = expert_stride != 0 ? expert_stride : dim;
  float4 acc{0.0F, 0.0F, 0.0F, 0.0F};
  const ExpertT* rows =
      expert_out + static_cast<std::size_t>(t) * k * estride + i;
  for (std::uint32_t s = 0; s < k; ++s) {
    const float w = weights[t * k + s];
    const float4 v = Load4(rows + static_cast<std::size_t>(s) * estride);
    acc.x += w * v.x;
    acc.y += w * v.y;
    acc.z += w * v.z;
    acc.w += w * v.w;
  }
  const std::size_t idx = static_cast<std::size_t>(t) * dim + i;
  const float g = SigmoidF(gate[static_cast<std::size_t>(t) * gate_stride]);
  const float4 sh = *reinterpret_cast<const float4*>(shared_out + idx);
  acc.x += g * sh.x;
  acc.y += g * sh.y;
  acc.z += g * sh.z;
  acc.w += g * sh.w;
  *reinterpret_cast<float4*>(out + idx) = acc;
}

/// dst[t] = row < 0 ? alt[t] : base[(row + t)]: the draft block's hidden
/// input, a kept trunk row or its own carried residual.
__global__ void MtpHiddenKernel(const float* base, const float* alt,
                                const std::int32_t* row, float* dst,
                                std::uint32_t width) {
  const std::uint32_t t = blockIdx.x;
  const float* src = *row < 0
                         ? alt + static_cast<std::size_t>(t) * width
                         : base + (static_cast<std::size_t>(*row) + t) * width;
  for (std::uint32_t i = threadIdx.x; i < width; i += blockDim.x) {
    dst[static_cast<std::size_t>(t) * width + i] = src[i];
  }
}

__global__ void MtpAddEmbeddingKernel(const float* embedding, float* residual,
                                      std::uint32_t hidden,
                                      std::uint32_t streams) {
  const std::uint32_t t = blockIdx.x;
  for (std::uint32_t i = threadIdx.x; i < streams * hidden; i += blockDim.x) {
    residual[static_cast<std::size_t>(t) * streams * hidden + i] +=
        embedding[static_cast<std::size_t>(t) * hidden + i % hidden];
  }
}

__device__ __forceinline__ ArgmaxCandidate BetterCandidate(ArgmaxCandidate a,
                                                           ArgmaxCandidate b) {
  return b.value > a.value || (b.value == a.value && b.index < a.index) ? b : a;
}

__device__ ArgmaxCandidate ArgmaxBlock(ArgmaxCandidate best,
                                       ArgmaxCandidate* shared) {
  const unsigned lane = threadIdx.x & 31u;
  const unsigned wave = threadIdx.x >> 5u;
  for (int offset = 16; offset > 0; offset >>= 1) {
    best = BetterCandidate(
        best, {XorLane(best.value, offset), XorLane(best.index, offset)});
  }
  if (lane == 0) {
    shared[wave] = best;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (unsigned w = 1; w < kThreads / 32; ++w) {
      best = BetterCandidate(best, shared[w]);
    }
  }
  return best;
}

__global__ void ArgmaxPartialKernel(const float* logits,
                                    ArgmaxCandidate* partial,
                                    std::uint32_t vocab) {
  __shared__ ArgmaxCandidate shared[kThreads / 32];
  const std::uint32_t t = blockIdx.y;
  const float* src = logits + static_cast<std::size_t>(t) * vocab;
  ArgmaxCandidate best{-INFINITY, INT32_MAX};
  for (std::uint32_t i = blockIdx.x * kThreads + threadIdx.x; i < vocab;
       i += kArgmaxParts * kThreads) {
    best = BetterCandidate(best, {src[i], static_cast<std::int32_t>(i)});
  }
  best = ArgmaxBlock(best, shared);
  if (threadIdx.x == 0) {
    partial[t * kArgmaxParts + blockIdx.x] = best;
  }
}

__global__ void ArgmaxFinishKernel(const float* logits,
                                   const ArgmaxCandidate* partial,
                                   std::int32_t* out, std::uint32_t vocab) {
  __shared__ ArgmaxCandidate shared[kThreads / 32];
  const std::uint32_t t = blockIdx.x;
  ArgmaxCandidate best{-INFINITY, INT32_MAX};
  if (threadIdx.x < kArgmaxParts) {
    best = partial[t * kArgmaxParts + threadIdx.x];
  }
  best = ArgmaxBlock(best, shared);
  if (threadIdx.x == 0) {
    // std::max_element keeps element zero when it is NaN; later NaNs
    // never replace a finite candidate.
    out[t] =
        isnan(logits[static_cast<std::size_t>(t) * vocab]) ? 0 : best.index;
  }
}

__device__ __forceinline__ PenaltyArgmaxCandidate
BetterPenaltyCandidate(PenaltyArgmaxCandidate a, PenaltyArgmaxCandidate b) {
  return b.value > a.value || (b.value == a.value && b.index < a.index) ? b : a;
}

__device__ PenaltyArgmaxCandidate PenaltyArgmaxBlock(
    PenaltyArgmaxCandidate best, PenaltyArgmaxCandidate* shared) {
  const unsigned lane = threadIdx.x & 31u;
  const unsigned wave = threadIdx.x >> 5u;
  for (int offset = 16; offset > 0; offset >>= 1)
    best = BetterPenaltyCandidate(
        best, {__shfl_xor(best.value, offset), __shfl_xor(best.index, offset)});
  if (lane == 0)
    shared[wave] = best;
  __syncthreads();
  if (threadIdx.x == 0) {
    for (unsigned w = 1; w < kThreads / 32; ++w)
      best = BetterPenaltyCandidate(best, shared[w]);
  }
  return best;
}

__global__ void PenaltyArgmaxPartialKernel(const float* logits,
                                           GreedyPenaltyRows penalties,
                                           float repeat, float frequency,
                                           float presence,
                                           PenaltyArgmaxCandidate* partial,
                                           std::uint32_t vocab) {
  __shared__ PenaltyArgmaxCandidate shared[kThreads / 32];
  const unsigned row = blockIdx.y;
  const auto* src = logits + std::size_t(row) * vocab;
  PenaltyArgmaxCandidate best{-INFINITY, INT32_MAX};
  for (unsigned token = blockIdx.x * kThreads + threadIdx.x; token < vocab;
       token += kArgmaxParts * kThreads) {
    if (!isfinite(src[token]))
      continue;
    auto begin = penalties.offsets[row];
    auto end = penalties.offsets[row + 1];
    while (begin < end) {
      const auto mid = begin + (end - begin) / 2;
      if (penalties.penalties[mid].token < token)
        begin = mid + 1;
      else
        end = mid;
    }
    double value = src[token];
    if (begin < penalties.offsets[row + 1] &&
        penalties.penalties[begin].token == token) {
      const auto penalty = penalties.penalties[begin];
      // Preserve the CPU's FP64 operations. In particular, do not narrow
      // the adjusted logit before comparing close candidates.
      if (penalty.repeated && repeat != 1.0F)
        value = value <= 0 ? __dmul_rn(value, double(repeat))
                           : __ddiv_rn(value, double(repeat));
      value = __dadd_rn(value, -__dmul_rn(double(frequency),
                                          double(penalty.generated_count)));
      if (penalty.generated_count != 0)
        value = __dadd_rn(value, -double(presence));
    }
    best =
        BetterPenaltyCandidate(best, {value, static_cast<std::int32_t>(token)});
  }
  best = PenaltyArgmaxBlock(best, shared);
  if (threadIdx.x == 0)
    partial[row * kArgmaxParts + blockIdx.x] = best;
}

__global__ void PenaltyArgmaxFinishKernel(const float* logits,
                                          const PenaltyArgmaxCandidate* partial,
                                          ArgmaxCandidate* out,
                                          std::uint32_t vocab) {
  __shared__ PenaltyArgmaxCandidate shared[kThreads / 32];
  const auto row = blockIdx.x;
  PenaltyArgmaxCandidate best{-INFINITY, INT32_MAX};
  if (threadIdx.x < kArgmaxParts)
    best = partial[row * kArgmaxParts + threadIdx.x];
  best = PenaltyArgmaxBlock(best, shared);
  if (threadIdx.x == 0)
    out[row] =
        best.index < vocab
            ? ArgmaxCandidate{logits[std::size_t(row) * vocab + best.index],
                              best.index}
            : ArgmaxCandidate{NAN, -1};
}

constexpr unsigned kMtpCandidateTile = 1024;

__global__ void GatherArgmaxCandidatesKernel(const float* logits,
                                             const std::uint32_t* ids,
                                             ArgmaxCandidate* out,
                                             std::uint32_t rows,
                                             std::uint32_t vocab) {
  const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < rows) {
    const auto id = ids[row];
    out[row] = id < vocab
                   ? ArgmaxCandidate{logits[std::size_t(row) * vocab + id],
                                     static_cast<std::int32_t>(id)}
                   : ArgmaxCandidate{NAN, -1};
  }
}

// A token excluded from its tile's top Keep cannot enter the global top Keep.
// Reduce tiles repeatedly, retaining the original order of equal scores.
// Only token IDs need to survive between passes; the original logit buffer
// supplies scores and preserves the sign of zero in the final output.
template<unsigned Keep>
__global__ void MtpCandidateTileKernel(const float* logits,
                                       const std::uint32_t* input,
                                       std::uint32_t* output, float* scores,
                                       std::uint32_t size,
                                       std::uint32_t vocab) {
  using Sort = hipcub::BlockRadixSort<float, kThreads, 4, std::uint32_t>;
  __shared__ Sort::TempStorage scratch;
  float keys[4];
  std::uint32_t ids[4];
#pragma unroll
  for (unsigned j = 0; j < 4; ++j) {
    const std::size_t i =
        std::size_t(blockIdx.x) * kMtpCandidateTile + threadIdx.x * 4 + j;
    const auto id = i < size ? (input != nullptr ? input[i] : i) : UINT32_MAX;
    ids[j] = static_cast<std::uint32_t>(id);
    const float value = id < vocab ? logits[id] : -INFINITY;
    keys[j] = isfinite(value) ? (value == 0.0F ? 0.0F : value) : -INFINITY;
  }
  Sort(scratch).SortDescending(keys, ids);
#pragma unroll
  for (unsigned j = 0; j < 4; ++j) {
    const unsigned rank = threadIdx.x * 4 + j;
    if (rank < min(Keep, size)) {
      output[blockIdx.x * Keep + rank] = ids[j];
      if (scores != nullptr) {
        const float value = ids[j] < vocab ? logits[ids[j]] : -INFINITY;
        scores[rank] = isfinite(value) ? value : -INFINITY;
      }
    }
  }
}

__global__ void CopyKernel(const float* src, float* dst, std::size_t count) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < count) {
    dst[i] = src[i];
  }
}

inline unsigned Blocks(std::size_t count) {
  return static_cast<unsigned>((count + kThreads - 1) / kThreads);
}

// A barrier for kernels whose waves exchange data through LDS only.
// __syncthreads also waits for every outstanding global load and drops the
// L0 cache, which serializes register prefetches behind the barrier. The
// global inputs are read-only here, so completing LDS traffic is enough.
__device__ __forceinline__ __attribute__((convergent)) void SyncLds() {
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  __builtin_amdgcn_s_barrier();
  asm volatile("" ::: "memory");
}

// Masked prefill attention on the WMMA matrix cores, ported from the Qwen
// 27B route (src/models/qwen/hip/kernels/attention_wmma.hip) to this
// model's 24 x 256 query heads over two KV heads. Wave32 fragment layout: A
// holds row L%16 and 16 contiguous k, B holds column L%16 and 16 contiguous
// k, and C element i is row 2i + L/16, column L%16. Every block owns 32
// queries x 2 heads = 64 rows against one 16-key tile at a time; eight waves
// split as four S tiles x two halves of the head dimension, and the next
// tile's K/V is prefetched into registers behind the current tile's S,
// softmax and PV phases. V reaches LDS transposed with one key per lane so
// the writes stay conflict-free. The optional block mask follows the model's
// sparse selection: keys at or past the query's incomplete tail block are
// always visible, earlier blocks only when their bit is set.
constexpr std::uint32_t kWmmaHeadDim = 256;
constexpr std::uint32_t kWmmaKvHeads = 2;
constexpr std::uint32_t kWmmaKvWidth = kWmmaKvHeads * kWmmaHeadDim;
constexpr std::uint32_t kWmmaHeads = 2;  // query heads per block, divides GQA
// Sixteen queries keep the causal-tail accumulator in registers.
constexpr std::uint32_t kWmmaQueryRows = 16;
constexpr std::uint32_t kWmmaKeys = 16;
constexpr std::uint32_t kWmmaRatio = 4;
constexpr std::uint32_t kWmmaKSteps = kWmmaHeadDim / 16;
// Row padding keeps a 16-byte-per-lane fragment read off a single bank group.
constexpr std::uint32_t kWmmaKStride = kWmmaHeadDim + 8;
// Union-mask capacity: one bit per 4-token block, 262,144 tokens of context.
constexpr std::uint32_t kWmmaMaxMaskWords = 2048;

/// Two row layouts share the kernel. The dense window packs 16 queries x 2
/// heads (a row block is 16 queries of one head, grid.y over head pairs).
/// The sparse window packs four queries x twelve heads into three row
/// blocks without padding, with adjacent blocks covering both KV heads: the key
/// tiles are gathered from the union of the block's query selections and
/// four selections overlap far less than 32 (measured at 16k depth: 846
/// versus 2,478 selected blocks against 512 per query).
template<std::uint32_t kQueryRows, std::uint32_t kKeys, bool kPackHeads,
         std::uint32_t kQueryHeads>
__launch_bounds__(256, 2) __global__ void WmmaCausalAttentionKernel(
    const float* __restrict__ q, const float* __restrict__ gate,
    const __half* __restrict__ k_cache, const __half* __restrict__ v_cache,
    const std::uint32_t* __restrict__ mask, std::uint32_t mask_words,
    float* __restrict__ out, std::uint32_t start_pos, std::uint32_t n_tokens,
    std::uint32_t first_query_group = 0) {
  // The launcher accepts only four-token selection blocks. Keep that
  // geometry constant throughout the key sweep.
  constexpr std::uint32_t ratio = kWmmaRatio;
  // Query heads per KV head, and the row width of the q and output rows.
  constexpr std::uint32_t kWmmaGqa = kQueryHeads / kWmmaKvHeads;
  constexpr std::uint32_t kWmmaAttnWidth = kQueryHeads * kWmmaHeadDim;
  constexpr std::uint32_t kHeadDim = kWmmaHeadDim;
  constexpr std::uint32_t kRowBlocks = kPackHeads
                                           ? (kQueryRows * kWmmaGqa + 15) / 16
                                           : (kQueryRows / 16) * kWmmaHeads;
  static_assert(!kPackHeads || (kQueryRows * kWmmaGqa) % 16 == 0,
                "packed queries x heads fill whole 16-row tiles");
  constexpr std::uint32_t kKeyBlocks = kKeys / 16;
  constexpr std::uint32_t kSTiles = kRowBlocks * kKeyBlocks;
  constexpr std::uint32_t kKStepsPerWave = kWmmaKSteps / 2;
  constexpr std::uint32_t kRows = kRowBlocks * 16;
  constexpr std::uint32_t kOTilesPerWave = (kRowBlocks * kWmmaKSteps) / 8;
  constexpr std::uint32_t kSoftmaxLanes = 4;
  constexpr std::uint32_t kVtStride = kKeys + 8;
  static_assert(2 * kSTiles <= 8, "two waves per S tile");
  static_assert(kOTilesPerWave == 2 * kRowBlocks, "O tiles per wave");
  static_assert(kKeys % 16 == 0 && (kPackHeads || kQueryRows % 16 == 0),
                "16-row WMMA tiles");
  static_assert(kKStepsPerWave * 2 == kWmmaKSteps, "k split");
  static_assert(kWmmaKStride % 8 == 0 && kVtStride % 8 == 0,
                "fragment rows must start on a 16-byte boundary");
  static_assert(kSoftmaxLanes * (kKeys / kSoftmaxLanes) == kKeys, "softmax");

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t wave = tid >> 5u;
  const std::uint32_t sub = lane & 15u;
  const std::uint32_t half_id = lane >> 4u;

  // Keep the two KV heads of nearby queries together in the launch order.
  // This improves cache reuse without changing any query's key sweep.
  const std::uint32_t linear = blockIdx.y * gridDim.x + blockIdx.x;
  const std::uint32_t query_group =
      first_query_group + (kPackHeads ? linear / kWmmaKvHeads : blockIdx.x);
  const std::uint32_t query_start = query_group * kQueryRows;
  const std::uint32_t kv_head =
      kPackHeads ? linear % kWmmaKvHeads : blockIdx.y / (kWmmaGqa / kWmmaHeads);
  const std::uint32_t first_query_head =
      kPackHeads ? kv_head * kWmmaGqa
                 : (kv_head * kWmmaGqa) +
                       ((blockIdx.y % (kWmmaGqa / kWmmaHeads)) * kWmmaHeads);
  constexpr float attention_scale = 1.0F / 16.0F;

  // Row (row block rb, row r) -> (local query, query head, live).
  const auto row_query = [&](std::uint32_t rb, std::uint32_t r) {
    return kPackHeads ? query_start + (rb * 16 + r) / kWmmaGqa
                      : query_start + ((rb / kWmmaHeads) * 16) + r;
  };
  const auto row_head = [&](std::uint32_t rb, std::uint32_t r) {
    return kPackHeads ? first_query_head + (rb * 16 + r) % kWmmaGqa
                      : first_query_head + (rb % kWmmaHeads);
  };
  const auto row_live = [&](std::uint32_t rb, std::uint32_t r) {
    return row_query(rb, r) < n_tokens &&
           (!kPackHeads || rb * 16 + r < kQueryRows * kWmmaGqa);
  };

  // K and V^T have their own buffers so the next tile's S overlaps this
  // tile's PV (see the key sweep below).
  __shared__ __half k_lds[kKeys * kWmmaKStride];
  __shared__ __attribute__((aligned(16))) __half v_lds[kHeadDim * kVtStride];
  // Pad score rows for the four-lane softmax reads and probability rows
  // for the WMMA fragments. Both transposes otherwise repeat LDS banks.
  // Dense score rows are padded to 20 floats: the WMMA scatter stays nearly
  // conflict-free and each softmax lane reads its four scores as a float4.
  // The sparse window keeps 17-float rows and scalar reads (faster there).
  constexpr bool kVectorSoftmax = !kPackHeads;
  constexpr std::uint32_t kScoreStride = kVectorSoftmax ? 20 : 17;
  static_assert(kKeys / kSoftmaxLanes == 4, "one float4 of scores per lane");
  __shared__
      __attribute__((aligned(16))) float s_lds[2][kSTiles][16][kScoreStride];
  __shared__ __attribute__((aligned(16))) __half p_lds[kRows][kKeys + 8];
  __shared__ float row_sum[kRows];
  // Rescale factors grouped as [row block][row parity][row / 2]: a lane of
  // the PV phase needs the eight rows of its parity, read as two float4.
  __shared__ __attribute__((aligned(16))) float row_scale[kRows];

  const std::uint32_t s_tile = wave % kSTiles;
  const std::uint32_t s_kh = wave / kSTiles;
  const std::uint32_t s_rb = s_tile % kRowBlocks;
  const std::uint32_t s_kb = s_tile / kRowBlocks;

  v16h q_frag[kKStepsPerWave];
  if (wave < 2 * kSTiles) {
    const std::uint32_t local_query = row_query(s_rb, sub);
    const bool live = row_live(s_rb, sub);
    const float* q_row =
        q +
        (static_cast<std::size_t>(live ? local_query : 0) * kWmmaAttnWidth) +
        (static_cast<std::size_t>(live ? row_head(s_rb, sub) : 0) * kHeadDim);
#pragma unroll
    for (std::uint32_t ks = 0; ks < kKStepsPerWave; ++ks) {
      const std::uint32_t d0 = ((s_kh * kKStepsPerWave) + ks) * 16;
      const auto* qp = reinterpret_cast<const float4*>(q_row + d0);
#pragma unroll
      for (std::uint32_t v = 0; v < 4; ++v) {
        const float4 f = live ? qp[v] : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        q_frag[ks][(v * 4) + 0] = static_cast<_Float16>(f.x * attention_scale);
        q_frag[ks][(v * 4) + 1] = static_cast<_Float16>(f.y * attention_scale);
        q_frag[ks][(v * 4) + 2] = static_cast<_Float16>(f.z * attention_scale);
        q_frag[ks][(v * 4) + 3] = static_cast<_Float16>(f.w * attention_scale);
      }
    }
  }

  // This wave owns dim tiles `wave` and `wave + 8` for every row block.
  v8f o_acc[kRowBlocks][2] = {};
  // The same four threads own each softmax row throughout the key sweep.
  // Keep its running statistics in registers; only the final denominator
  // and each tile's rescale factor need to cross waves.
  float running_max = -INFINITY;
  float running_sum = 0.0F;

  const std::uint32_t context_end = start_pos + n_tokens;
  const std::uint32_t max_visible =
      min(context_end, start_pos + query_start + kQueryRows);

  // Key tiles are gathered from `kBlocksPerTile` selection blocks (ratio
  // keys each). In the sparse window the blocks come from the union of this
  // block's query masks (every row still applies its own mask below), then
  // every block from the earliest row's tail on; the dense window walks the
  // blocks in order. The sweep therefore costs the union of the selected
  // windows, not the context.
  constexpr std::uint32_t kBlocksPerTile = kKeys / 4;
  static_assert(kBlocksPerTile == 4, "a tile is four selection blocks");
  const std::uint32_t n_blocks = (max_visible + ratio - 1) / ratio;
  const std::uint32_t tail_block =
      ((start_pos + query_start + 1) / ratio);  // first always-visible block
  constexpr bool sparse = kPackHeads;
  // Four 512-block selections plus their incomplete tail. The same LDS
  // stores a mask for arbitrary wider selections used by operator callers.
  constexpr unsigned kListCapacity = 4 * 512 + 4;
  // A compact entry also carries which of the packed queries selected the
  // block, so the softmax reads its mask bits from the tile, not global.
  constexpr unsigned kMaskRows = kPackHeads ? kQueryRows : 1;
  constexpr unsigned kMemberShift = 28;
  static_assert(kMaskRows <= 32 - kMemberShift, "membership bits fit");
  __shared__ unsigned union_words[kListCapacity];
  __shared__ unsigned wave_counts[8];
  bool compact = false;
  unsigned selected = 0;
  if (sparse) {
    // Consecutive word ranges per thread make the prefix scan preserve
    // increasing block order, including ties and the always-visible tail.
    const unsigned live_rows = min(kQueryRows, n_tokens - query_start);
    const unsigned word_count = (n_blocks + 31) / 32;
    const unsigned words_per_thread = (word_count + 255) / 256;
    unsigned local_words[8];
    unsigned row_words[8][kMaskRows];
    unsigned count = 0;
#pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
      const unsigned w = tid * words_per_thread + j;
      unsigned bits = 0;
#pragma unroll
      for (unsigned r = 0; r < kMaskRows; ++r)
        row_words[j][r] = 0;
      if (j < words_per_thread && w < word_count) {
#pragma unroll
        for (unsigned r = 0; r < kMaskRows; ++r) {
          if (r < live_rows) {
            row_words[j][r] = mask[size_t(query_start + r) * mask_words + w];
            bits |= row_words[j][r];
          }
        }
        if (w * 32 >= tail_block)
          bits = ~0u;
        else if ((w + 1) * 32 > tail_block)
          bits |= ~0u << (tail_block % 32);
        if ((w + 1) * 32 > n_blocks)
          bits &= (1u << (n_blocks % 32)) - 1u;
      }
      local_words[j] = bits;
      count += __popc(bits);
    }
    unsigned scan = count;
#pragma unroll
    for (unsigned offset = 1; offset < 32; offset *= 2) {
      unsigned before = __shfl_up(scan, offset, 32);
      if (lane >= offset)
        scan += before;
    }
    if (lane == 31)
      wave_counts[wave] = scan;
    __syncthreads();
    unsigned prefix = scan - count;
#pragma unroll
    for (unsigned w = 0; w < 8; ++w) {
      if (w < wave)
        prefix += wave_counts[w];
      selected += wave_counts[w];
    }
    compact = selected <= kListCapacity;
#pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
      const unsigned word = tid * words_per_thread + j;
      unsigned bits = local_words[j];
      if (compact) {
        while (bits) {
          unsigned bit = __builtin_ctz(bits);
          unsigned members = 0;
#pragma unroll
          for (unsigned r = 0; r < kMaskRows; ++r)
            members |= ((row_words[j][r] >> bit) & 1u) << r;
          union_words[prefix++] = (word * 32 + bit) | (members << kMemberShift);
          bits &= bits - 1;
        }
      } else if (j < words_per_thread && word < word_count) {
        union_words[word] = bits;
      }
    }
    __syncthreads();
  }
  // First visible block at or after `b` (n_blocks when none). Uniform across
  // the block: every thread walks the same words.
  const auto next_block = [&](std::uint32_t b) -> std::uint32_t {
    if (!sparse) {
      return b;
    }
    while (b < tail_block && b < n_blocks) {
      const std::uint32_t bits = union_words[b / 32] >> (b % 32);
      // Never jump past the tail: from tail_block on every block is visible.
      if (bits != 0) {
        return min(b + static_cast<std::uint32_t>(__builtin_ctz(bits)),
                   tail_block);
      }
      b = min(((b / 32) + 1) * 32u, tail_block);
    }
    return b;
  };
  struct Tile {
    std::uint32_t block[kBlocksPerTile];
    std::uint32_t count;
    std::uint32_t members;  // kMaskRows bits per block, compact lists only
  };
  // Gathers the next tile starting the search at block `b`; returns the
  // block to continue from.
  const auto gather_tile = [&](std::uint32_t b, Tile& tile) {
    if constexpr (!sparse) {
      // The dense window's tiles are four consecutive blocks.
      tile.count = min(kBlocksPerTile, n_blocks - min(b, n_blocks));
      tile.members = 0;
#pragma unroll
      for (std::uint32_t i = 0; i < kBlocksPerTile; ++i)
        tile.block[i] = b + i < n_blocks ? b + i : n_blocks;
      return b + tile.count;
    }
    if (compact) {
      tile.count = min(kBlocksPerTile, selected - min(b, selected));
      tile.members = 0;
#pragma unroll
      for (unsigned i = 0; i < kBlocksPerTile; ++i) {
        const unsigned entry = b + i < selected ? union_words[b + i] : 0u;
        tile.block[i] =
            b + i < selected ? entry & ((1u << kMemberShift) - 1u) : n_blocks;
        tile.members |= (entry >> kMemberShift) << (i * kMaskRows);
      }
      return b + tile.count;
    }
    tile.count = 0;
    tile.members = 0;
#pragma unroll
    for (std::uint32_t i = 0; i < kBlocksPerTile; ++i) {
      b = next_block(b);
      const bool have = b < n_blocks;
      tile.block[i] = have ? b : n_blocks;
      tile.count += have ? 1u : 0u;
      b = have ? b + 1 : b;
    }
    return b;
  };
  // Key position of tile row `r` (0..15), or context_end past the tile.
  const auto tile_key = [&](const Tile& tile, std::uint32_t r) {
    if constexpr (!sparse) {
      const std::uint32_t blk = tile.block[0] + (r / ratio);
      return blk < n_blocks ? (blk * ratio) + (r % ratio) : context_end;
    }
    const std::uint32_t i = r / ratio;
    std::uint32_t blk = n_blocks;
#pragma unroll
    for (std::uint32_t j = 0; j < kBlocksPerTile; ++j) {
      if (i == j) {
        blk = tile.block[j];
      }
    }
    return blk < n_blocks ? (blk * ratio) + (r % ratio) : context_end;
  };

  // One key per lane for V, a 16-dim slice per thread: a strided global read
  // in exchange for conflict-free transpose writes.
  constexpr std::uint32_t kVRegs = (kKeys * kHeadDim) / (256 * 8);
  constexpr std::uint32_t kKRegs = (kKeys * (kHeadDim / 8)) / 256;
  static_assert(kKRegs * 256 == kKeys * (kHeadDim / 8), "K stages evenly");
  const std::uint32_t v_key = lane % kKeys;
  const std::uint32_t v_slice = (tid / kKeys) * (kVRegs * 8);
  const auto* v_base =
      v_cache + (static_cast<std::size_t>(kv_head) * kHeadDim) + v_slice;
  const auto* k_base = k_cache + (static_cast<std::size_t>(kv_head) * kHeadDim);

  const auto load_v = [&](const Tile& tile, uint4* dst) {
    const std::uint32_t key_position = tile_key(tile, v_key);
    const bool live = key_position < context_end;
    const auto* src =
        v_base +
        (static_cast<std::size_t>(live ? key_position : 0) * kWmmaKvWidth);
#pragma unroll
    for (std::uint32_t j = 0; j < kVRegs; ++j) {
      dst[j] = live ? *reinterpret_cast<const uint4*>(src + (j * 8))
                    : make_uint4(0u, 0u, 0u, 0u);
    }
  };
  // Coalesced: a wave reads one key row's 512 contiguous bytes.
  const auto load_k = [&](const Tile& tile, uint4* dst) {
#pragma unroll
    for (std::uint32_t n = 0; n < kKRegs; ++n) {
      const std::uint32_t idx = tid + (n * 256);
      const std::uint32_t key_position = tile_key(tile, idx / (kHeadDim / 8));
      const std::uint32_t d8 = (idx % (kHeadDim / 8)) * 8;
      const bool live = key_position < context_end;
      dst[n] =
          live ? *reinterpret_cast<const uint4*>(
                     k_base +
                     (static_cast<std::size_t>(key_position) * kWmmaKvWidth) +
                     d8)
               : make_uint4(0u, 0u, 0u, 0u);
    }
  };

  const auto stage_k = [&](const uint4* regs) {
#pragma unroll
    for (std::uint32_t n = 0; n < kKRegs; ++n) {
      const std::uint32_t idx = tid + (n * 256);
      const std::uint32_t key_row = idx / (kHeadDim / 8);
      const std::uint32_t d8 = (idx % (kHeadDim / 8)) * 8;
      *reinterpret_cast<uint4*>(&k_lds[(key_row * kWmmaKStride) + d8]) =
          regs[n];
    }
  };
  const auto stage_v = [&](const uint4* regs) {
    // Neighbouring lanes hold neighbouring keys of the same dims. Swapping
    // one half with the partner lets each lane store a key pair of one dim
    // as a word: the even lane the even dim, the odd lane the odd dim.
    const bool odd = (v_key & 1u) != 0u;
#pragma unroll
    for (std::uint32_t j = 0; j < kVRegs; ++j) {
      const std::uint32_t words[4] = {regs[j].x, regs[j].y, regs[j].z,
                                      regs[j].w};
#pragma unroll
      for (std::uint32_t w = 0; w < 4; ++w) {
        const std::uint32_t own = words[w];
        const auto partner =
            static_cast<std::uint32_t>(__builtin_amdgcn_mov_dpp(
                static_cast<int>(own), 0xB1, 0xF, 0xF, false));
        const std::uint32_t pair =
            odd ? __builtin_amdgcn_perm(partner, own, 0x03020706U)
                : __builtin_amdgcn_perm(partner, own, 0x05040100U);
        const std::uint32_t dim = v_slice + (j * 8) + (2 * w) + (odd ? 1 : 0);
        *reinterpret_cast<std::uint32_t*>(
            &v_lds[(dim * kVtStride) + (v_key & ~1u)]) = pair;
      }
    }
  };

  // --- S = Q K^T of the tile in k_lds. Each half writes its own slot; the
  // reader sums them.
  const auto scores = [&] {
    if (wave < 2 * kSTiles) {
      v8f s_acc = {};
#pragma unroll
      for (std::uint32_t ks = 0; ks < kKStepsPerWave; ++ks) {
        const std::uint32_t d0 = ((s_kh * kKStepsPerWave) + ks) * 16;
        const v16h k_frag =
            LoadFrag(&k_lds[(((s_kb * 16) + sub) * kWmmaKStride) + d0]);
        s_acc = Wmma(q_frag[ks], k_frag, s_acc);
        if constexpr (kPackHeads) {
          // Bound temporary K fragments without changing the dot-product
          // sequence. Hoisting all eight LDS fragments raises register use.
          if ((ks + 1) % 2 == 0)
            __builtin_amdgcn_sched_barrier(0);
        }
      }
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        s_lds[s_kh][s_tile][(2 * i) + half_id][sub] = s_acc[i];
      }
    }
  };

  // --- online softmax of the scores in s_lds: kSoftmaxLanes threads per
  // query row ---
  const auto softmax = [&](const Tile& tile) {
    const std::uint32_t rg = tid / kSoftmaxLanes;
    if (rg < kRows) {
      const std::uint32_t seg = tid % kSoftmaxLanes;
      constexpr std::uint32_t kPerLane = kKeys / kSoftmaxLanes;
      const std::uint32_t rb = rg / 16;
      const std::uint32_t row = rg % 16;
      const std::uint32_t local_query = row_query(rb, row);
      const bool live_row = row_live(rb, row);
      const std::uint32_t absolute_query = start_pos + local_query;
      // Keys in the query's own incomplete block are always visible; earlier
      // blocks follow the selection mask.
      const std::uint32_t tail_start = ((absolute_query + 1) / ratio) * ratio;
      // The dense window runs without a selection mask.
      const std::uint32_t* words =
          !sparse || mask == nullptr || !live_row
              ? nullptr
              : mask + static_cast<std::size_t>(local_query) * mask_words;
      float part_max = -INFINITY;
      float vals[kPerLane];
      float s0v[kPerLane];
      float s1v[kPerLane];
      // A lane's four keys form one selection block, so the sparse window
      // decides its mask bit once per lane instead of once per key.
      static_assert(kPerLane == ratio, "one selection block per lane");
      bool block_selected = true;
      std::uint32_t blk = 0;
      if constexpr (sparse) {
        blk = n_blocks;
#pragma unroll
        for (std::uint32_t j = 0; j < kBlocksPerTile; ++j) {
          if (seg == j) {
            blk = tile.block[j];
          }
        }
        if (words != nullptr && blk < n_blocks && blk * ratio < tail_start) {
          const std::uint32_t member =
              (seg * kMaskRows) + (local_query - query_start);
          block_selected = compact
                               ? ((tile.members >> member) & 1u) != 0u
                               : ((words[blk / 32] >> (blk % 32)) & 1u) != 0u;
        }
      }
      if constexpr (kVectorSoftmax) {
        const float4 s0 = *reinterpret_cast<const float4*>(
            &s_lds[0][rb][row][seg * kPerLane]);
        const float4 s1 = *reinterpret_cast<const float4*>(
            &s_lds[1][rb][row][seg * kPerLane]);
        s0v[0] = s0.x, s0v[1] = s0.y, s0v[2] = s0.z, s0v[3] = s0.w;
        s1v[0] = s1.x, s1v[1] = s1.y, s1v[2] = s1.z, s1v[3] = s1.w;
      } else {
        // Only lanes with a visible block read their scores, which saves
        // LDS bandwidth, but under one condition so the reads share a wait.
#pragma unroll
        for (std::uint32_t m = 0; m < kPerLane; ++m)
          s0v[m] = s1v[m] = 0.0F;
        if (live_row && block_selected && blk < n_blocks) {
#pragma unroll
          for (std::uint32_t m = 0; m < kPerLane; ++m) {
            const std::uint32_t col = (seg * kPerLane) + m;
            const std::uint32_t s_index = ((col / 16) * kRowBlocks) + rb;
            s0v[m] = s_lds[0][s_index][row][col % 16];
            s1v[m] = s_lds[1][s_index][row][col % 16];
          }
        }
      }
#pragma unroll
      for (std::uint32_t m = 0; m < kPerLane; ++m) {
        const std::uint32_t col = (seg * kPerLane) + m;
        const std::uint32_t key_position = tile_key(tile, col);
        const bool valid = live_row && key_position <= absolute_query &&
                           key_position < context_end && block_selected;
        vals[m] = valid ? (s0v[m] + s1v[m]) : -INFINITY;
        part_max = fmaxf(part_max, vals[m]);
      }
#pragma unroll
      for (std::uint32_t off = 1; off < kSoftmaxLanes; off <<= 1) {
        part_max = fmaxf(part_max, XorLane(part_max, off));
      }
      const float prev_max = running_max;
      const float next_max = fmaxf(prev_max, part_max);
      const float prior_scale =
          isfinite(prev_max) ? __expf(prev_max - next_max) : 0.0F;
      float part_sum = 0.0F;
      __half p[kPerLane];
#pragma unroll
      for (std::uint32_t m = 0; m < kPerLane; ++m) {
        const float w = isfinite(vals[m]) ? __expf(vals[m] - next_max) : 0.0F;
        part_sum += w;
        p[m] = static_cast<__half>(w);
        if constexpr (!kVectorSoftmax)
          p_lds[rg][(seg * kPerLane) + m] = p[m];
      }
      if constexpr (kVectorSoftmax)
        __builtin_memcpy(&p_lds[rg][seg * kPerLane], p, sizeof(p));
#pragma unroll
      for (std::uint32_t off = 1; off < kSoftmaxLanes; off <<= 1) {
        part_sum += XorLane(part_sum, off);
      }
      running_max = next_max;
      // The completed partial sum, then one fused update: written out so
      // fast-math cannot reassociate the reduction into the update.
      running_sum = __fmaf_rn(prior_scale, running_sum, part_sum);
      if (seg == 0) {
        row_scale[kVectorSoftmax ? (rb * 16) + ((row % 2) * 8) + (row / 2)
                                 : rg] = prior_scale;
      }
    }
  };

  // --- rescale the running O by the tile's new maximum, then O += P V. A
  // lane touches only rows 2i + half_id, so the factors are read once per
  // row block.
  const auto accumulate = [&](const Tile& tile) {
#pragma unroll
    for (std::uint32_t rb = 0; rb < kRowBlocks; ++rb) {
      float scale[8];
      if constexpr (kVectorSoftmax) {
        const auto* factors = reinterpret_cast<const float4*>(
            &row_scale[(rb * 16) + (half_id * 8)]);
        const float4 f0 = factors[0];
        const float4 f1 = factors[1];
        scale[0] = f0.x, scale[1] = f0.y, scale[2] = f0.z, scale[3] = f0.w;
        scale[4] = f1.x, scale[5] = f1.y, scale[6] = f1.z, scale[7] = f1.w;
      } else {
#pragma unroll
        for (std::uint32_t i = 0; i < 8; ++i)
          scale[i] = row_scale[(rb * 16) + (2 * i) + half_id];
      }
#pragma unroll
      for (std::uint32_t t = 0; t < 2; ++t) {
#pragma unroll
        for (std::uint32_t i = 0; i < 8; ++i) {
          o_acc[rb][t][i] *= scale[i];
        }
      }
    }
#pragma unroll
    for (std::uint32_t t = 0; t < 2; ++t) {
      const std::uint32_t dim_tile = wave + (t * 8);
      v16h v_frag[kKeyBlocks];
#pragma unroll
      for (std::uint32_t kb = 0; kb < kKeyBlocks; ++kb) {
        v_frag[kb] =
            LoadFrag(&v_lds[(((dim_tile * 16) + sub) * kVtStride) + (kb * 16)]);
      }
#pragma unroll
      for (std::uint32_t rb = 0; rb < kRowBlocks; ++rb) {
#pragma unroll
        for (std::uint32_t kb = 0; kb < kKeyBlocks; ++kb) {
          const v16h p_frag = LoadFrag(&p_lds[(rb * 16) + sub][kb * 16]);
          v8f next = Wmma(p_frag, v_frag[kb], o_acc[rb][t]);
          if constexpr (!kPackHeads) {
            const std::uint32_t first_key = tile.block[0] * ratio;
            // WMMA's dot accumulation can change its last bits when zero
            // probabilities multiply populated future values instead of the
            // zero padding at a chunk boundary. Accumulate each query's final
            // partial tile over its visible keys only. Earlier complete tiles
            // retain the matrix-core path.
            if (first_key + kKeys - 1 > start_pos + query_start) {
#pragma unroll
              for (std::uint32_t i = 0; i < 8; ++i) {
                const std::uint32_t row = (2 * i) + half_id;
                const std::uint32_t absolute_query =
                    start_pos + row_query(rb, row);
                if (absolute_query < first_key + kKeys - 1) {
                  float acc = o_acc[rb][t][i];
                  for (std::uint32_t key = 0;
                       key < kKeys && first_key + key <= absolute_query;
                       ++key) {
                    acc = fmaf(
                        __half2float(p_lds[(rb * 16) + row][key]),
                        __half2float(
                            v_lds[((dim_tile * 16) + sub) * kVtStride + key]),
                        acc);
                  }
                  next[i] = acc;
                }
              }
            }
          }
          o_acc[rb][t] = next;
        }
      }
    }
  };

  // Software-pipelined key sweep. Phase A of step j accumulates tile j's PV
  // while the score waves compute tile j + 1's S; phase B runs tile j + 1's
  // softmax while staging K for tile j + 2 and V for tile j + 1, whose
  // registers were loaded one step earlier. Every row sees the same S, P,
  // rescale and accumulation sequence as a sequential sweep.
  uint4 k_regs[kKRegs] = {};
  uint4 v_regs[kVRegs] = {};
  Tile cur;     // tile j: P in p_lds, V in v_lds
  Tile next;    // tile j + 1: K in k_lds
  Tile k_tile;  // tile j + 2: K in k_regs
  Tile v_tile;  // tile j + 1 V in v_regs
  std::uint32_t cursor = gather_tile(0, cur);
  if (cur.count != 0) {
    load_k(cur, k_regs);
    load_v(cur, v_regs);
  }
  stage_k(k_regs);
  stage_v(v_regs);
  cursor = gather_tile(cursor, next);
  if (next.count != 0) {
    load_k(next, k_regs);
    load_v(next, v_regs);
  }
  SyncLds();
  if (cur.count != 0)
    scores();
  SyncLds();
  if (cur.count != 0)
    softmax(cur);
  stage_k(k_regs);
  v_tile = next;
  cursor = gather_tile(cursor, k_tile);
  if (k_tile.count != 0)
    load_k(k_tile, k_regs);
  SyncLds();

  while (cur.count != 0) {
    // Phase A: k_lds = K(j + 1), v_lds = V(j), p_lds = P(j).
    if (next.count != 0)
      scores();
    accumulate(cur);
    // Finish PV before the barrier. Left alone, the compiler sinks these
    // WMMAs into phase B behind the softmax, which is the critical path.
#pragma unroll
    for (std::uint32_t rb = 0; rb < kRowBlocks; ++rb)
#pragma unroll
      for (std::uint32_t t = 0; t < 2; ++t)
        asm volatile("" : "+v"(o_acc[rb][t]));
    SyncLds();
    // Phase B.
    if (next.count != 0)
      softmax(next);
    stage_v(v_regs);
    stage_k(k_regs);
    cur = next;
    next = k_tile;
    v_tile = next;
    cursor = gather_tile(cursor, k_tile);
    if (k_tile.count != 0)
      load_k(k_tile, k_regs);
    if (v_tile.count != 0)
      load_v(v_tile, v_regs);
    SyncLds();
  }
  if (tid < kRows * kSoftmaxLanes && tid % kSoftmaxLanes == 0)
    row_sum[tid / kSoftmaxLanes] = running_sum;
  SyncLds();

  // --- epilogue: normalize and apply the sigmoid output gate ---
#pragma unroll
  for (std::uint32_t rb = 0; rb < kRowBlocks; ++rb) {
#pragma unroll
    for (std::uint32_t t = 0; t < 2; ++t) {
      const std::uint32_t dim_tile = wave + (t * 8);
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        const std::uint32_t row = (2 * i) + half_id;
        if (!row_live(rb, row)) {
          continue;
        }
        const float denominator = row_sum[(rb * 16) + row];
        const std::size_t offset =
            (static_cast<std::size_t>(row_query(rb, row)) * kWmmaAttnWidth) +
            (static_cast<std::size_t>(row_head(rb, row)) * kHeadDim) +
            (dim_tile * 16) + sub;
        float value =
            (denominator > 0.0F) ? (o_acc[rb][t][i] / denominator) : 0.0F;
        if (gate != nullptr) {
          value *= SigmoidF(gate[offset]);
        }
        out[offset] = value;
      }
    }
  }
}

// W8A8 int8 WMMA GEMM over the GGUF Q8_0 weights, ported from the Qwen 27B
// route (src/models/qwen/hip/kernels/prefill_quant_gemm.hip,
// opt-c163-blocked-w8a8 with the opt-c179 addressing). Weights stay in their
// row-major 34-byte block_q8_0 layout; activations are quantized per 32-wide
// block into WMMA B-fragment order:
//
//   tile(tt, kb) = [b0: 16 tokens x 16 bytes]   offset   0
//                  [b1: 16 tokens x 16 bytes]   offset 256
//                  [16 fp32 token scales    ]   offset 512
//
// with tt = token / 16 and kb the 32-element K block, 576 bytes per tile.
struct Q8_0Block {
  __half d;
  std::int8_t qs[32];
};
static_assert(sizeof(Q8_0Block) == 34, "block_q8_0 must be 34 bytes");

using int32x4_t = __attribute__((__vector_size__(4 * sizeof(int)))) int;
using int32x8_t = __attribute__((__vector_size__(8 * sizeof(int)))) int;

__device__ __forceinline__ int32x8_t WmmaI8(int32x4_t a, int32x4_t b,
                                            int32x8_t c) {
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, true);
}

/// Four elements per lane, eight lanes per 32-wide K block, four blocks per
/// wave: per-block absmax scale, four codes stored as one word straight
/// into the fragment order the GEMM stages from.
__global__ void QuantizeQ8TiledVec4Kernel(const float* __restrict__ x,
                                          void* __restrict__ y,
                                          std::size_t batch, std::size_t k) {
  const std::size_t num_blocks = k / 32;
  const std::size_t b_idx =
      (blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x) >> 3u;
  const std::uint32_t lane8 = threadIdx.x & 7u;
  if (b_idx >= batch * num_blocks) {
    return;
  }
  const std::size_t tok = b_idx / num_blocks;
  const std::size_t blk = b_idx % num_blocks;
  const float4 v = *reinterpret_cast<const float4*>(x + (tok * k) + (blk * 32) +
                                                    (lane8 * 4));
  float max_abs =
      fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
  for (int off = 4; off > 0; off >>= 1) {
    max_abs = fmaxf(max_abs, XorLane(max_abs, off));
  }
  const float d = max_abs / 127.0F;
  const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
  const auto q0 = static_cast<std::uint32_t>(
      static_cast<std::uint8_t>(static_cast<std::int8_t>(roundf(v.x * id))));
  const auto q1 = static_cast<std::uint32_t>(
      static_cast<std::uint8_t>(static_cast<std::int8_t>(roundf(v.y * id))));
  const auto q2 = static_cast<std::uint32_t>(
      static_cast<std::uint8_t>(static_cast<std::int8_t>(roundf(v.z * id))));
  const auto q3 = static_cast<std::uint32_t>(
      static_cast<std::uint8_t>(static_cast<std::int8_t>(roundf(v.w * id))));
  const std::size_t tt = tok / kQ8ActTileTokens;
  const std::size_t tl = tok % kQ8ActTileTokens;
  std::int8_t* tile = Q8ActTile(y, num_blocks, tt, blk);
  const std::uint32_t pos = lane8 * 4;  // 0, 4, ..., 28
  *reinterpret_cast<std::uint32_t*>(tile + ((pos >> 4u) * 256) + (tl * 16) +
                                    (pos & 15u)) =
      q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
  if (lane8 == 0) {
    *reinterpret_cast<float*>(tile + kQ8ActScaleOffset + (tl * sizeof(float))) =
        d;
  }
}

/// One wave per (token, 32-wide K block): per-block absmax scale, codes
/// written straight into the fragment order the GEMM stages from.
__global__ void QuantizeQ8TiledKernel(const float* __restrict__ x,
                                      void* __restrict__ y, std::size_t batch,
                                      std::size_t k) {
  const std::size_t num_blocks = k / 32;
  const std::size_t b_idx =
      (blockIdx.x * (blockDim.x >> 5u)) + (threadIdx.x >> 5u);
  const std::size_t lane_id = threadIdx.x & 31u;
  if (b_idx >= batch * num_blocks) {
    return;
  }
  const std::size_t tok = b_idx / num_blocks;
  const std::size_t blk = b_idx % num_blocks;
  const float val = x[(tok * k) + (blk * 32) + lane_id];
  float max_abs = fabsf(val);
  for (int off = 16; off > 0; off >>= 1) {
    max_abs = fmaxf(max_abs, XorLane(max_abs, off));
  }
  const float d = max_abs / 127.0F;
  const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
  const auto q = static_cast<std::int8_t>(roundf(val * id));
  const std::size_t tt = tok / kQ8ActTileTokens;
  const std::size_t tl = tok % kQ8ActTileTokens;
  std::int8_t* tile = Q8ActTile(y, num_blocks, tt, blk);
  const std::size_t half = lane_id >> 4u;
  const std::size_t pos = lane_id & 15u;
  tile[(half * 256) + (tl * 16) + pos] = q;
  if (lane_id == 0) {
    *reinterpret_cast<float*>(tile + kQ8ActScaleOffset + (tl * sizeof(float))) =
        d;
  }
}

// Preserve the separate scale/SiLU kernel's F32 intermediates before narrowing.
// Without these compiler boundaries, fused F16 output can round differently.
__device__ __forceinline__ float HcScaledSilu(float value) {
  float scaled = value * 0.25F;
  asm volatile("" : "+v"(scaled));
  float result = SiluF(scaled);
  asm volatile("" : "+v"(result));
  return result;
}

/// Tile order of the wide prefill GEMMs (grid.x token tiles, grid.y row
/// tiles): token tiles go in groups of kRasterTokens rows, and each group
/// sweeps every row tile in launch order before the next group starts. A
/// group's activations stay in the caches while the weights stream past, as
/// in a 4,096-row pass; one sweep over 16K rows re-read them from memory
/// for every row tile. Grids up to one group keep their order. Only the
/// block-to-tile assignment changes, so every output tile is computed by the
/// same code from the same operands.
constexpr unsigned kRasterTokens = 4096;
struct RasterTile {
  unsigned token_tile;  // absolute token tile
  unsigned group_tile;  // token tile within its group
  unsigned row_tile;
  unsigned group_width;  // token tiles in this group
};
template<int BN>
__device__ __forceinline__ RasterTile GroupedRasterTile() {
  constexpr unsigned kGroupTiles = kRasterTokens / BN;
  const unsigned per_group = kGroupTiles * gridDim.y;
  const unsigned linear = (blockIdx.y * gridDim.x) + blockIdx.x;
  const unsigned group = linear / per_group;
  const unsigned first = group * kGroupTiles;
  const unsigned width = min(kGroupTiles, gridDim.x - first);
  const unsigned rem = linear - (group * per_group);
  return {first + (rem % width), rem % width, rem / width, width};
}

/// Two-dimensionally blocked W8A8 WMMA GEMM: block = BM rows x BN tokens, BK
/// 32-element K blocks per LDS stage, waves = WM row groups x WN token groups.
/// Out-of-range rows and K blocks are clamped and their scale zeroed, so
/// they contribute exactly zero without divergence. y is [batch][m].
/// kRowsFastest orders the grid (row blocks, token blocks), so the row
/// blocks of one activation tile run back to back and share it in L2.
template<int BM, int BN, int BK, int WM, int WN, bool kHcDown = false,
         bool kRowsFastest = false>
__launch_bounds__(256) __global__ void W8A8BlockedWmmaGEMMKernel(
    const void* __restrict__ w, const void* __restrict__ x_blocks,
    std::conditional_t<kHcDown, __half, float>* __restrict__ y,
    std::size_t batch, std::size_t m, std::size_t k) {
  static_assert(WM * WN == 8, "256 threads is 8 waves");
  static_assert(BM % (16 * WM) == 0 && BN % (16 * WN) == 0);
  static_assert(BN / 16 <= 8,
                "the activation stage assigns one wave per token subtile");
  constexpr int kRowTiles = BM / 16;
  constexpr int kTokTiles = BN / 16;
  constexpr int kWaveRowTiles = kRowTiles / WM;
  constexpr int kWaveTokTiles = kTokTiles / WN;

  // One LDS plane: codes and scales of both operands; the epilogue reuses
  // the first 16 KB to transpose 16 x 32 result tiles per wave.
  constexpr int kABytes = BK * kRowTiles * 32 * 16;
  constexpr int kDwBytes = BK * kRowTiles * 16 * 4;
  constexpr int kBBytes = BK * kTokTiles * 32 * 16;
  constexpr int kDxBytes = BK * kTokTiles * 16 * 4;
  constexpr int kLdsBytes = kABytes + kDwBytes + kBBytes + kDxBytes;
  static_assert(kLdsBytes >= 8 * 512 * 4, "epilogue transposes 16 KB");
  static_assert(kWaveRowTiles % 2 == 0, "the epilogue pairs row tiles");
  __shared__ __attribute__((aligned(16))) std::uint8_t lds[kLdsBytes];
  auto* s_a = reinterpret_cast<int32x4_t(*)[kRowTiles][32]>(lds);
  auto* s_dw = reinterpret_cast<float (*)[kRowTiles][16]>(lds + kABytes);
  auto* s_b =
      reinterpret_cast<int32x4_t(*)[kTokTiles][32]>(lds + kABytes + kDwBytes);
  auto* s_dx = reinterpret_cast<float (*)[kTokTiles][16]>(lds + kABytes +
                                                          kDwBytes + kBBytes);

  const auto* w_blocks = static_cast<const Q8_0Block*>(w);
  const std::size_t num_blocks = k / 32;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  const int wave_row = wave_id / WN;
  const int wave_tok = wave_id % WN;

  // kRowsFastest launches keep their (row blocks, token blocks) grid; the
  // others take the grouped raster order.
  const RasterTile tile = GroupedRasterTile<BN>();
  const std::size_t r_block =
      static_cast<std::size_t>(kRowsFastest ? blockIdx.x : tile.row_tile) * BM;
  const std::size_t t_block =
      static_cast<std::size_t>(kRowsFastest ? blockIdx.y : tile.token_tile) *
      BN;
  const std::size_t tt_block = t_block / kQ8ActTileTokens;

  float acc[kWaveRowTiles][kWaveTokTiles][8];
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        acc[i][j][l] = 0.0F;
      }
    }
  }

  // Staging registers for the next K stage, fetched one stage ahead so the
  // scattered 34-byte block reads overlap the WMMA work.
  constexpr int kPrefetch = (BM * BK) / 256;
  int32x4_t r_q0[kPrefetch];
  int32x4_t r_q1[kPrefetch];
  float r_dw[kPrefetch];
  int32x4_t r_b[BK];
  float r_dx[BK];
  const int b_tile = wave_id;  // one wave per token subtile

  const int num_kb = static_cast<int>(num_blocks);
  const int m_i = static_cast<int>(m);
  const Q8_0Block* w_row[kPrefetch];
  float row_live[kPrefetch];
#pragma unroll
  for (int p = 0; p < kPrefetch; ++p) {
    const int r = static_cast<int>(r_block) + (((p * 256) + tid) / BK);
    const int r_clamped = (r < m_i) ? r : (m_i - 1);
    w_row[p] = w_blocks + (static_cast<std::size_t>(r_clamped) * num_blocks);
    row_live[p] = (r < m_i) ? 1.0F : 0.0F;
  }
  const auto* b_base = static_cast<const std::int8_t*>(x_blocks) +
                       ((tt_block + static_cast<std::size_t>(b_tile)) *
                        num_blocks * kQ8ActTileBytes);
  const bool b_live = b_tile < kTokTiles;

  const auto fetch_stage = [&](int kb0) {
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      const int kb = kb0 + (((p * 256) + tid) % BK);
      const int kb_clamped = (kb < num_kb) ? kb : (num_kb - 1);
      const Q8_0Block& blk = w_row[p][kb_clamped];
      __builtin_memcpy(&r_q0[p], blk.qs + 0, 16);
      __builtin_memcpy(&r_q1[p], blk.qs + 16, 16);
      r_dw[p] = __half2float(blk.d) * ((kb < num_kb) ? row_live[p] : 0.0F);
    }
    if (b_live) {
#pragma unroll
      for (int i = 0; i < BK; ++i) {
        const int kb = kb0 + i;
        const int kb_clamped = (kb < num_kb) ? kb : (num_kb - 1);
        const auto* tile =
            b_base + (static_cast<std::size_t>(kb_clamped) * kQ8ActTileBytes);
        r_b[i] = reinterpret_cast<const int32x4_t*>(tile)[lane_id];
        r_dx[i] = ((kb < num_kb) ? 1.0F : 0.0F) *
                  reinterpret_cast<const float*>(
                      tile + kQ8ActScaleOffset)[lane_id & 15];
      }
    }
  };

  const auto commit_stage = [&]() {
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      const int idx = (p * 256) + tid;
      const int rr = idx / BK;
      const int kk = idx % BK;
      const int rs = rr / 16;
      const int rl = rr % 16;
      s_a[kk][rs][rl] = r_q0[p];
      s_a[kk][rs][16 + rl] = r_q1[p];
      s_dw[kk][rs][(rl % 2 == 0) ? (rl / 2) : (8 + (rl / 2))] = r_dw[p];
    }
    if (b_live) {
#pragma unroll
      for (int i = 0; i < BK; ++i) {
        s_b[i][b_tile][lane_id] = r_b[i];
        if (lane_id < 16) {
          s_dx[i][b_tile][lane_id] = r_dx[i];
        }
      }
    }
  };

  fetch_stage(0);
  for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
    commit_stage();
    __syncthreads();
    if (kb0 + BK < num_kb) {
      fetch_stage(kb0 + BK);
    }

#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
      int32x4_t a0[kWaveRowTiles];
      int32x4_t a1[kWaveRowTiles];
      float dw[kWaveRowTiles][8];
#pragma unroll
      for (int i = 0; i < kWaveRowTiles; ++i) {
        const int rs = (wave_row * kWaveRowTiles) + i;
        a0[i] = s_a[kb][rs][sub_lane];
        a1[i] = s_a[kb][rs][16 + sub_lane];
        const float4 lo =
            *reinterpret_cast<const float4*>(&s_dw[kb][rs][half_id * 8]);
        const float4 up =
            *reinterpret_cast<const float4*>(&s_dw[kb][rs][(half_id * 8) + 4]);
        dw[i][0] = lo.x;
        dw[i][1] = lo.y;
        dw[i][2] = lo.z;
        dw[i][3] = lo.w;
        dw[i][4] = up.x;
        dw[i][5] = up.y;
        dw[i][6] = up.z;
        dw[i][7] = up.w;
      }
      // Token-tile operands are read one tile at a time to keep the live
      // register set small enough for the BK=2 stage.
#pragma unroll
      for (int j = 0; j < kWaveTokTiles; ++j) {
        const int ts = (wave_tok * kWaveTokTiles) + j;
        const int32x4_t b0 = s_b[kb][ts][sub_lane];
        const int32x4_t b1 = s_b[kb][ts][16 + sub_lane];
        const float dx = s_dx[kb][ts][sub_lane];
#pragma unroll
        for (int i = 0; i < kWaveRowTiles; ++i) {
          int32x8_t c = {0, 0, 0, 0, 0, 0, 0, 0};
          c = WmmaI8(a0[i], b0, c);
          c = WmmaI8(a1[i], b1, c);
#pragma unroll
          for (int l = 0; l < 8; ++l) {
            acc[i][j][l] += (dw[i][l] * dx) * static_cast<float>(c[l]);
          }
        }
      }
#if __clang_major__ >= 23
      // LLVM 23 hoists the next K block's operands above this one's WMMAs,
      // which spills registers on gfx1151. ROCm 7.2.3 (LLVM 22) does not, and
      // the fence costs it about 3%.
      __builtin_amdgcn_sched_barrier(0);
#endif
    }
    __syncthreads();
  }

  // Transpose the result through LDS, two row tiles at a time, so every
  // global store covers 32 consecutive rows of one token: a full 128-byte
  // line (half lines cost a read-modify-write on the fabric).
  __syncthreads();
  constexpr unsigned kOutputStride = kHcDown ? 36 : 32;
  static_assert(8 * 16 * kOutputStride * sizeof(float) <= sizeof(lds));
  float* tile_scratch =
      reinterpret_cast<float*>(lds) + wave_id * 16 * kOutputStride;
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; i += 2) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
      // scratch[token][row] over 16 tokens x 32 rows.
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        tile_scratch[(sub_lane * kOutputStride) + (2 * l) + half_id] =
            acc[i][j][l];
        tile_scratch[(sub_lane * kOutputStride) + 16 + (2 * l) + half_id] =
            acc[i + 1][j][l];
      }
      __builtin_amdgcn_wave_barrier();
      const std::size_t r0 =
          r_block +
          static_cast<std::size_t>((((wave_row * kWaveRowTiles) + i) * 16));
      const std::size_t t0 =
          t_block +
          static_cast<std::size_t>((((wave_tok * kWaveTokTiles) + j) * 16));
      // Lane pair (2p, 2p + 1) stores token p's 32 rows as eight float4.
      const int tok_l = lane_id >> 1;
      const int row_l = (lane_id & 1) * 16;
      const std::size_t tok = t0 + static_cast<std::size_t>(tok_l);
      const auto* src = reinterpret_cast<const float4*>(
          tile_scratch + (tok_l * kOutputStride) + row_l);
      if (tok < batch && r0 + 32 <= m) {
        if constexpr (kHcDown) {
          auto* dst = y + tok * m + r0 + static_cast<std::size_t>(row_l);
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const float4 v = src[q];
            *reinterpret_cast<__half2*>(dst + 4 * q) =
                __floats2half2_rn(HcScaledSilu(v.x), HcScaledSilu(v.y));
            *reinterpret_cast<__half2*>(dst + 4 * q + 2) =
                __floats2half2_rn(HcScaledSilu(v.z), HcScaledSilu(v.w));
          }
        } else {
          auto* dst = reinterpret_cast<float4*>(
              y + (tok * m) + r0 + static_cast<std::size_t>(row_l));
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            dst[q] = src[q];
          }
        }
      } else if (tok < batch) {
#pragma unroll
        for (int q = 0; q < 16; ++q) {
          const std::size_t r = r0 + static_cast<std::size_t>(row_l + q);
          if (r < m) {
            const float value =
                tile_scratch[(tok_l * kOutputStride) + row_l + q];
            if constexpr (kHcDown)
              y[(tok * m) + r] = __float2half_rn(HcScaledSilu(value));
            else
              y[(tok * m) + r] = value;
          }
        }
      }
      __builtin_amdgcn_wave_barrier();
    }
  }
}

// Routed expert GEMMs: assignment rows are compacted by expert with every
// bucket padded to a 16-row tile (`pad_bounds`), so a token tile never
// straddles experts; `rows_out` maps a compact row to its (token, slot)
// output row or -1 for padding.
constexpr std::size_t kRoutedTileTokens = 16;

struct Q4KBlock {
  __half d;
  __half dmin;
  std::uint8_t scales[12];
  std::uint8_t qs[128];
};
static_assert(sizeof(Q4KBlock) == 144, "block_q4_K must be 144 bytes");

struct Q5_1Block {
  __half d;
  __half m;
  std::uint32_t qh;
  std::uint8_t qs[16];
};
static_assert(sizeof(Q5_1Block) == 24, "block_q5_1 must be 24 bytes");

/// Byte `i` of the 16-byte block header (d, dmin, scales[12]).
__device__ __forceinline__ std::uint32_t HeaderByte(const uint4& h,
                                                    std::uint32_t i) {
  const std::uint32_t word = i < 4 ? h.x : i < 8 ? h.y : i < 12 ? h.z : h.w;
  return (word >> (8U * (i & 3U))) & 0xFFU;
}

// Routed F16 WMMA expert GEMM. The int8 kernel above pays a float epilogue
// and an activation-sum correction every K block because the per-32 scales
// of both operands sit outside the integer dot product; here the weights are
// dequantized to F16 right after the LDS read (each wave decodes only its own
// sixteen rows) and the activations are F16 rows, so the matrix core
// accumulates the whole K extent in F32 with no per-block work. The codes
// stay packed in LDS (4 bits for Q4_K, 4 + 1 for Q5_1), which keeps a
// two-K-block stage at 11-12 KB and five blocks resident per WGP.
//
// A code becomes a half through a byte permute into the mantissa of 1024.0
// (0x6400 | q = 1024 + q exactly for q < 32, the half's unit being 1 there),
// a packed subtract of 1024 (exact), then one packed FMA:
//
//     w = q * scale + bias
//
// with (scale, bias) = (d * sc, -dmin * mn) for Q4_K and (d, m) for Q5_1,
// staged per (row, K block) as a half2.
//
// grid (m / BM, tiles): `tiles[y]` packs the expert in the low 16 bits and
// the token macro tile index in the high 16, so no block is launched for an
// empty tile; the row blocks of one tile are consecutive in dispatch order so
// they share the tile's gathered activations through L2. Block (x, y)
// computes rows x*BM.. of the expert against its
// compact rows [pad_bounds[e] + j*BN, +BN) and scatters them to
// out[rows_out[c]][row] (F32, or F16 with the SwiGLU applied when `out_half`
// is given: the up projection then writes the down projection's input).
constexpr std::uint32_t kHalfMagic = 0x64646464U;  // 1024.0 high bytes

/// block_q5_K: the Q4_K header, 32 high-bit bytes (bit s of byte j is the
/// fifth bit of element j of K block s), then the Q4_K nibble layout.
constexpr std::size_t kQ5KBlockBytes = 176;
/// block_q6_K: ql[128], qh[64], scales[16], d (half).
constexpr std::size_t kQ6KBlockBytes = 210;

/// Q6_K K block `b` (0..7) of a superblock, 16-element half `part`:
/// codes 0..63 packed four per word.
__device__ __forceinline__ void Q6KCodes(const std::uint8_t* sb, int b,
                                         int part, std::uint32_t (&codes)[4]) {
  const int n = b / 4;
  const int q = b % 4;
  std::uint32_t ql[4];
  std::uint32_t qh[4];
  __builtin_memcpy(ql, sb + 64 * n + 32 * (q % 2) + 16 * part, 16);
  __builtin_memcpy(qh, sb + 128 + 32 * n + 16 * part, 16);
  const unsigned lo_shift = 4U * static_cast<unsigned>(q / 2);
  const unsigned hi_shift = 2U * static_cast<unsigned>(q);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    codes[i] = ((ql[i] >> lo_shift) & 0x0F0F0F0FU) |
               (((qh[i] >> hi_shift) & 0x03030303U) << 4U);
  }
}

__device__ __forceinline__ float Q6KScale(const std::uint8_t* sb, int g) {
  const auto sc = static_cast<std::int8_t>(sb[192 + g]);
  std::uint16_t d;
  __builtin_memcpy(&d, sb + 208, 2);
  return __half2float(__ushort_as_half(d)) * static_cast<float>(sc);
}

template<WeightType kType>
__device__ __forceinline__ std::size_t RoutedF16RowBytes(std::size_t k) {
  return kType == WeightType::kQ4_K   ? (k / 256) * sizeof(Q4KBlock)
         : kType == WeightType::kQ5_K ? (k / 256) * kQ5KBlockBytes
         : kType == WeightType::kQ6_K ? (k / 256) * kQ6KBlockBytes
         : kType == WeightType::kQ5_1 ? (k / 32) * sizeof(Q5_1Block)
                                      : (k / 32) * sizeof(Q8_0Block);
}

/// Bit `s` of each of the four bytes of `w`, packed into bits 0-3.
__device__ __forceinline__ std::uint32_t GatherBit(std::uint32_t w, int s) {
  // 0x01020408 moves byte b's bit to bit 24 + b.
  return (((w >> s) & 0x01010101U) * 0x01020408U) >> 24U;
}

/// Four packed 5-bit codes: `nib` holds the 4-bit parts one per byte, `bits`
/// bits j..j+3 of the Q5_1 high-bit word, spread to bit 4 of each byte.
__device__ __forceinline__ std::uint32_t SpreadHighBits(std::uint32_t bits) {
  // 0x00204081 = 1 + 2^7 + 2^14 + 2^21: bit b of `bits` lands at 8b, every
  // cross term falls off the 0x01010101 mask.
  return (__umul24(bits, 0x00204081U) & 0x01010101U) << 4U;
}

/// Four halves from four code bytes: 1024 + q as F16, minus `magic` (1024,
/// or 1152 for a signed byte carried as q + 128), then the affine.
__device__ __forceinline__ void CodesToHalves(std::uint32_t codes,
                                              __half2 magic, __half2 scale2,
                                              __half2 bias2, __half2& lo,
                                              __half2& hi) {
  const std::uint32_t p0 =
      __builtin_amdgcn_perm(codes, kHalfMagic, 0x01050004U);
  const std::uint32_t p1 =
      __builtin_amdgcn_perm(codes, kHalfMagic, 0x03070206U);
  lo = __hfma2(__hadd2(__builtin_bit_cast(__half2, p0), magic), scale2, bias2);
  hi = __hfma2(__hadd2(__builtin_bit_cast(__half2, p1), magic), scale2, bias2);
}

template<WeightType kType, int BM, int BN, int BK, bool kPair = false>
__launch_bounds__(256) __global__
    void RoutedF16GEMMKernel(const void* __restrict__ w,
                             const __half* __restrict__ x,
                             const std::int32_t* __restrict__ tiles,
                             const std::int32_t* __restrict__ pad_bounds,
                             const std::int32_t* __restrict__ rows_in,
                             const std::int32_t* __restrict__ rows_out,
                             const float* __restrict__ swiglu_gate,
                             float* __restrict__ out,
                             __half* __restrict__ out_half, std::size_t m,
                             std::size_t k, const void* __restrict__ w_up,
                             std::size_t out_stride = 0) {
  const std::size_t row_pitch = out_stride != 0 ? out_stride : m;
  static_assert(BM == 128 || BM == 256, "eight waves, 16-row tiles");
  static_assert(!kPair || BM == 128);
  static_assert(BN % 16 == 0 && BN / 16 <= 8);
  static_assert(BK == 2, "one stage is one 32-byte Q4_K nibble group");
  constexpr int kTokTiles = BN / 16;
  constexpr int kWaveRowTiles = BM / 128;  // 16-row tiles per wave
  constexpr bool kQ5 = kType == WeightType::kQ5_1;
  constexpr bool kQ5K = kType == WeightType::kQ5_K;
  constexpr bool kQ6K = kType == WeightType::kQ6_K;
  constexpr bool kQ8 = kType == WeightType::kQ8_0;
  constexpr bool kKQuant = kType == WeightType::kQ4_K || kQ5K;
  // 16-byte code chunks per row and stage: Q4_K's nibble pair and Q5_1's
  // two nibble blocks are two, Q8_0's or Q6_K's two blocks per K32 are four.
  constexpr int kChunks = (kQ8 || kQ6K) ? 2 * BK : BK;

  // LDS plan (bytes): the code plane holds BM rows x kChunks 16-byte chunks
  // with the chunks of nearby rows permuted so a fragment read (one row per
  // lane) covers all bank groups; the activation plane is
  // [kb][16-element quarter][token][16 B] so a fragment read is 256
  // contiguous bytes; the epilogue reuses it all.
  constexpr int kCodeBytes = BM * kChunks * 16;
  constexpr int kHighBytes = (kQ5 || kQ5K) ? BK * BM * 4 : 0;
  constexpr int kScaleBytes = (kQ6K ? 2 * BK : BK) * BM * 4;
  // One slot of padding per activation quarter plane: the eight chunks of
  // a token then land on eight bank groups when they are written.
  constexpr int kActStride = BN + 1;
  constexpr int kActBytes = BK * 4 * kActStride * 16;
  // The epilogue transposes one 16x16 tile per wave through the same
  // bytes (8 KB), which the narrow tile's stages do not reach.
  constexpr int kStageBytes = kCodeBytes + kHighBytes + kScaleBytes + kActBytes;
  constexpr int kLdsBytes = kStageBytes > 8 * 1024 ? kStageBytes : 8 * 1024;
  __shared__ __attribute__((aligned(16))) std::uint8_t lds[kLdsBytes];
  auto* s_codes = reinterpret_cast<uint4*>(lds);
  auto* s_high = reinterpret_cast<std::uint32_t*>(lds + kCodeBytes);
  auto* s_scale =
      reinterpret_cast<std::uint32_t*>(lds + kCodeBytes + kHighBytes);
  auto* s_act =
      reinterpret_cast<uint4*>(lds + kCodeBytes + kHighBytes + kScaleBytes);

  const std::int32_t tile = tiles[blockIdx.y];
  const int expert = tile & 0xFFFF;
  const int t_local = (tile >> 16) * BN;
  const int bucket_begin = pad_bounds[expert];
  const int bucket_rows = pad_bounds[expert + 1] - bucket_begin;
  const int live_tok_tiles =
      std::min(kTokTiles, (bucket_rows - t_local + 15) / 16);
  const int num_kb = static_cast<int>(k / 32);
  const int m_i = static_cast<int>(m);
  const std::size_t row_bytes = RoutedF16RowBytes<kType>(k);
  const auto* w_expert = static_cast<const std::uint8_t*>(w) +
                         static_cast<std::size_t>(expert) * m * row_bytes;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  constexpr int kRows = kPair ? BM / 2 : BM;
  const int r_block = static_cast<int>(blockIdx.x) * kRows;

  // Weight fetch: unit u of a thread is (row = tid / 2 + 128 u, chunk c =
  // tid % 2). Q4_K: the two 16-byte halves of one 32-byte nibble group (two
  // K blocks, low and high nibbles); Q5_1: one 24-byte K block each.
  const int f_c = tid & 1;
  const std::uint8_t* f_ptr[kWaveRowTiles];
  bool f_live[kWaveRowTiles];
  uint4 f_header[kWaveRowTiles];
#pragma unroll
  for (int u = 0; u < kWaveRowTiles; ++u) {
    const int r =
        r_block + (kPair ? (tid >> 1) % kRows : (tid >> 1) + (u * 128));
    f_live[u] = r < m_i;
    const std::uint8_t* weights = w_expert;
    if constexpr (kPair) {
      if ((tid >> 1) >= kRows) {
        weights = static_cast<const std::uint8_t*>(w_up) +
                  static_cast<std::size_t>(expert) * m * row_bytes;
      }
    }
    f_ptr[u] = weights +
               static_cast<std::size_t>(f_live[u] ? r : (m_i - 1)) * row_bytes;
    f_header[u] = make_uint4(0u, 0u, 0u, 0u);
  }
  // The next stage's weights and activations, fetched one stage ahead. The
  // (scale, bias) pair is derived from the raw header word only when the
  // stage is committed, so nothing waits on the loads before the compute.
  uint4 f_codes[kWaveRowTiles];
  // Paired gate/up tiles reuse the full quantized block over four stages.
  // Keep its remaining codes in registers alongside the cached header.
  uint4 code_cache[kWaveRowTiles][4];
  uint4 f_codes_hi[kWaveRowTiles];  ///< Q8_0: the block's second 16 codes
  uint4 f_qh[kWaveRowTiles][2];     ///< Q5_K: the superblock's high bits
  std::uint32_t f_high[kWaveRowTiles];
  std::uint32_t f_dm[kWaveRowTiles];  ///< Q5_1: d | m; Q8_0: d
  int f_sb32[kWaveRowTiles];          ///< Q4_K: the K block in its superblock
  constexpr int kActFetch = BN <= 64 ? 2 : 4;
  uint4 a_data[kActFetch];

  // Activation fetch: BN tokens x (BK * 64) bytes per stage in 16-byte
  // chunks, eight per token; each thread fetches consecutive 256-chunk
  // strides, up to four for a 128-token tile.
  constexpr int kActChunks = BN * BK * 4;
  static_assert(kActChunks <= kActFetch * 256);
  const __half* a_src[kActFetch];
  int a_slot[kActFetch];
#pragma unroll
  for (int i = 0; i < kActFetch; ++i) {
    const int chunk = tid + (i * 256);
    const int t = chunk / (BK * 4);
    const int sub = chunk % (BK * 4);
    const int c_row = t_local + t;
    const std::int32_t src = (chunk < kActChunks && c_row < bucket_rows)
                                 ? rows_in[bucket_begin + c_row]
                                 : -1;
    a_src[i] = src >= 0 ? x + (static_cast<std::size_t>(src) * k) + (sub * 8)
                        : nullptr;
    // s_act[(kb * 4 + quarter) * kActStride + t]
    a_slot[i] = chunk < kActChunks ? (sub * kActStride) + t : -1;
  }

  const auto swizzle = [](int row, int c) {
    return (row * kChunks) +
           (c ^ (kChunks == 4 ? ((row >> 1) & 3) : ((row >> 2) & 1)));
  };

  const auto fetch_stage = [&](int kb0) {
#pragma unroll
    for (int u = 0; u < kWaveRowTiles; ++u) {
      if constexpr (kQ5) {
        const int kb = kb0 + f_c;
        const auto* words = reinterpret_cast<const uint2*>(f_ptr[u]) + (kb * 3);
        const uint2 w0 = words[0];
        const uint2 w1 = words[1];
        const uint2 w2 = words[2];
        f_codes[u] = make_uint4(w1.x, w1.y, w2.x, w2.y);
        f_high[u] = w0.y;
        f_dm[u] = w0.x;
      } else if constexpr (kQ8) {
        // block_q8_0 is 34 bytes, so the code loads are 2-byte aligned.
        const auto* blk = f_ptr[u] + ((kb0 + f_c) * 34);
        f_dm[u] = *reinterpret_cast<const std::uint16_t*>(blk);
        __builtin_memcpy(&f_codes[u], blk + 2, 16);
        __builtin_memcpy(&f_codes_hi[u], blk + 18, 16);
      } else if constexpr (kQ6K) {
        const int b0 = kb0 % 8;
        const auto* sb =
            f_ptr[u] + static_cast<std::size_t>(kb0 / 8) * kQ6KBlockBytes;
        std::uint32_t c0[4];
        std::uint32_t c1[4];
        Q6KCodes(sb, b0, f_c, c0);
        Q6KCodes(sb, b0 + 1, f_c, c1);
        f_codes[u] = make_uint4(c0[0], c0[1], c0[2], c0[3]);
        f_codes_hi[u] = make_uint4(c1[0], c1[1], c1[2], c1[3]);
        const int b1 = b0 + 1;
        const float s0 =
            f_live[u] ? Q6KScale(sb, 8 * (b0 / 4) + 2 * (b0 % 4) + f_c) : 0.0F;
        const float s1 =
            f_live[u] ? Q6KScale(sb, 8 * (b1 / 4) + 2 * (b1 % 4) + f_c) : 0.0F;
        f_dm[u] = __builtin_bit_cast(std::uint32_t, __floats2half2_rn(s0, s1));
      } else {
        constexpr int kBlockChunks = kQ5K ? 11 : 9;
        constexpr int kCodeChunk = kQ5K ? 3 : 1;
        const int block = kb0 / 8;
        const auto* blk =
            reinterpret_cast<const uint4*>(f_ptr[u]) + (block * kBlockChunks);
        // The K sweep enters a new superblock every eight Q8-sized blocks.
        if (kb0 % 8 == 0) {
          f_header[u] = blk[0];
          if constexpr (kPair) {
#pragma unroll
            for (int group = 0; group < 4; ++group)
              code_cache[u][group] = blk[kCodeChunk + group * 2 + f_c];
          }
          if constexpr (kQ5K) {
            f_qh[u][0] = blk[1];
            f_qh[u][1] = blk[2];
          }
        }
        const int sb32 = (kb0 % 8) + f_c;
        if constexpr (kPair) {
          const int group = sb32 / 2;
          // Blend the four cached chunks with masks. Do not select one slot
          // with the runtime group: the compiler can change any such selection
          // into an address select. Clang 23 does this, and then the cache is
          // in scratch memory, not in VGPRs.
          const std::uint32_t m0 = 0u - static_cast<std::uint32_t>(group == 0);
          const std::uint32_t m1 = 0u - static_cast<std::uint32_t>(group == 1);
          const std::uint32_t m2 = 0u - static_cast<std::uint32_t>(group == 2);
          const std::uint32_t m3 = 0u - static_cast<std::uint32_t>(group == 3);
          const uint4& c0 = code_cache[u][0];
          const uint4& c1 = code_cache[u][1];
          const uint4& c2 = code_cache[u][2];
          const uint4& c3 = code_cache[u][3];
          f_codes[u] =
              make_uint4((c0.x & m0) | (c1.x & m1) | (c2.x & m2) | (c3.x & m3),
                         (c0.y & m0) | (c1.y & m1) | (c2.y & m2) | (c3.y & m3),
                         (c0.z & m0) | (c1.z & m1) | (c2.z & m2) | (c3.z & m3),
                         (c0.w & m0) | (c1.w & m1) | (c2.w & m2) | (c3.w & m3));
        } else {
          f_codes[u] = blk[kCodeChunk + (sb32 / 2) * 2 + f_c];
        }
        f_sb32[u] = sb32;
        if constexpr (kQ5K) {
          // Bit sb32 of the 32 high-bit bytes, packed as the Q5_1 word.
          const std::uint32_t qh[8] = {f_qh[u][0].x, f_qh[u][0].y, f_qh[u][0].z,
                                       f_qh[u][0].w, f_qh[u][1].x, f_qh[u][1].y,
                                       f_qh[u][1].z, f_qh[u][1].w};
          std::uint32_t high = 0;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            high |= GatherBit(qh[i], sb32) << (4 * i);
          }
          f_high[u] = high;
        }
      }
    }
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
      a_data[i] = a_src[i] != nullptr
                      ? *reinterpret_cast<const uint4*>(a_src[i] + (kb0 * 32))
                      : make_uint4(0u, 0u, 0u, 0u);
    }
  };

  const auto commit_stage = [&]() {
#pragma unroll
    for (int u = 0; u < kWaveRowTiles; ++u) {
      const int row = (tid >> 1) + (u * 128);
      std::uint32_t scale_bias = 0;
      if constexpr (kQ8) {
        s_codes[swizzle(row, 2 * f_c)] = f_codes[u];
        s_codes[swizzle(row, (2 * f_c) + 1)] = f_codes_hi[u];
        scale_bias = f_live[u] ? f_dm[u] : 0U;  // half2 (d, 0)
      } else if constexpr (kQ6K) {
        s_codes[swizzle(row, f_c)] = f_codes[u];
        s_codes[swizzle(row, 2 + f_c)] = f_codes_hi[u];
      } else {
        s_codes[swizzle(row, f_c)] = f_codes[u];
      }
      if constexpr (kQ5K) {
        s_high[(f_c * BM) + row] = f_high[u];
      }
      if constexpr (kQ8) {
      } else if constexpr (kQ6K) {
        const __half2 dm = __builtin_bit_cast(__half2, f_dm[u]);
        const float d0 = f_live[u] ? __low2float(dm) : 0.0F;
        const float d1 = f_live[u] ? __high2float(dm) : 0.0F;
        s_scale[(f_c * BM) + row] =
            __builtin_bit_cast(std::uint32_t, __floats2half2_rn(d0, 0.0F));
        s_scale[((2 + f_c) * BM) + row] =
            __builtin_bit_cast(std::uint32_t, __floats2half2_rn(d1, 0.0F));
      } else if constexpr (kQ5) {
        s_high[(f_c * BM) + row] = f_high[u];
        const __half2 dm = __builtin_bit_cast(__half2, f_dm[u]);
        const float d = f_live[u] ? __low2float(dm) : 0.0F;
        const float mn = f_live[u] ? __high2float(dm) : 0.0F;
        scale_bias =
            __builtin_bit_cast(std::uint32_t, __floats2half2_rn(d, mn));
      } else {
        const int sb32 = f_sb32[u];
        std::uint32_t sc = 0;
        std::uint32_t mn = 0;
        if (sb32 < 4) {
          sc = HeaderByte(f_header[u], 4 + sb32) & 0x3FU;
          mn = HeaderByte(f_header[u], 8 + sb32) & 0x3FU;
        } else {
          sc = (HeaderByte(f_header[u], 8 + sb32) & 0x0FU) |
               ((HeaderByte(f_header[u], sb32) >> 6U) << 4U);
          mn = (HeaderByte(f_header[u], 8 + sb32) >> 4U) |
               ((HeaderByte(f_header[u], 4 + sb32) >> 6U) << 4U);
        }
        const __half2 dm = __builtin_bit_cast(__half2, f_header[u].x);
        const float scale =
            f_live[u] ? __low2float(dm) * static_cast<float>(sc) : 0.0F;
        const float offset =
            f_live[u] ? __high2float(dm) * static_cast<float>(mn) : 0.0F;
        scale_bias = __builtin_bit_cast(std::uint32_t,
                                        __floats2half2_rn(scale, -offset));
      }
      if constexpr (!kQ6K) {
        s_scale[(f_c * BM) + row] = scale_bias;
      }
    }
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
      if (a_slot[i] >= 0) {
        s_act[a_slot[i]] = a_data[i];
      }
    }
  };

  v8f acc[kWaveRowTiles][kTokTiles];
#pragma unroll
  for (int u = 0; u < kWaveRowTiles; ++u) {
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
      acc[u][j] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    }
  }

  constexpr float kCodeMagic = kQ8 ? -1152.0F : kQ6K ? -1056.0F : -1024.0F;
  const __half2 magic = __floats2half2_rn(kCodeMagic, kCodeMagic);
  const auto compute_stage = [&]() {
    uint4 raw[kWaveRowTiles][BK];
    if constexpr (!kQ8 && !kQ6K) {
#pragma unroll
      for (int u = 0; u < kWaveRowTiles; ++u) {
        const int row = (wave_id * 16) + (u * 128) + sub_lane;
#pragma unroll
        for (int c = 0; c < BK; ++c) {
          raw[u][c] = s_codes[swizzle(row, c)];
        }
      }
    }
#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
      v16h a_lo[kWaveRowTiles];
      v16h a_hi[kWaveRowTiles];
#pragma unroll
      for (int u = 0; u < kWaveRowTiles; ++u) {
        const int row = (wave_id * 16) + (u * 128) + sub_lane;
        const int scale_slot = kQ6K ? (2 * kb) : kb;
        const __half2 sb =
            __builtin_bit_cast(__half2, s_scale[(scale_slot * BM) + row]);
        const __half2 scale2 = __low2half2(sb);
        const __half2 bias2 = __high2half2(sb);
        std::uint32_t nib[8];
        if constexpr (kQ8) {
          // Q8_0: the block's 32 signed bytes are chunks 2 kb and 2 kb + 1;
          // flipping the sign bit carries q + 128, which the 1152 magic
          // takes back out.
          const uint4 c0 = s_codes[swizzle(row, 2 * kb)];
          const uint4 c1 = s_codes[swizzle(row, (2 * kb) + 1)];
          const std::uint32_t words[8] = {c0.x, c0.y, c0.z, c0.w,
                                          c1.x, c1.y, c1.z, c1.w};
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            nib[i] = words[i] ^ 0x80808080U;
          }
        } else if constexpr (kQ5) {
          // Q5_1: K block kb's 16 bytes are chunk kb; elements 0-15 take
          // the low nibbles, 16-31 the high, plus bit j of the high-bit
          // word.
          const uint4 r = raw[u][kb];
          const std::uint32_t high = s_high[(kb * BM) + row];
          const std::uint32_t words[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            nib[i] = (words[i] & 0x0F0F0F0FU) |
                     SpreadHighBits((high >> (4 * i)) & 0xFU);
            nib[4 + i] = ((words[i] >> 4U) & 0x0F0F0F0FU) |
                         SpreadHighBits((high >> (16 + 4 * i)) & 0xFU);
          }
        } else if constexpr (kQ6K) {
          // Q6_K: the two 16-byte part chunks of K block kb hold the 0..63
          // codes for elements 0-15 and 16-31.
          const uint4 c0 = s_codes[swizzle(row, 2 * kb)];
          const uint4 c1 = s_codes[swizzle(row, (2 * kb) + 1)];
          const std::uint32_t words[8] = {c0.x, c0.y, c0.z, c0.w,
                                          c1.x, c1.y, c1.z, c1.w};
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            nib[i] = words[i];
          }
        } else {
          // Q4_K / Q5_K: elements 0-15 of K block kb0 + kb are the low
          // (kb = 0) or high (kb = 1) nibbles of chunk 0, elements 16-31
          // of chunk 1; Q5_K adds bit j of the staged high-bit word.
          const unsigned shift = 4U * static_cast<unsigned>(kb);
          const std::uint32_t words[8] = {raw[u][0].x, raw[u][0].y, raw[u][0].z,
                                          raw[u][0].w, raw[u][1].x, raw[u][1].y,
                                          raw[u][1].z, raw[u][1].w};
          const std::uint32_t high = kQ5K ? s_high[(kb * BM) + row] : 0U;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            nib[i] = (words[i] >> shift) & 0x0F0F0F0FU;
            if constexpr (kQ5K) {
              nib[i] |= SpreadHighBits((high >> (4 * i)) & 0xFU);
            }
          }
        }
        __half2 h[16];
        if constexpr (kQ6K) {
          const __half2 sb_hi =
              __builtin_bit_cast(__half2, s_scale[((2 * kb + 1) * BM) + row]);
          const __half2 scale2_hi = __low2half2(sb_hi);
          const __half2 bias2_hi = __high2half2(sb_hi);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            CodesToHalves(nib[i], magic, scale2, bias2, h[2 * i], h[2 * i + 1]);
          }
#pragma unroll
          for (int i = 4; i < 8; ++i) {
            CodesToHalves(nib[i], magic, scale2_hi, bias2_hi, h[2 * i],
                          h[2 * i + 1]);
          }
        } else {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            CodesToHalves(nib[i], magic, scale2, bias2, h[2 * i], h[2 * i + 1]);
          }
        }
        __builtin_memcpy(&a_lo[u], &h[0], 32);
        __builtin_memcpy(&a_hi[u], &h[8], 32);
      }
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
        if constexpr (kPair || ((kQ5 || kQ8) && BN >= 48)) {
          // Keep one token tile's LDS fragments live at a time. Hoisting
          // all eight tiles spills registers and defeats the wider tile's
          // reuse of each weight decode. This is a compiler barrier only.
          asm volatile("" ::: "memory");
        }
        // A short expert bucket has no output in the remaining token
        // tiles, so omit their WMMA work.
        if constexpr ((kPair || ((kQ5 || kQ8) && BN >= 48)) && kTokTiles > 1) {
          if (j >= live_tok_tiles)
            continue;
        }
        const uint4* frag =
            s_act + ((kb * 4) * kActStride) + (j * 16) + sub_lane;
        uint4 b[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          b[q] = frag[q * kActStride];
        }
        v16h b_lo;
        v16h b_hi;
        __builtin_memcpy(&b_lo, &b[0], 32);
        __builtin_memcpy(&b_hi, &b[2], 32);
#pragma unroll
        for (int u = 0; u < kWaveRowTiles; ++u) {
          acc[u][j] = Wmma(a_lo[u], b_lo, acc[u][j]);
          acc[u][j] = Wmma(a_hi[u], b_hi, acc[u][j]);
        }
      }
    }
  };

  fetch_stage(0);
  for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
    commit_stage();
    __syncthreads();
    if (kb0 + BK < num_kb) {
      fetch_stage(kb0 + BK);
    }
    compute_stage();
    __syncthreads();
  }

  if constexpr (kPair) {
    // Four waves compute gate rows and four compute the matching up rows.
    // Pair them in the existing LDS allocation, keeping the K accumulation
    // order and avoiding the gate's F32 write/read between projections.
    // Two padding floats keep the accumulator scatter off repeated banks.
    constexpr unsigned stride = 18;
    constexpr unsigned plane = 16 * stride;
    static_assert(8 * plane * sizeof(float) <= kLdsBytes);
    float* base = reinterpret_cast<float*>(lds);
    float* scratch = base + wave_id * plane;
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        scratch[sub_lane * stride + 2 * l + half_id] = acc[0][j][l];
      }
      __syncthreads();
#pragma unroll
      for (int unit = 0; unit < 2; ++unit) {
        const int flat = (unit * 256 + tid) * 2;
        const int t = t_local + j * 16 + flat / kRows;
        const int r = flat % kRows;
        if (t < bucket_rows && r_block + r < m_i) {
          const std::int32_t dst = rows_out[bucket_begin + t];
          if (dst >= 0) {
            const int idx = (r / 16) * plane + (flat / kRows) * stride + r % 16;
            // Preserve the separate projection epilogue's F32 evaluation
            // order before narrowing. Fast-math can otherwise regroup the
            // products and change an F16 rounding tie.
            __half values[2];
#pragma unroll
            for (int v = 0; v < 2; ++v) {
              float product = base[idx + v + 4 * plane] * base[idx + v];
              asm volatile("" : "+v"(product));
              float value = product * SigmoidF(base[idx + v]);
              asm volatile("" : "+v"(value));
              values[v] = __float2half(value);
            }
            const auto offset =
                static_cast<std::size_t>(dst) * row_pitch + r_block + r;
            if (m % 2 == 0 && r_block + r + 1 < m_i) {
              *reinterpret_cast<__half2*>(out_half + offset) =
                  __halves2half2(values[0], values[1]);
            } else {
              out_half[offset] = values[0];
              if (r_block + r + 1 < m_i)
                out_half[offset + 1] = values[1];
            }
          }
        }
      }
      __syncthreads();
    }
    return;
  }

  // One wave writes a complete 128-byte line of F16 output. Padding the
  // shared row by two floats also makes the accumulator scatter conflict-free.
  // Narrow buckets keep the lighter wave-local epilogue below.
  if constexpr (BN >= 48) {
    static_assert(kLdsBytes >= 16 * (BM + 2) * sizeof(float));
    if (out_half != nullptr) {
      constexpr unsigned stride = BM + 2;
      float* scratch = reinterpret_cast<float*>(lds);
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
#pragma unroll
        for (int u = 0; u < kWaveRowTiles; ++u) {
#pragma unroll
          for (int l = 0; l < 8; ++l)
            scratch[sub_lane * stride + wave_id * 16 + u * 128 + 2 * l +
                    half_id] = acc[u][j][l];
        }
        __syncthreads();
#pragma unroll
        for (int round = 0; round < 16 * BM / (256 * 2); ++round) {
          const unsigned flat = (round * 256 + tid) * 2;
          const unsigned tr = flat / BM, row = flat % BM;
          const unsigned t = t_local + j * 16 + tr, r = r_block + row;
          if (t < unsigned(bucket_rows) && r < m) {
            const int dst = rows_out[bucket_begin + t];
            if (dst >= 0) {
              float2 v =
                  *reinterpret_cast<const float2*>(scratch + tr * stride + row);
              const size_t o = size_t(dst) * m + r;
              const size_t wo = size_t(dst) * row_pitch + r;
              if (swiglu_gate != nullptr) {
                v.x *= SiluF(swiglu_gate[o]);
                if (r + 1 < m)
                  v.y *= SiluF(swiglu_gate[o + 1]);
              }
              if (m % 2 == 0 && r + 1 < m)
                *reinterpret_cast<__half2*>(out_half + wo) =
                    __floats2half2_rn(v.x, v.y);
              else {
                out_half[wo] = __float2half(v.x);
                if (r + 1 < m)
                  out_half[wo + 1] = __float2half(v.y);
              }
            }
          }
        }
        __syncthreads();
      }
      return;
    }
  }
  // Transpose each 16x16 tile through LDS, then scatter the 16 rows of each
  // token to its output row.
  float* tile_scratch = reinterpret_cast<float*>(lds) + (wave_id * 256);
#pragma unroll
  for (int u = 0; u < kWaveRowTiles; ++u) {
    const int r0 = r_block + (wave_id * 16) + (u * 128);
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        tile_scratch[(sub_lane * 16) + (2 * l) + half_id] = acc[u][j][l];
      }
      __builtin_amdgcn_wave_barrier();
      const int t0 = t_local + (j * 16);
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const int flat = (s * 32) + lane_id;
        const int t = t0 + (flat >> 4);
        const int r = r0 + (flat & 15);
        if (t < bucket_rows && r < m_i) {
          const std::int32_t dst = rows_out[bucket_begin + t];
          if (dst >= 0) {
            const std::size_t o = (static_cast<std::size_t>(dst) * m) +
                                  static_cast<std::size_t>(r);
            const std::size_t wo = static_cast<std::size_t>(dst) * row_pitch +
                                   static_cast<std::size_t>(r);
            float v = tile_scratch[flat];
            if (out_half != nullptr) {
              out_half[wo] = __float2half(
                  swiglu_gate != nullptr ? v * SiluF(swiglu_gate[o]) : v);
            } else {
              out[wo] = v;
            }
          }
        }
      }
      __builtin_amdgcn_wave_barrier();
    }
  }
}

/// Compacts the routed assignments by expert with 16-row padded buckets.
/// One block: exclusive scan of the padded counts into pad_bounds[0..E].
__global__ void RoutedPadBoundsKernel(const std::uint32_t* __restrict__ counts,
                                      std::int32_t* __restrict__ pad_bounds,
                                      std::int32_t* __restrict__ cursors,
                                      std::int32_t* __restrict__ rows_token,
                                      std::int32_t* __restrict__ rows_slot,
                                      std::uint32_t n_experts) {
  __shared__ std::int32_t padded[1024];
  for (std::uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
    padded[e] = static_cast<std::int32_t>((counts[e] + 15u) / 16u * 16u);
    cursors[e] = 0;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    std::int32_t running = 0;
    for (std::uint32_t e = 0; e < n_experts; ++e) {
      pad_bounds[e] = running;
      running += padded[e];
    }
    pad_bounds[n_experts] = running;
  }
  __syncthreads();
  // Scatter overwrites every occupied row. Only the padding can retain a
  // previous batch's assignments; clear it while the bucket bounds are hot.
  for (std::uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
    for (std::uint32_t row = counts[e];
         row < static_cast<std::uint32_t>(padded[e]); ++row) {
      const auto at = pad_bounds[e] + row;
      rows_token[at] = -1;
      rows_slot[at] = -1;
    }
  }
}

/// rows_token[c] / rows_slot[c] for every routed (token, slot); the order
/// inside a bucket is whatever the atomics produce, which changes nothing:
/// every output row is computed from its own inputs only.
__global__ void RoutedScatterKernel(const std::int32_t* __restrict__ ids,
                                    const std::int32_t* __restrict__ pad_bounds,
                                    std::int32_t* __restrict__ cursors,
                                    std::int32_t* __restrict__ rows_token,
                                    std::int32_t* __restrict__ rows_slot,
                                    std::uint32_t slots, std::uint32_t k) {
  const std::uint32_t slot = blockIdx.x * blockDim.x + threadIdx.x;
  if (slot >= slots) {
    return;
  }
  const std::int32_t e = ids[slot];
  if (e < 0) {
    return;
  }
  const std::int32_t c = pad_bounds[e] + atomicAdd(&cursors[e], 1);
  rows_token[c] = static_cast<std::int32_t>(slot / k);
  rows_slot[c] = static_cast<std::int32_t>(slot);
}

// Q4_1 decode-copy target: 20-byte block (ggml-common.h block_q4_1 layout).
struct Q4_1Block {
  __half d;
  __half m;
  std::uint8_t qs[16];
};
static_assert(sizeof(Q4_1Block) == 20, "block_q4_1 must be 20 bytes");

// Refits each Q8_0 block as a least-squares-fitted Q4_1 block (better than a
// plain rescale; the fork measured ~Q5_1-class error at Q4_1 size).
__global__ void RequantQ8ToQ4_1Kernel(const Q8_0Block* __restrict__ src,
                                      Q4_1Block* __restrict__ dst,
                                      std::size_t blocks) {
  constexpr int kCandidates = 24;
  const std::size_t b = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (b >= blocks) {
    return;
  }
  const Q8_0Block in = src[b];
  const float scale = __half2float(in.d);
  float x[32];
  float lo = INFINITY;
  float hi = -INFINITY;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    x[j] = scale * static_cast<float>(in.qs[j]);
    lo = fminf(lo, x[j]);
    hi = fmaxf(hi, x[j]);
  }
  float best_d = (hi - lo) / 15.0F;
  float best_m = lo;
  if (hi > lo) {
    float best_err = INFINITY;
    for (int c = 0; c < kCandidates; ++c) {
      const float iscale =
          (15.0F + 0.1F * static_cast<float>(c - 8)) / (hi - lo);
      float sl = 0.0F, sl2 = 0.0F, sx = 0.0F, slx = 0.0F;
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        const float l =
            fminf(15.0F, fmaxf(0.0F, floorf((x[j] - lo) * iscale + 0.5F)));
        sl += l;
        sl2 += l * l;
        sx += x[j];
        slx += l * x[j];
      }
      const float det = 32.0F * sl2 - sl * sl;
      if (det <= 0.0F) {
        continue;
      }
      float d = (32.0F * slx - sl * sx) / det;
      float m = (sx - d * sl) / 32.0F;
      d = __half2float(__float2half(d));
      m = __half2float(__float2half(m));
      float err = 0.0F;
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        const float l =
            fminf(15.0F, fmaxf(0.0F, floorf((x[j] - lo) * iscale + 0.5F)));
        const float r = x[j] - (d * l + m);
        err += r * r;
      }
      if (err < best_err) {
        best_err = err;
        best_d = d;
        best_m = m;
      }
    }
  }
  const float inv = best_d != 0.0F ? 1.0F / best_d : 0.0F;
  Q4_1Block out;
  out.d = __float2half(best_d);
  out.m = __float2half(best_m);
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const auto q0 = static_cast<std::uint32_t>(
        fminf(15.0F, fmaxf(0.0F, floorf((x[j] - best_m) * inv + 0.5F))));
    const auto q1 = static_cast<std::uint32_t>(
        fminf(15.0F, fmaxf(0.0F, floorf((x[j + 16] - best_m) * inv + 0.5F))));
    out.qs[j] = static_cast<std::uint8_t>((q0 & 0x0FU) | ((q1 & 0x0FU) << 4U));
  }
  dst[b] = out;
}

/// Up to kMaxParts inject partials held in registers: every load issues
/// before the first add (indices clamped, so none waits behind a branch),
/// and Sum adds parts[0] + ... + parts[n - 1] in order from zero.
struct InjectParts {
  static constexpr std::uint32_t kMaxParts = 16;
  const float* parts;
  std::uint32_t n;
  float v[kMaxParts];

  __device__ __forceinline__ InjectParts(const float* p, std::uint32_t count)
      : parts(p), n(count) {
    if (n - 1 < kMaxParts) {
#pragma unroll
      for (std::uint32_t i = 0; i < kMaxParts; ++i) {
        v[i] = parts[i < n ? i : n - 1];
      }
    }
  }

  __device__ __forceinline__ float Sum() const {
    float total = Materialize(0.0f);
    if (n - 1 >= kMaxParts) {
      for (std::uint32_t i = 0; i < n; ++i) {
        total += parts[i];
      }
      return total;
    }
#pragma unroll
    for (std::uint32_t i = 0; i < kMaxParts; ++i) {
      if (i < n) {
        total = Materialize(total + v[i]);
      }
    }
    return total;
  }
};

// A decode batch's mixer in one launch (HcMixQ8Fused). Its five kernels,
// HcCombineKernel with Q8_1 rows, qfn_q8_hc_down_kernel, SiluScaleQ8Kernel,
// mul_mat_vec_q8 and HcMixEpilogueKernel<4>, each cost a replayed graph
// ~1.9 us of idle gap. Here every phase is a list of items the running
// blocks take from a counter, starting a phase once the previous one's
// done count is complete. Only a running block ever holds an item, so the
// launch neither needs co-resident blocks nor can deadlock behind other
// work, and the last block to exit zeroes every counter for the next
// launch or graph replay. Each item repeats its kernel's lane mapping,
// rounded products, FMA operands and reduction order.
constexpr std::uint32_t kFusedHidden = 2560;
constexpr std::uint32_t kFusedStreams = 4;
constexpr std::uint32_t kFusedRank = 320;
constexpr std::uint32_t kFusedDim = kFusedStreams * kFusedHidden;
constexpr std::uint32_t kFusedRankBlocks = kFusedRank / 32;
constexpr std::uint32_t kFusedDimBlocks = kFusedDim / 32;
constexpr std::uint32_t kFusedWaves = kThreads / 32;
/// Down tiles of one row per wave, and mix units of one 32-element block of
/// all four streams (an epilogue wave of one inject part).
constexpr std::uint32_t kFusedDownTiles = kFusedRank / kFusedWaves;
constexpr std::uint32_t kFusedUnits = kFusedHidden / 32;
constexpr std::uint32_t kFusedParts = kFusedHidden / kThreads;
constexpr std::uint32_t kFusedMaxTokens = 8;

struct HcFusedState {
  unsigned taken[3];  ///< items taken: combine rows, down tiles, mix units
  unsigned done[2];   ///< combine rows and down tiles finished
  unsigned exited;    ///< blocks finished
  unsigned parts[kFusedParts];  ///< mix units finished per inject part
  float down[kFusedMaxTokens * kFusedRank];  ///< down projection outputs
  /// Epilogue wave sums [t][o][unit], totalled per part of eight units.
  float dots[kFusedMaxTokens * kFusedStreams * kFusedUnits];
};

/// The next item of a phase, for the whole block.
__device__ __forceinline__ unsigned FusedTake(unsigned* counter,
                                              unsigned* item) {
  __syncthreads();  // readers of the previous item
  if (threadIdx.x == 0) {
    *item = atomicAdd(counter, 1u);
  }
  __syncthreads();
  return *item;
}

/// Publishes the block's writes, then counts its item done.
__device__ __forceinline__ void FusedDone(unsigned* counter) {
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    __hip_atomic_fetch_add(counter, 1u, __ATOMIC_RELEASE,
                           __HIP_MEMORY_SCOPE_AGENT);
  }
}

/// Waits for `count` done items, then reads their writes from L2.
__device__ __forceinline__ void FusedWait(unsigned* counter, unsigned count) {
  if (threadIdx.x == 0) {
    while (__hip_atomic_load(counter, __ATOMIC_ACQUIRE,
                             __HIP_MEMORY_SCOPE_AGENT) < count) {
      __builtin_amdgcn_s_sleep(1);
    }
  }
  __syncthreads();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
}

/// Zeroes a counter no other block of this launch uses any more.
__device__ __forceinline__ void FusedClear(unsigned* counter) {
  __hip_atomic_store(counter, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

/// mmq's scatter_reduce_sum (the warp_reduce_sum<32> pairs and operands;
/// lane l finishes sum l >> (5 - levels)).
template<int kOffset, int kCount>
__device__ __forceinline__ void FusedScatterLevel(float* s, int lane) {
  const bool upper = (lane & kOffset) != 0;
#pragma unroll
  for (int i = 0; i < kCount / 2; ++i) {
    const float keep = upper ? s[kCount / 2 + i] : s[i];
    const float send = upper ? s[i] : s[kCount / 2 + i];
    s[i] = keep + XorLane(send, kOffset);
  }
}

constexpr int FusedScatterLevels(int n) {
  return n <= 1 ? 0 : n <= 2 ? 1 : n <= 4 ? 2 : 3;
}

template<int kN>
__device__ __forceinline__ float FusedScatterSum(const float (&v)[kN],
                                                 int lane) {
  constexpr int kLevels = FusedScatterLevels(kN);
  float s[1 << kLevels];
#pragma unroll
  for (int j = 0; j < (1 << kLevels); ++j) {
    s[j] = j < kN ? v[j] : 0.0f;
  }
  if constexpr (kLevels == 3) {
    FusedScatterLevel<16, 8>(s, lane);
    FusedScatterLevel<8, 4>(s, lane);
    FusedScatterLevel<4, 2>(s, lane);
  } else if constexpr (kLevels == 2) {
    FusedScatterLevel<16, 4>(s, lane);
    FusedScatterLevel<8, 2>(s, lane);
    s[0] += XorLane(s[0], 4);
  } else {
    FusedScatterLevel<16, 2>(s, lane);
    s[0] += XorLane(s[0], 8);
    s[0] += XorLane(s[0], 4);
  }
  s[0] += XorLane(s[0], 2);
  s[0] += XorLane(s[0], 1);
  return s[0];
}

/// Two consecutive ints of a Q8 block's codes (get_int_b2/b4).
__device__ __forceinline__ void FusedCodes(const std::int8_t* qs, int i,
                                           int (&v)[2]) {
  __builtin_memcpy(v, qs + 4 * i, sizeof(v));
}

template<int kTokens, std::uint32_t kGeomHidden, std::uint32_t kGeomRank>
__launch_bounds__(kThreads) __global__
    void HcMixQ8FusedKernel(HcFusedMix a, HcFusedState* st) {
  // This launch's geometry (Flash-Next 2560 x rank 320, Qwen4-35B-A3B 2048 x
  // rank 256), shadowing the namespace maxima HcFusedState is sized for.
  constexpr std::uint32_t kFusedHidden = kGeomHidden;
  constexpr std::uint32_t kFusedRank = kGeomRank;
  constexpr std::uint32_t kFusedDim = kFusedStreams * kFusedHidden;
  constexpr std::uint32_t kFusedRankBlocks = kFusedRank / 32;
  constexpr std::uint32_t kFusedDimBlocks = kFusedDim / 32;
  constexpr std::uint32_t kFusedDownTiles = kFusedRank / kFusedWaves;
  constexpr std::uint32_t kFusedUnits = kFusedHidden / 32;
  constexpr std::uint32_t kFusedParts = kFusedHidden / kThreads;
  static_assert(
      kFusedRankBlocks >= 8 && kFusedRankBlocks <= 16 &&
          kFusedDimBlocks % 32 == 0 &&
          kFusedParts <= ::gufo::models::qwen38_flash_next::rocm::kFusedParts,
      "geometry fits the fused state and lane mapping");
  __shared__ float shared[32];
  __shared__ unsigned item;
  __shared__ unsigned last;
  __shared__ Q8_1Block lo_s[kTokens * kFusedRankBlocks];
  __shared__ float gate_s[kTokens][kFusedStreams][32];
  const auto* down = static_cast<const Q8_0Block*>(a.down);
  const auto* up = static_cast<const Q8_0Block*>(a.up);
  const int lane = static_cast<int>(threadIdx.x % 32);
  const unsigned wave = threadIdx.x / 32;
  constexpr unsigned kRows = kTokens * kFusedStreams;

  // HcCombineKernel, grid (t, s), for rows of up to kHeld * kThreads.
  for (unsigned u; (u = FusedTake(&st->taken[0], &item)) < kRows;) {
    const std::uint32_t hidden = a.hidden;
    const std::uint32_t streams = a.streams;
    const std::uint32_t t = u / kFusedStreams;
    const std::uint32_t s = u % kFusedStreams;
    const float* parts =
        a.inject + (static_cast<std::size_t>(t) * streams + s) * a.inject_parts;
    const std::size_t base =
        (static_cast<std::size_t>(t) * streams + s) * hidden;
    float* dst = a.res + base;
    const float* src = a.block_out + static_cast<std::size_t>(t) * hidden;
    const float* g = a.gamma + static_cast<std::size_t>(s) * hidden;
    constexpr std::uint32_t kHeld = 10;
    const InjectParts inject_sum(parts, a.inject_parts);
    float r[kHeld];
    float b[kHeld];
    float gv[kHeld];
#pragma unroll
    for (std::uint32_t c = 0; c < kHeld; ++c) {
      const std::uint32_t i = threadIdx.x + c * blockDim.x;
      const std::uint32_t k = i < hidden ? i : hidden - 1;
      r[c] = dst[k];
      b[c] = src[k];
      gv[c] = g[k];
    }
    const float w =
        2.0f * SigmoidF(inject_sum.Sum() / static_cast<float>(streams));
    float ss = 0.0f;
#pragma unroll
    for (std::uint32_t c = 0; c < kHeld; ++c) {
      const std::uint32_t i = threadIdx.x + c * blockDim.x;
      if (i < hidden) {
        r[c] = r[c] + b[c] * w;
        dst[i] = r[c];
        ss = Materialize(ss + r[c] * r[c]);
      }
    }
    // Keep the residual RMS reduction in source order across HIP compilers.
    ss = BlockSum<true>(ss, shared);
    const float scale = rsqrtf(ss / static_cast<float>(hidden) + a.eps);
#pragma unroll
    for (std::uint32_t c = 0; c < kHeld; ++c) {
      const std::uint32_t i = threadIdx.x + c * blockDim.x;
      if (i < hidden) {
        const float v = r[c] * scale * gv[c];
        a.xn[base + i] = v;
        QuantizeQ8_1Lane(v, a.xn_q8, base + i);
      }
    }
    FusedDone(&st->done[0]);
  }

  // qfn_q8_hc_down_kernel<kTokens>: one row per wave, two iterations of
  // loads ahead, the MMVQ products and FMA chain.
  for (unsigned tile;
       (tile = FusedTake(&st->taken[1], &item)) < kFusedDownTiles;) {
    FusedWait(&st->done[0], kRows);
    constexpr int kPrefetch = 2;
    const unsigned row = tile * kFusedWaves + wave;
    const auto* input = static_cast<const Q8_1Block*>(a.xn_q8);
    const int part = (lane & 3) * 2;
    float sum[kTokens] = {};
    for (int first = lane / 4; first < static_cast<int>(kFusedDimBlocks);
         first += 8 * kPrefetch) {
      int v[kPrefetch][2], u[kPrefetch][kTokens][2];
      __half dw[kPrefetch], dx[kPrefetch][kTokens];
#pragma unroll
      for (int j = 0; j < kPrefetch; ++j) {
        const int kb = first + 8 * j;
        const Q8_0Block& wb = down[row * kFusedDimBlocks + kb];
        dw[j] = wb.d;
        FusedCodes(wb.qs, part, v[j]);
#pragma unroll
        for (int t = 0; t < kTokens; ++t) {
          const Q8_1Block& x = input[t * kFusedDimBlocks + kb];
          dx[j][t] = __low2half(x.ds);
          FusedCodes(x.qs, part, u[j][t]);
        }
      }
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int j = 0; j < kPrefetch; ++j) {
#pragma unroll
        for (int t = 0; t < kTokens; ++t) {
          int dot = __builtin_amdgcn_sudot4(true, v[j][0], true, u[j][t][0], 0,
                                            false);
          dot = __builtin_amdgcn_sudot4(true, v[j][1], true, u[j][t][1], dot,
                                        false);
          if constexpr (kTokens == 1) {
            const float scale =
                __fmul_rn(__half2float(dw[j]), __half2float(dx[j][t]));
            const float product = __fmul_rn(scale, static_cast<float>(dot));
            sum[t] = __fadd_rn(sum[t], product);
          } else {
            const float product =
                __fmul_rn(__half2float(dw[j]), static_cast<float>(dot));
            sum[t] = __fmaf_rn(__half2float(dx[j][t]), product, sum[t]);
          }
        }
      }
    }
#pragma unroll
    for (int t = 0; t < kTokens; ++t) {
      sum[t] = WaveSum(sum[t]);
      if (lane == 0) {
        st->down[t * kFusedRank + row] = sum[t];
      }
    }
    FusedDone(&st->done[1]);
  }

  // SiluScaleQ8Kernel into LDS (and, for the first unit, the F32 and Q8_1
  // rows), then mul_mat_vec_q8 over the unit's 4 x 32 up rows and the
  // unit's HcMixEpilogueKernel<4> wave. Once the combine is done, a unit
  // loads its first weights, inject weights and norm while the down tiles
  // run (not before: the combine's few reads would queue behind them).
  constexpr int kAhead = kTokens <= 4 ? 16 : 8;
  bool lo_ready = false;
  for (unsigned unit; (unit = FusedTake(&st->taken[2], &item)) < kFusedUnits;) {
    // Four lanes per Q8 block; past eight blocks (rank 320: two more) the
    // first lanes also take the row's remaining blocks.
    const int kb0 = lane / 4;
    const int kqs = (lane % 4) * 2;
    const bool second = lane < static_cast<int>(kFusedRankBlocks - 8) * 4;
    const int kb1 = second ? kb0 + 8 : kb0;
    const unsigned s = wave / 2;
    const unsigned e0 = (wave % 2) * 16;
    const Q8_0Block* rows =
        up +
        (std::size_t{s} * kFusedHidden + unit * 32 + e0) * kFusedRankBlocks;
    int v0[kAhead][2], v1[kAhead][2];
    __half w0[kAhead], w1[kAhead];
    const auto load = [&](int r0) {
#pragma unroll
      for (int r = 0; r < kAhead; ++r) {
        const Q8_0Block* wr = rows + (r0 + r) * kFusedRankBlocks;
        FusedCodes(wr[kb0].qs, kqs, v0[r]);
        FusedCodes(wr[kb1].qs, kqs, v1[r]);
        w0[r] = wr[kb0].d;
        w1[r] = wr[kb1].d;
      }
    };
    FusedWait(&st->done[0], kRows);
    load(0);
    // The epilogue's operands: wave t's norm and inject weights.
    const std::uint32_t hidden = a.hidden;
    const std::uint32_t i = unit * 32 + lane;
    float v[kFusedStreams];
    float wv[kFusedStreams][kFusedStreams];
    if (wave < kTokens) {
      const float* x = a.xn + static_cast<std::size_t>(wave) * kFusedDim;
#pragma unroll
      for (std::uint32_t q = 0; q < kFusedStreams; ++q) {
        v[q] = x[static_cast<std::size_t>(q) * hidden + i];
      }
#pragma unroll
      for (std::uint32_t o = 0; o < kFusedStreams; ++o) {
#pragma unroll
        for (std::uint32_t q = 0; q < kFusedStreams; ++q) {
          wv[o][q] = a.inject_w != nullptr
                         ? a.inject_w[o * kFusedDim +
                                      static_cast<std::size_t>(q) * hidden + i]
                         : 0.0f;
        }
      }
    }
    if (!lo_ready) {
      FusedWait(&st->done[1], kFusedDownTiles);
      // Whole 32-lane groups, which stay within a 320-wide row.
      for (std::uint32_t k = threadIdx.x; k < kTokens * kFusedRank;
           k += kThreads) {
        const float lo = SiluF(st->down[k] * a.scale);
        QuantizeQ8_1Lane(lo, lo_s, k);
        if (unit == 0) {
          a.lo[k] = lo;
          QuantizeQ8_1Lane(lo, a.lo_q8,
                           (k / kFusedRank) * a.lo_q8_cols + k % kFusedRank);
        }
      }
      __syncthreads();
      lo_ready = true;
    }
    int u0[kTokens][2], u1[kTokens][2];
    float d10[kTokens], d11[kTokens];
#pragma unroll
    for (int t = 0; t < kTokens; ++t) {
      const Q8_1Block& x0 = lo_s[t * kFusedRankBlocks + kb0];
      const Q8_1Block& x1 = lo_s[t * kFusedRankBlocks + kb1];
      FusedCodes(x0.qs, kqs, u0[t]);
      FusedCodes(x1.qs, kqs, u1[t]);
      d10[t] = __low2float(x0.ds);
      d11[t] = __low2float(x1.ds);
    }
    const float zero = Materialize(0.0f);
#pragma unroll
    for (int r0 = 0; r0 < 16; r0 += kAhead) {
      if (r0 != 0) {
        load(r0);
      }
#pragma unroll
      for (int r = 0; r < kAhead; ++r) {
        float sum[kTokens];
#pragma unroll
        for (int t = 0; t < kTokens; ++t) {
          int dot =
              __builtin_amdgcn_sudot4(true, v0[r][0], true, u0[t][0], 0, false);
          dot = __builtin_amdgcn_sudot4(true, v0[r][1], true, u0[t][1], dot,
                                        false);
          sum[t] =
              __fmaf_rn(__fmul_rn(__half2float(w0[r]), static_cast<float>(dot)),
                        d10[t], zero);
          if (second) {
            dot = __builtin_amdgcn_sudot4(true, v1[r][0], true, u1[t][0], 0,
                                          false);
            dot = __builtin_amdgcn_sudot4(true, v1[r][1], true, u1[t][1], dot,
                                          false);
            sum[t] = __fmaf_rn(
                __fmul_rn(__half2float(w1[r]), static_cast<float>(dot)), d11[t],
                sum[t]);
          }
        }
        if constexpr (kTokens == 1) {
          const float value = WaveSum(sum[0]);
          if (lane == 0) {
            gate_s[0][s][e0 + r0 + r] = value;
          }
        } else {
          constexpr int kShift = 5 - FusedScatterLevels(kTokens);
          const float value = FusedScatterSum(sum, lane);
          const int t = lane >> kShift;
          if ((lane & ((1 << kShift) - 1)) == 0 && t < kTokens) {
            gate_s[t][s][e0 + r0 + r] = value;
          }
        }
      }
    }
    __syncthreads();
    if (wave < kTokens) {
      const std::uint32_t t = wave;
      float gv[kFusedStreams];
#pragma unroll
      for (std::uint32_t q = 0; q < kFusedStreams; ++q) {
        gv[q] = gate_s[t][q][lane];
      }
      float acc = 0.0f;
#pragma unroll
      for (std::uint32_t q = 0; q < kFusedStreams; ++q) {
        acc = Materialize(acc + v[q] * SigmoidF(gv[q]));
      }
      const float out = acc / static_cast<float>(kFusedStreams);
      a.mixed[static_cast<std::size_t>(t) * hidden + i] = out;
      if (a.mixed_q8 != nullptr) {
        QuantizeQ8_1Lane(out, a.mixed_q8,
                         static_cast<std::size_t>(t) * hidden + i);
      }
      if (a.inject_w != nullptr) {
#pragma unroll
        for (std::uint32_t o = 0; o < kFusedStreams; ++o) {
          float dot = 0.0f;
#pragma unroll
          for (std::uint32_t q = 0; q < kFusedStreams; ++q) {
            dot = Materialize(dot + wv[o][q] * v[q]);
          }
          dot = WaveSum(dot);
          if (lane == 0) {
            st->dots[(t * kFusedStreams + o) * kFusedUnits + unit] = dot;
          }
        }
      }
    }
    if (a.inject_w == nullptr) {
      continue;
    }
    // The part's last unit totals its eight waves in order, as the
    // epilogue block's thread per logit does.
    const unsigned p = unit / kFusedWaves;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
      last =
          __hip_atomic_fetch_add(&st->parts[p], 1u, __ATOMIC_ACQ_REL,
                                 __HIP_MEMORY_SCOPE_AGENT) == kFusedWaves - 1;
    }
    __syncthreads();
    if (last) {
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
      if (threadIdx.x < kRows) {
        const float* dots =
            st->dots + threadIdx.x * kFusedUnits + p * kFusedWaves;
        float total = Materialize(0.0f);
        for (std::uint32_t q = 0; q < kFusedWaves; ++q) {
          total = Materialize(total + dots[q]);
        }
        a.inject_out[threadIdx.x * kFusedParts + p] = total;
      }
      if (threadIdx.x == 0) {
        FusedClear(&st->parts[p]);
      }
    }
  }

  __syncthreads();
  if (threadIdx.x == 0 &&
      __hip_atomic_fetch_add(&st->exited, 1u, __ATOMIC_ACQ_REL,
                             __HIP_MEMORY_SCOPE_AGENT) == gridDim.x - 1) {
    for (unsigned& counter : st->taken) {
      FusedClear(&counter);
    }
    for (unsigned& counter : st->done) {
      FusedClear(&counter);
    }
    FusedClear(&st->exited);
  }
}
}  // namespace

void RequantQ8_0ToQ4_1(const void* src, void* dst, std::size_t blocks,
                       hipStream_t stream) {
  if (blocks == 0) {
    return;
  }
  hipLaunchKernelGGL(
      RequantQ8ToQ4_1Kernel, dim3(Blocks(blocks)), dim3(kThreads), 0, stream,
      static_cast<const Q8_0Block*>(src), static_cast<Q4_1Block*>(dst), blocks);
}

// Q2_K decode-copy target (ggml-common.h block_q2_K layout: 84 bytes).
struct Q2_KBlock {
  std::uint8_t scales[16];  // per 16-elt group: ls | (m << 4)
  std::uint8_t qs[64];
  __half2 dm;  // x = dm.x * (ls*q) - dm.y * m, q in 0..3
};
static_assert(sizeof(Q2_KBlock) == 84, "block_q2_K must be 84 bytes");

// Refits 8 consecutive Q8_0 blocks as one Q2_K super-block: per 16-elt
// group a 4-bit scale/min pair under shared d/dmin halves. The qs packing
// matches the GPU vec-dot lane mapping (byte 32*(e/128)+(e%32), bits
// 2*((e/32)%4)), not element order.
__global__ void RequantQ8ToQ2_KKernel(const Q8_0Block* __restrict__ src,
                                      Q2_KBlock* __restrict__ dst,
                                      std::size_t blocks) {
  const std::size_t b = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (b >= blocks) {
    return;
  }
  const Q8_0Block* in = src + 8 * b;
  float x[256];
  for (int j = 0; j < 256; ++j) {
    x[j] =
        __half2float(in[j / 32].d) * static_cast<float>(in[j / 32].qs[j % 32]);
  }
  float amax[16];
  float amin[16];
  float a_max = 0.0F;
  float b_min = 0.0F;
  for (int g = 0; g < 16; ++g) {
    float lo = INFINITY;
    float hi = -INFINITY;
    for (int j = 0; j < 16; ++j) {
      lo = fminf(lo, x[16 * g + j]);
      hi = fmaxf(hi, x[16 * g + j]);
    }
    const float a = (hi - lo) / 3.0F;  // value = a*q + lo, q in 0..3
    amax[g] = a;
    amin[g] = lo;
    a_max = fmaxf(a_max, a);
    b_min = fminf(b_min, lo);
  }
  const float d = a_max / 15.0F;
  const float dmin = -b_min / 15.0F;
  Q2_KBlock out = {};
  for (int g = 0; g < 16; ++g) {
    const int m = dmin > 0.0F
                      ? std::min(15, std::max(0, int(-amin[g] / dmin + 0.5F)))
                      : 0;
    const float base = -dmin * m;
    int l = d > 0.0F ? std::min(15, std::max(0, int(amax[g] / d + 0.5F))) : 0;
    // Least-squares refit of the group scale (as llama.cpp make_q2_k_quants):
    // rounding the max is biased high, which pushes every value off its
    // nearest code and is what makes greedy decode loop. Two refits recover
    // most of the lost precision at load time only.
    float step = d * l;
    for (int it = 0; it < 2; ++it) {
      if (step <= 0.0F) {
        break;
      }
      float sxy = 0.0F;
      float sxx = 0.0F;
      for (int j = 0; j < 16; ++j) {
        const float v = x[16 * g + j] - base;
        const int q = std::min(3, std::max(0, int(v / step + 0.5F)));
        sxy += q * v;
        sxx += static_cast<float>(q) * q;
      }
      const int l_new =
          sxx > 0.0F ? std::min(15, std::max(1, int(sxy / (sxx * d) + 0.5F)))
                     : l;
      if (l_new == l) {
        break;
      }
      l = l_new;
      step = d * l;
    }
    for (int j = 0; j < 16; ++j) {
      const int e = 16 * g + j;
      int q = step > 0.0F ? int((x[e] - base) / step + 0.5F) : 0;
      q = std::min(3, std::max(0, q));
      out.qs[32 * (e / 128) + (e % 32)] |=
          static_cast<std::uint8_t>(q << (2 * ((e / 32) % 4)));
    }
    out.scales[g] = static_cast<std::uint8_t>(l | (m << 4));
  }
  out.dm = __floats2half2_rn(d, dmin);
  dst[b] = out;
}

void RequantQ8_0ToQ2_K(const void* src, void* dst, std::size_t blocks,
                       hipStream_t stream) {
  if (blocks == 0) {
    return;
  }
  hipLaunchKernelGGL(
      RequantQ8ToQ2_KKernel, dim3(Blocks(blocks)), dim3(kThreads), 0, stream,
      static_cast<const Q8_0Block*>(src), static_cast<Q2_KBlock*>(dst), blocks);
}

namespace {

__global__ __launch_bounds__(256) void PrefetchRangesKernel(
    PrefetchRanges ranges, unsigned* sink) {
  unsigned acc = 0;
  for (int r = 0; r < ranges.count; ++r) {
    const auto* p = static_cast<const uint4*>(ranges.data[r]);
    const std::size_t n = ranges.bytes[r] / sizeof(uint4);
    for (std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
         i < n; i += std::size_t{gridDim.x} * blockDim.x) {
      const uint4 v = p[i];
      acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
  }
  // Keeps the loads; never true in practice, and sink is null.
  if (acc == 0x9e3779b9u && sink != nullptr)
    *sink = acc;
}

}  // namespace

void PrefetchRangesKernelLaunch(const PrefetchRanges& ranges,
                                std::uint32_t blocks, hipStream_t stream) {
  if (ranges.count == 0 || blocks == 0)
    return;
  hipLaunchKernelGGL(PrefetchRangesKernel, dim3(blocks), dim3(256), 0, stream,
                     ranges, nullptr);
}

void EmbedTokens(const void* table, WeightType type, const std::int32_t* tokens,
                 float* res, std::uint32_t n_tokens, std::uint32_t hidden,
                 std::uint32_t streams, hipStream_t stream) {
  hipLaunchKernelGGL(EmbedKernel, dim3(n_tokens), dim3(kThreads), 0, stream,
                     table, type, tokens, res, hidden, streams);
}

void RmsNormRows(const float* x, const float* gamma, float* out,
                 std::uint32_t n_rows, std::uint32_t dim, std::uint32_t groups,
                 float eps, hipStream_t stream) {
  // Every (row, group) pair is one block; the kernel recovers the group
  // from the block index to pick its gamma slice.
  const std::uint32_t group_dim = dim / groups;
  hipLaunchKernelGGL(RmsNormKernel, dim3(n_rows * groups), dim3(kThreads), 0,
                     stream, x, gamma, out, group_dim, groups, eps);
}

std::uint32_t HcInjectParts(std::uint32_t hidden) {
  return Blocks(hidden);
}

std::uint32_t HcInjectPartsVec4(std::uint32_t hidden) {
  return Blocks((hidden + 3) / 4);
}

void HcMixEpilogue(const float* xn, const float* gate, const float* inject_w,
                   float* mixed, float* inject, std::uint32_t n_tokens,
                   std::uint32_t hidden, std::uint32_t streams,
                   hipStream_t stream, void* mixed_q8) {
  if (hidden % 32 != 0) {
    mixed_q8 = nullptr;
  }
  if (streams == 4) {
    hipLaunchKernelGGL(HcMixEpilogueKernel<4>, dim3(Blocks(hidden), n_tokens),
                       dim3(kThreads), 0, stream, xn, gate, inject_w, mixed,
                       inject, hidden, streams, mixed_q8);
    return;
  }
  hipLaunchKernelGGL(HcMixEpilogueKernel<0>, dim3(Blocks(hidden), n_tokens),
                     dim3(kThreads), 0, stream, xn, gate, inject_w, mixed,
                     inject, hidden, streams, mixed_q8);
}

void HcMixEpilogueVec4(const float* xn, const float* gate,
                       const float* inject_w, float* mixed, float* inject,
                       std::uint32_t n_tokens, std::uint32_t hidden,
                       std::uint32_t streams, hipStream_t stream) {
  if (streams != 4 || hidden % 4 != 0) {
    HcMixEpilogue(xn, gate, inject_w, mixed, inject, n_tokens, hidden, streams,
                  stream);
    return;
  }
  hipLaunchKernelGGL(HcMixEpilogueVec4Kernel<float>,
                     dim3(HcInjectPartsVec4(hidden), n_tokens), dim3(kThreads),
                     0, stream, xn, gate, inject_w, mixed, inject, hidden);
}

void HcMixEpilogueVec4F16(const __half* xn, const float* gate,
                          const float* inject_w, float* mixed,
                          __half* mixed_half, void* mixed_q8, float* inject,
                          std::uint32_t n_tokens, std::uint32_t hidden,
                          hipStream_t stream, std::size_t xn_pad) {
  if (hidden % 32 == 0) {
    hipLaunchKernelGGL((HcMixEpilogueF16Kernel<>),
                       dim3(HcInjectPartsVec4(hidden), n_tokens),
                       dim3(kThreads), 0, stream, xn, gate, inject_w, mixed,
                       mixed_half, mixed_q8, inject, hidden, xn_pad);
    return;
  }
  hipLaunchKernelGGL(HcMixEpilogueVec4Kernel<__half>,
                     dim3(HcInjectPartsVec4(hidden), n_tokens), dim3(kThreads),
                     0, stream, xn, gate, inject_w, mixed, inject, hidden,
                     xn_pad);
  if (mixed_half != nullptr) {
    NarrowActivations(mixed, mixed_half, false,
                      static_cast<std::size_t>(n_tokens) * hidden, stream);
  }
  if (mixed_q8 != nullptr) {
    QuantizeQ8Tiled(mixed, mixed_q8, n_tokens, hidden, stream);
  }
}

void HcCombine(float* res, const float* block_out, const float* inject,
               std::uint32_t inject_parts, const float* gamma, float* xn,
               std::uint32_t n_tokens, std::uint32_t hidden,
               std::uint32_t streams, float eps, hipStream_t stream,
               bool decode) {
  // One block per token wants a batch: a decode step keeps the
  // one-block-per-stream kernel's parallelism.
  if (!decode && n_tokens >= 16 && streams == 4 && hidden % 128 == 0 &&
      hidden <= 2560) {
    hipLaunchKernelGGL(HcCombineVec4Kernel<float>, dim3(n_tokens),
                       dim3(kThreads), 0, stream, res, block_out, inject,
                       inject_parts, gamma, xn, nullptr, hidden, eps, nullptr,
                       nullptr, nullptr, ~0U);
    return;
  }
  hipLaunchKernelGGL(HcCombineKernel<float>, dim3(n_tokens, streams),
                     dim3(kThreads), 0, stream, res, block_out, inject,
                     inject_parts, gamma, xn, nullptr, hidden, streams, eps,
                     nullptr);
}

bool HcCombineQ8_1(float* res, const float* block_out, const float* inject,
                   std::uint32_t inject_parts, const float* gamma, float* xn,
                   void* xn_q8, std::uint32_t n_tokens, std::uint32_t hidden,
                   std::uint32_t streams, float eps, hipStream_t stream) {
  if (gamma == nullptr || hidden % 32 != 0) {
    return false;
  }
  hipLaunchKernelGGL(HcCombineKernel<float>, dim3(n_tokens, streams),
                     dim3(kThreads), 0, stream, res, block_out, inject,
                     inject_parts, gamma, xn, nullptr, hidden, streams, eps,
                     xn_q8);
  return true;
}

std::size_t HcMixQ8FusedStateBytes() {
  return sizeof(HcFusedState);
}

template<int kTokens, std::uint32_t kHidden, std::uint32_t kRank>
static void LaunchHcMixQ8Fused(const HcFusedMix& mix, HcFusedState* state,
                               std::uint32_t n_tokens, hipStream_t stream) {
  if (n_tokens == kTokens) {
    // A block per down tile and mix unit, so every unit can load its
    // weights early; the first blocks take the combine rows before units.
    hipLaunchKernelGGL((HcMixQ8FusedKernel<kTokens, kHidden, kRank>),
                       dim3(kRank / kFusedWaves + kHidden / 32), dim3(kThreads),
                       0, stream, mix, state);
  } else if constexpr (kTokens < static_cast<int>(kFusedMaxTokens)) {
    LaunchHcMixQ8Fused<kTokens + 1, kHidden, kRank>(mix, state, n_tokens,
                                                    stream);
  }
}

bool HcMixQ8Fused(void* state, const HcFusedMix& mix, std::uint32_t n_tokens,
                  hipStream_t stream) {
  const bool flash_next = mix.hidden == 2560 && mix.rank == 320;
  const bool qwen4 = mix.hidden == 2048 && mix.rank == 256;
  if (state == nullptr || n_tokens == 0 || n_tokens > kFusedMaxTokens ||
      !(flash_next || qwen4) || mix.streams != kFusedStreams ||
      mix.gamma == nullptr || mix.lo_q8_cols < mix.rank ||
      mix.lo_q8_cols % 32 != 0 ||
      (mix.inject_w != nullptr && mix.inject_out == nullptr)) {
    return false;
  }
  if (flash_next) {
    LaunchHcMixQ8Fused<1, 2560, 320>(mix, static_cast<HcFusedState*>(state),
                                     n_tokens, stream);
  } else {
    LaunchHcMixQ8Fused<1, 2048, 256>(mix, static_cast<HcFusedState*>(state),
                                     n_tokens, stream);
  }
  return true;
}

bool HcCombineMoeF16(float* res, const __half* expert_out, const float* weights,
                     const float* shared_out, const float* gate,
                     std::uint32_t gate_stride, std::uint32_t used,
                     const float* inject, std::uint32_t inject_parts,
                     const float* gamma, __half* xn, void* xn_q8,
                     std::uint32_t n_tokens, std::uint32_t hidden,
                     std::uint32_t streams, float eps, hipStream_t stream,
                     const float* prior_out, const float* prior_w,
                     float* inject_out, const float* inject_w,
                     std::size_t xn_pad, std::size_t expert_stride) {
  if (streams != 4 || hidden % 128 != 0 || hidden > 3 * 4 * kThreads ||
      (gamma != nullptr && xn_q8 == nullptr) ||
      (inject_w != nullptr && (gamma == nullptr || prior_out == nullptr))) {
    return false;
  }
  constexpr std::uint32_t kHalves = 2;
  const auto launch = [&]<std::uint32_t kMaxChunks>() {
    const auto combine =
        inject_w != nullptr
            ? HcCombineMoeF16Kernel<true, true, true, kMaxChunks, kHalves>
        : prior_out != nullptr
            ? (gamma ? HcCombineMoeF16Kernel<true, true, false, kMaxChunks,
                                             kHalves>
                     : HcCombineMoeF16Kernel<false, true, false, kMaxChunks,
                                             kHalves>)
            : (gamma ? HcCombineMoeF16Kernel<true, false, false, kMaxChunks,
                                             kHalves>
                     : HcCombineMoeF16Kernel<false, false, false, kMaxChunks,
                                             kHalves>);
    hipLaunchKernelGGL(combine, dim3((n_tokens + kHalves - 1) / kHalves),
                       dim3(kThreads * kHalves), 0, stream, res, expert_out,
                       weights, shared_out, gate, gate_stride, used, inject,
                       inject_parts, gamma, xn, xn_q8, hidden, eps, prior_out,
                       prior_w, inject_w, inject_out, n_tokens, xn_pad,
                       expert_stride);
  };
  if (hidden <= 2 * 4 * kThreads) {
    launch.template operator()<2>();
  } else {
    launch.template operator()<3>();
  }
  return true;
}

/// res[t][s][i] += block_out[t][i] * w[t][s], the update a deferring
/// HcCombineVec4Kernel left out, in the same expression.
__global__ void HcApplyDeferredKernel(float* res, const float* block_out,
                                      const float* w, std::uint32_t hidden) {
  constexpr std::uint32_t kStreams = 4;
  const std::uint32_t t = blockIdx.x;
  const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;
  float* dst = res + static_cast<std::size_t>(t) * hc_dim;
  const float* src = block_out + static_cast<std::size_t>(t) * hidden;
  for (std::uint32_t e = threadIdx.x * 4; e < hc_dim; e += kThreads * 4) {
    const std::uint32_t s = e / hidden;
    const std::uint32_t i = e - (s * hidden);
    const float ws = w[static_cast<std::size_t>(t) * kStreams + s];
    const float4 r = *reinterpret_cast<const float4*>(dst + e);
    const float4 b = *reinterpret_cast<const float4*>(src + i);
    *reinterpret_cast<float4*>(dst + e) =
        float4{__fmaf_rn(b.x, ws, r.x), __fmaf_rn(b.y, ws, r.y),
               __fmaf_rn(b.z, ws, r.z), __fmaf_rn(b.w, ws, r.w)};
  }
}

void HcApplyDeferred(float* res, const float* block_out, const float* w,
                     std::uint32_t n_tokens, std::uint32_t hidden,
                     hipStream_t stream) {
  hipLaunchKernelGGL(HcApplyDeferredKernel, dim3(n_tokens), dim3(kThreads), 0,
                     stream, res, block_out, w, hidden);
}

bool HcCombineF16(float* res, const float* block_out, const float* inject,
                  std::uint32_t inject_parts, const float* gamma, __half* xn,
                  void* xn_q8, std::uint32_t n_tokens, std::uint32_t hidden,
                  std::uint32_t streams, float eps, hipStream_t stream,
                  float* defer_w, float* inject_out, const float* inject_w,
                  std::size_t xn_pad) {
  // F16 prefill keeps the same reduction even for a one-token tail.
  if (streams == 4 && hidden % 128 == 0 && hidden <= 2560) {
    // Inject-writing combines take token pairs (HcCombineVec4Kernel): the
    // parts share gamma and inject reads.
    constexpr std::uint32_t kPairs = 2;
    const auto launch = [&]<std::uint32_t kMaxChunks>() {
      if (inject_w != nullptr && defer_w != nullptr && gamma != nullptr) {
        // The inject partials may replace the logits this combine reads;
        // every thread reads them before its first barrier.
        hipLaunchKernelGGL(
            (HcCombineVec4Kernel<__half, true, true, kMaxChunks, kPairs>),
            dim3((n_tokens + kPairs - 1) / kPairs), dim3(kThreads * kPairs), 0,
            stream, res, block_out, inject, inject_parts, gamma, xn, xn_q8,
            hidden, eps, defer_w, inject_w, inject_out, n_tokens, xn_pad);
        return true;
      }
      const auto combine =
          defer_w != nullptr
              ? HcCombineVec4Kernel<__half, true, false, kMaxChunks>
              : HcCombineVec4Kernel<__half, false, false, kMaxChunks>;
      hipLaunchKernelGGL(combine, dim3(n_tokens), dim3(kThreads), 0, stream,
                         res, block_out, inject, inject_parts, gamma, xn, xn_q8,
                         hidden, eps, defer_w, nullptr, nullptr, ~0U, xn_pad);
      return defer_w != nullptr;
    };
    if (hidden <= 2 * 4 * kThreads) {
      return launch.template operator()<8>();
    }
    return launch.template operator()<10>();
  }
  hipLaunchKernelGGL(HcCombineKernel<__half>, dim3(n_tokens, streams),
                     dim3(kThreads), 0, stream, res, block_out, inject,
                     inject_parts, gamma, xn, xn_q8, hidden, streams, eps,
                     nullptr);
  return false;
}

void SiluScale(float* x, float scale, std::size_t count, hipStream_t stream) {
  hipLaunchKernelGGL(SiluScaleKernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, x, scale, count);
}

bool SiluScaleQ8_1(float* x, float scale, std::uint32_t rows, std::uint32_t k,
                   std::uint32_t k_padded, void* x_q8, hipStream_t stream) {
  if (k == 0 || k % 32 != 0 || k_padded < k || k_padded % 32 != 0) {
    return false;
  }
  const std::size_t count = static_cast<std::size_t>(rows) * k;
  hipLaunchKernelGGL(SiluScaleQ8Kernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, x, scale, count, k, k_padded, x_q8);
  return true;
}

void Swiglu(float* gate, const float* up, std::size_t count,
            hipStream_t stream) {
  hipLaunchKernelGGL(SwigluKernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, gate, up, count);
}

void SwigluHalf(const float* gate, const float* up, __half* out,
                std::size_t count, hipStream_t stream) {
  hipLaunchKernelGGL(SwigluHalfKernel, dim3(Blocks((count + 3) / 4)),
                     dim3(kThreads), 0, stream, gate, up, out, count);
}

bool SwigluQ8Tiled(const float* gate, const float* up, void* out_q8,
                   std::size_t n_rows, std::size_t k, hipStream_t stream) {
  if (k % 32 != 0) {
    return false;
  }
  const std::size_t chunks = n_rows * (k / 4);
  hipLaunchKernelGGL(SwigluQ8Kernel, dim3(Blocks(chunks)), dim3(kThreads), 0,
                     stream, gate, up, out_q8, n_rows, k);
  return true;
}

void SigmoidMul(float* x, const float* g, std::size_t count,
                hipStream_t stream) {
  hipLaunchKernelGGL(SigmoidMulKernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, x, g, count);
}

bool SigmoidMulQ8_1(float* x, const float* g, std::size_t count, void* x_q8,
                    hipStream_t stream) {
  if (count % 32 != 0) {
    return false;
  }
  hipLaunchKernelGGL(SigmoidMulQ8Kernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, x, g, count, x_q8);
  return true;
}

void NarrowActivations(const float* x, void* out, bool bf16, std::size_t count,
                       hipStream_t stream) {
  if (bf16) {
    hipLaunchKernelGGL(NarrowKernel<hip_bfloat16>, dim3(Blocks(count)),
                       dim3(kThreads), 0, stream, x,
                       static_cast<hip_bfloat16*>(out), count);
  } else {
    hipLaunchKernelGGL(NarrowKernel<__half>, dim3(Blocks(count)),
                       dim3(kThreads), 0, stream, x, static_cast<__half*>(out),
                       count);
  }
}

__global__ void ExpandQ8_0Kernel(const std::uint8_t* q8, float* out,
                                 std::size_t count) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < count) {
    const std::uint8_t* blk = q8 + (i / 32) * 34;
    const __half d = *reinterpret_cast<const __half*>(blk);
    const auto q = static_cast<const std::int8_t*>(
        static_cast<const void*>(blk + 2))[i % 32];
    out[i] = __half2float(d) * static_cast<float>(q);
  }
}

void ExpandQ8_0(const void* q8, float* out, std::size_t count,
                hipStream_t stream) {
  hipLaunchKernelGGL(ExpandQ8_0Kernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, static_cast<const std::uint8_t*>(q8), out, count);
}

std::size_t Q8TiledBytes(std::size_t batch, std::size_t k) {
  // The GEMM stages whole 128-token macro tiles, so the buffer is sized to
  // the batch rounded up to one (the padding tiles are never read as
  // results, only staged).
  constexpr std::size_t kMacroTokens = 128;
  const std::size_t padded =
      (batch + kMacroTokens - 1) / kMacroTokens * kMacroTokens;
  return (padded / kQ8ActTileTokens) * (k / 32) * kQ8ActTileBytes;
}

void QuantizeQ8Tiled(const float* x, void* out, std::size_t batch,
                     std::size_t k, hipStream_t stream) {
  const std::size_t blocks = batch * (k / 32);
  if (batch * k >= 4096) {
    const std::size_t per_block = kThreads / 8;
    hipLaunchKernelGGL(QuantizeQ8TiledVec4Kernel,
                       dim3((blocks + per_block - 1) / per_block),
                       dim3(kThreads), 0, stream, x, out, batch, k);
    return;
  }
  const std::size_t waves = kThreads / 32;
  hipLaunchKernelGGL(QuantizeQ8TiledKernel, dim3((blocks + waves - 1) / waves),
                     dim3(kThreads), 0, stream, x, out, batch, k);
}

/// Largest batch the mixer down's 32-row W8A8 tiles take.
constexpr std::size_t kW8A8NarrowMaxTokens = 1024;

bool HcDownF16Gemm(const void* w, const void* x_tiled, __half* out,
                   std::uint32_t n_tokens, std::uint32_t rank,
                   std::uint32_t hc_dim, hipStream_t stream) {
  // Flash-Next [320, 10240], Qwen4-35B-A3B [256, 8192]: whole 64-row tiles.
  if (n_tokens < 96 || w == nullptr || x_tiled == nullptr || out == nullptr ||
      rank == 0 || rank % 64 != 0 || hc_dim % 32 != 0)
    return false;
  if (n_tokens <= kW8A8NarrowMaxTokens) {
    // 32-row tiles read one activation tile per row block in L2 at prefill.
    hipLaunchKernelGGL(
        (W8A8BlockedWmmaGEMMKernel<32, 128, 8, 1, 8, true, true>),
        dim3(rank / 32, (n_tokens + 127) / 128), dim3(kThreads), 0, stream, w,
        x_tiled, out, n_tokens, rank, hc_dim);
  } else {
    hipLaunchKernelGGL((W8A8BlockedWmmaGEMMKernel<64, 128, 4, 2, 4, true>),
                       dim3((n_tokens + 127) / 128, rank / 64), dim3(kThreads),
                       0, stream, w, x_tiled, out, n_tokens, rank, hc_dim);
  }
  return true;
}

bool W8A8Gemm(const void* w, const void* x_tiled, float* out, std::size_t batch,
              std::size_t m, std::size_t k, hipStream_t stream) {
  if (m == 0 || k == 0 || batch == 0 || k % 32 != 0) {
    return false;
  }
  // Qwen's wave64 matrix kernel with four row groups improves the model's
  // large output projections while preserving every K32 accumulator update.
  if (batch >= 1024 && m == 2560 && k == 6144) {
    W8A8GemmWave64(w, x_tiled, out, batch, m, k, stream);
    return true;
  }
  // A 128-token macro tile is the throughput configuration; short chunks
  // would leave most of it idle and take the 64-token variant. A narrow
  // projection (the 320-row mixer down over K = 10240) gets 64-row tiles so
  // it still fills the device.
  constexpr int kBM = 128;
  if (m <= 512 && batch >= 96) {
    constexpr int kBN = 128;
    constexpr int kNarrowBM = 64;
    const dim3 grid(static_cast<unsigned int>((batch + kBN - 1) / kBN),
                    static_cast<unsigned int>((m + kNarrowBM - 1) / kNarrowBM));
    hipLaunchKernelGGL((W8A8BlockedWmmaGEMMKernel<kNarrowBM, kBN, 4, 2, 4>),
                       grid, dim3(kThreads), 0, stream, w, x_tiled, out, batch,
                       m, k);
  } else if (batch >= 96) {
    constexpr int kBN = 128;
    const dim3 grid(static_cast<unsigned int>((batch + kBN - 1) / kBN),
                    static_cast<unsigned int>((m + kBM - 1) / kBM));
    hipLaunchKernelGGL((W8A8BlockedWmmaGEMMKernel<kBM, kBN, 2, 4, 2>), grid,
                       dim3(kThreads), 0, stream, w, x_tiled, out, batch, m, k);
  } else {
    constexpr int kBN = 64;
    const dim3 grid(static_cast<unsigned int>((batch + kBN - 1) / kBN),
                    static_cast<unsigned int>((m + kBM - 1) / kBM));
    hipLaunchKernelGGL((W8A8BlockedWmmaGEMMKernel<kBM, kBN, 4, 4, 2>), grid,
                       dim3(kThreads), 0, stream, w, x_tiled, out, batch, m, k);
  }
  return true;
}

std::size_t RoutedCompactRows(std::size_t slots, std::size_t n_experts) {
  return slots + (n_experts * (kRoutedTileTokens - 1));
}

void RoutedCompact(const std::int32_t* ids, const std::uint32_t* counts,
                   std::int32_t* pad_bounds, std::int32_t* cursors,
                   std::int32_t* rows_token, std::int32_t* rows_slot,
                   std::uint32_t n_tokens, std::uint32_t k,
                   std::uint32_t n_experts, hipStream_t stream) {
  const std::size_t slots = static_cast<std::size_t>(n_tokens) * k;
  hipLaunchKernelGGL(RoutedPadBoundsKernel, dim3(1), dim3(1024), 0, stream,
                     counts, pad_bounds, cursors, rows_token, rows_slot,
                     n_experts);
  hipLaunchKernelGGL(RoutedScatterKernel, dim3(Blocks(slots)), dim3(kThreads),
                     0, stream, ids, pad_bounds, cursors, rows_token, rows_slot,
                     static_cast<std::uint32_t>(slots), k);
}

template<int BN>
bool LaunchRoutedF16(const void* w, WeightType type, const __half* x,
                     const std::int32_t* tiles, std::uint32_t n_tiles,
                     const std::int32_t* pad_bounds,
                     const std::int32_t* rows_in, const std::int32_t* rows_out,
                     const float* swiglu_gate, float* out, __half* out_half,
                     std::size_t m, std::size_t k, hipStream_t stream,
                     std::size_t out_stride) {
  constexpr int kBM = 128;
  constexpr int kBK = 2;
  const dim3 grid(static_cast<unsigned int>((m + kBM - 1) / kBM), n_tiles);
  switch (type) {
    case WeightType::kQ4_K:
      if constexpr (BN > 48) {
        return false;
      } else {
        hipLaunchKernelGGL(
            (RoutedF16GEMMKernel<WeightType::kQ4_K, kBM, BN, kBK>), grid,
            dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in,
            rows_out, swiglu_gate, out, out_half, m, k, nullptr,
            out_stride != 0 ? out_stride : m);
        return true;
      }
    case WeightType::kQ5_1:
      hipLaunchKernelGGL((RoutedF16GEMMKernel<WeightType::kQ5_1, kBM, BN, kBK>),
                         grid, dim3(kThreads), 0, stream, w, x, tiles,
                         pad_bounds, rows_in, rows_out, swiglu_gate, out,
                         out_half, m, k, nullptr,
                         out_stride != 0 ? out_stride : m);
      return true;
    case WeightType::kQ8_0:
      hipLaunchKernelGGL((RoutedF16GEMMKernel<WeightType::kQ8_0, kBM, BN, kBK>),
                         grid, dim3(kThreads), 0, stream, w, x, tiles,
                         pad_bounds, rows_in, rows_out, swiglu_gate, out,
                         out_half, m, k, nullptr,
                         out_stride != 0 ? out_stride : m);
      return true;
    case WeightType::kQ5_K:
      // The Qwen4 artifact's routed down projection is Q5_K on 33 of 40
      // layers; the wide (64-token) tile keeps those layers on the F16
      // matrix-core route instead of the MMQ fallback.
      hipLaunchKernelGGL((RoutedF16GEMMKernel<WeightType::kQ5_K, kBM, BN, kBK>),
                         grid, dim3(kThreads), 0, stream, w, x, tiles,
                         pad_bounds, rows_in, rows_out, swiglu_gate, out,
                         out_half, m, k, nullptr,
                         out_stride != 0 ? out_stride : m);
      return true;
    case WeightType::kQ6_K:
      hipLaunchKernelGGL((RoutedF16GEMMKernel<WeightType::kQ6_K, kBM, BN, kBK>),
                         grid, dim3(kThreads), 0, stream, w, x, tiles,
                         pad_bounds, rows_in, rows_out, swiglu_gate, out,
                         out_half, m, k, nullptr,
                         out_stride != 0 ? out_stride : m);
      return true;
    default:
      return false;
  }
}

bool RoutedF16Gemm(const void* w, WeightType type, const __half* x,
                   const std::int32_t* tiles, std::uint32_t n_tiles,
                   std::uint32_t tile_rows, const std::int32_t* pad_bounds,
                   const std::int32_t* rows_in, const std::int32_t* rows_out,
                   const float* swiglu_gate, float* out, __half* out_half,
                   std::size_t m, std::size_t k, hipStream_t stream,
                   std::size_t out_stride) {
  const std::size_t block_elems =
      (type == WeightType::kQ4_K || type == WeightType::kQ5_K ||
       type == WeightType::kQ6_K)
          ? 256
          : 64;
  if (m == 0 || k == 0 || k % block_elems != 0 || n_tiles == 0 ||
      (out_half == nullptr) == (out == nullptr)) {
    return false;
  }
  switch (tile_rows) {
    case 16:
      return LaunchRoutedF16<16>(w, type, x, tiles, n_tiles, pad_bounds,
                                 rows_in, rows_out, swiglu_gate, out, out_half,
                                 m, k, stream, out_stride);
    case 48:
      return LaunchRoutedF16<48>(w, type, x, tiles, n_tiles, pad_bounds,
                                 rows_in, rows_out, swiglu_gate, out, out_half,
                                 m, k, stream, out_stride);
    case 64:
      return LaunchRoutedF16<64>(w, type, x, tiles, n_tiles, pad_bounds,
                                 rows_in, rows_out, swiglu_gate, out, out_half,
                                 m, k, stream, out_stride);
    default:
      return false;
  }
}

template<int BN>
bool LaunchRoutedGatedF16(const void* gate, const void* up, WeightType type,
                          const __half* x, const std::int32_t* tiles,
                          std::uint32_t n_tiles, const std::int32_t* pad_bounds,
                          const std::int32_t* rows_in,
                          const std::int32_t* rows_out, __half* out,
                          std::size_t m, std::size_t k, hipStream_t stream) {
  if (m == 0 || k == 0 || k % 256 != 0 || n_tiles == 0 || out == nullptr) {
    return false;
  }
  const dim3 grid(static_cast<unsigned int>((m + 63) / 64), n_tiles);
  switch (type) {
    case WeightType::kQ4_K:
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kQ4_K, 128, BN, 2, true>), grid,
          dim3(kThreads), 0, stream, gate, x, tiles, pad_bounds, rows_in,
          rows_out, nullptr, nullptr, out, m, k, up);
      return true;
    case WeightType::kQ5_K:
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kQ5_K, 128, BN, 2, true>), grid,
          dim3(kThreads), 0, stream, gate, x, tiles, pad_bounds, rows_in,
          rows_out, nullptr, nullptr, out, m, k, up);
      return true;
    default:
      return false;
  }
}

bool RoutedGatedF16Gemm(const void* gate, const void* up, WeightType type,
                        const __half* x, const std::int32_t* tiles,
                        std::uint32_t n_tiles, std::uint32_t tile_rows,
                        const std::int32_t* pad_bounds,
                        const std::int32_t* rows_in,
                        const std::int32_t* rows_out, __half* out,
                        std::size_t m, std::size_t k, hipStream_t stream) {
  if (tile_rows == 128) {
    return LaunchRoutedGatedF16<128>(gate, up, type, x, tiles, n_tiles,
                                     pad_bounds, rows_in, rows_out, out, m, k,
                                     stream);
  }
  return tile_rows == 64 &&
         LaunchRoutedGatedF16<64>(gate, up, type, x, tiles, n_tiles, pad_bounds,
                                  rows_in, rows_out, out, m, k, stream);
}

constexpr unsigned kSsmProjectionTileTokens = 32;

// The fused projection leaves each 32-token tile's first and last three
// raw rows in qkv. Only the first three convolutions need another tile or
// the previous chunk's history; all other rows are produced in LDS.
__global__ void SsmConvBoundaryKernel(const float* qkv, const float* w,
                                      const float* history, float* out,
                                      std::uint32_t n_tokens,
                                      std::uint32_t channels,
                                      std::uint32_t stride) {
  const std::uint32_t c = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
  const std::uint32_t t0 = blockIdx.y * kSsmProjectionTileTokens;
  if (c >= channels) {
    return;
  }
  float4 taps[4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
    taps[j] = *reinterpret_cast<const float4*>(w + (c + j) * 4);
  // Input rows t0 - 3 .. t0 + 2.
  float4 v[6];
#pragma unroll
  for (int j = 0; j < 6; ++j) {
    const int src = static_cast<int>(t0) - 3 + j;
    v[j] = float4{0.0F, 0.0F, 0.0F, 0.0F};
    if (src < 0)
      v[j] = *reinterpret_cast<const float4*>(
          history + static_cast<std::size_t>(src + 3) * channels + c);
    else if (src < static_cast<int>(n_tokens))
      v[j] = *reinterpret_cast<const float4*>(
          qkv + static_cast<std::size_t>(src) * stride + c);
  }
#pragma unroll
  for (int z = 0; z < 3; ++z) {
    const std::uint32_t t = t0 + z;
    if (t >= n_tokens)
      break;
    *reinterpret_cast<float4*>(out + static_cast<std::size_t>(t) * channels +
                               c) = float4{
        SsmConv4Value(taps[0], v[z].x, v[z + 1].x, v[z + 2].x, v[z + 3].x),
        SsmConv4Value(taps[1], v[z].y, v[z + 1].y, v[z + 2].y, v[z + 3].y),
        SsmConv4Value(taps[2], v[z].z, v[z + 1].z, v[z + 2].z, v[z + 3].z),
        SsmConv4Value(taps[3], v[z].w, v[z + 1].w, v[z + 2].w, v[z + 3].w)};
  }
}

// Optional output layout for the stacked QKV projection. The projection's
// 256-row tile covers one query, gate, key or value head.
struct AttentionProjectionOutput {
  const float* q_gamma;
  const float* k_gamma;
  float* query;
  float* gate;
  __half* keys;
  __half* values;
  const std::uint32_t* position;
  float theta;
  float eps;
  const qwen::vision::DeviceRope* rope;
};

/// Dense F16 WMMA GEMM over Q8_0 or F16 weights: block = BM rows x BN tokens,
/// BK 32-element K blocks per LDS stage, waves = WM row groups x WN token
/// groups. The codes are dequantized to F16 once per stage as they are
/// committed to LDS (magic-number F16 construction, exact for a Q8_0 code),
/// and the activations are F16 rows [batch][k], so the matrix cores
/// accumulate in F32 with no per-block scaling. F16 weights skip decoding
/// and use the same ordered K16 products. y is [batch][m].
template<int BM, int BN, int BK, int WM, int WN, int kRowGroup = 1,
         bool kHcMix = false, bool kSsmConv = false, bool kAttention = false,
         bool kHalfWeights = false, bool kBf16 = false>
__launch_bounds__(256) __global__ void DenseF16GEMMKernel(
    const void* __restrict__ w, const __half* __restrict__ x,
    float* __restrict__ y, std::size_t batch, std::size_t m, std::size_t k,
    const __half* xn = nullptr, __half* mixed_half = nullptr,
    void* mixed_q8 = nullptr, const float* conv_w = nullptr,
    float* conv_out = nullptr, AttentionProjectionOutput attention = {},
    const unsigned row_tile_offset = 0, std::uint32_t conv_channels = 0,
    std::size_t xn_pad = 0) {
  static_assert(WM * WN == 8, "256 threads is 8 waves");
  static_assert(BM % (16 * WM) == 0 && BN % (16 * WN) == 0);
  static_assert(!(kBf16 && kHalfWeights));
  // 16-bit weight rows staged as they are: F16, or BF16 with BF16
  // activations.
  constexpr bool kRawWeights = kHalfWeights || kBf16;
  constexpr bool kRegisterWeights = kSsmConv;
  static_assert(!kRegisterWeights ||
                (BM == 256 && BK == 2 && WM == 8 && WN == 1));
  constexpr int kRowTiles = BM / 16;
  constexpr int kTokTiles = BN / 16;
  constexpr int kWaveRowTiles = kRowTiles / WM;
  constexpr int kWaveTokTiles = kTokTiles / WN;
  // Weight and activation K blocks staged per thread; a unit past the
  // stage's block count is idle.
  constexpr int kAUnits = BM * BK;
  constexpr int kBUnits = BN * BK;
  constexpr int kAPer = (kAUnits + 255) / 256;
  constexpr int kBPer = (kBUnits + 255) / 256;

  // One K block of one row or token is four 16-byte chunks; the chunks of
  // nearby rows are permuted so a fragment read (one row per lane, 64-byte
  // stride) covers all bank groups.
  constexpr int kLdsChunks = BK * ((kRegisterWeights ? 0 : BM) + BN) * 4;
  constexpr int kTransposeChunks = 8 *
                                   (kSsmConv ? kSsmProjectionTileTokens : 16) *
                                   36 * sizeof(float) / sizeof(uint4);
  constexpr int kLdsStorage =
      kLdsChunks < kTransposeChunks ? kTransposeChunks : kLdsChunks;
  __shared__ __attribute__((aligned(16))) uint4 s_lds[kLdsStorage];
  auto* s_a = reinterpret_cast<uint4(*)[BM][4]>(s_lds);
  auto* s_b = reinterpret_cast<uint4(*)[BN][4]>(
      s_lds + (kRegisterWeights ? 0 : BK * BM * 4));
  const auto swizzle = [](int row, int c) { return c ^ ((row >> 1) & 3); };

  const int num_kb = static_cast<int>(k / 32);
  const int m_i = static_cast<int>(m);
  const auto* w_bytes = static_cast<const std::uint8_t*>(w);

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  const int wave_row = wave_id / WN;
  const int wave_tok = wave_id % WN;
  // Group row tiles for the narrow HC up projection. The tile grid's row
  // count is divisible by kRowGroup; every dot product keeps its K order.
  const RasterTile tile = GroupedRasterTile<BN>();
  const unsigned row_tile = tile.row_tile + row_tile_offset;
  const unsigned row_group = row_tile / kRowGroup;
  const unsigned within =
      (row_tile % kRowGroup) * tile.group_width + tile.group_tile;
  const int r_block = (row_group * kRowGroup + within % kRowGroup) * BM;
  const int t_block =
      (tile.token_tile - tile.group_tile + within / kRowGroup) * BN;
  const auto token_of = [&](int local) { return t_block + local; };

  // SSM thread tid owns row tid and K block p of the stage. Other paths
  // use row (p*256+tid)/BK and K block (p*256+tid)%BK; rows past m read
  // the last row with a zero scale.
  const std::uint8_t* a_ptr[kAPer];
  bool a_live[kAPer];
#pragma unroll
  for (int p = 0; p < kAPer; ++p) {
    const int idx = (p * 256) + tid;
    const int r = r_block + (kRegisterWeights ? tid : idx / BK);
    a_live[p] = idx < kAUnits && r < m_i;
    // Interleave the four gate streams within the tile, without repacking
    // weights. Each group of four rows produces one mixed hidden element.
    const int weight_row = kHcMix ? (r % 4) * (m_i / 4) + r / 4 : r;
    a_ptr[p] = w_bytes +
               static_cast<std::size_t>(a_live[p] ? weight_row : (m_i - 1)) *
                   static_cast<std::size_t>(num_kb) * (kRawWeights ? 64 : 34);
  }
  const __half* b_ptr[kBPer];
#pragma unroll
  for (int p = 0; p < kBPer; ++p) {
    const int idx = (p * 256) + tid;
    const int t = token_of(idx / BK);
    b_ptr[p] = idx < kBUnits && t < static_cast<int>(batch)
                   ? x + (static_cast<std::size_t>(t) * k)
                   : nullptr;
  }
  uint4 a_codes[kAPer][2];
  uint4 a_half[kRawWeights ? kAPer : 1][4];
  std::uint32_t a_d[kAPer];
  // Keep each 16-byte activation load in registers through the LDS store.
  // HIP uint4 aggregate copies can leave a private array on gfx1151.
  using BVector = unsigned int __attribute__((ext_vector_type(4)));
  BVector b_data[kBPer][4];

  const auto fetch_stage = [&](int kb0) {
#pragma unroll
    for (int p = 0; p < kAPer; ++p) {
      const int kb = kb0 + (kRegisterWeights ? p : (((p * 256) + tid) % BK));
      const bool live = a_live[p] && kb < num_kb;
      if constexpr (kRawWeights) {
        const auto* src = reinterpret_cast<const uint4*>(
            a_ptr[p] + static_cast<std::size_t>(kb) * 64);
#pragma unroll
        for (int c = 0; c < 4; ++c)
          a_half[p][c] = live ? src[c] : make_uint4(0u, 0u, 0u, 0u);
      } else {
        const std::uint8_t* blk =
            a_ptr[p] +
            (static_cast<std::size_t>(live ? kb : (num_kb - 1)) * 34);
        a_d[p] = live ? *reinterpret_cast<const std::uint16_t*>(blk) : 0U;
        __builtin_memcpy(&a_codes[p][0], blk + 2, 16);
        __builtin_memcpy(&a_codes[p][1], blk + 18, 16);
      }
    }
#pragma unroll
    for (int p = 0; p < kBPer; ++p) {
      const int kb = kb0 + (((p * 256) + tid) % BK);
      if (b_ptr[p] != nullptr && kb < num_kb) {
        const auto* src = reinterpret_cast<const uint4*>(b_ptr[p] + (kb * 32));
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          b_data[p][c] = __builtin_bit_cast(BVector, src[c]);
        }
      } else {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          b_data[p][c] = BVector{};
        }
      }
    }
  };

  const __half2 magic = __floats2half2_rn(-1152.0F, -1152.0F);
  const __half2 zero2 = __floats2half2_rn(0.0F, 0.0F);
  // Preserve this stage's rounded fragments before prefetch overwrites
  // the raw Q8 codes. Each SSM wave owns both of its 16-row output tiles.
  v16h own_a_lo[BK];
  v16h own_a_hi[BK];
  const auto commit_stage = [&]() {
#pragma unroll
    for (int p = 0; p < kAPer; ++p) {
      const int idx = (p * 256) + tid;
      if (idx >= kAUnits) {
        break;
      }
      const int row = idx / BK;
      const int kk = idx % BK;
      if constexpr (kRawWeights) {
#pragma unroll
        for (int c = 0; c < 4; ++c)
          s_a[kk][row][swizzle(row, c)] = a_half[p][c];
      } else {
        // Q8_0 codes are signed; flipping the sign bit carries q + 128, which
        // the 1152 magic takes back out.
        const std::uint32_t words[8] = {
            a_codes[p][0].x, a_codes[p][0].y, a_codes[p][0].z, a_codes[p][0].w,
            a_codes[p][1].x, a_codes[p][1].y, a_codes[p][1].z, a_codes[p][1].w};
        const __half2 scale2 = __half2half2(
            __builtin_bit_cast(__half, static_cast<std::uint16_t>(a_d[p])));
        __half2 h[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          CodesToHalves(words[i] ^ 0x80808080U, magic, scale2, zero2, h[2 * i],
                        h[2 * i + 1]);
        }
        if constexpr (kRegisterWeights) {
          __builtin_memcpy(&own_a_lo[p], &h[0], 32);
          __builtin_memcpy(&own_a_hi[p], &h[8], 32);
        } else {
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            uint4 v;
            __builtin_memcpy(&v, &h[4 * c], 16);
            s_a[kk][row][swizzle(row, c)] = v;
          }
        }
      }
    }
#pragma unroll
    for (int p = 0; p < kBPer; ++p) {
      const int idx = (p * 256) + tid;
      if (idx >= kBUnits) {
        break;
      }
      const int t = idx / BK;
      const int kk = idx % BK;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        s_b[kk][t][swizzle(t, c)] = __builtin_bit_cast(uint4, b_data[p][c]);
      }
    }
  };

  v8f acc[kWaveRowTiles][kWaveTokTiles];
  // Separate K16 chains reduce FP32 accumulation error for the sensitive
  // unquantized router/gate projections, with the same order in every chunk.
  v8f acc_high[kHalfWeights ? kWaveRowTiles : 1]
              [kHalfWeights ? kWaveTokTiles : 1]{};
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
      acc[i][j] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    }
  }

  fetch_stage(0);
  for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
    commit_stage();
    __syncthreads();
    if (kb0 + BK < num_kb) {
      fetch_stage(kb0 + BK);
    }
    // Keeps the next stage's loads ahead of the matrix work: scheduled
    // freely, the compiler sinks them below it and the commit waits on
    // the full memory latency.
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
      v16h a_lo[kWaveRowTiles];
      v16h a_hi[kWaveRowTiles];
      if constexpr (kRegisterWeights) {
        using v8u = __attribute__((__vector_size__(32))) std::uint32_t;
        const v8u own_lo = __builtin_bit_cast(v8u, own_a_lo[kb]);
        const v8u own_hi = __builtin_bit_cast(v8u, own_a_hi[kb]);
        v8u peer_lo;
        v8u peer_hi;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
          peer_lo[q] = XorLane(own_lo[q], 16);
          peer_hi[q] = XorLane(own_hi[q], 16);
        }
#pragma unroll
        for (int i = 0; i < kWaveRowTiles; ++i) {
          a_lo[i] = __builtin_bit_cast(v16h, half_id == i ? own_lo : peer_lo);
          a_hi[i] = __builtin_bit_cast(v16h, half_id == i ? own_hi : peer_hi);
        }
      } else {
#pragma unroll
        for (int i = 0; i < kWaveRowTiles; ++i) {
          const int row = (((wave_row * kWaveRowTiles) + i) * 16) + sub_lane;
          uint4 c[4];
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            c[q] = s_a[kb][row][swizzle(row, q)];
          }
          __builtin_memcpy(&a_lo[i], &c[0], 32);
          __builtin_memcpy(&a_hi[i], &c[2], 32);
        }
      }
#pragma unroll
      for (int j = 0; j < kWaveTokTiles; ++j) {
        const int t = (((wave_tok * kWaveTokTiles) + j) * 16) + sub_lane;
        uint4 c[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          c[q] = s_b[kb][t][swizzle(t, q)];
        }
        v16h b_lo;
        v16h b_hi;
        __builtin_memcpy(&b_lo, &c[0], 32);
        __builtin_memcpy(&b_hi, &c[2], 32);
#pragma unroll
        for (int i = 0; i < kWaveRowTiles; ++i) {
          if constexpr (kBf16) {
            // One K16 chain in K order for every token.
            acc[i][j] = WmmaBf16(a_lo[i], b_lo, acc[i][j]);
            acc[i][j] = WmmaBf16(a_hi[i], b_hi, acc[i][j]);
          } else if constexpr (kHalfWeights) {
            acc[i][j] = Wmma(a_lo[i], b_lo, acc[i][j]);
            acc_high[i][j] = Wmma(a_hi[i], b_hi, acc_high[i][j]);
          } else {
            acc[i][j] = Wmma(a_lo[i], b_lo, acc[i][j]);
            acc[i][j] = Wmma(a_hi[i], b_hi, acc[i][j]);
          }
        }
      }
    }
    __syncthreads();
  }

  if constexpr (kHalfWeights) {
#pragma unroll
    for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
      for (int j = 0; j < kWaveTokTiles; ++j)
        acc[i][j] += acc_high[i][j];
    }
  }

  if constexpr (kAttention) {
    static_assert(BM == 256 && BN == 128 && WM == 8 && WN == 1);
    static_assert(!kHcMix && !kSsmConv);
    // Rows: [query | gate] per query head, then two key and two value heads.
    constexpr unsigned stride = 36, dim = 256, kvwidth = 512;
    const unsigned gated_rows = static_cast<unsigned>(m / dim) - 4;
    const unsigned width = gated_rows / 2 * dim;
    float* scratch = reinterpret_cast<float*>(s_lds);
    float* tile = scratch + wave_id * 16 * stride;
    const unsigned projection_head = r_block / 256;
    const bool query =
        projection_head < gated_rows && (projection_head % 2) == 0;
    const bool key =
        projection_head >= gated_rows && projection_head < gated_rows + 2;
    const bool gate =
        projection_head < gated_rows && (projection_head % 2) == 1;
    const unsigned head = projection_head < gated_rows ? projection_head / 2
                                                       : projection_head % 2;
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        tile[sub_lane * stride + 2 * l + half_id] = acc[0][j][l];
        tile[sub_lane * stride + 16 + 2 * l + half_id] = acc[1][j][l];
      }
      __syncthreads();
#pragma unroll
      for (unsigned phase = 0; phase < 2; ++phase) {
        // One wave handles a token, emulating its original eight-wave norm.
        const unsigned tok_local = wave_id * 2 + phase;
        const std::size_t tok = t_block + j * 16 + tok_local;
        if (tok < batch) {
          float v[8];
#pragma unroll
          for (unsigned c = 0; c < 8; ++c)
            v[c] = scratch[(c * 16 + tok_local) * stride + lane_id];
          if (query || key) {
            float total = 0.0F;
#pragma unroll
            for (unsigned c = 0; c < 8; ++c) {
              // Match the separate norm: round each square and each wave sum
              // before accumulating the eight partials in their original order.
              float sq = v[c] * v[c];
              asm volatile("" : "+v"(sq));
              float ss = WaveSum(sq);
              asm volatile("" : "+v"(ss));
              total += ss;
              asm volatile("" : "+v"(total));
            }
            const float scale = rsqrtf(total / 256.0F + attention.eps);
            const float* gamma = query ? attention.q_gamma : attention.k_gamma;
#pragma unroll
            for (unsigned c = 0; c < 8; ++c) {
              v[c] = v[c] * scale;
              asm volatile("" : "+v"(v[c]));
              v[c] = v[c] * gamma[c * 32 + lane_id];
              asm volatile("" : "+v"(v[c]));
            }
            const float freq = powf(
                attention.theta, -2.0F * static_cast<float>(lane_id) / 64.0F);
            float sn = 0.0F, cs = 0.0F;
            sincosf(qwen::vision::RopePosition(
                        attention.rope, *attention.position + tok, lane_id) *
                        freq,
                    &sn, &cs);
            const float lo = __fmaf_rn(v[0], cs, -__fmul_rn(v[1], sn));
            const float hi = __fmaf_rn(v[0], sn, __fmul_rn(v[1], cs));
            v[0] = lo;
            v[1] = hi;
          }
#pragma unroll
          for (unsigned c = 0; c < 8; ++c) {
            const unsigned col = c * 32 + lane_id;
            if (query)
              attention.query[tok * width + head * dim + col] = v[c];
            else if (gate)
              attention.gate[tok * width + head * dim + col] = v[c];
            else if (key)
              attention.keys[std::size_t(*attention.position + tok) * kvwidth +
                             head * dim + col] = __float2half_rn(v[c]);
            else
              attention
                  .values[std::size_t(*attention.position + tok) * kvwidth +
                          head * dim + col] = __float2half_rn(v[c]);
          }
        }
      }
      __syncthreads();
    }
    return;
  }

  if constexpr (kHcMix) {
    static_assert(BM == 256 && BN == 128 && BK == 1 && WM == 4 && WN == 2);
    constexpr unsigned kHiddenTile = BM / 4;
    constexpr unsigned kStreamStride = kHiddenTile + 1;
    constexpr unsigned kPlane = 16 * kStreamStride;
    static_assert(4 * kPlane * sizeof(float) <= sizeof(s_lds));
    float* gates = reinterpret_cast<float*>(s_lds);
    const std::size_t hidden = m / 4;
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
#pragma unroll
      for (int token_group = 0; token_group < WN; ++token_group) {
        if (wave_tok == token_group) {
#pragma unroll
          for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
            for (int l = 0; l < 8; ++l) {
              const unsigned row =
                  (wave_row * kWaveRowTiles + i) * 16 + 2 * l + half_id;
              gates[(row % 4) * kPlane + sub_lane * kStreamStride + row / 4] =
                  acc[i][j][l];
            }
          }
        }
        __syncthreads();
        // A half-wave writes all 64 hidden values of one token. The stream
        // planes are padded to avoid the gate transpose's LDS bank conflicts.
        const unsigned token_in_tile = tid / (kHiddenTile / 4);
        const unsigned h_local = (tid % (kHiddenTile / 4)) * 4;
        const std::size_t token =
            t_block + (token_group * kWaveTokTiles + j) * 16 + token_in_tile;
        const std::size_t h = r_block / 4 + h_local;
        if (token < batch) {
          float4 value{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
          for (unsigned stream = 0; stream < 4; ++stream) {
            const float* g = gates + stream * kPlane +
                             token_in_tile * kStreamStride + h_local;
            const float4 v =
                Load4(xn + token * (m + xn_pad) + stream * hidden + h);
            // Preserve the separate mixer's F32 FMA rounding.
            value.x = __fmaf_rn(v.x, SigmoidF(g[0]), value.x);
            value.y = __fmaf_rn(v.y, SigmoidF(g[1]), value.y);
            value.z = __fmaf_rn(v.z, SigmoidF(g[2]), value.z);
            value.w = __fmaf_rn(v.w, SigmoidF(g[3]), value.w);
          }
          value.x *= 0.25F;
          value.y *= 0.25F;
          value.z *= 0.25F;
          value.w *= 0.25F;
          if (y != nullptr)
            *reinterpret_cast<float4*>(y + token * hidden + h) = value;
          if (mixed_half != nullptr) {
            *reinterpret_cast<__half2*>(mixed_half + token * hidden + h) =
                __floats2half2_rn(value.x, value.y);
            *reinterpret_cast<__half2*>(mixed_half + token * hidden + h + 2) =
                __floats2half2_rn(value.z, value.w);
          }
          if (mixed_q8 != nullptr) {
            float max_abs = fmaxf(fmaxf(fabsf(value.x), fabsf(value.y)),
                                  fmaxf(fabsf(value.z), fabsf(value.w)));
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
              max_abs = fmaxf(max_abs, XorLane(max_abs, off));
            }
            const float d = max_abs / 127.0F;
            const float id = d != 0.0F ? 1.0F / d : 0.0F;
            const auto q0 = static_cast<unsigned>(static_cast<unsigned char>(
                static_cast<signed char>(roundf(value.x * id))));
            const auto q1 = static_cast<unsigned>(static_cast<unsigned char>(
                static_cast<signed char>(roundf(value.y * id))));
            const auto q2 = static_cast<unsigned>(static_cast<unsigned char>(
                static_cast<signed char>(roundf(value.z * id))));
            const auto q3 = static_cast<unsigned>(static_cast<unsigned char>(
                static_cast<signed char>(roundf(value.w * id))));
            const unsigned pos = h % 32;
            auto* tile = Q8ActTile(mixed_q8, hidden / 32,
                                   token / kQ8ActTileTokens, h / 32);
            const std::size_t tl = token % kQ8ActTileTokens;
            *reinterpret_cast<unsigned*>(tile + (pos >> 4) * 256 + tl * 16 +
                                         (pos & 15)) =
                q0 | q1 << 8 | q2 << 16 | q3 << 24;
            if (pos == 0) {
              *reinterpret_cast<float*>(tile + kQ8ActScaleOffset +
                                        tl * sizeof(float)) = d;
            }
          }
        }
        __syncthreads();
      }
    }
    return;
  }

  // Transpose the result through LDS, two row tiles at a time, so every
  // global store covers 32 consecutive rows of one token: a full 128-byte
  // line (half lines cost a read-modify-write on the fabric).
  // Four padding floats reduce scatter bank conflicts and retain float4
  // alignment for both output stores and the fused convolution's reads.
  constexpr unsigned kOutputStride = 36;
  // Pair token tiles for SSM: half as many convolutions cross a tile edge.
  // The larger transpose still fits the projection's existing LDS allocation.
  constexpr unsigned kOutputTokens = kSsmConv ? kSsmProjectionTileTokens : 16;
  constexpr unsigned kOutputGroups = kOutputTokens / 16;
  static_assert(8 * kOutputTokens * kOutputStride * sizeof(float) <=
                sizeof(s_lds));
  static_assert(kWaveRowTiles % 2 == 0, "the epilogue pairs row tiles");
  float* tile_scratch =
      reinterpret_cast<float*>(s_lds) + wave_id * kOutputTokens * kOutputStride;
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; i += 2) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; j += kOutputGroups) {
#pragma unroll
      for (unsigned group = 0; group < kOutputGroups; ++group) {
        // scratch[token][row], with 32 output rows per token.
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          tile_scratch[((sub_lane + group * 16) * kOutputStride) + (2 * l) +
                       half_id] = acc[i][j + group][l];
          tile_scratch[((sub_lane + group * 16) * kOutputStride) + 16 +
                       (2 * l) + half_id] = acc[i + 1][j + group][l];
        }
      }
      __builtin_amdgcn_wave_barrier();
      const std::size_t r0 =
          static_cast<std::size_t>(r_block) +
          static_cast<std::size_t>((((wave_row * kWaveRowTiles) + i) * 16));
      const std::size_t t0 = static_cast<std::size_t>(
          token_of(((wave_tok * kWaveTokTiles) + j) * 16));
#pragma unroll
      for (unsigned group = 0; group < kOutputGroups; ++group) {
        // Lane pair (2p, 2p + 1) stores token p's 32 rows as eight float4.
        const int tok_l = (lane_id >> 1) + group * 16;
        const int row_l = (lane_id & 1) * 16;
        const std::size_t tok = t0 + static_cast<std::size_t>(tok_l);
        const auto* src = reinterpret_cast<const float4*>(
            tile_scratch + (tok_l * kOutputStride) + row_l);
        if constexpr (kSsmConv) {
          static_assert(BM == 256 && BN == 128 && BK == 2 && WM == 8 &&
                        WN == 1);
          static_assert(!kHcMix);
          // The convolved q|k|v rows; the z rows after them pass through.
          const std::uint32_t channels = conv_channels;
          if (tok < batch) {
#pragma unroll
            for (int v = 0; v < 4; ++v) {
              const unsigned row = r0 + row_l + v * 4;
              if (row >= m)
                continue;
              const float4 current = src[v];
              if (row >= channels || tok_l < 3 || tok_l >= kOutputTokens - 3 ||
                  tok + 3 >= batch) {
                *reinterpret_cast<float4*>(y + tok * m + row) = current;
              }
              if (row < channels && tok_l >= 3) {
                const float4 x0 = *reinterpret_cast<const float4*>(
                    tile_scratch + (tok_l - 3) * kOutputStride + row_l + v * 4);
                const float4 x1 = *reinterpret_cast<const float4*>(
                    tile_scratch + (tok_l - 2) * kOutputStride + row_l + v * 4);
                const float4 x2 = *reinterpret_cast<const float4*>(
                    tile_scratch + (tok_l - 1) * kOutputStride + row_l + v * 4);
                const float4 w0 =
                    *reinterpret_cast<const float4*>(conv_w + (row + 0) * 4);
                const float4 w1 =
                    *reinterpret_cast<const float4*>(conv_w + (row + 1) * 4);
                const float4 w2 =
                    *reinterpret_cast<const float4*>(conv_w + (row + 2) * 4);
                const float4 w3 =
                    *reinterpret_cast<const float4*>(conv_w + (row + 3) * 4);
                const float4 value{
                    SsmConv4Value(w0, x0.x, x1.x, x2.x, current.x),
                    SsmConv4Value(w1, x0.y, x1.y, x2.y, current.y),
                    SsmConv4Value(w2, x0.z, x1.z, x2.z, current.z),
                    SsmConv4Value(w3, x0.w, x1.w, x2.w, current.w)};
                *reinterpret_cast<float4*>(conv_out + tok * channels + row) =
                    value;
              }
            }
          }
        } else {
          if (tok < batch && r0 + 32 <= m && ((tok * m) % 4 == 0)) {
            auto* dst = reinterpret_cast<float4*>(
                y + (tok * m) + r0 + static_cast<std::size_t>(row_l));
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              dst[q] = src[q];
            }
          } else if (tok < batch) {
#pragma unroll
            for (int q = 0; q < 16; ++q) {
              const std::size_t r = r0 + static_cast<std::size_t>(row_l + q);
              if (r < m) {
                y[(tok * m) + r] =
                    tile_scratch[(tok_l * kOutputStride) + row_l + q];
              }
            }
          }
        }
      }
      __builtin_amdgcn_wave_barrier();
    }
  }
}

bool AttentionF16Gemm(const void* weights, const __half* input,
                      const float* q_gamma, const float* k_gamma, float* query,
                      float* gate, __half* keys, __half* values,
                      std::uint32_t n_tokens, const std::uint32_t* position,
                      float theta, float eps, std::uint32_t heads,
                      std::uint32_t hidden, hipStream_t stream,
                      const qwen::vision::DeviceRope* rope) {
  if ((heads != 24 && heads != 16) || hidden % 32 != 0 || n_tokens == 0 ||
      weights == nullptr || input == nullptr || q_gamma == nullptr ||
      k_gamma == nullptr || query == nullptr || gate == nullptr ||
      keys == nullptr || values == nullptr || position == nullptr)
    return false;
  const AttentionProjectionOutput output{q_gamma, k_gamma,  query, gate, keys,
                                         values,  position, theta, eps,  rope};
  // One 256-row tile per query, gate, key or value head. Four row tiles per
  // token tile in launch order share each activation tile's read (8.8 to
  // 7.9 ms at 4,096 tokens). One K block per LDS stage halves the stage to
  // 24 KB, so three blocks share a WGP instead of two (7.8 to 7.3 ms); the
  // K order is unchanged.
  // Query and gate rows per head, then two key and two value heads.
  const unsigned row_tiles = 2 * heads + 4;
  const std::size_t rows = std::size_t{row_tiles} * 256;
  hipLaunchKernelGGL(
      (DenseF16GEMMKernel<256, 128, 1, 8, 1, 4, false, false, true>),
      dim3((n_tokens + 127) / 128, row_tiles), dim3(kThreads), 0, stream,
      weights, input, nullptr, n_tokens, rows, hidden, nullptr, nullptr,
      nullptr, nullptr, nullptr, output);
  return true;
}

bool HcMixF16Gemm(const void* up, const __half* low_rank, const __half* xn,
                  const float* inject_w, float* mixed, __half* mixed_half,
                  void* mixed_q8, float* inject, std::uint32_t n_tokens,
                  std::uint32_t hidden, std::uint32_t rank, hipStream_t stream,
                  std::size_t xn_pad) {
  if (n_tokens < 96 || hidden == 0 || hidden % 64 != 0 || rank == 0 ||
      rank % 32 != 0 || up == nullptr || low_rank == nullptr || xn == nullptr ||
      (mixed == nullptr && mixed_half == nullptr && mixed_q8 == nullptr) ||
      (inject_w != nullptr && inject == nullptr)) {
    return false;
  }
  const dim3 grid((n_tokens + 127) / 128, 4 * hidden / 256);
  if (grid.y == 32) {
    // Qwen4-35B-A3B's 8192 rows: all 32 row tiles of a token tile in launch
    // order share its activation tile. Only the launch order changes.
    hipLaunchKernelGGL((DenseF16GEMMKernel<256, 128, 1, 4, 2, 32, true>), grid,
                       dim3(kThreads), 0, stream, up, low_rank, mixed, n_tokens,
                       4 * hidden, rank, xn, mixed_half, mixed_q8, nullptr,
                       nullptr, {}, 0u, 0u, xn_pad);
  } else {
    hipLaunchKernelGGL((DenseF16GEMMKernel<256, 128, 1, 4, 2, 8, true>), grid,
                       dim3(kThreads), 0, stream, up, low_rank, mixed, n_tokens,
                       4 * hidden, rank, xn, mixed_half, mixed_q8, nullptr,
                       nullptr, {}, 0u, 0u, xn_pad);
  }
  if (inject_w != nullptr) {
    const dim3 inject_grid(HcInjectPartsVec4(hidden), n_tokens);
    hipLaunchKernelGGL((HcMixEpilogueF16Kernel<false>), inject_grid,
                       dim3(kThreads), 0, stream, xn, nullptr, inject_w,
                       nullptr, nullptr, nullptr, inject, hidden, xn_pad);
  }
  return true;
}

bool UnquantizedF16Gemm(const void* w, const __half* x, float* out,
                        std::size_t batch, std::size_t m, std::size_t k,
                        hipStream_t stream) {
  if (m == 0 || batch == 0 || k == 0 || k % 32 != 0)
    return false;
  // Wide batches reuse each staged fragment across twice the rows and
  // tokens (router 0.61 to 0.52 ms, GDN alpha/beta 0.14 to 0.09 ms at 4,096
  // tokens). Every output keeps its two K16 chains in K order.
  if (batch >= 1024) {
    hipLaunchKernelGGL(
        (DenseF16GEMMKernel<128, 128, 2, 2, 4, 1, false, false, false, true>),
        dim3((batch + 127) / 128, (m + 127) / 128), dim3(kThreads), 0, stream,
        w, x, out, batch, m, k);
    return true;
  }
  hipLaunchKernelGGL(
      (DenseF16GEMMKernel<64, 64, 2, 2, 4, 1, false, false, false, true>),
      dim3((batch + 63) / 64, (m + 63) / 64), dim3(kThreads), 0, stream, w, x,
      out, batch, m, k);
  return true;
}

bool DenseBf16Gemm(const void* w, const void* x, float* out, std::size_t batch,
                   std::size_t m, std::size_t k, hipStream_t stream) {
  if (m == 0 || batch == 0 || k == 0 || k % 32 != 0)
    return false;
  if (m >= 1024 && m % 512 == 0) {
    // Wide BF16 projections (PLE key and value): keep one K order across
    // every batch width so chunking stays bit-identical. Row tiles are
    // grouped in pairs, so the 256-row tile count must be even.
    hipLaunchKernelGGL((DenseF16GEMMKernel<256, 128, 2, 8, 1, 2, false, false,
                                           false, false, true>),
                       dim3((batch + 127) / 128, (m + 255) / 256),
                       dim3(kThreads), 0, stream, w,
                       static_cast<const __half*>(x), out, batch, m, k);
    return true;
  }
  hipLaunchKernelGGL((DenseF16GEMMKernel<64, 128, 2, 2, 4, 1, false, false,
                                         false, false, true>),
                     dim3((batch + 127) / 128, (m + 63) / 64), dim3(kThreads),
                     0, stream, w, static_cast<const __half*>(x), out, batch, m,
                     k);
  return true;
}

bool DenseF16Gemm(const void* w, const __half* x, float* out, std::size_t batch,
                  std::size_t m, std::size_t k, hipStream_t stream) {
  if (m == 0 || k == 0 || batch == 0 || k % 32 != 0) {
    return false;
  }
  // The same tile plan as the W8A8 route: a 128-token macro tile for wide
  // batches, 64-row tiles for narrow projections, 64 tokens below 96.
  constexpr int kBM = 128;
  if (m <= 512 && batch >= 96) {
    constexpr int kBN = 128;
    constexpr int kNarrowBM = 64;
    const dim3 grid(static_cast<unsigned int>((batch + kBN - 1) / kBN),
                    static_cast<unsigned int>((m + kNarrowBM - 1) / kNarrowBM));
    hipLaunchKernelGGL((DenseF16GEMMKernel<kNarrowBM, kBN, 2, 2, 4>), grid,
                       dim3(kThreads), 0, stream, w, x, out, batch, m, k);
  } else if (batch >= 96) {
    // 64 x 64 wave tiles: half the LDS fragment bytes per matrix product
    // of the 32 x 64 tile (the F16 fragments are twice the int8 ones).
    constexpr int kWideBM = 256;
    constexpr int kBN = 128;
    const dim3 grid(static_cast<unsigned int>((batch + kBN - 1) / kBN),
                    static_cast<unsigned int>((m + kWideBM - 1) / kWideBM));
    if (m == 10240 && k == 320 && batch >= 1024) {
      hipLaunchKernelGGL((DenseF16GEMMKernel<kWideBM, kBN, 1, 4, 2, 8>), grid,
                         dim3(kThreads), 0, stream, w, x, out, batch, m, k);
    } else if (batch >= 1024 && m == 2560 && k == 6144) {
      // The output projection's activation is 50 MB at 4,096 tokens. In
      // grid order the resident blocks each walk a different token tile of
      // it; walking five row tiles of a token tile first shares each
      // activation tile between them (5.7 to 3.4 ms). Only the launch order
      // changes.
      hipLaunchKernelGGL((DenseF16GEMMKernel<kWideBM, kBN, 2, 8, 1, 5>), grid,
                         dim3(kThreads), 0, stream, w, x, out, batch, m, k);
    } else if (batch >= 1024 && (m == 16384 || m == 13312) && k == 2560) {
      // Eight row groups reuse each weight fragment across all token tiles
      // and keep fewer weight fragments live. K accumulation is unchanged.
      hipLaunchKernelGGL((DenseF16GEMMKernel<kWideBM, kBN, 2, 8, 1>), grid,
                         dim3(kThreads), 0, stream, w, x, out, batch, m, k);
    } else if (batch >= 1024 && m == 2560) {
      // Shared-expert down: pairs of row tiles per token tile (-11 %).
      hipLaunchKernelGGL((DenseF16GEMMKernel<kWideBM, kBN, 1, 4, 2, 2>), grid,
                         dim3(kThreads), 0, stream, w, x, out, batch, m, k);
    } else {
      hipLaunchKernelGGL((DenseF16GEMMKernel<kWideBM, kBN, 1, 4, 2>), grid,
                         dim3(kThreads), 0, stream, w, x, out, batch, m, k);
    }
  } else {
    constexpr int kBN = 64;
    const dim3 grid(static_cast<unsigned int>((batch + kBN - 1) / kBN),
                    static_cast<unsigned int>((m + kBM - 1) / kBM));
    hipLaunchKernelGGL((DenseF16GEMMKernel<kBM, kBN, 4, 4, 2>), grid,
                       dim3(kThreads), 0, stream, w, x, out, batch, m, k);
  }
  return true;
}

bool DenseF16SsmGemm(const void* w, const __half* x, const float* conv_w,
                     const float* history, float* qkvz, float* convolved,
                     std::uint32_t n_tokens, std::uint32_t m, std::uint32_t k,
                     std::uint32_t channels, std::uint32_t kernel,
                     hipStream_t stream
#ifdef GUFO_NPU
                     ,
                     std::uint32_t gpu_rows
#endif
                     ,
                     hipStream_t z_stream, hipEvent_t z_start) {
  // Flash-Next [16384 = 10240 qkv + 6144 z, 2560], Qwen4-35B-A3B
  // [12288 = 8192 + 4096, 2048].
  const bool geometry = (m == 16384 && k == 2560 && channels == 10240) ||
                        (m == 12288 && k == 2048 && channels == 8192);
  if (n_tokens == 0 || !geometry || kernel != kSsmConvTaps) {
    return false;
  }
#ifdef GUFO_NPU
  const auto launch_rows = npu::LinearZLaunchRows(gpu_rows, m, channels);
  if (launch_rows == 0)
    return false;
  if (launch_rows < channels) {
    // SLICES 7..12 includes QKV. Write all GPU prefix rows in the original
    // pitch; defer convolution/boundary reads until the NPU tail is fenced.
    hipLaunchKernelGGL((DenseF16GEMMKernel<256, 128, 2, 8, 1, 2>),
                       dim3((n_tokens + 127) / 128, launch_rows / 256),
                       dim3(kThreads), 0, stream, w, x, qkvz, n_tokens, m, k);
    return true;
  }
#endif
  unsigned z_tile_first = z_stream != nullptr
#ifdef GUFO_NPU
                                  && launch_rows >= m
#endif
                              ? channels / 256
                              : 0;
  if (z_tile_first != 0) {
    // The Z rows' tiles run beside the convolution boundary on z_stream,
    // forked after the QKV tiles and joined by GatedDeltaNet's z_ready wait.
    if (hipEventRecord(z_start, stream) != hipSuccess ||
        hipStreamWaitEvent(z_stream, z_start, 0) != hipSuccess)
      z_stream = stream;
    if (z_stream == stream)
      z_tile_first = 0;
  }
  // Row-tile pairs per token tile in launch order (-0.9 %).
  hipLaunchKernelGGL(
      (DenseF16GEMMKernel<256, 128, 2, 8, 1, 2, false, true>),
      dim3((n_tokens + 127) / 128, z_tile_first != 0 ? z_tile_first
#ifdef GUFO_NPU
                                                     : launch_rows / 256
#else
                                                     : m / 256
#endif
           ),
      dim3(kThreads), 0, stream, w, x, qkvz, n_tokens, m, k, nullptr, nullptr,
      nullptr, conv_w, convolved, {}, 0, channels);
  if (z_tile_first != 0)
    hipLaunchKernelGGL((DenseF16GEMMKernel<256, 128, 2, 8, 1, 2>),
                       dim3((n_tokens + 127) / 128, m / 256 - z_tile_first),
                       dim3(kThreads), 0, z_stream, w, x, qkvz, n_tokens, m, k,
                       nullptr, nullptr, nullptr, nullptr, nullptr, {},
                       z_tile_first, channels);
  hipLaunchKernelGGL(
      SsmConvBoundaryKernel,
      dim3(Blocks(channels / 4), (n_tokens + kSsmProjectionTileTokens - 1) /
                                     kSsmProjectionTileTokens),
      dim3(kThreads), 0, stream, qkvz, conv_w, history, convolved, n_tokens,
      channels, m);
  return true;
}

template<WeightType type, unsigned tokens>
void LaunchSmallGemm(const void* w, const float* x, float* out, std::uint32_t m,
                     std::uint32_t k, hipStream_t stream) {
  if constexpr (type != WeightType::kQ8_0) {
    // Rows of whole four-step passes (K 2560: router and GDN alpha/beta in
    // F16, indexer in BF16) take the unchecked vector loads, four steps at a
    // time at any width: the same products in the same order.
    const bool aligned = (reinterpret_cast<std::uintptr_t>(w) |
                          reinterpret_cast<std::uintptr_t>(x)) %
                             16 ==
                         0;
    if (aligned && k % (32 * 4 * 4) == 0) {
      hipLaunchKernelGGL((SmallGemmKernel<type, tokens, false, true>),
                         dim3((m + kSmallGemmRows - 1) / kSmallGemmRows),
                         dim3(kSmallGemmRows * 32), 0, stream, w, x, out, m, k);
      return;
    }
  }
  hipLaunchKernelGGL((SmallGemmKernel<type, tokens>),
                     dim3((m + kSmallGemmRows - 1) / kSmallGemmRows),
                     dim3(kSmallGemmRows * 32), 0, stream, w, x, out, m, k);
}

template<WeightType type>
void SmallGemmForType(const void* w, const float* x, float* out,
                      std::uint32_t tokens, std::uint32_t m, std::uint32_t k,
                      hipStream_t stream) {
  if (tokens > 8) {
    const auto groups = tokens / 8;
    hipLaunchKernelGGL((SmallGemmKernel<type, 8, true>),
                       dim3((m + kSmallGemmRows - 1) / kSmallGemmRows, groups),
                       dim3(kSmallGemmRows * 32), 0, stream, w, x, out, m, k);
    const auto consumed = groups * 8;
    x += std::size_t{consumed} * k;
    out += std::size_t{consumed} * m;
    tokens -= consumed;
    if (tokens == 0)
      return;
  }
  switch (tokens) {
    case 1:
      return LaunchSmallGemm<type, 1>(w, x, out, m, k, stream);
    case 2:
      return LaunchSmallGemm<type, 2>(w, x, out, m, k, stream);
    case 3:
      return LaunchSmallGemm<type, 3>(w, x, out, m, k, stream);
    case 4:
      return LaunchSmallGemm<type, 4>(w, x, out, m, k, stream);
    case 5:
      return LaunchSmallGemm<type, 5>(w, x, out, m, k, stream);
    case 6:
      return LaunchSmallGemm<type, 6>(w, x, out, m, k, stream);
    case 7:
      return LaunchSmallGemm<type, 7>(w, x, out, m, k, stream);
    case 8:
      return LaunchSmallGemm<type, 8>(w, x, out, m, k, stream);
    default:
      throw std::logic_error("small projection requires 1-8 token rows");
  }
}

void SmallGemm(const void* w, WeightType type, const float* x, float* out,
               std::uint32_t n_tokens, std::uint32_t m, std::uint32_t k,
               hipStream_t stream) {
  switch (type) {
    case WeightType::kF32:
      return SmallGemmForType<WeightType::kF32>(w, x, out, n_tokens, m, k,
                                                stream);
    case WeightType::kBF16:
      return SmallGemmForType<WeightType::kBF16>(w, x, out, n_tokens, m, k,
                                                 stream);
    case WeightType::kF16:
      return SmallGemmForType<WeightType::kF16>(w, x, out, n_tokens, m, k,
                                                stream);
    default:
      throw std::logic_error("unsupported small projection format");
  }
}

void PleGate(const float* key_n, const float* query_n, const float* value,
             float* gated, std::uint32_t n_tokens, std::uint32_t hidden,
             std::uint32_t streams, hipStream_t stream) {
  hipLaunchKernelGGL(PleGateKernel, dim3(n_tokens, streams), dim3(kThreads), 0,
                     stream, key_n, query_n, value, gated, hidden, streams);
}

void PleConv(const float* in, const float* w, float* history,
             float* history_scratch, float* out, RollbackRows snapshots,
             std::uint32_t n_tokens, std::uint32_t channels,
             std::uint32_t kernel, std::uint32_t dilation, hipStream_t stream) {
  const std::uint32_t hist = (kernel - 1) * dilation;
  const std::size_t count = static_cast<std::size_t>(n_tokens) * channels;
  hipLaunchKernelGGL(PleConvKernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, in, w, history, out, n_tokens, channels, kernel,
                     dilation, hist);
  if (snapshots.rows[0] != nullptr && n_tokens > 1) {
    const std::size_t saved = static_cast<std::size_t>(n_tokens - 1) * channels;
    hipLaunchKernelGGL(RollingSnapshotKernel, dim3(Blocks(saved * hist)),
                       dim3(kThreads), 0, stream, in, channels, history,
                       snapshots, n_tokens - 1, channels, hist);
  }
  // Device copies stay kernels: a copy engine transfer is not reliably
  // ordered behind the kernels on this stream.
  const std::size_t hist_count = static_cast<std::size_t>(hist) * channels;
  hipLaunchKernelGGL(HistoryShiftKernel, dim3(Blocks(hist_count)),
                     dim3(kThreads), 0, stream, in, channels, history,
                     history_scratch, n_tokens, channels, hist);
  hipLaunchKernelGGL(CopyKernel, dim3(Blocks(hist_count)), dim3(kThreads), 0,
                     stream, history_scratch, history, hist_count);
}

void PleInject(float* res, const float* gated, const float* conv,
               std::size_t count, hipStream_t stream) {
  hipLaunchKernelGGL(PleInjectKernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, res, gated, conv, count);
}

void CopyDevice(const float* src, float* dst, std::size_t count,
                hipStream_t stream) {
  hipLaunchKernelGGL(CopyKernel, dim3(Blocks(count)), dim3(kThreads), 0, stream,
                     src, dst, count);
}

namespace {
struct CopyRegionTable {
  CopyRegion regions[kCopyRegionsPerLaunch];
};
// Grid (stripes, regions): block row y copies region y, the stripes of a row
// share it with a grid-stride loop.
__global__ void CopyRegionsKernel(const CopyRegionTable table) {
  const CopyRegion region = table.regions[blockIdx.y];
  const std::size_t stride = std::size_t{gridDim.x} * blockDim.x;
  const std::size_t first = blockIdx.x * std::size_t{blockDim.x} + threadIdx.x;
  const bool vector = ((reinterpret_cast<std::uintptr_t>(region.src) |
                        reinterpret_cast<std::uintptr_t>(region.dst)) &
                       15) == 0;
  std::size_t scalar_from = 0;
  if (vector) {
    const std::size_t quads = region.count / 4;
    const auto* in = reinterpret_cast<const float4*>(region.src);
    auto* out = reinterpret_cast<float4*>(region.dst);
    for (std::size_t i = first; i < quads; i += stride) {
      out[i] = in[i];
    }
    scalar_from = quads * 4;  // at most three floats are left
  }
  for (std::size_t i = scalar_from + first; i < region.count; i += stride) {
    region.dst[i] = region.src[i];
  }
}
}  // namespace

void CopyRegions(const CopyRegion* regions, unsigned count,
                 hipStream_t stream) {
  if (count == 0 || count > kCopyRegionsPerLaunch) {
    return;
  }
  CopyRegionTable table{};
  for (unsigned i = 0; i < count; ++i) {
    table.regions[i] = regions[i];
  }
  hipLaunchKernelGGL(CopyRegionsKernel, dim3(64, count), dim3(kThreads), 0,
                     stream, table);
}

namespace {
__global__ void CopyWordsKernel(const std::uint32_t* src, std::uint32_t* dst,
                                std::size_t count) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < count) {
    dst[i] = src[i];
  }
}
__global__ void CopyBytesKernel(const std::uint8_t* src, std::uint8_t* dst,
                                std::size_t count) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < count) {
    dst[i] = src[i];
  }
}
}  // namespace

namespace {
__global__ void SignalDoneKernel(volatile std::uint32_t* flag,
                                 std::uint32_t value) {
  __threadfence_system();
  *flag = value;
  __threadfence_system();
}
}  // namespace

void SignalDone(std::uint32_t* flag, std::uint32_t value, hipStream_t stream) {
  hipLaunchKernelGGL(SignalDoneKernel, dim3(1), dim3(1), 0, stream, flag,
                     value);
}

namespace {
__global__ void BumpDoneKernel(volatile std::uint32_t* flag) {
  __threadfence_system();
  *flag = *flag + 1;
  __threadfence_system();
}
}  // namespace

void BumpDone(std::uint32_t* flag, hipStream_t stream) {
  hipLaunchKernelGGL(BumpDoneKernel, dim3(1), dim3(1), 0, stream, flag);
}

namespace {
__global__ void WaitHostKernel(volatile std::uint32_t* flag,
                               std::uint32_t want) {
  while (*flag != want) {
    __builtin_amdgcn_s_sleep(2);
  }
  __threadfence_system();
}
}  // namespace

void WaitHost(std::uint32_t* flag, std::uint32_t want, hipStream_t stream) {
  hipLaunchKernelGGL(WaitHostKernel, dim3(1), dim3(1), 0, stream, flag, want);
}

namespace {
__global__ void GpuStampKernel(std::uint64_t* slot) {
  *slot = wall_clock64();
}
}  // namespace

void GpuStamp(std::uint64_t* slot, hipStream_t stream) {
  hipLaunchKernelGGL(GpuStampKernel, dim3(1), dim3(1), 0, stream, slot);
}

namespace {
__global__ void GatherRowsKernel(const std::uint32_t* __restrict__ src,
                                 std::uint32_t* __restrict__ dst,
                                 const std::int32_t* __restrict__ ids,
                                 std::size_t words) {
  const std::size_t row = blockIdx.x;
  const std::uint32_t* from = src + static_cast<std::size_t>(ids[row]) * words;
  std::uint32_t* to = dst + row * words;
  for (std::size_t w = threadIdx.x; w < words; w += blockDim.x) {
    to[w] = from[w];
  }
}

__global__ void RemapIdsKernel(std::uint32_t* ids, std::uint32_t count,
                               const std::int32_t* map) {
  const std::uint32_t i = threadIdx.x;
  if (i < count) {
    ids[i] = static_cast<std::uint32_t>(map[ids[i]]);
  }
}
}  // namespace

void GatherRows(const void* src, void* dst, const std::int32_t* ids,
                std::uint32_t rows, std::size_t row_bytes, hipStream_t stream) {
  if (rows == 0) {
    return;
  }
  hipLaunchKernelGGL(GatherRowsKernel, dim3(rows), dim3(256), 0, stream,
                     static_cast<const std::uint32_t*>(src),
                     static_cast<std::uint32_t*>(dst), ids, row_bytes / 4);
}

void RemapIds(std::uint32_t* ids, std::uint32_t count, const std::int32_t* map,
              hipStream_t stream) {
  hipLaunchKernelGGL(RemapIdsKernel, dim3(1), dim3(64), 0, stream, ids, count,
                     map);
}

void CopyMapped(const void* src, void* dst, std::size_t bytes,
                hipStream_t stream) {
  if (bytes == 0) {
    return;
  }
  const bool words = bytes % 4 == 0 &&
                     reinterpret_cast<std::uintptr_t>(src) % 4 == 0 &&
                     reinterpret_cast<std::uintptr_t>(dst) % 4 == 0;
  if (words) {
    hipLaunchKernelGGL(CopyWordsKernel, dim3(Blocks(bytes / 4)), dim3(kThreads),
                       0, stream, static_cast<const std::uint32_t*>(src),
                       static_cast<std::uint32_t*>(dst), bytes / 4);
  } else {
    hipLaunchKernelGGL(CopyBytesKernel, dim3(Blocks(bytes)), dim3(kThreads), 0,
                       stream, static_cast<const std::uint8_t*>(src),
                       static_cast<std::uint8_t*>(dst), bytes);
  }
}

/// Applies a layer's chained update rows to its state, for paths that are not
/// chaining: the arithmetic the pass ran, without its next token.
__global__ void GdnChainReplayKernel(float* state, const float* chain,
                                     std::uint32_t rows, std::uint32_t k_heads,
                                     std::uint32_t v_heads,
                                     std::uint32_t tuple) {
  constexpr std::uint32_t d = kGdnDim;
  constexpr std::uint32_t slice = d / kGdnLanes;
  const std::uint32_t h = blockIdx.x;
  const std::uint32_t kh = h % k_heads;
  const std::uint32_t j =
      blockIdx.y * kGdnRowsPerBlock + threadIdx.x / kGdnLanes;
  const std::uint32_t i0 = (threadIdx.x % kGdnLanes) * slice;
  float* S = state + static_cast<std::size_t>(h) * d * d + j * d + i0;
  float row[slice];
#pragma unroll
  for (std::uint32_t i = 0; i < slice; ++i) {
    row[i] = S[i];
  }
  GdnApplyChainRows(row, chain, rows, tuple, k_heads, v_heads, h, kh, j, i0);
#pragma unroll
  for (std::uint32_t i = 0; i < slice; ++i) {
    S[i] = row[i];
  }
}

void GdnChainReplay(float* state, const float* chain, std::uint32_t rows,
                    std::uint32_t k_heads, std::uint32_t v_heads,
                    hipStream_t stream) {
  const std::uint32_t tuple =
      k_heads * kGdnDim + 2 * v_heads + v_heads * kGdnDim;
  hipLaunchKernelGGL(GdnChainReplayKernel,
                     dim3(v_heads, kGdnDim / kGdnRowsPerBlock),
                     dim3(kGdnRowsPerBlock * kGdnLanes), 0, stream, state,
                     chain, rows, k_heads, v_heads, tuple);
}

void RestoreGdnState(float* state, RollbackRows snapshots, std::uint32_t keep,
                     std::uint32_t k_heads, std::uint32_t v_heads,
                     hipStream_t stream) {
  const auto count = std::size_t{v_heads} * kGdnDim * kGdnDim;
  RestoreGdnStateKernel<<<(count + 255) / 256, 256, 0, stream>>>(
      state, snapshots, keep, k_heads, v_heads);
}

bool RestoreGdnLayers(const GdnRestoreLayers& layers, std::uint32_t keep,
                      std::uint32_t k_heads, std::uint32_t v_heads,
                      std::uint32_t conv_elems, hipStream_t stream) {
  if (layers.count == 0)
    return true;
  if (conv_elems % 4 != 0 || layers.count > GdnRestoreLayers::kMax)
    return false;
  for (int l = 0; l < layers.count; ++l) {
    for (const void* p : {static_cast<const void*>(layers.state[l]),
                          static_cast<const void*>(layers.rows[l].rows[0]),
                          static_cast<const void*>(layers.conv[l]),
                          static_cast<const void*>(layers.conv_src[l])}) {
      if (reinterpret_cast<std::uintptr_t>(p) % 16 != 0)
        return false;
    }
  }
  const std::size_t items =
      std::size_t{v_heads} * kGdnDim * kGdnDim / 4 + conv_elems / 4;
  RestoreGdnLayersKernel<<<dim3((items + 255) / 256, layers.count), 256, 0,
                           stream>>>(layers, keep, k_heads, v_heads,
                                     conv_elems);
  return true;
}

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
                   __half* out_half, void* out_q8_1, hipEvent_t z_ready,
                   float* chain, const std::uint32_t* chain_words) {
  const std::uint32_t channels = 2 * k_heads * d + v_heads * d;
  const std::size_t count = static_cast<std::size_t>(n_tokens) * channels;
  const bool saved_history = !convolved && kernel == kSsmConvTaps &&
                             n_tokens <= kSsmConvTokensPerThread;
  if (!convolved) {
    if (saved_history) {
      hipLaunchKernelGGL((SsmConv4Kernel<true, false>), dim3(Blocks(channels)),
                         dim3(kThreads), 0, stream, qkv, qkv_stride, conv_w,
                         conv_state, conv_scratch, n_tokens, channels,
                         conv_snapshots, nullptr, 0);
    } else if (kernel == kSsmConvTaps) {
      hipLaunchKernelGGL(
          (SsmConv4Kernel<false, false>),
          dim3(Blocks(channels), (n_tokens + kSsmConvTokensPerThread - 1) /
                                     kSsmConvTokensPerThread),
          dim3(kThreads), 0, stream, qkv, qkv_stride, conv_w, conv_state,
          conv_scratch, n_tokens, channels, RollbackRows{}, nullptr, 0);
    } else {
      hipLaunchKernelGGL(SsmConvKernel, dim3(Blocks(count)), dim3(kThreads), 0,
                         stream, qkv, qkv_stride, conv_w, conv_state,
                         conv_scratch, n_tokens, channels, kernel);
    }
  }
  if (!saved_history) {
    if (conv_snapshots.rows[0] != nullptr && n_tokens > 1) {
      const std::size_t saved =
          static_cast<std::size_t>(n_tokens - 1) * channels;
      hipLaunchKernelGGL(RollingSnapshotKernel,
                         dim3(Blocks(saved * (kernel - 1))), dim3(kThreads), 0,
                         stream, qkv, qkv_stride, conv_state, conv_snapshots,
                         n_tokens - 1, channels, kernel - 1);
    }
    // The rolling state is the last kernel-1 projections: [history ; qkv].
    const std::uint32_t hist = kernel - 1;
    const std::size_t hist_count = static_cast<std::size_t>(hist) * channels;
    hipLaunchKernelGGL(HistoryShiftKernel, dim3(Blocks(hist_count)),
                       dim3(kThreads), 0, stream, qkv, qkv_stride, conv_state,
                       conv_scratch + count, n_tokens, channels, hist);
    hipLaunchKernelGGL(CopyKernel, dim3(Blocks(hist_count)), dim3(kThreads), 0,
                       stream, conv_scratch + count, conv_state, hist_count);
  }
  void* const out_q8_1_rows =
      out_q8 == nullptr && out_half == nullptr && d == kGdnDim ? out_q8_1
                                                               : nullptr;
  if (row_split && d == kGdnDim && state_snapshots.rows[0] == nullptr) {
    // The fused recurrence and epilogue read z from its first token.
    if (z_ready != nullptr &&
        hipStreamWaitEvent(stream, z_ready, 0) != hipSuccess)
      return false;
    const auto launch = [&](auto kernel) {
      hipLaunchKernelGGL(kernel, dim3(v_heads), dim3(kGdnPrefillWaves * 32), 0,
                         stream, conv_scratch, alpha_beta, a, dt, z, z_stride,
                         norm_w, state, out, out_q8, out_half, out_q8_1_rows,
                         n_tokens, k_heads, v_heads, eps);
    };
    if (out_q8 != nullptr) {
      launch(GdnPrefillKernel<GdnOutput::kQ8>);
    } else if (out_half != nullptr) {
      launch(GdnPrefillKernel<GdnOutput::kHalf>);
    } else if (out_q8_1_rows != nullptr) {
      launch(GdnPrefillKernel<GdnOutput::kF32Q8_1>);
    } else {
      launch(GdnPrefillKernel<GdnOutput::kF32>);
    }
    return true;
  }
  const unsigned waves = kThreads / 32;
  hipLaunchKernelGGL(GdnPrepKernel<false>,
                     dim3((n_tokens * k_heads + waves - 1) / waves),
                     dim3(kThreads), 0, stream, conv_scratch, qn, kn,
                     n_tokens * k_heads, k_heads, channels, eps, nullptr, 0);
  hipLaunchKernelGGL(
      GdnKernel<false>, dim3(v_heads, kGdnDim / kGdnRowsPerBlock),
      dim3(kGdnRowsPerBlock * kGdnLanes), 0, stream, conv_scratch, qn, kn,
      alpha_beta, a, dt, state, raw, state_snapshots, n_tokens, k_heads,
      v_heads, nullptr, 0, chain, chain_words);
  if (z_ready != nullptr &&
      hipStreamWaitEvent(stream, z_ready, 0) != hipSuccess)
    return false;
  hipLaunchKernelGGL(
      GdnEpilogueKernel<false>, dim3((n_tokens * v_heads + waves - 1) / waves),
      dim3(kThreads), 0, stream, raw, z, z_stride, norm_w, out, out_q8,
      out_half, n_tokens * v_heads, v_heads, eps, nullptr, 0, out_q8_1_rows);
  return true;
}

bool GatedDeltaNetBatch(const GdnBatchItem* items, std::uint32_t count,
                        std::uint32_t max_tokens, std::uint32_t active,
                        std::uint32_t qkv_stride, std::uint32_t z_stride,
                        const float* conv_w, const float* a, const float* dt,
                        const float* norm_w, std::uint32_t k_heads,
                        std::uint32_t v_heads, float eps, hipStream_t stream) {
  if (items == nullptr || count == 0 || count > 8 || max_tokens == 0 ||
      max_tokens > kSsmConvTokensPerThread)
    return false;
  const auto channels = (2 * k_heads + v_heads) * kGdnDim;
  constexpr auto waves = kThreads / 32;
  hipLaunchKernelGGL((SsmConv4Kernel<true, true>),
                     dim3(Blocks(channels), 1, count), dim3(kThreads), 0,
                     stream, nullptr, qkv_stride, conv_w, nullptr, nullptr,
                     max_tokens, channels, RollbackRows{}, items, active);
  hipLaunchKernelGGL(GdnPrepKernel<true>,
                     dim3((max_tokens * k_heads + waves - 1) / waves, 1, count),
                     dim3(kThreads), 0, stream, nullptr, nullptr, nullptr,
                     max_tokens * k_heads, k_heads, channels, eps, items,
                     active);
  hipLaunchKernelGGL(
      GdnKernel<true>, dim3(v_heads, kGdnDim / kGdnRowsPerBlock, count),
      dim3(kGdnRowsPerBlock * kGdnLanes), 0, stream, nullptr, nullptr, nullptr,
      nullptr, a, dt, nullptr, nullptr, RollbackRows{}, max_tokens, k_heads,
      v_heads, items, active, nullptr, nullptr);
  hipLaunchKernelGGL(GdnEpilogueKernel<true>,
                     dim3((max_tokens * v_heads + waves - 1) / waves, 1, count),
                     dim3(kThreads), 0, stream, nullptr, nullptr, z_stride,
                     norm_w, nullptr, nullptr, nullptr, max_tokens * v_heads,
                     v_heads, eps, items, active, nullptr);
  return hipGetLastError() == hipSuccess;
}

void UnpackQGate(const float* qg, std::uint32_t qg_stride, float* q,
                 float* gate, float* k, float* v, std::uint32_t n_tokens,
                 std::uint32_t heads, std::uint32_t d, std::uint32_t kv_width,
                 hipStream_t stream) {
  hipLaunchKernelGGL(UnpackQGateKernel, dim3(n_tokens), dim3(kThreads), 0,
                     stream, qg, qg_stride, q, gate, k, v, heads, d, kv_width);
}

bool PrepareAttention(const float* packed, std::uint32_t stride,
                      const float* q_gamma, const float* k_gamma, float* q,
                      float* gate, __half* k_cache, __half* v_cache,
                      std::uint32_t n_tokens, std::uint32_t heads,
                      std::uint32_t kv_heads, std::uint32_t d,
                      std::uint32_t rotary_dim, const std::uint32_t* start_pos,
                      float theta, float eps, hipStream_t stream,
                      const qwen::vision::DeviceRope* rope, bool prefill) {
  if (d == 0 || d > 256 || rotary_dim == 0 || rotary_dim > d ||
      rotary_dim % 2 != 0 || kv_heads == 0 ||
      stride < static_cast<std::size_t>(2) * (heads + kv_heads) * d) {
    return false;
  }
  if (n_tokens == 0)
    return true;
  if (!prefill && n_tokens < 32) {
    hipLaunchKernelGGL((PrepareAttentionKernel<1>),
                       dim3(n_tokens, heads + kv_heads), dim3(kThreads), 0,
                       stream, packed, stride, q_gamma, k_gamma, q, gate,
                       k_cache, v_cache, heads, kv_heads, d, rotary_dim,
                       start_pos, theta, eps, rope);
  } else {
    hipLaunchKernelGGL((PrepareAttentionKernel<4>),
                       dim3(n_tokens, (heads + kv_heads + 3) / 4),
                       dim3(kThreads), 0, stream, packed, stride, q_gamma,
                       k_gamma, q, gate, k_cache, v_cache, heads, kv_heads, d,
                       rotary_dim, start_pos, theta, eps, rope);
  }
  return true;
}

void Rope(float* x, std::uint32_t n_tokens, std::uint32_t heads,
          std::uint32_t d, std::uint32_t rotary_dim,
          const std::uint32_t* start_pos, float theta, hipStream_t stream,
          const qwen::vision::DeviceRope* rope) {
  hipLaunchKernelGGL(RopeKernel, dim3(n_tokens), dim3(kThreads), 0, stream, x,
                     heads, d, rotary_dim, start_pos, theta, rope);
}

void StoreKv(const float* src, __half* cache, std::uint32_t n_tokens,
             std::uint32_t row_dim, const std::uint32_t* start_pos,
             hipStream_t stream) {
  hipLaunchKernelGGL(StoreKvKernel, dim3(n_tokens), dim3(kThreads), 0, stream,
                     src, cache, row_dim, start_pos);
}

void StoreRows(const float* src, float* dst, std::uint32_t n_tokens,
               std::uint32_t row_dim, const std::uint32_t* start_pos,
               std::uint32_t capacity, hipStream_t stream) {
  hipLaunchKernelGGL(StoreRowsKernel, dim3(n_tokens), dim3(kThreads), 0, stream,
                     src, dst, row_dim, start_pos, capacity);
}

void PoolIndexerBlocks(const float* raw_keys, const float* gamma,
                       __half* blocks, const std::uint32_t* first_block,
                       const std::uint32_t* start_pos, std::uint32_t n_tokens,
                       std::uint32_t grid_blocks, std::uint32_t ratio,
                       std::uint32_t dim, std::uint32_t rotary_dim, float theta,
                       float eps, std::uint32_t capacity, hipStream_t stream,
                       const qwen::vision::DeviceRope* rope) {
  if (grid_blocks == 0) {
    return;
  }
  hipLaunchKernelGGL(PoolBlocksKernel, dim3(grid_blocks), dim3(kThreads), 0,
                     stream, raw_keys, gamma, blocks, first_block, start_pos,
                     n_tokens, ratio, dim, rotary_dim, theta, eps, capacity,
                     rope);
}

void SelectBlocks(const float* q, const __half* blocks, std::uint32_t* mask,
                  float* scores, std::uint32_t n_tokens,
                  const std::uint32_t* start_pos, std::uint32_t first_token,
                  std::uint32_t heads, std::uint32_t dim, std::uint32_t ratio,
                  std::uint32_t budget, std::uint32_t mask_words,
                  std::uint32_t max_blocks, hipStream_t stream,
                  std::uint32_t live_blocks) {
  if (heads != kSelectHeads || dim != kSelectDim) {
    return;
  }
  // Graph grids are sized by max_blocks so a captured decode graph replays
  // at any position; blocks past the live range return at once. An eager
  // launch passes its live range, sparing the empty workgroups.
  const std::uint32_t grid_blocks =
      live_blocks != 0 ? std::min(live_blocks, max_blocks) : max_blocks;
  // Prompt passes (more than 8 rows) score on the matrix cores; decode and
  // draft verification keep SelectScoreKernel.
  if (n_tokens > 8) {
    auto* key_max = reinterpret_cast<std::uint32_t*>(
        scores + (static_cast<std::size_t>(n_tokens) * max_blocks));
    (void)hipMemsetAsync(key_max, 0, kSelectDim * sizeof(std::uint32_t),
                         stream);
    const dim3 wgrid(
        (n_tokens + kSelTok - 1) / kSelTok,
        (grid_blocks + (kSelKeys * kSelChunks) - 1) / (kSelKeys * kSelChunks));
    hipLaunchKernelGGL(SelectScoreWmmaKernel, wgrid, dim3(256), 0, stream, q,
                       blocks, scores, n_tokens, start_pos, first_token, ratio,
                       budget, max_blocks, grid_blocks, key_max);
    hipLaunchKernelGGL((SelectMarkKernel<kThreads, true>), dim3(n_tokens),
                       dim3(kThreads), 0, stream, mask, scores, start_pos,
                       first_token, ratio, budget, mask_words, max_blocks, q,
                       blocks, key_max);
    return;
  } else {
    const dim3 grid(n_tokens, (grid_blocks + kThreads - 1) / kThreads);
    hipLaunchKernelGGL(SelectScoreKernel, grid, dim3(kThreads), 0, stream, q,
                       blocks, scores, n_tokens, start_pos, first_token, ratio,
                       budget, max_blocks);
  }
  constexpr std::uint32_t kNarrowMarkThreads = 1024;
  const auto mark = n_tokens <= 4 ? SelectMarkKernel<kNarrowMarkThreads>
                                  : SelectMarkKernel<kThreads>;
  hipLaunchKernelGGL(mark, dim3(n_tokens),
                     dim3(n_tokens <= 4 ? kNarrowMarkThreads : kThreads), 0,
                     stream, mask, scores, start_pos, first_token, ratio,
                     budget, mask_words, max_blocks, nullptr, nullptr, nullptr);
}

void Attention(const float* q, const __half* k_cache, const __half* v_cache,
               const std::uint32_t* mask, std::uint32_t mask_words, float* out,
               float* partials, std::uint32_t splits, std::uint32_t n_tokens,
               const std::uint32_t* start_pos, std::uint32_t heads,
               std::uint32_t kv_heads, std::uint32_t d, std::uint32_t ratio,
               hipStream_t stream, std::uint32_t* lists, std::uint32_t* counts,
               std::uint32_t list_capacity, std::uint32_t dense_extent) {
  if (d != 256) {
    return;  // the kernel is written for the model's 256-wide heads
  }
  const std::uint32_t z = partials != nullptr ? std::max(splits, 1u) : 1u;
  if (ratio != 4 || mask == nullptr || lists == nullptr || counts == nullptr ||
      list_capacity == 0) {
    lists = nullptr;
    counts = nullptr;
    list_capacity = 0;
  }
  if (lists != nullptr) {
    // Compact each row's selection once; the attention blocks of every head
    // and split then read the list. Both launches read *start_pos on device.
    hipLaunchKernelGGL(CompactSelectionKernel, dim3(n_tokens), dim3(kThreads),
                       0, stream, mask, mask_words, start_pos, ratio, lists,
                       counts, list_capacity);
  }
  // Query heads sharing a KV head share each block's K/V loads. Two per
  // block keep enough blocks in flight for one or two rows; four suit wider
  // verification batches (measured at d32K/d128K).
  if ((heads / kv_heads) % 4 != 0) {
    return;
  }
  if (n_tokens <= 2) {
    hipLaunchKernelGGL((AttentionKernel<2>), dim3(heads / 2, n_tokens, z),
                       dim3(kThreads), 0, stream, q, k_cache, v_cache, mask,
                       mask_words, out, partials, start_pos, heads, kv_heads, d,
                       ratio, lists, counts, list_capacity, dense_extent);
  } else {
    hipLaunchKernelGGL((AttentionKernel<4>), dim3(heads / 4, n_tokens, z),
                       dim3(kThreads), 0, stream, q, k_cache, v_cache, mask,
                       mask_words, out, partials, start_pos, heads, kv_heads, d,
                       ratio, lists, counts, list_capacity, dense_extent);
  }
  if (z > 1) {
    hipLaunchKernelGGL(AttentionMergeKernel, dim3(heads, n_tokens),
                       dim3(kThreads), 0, stream, partials, out, heads, d, z);
  }
}

template<std::uint32_t kQueryHeads>
static void LaunchWmmaCausalAttention(
    const float* q, const float* gate, const __half* k_cache,
    const __half* v_cache, const std::uint32_t* mask, std::uint32_t mask_words,
    float* out, std::uint32_t n_tokens, std::uint32_t start_pos,
    hipStream_t stream, bool last_only) {
  constexpr std::uint32_t kGqa = kQueryHeads / kWmmaKvHeads;
  if (mask != nullptr) {
    constexpr std::uint32_t kPackedQueries = 4;
    const std::uint32_t first_group =
        last_only ? (n_tokens - 1) / kPackedQueries : 0;
    const dim3 grid(
        (n_tokens + kPackedQueries - 1) / kPackedQueries - first_group,
        kWmmaKvHeads);
    hipLaunchKernelGGL((WmmaCausalAttentionKernel<kPackedQueries, kWmmaKeys,
                                                  true, kQueryHeads>),
                       grid, dim3(kThreads), 0, stream, q, gate, k_cache,
                       v_cache, mask, mask_words, out, start_pos, n_tokens,
                       first_group);
    return;
  }
  const std::uint32_t first_group =
      last_only ? (n_tokens - 1) / kWmmaQueryRows : 0;
  const dim3 grid(
      (n_tokens + kWmmaQueryRows - 1) / kWmmaQueryRows - first_group,
      kWmmaKvHeads * (kGqa / kWmmaHeads));
  hipLaunchKernelGGL((WmmaCausalAttentionKernel<kWmmaQueryRows, kWmmaKeys,
                                                false, kQueryHeads>),
                     grid, dim3(kThreads), 0, stream, q, gate, k_cache, v_cache,
                     mask, mask_words, out, start_pos, n_tokens, first_group);
}

bool WmmaCausalAttention(const float* q, const float* gate,
                         const __half* k_cache, const __half* v_cache,
                         const std::uint32_t* mask, std::uint32_t mask_words,
                         float* out, std::uint32_t n_tokens,
                         std::uint32_t start_pos, std::uint32_t heads,
                         std::uint32_t kv_heads, std::uint32_t d,
                         std::uint32_t ratio, hipStream_t stream,
                         bool last_only) {
  // Flash-Next packs 24 query heads, Qwen4-35B-A3B 16, over two KV heads.
  if ((heads != 24 && heads != 16) || kv_heads != kWmmaKvHeads ||
      d != kWmmaHeadDim || ratio != kWmmaRatio || n_tokens == 0) {
    return false;
  }
  // mask_words is the model-wide mask stride; the union kernel's capacity is
  // bounded by this launch's causal extent, so a long-context model's stride
  // must not refuse the launch while the session's extent still fits.
  const std::uint32_t extent_words =
      ((start_pos + n_tokens + ratio - 1) / ratio + 31) / 32;
  if (mask != nullptr && extent_words > kWmmaMaxMaskWords) {
    return false;
  }
  if (heads == 24) {
    LaunchWmmaCausalAttention<24>(q, gate, k_cache, v_cache, mask, mask_words,
                                  out, n_tokens, start_pos, stream, last_only);
  } else {
    LaunchWmmaCausalAttention<16>(q, gate, k_cache, v_cache, mask, mask_words,
                                  out, n_tokens, start_pos, stream, last_only);
  }
  return true;
}

__global__ void ExpertCountsKernel(const std::int32_t* ids,
                                   std::uint32_t* counts, std::size_t slots) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < slots && ids[i] >= 0) {
    atomicAdd(counts + ids[i], 1u);
  }
}

void RouterTopK(const float* logits, std::uint32_t stride, std::int32_t* ids,
                float* weights, std::uint32_t n_tokens, std::uint32_t n_experts,
                std::uint32_t k, hipStream_t stream) {
  if (n_experts <= 512) {
    hipLaunchKernelGGL((RouterTopKKernel<512>), dim3(n_tokens), dim3(kThreads),
                       0, stream, logits, stride, ids, weights, n_experts, k);
  } else {
    hipLaunchKernelGGL((RouterTopKKernel<1024>), dim3(n_tokens), dim3(kThreads),
                       0, stream, logits, stride, ids, weights, n_experts, k);
  }
}

/// Counters of RouterFusedKernel, zero between launches.
struct RouterFusedState {
  unsigned done;    ///< projection blocks finished
  unsigned exited;  ///< selection blocks finished
};

/// A decode pass's router in one launch: SmallGemmKernel's rows (eight per
/// block) and then RouterTopKKernel's block per token, which waits for every
/// logit row. Each wave and block keeps its kernel's arithmetic.
template<WeightType type, unsigned tokens, bool kWhole>
__launch_bounds__(kThreads) __global__
    void RouterFusedKernel(const void* w, const float* x, float* logits,
                           std::uint32_t m, std::uint32_t k, std::int32_t* ids,
                           float* weights, std::uint32_t n_experts,
                           std::uint32_t top_k, RouterFusedState* st) {
  __shared__ float probs[1024];
  __shared__ float shared[32];
  __shared__ std::uint32_t chosen[32];
  __shared__ float chosen_p[32];
  constexpr std::uint32_t kRows = kThreads / 32;
  const std::uint32_t gemm_blocks = (m + kRows - 1) / kRows;
  if (blockIdx.x < gemm_blocks) {
    SmallGemmBody<type, tokens, false, kWhole>(blockIdx.x, 0, w, x, logits, m,
                                               k);
    FusedDone(&st->done);
    return;
  }
  FusedWait(&st->done, gemm_blocks);
  RouterTopKBody<512>(blockIdx.x - gemm_blocks, logits, m, ids, weights,
                      n_experts, top_k, probs, shared, chosen, chosen_p);
  __syncthreads();
  if (threadIdx.x == 0 &&
      __hip_atomic_fetch_add(&st->exited, 1u, __ATOMIC_ACQ_REL,
                             __HIP_MEMORY_SCOPE_AGENT) == tokens - 1) {
    FusedClear(&st->done);
    FusedClear(&st->exited);
  }
}

std::size_t RouterFusedStateBytes() {
  return sizeof(RouterFusedState);
}

namespace {

template<WeightType type, unsigned tokens>
void LaunchRouterFused(const void* w, const float* x, float* logits,
                       std::uint32_t m, std::uint32_t k, std::int32_t* ids,
                       float* weights, std::uint32_t n_experts,
                       std::uint32_t top_k, void* state, hipStream_t stream) {
  constexpr std::uint32_t kRows = kThreads / 32;
  const bool whole = (reinterpret_cast<std::uintptr_t>(w) |
                      reinterpret_cast<std::uintptr_t>(x)) %
                             16 ==
                         0 &&
                     k % (32 * 4 * 4) == 0;
  const dim3 grid((m + kRows - 1) / kRows + tokens);
  const auto st = static_cast<RouterFusedState*>(state);
  if (whole) {
    hipLaunchKernelGGL((RouterFusedKernel<type, tokens, true>), grid,
                       dim3(kThreads), 0, stream, w, x, logits, m, k, ids,
                       weights, n_experts, top_k, st);
  } else {
    hipLaunchKernelGGL((RouterFusedKernel<type, tokens, false>), grid,
                       dim3(kThreads), 0, stream, w, x, logits, m, k, ids,
                       weights, n_experts, top_k, st);
  }
}

template<WeightType type>
void RouterFusedForType(const void* w, const float* x, float* logits,
                        std::uint32_t tokens, std::uint32_t m, std::uint32_t k,
                        std::int32_t* ids, float* weights,
                        std::uint32_t n_experts, std::uint32_t top_k,
                        void* state, hipStream_t stream) {
  switch (tokens) {
#define GUFO_ROUTER_FUSED(n)                                            \
  case n:                                                               \
    return LaunchRouterFused<type, n>(w, x, logits, m, k, ids, weights, \
                                      n_experts, top_k, state, stream)
    GUFO_ROUTER_FUSED(1);
    GUFO_ROUTER_FUSED(2);
    GUFO_ROUTER_FUSED(3);
    GUFO_ROUTER_FUSED(4);
    GUFO_ROUTER_FUSED(5);
    GUFO_ROUTER_FUSED(6);
    GUFO_ROUTER_FUSED(7);
    GUFO_ROUTER_FUSED(8);
#undef GUFO_ROUTER_FUSED
    default:
      throw std::logic_error("fused router requires 1-8 token rows");
  }
}

}  // namespace

bool RouterFused(const void* w, WeightType type, const float* x, float* logits,
                 std::uint32_t tokens, std::uint32_t m, std::uint32_t k,
                 std::int32_t* ids, float* weights, std::uint32_t n_experts,
                 std::uint32_t top_k, void* state, hipStream_t stream) {
  if (state == nullptr || tokens == 0 || tokens > 8 || n_experts > 512 ||
      top_k > 32 || m <= n_experts) {
    return false;
  }
  switch (type) {
    case WeightType::kF32:
      RouterFusedForType<WeightType::kF32>(w, x, logits, tokens, m, k, ids,
                                           weights, n_experts, top_k, state,
                                           stream);
      return true;
    case WeightType::kF16:
      RouterFusedForType<WeightType::kF16>(w, x, logits, tokens, m, k, ids,
                                           weights, n_experts, top_k, state,
                                           stream);
      return true;
    case WeightType::kBF16:
      RouterFusedForType<WeightType::kBF16>(w, x, logits, tokens, m, k, ids,
                                            weights, n_experts, top_k, state,
                                            stream);
      return true;
    default:
      return false;
  }
}

void ExpertCounts(const std::int32_t* ids, std::uint32_t* counts,
                  std::uint32_t n_tokens, std::uint32_t n_experts,
                  std::uint32_t k, hipStream_t stream) {
  (void)hipMemsetAsync(counts, 0, n_experts * sizeof(std::uint32_t), stream);
  const std::size_t slots = static_cast<std::size_t>(n_tokens) * k;
  hipLaunchKernelGGL(ExpertCountsKernel, dim3(Blocks(slots)), dim3(kThreads), 0,
                     stream, ids, counts, slots);
}

/// One block: the busiest expert's count also picks the assignment target, so
/// the moved rows land in a bucket that is already resident.
__global__ void MoeSkipTailKernel(std::int32_t* ids, float* weights,
                                  const std::uint32_t* counts,
                                  std::uint32_t slots,
                                  std::uint32_t n_experts) {
  __shared__ std::uint32_t threshold;
  __shared__ std::int32_t busiest;
  if (threadIdx.x == 0) {
    std::uint32_t top = 0;
    std::int32_t expert = 0;
    for (std::uint32_t e = 0; e < n_experts; ++e) {
      if (counts[e] > top) {
        top = counts[e];
        expert = static_cast<std::int32_t>(e);
      }
    }
    threshold = top / 10;
    busiest = expert;
  }
  __syncthreads();
  for (std::uint32_t i = threadIdx.x; i < slots; i += blockDim.x) {
    const std::int32_t e = ids[i];
    if (e >= 0 && static_cast<std::uint32_t>(e) < n_experts &&
        counts[e] < threshold) {
      ids[i] = busiest;
      weights[i] = 0.0F;
    }
  }
}

void MoeSkipTail(std::int32_t* ids, float* weights, const std::uint32_t* counts,
                 std::uint32_t n_tokens, std::uint32_t n_experts,
                 std::uint32_t k, hipStream_t stream) {
  const std::uint32_t slots = n_tokens * k;
  if (slots == 0 || n_experts == 0) {
    return;
  }
  hipLaunchKernelGGL(MoeSkipTailKernel, dim3(1), dim3(kThreads), 0, stream, ids,
                     weights, counts, slots, n_experts);
}

void MoeEpilogue(const float* expert_out, const float* weights,
                 const float* shared, const float* gate,
                 std::uint32_t gate_stride, float* out, std::uint32_t n_tokens,
                 std::uint32_t k, std::uint32_t dim, hipStream_t stream) {
  hipLaunchKernelGGL(MoeEpilogueKernel, dim3(Blocks(dim), n_tokens),
                     dim3(kThreads), 0, stream, expert_out, weights, shared,
                     gate, gate_stride, out, k, dim);
}

void MoeEpilogueVec4(const float* expert_out, const float* weights,
                     const float* shared, const float* gate,
                     std::uint32_t gate_stride, float* out,
                     std::uint32_t n_tokens, std::uint32_t k, std::uint32_t dim,
                     hipStream_t stream) {
  if (dim % 4 != 0) {
    MoeEpilogue(expert_out, weights, shared, gate, gate_stride, out, n_tokens,
                k, dim, stream);
    return;
  }
  hipLaunchKernelGGL(MoeEpilogueVec4Kernel<float>,
                     dim3(Blocks(dim / 4), n_tokens), dim3(kThreads), 0, stream,
                     expert_out, weights, shared, gate, gate_stride, out, k,
                     dim);
}

void MoeEpilogueVec4F16(const __half* expert_out, const float* weights,
                        const float* shared, const float* gate,
                        std::uint32_t gate_stride, float* out,
                        std::uint32_t n_tokens, std::uint32_t k,
                        std::uint32_t dim, hipStream_t stream,
                        std::size_t expert_stride) {
  hipLaunchKernelGGL(MoeEpilogueVec4Kernel<__half>,
                     dim3(Blocks(dim / 4), n_tokens), dim3(kThreads), 0, stream,
                     expert_out, weights, shared, gate, gate_stride, out, k,
                     dim, expert_stride != 0 ? expert_stride : dim);
}

void MtpHidden(const float* base, const float* alt, const std::int32_t* row,
               float* dst, std::uint32_t n_tokens, std::uint32_t width,
               hipStream_t stream) {
  hipLaunchKernelGGL(MtpHiddenKernel, dim3(n_tokens), dim3(kThreads), 0, stream,
                     base, alt, row, dst, width);
}

/// Fused MtpHidden row-select + RMS-norm (groups = 1) over kMtpHiddenNormDim.
/// Reproduces RmsNormKernel's strided sum, BlockSum<true> reduction and
/// rsqrtf scaling bit for bit so the MTP predictor sees the same hidden input
/// it would after MtpHidden + RmsNormRows, minus the intermediate copy.
__global__ void MtpHiddenNormKernel(const float* base, const float* alt,
                                    const std::int32_t* row, const float* gamma,
                                    float* dst, float eps) {
  __shared__ float shared[32];
  const std::uint32_t t = blockIdx.x;
  constexpr std::uint32_t dim = kMtpHiddenNormDim;
  const float* src = *row < 0 ? alt + t * dim : base + (*row + t) * dim;
  float* out = dst + t * dim;
  float ss = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < dim; i += blockDim.x)
    ss += src[i] * src[i];
  ss = BlockSum<true>(ss, shared);
  const float scale = rsqrtf(ss / dim + eps);
  for (std::uint32_t i = threadIdx.x; i < dim; i += blockDim.x)
    out[i] = src[i] * scale * gamma[i];
}

void MtpHiddenNorm(const float* base, const float* alt, const std::int32_t* row,
                   const float* gamma, float* dst, std::uint32_t n_tokens,
                   float eps, hipStream_t stream) {
  hipLaunchKernelGGL(MtpHiddenNormKernel, dim3(n_tokens), dim3(kThreads), 0,
                     stream, base, alt, row, gamma, dst, eps);
}

void MtpAddEmbedding(const float* embedding, float* residual,
                     std::uint32_t n_tokens, std::uint32_t hidden,
                     std::uint32_t streams, hipStream_t stream) {
  hipLaunchKernelGGL(MtpAddEmbeddingKernel, dim3(n_tokens), dim3(kThreads), 0,
                     stream, embedding, residual, hidden, streams);
}

/// One block: the softmax probability of the argmax row[0] names, written
/// as float bits into row[1]. Nonfinite logits contribute nothing.
__launch_bounds__(1024) __global__
    void ArgmaxConfidenceKernel(const float* logits, std::int32_t* row,
                                std::uint32_t vocab) {
  __shared__ float partial[32];
  const float top = logits[row[0]];
  float sum = 0.0F;
  // One block reads the whole row: issue a thread's next 16 loads together,
  // then add them in the same order. One load per step waited on memory
  // latency: 23 us over the draft head's 99,328 logits (now 9 us) and 48 us
  // over the full head (now 14 us), with the same sums.
  constexpr std::uint32_t kBatch = 16;
  std::uint32_t i = threadIdx.x;
  for (; i + (kBatch - 1) * blockDim.x < vocab; i += kBatch * blockDim.x) {
    float l[kBatch];
#pragma unroll
    for (std::uint32_t k = 0; k < kBatch; ++k)
      l[k] = logits[i + k * blockDim.x];
#pragma unroll
    for (std::uint32_t k = 0; k < kBatch; ++k)
      if (isfinite(l[k]))
        sum += __expf(l[k] - top);
  }
  for (; i < vocab; i += blockDim.x) {
    const float l = logits[i];
    if (isfinite(l))
      sum += __expf(l - top);
  }
  sum = WaveSum(sum);
  if ((threadIdx.x & 31U) == 0)
    partial[threadIdx.x >> 5U] = sum;
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = 0.0F;
    for (unsigned w = 0; w < blockDim.x / 32U; ++w)
      total += partial[w];
    const float p = isfinite(top) && total > 0.0F ? 1.0F / total : 0.0F;
    row[1] = __float_as_int(p);
  }
}

void ArgmaxConfidence(const float* logits, std::int32_t* row,
                      std::uint32_t vocab, hipStream_t stream) {
  hipLaunchKernelGGL(ArgmaxConfidenceKernel, dim3(1), dim3(1024), 0, stream,
                     logits, row, vocab);
}

void Argmax(const float* logits, ArgmaxCandidate* scratch, std::int32_t* out,
            std::uint32_t n_tokens, std::uint32_t vocab, hipStream_t stream) {
  hipLaunchKernelGGL(ArgmaxPartialKernel, dim3(kArgmaxParts, n_tokens),
                     dim3(kThreads), 0, stream, logits, scratch, vocab);
  hipLaunchKernelGGL(ArgmaxFinishKernel, dim3(n_tokens), dim3(kThreads), 0,
                     stream, logits, scratch, out, vocab);
}

__global__ void MaskDraftLogitsKernel(float* logits, const std::int32_t* table,
                                      std::uint32_t n) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n && table[i] < 0)
    logits[i] = -INFINITY;
}

void MaskDraftLogits(float* logits, const std::int32_t* table, std::uint32_t n,
                     hipStream_t stream) {
  hipLaunchKernelGGL(MaskDraftLogitsKernel, dim3(Blocks(n)), dim3(kThreads), 0,
                     stream, logits, table, n);
}

__global__ void GatherDraftLogitsKernel(float* logits,
                                        const std::int32_t* table,
                                        std::uint32_t prefix, std::uint32_t n) {
  // One block: every read finishes before any write, so the table rows can
  // overwrite the logits they are gathered from.
  const std::uint32_t i = threadIdx.x;
  float value = -INFINITY;
  if (i < n && table[i] >= 0)
    value = logits[table[i]];
  __syncthreads();
  if (i < n)
    logits[prefix + i] = value;
}

void GatherDraftLogits(float* logits, const std::int32_t* table,
                       std::uint32_t prefix, std::uint32_t n,
                       hipStream_t stream) {
  hipLaunchKernelGGL(GatherDraftLogitsKernel, dim3(1), dim3(n), 0, stream,
                     logits, table, prefix, n);
}

__global__ void ScatterLogitsKernel(float* logits, const std::uint32_t* ids,
                                    const float* scores, std::uint32_t n) {
  const std::uint32_t i = threadIdx.x;
  if (i < n)
    logits[ids[i]] = scores[i];
}

void ScatterLogits(float* logits, const std::uint32_t* ids, const float* scores,
                   std::uint32_t n, hipStream_t stream) {
  hipLaunchKernelGGL(ScatterLogitsKernel, dim3(1), dim3(n), 0, stream, logits,
                     ids, scores, n);
}

// ScreenHead seals its rescored rows: every other row still holds its 2-bit
// proxy value, which must not outrank an exact score downstream. The cap sits
// one below the smallest rescore, so no tie can displace a screened row.
__global__ void ScreenCapKernel(const float* __restrict__ scores,
                                std::uint32_t n, float* __restrict__ cap) {
  __shared__ float shared[kThreads];
  float v = threadIdx.x < n ? scores[threadIdx.x] : INFINITY;
  for (unsigned s = kThreads / 2; s > 0; s >>= 1) {
    shared[threadIdx.x] = v;
    __syncthreads();
    if (threadIdx.x < s) {
      v = fminf(v, shared[threadIdx.x + s]);
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    *cap = v - 1.0F;
  }
}

__global__ void CapLogitsKernel(float* __restrict__ logits,
                                const float* __restrict__ cap,
                                std::uint32_t n) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n && logits[i] > *cap) {
    logits[i] = *cap;
  }
}

void ScreenCap(const float* scores, std::uint32_t n, float* cap,
               hipStream_t stream) {
  hipLaunchKernelGGL(ScreenCapKernel, dim3(1), dim3(kThreads), 0, stream,
                     scores, n, cap);
}

void CapLogits(float* logits, std::uint32_t n, const float* cap,
               hipStream_t stream) {
  hipLaunchKernelGGL(CapLogitsKernel, dim3(Blocks(n)), dim3(kThreads), 0,
                     stream, logits, cap, n);
}

__global__ void RemapDraftIdsKernel(std::uint32_t* ids, std::uint32_t n,
                                    std::uint32_t prefix,
                                    const std::int32_t* table,
                                    std::uint32_t table_rows) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n || ids[i] < prefix)
    return;
  // A row past the table reads as an empty slot (-1), not past the table.
  const std::uint32_t row = ids[i] - prefix;
  ids[i] =
      row < table_rows ? static_cast<std::uint32_t>(table[row]) : UINT32_MAX;
}

void RemapDraftIds(std::uint32_t* ids, std::uint32_t n, std::uint32_t prefix,
                   const std::int32_t* table, std::uint32_t table_rows,
                   hipStream_t stream) {
  hipLaunchKernelGGL(RemapDraftIdsKernel, dim3(Blocks(n)), dim3(kThreads), 0,
                     stream, ids, n, prefix, table, table_rows);
}

void PenalizedArgmax(const float* logits, GreedyPenaltyRows penalties,
                     float repeat, float frequency, float presence,
                     PenaltyArgmaxCandidate* partial, ArgmaxCandidate* out,
                     std::uint32_t rows, std::uint32_t vocab,
                     hipStream_t stream) {
  if (rows == 0 || rows > 7 || vocab == 0)
    throw std::invalid_argument("invalid penalty argmax shape");
  PenaltyArgmaxPartialKernel<<<dim3(kArgmaxParts, rows), kThreads, 0, stream>>>(
      logits, penalties, repeat, frequency, presence, partial, vocab);
  PenaltyArgmaxFinishKernel<<<rows, kThreads, 0, stream>>>(logits, partial, out,
                                                           vocab);
}

void GatherArgmaxCandidates(const float* logits, const std::uint32_t* ids,
                            ArgmaxCandidate* out, std::uint32_t rows,
                            std::uint32_t vocab, hipStream_t stream) {
  hipLaunchKernelGGL(GatherArgmaxCandidatesKernel, dim3(Blocks(rows)),
                     dim3(kThreads), 0, stream, logits, ids, out, rows, vocab);
}

template<unsigned Keep>
void SelectMtpCandidates(const float* logits, std::uint32_t* ids,
                         std::uint32_t* scratch_ids, float* scores,
                         std::uint32_t vocab, hipStream_t stream) {
  if (logits == nullptr || ids == nullptr || scratch_ids == nullptr ||
      vocab == 0) {
    throw std::invalid_argument("invalid MTP candidate selection");
  }
  const auto tiles = [](std::uint32_t n) {
    return 1U + (n - 1U) / kMtpCandidateTile;
  };
  unsigned passes = 1;
  for (auto size = vocab; size > kMtpCandidateTile; size = tiles(size) * Keep) {
    ++passes;
  }
  // Choose the first buffer so the final pass always lands in `ids`.
  auto* destination = passes % 2 != 0 ? ids : scratch_ids;
  const std::uint32_t* source = nullptr;
  auto size = vocab;
  for (;;) {
    const auto blocks = tiles(size);
    hipLaunchKernelGGL((MtpCandidateTileKernel<Keep>), dim3(blocks),
                       dim3(kThreads), 0, stream, logits, source, destination,
                       blocks == 1 ? scores : nullptr, size, vocab);
    if (blocks == 1) {
      break;
    }
    size = blocks * Keep;
    source = destination;
    destination = destination == ids ? scratch_ids : ids;
  }
}

std::uint32_t MtpCandidateWorkspaceSize(std::uint32_t vocab) {
  const auto tiles = (vocab + 1023) / 1024;
  return (tiles > 2 ? tiles : 2) * kMtpCandidates;
}

void MtpTopCandidates(const float* logits, std::uint32_t* ids,
                      std::uint32_t* scratch_ids, float* scores,
                      std::uint32_t vocab, hipStream_t stream) {
  if (scores == nullptr)
    throw std::invalid_argument("invalid MTP candidate scores");
  SelectMtpCandidates<kMtpCandidates>(logits, ids, scratch_ids, scores, vocab,
                                      stream);
}

// Loop adapter (loop_adapter.hpp): elementwise helpers around the F32 GEMMs
// the executor already runs. Grids cover n tokens so every launch is
// graph-safe.

/// Entry norm fused into the packed entry GEMM input. Per (token, stream):
/// cat[t][0:hc] = GroupedNorm(m_prev) rescaled by the anchor's stream RMS,
/// cat[t][hc:2hc] = GroupedNorm(anchor) (reference.cpp LoopEntry). Blocks are
/// (token, stream) pairs; every column of one stream is covered once.
__global__ void LoopEntryNormKernel(const float* m_prev, const float* norm_s,
                                    const float* anchor, const float* norm_a,
                                    float* cat, float* scale,
                                    std::uint32_t hc_dim, std::uint32_t streams,
                                    float eps, std::uint32_t s_hat_rms_match) {
  const std::uint32_t stream = blockIdx.x % streams;
  const std::uint32_t t = blockIdx.x / streams;
  const std::uint32_t dim = hc_dim / streams;
  const float* mrow =
      m_prev + std::size_t{t} * hc_dim + std::size_t{stream} * dim;
  const float* arow =
      anchor + std::size_t{t} * hc_dim + std::size_t{stream} * dim;
  const float* w = norm_s + std::size_t{stream} * dim;
  float msq = 0.0F;
  float asq = 0.0F;
  float wsq = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    msq += mrow[i] * mrow[i];
    asq += arow[i] * arow[i];
    wsq += mrow[i] * w[i] * mrow[i] * w[i];
  }
  __shared__ float partials[3][kThreads];
  partials[0][threadIdx.x] = msq;
  partials[1][threadIdx.x] = asq;
  partials[2][threadIdx.x] = wsq;
  __syncthreads();
  for (unsigned stride = kThreads / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      partials[0][threadIdx.x] += partials[0][threadIdx.x + stride];
      partials[1][threadIdx.x] += partials[1][threadIdx.x + stride];
      partials[2][threadIdx.x] += partials[2][threadIdx.x + stride];
    }
    __syncthreads();
  }
  const float mean_m = partials[0][0] / static_cast<float>(dim);
  const float mean_a = partials[1][0] / static_cast<float>(dim);
  const float m_norm = 1.0F / sqrtf(mean_m + eps);
  const float a_rms = sqrtf(mean_a + eps);
  const float a_norm = 1.0F / a_rms;
  if (threadIdx.x == 0) {
    // s_hat scale: the anchor's stream RMS ("mul_ref_rms"), or that RMS
    // divided by the normed row's own RMS ("rms_match").
    float s = a_rms;
    if (s_hat_rms_match != 0) {
      const float ns_rms = sqrtf(
          m_norm * m_norm * (partials[2][0] / static_cast<float>(dim)) + eps);
      s = ns_rms > 0.0F ? a_rms / ns_rms : 0.0F;
    }
    scale[std::size_t{t} * streams + stream] = s;
  }
  float* mout = cat + std::size_t{t} * 2 * hc_dim + std::size_t{stream} * dim;
  float* aout = mout + hc_dim;
  for (std::uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    mout[i] = mrow[i] * m_norm * w[i];
    aout[i] = arow[i] * a_norm * norm_a[std::size_t{stream} * dim + i];
  }
}

void LoopEntryNorm(const float* m_prev, const float* norm_s,
                   const float* anchor, const float* norm_a, float* cat,
                   float* scale, std::uint32_t n, std::uint32_t hc_dim,
                   std::uint32_t streams, float eps,
                   std::uint32_t s_hat_rms_match, hipStream_t stream) {
  hipLaunchKernelGGL(LoopEntryNormKernel, dim3(n * streams), dim3(kThreads), 0,
                     stream, m_prev, norm_s, anchor, norm_a, cat, scale, hc_dim,
                     streams, eps, s_hat_rms_match);
}

__global__ void LoopRankGateKernel(float* y, const float* gates,
                                   std::uint32_t pass, std::uint32_t n) {
  const std::uint32_t rank = LoopAdapter::kLoraRank;
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i >= std::size_t{n} * rank) {
    return;
  }
  // Static coda pairs carry no gates and are applied on pass 0.
  const float gate = gates == nullptr || pass == 0
                         ? 1.0F
                         : gates[(pass - 1) * rank + i % rank];
  y[i] *= gate * 2.0F;  // lora_alpha / lora_rank
}

void LoopRankGate(float* y, const float* gates, std::uint32_t pass,
                  std::uint32_t n, hipStream_t stream) {
  const std::size_t count = std::size_t{n} * LoopAdapter::kLoraRank;
  hipLaunchKernelGGL(LoopRankGateKernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, y, gates, pass, n);
}

__global__ void LoopAddIntoKernel(float* dst, const float* src, std::uint32_t n,
                                  std::uint32_t rows,
                                  std::uint32_t dst_row_stride) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i >= std::size_t{n} * rows) {
    return;
  }
  dst[(i / rows) * dst_row_stride + i % rows] += src[i];
}

void LoopAddInto(float* dst, const float* src, std::uint32_t n,
                 std::uint32_t rows, std::uint32_t dst_row_stride,
                 hipStream_t stream) {
  const std::size_t count = std::size_t{n} * rows;
  hipLaunchKernelGGL(LoopAddIntoKernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, dst, src, n, rows, dst_row_stride);
}

__global__ void LoopEntryOutKernel(const float* anchor, const float* ns,
                                   const float* delta, const float* scale,
                                   const float* gs, const float* gm, float* out,
                                   std::uint32_t n, std::uint32_t hc_dim,
                                   std::uint32_t streams, std::uint32_t pass) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i >= std::size_t{n} * hc_dim) {
    return;
  }
  const std::uint32_t t = i / hc_dim;
  const std::uint32_t d = i % hc_dim;
  // `ns` is cat's plain normed m_prev half (row stride 2 * hc_dim); the
  // per-(token, stream) scale turns it into the s_hat combine term.
  const float s_hat = ns[std::size_t{t} * 2 * hc_dim + d] *
                      scale[std::size_t{t} * streams + d / (hc_dim / streams)];
  out[i] = anchor[i] +
           gs[std::size_t{pass - 1} * hc_dim + d] * (s_hat - anchor[i]) +
           gm[std::size_t{pass - 1} * hc_dim + d] * delta[i];
}

void LoopEntryOut(const float* anchor, const float* ns, const float* delta,
                  const float* scale, const float* gs, const float* gm,
                  float* out, std::uint32_t n, std::uint32_t hc_dim,
                  std::uint32_t streams, std::uint32_t pass,
                  hipStream_t stream) {
  const std::size_t count = std::size_t{n} * hc_dim;
  hipLaunchKernelGGL(LoopEntryOutKernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, anchor, ns, delta, scale, gs, gm, out, n, hc_dim,
                     streams, pass);
}

/// RMS-matches each (token, stream) row of `dst` to `ref` in place (trainer
/// rms_match: scale = rms(ref) / rms(dst), both floored by eps).
__global__ void LoopRmsMatchKernel(float* dst, const float* ref,
                                   std::uint32_t hc_dim, std::uint32_t streams,
                                   float eps) {
  const std::uint32_t stream = blockIdx.x % streams;
  const std::uint32_t t = blockIdx.x / streams;
  const std::uint32_t dim = hc_dim / streams;
  float* drow = dst + std::size_t{t} * hc_dim + std::size_t{stream} * dim;
  const float* rrow = ref + std::size_t{t} * hc_dim + std::size_t{stream} * dim;
  float dsq = 0.0F;
  float rsq = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    dsq += drow[i] * drow[i];
    rsq += rrow[i] * rrow[i];
  }
  __shared__ float partials[2][kThreads];
  partials[0][threadIdx.x] = dsq;
  partials[1][threadIdx.x] = rsq;
  __syncthreads();
  for (unsigned stride = kThreads / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      partials[0][threadIdx.x] += partials[0][threadIdx.x + stride];
      partials[1][threadIdx.x] += partials[1][threadIdx.x + stride];
    }
    __syncthreads();
  }
  const float d_rms = sqrtf(partials[0][0] / static_cast<float>(dim) + eps);
  const float r_rms = sqrtf(partials[1][0] / static_cast<float>(dim) + eps);
  const float scale = d_rms > 0.0F ? r_rms / d_rms : 0.0F;
  for (std::uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    drow[i] *= scale;
  }
}

void LoopRmsMatch(float* dst, const float* ref, std::uint32_t n,
                  std::uint32_t hc_dim, std::uint32_t streams, float eps,
                  hipStream_t stream) {
  hipLaunchKernelGGL(LoopRmsMatchKernel, dim3(n * streams), dim3(kThreads), 0,
                     stream, dst, ref, hc_dim, streams, eps);
}

__global__ void LoopMixerOutKernel(const float* x, const float* delta,
                                   const float* g, const float* dk, float* out,
                                   std::uint32_t n, std::uint32_t step,
                                   std::uint32_t hc_dim,
                                   std::uint32_t core_steps,
                                   std::uint32_t pass) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i >= std::size_t{n} * hc_dim) {
    return;
  }
  const std::size_t base =
      std::size_t{pass - 1} * core_steps * hc_dim + std::size_t{step} * hc_dim;
  const std::uint32_t d = i % hc_dim;
  out[i] = x[i] * (1.0F + dk[base + d]) + g[base + d] * delta[i];
}

void LoopMixerOut(const float* x, const float* delta, const float* g,
                  const float* dk, float* out, std::uint32_t n,
                  std::uint32_t step, std::uint32_t hc_dim,
                  std::uint32_t core_steps, std::uint32_t pass,
                  hipStream_t stream) {
  const std::size_t count = std::size_t{n} * hc_dim;
  hipLaunchKernelGGL(LoopMixerOutKernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, x, delta, g, dk, out, n, step, hc_dim, core_steps,
                     pass);
}

__global__ void LoopCopyRowsKernel(const float* src, float* dst,
                                   std::uint32_t n, std::uint32_t hc_dim) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < std::size_t{n} * hc_dim) {
    dst[i] = src[i];
  }
}

void LoopCopyRows(const float* src, float* dst, std::uint32_t n,
                  std::uint32_t hc_dim, hipStream_t stream) {
  const std::size_t count = std::size_t{n} * hc_dim;
  hipLaunchKernelGGL(LoopCopyRowsKernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, src, dst, n, hc_dim);
}

// Loop4-HC v3.0 (loop4hc.hpp): depth attention over x plus the previous
// passes' rows of the same layer. One block per (token, stream); thread j
// owns query/key column j (the query dim is 64). Candidate 0 is x itself;
// candidates 1..num_prev are RMS-matched taps. Every thread walks the whole
// row, so per-candidate sums of squares are exact and identical.

__global__ void Loop4BridgeKernel(
    const float* x, const float* taps, float* cat, float* tilde,
    std::uint32_t cat_stride, std::uint32_t num_prev, std::uint32_t slot_stride,
    const float* q_proj, const float* k_proj, const float* q_horizon,
    const float* slot_bias, const float* norm, const float* norm2,
    std::uint32_t hc_dim, std::uint32_t streams, float eps) {
  const std::uint32_t stream = blockIdx.x % streams;
  const std::uint32_t t = blockIdx.x / streams;
  const std::uint32_t dim = hc_dim / streams;
  const std::uint32_t qd = 64;
  const std::uint32_t k = num_prev + 1;  // candidates, at most 4
  const float* xrow = x + std::size_t{t} * hc_dim + std::size_t{stream} * dim;
  const float* q_w = q_proj + std::size_t{stream} * dim * qd;
  const float* k_w = k_proj + std::size_t{stream} * dim * qd;
  __shared__ float sh_k[4][64];
  __shared__ float sh_q[64];
  __shared__ float red[64];
  float qj = 0.0F;
  float kcol[4] = {0.0F, 0.0F, 0.0F, 0.0F};
  float rms[4] = {0.0F, 0.0F, 0.0F, 0.0F};
  for (std::uint32_t i = 0; i < dim; ++i) {
    const float v = xrow[i];
    rms[0] += v * v;
    qj += v * q_w[std::size_t{i} * qd + threadIdx.x];
    kcol[0] += v * k_w[std::size_t{i} * qd + threadIdx.x];
  }
  for (std::uint32_t l = 0; l < num_prev; ++l) {
    const float* crow = taps + std::size_t{l} * slot_stride +
                        std::size_t{t} * hc_dim + std::size_t{stream} * dim;
    for (std::uint32_t i = 0; i < dim; ++i) {
      const float v = crow[i];
      rms[l + 1] += v * v;
      kcol[l + 1] += v * k_w[std::size_t{i} * qd + threadIdx.x];
    }
  }
  for (std::uint32_t l = 0; l < k; ++l) {
    rms[l] = sqrtf(rms[l] / static_cast<float>(dim) + eps);
    const float inv = rms[l] > 0.0F ? 1.0F / rms[l] : 0.0F;
    sh_k[l][threadIdx.x] = kcol[l] * inv;
  }
  sh_q[threadIdx.x] = qj / (rms[0] > 0.0F ? rms[0] : 1.0F) +
                      q_horizon[std::size_t{stream} * qd + threadIdx.x];
  __syncthreads();
  // Logits and softmax: every thread runs the same reduction, so the
  // results are bit-identical across the block.
  float logits[4];
  float max_logit = -INFINITY;
  for (std::uint32_t l = 0; l < k; ++l) {
    float dot = 0.0F;
    for (std::uint32_t j = 0; j < qd; ++j) {
      dot += sh_q[j] * sh_k[l][j];
    }
    logits[l] = dot / 8.0F + slot_bias[std::size_t{l} * streams + stream];
    max_logit = fmaxf(max_logit, logits[l]);
  }
  float denom = 0.0F;
  for (std::uint32_t l = 0; l < k; ++l) {
    logits[l] = expf(logits[l] - max_logit);
    denom += logits[l];
  }
  for (std::uint32_t l = 0; l < k; ++l) {
    logits[l] /= denom;
  }
  // Blend: candidate 0 is x itself, later ones RMS-matched to x.
  float* trow = tilde + std::size_t{t} * hc_dim + std::size_t{stream} * dim;
  float stsq = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    float v = logits[0] * xrow[i];
    for (std::uint32_t l = 0; l < num_prev; ++l) {
      const float* crow = taps + std::size_t{l} * slot_stride +
                          std::size_t{t} * hc_dim + std::size_t{stream} * dim;
      const float match = rms[l + 1] > 0.0F ? rms[0] / rms[l + 1] : 0.0F;
      v += logits[l + 1] * crow[i] * match;
    }
    trow[i] = v;
    stsq += v * v;
  }
  red[threadIdx.x] = stsq;
  __syncthreads();
  for (unsigned stride = 32; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      red[threadIdx.x] += red[threadIdx.x + stride];
    }
    __syncthreads();
  }
  const float st_rms = sqrtf(red[0] / static_cast<float>(dim) + eps);
  const float st_inv = st_rms > 0.0F ? 1.0F / st_rms : 0.0F;
  const float x_inv = rms[0] > 0.0F ? 1.0F / rms[0] : 0.0F;
  const float* normrow = norm + std::size_t{stream} * dim;
  float* catrow = cat + std::size_t{t} * cat_stride + std::size_t{stream} * dim;
  for (std::uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    catrow[i] = trow[i] * st_inv * normrow[i];
  }
  if (norm2 != nullptr) {
    // The entry packs its second normed half after the first.
    const float* norm2row = norm2 + std::size_t{stream} * dim;
    float* na = catrow + hc_dim;
    for (std::uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
      na[i] = xrow[i] * x_inv * norm2row[i];
    }
  }
}

void Loop4Bridge(const float* x, const float* taps, float* cat, float* tilde,
                 std::uint32_t cat_stride, std::uint32_t num_prev,
                 std::uint32_t slot_stride, const float* q_proj,
                 const float* k_proj, const float* q_horizon,
                 const float* slot_bias, const float* norm, const float* norm2,
                 std::uint32_t n, std::uint32_t hc_dim, std::uint32_t streams,
                 float eps, hipStream_t stream) {
  hipLaunchKernelGGL(Loop4BridgeKernel, dim3(n * streams), dim3(64), 0, stream,
                     x, taps, cat, tilde, cat_stride, num_prev, slot_stride,
                     q_proj, k_proj, q_horizon, slot_bias, norm, norm2, hc_dim,
                     streams, eps);
}

__global__ void Loop4OutKernel(const float* x, const float* tilde,
                               const float* delta, const float* g1,
                               const float* g2, float* out,
                               std::uint32_t hc_dim, std::uint32_t streams) {
  const std::uint32_t stream = blockIdx.x % streams;
  const std::uint32_t t = blockIdx.x / streams;
  const std::uint32_t dim = hc_dim / streams;
  const std::size_t base = std::size_t{t} * hc_dim + std::size_t{stream} * dim;
  const float* g1row = g1 + std::size_t{stream} * dim;
  const float* g2row = g2 + std::size_t{stream} * dim;
  for (std::uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    out[base + i] = x[base + i] + g1row[i] * (tilde[base + i] - x[base + i]) +
                    g2row[i] * delta[base + i];
  }
}

void Loop4Out(const float* x, const float* tilde, const float* delta,
              const float* g1, const float* g2, float* out, std::uint32_t n,
              std::uint32_t hc_dim, std::uint32_t streams, hipStream_t stream) {
  hipLaunchKernelGGL(Loop4OutKernel, dim3(n * streams), dim3(kThreads), 0,
                     stream, x, tilde, delta, g1, g2, out, hc_dim, streams);
}

}  // namespace gufo::models::qwen38_flash_next::rocm
