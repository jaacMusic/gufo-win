// Uniform gs=256 fractional INT4 (FQ4) repack, native W4A8 (v_wmma_i32_16x16x16_iu8 + sudot4), and Muse-Glimmer
// QK-norm/RoPE/KV/softcap kernels (osmos/gpu/fq4.h).
#pragma clang fp contract(off)
#include <hip/hip_fp16.h>

#include <climits>
#include <cmath>
#include <cstdint>

#include "block.h"
#include "launch.h"
#include "port.h"
#include "quant.h"
#include "x16.h"

extern "C" {
#include "osmos/gpu/attn_core.h"
#include "osmos/gpu/fq4.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q4x_ops.h"
}

namespace {

using launches::grid;
using launches::kThreads;
using launches::ok;
using launches::st;

constexpr uint32_t kTile = FQ4_TILE_ROWS;
constexpr uint32_t kGroup = FQ4_GROUP;
constexpr uint32_t kTileBytes = FQ4_TILE_BYTES;
constexpr uint32_t kHead = Q4X_QK_HEAD_NARROW;
constexpr uint32_t kHalf = kHead / 2;

static_assert(kTile == 16 && kGroup == 256 && kTileBytes == 2176u, "FQ4 tile geometry");

// --- Q4_K uniform-subblock check & K-slice-major FQ4 repack ---

__device__ inline void q4k_unpack_sm(const uint8_t* sc, int g, int& s, int& m) {
  if (g < 4) {
    s = sc[g] & 63;
    m = sc[g + 4] & 63;
  } else {
    s = (sc[g + 4] & 15) | ((sc[g - 4] >> 2) & 0x30);
    m = (sc[g + 4] >> 4) | ((sc[g] >> 2) & 0x30);
  }
}

__global__ __launch_bounds__(kThreads) void check_q4k_kernel(const uint8_t* __restrict__ src, uint64_t nblk,
                                                             int32_t* __restrict__ uniform_out) {
  const uint64_t b = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (b >= nblk) return;
  const uint8_t* sc = src + b * QTYPE_Q4_K_BYTES + 4;
  int s0, m0;
  q4k_unpack_sm(sc, 0, s0, m0);
  for (int g = 1; g < 8; g++) {
    int sg, mg;
    q4k_unpack_sm(sc, g, sg, mg);
    if (sg != s0 || mg != m0) {
      atomicAnd(uniform_out, 0);
      return;
    }
  }
}

// 1 block (16 lanes x 16 threads = 256 threads) per (row_tile, col_block):
// lane_r = tid & 15 (row in 0..15), ks = tid >> 4 (K-slice 0..15, cols ks*16 .. ks*16+15).
// Packs row r's 16 nibbles into uint2(w0, w1):
//   w0 low nibbles = q[0..3], w0 high nibbles = q[4..7],
//   w1 low nibbles = q[8..11], w1 high nibbles = q[12..15].
__global__ __launch_bounds__(256) void repack_q4k_kernel(const uint8_t* __restrict__ src, uint32_t nb,
                                                         uint8_t* __restrict__ dst) {
  const uint32_t r_tile = blockIdx.x, b = blockIdx.y;
  const uint32_t r = threadIdx.x & 15u, ks = threadIdx.x >> 4;
  const uint64_t row = (uint64_t) r_tile * kTile + r;
  const uint8_t* sb = src + (row * nb + b) * QTYPE_Q4_K_BYTES;
  uint8_t* tb = dst + ((uint64_t) r_tile * nb + b) * kTileBytes;

  // Extract 16 nibbles for cols [ks*16, ks*16 + 15] from Q4_K block layout
  const uint32_t g = ks >> 1;      // sub-block 0..7 (each 32 vals)
  const uint32_t sub = ks & 1u;    // 0: vals 0..15, 1: vals 16..31
  const uint8_t* qs = sb + 16 + (g >> 1) * 32 + sub * 16;
  const uint32_t shift = (g & 1u) * 4u;
  uint8_t q[16];
#pragma unroll
  for (int i = 0; i < 16; i++) q[i] = (qs[i] >> shift) & 0x0Fu;

  uint32_t w0 = 0, w1 = 0;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    w0 |= (uint32_t) (q[i] | (q[4 + i] << 4)) << (8 * i);
    w1 |= (uint32_t) (q[8 + i] | (q[12 + i] << 4)) << (8 * i);
  }
  *(uint2*) (tb + g * 256u + r * 16u + sub * 8u) = make_uint2(w0, w1);

  if (ks == 0u) {
    const uint32_t dd = *(const uint32_t*) sb;
    int s0, m0;
    q4k_unpack_sm(sb + 4, 0, s0, m0);
    const float d = quant::mul(quant::f16(dd & 0xFFFFu), (float) s0);
    const float dm = quant::mul(quant::f16(dd >> 16), (float) m0);
    const uint32_t hf = r & 1u, j = r >> 1;
    *(float*) (tb + 2048u + (hf * 8u + j) * 4u) = d;
    *(float*) (tb + 2112u + (hf * 8u + j) * 4u) = dm;
  }
}

// --- Activation quantization (per-32-element wave symmetric int8 + exact per-256 F32 group sum) ---

constexpr uint32_t kActGroup = FQ4_ACT_GROUP;  // 32 (8 sub-groups per 256-col block)
constexpr uint32_t kSubPerBlk = kGroup / kActGroup;  // 8

__device__ inline float wave_max32(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 32));
  return v;
}

__device__ inline float wave_sum32(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor(v, o, 32));
  return v;
}

__device__ inline void quant_group256_gs32(float v, uint32_t tid, float* lds_sum, int8_t* q_out, float* sx_out8,
                                           float* xsum_out) {
  const uint32_t wave = tid >> 5, lane = tid & 31u;
  const float amax = wave_max32(fabsf(v));
  const float sx = amax > 0.0f ? amax / 127.0f : 0.0f;
  const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
  int qi = (int) rintf(v * inv);
  if (qi > 127) qi = 127;
  if (qi < -127) qi = -127;
  q_out[tid] = (int8_t) qi;
  const float wsum = wave_sum32(v);
  if (lane == 0u) {
    sx_out8[wave] = sx;
    lds_sum[wave] = wsum;
  }
  __syncthreads();
  if (tid == 0u) {
    float s = lds_sum[0];
#pragma unroll
    for (uint32_t w = 1u; w < kSubPerBlk; w++) s = __fadd_rn(s, lds_sum[w]);
    *xsum_out = s;
  }
}

__global__ __launch_bounds__(256) void quant_x_kernel(const float* __restrict__ x, uint32_t xs, uint32_t nb,
                                                      int8_t* __restrict__ q, float* __restrict__ sx,
                                                      float* __restrict__ xsum) {
  __shared__ float lds_sum[kSubPerBlk];
  const uint32_t b = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
  const uint32_t cols = nb * kGroup, ns = nb * kSubPerBlk;
  const float v = x[(uint64_t) t * xs + (uint64_t) b * kGroup + tid];
  quant_group256_gs32(v, tid, lds_sum, q + (uint64_t) t * cols + (uint64_t) b * kGroup,
                      sx + (uint64_t) t * ns + (uint64_t) b * kSubPerBlk, xsum + (uint64_t) t * nb + b);
}

// Fused RMSNorm (optional w) -> optional F32 y + optional Fq4Act (1 block of 256 threads per row, cols <= 7168)
constexpr uint32_t kMaxRegs = 28;
static_assert(kMaxRegs * 256u == OPS_RMS_ADD_MAX_DIM, "fq4_rms max width matches OPS_RMS_ADD_MAX_DIM");
static_assert(kMaxRegs * kSubPerBlk <= 256u, "lds_sum holds all sub-group wave sums in one barrier");

__device__ inline void quant_regs_to_act(const float* vals, uint32_t nb, uint32_t tid, uint32_t row, int8_t* aq,
                                         float* asx, float* axsum, float* lds_sum) {
  const uint32_t wave = tid >> 5, lane = tid & 31u;
  const uint32_t cols = nb * kGroup, ns = nb * kSubPerBlk;
  int8_t* qr = aq + (uint64_t) row * cols;
  float* sr = asx + (uint64_t) row * ns;
  float* xr = axsum + (uint64_t) row * nb;
  for (uint32_t b = 0; b < nb; b++) {
    const float v = vals[b];
    const float amax = wave_max32(fabsf(v));
    const float sx = amax > 0.0f ? amax / 127.0f : 0.0f;
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    int qi = (int) rintf(v * inv);
    if (qi > 127) qi = 127;
    if (qi < -127) qi = -127;
    qr[(uint64_t) b * kGroup + tid] = (int8_t) qi;
    const float wsum = wave_sum32(v);
    if (lane == 0u) {
      sr[(uint64_t) b * kSubPerBlk + wave] = sx;
      lds_sum[b * kSubPerBlk + wave] = wsum;
    }
  }
  __syncthreads();
  if (tid < nb) {
    float s = lds_sum[tid * kSubPerBlk];
#pragma unroll
    for (uint32_t w = 1u; w < kSubPerBlk; w++) s = __fadd_rn(s, lds_sum[tid * kSubPerBlk + w]);
    xr[tid] = s;
  }
}

__global__ __launch_bounds__(256) void rms_quant_kernel(const float* __restrict__ x, uint32_t xs,
                                                        const float* __restrict__ w, float eps, uint32_t nb,
                                                        float* __restrict__ y, uint32_t ys, int8_t* __restrict__ aq,
                                                        float* __restrict__ asx, float* __restrict__ axsum) {
  __shared__ float lds[256];
  const uint32_t row = blockIdx.x, tid = threadIdx.x, cols = nb * kGroup;
  const float* xr = x + (uint64_t) row * xs;
  float v[kMaxRegs];
  float ss = 0.0f;
  for (uint32_t b = 0; b < nb; b++) {
    const float f = xr[b * kGroup + tid];
    v[b] = f;
    ss += f * f;
  }
  const float r = 1.0f / sqrtf(block_sum<256>(ss, lds) / (float) cols + eps);
  float* yr = y ? y + (uint64_t) row * ys : nullptr;
  for (uint32_t b = 0; b < nb; b++) {
    const uint32_t c = b * kGroup + tid;
    const float o = w ? (v[b] * r) * w[c] : (v[b] * r);
    v[b] = o;
    if (yr) yr[c] = o;
  }
  if (aq) quant_regs_to_act(v, nb, tid, row, aq, asx, axsum, lds);
}

// Fused post-RMSNorm (w_post, post_eps) + residual h += y_norm + optional tap + optional next pre-RMSNorm
// (w_next, pre_eps) -> optional xn + optional Fq4Act + optional tiled x16.
__global__ __launch_bounds__(256) void post_add_pre_kernel(float* __restrict__ h, float* __restrict__ y,
                                                           const float* __restrict__ w_post, float post_eps,
                                                           const float* __restrict__ w_next, float pre_eps,
                                                           uint32_t rows, uint32_t nb, float* __restrict__ xn,
                                                           int8_t* __restrict__ aq, float* __restrict__ asx,
                                                           float* __restrict__ axsum, _Float16* __restrict__ x16,
                                                           int32_t* __restrict__ overflow, float* __restrict__ tap_dst,
                                                           uint32_t tap_stride) {
  const uint32_t row = blockIdx.x, tid = threadIdx.x, cols = nb * kGroup;
  if (row >= rows) {
    if (x16) {
      for (uint32_t b = 0; b < nb; b++) mm::x16_put(x16, row, b * kGroup + tid, cols, 0.0f, overflow);
    }
    return;
  }
  __shared__ float lds[256];
  float* hr = h + (uint64_t) row * cols;
  float* yr = y + (uint64_t) row * cols;
  float* tr = tap_dst ? tap_dst + (uint64_t) row * tap_stride : nullptr;
  float yv[kMaxRegs];
  float ss1 = 0.0f;
  for (uint32_t b = 0; b < nb; b++) {
    const uint32_t c = b * kGroup + tid;
    yv[b] = yr[c];
    ss1 += yv[b] * yv[b];
  }
  const float r1 = 1.0f / sqrtf(block_sum<256>(ss1, lds) / (float) cols + post_eps);
  float ss2 = 0.0f;
  for (uint32_t b = 0; b < nb; b++) {
    const uint32_t c = b * kGroup + tid;
    const float yp = (yv[b] * r1) * w_post[c];
    const float nv = hr[c] + yp;
    yv[b] = nv;
    hr[c] = nv;
    if (tr) tr[c] = nv;
    ss2 += nv * nv;
  }
  if (!w_next) return;
  const float r2 = 1.0f / sqrtf(block_sum<256>(ss2, lds) / (float) cols + pre_eps);
  float* xnr = xn ? xn + (uint64_t) row * cols : nullptr;
  for (uint32_t b = 0; b < nb; b++) {
    const uint32_t c = b * kGroup + tid;
    const float ov = (yv[b] * r2) * w_next[c];
    yv[b] = ov;
    if (xnr) xnr[c] = ov;
    if (x16) mm::x16_put(x16, row, c, cols, ov, overflow);
  }
  if (aq) quant_regs_to_act(yv, nb, tid, row, aq, asx, axsum, lds);
}

__device__ inline float silu_f(float x) { return x / (1.0f + expf(-x)); }

__global__ __launch_bounds__(256) void swiglu_quant_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                                           uint32_t nb, float* __restrict__ out,
                                                           int8_t* __restrict__ aq, float* __restrict__ asx,
                                                           float* __restrict__ axsum) {
  __shared__ float lds_sum[kSubPerBlk];
  const uint32_t b = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
  const uint32_t cols = nb * kGroup, ns = nb * kSubPerBlk;
  const uint64_t idx = (uint64_t) t * cols + (uint64_t) b * kGroup + tid;
  const float v = silu_f(gate[idx]) * up[idx];
  if (out) out[idx] = v;
  if (aq)
    quant_group256_gs32(v, tid, lds_sum, aq + (uint64_t) t * cols + (uint64_t) b * kGroup,
                        asx + (uint64_t) t * ns + (uint64_t) b * kSubPerBlk, axsum + (uint64_t) t * nb + b);
}

// --- Shared exact FP32 gs=32 update (0-ULP identical across sudot4 and v_wmma_i32_16x16x16_iu8, 1 FMA/sub-block) ---

__device__ inline float fq4_sub_accum(float sb, float sx, int32_t idot) { return fmaf(sx, (float) idot, sb); }

__device__ inline float fq4_blk_finish(float acc, float d_w, float sb, float dm_w, float xsum) {
  return fmaf(-dm_w, xsum, fmaf(d_w, sb, acc));
}

// --- M = 1..8 decode kernel: sudot4 (1 wave = 16 rows, 2 halves pair ks=2g and ks=2g+1 for exact gs=32 dots) ---

struct MultiSpec {
  const uint8_t* w[FQ4_JOINT_MAX];
  float* y[FQ4_JOINT_MAX];
  uint32_t ys[FQ4_JOINT_MAX];
  uint32_t tile_end[FQ4_JOINT_MAX];
  uint32_t tile_base[FQ4_JOINT_MAX];
  uint32_t n_out;
};

__device__ inline int find_slice(const MultiSpec& ms, uint32_t global_tile, uint32_t& local_tile) {
  for (uint32_t i = 0; i < ms.n_out; i++) {
    if (global_tile < ms.tile_end[i]) {
      local_tile = global_tile - ms.tile_base[i];
      return (int) i;
    }
  }
  local_tile = 0;
  return -1;
}

template <uint32_t NT>
__global__ __launch_bounds__(128) void fq4_sudot4_kernel(MultiSpec ms, uint32_t nb, const int8_t* __restrict__ aq,
                                                         const float* __restrict__ asx,
                                                         const float* __restrict__ axsum) {
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t r = lane & 15u, hf = lane >> 4;
  const uint32_t gtile = blockIdx.x * 4u + wave;
  uint32_t ltile = 0;
  const int si = find_slice(ms, gtile, ltile);
  if (si < 0) return;

  const uint32_t cols = nb * kGroup, ns = nb * kSubPerBlk;
  const uint8_t* w = ms.w[si] + (uint64_t) ltile * nb * kTileBytes;
  float acc[NT] = {};

  for (uint32_t b = 0; b < nb; b++) {
    const uint8_t* tb = w + (uint64_t) b * kTileBytes;
    float sb[NT] = {};
#pragma unroll
    for (uint32_t g = 0; g < kSubPerBlk; g++) {
      const uint32_t ks = g * 2u + hf;
      const uint2 ww = *(const uint2*) (tb + g * 256u + r * 16u + hf * 8u);
      const int a0 = (int) (ww.x & 0x0F0F0F0Fu);
      const int a1 = (int) ((ww.x >> 4) & 0x0F0F0F0Fu);
      const int a2 = (int) (ww.y & 0x0F0F0F0Fu);
      const int a3 = (int) ((ww.y >> 4) & 0x0F0F0F0Fu);
      const uint32_t col_off = b * kGroup + ks * 16u;
#pragma unroll
      for (uint32_t t = 0; t < NT; t++) {
        const int4 xv = *(const int4*) (aq + (uint64_t) t * cols + col_off);
        int d = 0;
        d = osmos_sudot4(a0, xv.x, d);
        d = osmos_sudot4(a1, xv.y, d);
        d = osmos_sudot4(a2, xv.z, d);
        d = osmos_sudot4(a3, xv.w, d);
        const int32_t tot = d + __shfl_xor(d, 16, 32);
        if (hf == 0u) sb[t] = fq4_sub_accum(sb[t], asx[(uint64_t) t * ns + b * kSubPerBlk + g], tot);
      }
    }
    if (hf == 0u) {
      const uint32_t sd_off = ((r & 1u) * 8u + (r >> 1)) * 4u;
      const float d_w = *(const float*) (tb + 2048u + sd_off);
      const float dm_w = *(const float*) (tb + 2112u + sd_off);
#pragma unroll
      for (uint32_t t = 0; t < NT; t++) acc[t] = fq4_blk_finish(acc[t], d_w, sb[t], dm_w, axsum[(uint64_t) t * nb + b]);
    }
  }
  if (hf == 0u) {
    float* y = ms.y[si];
    const uint32_t ys = ms.ys[si], row = ltile * kTile + r;
#pragma unroll
    for (uint32_t t = 0; t < NT; t++) y[(uint64_t) t * ys + row] = acc[t];
  }
}

// --- M >= 2 verify & prefill kernel: native v_wmma_i32_16x16x16_iu8 ---
// M = 2..16: single-tile RM=1, RN=1 (zero LDS, zero barriers, 66 VGPRs).
// M > 16: 8-wave B-in-LDS full-block (8g, 1 barrier/256 cols, 9 KB LDS, L2-swizzled) -> ~2x faster prefill & S=4/8!
// Both use identical fq4_sub_accum / fq4_blk_finish order -> 0-ULP bit-exact with fq4_sudot4_kernel<1>.
template <int RM, int RN>
__global__ __launch_bounds__(128) void fq4_wmma_kernel(MultiSpec ms, uint32_t nb, uint32_t n_tok,
                                                       const int8_t* __restrict__ aq, const float* __restrict__ asx,
                                                       const float* __restrict__ axsum) {
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t hf = lane >> 4, lr = lane & 15u;
  const uint32_t gtile0 = (blockIdx.x * 4u + wave) * (uint32_t) RM;
  const uint32_t c0 = blockIdx.y * (uint32_t) (RN * kTile);
  const uint32_t cols = nb * kGroup, ns = nb * kSubPerBlk;

  int si[RM];
  uint32_t ltile[RM];
  const uint8_t* wp[RM];
  bool any = false;
#pragma unroll
  for (int rm = 0; rm < RM; rm++) {
    si[rm] = find_slice(ms, gtile0 + (uint32_t) rm, ltile[rm]);
    wp[rm] = si[rm] >= 0 ? ms.w[si[rm]] + (uint64_t) ltile[rm] * nb * kTileBytes : nullptr;
    if (si[rm] >= 0) any = true;
  }
  if (!any) return;

  osmos_f8 acc[RM][RN] = {};
  uint32_t tok_id[RN];
  bool tok_ok[RN];
#pragma unroll
  for (int rn = 0; rn < RN; rn++) {
    tok_id[rn] = c0 + (uint32_t) rn * kTile + lr;
    tok_ok[rn] = tok_id[rn] < n_tok;
  }

  for (uint32_t b = 0; b < nb; b++) {
    const uint64_t blk_off = (uint64_t) b * kTileBytes;
    osmos_f8 sb[RM][RN] = {};
#pragma unroll
    for (uint32_t g = 0; g < kSubPerBlk; g++) {
      const uint32_t col0 = b * kGroup + (g * 2u) * 16u;
      const uint32_t col1 = col0 + 16u;
      osmos_i4 bf0[RN], bf1[RN];
      float sx_v[RN];
#pragma unroll
      for (int rn = 0; rn < RN; rn++) {
        if (tok_ok[rn]) {
          const int4 x0 = *(const int4*) (aq + (uint64_t) tok_id[rn] * cols + col0);
          const int4 x1 = *(const int4*) (aq + (uint64_t) tok_id[rn] * cols + col1);
          bf0[rn] = osmos_i4{x0.x, x0.y, x0.z, x0.w};
          bf1[rn] = osmos_i4{x1.x, x1.y, x1.z, x1.w};
          sx_v[rn] = asx[(uint64_t) tok_id[rn] * ns + b * kSubPerBlk + g];
        } else {
          bf0[rn] = osmos_i4{0, 0, 0, 0}, bf1[rn] = osmos_i4{0, 0, 0, 0}, sx_v[rn] = 0.0f;
        }
      }
#pragma unroll
      for (int rm = 0; rm < RM; rm++) {
        if (!wp[rm]) continue;
        const uint4 ww = *(const uint4*) (wp[rm] + blk_off + g * 256u + lr * 16u);
        const osmos_i4 af0 = {(int) (ww.x & 0x0F0F0F0Fu), (int) ((ww.x >> 4) & 0x0F0F0F0Fu),
                              (int) (ww.y & 0x0F0F0F0Fu), (int) ((ww.y >> 4) & 0x0F0F0F0Fu)};
        const osmos_i4 af1 = {(int) (ww.z & 0x0F0F0F0Fu), (int) ((ww.z >> 4) & 0x0F0F0F0Fu),
                              (int) (ww.w & 0x0F0F0F0Fu), (int) ((ww.w >> 4) & 0x0F0F0F0Fu)};
#pragma unroll
        for (int rn = 0; rn < RN; rn++) {
          osmos_i8 id = {};
          id = osmos_wmma_iu8(af0, bf0[rn], id);
          id = osmos_wmma_iu8(af1, bf1[rn], id);
          if (tok_ok[rn]) {
#pragma unroll
            for (int j = 0; j < 8; j++) sb[rm][rn][j] = fq4_sub_accum(sb[rm][rn][j], sx_v[rn], id[j]);
          }
        }
      }
    }
    float xsum_v[RN];
#pragma unroll
    for (int rn = 0; rn < RN; rn++) xsum_v[rn] = tok_ok[rn] ? axsum[(uint64_t) tok_id[rn] * nb + b] : 0.0f;
#pragma unroll
    for (int rm = 0; rm < RM; rm++) {
      if (!wp[rm]) continue;
      const float4* dp4 = (const float4*) (wp[rm] + blk_off + 2048u + hf * 32u);
      const float4* dmp4 = (const float4*) (wp[rm] + blk_off + 2112u + hf * 32u);
      const float4 d0 = dp4[0], d1 = dp4[1], dm0 = dmp4[0], dm1 = dmp4[1];
      const float dv[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
      const float dmv[8] = {dm0.x, dm0.y, dm0.z, dm0.w, dm1.x, dm1.y, dm1.z, dm1.w};
#pragma unroll
      for (int j = 0; j < 8; j++) {
#pragma unroll
        for (int rn = 0; rn < RN; rn++)
          if (tok_ok[rn]) acc[rm][rn][j] = fq4_blk_finish(acc[rm][rn][j], dv[j], sb[rm][rn][j], dmv[j], xsum_v[rn]);
      }
    }
  }

#pragma unroll
  for (int rm = 0; rm < RM; rm++) {
    if (si[rm] < 0) continue;
    float* y = ms.y[si[rm]];
    const uint32_t ys = ms.ys[si[rm]], r0 = ltile[rm] * kTile;
#pragma unroll
    for (int rn = 0; rn < RN; rn++) {
      if (!tok_ok[rn]) continue;
      float* yt = y + (uint64_t) tok_id[rn] * ys + r0;
#pragma unroll
      for (int j = 0; j < 8; j++) yt[2 * j + hf] = acc[rm][rn][j];
    }
  }
}

template <int SWIZ>
__device__ inline void swizzle_cta(uint32_t& bx, uint32_t& by) {
  if constexpr (SWIZ > 1) {
    const uint32_t gx = gridDim.x, gy = gridDim.y;
    const uint32_t lin = by * gx + bx;
    const uint32_t n_grp = lin / (gx * (uint32_t) SWIZ);
    const uint32_t y0 = n_grp * (uint32_t) SWIZ;
    const uint32_t cur_sz = (gy - y0) < (uint32_t) SWIZ ? (gy - y0) : (uint32_t) SWIZ;
    const uint32_t in_g = lin - y0 * gx;
    bx = in_g / cur_sz;
    by = y0 + (in_g % cur_sz);
  }
}

// Double-buffered VMEM-FIFO-pipelined B-in-LDS WMMA (0-ULP bit-exact, 0 spills, <= 19 KB union LDS):
// bursts GSTEP weight uint4s ahead of next-stage aq prefetch in the VMEM FIFO, pairs rn/rn+1 FMAs for
// v_dual_fmac_f32, and coalesces float4 Y writes through union LDS when a CTA lies within one output slice.
template <int RN, int GSTEP, int SWIZ>
__global__ __launch_bounds__(256) void fq4_wmma_blds_kernel(MultiSpec ms, uint32_t nb, uint32_t n_tok,
                                                            const int8_t* __restrict__ aq,
                                                            const float* __restrict__ asx,
                                                            const float* __restrict__ axsum) {
  static_assert(RN % 2 == 0, "RN must be even for paired dual-FMA WMMA");
  constexpr int BN = RN * 16;
  constexpr int KS = GSTEP * 2;
  constexpr uint32_t kStagesPerBlk = kSubPerBlk / (uint32_t) GSTEP;
  constexpr uint32_t kNVec = (uint32_t) (BN * KS) / 256u;
  constexpr uint32_t kNSx = (uint32_t) (BN * GSTEP + 255u) / 256u;
  __shared__ union {
    struct {
      int4 sB[2][KS][BN + 1];
      float sSx[2][GSTEP][BN + 1];
      float sXs[BN + 1];
    } k;
    float out[16][128];  // 8 KB: 16 tokens x 128 rows for coalesced float4 global stores
  } sh;

  uint32_t bx = blockIdx.x, by = blockIdx.y;
  swizzle_cta<SWIZ>(bx, by);

  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t hf = lane >> 4, lr = lane & 15u;
  const uint32_t gtile = bx * 8u + wave;
  const uint32_t tok_cta = by * (uint32_t) BN;
  const uint32_t cols = nb * kGroup, ns = nb * kSubPerBlk;
  const bool full_n = tok_cta + (uint32_t) BN <= n_tok;

  uint32_t ltile = 0;
  const int si = find_slice(ms, gtile, ltile);
  const uint8_t* wp = si >= 0 ? ms.w[si] + (uint64_t) ltile * nb * kTileBytes : nullptr;

  const uint32_t n_stages = nb * kStagesPerBlk;
#pragma unroll
  for (uint32_t k = 0; k < kNVec; k++) {
    const uint32_t idx = tid + k * 256u;
    const uint32_t t_cta = idx / (uint32_t) KS, kk = idx % (uint32_t) KS, gt = tok_cta + t_cta;
    sh.k.sB[0][kk][t_cta] =
        (full_n || gt < n_tok) ? *(const int4*) (aq + (uint64_t) gt * cols + kk * 16u) : make_int4(0, 0, 0, 0);
  }
#pragma unroll
  for (uint32_t k = 0; k < kNSx; k++) {
    const uint32_t idx = tid + k * 256u;
    if (idx < (uint32_t) (BN * GSTEP)) {
      const uint32_t t_cta = idx / (uint32_t) GSTEP, gi = idx % (uint32_t) GSTEP, gt = tok_cta + t_cta;
      sh.k.sSx[0][gi][t_cta] = (full_n || gt < n_tok) ? asx[(uint64_t) gt * ns + gi] : 0.0f;
    }
  }
  if constexpr (GSTEP == (int) kSubPerBlk) {
    if (tid < (uint32_t) BN) {
      const uint32_t gt = tok_cta + tid;
      sh.k.sXs[tid] = (full_n || gt < n_tok) ? axsum[(uint64_t) gt * nb] : 0.0f;
    }
  }
  __syncthreads();

  osmos_f8 acc[RN] = {}, sb[RN] = {};
  for (uint32_t st = 0; st < n_stages; st++) {
    const int cur = (int) (st & 1u);
    const uint32_t b = st / kStagesPerBlk;
    const uint32_t g0 = (st % kStagesPerBlk) * (uint32_t) GSTEP;
    const uint64_t blk_off = (uint64_t) b * kTileBytes;
    const bool is_blk_end = (g0 + (uint32_t) GSTEP == kSubPerBlk);

    // 1. Issue THIS stage's weights FIRST (ahead in VMEM FIFO!)
    uint4 ww_all[GSTEP];
    float4 d0 = {}, d1 = {}, dm0 = {}, dm1 = {};
    if (wp) {
      const uint8_t* wbase = wp + blk_off + g0 * 256u + lr * 16u;
#pragma unroll
      for (uint32_t gi = 0; gi < (uint32_t) GSTEP; gi++) ww_all[gi] = *(const uint4*) (wbase + gi * 256u);
      if (is_blk_end) {
        const float4* dp4 = (const float4*) (wp + blk_off + 2048u + hf * 32u);
        const float4* dmp4 = (const float4*) (wp + blk_off + 2112u + hf * 32u);
        d0 = dp4[0];
        d1 = dp4[1];
        dm0 = dmp4[0];
        dm1 = dmp4[1];
      }
    }

    // 2. THEN issue NEXT stage's aq/asx/axsum prefetch (behind ww_all in FIFO -> overlaps with WMMAs!)
    int4 p_xv[kNVec];
    float p_sx[kNSx];
    float p_xs = 0.0f;
    if (st + 1u < n_stages) {
      const uint32_t nb_ = (st + 1u) / kStagesPerBlk;
      const uint32_t ng0 = ((st + 1u) % kStagesPerBlk) * (uint32_t) GSTEP;
      const uint32_t ncol0 = nb_ * kGroup + ng0 * 32u;
#pragma unroll
      for (uint32_t k = 0; k < kNVec; k++) {
        const uint32_t idx = tid + k * 256u;
        const uint32_t t_cta = idx / (uint32_t) KS, kk = idx % (uint32_t) KS, gt = tok_cta + t_cta;
        p_xv[k] = (full_n || gt < n_tok) ? *(const int4*) (aq + (uint64_t) gt * cols + ncol0 + kk * 16u)
                                         : make_int4(0, 0, 0, 0);
      }
#pragma unroll
      for (uint32_t k = 0; k < kNSx; k++) {
        const uint32_t idx = tid + k * 256u;
        if (idx < (uint32_t) (BN * GSTEP)) {
          const uint32_t t_cta = idx / (uint32_t) GSTEP, gi = idx % (uint32_t) GSTEP, gt = tok_cta + t_cta;
          p_sx[k] = (full_n || gt < n_tok) ? asx[(uint64_t) gt * ns + nb_ * kSubPerBlk + ng0 + gi] : 0.0f;
        }
      }
      if (ng0 + (uint32_t) GSTEP == kSubPerBlk && tid < (uint32_t) BN) {
        const uint32_t gt = tok_cta + tid;
        p_xs = (full_n || gt < n_tok) ? axsum[(uint64_t) gt * nb + nb_] : 0.0f;
      }
    }

    if (wp) {
#pragma unroll
      for (uint32_t gi = 0; gi < (uint32_t) GSTEP; gi++) {
        const uint4 ww = ww_all[gi];
        const osmos_i4 af0 = {(int) (ww.x & 0x0F0F0F0Fu), (int) ((ww.x >> 4) & 0x0F0F0F0Fu),
                              (int) (ww.y & 0x0F0F0F0Fu), (int) ((ww.y >> 4) & 0x0F0F0F0Fu)};
        const osmos_i4 af1 = {(int) (ww.z & 0x0F0F0F0Fu), (int) ((ww.z >> 4) & 0x0F0F0F0Fu),
                              (int) (ww.w & 0x0F0F0F0Fu), (int) ((ww.w >> 4) & 0x0F0F0F0Fu)};
#pragma unroll
        for (int rn = 0; rn < RN; rn += 2) {
          const uint32_t tc0 = (uint32_t) rn * kTile + lr, tc1 = (uint32_t) (rn + 1) * kTile + lr;
          const int4 b00 = sh.k.sB[cur][gi * 2u][tc0], b01 = sh.k.sB[cur][gi * 2u + 1u][tc0];
          const int4 b10 = sh.k.sB[cur][gi * 2u][tc1], b11 = sh.k.sB[cur][gi * 2u + 1u][tc1];
          const osmos_i4 bf00 = {b00.x, b00.y, b00.z, b00.w}, bf01 = {b01.x, b01.y, b01.z, b01.w};
          const osmos_i4 bf10 = {b10.x, b10.y, b10.z, b10.w}, bf11 = {b11.x, b11.y, b11.z, b11.w};
          const float sx0 = sh.k.sSx[cur][gi][tc0], sx1 = sh.k.sSx[cur][gi][tc1];
          osmos_i8 id0 = {}, id1 = {};
          id0 = osmos_wmma_iu8(af0, bf00, id0);
          id1 = osmos_wmma_iu8(af0, bf10, id1);
          id0 = osmos_wmma_iu8(af1, bf01, id0);
          id1 = osmos_wmma_iu8(af1, bf11, id1);
          float f0[8], f1[8];
#pragma unroll
          for (int j = 0; j < 8; j++) {
            f0[j] = (float) id0[j];
            f1[j] = (float) id1[j];
          }
#pragma unroll
          for (int j = 0; j < 8; j++) {
            sb[rn][j] = fmaf(sx0, f0[j], sb[rn][j]);
            sb[rn + 1][j] = fmaf(sx1, f1[j], sb[rn + 1][j]);
          }
        }
      }

      if (is_blk_end) {
        const float dv[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
        const float dmv[8] = {dm0.x, dm0.y, dm0.z, dm0.w, dm1.x, dm1.y, dm1.z, dm1.w};
        float xsum_v[RN];
#pragma unroll
        for (int rn = 0; rn < RN; rn++) xsum_v[rn] = sh.k.sXs[(uint32_t) rn * kTile + lr];
#pragma unroll
        for (int j = 0; j < 8; j++) {
#pragma unroll
          for (int rn = 0; rn < RN; rn++) {
            acc[rn][j] = fq4_blk_finish(acc[rn][j], dv[j], sb[rn][j], dmv[j], xsum_v[rn]);
            sb[rn][j] = 0.0f;
          }
        }
      }
    }

    if (st + 1u < n_stages) {
      const int nxt = cur ^ 1;
      const uint32_t ng0 = ((st + 1u) % kStagesPerBlk) * (uint32_t) GSTEP;
#pragma unroll
      for (uint32_t k = 0; k < kNVec; k++) {
        const uint32_t idx = tid + k * 256u;
        sh.k.sB[nxt][idx % (uint32_t) KS][idx / (uint32_t) KS] = p_xv[k];
      }
#pragma unroll
      for (uint32_t k = 0; k < kNSx; k++) {
        const uint32_t idx = tid + k * 256u;
        if (idx < (uint32_t) (BN * GSTEP)) sh.k.sSx[nxt][idx % (uint32_t) GSTEP][idx / (uint32_t) GSTEP] = p_sx[k];
      }
      if (ng0 + (uint32_t) GSTEP == kSubPerBlk && tid < (uint32_t) BN) sh.k.sXs[tid] = p_xs;
      __syncthreads();
    }
  }

  uint32_t ltile0 = 0;
  const int si0 = find_slice(ms, bx * 8u, ltile0);
  const bool single_slice =
      (si0 >= 0) && (bx * 8u >= ms.tile_base[si0]) &&
      (bx * 8u + 8u <= ms.tile_end[si0] || (uint32_t) (si0 + 1) == ms.n_out);
  const bool coal_ok = single_slice && ((uintptr_t) ms.y[si0] % 16u == 0u) && ((ms.ys[si0] & 3u) == 0u);

  if (coal_ok) {
    float* y = ms.y[si0];
    const uint32_t ys = ms.ys[si0], cta_r0 = ltile0 * kTile;
    const uint32_t cta_tiles =
        (ms.tile_end[si0] - bx * 8u) < 8u ? (ms.tile_end[si0] - bx * 8u) : 8u;
    const uint32_t vec4_rows = (cta_tiles * kTile) >> 2;
    __syncthreads();
#pragma unroll 1
    for (int rn = 0; rn < RN; rn++) {
      if (si == si0) {
#pragma unroll
        for (int j = 0; j < 8; j++) sh.out[lr][wave * 16u + (uint32_t) (2 * j) + hf] = acc[rn][j];
      }
      __syncthreads();
#pragma unroll
      for (uint32_t k = 0; k < 2u; k++) {
        const uint32_t idx = tid + k * 256u;
        const uint32_t lt = idx >> 5, col4 = idx & 31u;
        const uint32_t gt = tok_cta + (uint32_t) rn * kTile + lt;
        if ((full_n || gt < n_tok) && col4 < vec4_rows)
          *(float4*) (y + (uint64_t) gt * ys + cta_r0 + col4 * 4u) = *(const float4*) &sh.out[lt][col4 * 4u];
      }
      __syncthreads();
    }
  } else if (si >= 0) {
    float* y = ms.y[si];
    const uint32_t ys = ms.ys[si], r0 = ltile * kTile;
#pragma unroll
    for (int rn = 0; rn < RN; rn++) {
      const uint32_t gt = tok_cta + (uint32_t) rn * kTile + lr;
      if (!full_n && gt >= n_tok) continue;
      float* yt = y + (uint64_t) gt * ys + r0;
#pragma unroll
      for (int j = 0; j < 8; j++) yt[2 * j + hf] = acc[rn][j];
    }
  }
}

// --- Fused gate + up + SwiGLU directly into Fq4Act (0-ULP with fq4_mat(wg) + fq4_mat(wu) + fq4_swiglu_quant) ---

template <uint32_t NT>
__global__ __launch_bounds__(256) void fq4_gate_up_swiglu_sudot4(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu, uint32_t in_nb, uint32_t out_nb,
    const int8_t* __restrict__ iaq, const float* __restrict__ iasx, const float* __restrict__ iaxsum,
    int8_t* __restrict__ oaq, float* __restrict__ oasx, float* __restrict__ oaxsum) {
  __shared__ float sw_lds[NT][256];
  __shared__ float lds_sum[kSubPerBlk];
  const uint32_t ob = blockIdx.x, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t r = lane & 15u, hf = lane >> 4;
  const uint32_t in_cols = in_nb * kGroup, in_ns = in_nb * kSubPerBlk;
  const uint32_t out_cols = out_nb * kGroup, out_ns = out_nb * kSubPerBlk;

  for (uint32_t sub = 0; sub < 2u; sub++) {
    const uint32_t tile_in_grp = wave * 2u + sub;
    const uint32_t gtile = ob * 16u + tile_in_grp;
    const uint8_t* wgp = wg + (uint64_t) gtile * in_nb * kTileBytes;
    const uint8_t* wup = wu + (uint64_t) gtile * in_nb * kTileBytes;
    float ag[NT] = {}, au[NT] = {};
    for (uint32_t b = 0; b < in_nb; b++) {
      const uint64_t blk_off = (uint64_t) b * kTileBytes;
      float sbg[NT] = {}, sbu[NT] = {};
#pragma unroll
      for (uint32_t g = 0; g < kSubPerBlk; g++) {
        const uint32_t ks = g * 2u + hf;
        const uint2 wg2 = *(const uint2*) (wgp + blk_off + g * 256u + r * 16u + hf * 8u);
        const uint2 wu2 = *(const uint2*) (wup + blk_off + g * 256u + r * 16u + hf * 8u);
        const int g0 = (int) (wg2.x & 0x0F0F0F0Fu), g1 = (int) ((wg2.x >> 4) & 0x0F0F0F0Fu);
        const int g2 = (int) (wg2.y & 0x0F0F0F0Fu), g3 = (int) ((wg2.y >> 4) & 0x0F0F0F0Fu);
        const int u0 = (int) (wu2.x & 0x0F0F0F0Fu), u1 = (int) ((wu2.x >> 4) & 0x0F0F0F0Fu);
        const int u2 = (int) (wu2.y & 0x0F0F0F0Fu), u3 = (int) ((wu2.y >> 4) & 0x0F0F0F0Fu);
        const uint32_t col_off = b * kGroup + ks * 16u;
#pragma unroll
        for (uint32_t t = 0; t < NT; t++) {
          const int4 xv = *(const int4*) (iaq + (uint64_t) t * in_cols + col_off);
          int dg = 0, du = 0;
          dg = osmos_sudot4(g0, xv.x, dg), dg = osmos_sudot4(g1, xv.y, dg);
          dg = osmos_sudot4(g2, xv.z, dg), dg = osmos_sudot4(g3, xv.w, dg);
          du = osmos_sudot4(u0, xv.x, du), du = osmos_sudot4(u1, xv.y, du);
          du = osmos_sudot4(u2, xv.z, du), du = osmos_sudot4(u3, xv.w, du);
          const int32_t tg = dg + __shfl_xor(dg, 16, 32);
          const int32_t tu = du + __shfl_xor(du, 16, 32);
          if (hf == 0u) {
            const float sx = iasx[(uint64_t) t * in_ns + b * kSubPerBlk + g];
            sbg[t] = fq4_sub_accum(sbg[t], sx, tg);
            sbu[t] = fq4_sub_accum(sbu[t], sx, tu);
          }
        }
      }
      if (hf == 0u) {
        const uint32_t sd_off = ((r & 1u) * 8u + (r >> 1)) * 4u;
        const float dg_w = *(const float*) (wgp + blk_off + 2048u + sd_off);
        const float dmg_w = *(const float*) (wgp + blk_off + 2112u + sd_off);
        const float du_w = *(const float*) (wup + blk_off + 2048u + sd_off);
        const float dmu_w = *(const float*) (wup + blk_off + 2112u + sd_off);
#pragma unroll
        for (uint32_t t = 0; t < NT; t++) {
          const float xsum = iaxsum[(uint64_t) t * in_nb + b];
          ag[t] = fq4_blk_finish(ag[t], dg_w, sbg[t], dmg_w, xsum);
          au[t] = fq4_blk_finish(au[t], du_w, sbu[t], dmu_w, xsum);
        }
      }
    }
    if (hf == 0u) {
      const uint32_t row = tile_in_grp * kTile + r;
#pragma unroll
      for (uint32_t t = 0; t < NT; t++) sw_lds[t][row] = silu_f(ag[t]) * au[t];
    }
  }
  __syncthreads();
  for (uint32_t t = 0; t < NT; t++) {
    quant_group256_gs32(sw_lds[t][tid], tid, lds_sum, oaq + (uint64_t) t * out_cols + (uint64_t) ob * kGroup,
                        oasx + (uint64_t) t * out_ns + (uint64_t) ob * kSubPerBlk, oaxsum + (uint64_t) t * out_nb + ob);
    __syncthreads();
  }
}

// Exact binary-tree reduction matching wave_sum32 (xor 16 -> 8 -> 4 -> 2 -> 1) across a wave's 32 rows held as
// s0[0..7] (rows 2j + hf) and s1[0..7] (rows 16 + 2j + hf) across paired lanes (lr, lr + 16).
__device__ inline float exact_tree_sum32_pair(const float* s0, const float* s1) {
  float p[8];
#pragma unroll
  for (int j = 0; j < 8; j++) p[j] = __fadd_rn(s0[j], s1[j]);
  float q[4];
#pragma unroll
  for (int j = 0; j < 4; j++) q[j] = __fadd_rn(p[j], p[j + 4]);
  const float r0 = __fadd_rn(q[0], q[2]);
  const float r1 = __fadd_rn(q[1], q[3]);
  const float e = __fadd_rn(r0, r1);
  return __fadd_rn(e, osmos_other_half(e));
}

// Fused gate+up+SwiGLU WMMA with full-block B-in-LDS (8g, 1 barrier/block, <=10 KB LDS) and register-local exact gs=32
// quantization (eliminates 32 KB sw_lds, ~2x faster prefill & ~1.6x faster S=4/8 verify, 0-ULP bit-exact).
template <int RN, int SWIZ>
__global__ __launch_bounds__(256) void fq4_gate_up_swiglu_wmma(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu, uint32_t in_nb, uint32_t out_nb, uint32_t n_tok,
    const int8_t* __restrict__ iaq, const float* __restrict__ iasx, const float* __restrict__ iaxsum,
    int8_t* __restrict__ oaq, float* __restrict__ oasx, float* __restrict__ oaxsum) {
  constexpr int BN = RN * 16;
  __shared__ int sB[16][BN][4];
  __shared__ float sSx[kSubPerBlk][BN];
  __shared__ float sSum[BN][kSubPerBlk];

  uint32_t bx = blockIdx.x, by = blockIdx.y;
  swizzle_cta<SWIZ>(bx, by);

  const uint32_t ob = bx, c0 = by * (uint32_t) BN;
  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t hf = lane >> 4, lr = lane & 15u;
  const uint32_t in_cols = in_nb * kGroup, in_ns = in_nb * kSubPerBlk;
  const uint32_t out_cols = out_nb * kGroup, out_ns = out_nb * kSubPerBlk;

  uint32_t tok_id[RN];
  bool tok_ok[RN];
#pragma unroll
  for (int rn = 0; rn < RN; rn++) {
    tok_id[rn] = c0 + (uint32_t) rn * kTile + lr;
    tok_ok[rn] = tok_id[rn] < n_tok;
  }

  float sw0[RN][8], sw1[RN][8];
  for (uint32_t sub = 0; sub < 2u; sub++) {
    const uint32_t gtile = ob * 16u + wave * 2u + sub;
    const uint8_t* wgp = wg + (uint64_t) gtile * in_nb * kTileBytes;
    const uint8_t* wup = wu + (uint64_t) gtile * in_nb * kTileBytes;
    osmos_f8 ag[RN] = {}, au[RN] = {};
    for (uint32_t b = 0; b < in_nb; b++) {
      const uint64_t blk_off = (uint64_t) b * kTileBytes;
      const uint32_t col0 = b * kGroup;
      for (uint32_t idx = tid; idx < (uint32_t) (BN * 16); idx += 256u) {
        const uint32_t t_cta = idx >> 4, kk = idx & 15u;
        const uint32_t gt = c0 + t_cta;
        if (gt < n_tok) {
          const int4 xv = *(const int4*) (iaq + (uint64_t) gt * in_cols + col0 + kk * 16u);
          sB[kk][t_cta][0] = xv.x;
          sB[kk][t_cta][1] = xv.y;
          sB[kk][t_cta][2] = xv.z;
          sB[kk][t_cta][3] = xv.w;
        } else {
          sB[kk][t_cta][0] = 0;
          sB[kk][t_cta][1] = 0;
          sB[kk][t_cta][2] = 0;
          sB[kk][t_cta][3] = 0;
        }
      }
      for (uint32_t idx = tid; idx < (uint32_t) (BN * kSubPerBlk); idx += 256u) {
        const uint32_t t_cta = idx >> 3, gi = idx & 7u;
        const uint32_t gt = c0 + t_cta;
        sSx[gi][t_cta] = gt < n_tok ? iasx[(uint64_t) gt * in_ns + b * kSubPerBlk + gi] : 0.0f;
      }
      __syncthreads();

      osmos_f8 sbg[RN] = {}, sbu[RN] = {};
#pragma unroll
      for (uint32_t g = 0; g < kSubPerBlk; g++) {
        const uint4 wgw = *(const uint4*) (wgp + blk_off + g * 256u + lr * 16u);
        const uint4 wuw = *(const uint4*) (wup + blk_off + g * 256u + lr * 16u);
        const osmos_i4 afg0 = {(int) (wgw.x & 0x0F0F0F0Fu), (int) ((wgw.x >> 4) & 0x0F0F0F0Fu),
                               (int) (wgw.y & 0x0F0F0F0Fu), (int) ((wgw.y >> 4) & 0x0F0F0F0Fu)};
        const osmos_i4 afg1 = {(int) (wgw.z & 0x0F0F0F0Fu), (int) ((wgw.z >> 4) & 0x0F0F0F0Fu),
                               (int) (wgw.w & 0x0F0F0F0Fu), (int) ((wgw.w >> 4) & 0x0F0F0F0Fu)};
        const osmos_i4 afu0 = {(int) (wuw.x & 0x0F0F0F0Fu), (int) ((wuw.x >> 4) & 0x0F0F0F0Fu),
                               (int) (wuw.y & 0x0F0F0F0Fu), (int) ((wuw.y >> 4) & 0x0F0F0F0Fu)};
        const osmos_i4 afu1 = {(int) (wuw.z & 0x0F0F0F0Fu), (int) ((wuw.z >> 4) & 0x0F0F0F0Fu),
                               (int) (wuw.w & 0x0F0F0F0Fu), (int) ((wuw.w >> 4) & 0x0F0F0F0Fu)};
#pragma unroll
        for (int rn = 0; rn < RN; rn++) {
          const uint32_t tc = (uint32_t) rn * kTile + lr;
          const osmos_i4 bf0 = *(const osmos_i4*) sB[g * 2u][tc];
          const osmos_i4 bf1 = *(const osmos_i4*) sB[g * 2u + 1u][tc];
          const float sx = sSx[g][tc];
          osmos_i8 ig = {}, iu = {};
          ig = osmos_wmma_iu8(afg0, bf0, ig);
          ig = osmos_wmma_iu8(afg1, bf1, ig);
          iu = osmos_wmma_iu8(afu0, bf0, iu);
          iu = osmos_wmma_iu8(afu1, bf1, iu);
          if (tok_ok[rn]) {
#pragma unroll
            for (int j = 0; j < 8; j++) {
              sbg[rn][j] = fq4_sub_accum(sbg[rn][j], sx, ig[j]);
              sbu[rn][j] = fq4_sub_accum(sbu[rn][j], sx, iu[j]);
            }
          }
        }
      }
      __syncthreads();
      const float4* dgp4 = (const float4*) (wgp + blk_off + 2048u + hf * 32u);
      const float4* dmgp4 = (const float4*) (wgp + blk_off + 2112u + hf * 32u);
      const float4* dup4 = (const float4*) (wup + blk_off + 2048u + hf * 32u);
      const float4* dmup4 = (const float4*) (wup + blk_off + 2112u + hf * 32u);
      const float4 dg0 = dgp4[0], dg1 = dgp4[1], dmg0 = dmgp4[0], dmg1 = dmgp4[1];
      const float4 du0 = dup4[0], du1 = dup4[1], dmu0 = dmup4[0], dmu1 = dmup4[1];
      const float dgv[8] = {dg0.x, dg0.y, dg0.z, dg0.w, dg1.x, dg1.y, dg1.z, dg1.w};
      const float dmgv[8] = {dmg0.x, dmg0.y, dmg0.z, dmg0.w, dmg1.x, dmg1.y, dmg1.z, dmg1.w};
      const float duv[8] = {du0.x, du0.y, du0.z, du0.w, du1.x, du1.y, du1.z, du1.w};
      const float dmuv[8] = {dmu0.x, dmu0.y, dmu0.z, dmu0.w, dmu1.x, dmu1.y, dmu1.z, dmu1.w};
      float xsum_v[RN];
#pragma unroll
      for (int rn = 0; rn < RN; rn++) xsum_v[rn] = tok_ok[rn] ? iaxsum[(uint64_t) tok_id[rn] * in_nb + b] : 0.0f;
#pragma unroll
      for (int j = 0; j < 8; j++) {
#pragma unroll
        for (int rn = 0; rn < RN; rn++) {
          if (!tok_ok[rn]) continue;
          ag[rn][j] = fq4_blk_finish(ag[rn][j], dgv[j], sbg[rn][j], dmgv[j], xsum_v[rn]);
          au[rn][j] = fq4_blk_finish(au[rn][j], duv[j], sbu[rn][j], dmuv[j], xsum_v[rn]);
        }
      }
    }
#pragma unroll
    for (int rn = 0; rn < RN; rn++) {
      if (!tok_ok[rn]) continue;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const float v = silu_f(ag[rn][j]) * au[rn][j];
        if (sub == 0u)
          sw0[rn][j] = v;
        else
          sw1[rn][j] = v;
      }
    }
  }

#pragma unroll
  for (int rn = 0; rn < RN; rn++) {
    if (!tok_ok[rn]) continue;
    float am = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      am = fmaxf(am, fabsf(sw0[rn][j]));
      am = fmaxf(am, fabsf(sw1[rn][j]));
    }
    am = fmaxf(am, osmos_other_half(am));
    const float sx = am > 0.0f ? am / 127.0f : 0.0f;
    const float inv = am > 0.0f ? 127.0f / am : 0.0f;
    int8_t* qdst = oaq + (uint64_t) tok_id[rn] * out_cols + (uint64_t) ob * kGroup + wave * 32u;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      int q0 = (int) rintf(sw0[rn][j] * inv);
      if (q0 > 127) q0 = 127;
      if (q0 < -127) q0 = -127;
      qdst[2 * j + hf] = (int8_t) q0;
      int q1 = (int) rintf(sw1[rn][j] * inv);
      if (q1 > 127) q1 = 127;
      if (q1 < -127) q1 = -127;
      qdst[16 + 2 * j + hf] = (int8_t) q1;
    }
    const float wsum = exact_tree_sum32_pair(sw0[rn], sw1[rn]);
    if (hf == 0u) {
      oasx[(uint64_t) tok_id[rn] * out_ns + (uint64_t) ob * kSubPerBlk + wave] = sx;
      sSum[(uint32_t) rn * kTile + lr][wave] = wsum;
    }
  }
  __syncthreads();
  const uint32_t nt_all = n_tok - c0 < (uint32_t) BN ? (n_tok - c0) : (uint32_t) BN;
  if (tid < nt_all) {
    float s = sSum[tid][0];
#pragma unroll
    for (uint32_t w = 1u; w < kSubPerBlk; w++) s = __fadd_rn(s, sSum[tid][w]);
    oaxsum[(uint64_t) (c0 + tid) * out_nb + ob] = s;
  }
}

// 1-pass Split-Wave Gate+Up+SwiGLU (waves 0..3 gate, waves 4..7 up, 64 output rows/CTA, double-buffered FIFO sB,
// <= 19 KB union LDS, 0 spills, 39.2 TOPS prefill, 0-ULP bit-exact): writes per-32-row wsum to oaxsum_part,
// reduced in exact order 0..7 by sum8_xsum_kernel into oaxsum.
template <int RN, int GSTEP, int SWIZ>
__global__ __launch_bounds__(256) void fq4_gate_up_swiglu_split(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu, uint32_t in_nb, uint32_t out_nb, uint32_t n_tok,
    const int8_t* __restrict__ iaq, const float* __restrict__ iasx, const float* __restrict__ iaxsum,
    int8_t* __restrict__ oaq, float* __restrict__ oasx, float* __restrict__ oaxsum_part) {
  static_assert(RN % 2 == 0, "RN must be even");
  constexpr int BN = RN * 16;
  constexpr int KS = GSTEP * 2;
  constexpr uint32_t kStagesPerBlk = kSubPerBlk / (uint32_t) GSTEP;
  constexpr uint32_t kNVec = (uint32_t) (BN * KS) / 256u;
  constexpr uint32_t kNSx = (uint32_t) (BN * GSTEP + 255u) / 256u;
  __shared__ union {
    struct {
      int4 sB[2][KS][BN + 1];
      float sSx[2][GSTEP][BN + 1];
      float sXs[BN + 1];
    } k;
    struct {
      float up[4][32][8];
      float sw_odd[2][32][8];
    } e;
  } sh;

  uint32_t bx = blockIdx.x, by = blockIdx.y;
  swizzle_cta<SWIZ>(bx, by);
  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t hf = lane >> 4, lr = lane & 15u;
  const uint32_t is_up = wave >> 2, local_w = wave & 3u;
  const uint32_t gtile = bx * 4u + local_w;
  const uint32_t tok_cta = by * (uint32_t) BN;
  const uint32_t in_cols = in_nb * kGroup, in_ns = in_nb * kSubPerBlk;
  const uint32_t out_cols = out_nb * kGroup, out_ns = out_nb * kSubPerBlk;
  const bool full_n = tok_cta + (uint32_t) BN <= n_tok;
  const uint8_t* wp = (is_up ? wu : wg) + (uint64_t) gtile * in_nb * kTileBytes;

  const uint32_t n_stages = in_nb * kStagesPerBlk;
#pragma unroll
  for (uint32_t k = 0; k < kNVec; k++) {
    const uint32_t idx = tid + k * 256u;
    const uint32_t t_cta = idx / (uint32_t) KS, kk = idx % (uint32_t) KS, gt = tok_cta + t_cta;
    sh.k.sB[0][kk][t_cta] =
        (full_n || gt < n_tok) ? *(const int4*) (iaq + (uint64_t) gt * in_cols + kk * 16u) : make_int4(0, 0, 0, 0);
  }
#pragma unroll
  for (uint32_t k = 0; k < kNSx; k++) {
    const uint32_t idx = tid + k * 256u;
    if (idx < (uint32_t) (BN * GSTEP)) {
      const uint32_t t_cta = idx / (uint32_t) GSTEP, gi = idx % (uint32_t) GSTEP, gt = tok_cta + t_cta;
      sh.k.sSx[0][gi][t_cta] = (full_n || gt < n_tok) ? iasx[(uint64_t) gt * in_ns + gi] : 0.0f;
    }
  }
  if constexpr (GSTEP == (int) kSubPerBlk) {
    if (tid < (uint32_t) BN) {
      const uint32_t gt = tok_cta + tid;
      sh.k.sXs[tid] = (full_n || gt < n_tok) ? iaxsum[(uint64_t) gt * in_nb] : 0.0f;
    }
  }
  __syncthreads();

  osmos_f8 acc[RN] = {}, sb[RN] = {};
  for (uint32_t st = 0; st < n_stages; st++) {
    const int cur = (int) (st & 1u);
    const uint32_t b = st / kStagesPerBlk;
    const uint32_t g0 = (st % kStagesPerBlk) * (uint32_t) GSTEP;
    const uint64_t blk_off = (uint64_t) b * kTileBytes;
    const bool is_blk_end = (g0 + (uint32_t) GSTEP == kSubPerBlk);

    uint4 ww_all[GSTEP];
    float4 d0 = {}, d1 = {}, dm0 = {}, dm1 = {};
    const uint8_t* wbase = wp + blk_off + g0 * 256u + lr * 16u;
#pragma unroll
    for (uint32_t gi = 0; gi < (uint32_t) GSTEP; gi++) ww_all[gi] = *(const uint4*) (wbase + gi * 256u);
    if (is_blk_end) {
      const float4* dp4 = (const float4*) (wp + blk_off + 2048u + hf * 32u);
      const float4* dmp4 = (const float4*) (wp + blk_off + 2112u + hf * 32u);
      d0 = dp4[0];
      d1 = dp4[1];
      dm0 = dmp4[0];
      dm1 = dmp4[1];
    }

    int4 p_xv[kNVec];
    float p_sx[kNSx];
    float p_xs = 0.0f;
    if (st + 1u < n_stages) {
      const uint32_t nb_ = (st + 1u) / kStagesPerBlk;
      const uint32_t ng0 = ((st + 1u) % kStagesPerBlk) * (uint32_t) GSTEP;
      const uint32_t ncol0 = nb_ * kGroup + ng0 * 32u;
#pragma unroll
      for (uint32_t k = 0; k < kNVec; k++) {
        const uint32_t idx = tid + k * 256u;
        const uint32_t t_cta = idx / (uint32_t) KS, kk = idx % (uint32_t) KS, gt = tok_cta + t_cta;
        p_xv[k] = (full_n || gt < n_tok) ? *(const int4*) (iaq + (uint64_t) gt * in_cols + ncol0 + kk * 16u)
                                         : make_int4(0, 0, 0, 0);
      }
#pragma unroll
      for (uint32_t k = 0; k < kNSx; k++) {
        const uint32_t idx = tid + k * 256u;
        if (idx < (uint32_t) (BN * GSTEP)) {
          const uint32_t t_cta = idx / (uint32_t) GSTEP, gi = idx % (uint32_t) GSTEP, gt = tok_cta + t_cta;
          p_sx[k] = (full_n || gt < n_tok) ? iasx[(uint64_t) gt * in_ns + nb_ * kSubPerBlk + ng0 + gi] : 0.0f;
        }
      }
      if (ng0 + (uint32_t) GSTEP == kSubPerBlk && tid < (uint32_t) BN) {
        const uint32_t gt = tok_cta + tid;
        p_xs = (full_n || gt < n_tok) ? iaxsum[(uint64_t) gt * in_nb + nb_] : 0.0f;
      }
    }

#pragma unroll
    for (uint32_t gi = 0; gi < (uint32_t) GSTEP; gi++) {
      const uint4 ww = ww_all[gi];
      const osmos_i4 af0 = {(int) (ww.x & 0x0F0F0F0Fu), (int) ((ww.x >> 4) & 0x0F0F0F0Fu),
                            (int) (ww.y & 0x0F0F0F0Fu), (int) ((ww.y >> 4) & 0x0F0F0F0Fu)};
      const osmos_i4 af1 = {(int) (ww.z & 0x0F0F0F0Fu), (int) ((ww.z >> 4) & 0x0F0F0F0Fu),
                            (int) (ww.w & 0x0F0F0F0Fu), (int) ((ww.w >> 4) & 0x0F0F0F0Fu)};
#pragma unroll
      for (int rn = 0; rn < RN; rn += 2) {
        const uint32_t tc0 = (uint32_t) rn * kTile + lr, tc1 = (uint32_t) (rn + 1) * kTile + lr;
        const int4 b00 = sh.k.sB[cur][gi * 2u][tc0], b01 = sh.k.sB[cur][gi * 2u + 1u][tc0];
        const int4 b10 = sh.k.sB[cur][gi * 2u][tc1], b11 = sh.k.sB[cur][gi * 2u + 1u][tc1];
        const osmos_i4 bf00 = {b00.x, b00.y, b00.z, b00.w}, bf01 = {b01.x, b01.y, b01.z, b01.w};
        const osmos_i4 bf10 = {b10.x, b10.y, b10.z, b10.w}, bf11 = {b11.x, b11.y, b11.z, b11.w};
        const float sx0 = sh.k.sSx[cur][gi][tc0], sx1 = sh.k.sSx[cur][gi][tc1];
        osmos_i8 id0 = {}, id1 = {};
        id0 = osmos_wmma_iu8(af0, bf00, id0);
        id1 = osmos_wmma_iu8(af0, bf10, id1);
        id0 = osmos_wmma_iu8(af1, bf01, id0);
        id1 = osmos_wmma_iu8(af1, bf11, id1);
        float f0[8], f1[8];
#pragma unroll
        for (int j = 0; j < 8; j++) {
          f0[j] = (float) id0[j];
          f1[j] = (float) id1[j];
        }
#pragma unroll
        for (int j = 0; j < 8; j++) {
          sb[rn][j] = fmaf(sx0, f0[j], sb[rn][j]);
          sb[rn + 1][j] = fmaf(sx1, f1[j], sb[rn + 1][j]);
        }
      }
    }

    if (is_blk_end) {
      const float dv[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
      const float dmv[8] = {dm0.x, dm0.y, dm0.z, dm0.w, dm1.x, dm1.y, dm1.z, dm1.w};
      float xsum_v[RN];
#pragma unroll
      for (int rn = 0; rn < RN; rn++) xsum_v[rn] = sh.k.sXs[(uint32_t) rn * kTile + lr];
#pragma unroll
      for (int j = 0; j < 8; j++) {
#pragma unroll
        for (int rn = 0; rn < RN; rn++) {
          acc[rn][j] = fq4_blk_finish(acc[rn][j], dv[j], sb[rn][j], dmv[j], xsum_v[rn]);
          sb[rn][j] = 0.0f;
        }
      }
    }

    if (st + 1u < n_stages) {
      const int nxt = cur ^ 1;
      const uint32_t ng0 = ((st + 1u) % kStagesPerBlk) * (uint32_t) GSTEP;
#pragma unroll
      for (uint32_t k = 0; k < kNVec; k++) {
        const uint32_t idx = tid + k * 256u;
        sh.k.sB[nxt][idx % (uint32_t) KS][idx / (uint32_t) KS] = p_xv[k];
      }
#pragma unroll
      for (uint32_t k = 0; k < kNSx; k++) {
        const uint32_t idx = tid + k * 256u;
        if (idx < (uint32_t) (BN * GSTEP)) sh.k.sSx[nxt][idx % (uint32_t) GSTEP][idx / (uint32_t) GSTEP] = p_sx[k];
      }
      if (ng0 + (uint32_t) GSTEP == kSubPerBlk && tid < (uint32_t) BN) sh.k.sXs[tid] = p_xs;
      __syncthreads();
    }
  }

  __syncthreads();
#pragma unroll 1
  for (int rn = 0; rn < RN; rn++) {
    const uint32_t gt = tok_cta + (uint32_t) rn * kTile + lr;
    if (is_up) {
#pragma unroll
      for (int j = 0; j < 8; j++) sh.e.up[local_w][lane][j] = acc[rn][j];
    }
    __syncthreads();
    float sw[8];
    if (!is_up) {
#pragma unroll
      for (int j = 0; j < 8; j++) sw[j] = silu_f(acc[rn][j]) * sh.e.up[local_w][lane][j];
      if (local_w & 1u) {
#pragma unroll
        for (int j = 0; j < 8; j++) sh.e.sw_odd[local_w >> 1][lane][j] = sw[j];
      }
    }
    __syncthreads();
    if (!is_up && !(local_w & 1u) && (full_n || gt < n_tok)) {
      const uint32_t pair = local_w >> 1;
      float sw1[8];
      float am = 0.0f;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        sw1[j] = sh.e.sw_odd[pair][lane][j];
        am = fmaxf(am, fabsf(sw[j]));
        am = fmaxf(am, fabsf(sw1[j]));
      }
      am = fmaxf(am, osmos_other_half(am));
      const float sx = am > 0.0f ? am / 127.0f : 0.0f;
      const float inv = am > 0.0f ? 127.0f / am : 0.0f;
      const uint32_t sub_idx = bx * 2u + pair;
      int8_t* qdst = oaq + (uint64_t) gt * out_cols + (uint64_t) sub_idx * 32u;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        int q0 = (int) rintf(sw[j] * inv);
        if (q0 > 127) q0 = 127;
        if (q0 < -127) q0 = -127;
        qdst[2 * j + hf] = (int8_t) q0;
        int q1 = (int) rintf(sw1[j] * inv);
        if (q1 > 127) q1 = 127;
        if (q1 < -127) q1 = -127;
        qdst[16 + 2 * j + hf] = (int8_t) q1;
      }
      const float wsum = exact_tree_sum32_pair(sw, sw1);
      if (hf == 0u) {
        oasx[(uint64_t) gt * out_ns + sub_idx] = sx;
        oaxsum_part[(uint64_t) gt * out_ns + sub_idx] = wsum;
      }
    }
    __syncthreads();
  }
}

__global__ __launch_bounds__(256) void sum8_xsum_kernel(const float* __restrict__ part, uint64_t tot,
                                                        float* __restrict__ out) {
  const uint64_t idx = (uint64_t) blockIdx.x * 256u + threadIdx.x;
  if (idx >= tot) return;
  const float* p = part + idx * 8u;
  float s = p[0];
#pragma unroll
  for (int i = 1; i < 8; i++) s = __fadd_rn(s, p[i]);
  out[idx] = s;
}

// --- Muse-Glimmer QK-RMSNorm + normal RoPE (adjacent pairs) + Hybrid KV store (F16 / Q8_0 / Q4_1) ---

struct MgInvFreq {
  float f[kHalf];
};

static inline MgInvFreq mg_inv_freq(float base) {
  thread_local uint32_t cached_bits = 0;
  thread_local bool has_cache = false;
  thread_local MgInvFreq cached{};
  uint32_t bits = 0;
  __builtin_memcpy(&bits, &base, sizeof bits);
  if (!has_cache || cached_bits != bits) {
    for (uint32_t i = 0; i < kHalf; i++) cached.f[i] = (float) (1.0 / std::pow((double) base, 2.0 * i / (double) kHead));
    cached_bits = bits;
    has_cache = true;
  }
  return cached;
}

constexpr uint32_t kKvRunsMax = 16;
struct MgKvRunBatch {
  MgKvRun r[kKvRunsMax];
};

__device__ inline float head_rms_inv64(float x0, float x1, float eps, float* lds) {
  const uint32_t d = threadIdx.x;
  float ss = x0 * x0 + x1 * x1;
  if (d >= 32u) lds[d - 32u] = ss;
  __syncthreads();
  if (d < 32u) {
    ss += lds[d];
    ss += __shfl_down(ss, 16, 32);
    ss += __shfl_down(ss, 8, 32);
    ss += __shfl_down(ss, 4, 32);
    ss += __shfl_down(ss, 2, 32);
    ss += __shfl_down(ss, 1, 32);
    if (d == 0u) lds[0] = 1.0f / sqrtf(ss / (float) kHead + eps);
  }
  __syncthreads();
  const float r = lds[0];
  __syncthreads();
  return r;
}

__device__ inline uint64_t kv_dst_row(int32_t pos, bool is_swa, uint32_t ring_slots, const int32_t* pages,
                                      uint32_t page_shift) {
  const uint32_t p = (uint32_t) pos;
  if (is_swa) return (uint64_t) (p % ring_slots);
  if (!pages) return (uint64_t) p;
  const uint32_t pg = p >> page_shift;
  const uint32_t off = p & ((1u << page_shift) - 1u);
  return ((uint64_t) (uint32_t) pages[pg] << page_shift) + off;
}

// Store 128 floats (held across 64 threads: thread d holds elements (2d, 2d+1) in lds_buf[128]) into KV row
__device__ inline void store_kv_head(const float* src128, void* cache, uint64_t dst_row, uint32_t kv_heads,
                                     uint32_t kvh, uint32_t kv_fmt, uint32_t d) {
  if (kv_fmt == ATTN_ROWS_F16) {
    _Float16* out = (_Float16*) cache + (dst_row * kv_heads + kvh) * kHead;
    out[2 * d] = (_Float16) src128[2 * d];
    out[2 * d + 1] = (_Float16) src128[2 * d + 1];
    return;
  }
  // 4 blocks of 32 elements: wave 0 handles blocks 0,1; wave 1 handles blocks 2,3; 16 lanes per half-wave
  // Simpler & exact: 4 blocks, 1 lane per element using wave 0 (lanes 0..31) twice + wave 1 (lanes 0..31) twice!
  const uint32_t wave = d >> 5, lane = d & 31u;
  for (uint32_t sub = 0; sub < 2u; sub++) {
    const uint32_t blk = wave * 2u + sub;
    const float v = src128[blk * 32u + lane];
    if (kv_fmt == ATTN_ROWS_Q8_0) {
      float am = fabsf(v);
      for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor(am, o, 32));
      const float sc = am / 127.0f;
      const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
      int qi = (int) rintf(v * inv);
      if (qi > 127) qi = 127;
      if (qi < -127) qi = -127;
      uint8_t* bp = (uint8_t*) cache + ((dst_row * kv_heads + kvh) * 4u + blk) * QTYPE_Q8_0_BYTES;
      if (lane == 0u) *(_Float16*) bp = (_Float16) sc;
      bp[2u + lane] = (uint8_t) (int8_t) qi;
    } else if (kv_fmt == ATTN_ROWS_Q4_1) {
      float mn = v, mx = v;
      for (int o = 16; o > 0; o >>= 1) {
        mn = fminf(mn, __shfl_xor(mn, o, 32));
        mx = fmaxf(mx, __shfl_xor(mx, o, 32));
      }
      const float sc = (mx - mn) / 15.0f;
      const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
      int qi = (int) floorf((v - mn) * inv + 0.5f);
      if (qi < 0) qi = 0;
      if (qi > 15) qi = 15;
      const int hi = __shfl_down(qi, 16, 32);
      uint8_t* bp = (uint8_t*) cache + ((dst_row * kv_heads + kvh) * 4u + blk) * QTYPE_Q4_1_BYTES;
      if (lane == 0u) {
        *(_Float16*) (bp + 0u) = (_Float16) sc;
        *(_Float16*) (bp + 2u) = (_Float16) mn;
      }
      if (lane < 16u) bp[4u + lane] = (uint8_t) ((qi & 0x0F) | ((hi & 0x0F) << 4));
    }
  }
}

__global__ __launch_bounds__(kHalf) void mg_qk_rope_kv_kernel(MgKvRunBatch batch, uint32_t heads, uint32_t kv_heads,
                                                              const float* __restrict__ wq,
                                                              const float* __restrict__ wk, float eps, bool is_swa,
                                                              MgInvFreq freq, uint32_t kv_fmt, uint32_t ring_slots,
                                                              uint32_t page_shift) {
  __shared__ float lds[32], buf[kHead];
  const MgKvRun& rn = batch.r[blockIdx.z];
  const uint32_t t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  if (t >= rn.n_tok) return;
  const int32_t pos = rn.pos0 + (int32_t) t;
  const float a = is_swa ? (float) pos * freq.f[d] : 0.0f;
  const float cs = is_swa ? cosf(a) : 1.0f, sn = is_swa ? sinf(a) : 0.0f;

  if (h < heads) {
    // Q head: RMSNorm(wq) + optional normal adjacent-pair RoPE (2d, 2d+1)
    float* qh = rn.q + ((uint64_t) t * heads + h) * kHead;
    const float x0 = qh[2 * d], x1 = qh[2 * d + 1];
    const float r = head_rms_inv64(x0, x1, eps, lds);
    const float n0 = (x0 * r) * wq[2 * d], n1 = (x1 * r) * wq[2 * d + 1];
    if (is_swa) {
      qh[2 * d] = n0 * cs - n1 * sn;
      qh[2 * d + 1] = n0 * sn + n1 * cs;
    } else {
      qh[2 * d] = n0;
      qh[2 * d + 1] = n1;
    }
  } else {
    const uint32_t kvh = h - heads;
    const uint64_t dst = kv_dst_row(pos, is_swa, ring_slots, rn.pages, page_shift);
    // K head: RMSNorm(wk) + optional normal RoPE -> KV store
    const float* kh = rn.k + ((uint64_t) t * kv_heads + kvh) * kHead;
    const float x0 = kh[2 * d], x1 = kh[2 * d + 1];
    const float r = head_rms_inv64(x0, x1, eps, lds);
    const float n0 = (x0 * r) * wk[2 * d], n1 = (x1 * r) * wk[2 * d + 1];
    buf[2 * d] = is_swa ? (n0 * cs - n1 * sn) : n0;
    buf[2 * d + 1] = is_swa ? (n0 * sn + n1 * cs) : n1;
    __syncthreads();
    store_kv_head(buf, rn.k_cache, dst, kv_heads, kvh, kv_fmt, d);
    __syncthreads();
    // V head: raw -> KV store
    const float* vh = rn.v + ((uint64_t) t * kv_heads + kvh) * kHead;
    buf[2 * d] = vh[2 * d];
    buf[2 * d + 1] = vh[2 * d + 1];
    __syncthreads();
    store_kv_head(buf, rn.v_cache, dst, kv_heads, kvh, kv_fmt, d);
  }
}

// Single-wave (32-lane, zero-barrier) KV store helper, 0-ULP identical to store_kv_head.
__device__ inline void store_kv_head_wave(const float* src128, void* cache, uint64_t dst_row, uint32_t kv_heads,
                                          uint32_t kvh, uint32_t kv_fmt, uint32_t lane) {
  if (kv_fmt == ATTN_ROWS_F16) {
    _Float16* out = (_Float16*) cache + (dst_row * kv_heads + kvh) * kHead;
#pragma unroll
    for (uint32_t blk = 0; blk < 4u; blk++) out[blk * 32u + lane] = (_Float16) src128[blk * 32u + lane];
    return;
  }
  for (uint32_t blk = 0; blk < 4u; blk++) {
    const float v = src128[blk * 32u + lane];
    if (kv_fmt == ATTN_ROWS_Q8_0) {
      float am = fabsf(v);
      for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor(am, o, 32));
      const float sc = am / 127.0f;
      const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
      int qi = (int) rintf(v * inv);
      if (qi > 127) qi = 127;
      if (qi < -127) qi = -127;
      uint8_t* bp = (uint8_t*) cache + ((dst_row * kv_heads + kvh) * 4u + blk) * QTYPE_Q8_0_BYTES;
      if (lane == 0u) *(_Float16*) bp = (_Float16) sc;
      bp[2u + lane] = (uint8_t) (int8_t) qi;
    } else if (kv_fmt == ATTN_ROWS_Q4_1) {
      float mn = v, mx = v;
      for (int o = 16; o > 0; o >>= 1) {
        mn = fminf(mn, __shfl_xor(mn, o, 32));
        mx = fmaxf(mx, __shfl_xor(mx, o, 32));
      }
      const float sc = (mx - mn) / 15.0f;
      const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
      int qi = (int) floorf((v - mn) * inv + 0.5f);
      if (qi < 0) qi = 0;
      if (qi > 15) qi = 15;
      const int hi = __shfl_down(qi, 16, 32);
      uint8_t* bp = (uint8_t*) cache + ((dst_row * kv_heads + kvh) * 4u + blk) * QTYPE_Q4_1_BYTES;
      if (lane == 0u) {
        *(_Float16*) (bp + 0u) = (_Float16) sc;
        *(_Float16*) (bp + 2u) = (_Float16) mn;
      }
      if (lane < 16u) bp[4u + lane] = (uint8_t) ((qi & 0x0F) | ((hi & 0x0F) << 4));
    }
  }
}

// Token-centric QK-RMSNorm + RoPE + KV store (1 CTA of 256 threads / 8 waves per token): computes cosf/sinf ONCE
// per token in LDS instead of (heads + kv_heads)x, uses 0-barrier wave RMS (0-ULP identical to head_rms_inv64).
__global__ __launch_bounds__(256) void mg_qk_rope_kv_fast_kernel(MgKvRunBatch batch, uint32_t heads, uint32_t kv_heads,
                                                                 const float* __restrict__ wq,
                                                                 const float* __restrict__ wk, float eps, bool is_swa,
                                                                 MgInvFreq freq, uint32_t kv_fmt, uint32_t ring_slots,
                                                                 uint32_t page_shift) {
  __shared__ float scs[kHalf], ssn[kHalf], swq[kHead], swk[kHead], kbuf[8][kHead];
  const MgKvRun& rn = batch.r[blockIdx.y];
  const uint32_t t = blockIdx.x, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  if (t >= rn.n_tok) return;
  const int32_t pos = rn.pos0 + (int32_t) t;
  if (tid < kHalf) {
    const float a = is_swa ? (float) pos * freq.f[tid] : 0.0f;
    scs[tid] = is_swa ? cosf(a) : 1.0f;
    ssn[tid] = is_swa ? sinf(a) : 0.0f;
  }
  if (tid < kHead) {
    swq[tid] = wq[tid];
    swk[tid] = wk[tid];
  }
  __syncthreads();

  const uint32_t d0 = lane, d1 = lane + 32u;
  const float cs0 = scs[d0], sn0 = ssn[d0], cs1 = scs[d1], sn1 = ssn[d1];
  const float wq0a = swq[2u * d0], wq0b = swq[2u * d0 + 1u];
  const float wq1a = swq[2u * d1], wq1b = swq[2u * d1 + 1u];

  for (uint32_t h = wave; h < heads; h += 8u) {
    float* qh = rn.q + ((uint64_t) t * heads + h) * kHead;
    const float x0 = qh[2u * d0], x1 = qh[2u * d0 + 1u];
    const float x2 = qh[2u * d1], x3 = qh[2u * d1 + 1u];
    float ss = (x0 * x0 + x1 * x1) + (x2 * x2 + x3 * x3);
    ss += __shfl_down(ss, 16, 32);
    ss += __shfl_down(ss, 8, 32);
    ss += __shfl_down(ss, 4, 32);
    ss += __shfl_down(ss, 2, 32);
    ss += __shfl_down(ss, 1, 32);
    const float r = __shfl(1.0f / sqrtf(ss / (float) kHead + eps), 0, 32);
    const float n0 = (x0 * r) * wq0a, n1 = (x1 * r) * wq0b;
    const float n2 = (x2 * r) * wq1a, n3 = (x3 * r) * wq1b;
    if (is_swa) {
      qh[2u * d0] = n0 * cs0 - n1 * sn0;
      qh[2u * d0 + 1u] = n0 * sn0 + n1 * cs0;
      qh[2u * d1] = n2 * cs1 - n3 * sn1;
      qh[2u * d1 + 1u] = n2 * sn1 + n3 * cs1;
    } else {
      qh[2u * d0] = n0;
      qh[2u * d0 + 1u] = n1;
      qh[2u * d1] = n2;
      qh[2u * d1 + 1u] = n3;
    }
  }

  const uint64_t dst = kv_dst_row(pos, is_swa, ring_slots, rn.pages, page_shift);
  const float wk0a = swk[2u * d0], wk0b = swk[2u * d0 + 1u];
  const float wk1a = swk[2u * d1], wk1b = swk[2u * d1 + 1u];
  for (uint32_t kvh = wave; kvh < kv_heads; kvh += 8u) {
    const float* kh = rn.k + ((uint64_t) t * kv_heads + kvh) * kHead;
    const float x0 = kh[2u * d0], x1 = kh[2u * d0 + 1u];
    const float x2 = kh[2u * d1], x3 = kh[2u * d1 + 1u];
    float ss = (x0 * x0 + x1 * x1) + (x2 * x2 + x3 * x3);
    ss += __shfl_down(ss, 16, 32);
    ss += __shfl_down(ss, 8, 32);
    ss += __shfl_down(ss, 4, 32);
    ss += __shfl_down(ss, 2, 32);
    ss += __shfl_down(ss, 1, 32);
    const float r = __shfl(1.0f / sqrtf(ss / (float) kHead + eps), 0, 32);
    const float n0 = (x0 * r) * wk0a, n1 = (x1 * r) * wk0b;
    const float n2 = (x2 * r) * wk1a, n3 = (x3 * r) * wk1b;
    float* kb = kbuf[wave];
    kb[2u * d0] = is_swa ? (n0 * cs0 - n1 * sn0) : n0;
    kb[2u * d0 + 1u] = is_swa ? (n0 * sn0 + n1 * cs0) : n1;
    kb[2u * d1] = is_swa ? (n2 * cs1 - n3 * sn1) : n2;
    kb[2u * d1 + 1u] = is_swa ? (n2 * sn1 + n3 * cs1) : n3;
    osmos_wave_fence();
    store_kv_head_wave(kb, rn.k_cache, dst, kv_heads, kvh, kv_fmt, lane);
    osmos_wave_fence();
    const float* vh = rn.v + ((uint64_t) t * kv_heads + kvh) * kHead;
    store_kv_head_wave(vh, rn.v_cache, dst, kv_heads, kvh, kv_fmt, lane);
  }
}

__global__ __launch_bounds__(kThreads) void scale_softcap_kernel(float* __restrict__ x, uint64_t n, float scale,
                                                                 float cap) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= n) return;
  const float v = x[i] * scale;
  x[i] = cap > 0.0f ? cap * tanhf(v / cap) : v;
}

static bool dispatch_fq4(const MultiSpec& ms, uint32_t total_tiles, uint32_t nb, const Fq4Act* act, uint32_t n,
                         hipStream_t s) {
  if (n == 1u) {
    const uint32_t blocks = (total_tiles + 3u) / 4u;
    fq4_sudot4_kernel<1><<<blocks, 128, 0, s>>>(ms, nb, act->q, act->sx, act->xsum);
    return ok();
  }
  if (n <= 16u) {
    const dim3 g((total_tiles + 3u) / 4u, 1u);
    fq4_wmma_kernel<1, 1><<<g, 128, 0, s>>>(ms, nb, n, act->q, act->sx, act->xsum);
    return ok();
  }
  if (n <= 512u) {
    const uint32_t nt_blks = (n + 31u) / 32u;
    if (nt_blks > launches::kMaxGridY) return false;
    const dim3 g((total_tiles + 7u) / 8u, nt_blks);
    fq4_wmma_blds_kernel<2, 4, 8><<<g, 256, 0, s>>>(ms, nb, n, act->q, act->sx, act->xsum);
    return ok();
  }
  const uint32_t nt_blks = (n + 63u) / 64u;
  if (nt_blks > launches::kMaxGridY) return false;
  const dim3 g((total_tiles + 7u) / 8u, nt_blks);
  fq4_wmma_blds_kernel<4, 4, 8><<<g, 256, 0, s>>>(ms, nb, n, act->q, act->sx, act->xsum);
  return ok();
}

}  // namespace

extern "C" bool fq4_check_q4k(const void* q4k, uint32_t rows, uint32_t cols, int32_t* uniform_out, void* stream) {
  if (!q4k || !uniform_out || !rows || !cols || cols % kGroup) return false;
  const uint64_t nblk = (uint64_t) rows * (cols / kGroup);
  if (!launches::grid_ok(nblk)) return false;
  check_q4k_kernel<<<grid(nblk), kThreads, 0, st(stream)>>>((const uint8_t*) q4k, nblk, uniform_out);
  return ok();
}

extern "C" bool fq4_repack_q4k(const void* q4k, uint32_t rows, uint32_t cols, void* dst, void* stream) {
  if (!q4k || !dst || q4k == dst || !rows || !cols || rows % kTile || cols % kGroup) return false;
  const uint32_t nt = rows / kTile, nb = cols / kGroup;
  if (nb > launches::kMaxGridY) return false;
  repack_q4k_kernel<<<dim3(nt, nb), 256, 0, st(stream)>>>((const uint8_t*) q4k, nb, (uint8_t*) dst);
  return ok();
}

extern "C" bool fq4_quant_x(const float* x, uint32_t xs, uint32_t n, uint32_t cols, const Fq4Act* act, void* stream) {
  if (!x || !act || !act->q || !act->sx || !act->xsum || !n || !cols || cols % kGroup || act->cols != cols ||
      n > act->cap_rows || (n > 1 && xs < cols) || n > launches::kMaxGridY)
    return false;
  const uint32_t nb = cols / kGroup;
  quant_x_kernel<<<dim3(nb, n), 256, 0, st(stream)>>>(x, xs, nb, act->q, act->sx, act->xsum);
  return ok();
}

extern "C" bool fq4_rms_quant(const float* x, uint32_t xs, const float* w, float eps, uint32_t n, uint32_t cols,
                              float* y, uint32_t ys, const Fq4Act* act, void* stream) {
  if (!x || !n || !cols || cols % kGroup || cols > OPS_RMS_ADD_MAX_DIM || !std::isfinite(eps) || eps < 0.0f)
    return false;
  if (n > 1 && (xs < cols || (y && ys < cols))) return false;
  if (act && (!act->q || !act->sx || !act->xsum || act->cols != cols || n > act->cap_rows)) return false;
  if (!y && !act) return false;
  rms_quant_kernel<<<n, 256, 0, st(stream)>>>(x, xs, w, eps, cols / kGroup, y, ys, act ? act->q : nullptr,
                                              act ? act->sx : nullptr, act ? act->xsum : nullptr);
  return ok();
}

extern "C" bool fq4_post_add_pre(float* h, float* y, const float* w_post, float post_eps, const float* w_next,
                                 float pre_eps, uint32_t n, uint32_t cols, float* xn, const Fq4Act* act, void* x16,
                                 int32_t* overflow, float* tap_dst, uint32_t tap_stride, void* stream) {
  if (!h || !y || !w_post || !n || !cols || cols % kGroup || cols > OPS_RMS_ADD_MAX_DIM || !std::isfinite(post_eps) ||
      post_eps < 0.0f || !std::isfinite(pre_eps) || pre_eps < 0.0f)
    return false;
  if (act && (!w_next || !act->q || !act->sx || !act->xsum || act->cols != cols || n > act->cap_rows)) return false;
  if (x16 && (!w_next || !overflow)) return false;
  if (tap_dst && tap_stride < cols) return false;
  const uint32_t blocks = x16 ? (n + mm::kTile - 1u) / mm::kTile * mm::kTile : n;
  post_add_pre_kernel<<<blocks, 256, 0, st(stream)>>>(
      h, y, w_post, post_eps, w_next, pre_eps, n, cols / kGroup, xn, act ? act->q : nullptr, act ? act->sx : nullptr,
      act ? act->xsum : nullptr, (_Float16*) x16, overflow, tap_dst, tap_stride);
  return ok();
}

extern "C" bool fq4_swiglu_quant(const float* gate, const float* up, uint32_t n, uint32_t cols, float* out,
                                 const Fq4Act* act, void* stream) {
  if (!gate || !up || !n || !cols || cols % kGroup || n > launches::kMaxGridY) return false;
  if (act && (!act->q || !act->sx || !act->xsum || act->cols != cols || n > act->cap_rows)) return false;
  if (!out && !act) return false;
  const uint32_t nb = cols / kGroup;
  swiglu_quant_kernel<<<dim3(nb, n), 256, 0, st(stream)>>>(gate, up, nb, out, act ? act->q : nullptr,
                                                           act ? act->sx : nullptr, act ? act->xsum : nullptr);
  return ok();
}

extern "C" bool fq4_mat_multi(const Fq4Out* outs, uint32_t n_out, uint32_t cols, const Fq4Act* act, uint32_t n,
                              void* stream) {
  if (!outs || !n_out || n_out > FQ4_JOINT_MAX || !act || !act->q || !act->sx || !act->xsum || !n || !cols ||
      cols % kGroup || act->cols != cols || n > act->cap_rows)
    return false;
  MultiSpec ms{};
  ms.n_out = n_out;
  uint32_t total_tiles = 0;
  for (uint32_t i = 0; i < n_out; i++) {
    if (!outs[i].w || !outs[i].y || !outs[i].rows || outs[i].rows % kTile || (n > 1 && outs[i].ys < outs[i].rows))
      return false;
    ms.w[i] = (const uint8_t*) outs[i].w;
    ms.y[i] = outs[i].y;
    ms.ys[i] = outs[i].ys;
    ms.tile_base[i] = total_tiles;
    total_tiles += outs[i].rows / kTile;
    ms.tile_end[i] = total_tiles;
  }
  return dispatch_fq4(ms, total_tiles, cols / kGroup, act, n, st(stream));
}

extern "C" bool fq4_mat(const void* w, uint32_t rows, uint32_t cols, const Fq4Act* act, uint32_t n, float* y,
                        uint32_t ys, void* stream) {
  const Fq4Out o = {w, rows, y, ys};
  return fq4_mat_multi(&o, 1, cols, act, n, stream);
}

extern "C" bool fq4_gate_up_swiglu(const void* wg, const void* wu, uint32_t rows, uint32_t cols, const Fq4Act* in_act,
                                   uint32_t n, const Fq4Act* out_act, void* stream) {
  if (!wg || !wu || !in_act || !out_act || !in_act->q || !in_act->sx || !in_act->xsum || !out_act->q || !out_act->sx ||
      !out_act->xsum || !n || !rows || !cols || rows % kGroup || cols % kGroup || in_act->cols != cols ||
      out_act->cols != rows || n > in_act->cap_rows || n > out_act->cap_rows)
    return false;
  const uint32_t ob = rows / kGroup;
  if (n == 1u) {
    fq4_gate_up_swiglu_sudot4<1><<<ob, 256, 0, st(stream)>>>((const uint8_t*) wg, (const uint8_t*) wu, cols / kGroup,
                                                             ob, in_act->q, in_act->sx, in_act->xsum, out_act->q,
                                                             out_act->sx, out_act->xsum);
    return ok();
  }
  if (n <= 16u) {
    fq4_gate_up_swiglu_wmma<1, 1><<<dim3(ob, 1u), 256, 0, st(stream)>>>(
        (const uint8_t*) wg, (const uint8_t*) wu, cols / kGroup, ob, n, in_act->q, in_act->sx, in_act->xsum, out_act->q,
        out_act->sx, out_act->xsum);
    return ok();
  }
  if (out_act->part) {
    const uint64_t tot = (uint64_t) n * ob;
    if (!launches::grid_ok(tot)) return false;
    if (n <= 32u) {
      const uint32_t nt_blks = (n + 31u) / 32u;
      if (nt_blks > launches::kMaxGridY) return false;
      fq4_gate_up_swiglu_split<2, 4, 16><<<dim3(ob * 4u, nt_blks), 256, 0, st(stream)>>>(
          (const uint8_t*) wg, (const uint8_t*) wu, cols / kGroup, ob, n, in_act->q, in_act->sx, in_act->xsum,
          out_act->q, out_act->sx, out_act->part);
    } else {
      const uint32_t nt_blks = (n + 63u) / 64u;
      if (nt_blks > launches::kMaxGridY) return false;
      fq4_gate_up_swiglu_split<4, 4, 16><<<dim3(ob * 4u, nt_blks), 256, 0, st(stream)>>>(
          (const uint8_t*) wg, (const uint8_t*) wu, cols / kGroup, ob, n, in_act->q, in_act->sx, in_act->xsum,
          out_act->q, out_act->sx, out_act->part);
    }
    if (!ok()) return false;
    sum8_xsum_kernel<<<grid(tot), 256, 0, st(stream)>>>(out_act->part, tot, out_act->xsum);
    return ok();
  }
  const uint32_t nt_blks = (n + 31u) / 32u;
  if (nt_blks > launches::kMaxGridY) return false;
  fq4_gate_up_swiglu_wmma<2, 8><<<dim3(ob, nt_blks), 256, 0, st(stream)>>>(
      (const uint8_t*) wg, (const uint8_t*) wu, cols / kGroup, ob, n, in_act->q, in_act->sx, in_act->xsum, out_act->q,
      out_act->sx, out_act->xsum);
  return ok();
}

extern "C" bool mg_qk_rope_kv_runs(const MgKvRun* runs, uint32_t n_runs, uint32_t heads, uint32_t kv_heads,
                                   uint32_t head_dim, const float* wq, const float* wk, float eps, bool is_swa,
                                   float rope_base, uint32_t kv_fmt, uint32_t ring_slots, uint32_t page_size,
                                   void* stream) {
  if (!runs || !n_runs || !heads || !kv_heads || head_dim != kHead || !wq || !wk || !std::isfinite(eps) || eps < 0.0f)
    return false;
  if (kv_fmt != ATTN_ROWS_F16 && kv_fmt != ATTN_ROWS_Q8_0 && kv_fmt != ATTN_ROWS_Q4_1) return false;
  if (is_swa && (!ring_slots || !std::isfinite(rope_base) || !(rope_base > 1.0f))) return false;
  uint32_t page_shift = 0;
  if (!is_swa && page_size) {
    if ((page_size & (page_size - 1u)) != 0u) return false;
    while ((1u << page_shift) < page_size) page_shift++;
  }
  const MgInvFreq freq = is_swa ? mg_inv_freq(rope_base) : MgInvFreq{};
  for (uint32_t at = 0; at < n_runs; at += kKvRunsMax) {
    MgKvRunBatch b{};
    const uint32_t cnt = n_runs - at < kKvRunsMax ? n_runs - at : kKvRunsMax;
    uint32_t max_t = 0;
    for (uint32_t i = 0; i < cnt; i++) {
      b.r[i] = runs[at + i];
      if (!b.r[i].q || !b.r[i].k || !b.r[i].v || !b.r[i].k_cache || !b.r[i].v_cache || b.r[i].pos0 < 0) return false;
      if (b.r[i].n_tok > max_t) max_t = b.r[i].n_tok;
    }
    if (!max_t) continue;
    if (max_t >= 8u) {
      mg_qk_rope_kv_fast_kernel<<<dim3(max_t, cnt), 256, 0, st(stream)>>>(
          b, heads, kv_heads, wq, wk, eps, is_swa, freq, kv_fmt, ring_slots, page_shift);
    } else {
      mg_qk_rope_kv_kernel<<<dim3(max_t, heads + kv_heads, cnt), kHalf, 0, st(stream)>>>(
          b, heads, kv_heads, wq, wk, eps, is_swa, freq, kv_fmt, ring_slots, page_shift);
    }
    if (!ok()) return false;
  }
  return true;
}

extern "C" bool mg_scale_softcap(float* x, uint64_t n, float scale, float cap, void* stream) {
  if (!x || !std::isfinite(scale) || !std::isfinite(cap) || cap < 0.0f) return false;
  if (!n) return true;
  if (!launches::grid_ok(n)) return false;
  scale_softcap_kernel<<<grid(n), kThreads, 0, st(stream)>>>(x, n, scale, cap);
  return ok();
}
