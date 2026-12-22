// Shared GQA-16 HD=128 transposed-WMMA primitives for attn_core_dec16.h and
// attn_core_draft_g16.h: load_q16, softmax_pack16, pv_accum16, store_partial16,
// merge_wave16 (100% 0-ULP identical).
#pragma once
#include <cstdint>

#include "port.h"

namespace attn_g16 {

constexpr int kHead = 128;
constexpr int kTile = 16;
constexpr int kCols = kHead / kTile;  // 8
constexpr int kRowLds = kHead + 8;    // 136 f16s/key
constexpr int kKeyLds = kTile + 8;    // 24 f16s/dim
constexpr uint32_t kStep = kTile;     // 16 keys per WMMA step

typedef osmos_f8 f8;
typedef uint32_t u32x8 __attribute__((ext_vector_type(8)));

#if !defined(__CUDACC__)
// load one token's G query heads (1 <= G <= 16) into B-operand fragments
// qa[0..7]; rows >= G zeroed
__device__ inline void load_qg(const float* q_tok, uint32_t kvh,
                               uint32_t g_heads, uint32_t hrow,
                               osmos_fa qa[kCols]) {
  if (hrow >= g_heads) {
#pragma unroll
    for (int g = 0; g < kCols; g++)
      qa[g] = {};
    return;
  }
  const float4* qr =
      (const float4*)(q_tok + (uint64_t)(kvh * g_heads + hrow) * kHead);
#pragma unroll
  for (int g = 0; g < kCols; g++) {
    const float4 x0 = qr[g * 4 + 0], x1 = qr[g * 4 + 1], x2 = qr[g * 4 + 2],
                 x3 = qr[g * 4 + 3];
    qa[g][0] = (_Float16)x0.x, qa[g][1] = (_Float16)x0.y,
    qa[g][2] = (_Float16)x0.z, qa[g][3] = (_Float16)x0.w;
    qa[g][4] = (_Float16)x1.x, qa[g][5] = (_Float16)x1.y,
    qa[g][6] = (_Float16)x1.z, qa[g][7] = (_Float16)x1.w;
    qa[g][8] = (_Float16)x2.x, qa[g][9] = (_Float16)x2.y,
    qa[g][10] = (_Float16)x2.z, qa[g][11] = (_Float16)x2.w;
    qa[g][12] = (_Float16)x3.x, qa[g][13] = (_Float16)x3.y,
    qa[g][14] = (_Float16)x3.z, qa[g][15] = (_Float16)x3.w;
  }
}

// load one token's 16 query heads (G == 16) into B-operand fragments qa[0..7]
__device__ inline void load_q16(const float* q_tok, uint32_t kvh, uint32_t hrow,
                                osmos_fa qa[kCols]) {
  load_qg(q_tok, kvh, kTile, hrow, qa);
}

// softmax + P^T packing for one 16-key step over active keys [lo_m, hi_m)
__device__ inline osmos_fb softmax_pack16(f8 s0, uint32_t lo_m, uint32_t hi_m,
                                          uint32_t hf, float scale, float& m,
                                          float& l, float& alpha) {
  float mx = -INFINITY;
  if (!lo_m && hi_m >= kStep) {
#pragma unroll
    for (int j = 0; j < 8; j++)
      mx = fmaxf(mx, s0[j]);
  } else {
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const uint32_t k = 2u * (uint32_t)j + hf;
      s0[j] = (k >= lo_m && k < hi_m) ? s0[j] : -INFINITY;
      mx = fmaxf(mx, s0[j]);
    }
  }
  mx = fmaxf(mx, osmos_other_half(mx)) * scale;
  const float mn = fmaxf(m, mx);
  const bool none = mn == -INFINITY;
  alpha = none ? 1.0f : osmos_exp2f(m - mn);
  const uint32_t sel0 = hf ? 0x01000504u : 0x05040100u,
                 sel1 = hf ? 0x03020706u : 0x07060302u;
  float sum = 0.0f;
  uint32_t own[4];
#pragma unroll
  for (int j = 0; j < 8; j += 2) {
    const float a = none ? 0.0f : osmos_exp2f(fmaf(s0[j], scale, -mn));
    const float b = none ? 0.0f : osmos_exp2f(fmaf(s0[j + 1], scale, -mn));
    sum += a, sum += b;
    own[j / 2] = osmos_cvt_pkrtz_u32(a, b);
  }
  u32x8 pw;
#pragma unroll
  for (int w = 0; w < 4; w++) {
    const uint32_t oth = osmos_other_half_u(own[w]);
    pw[2 * w] = osmos_perm(oth, own[w], sel0);
    pw[2 * w + 1] = osmos_perm(oth, own[w], sel1);
  }
  sum += osmos_other_half(sum);
  l = l * alpha + sum, m = mn;
  return __builtin_bit_cast(osmos_fb, pw);
}

__device__ inline void pv_accum16(const _Float16* vt, osmos_fb pb, float alpha,
                                  f8 o[kCols]) {
  const bool rescale = __any(alpha != 1.0f);
#pragma unroll
  for (int c = 0; c < kCols; c++) {
    f8 x = o[c];
    if (rescale)
      x = x * alpha;
    o[c] = osmos_mma(osmos_load_a(vt + c * kTile * kKeyLds, kKeyLds), pb, x);
  }
}

__device__ inline void store_partial_g(float* ml, float* po, uint32_t kv_heads,
                                       uint32_t g_heads, uint32_t kvh,
                                       uint32_t hrow, uint32_t hf,
                                       uint32_t chunk_base, uint32_t nc,
                                       uint32_t chunk, float m, float l,
                                       const f8 o[kCols]) {
  if (hrow >= g_heads)
    return;
  const uint32_t cb = (uint32_t)osmos_readfirstlane((int)chunk_base);
  const uint32_t nch = (uint32_t)osmos_readfirstlane((int)nc);
  const uint64_t cslot = (uint64_t)cb * kv_heads + (uint64_t)kvh * nch + chunk;
  if (!hf)
    ((float2*)ml)[cslot * g_heads + hrow] = make_float2(m, l);
  float* base = po + cslot * ((uint64_t)kHead * g_heads);
  const uint32_t voff = hf * g_heads + hrow;
  const uint32_t dstep = 2u * g_heads, cstep = (uint32_t)kTile * g_heads;
#pragma unroll
  for (int c = 0; c < kCols; c++) {
    float* bc = base + (uint64_t)c * cstep;
#pragma unroll
    for (int j = 0; j < 8; j++)
      bc[voff + j * dstep] = o[c][j];
  }
}

__device__ inline void store_partial16(float* ml, float* po, uint32_t kv_heads,
                                       uint32_t kvh, uint32_t hrow, uint32_t hf,
                                       uint32_t chunk_base, uint32_t nc,
                                       uint32_t chunk, float m, float l,
                                       const f8 o[kCols]) {
  store_partial_g(ml, po, kv_heads, kTile, kvh, hrow, hf, chunk_base, nc, chunk,
                  m, l, o);
}

// Zero-LDS, zero-barrier split-K merge over compact
// [tok][kvh][chunk][dim][hrow] partials (stride g_heads <= 16): hf=0 and hf=1
// load/exp2f even & odd chunks in parallel (8 chunks/iter pipelined) and
// accumulate in exact c = 0..nc-1 order. Valid in hf == 0 lanes (hrow <
// g_heads).
__device__ inline float merge_wave_g(const float* ml, const float* po,
                                     uint32_t kv_heads, uint32_t g_heads,
                                     uint32_t kvh, uint32_t dim,
                                     uint32_t chunk_base, uint32_t nc,
                                     uint32_t hrow, uint32_t hf) {
  const uint64_t cslot0 = (uint64_t)chunk_base * kv_heads + (uint64_t)kvh * nc;
  const uint64_t po_step = (uint64_t)kHead * g_heads;
  const float2* ml_g = (const float2*)ml + cslot0 * g_heads;
  const float* po_g = po + cslot0 * po_step + (uint64_t)dim * g_heads + hrow;
  if (nc == 1u) {
    if (!hf) {
      const float s = ml_g[hrow].y;
      return s > 0.0f ? po_g[0] / s : 0.0f;
    }
    return 0.0f;
  }
  float mx = -INFINITY;
  for (uint32_t c = hf; c < nc; c += 2u)
    mx = fmaxf(mx, ml_g[(uint64_t)c * g_heads + hrow].x);
  mx = fmaxf(mx, osmos_other_half(mx));
  float sum = 0.0f, acc = 0.0f;
  uint32_t c = 0;
  for (; c + 8u <= nc; c += 8u) {
    const float2 p0 = ml_g[(uint64_t)(c + 0 + hf) * g_heads + hrow];
    const float2 p1 = ml_g[(uint64_t)(c + 2 + hf) * g_heads + hrow];
    const float2 p2 = ml_g[(uint64_t)(c + 4 + hf) * g_heads + hrow];
    const float2 p3 = ml_g[(uint64_t)(c + 6 + hf) * g_heads + hrow];
    const float v0 = po_g[(uint64_t)(c + 0 + hf) * po_step];
    const float v1 = po_g[(uint64_t)(c + 2 + hf) * po_step];
    const float v2 = po_g[(uint64_t)(c + 4 + hf) * po_step];
    const float v3 = po_g[(uint64_t)(c + 6 + hf) * po_step];
    const float w0 =
        (mx == -INFINITY || p0.x == -INFINITY) ? 0.0f : osmos_exp2f(p0.x - mx);
    const float w1 =
        (mx == -INFINITY || p1.x == -INFINITY) ? 0.0f : osmos_exp2f(p1.x - mx);
    const float w2 =
        (mx == -INFINITY || p2.x == -INFINITY) ? 0.0f : osmos_exp2f(p2.x - mx);
    const float w3 =
        (mx == -INFINITY || p3.x == -INFINITY) ? 0.0f : osmos_exp2f(p3.x - mx);
    const float s0 = p0.y * w0, s1 = p1.y * w1, s2 = p2.y * w2, s3 = p3.y * w3;
    const float a0 = v0 * w0, a1 = v1 * w1, a2 = v2 * w2, a3 = v3 * w3;
    const float s0o = osmos_other_half(s0), a0o = osmos_other_half(a0);
    const float s1o = osmos_other_half(s1), a1o = osmos_other_half(a1);
    const float s2o = osmos_other_half(s2), a2o = osmos_other_half(a2);
    const float s3o = osmos_other_half(s3), a3o = osmos_other_half(a3);
    if (!hf) {
      sum += s0, sum += s0o, acc += a0, acc += a0o;
      sum += s1, sum += s1o, acc += a1, acc += a1o;
      sum += s2, sum += s2o, acc += a2, acc += a2o;
      sum += s3, sum += s3o, acc += a3, acc += a3o;
    }
  }
  for (; c + 2u <= nc; c += 2u) {
    const float2 p0 = ml_g[(uint64_t)(c + hf) * g_heads + hrow];
    const float v0 = po_g[(uint64_t)(c + hf) * po_step];
    const float w0 =
        (mx == -INFINITY || p0.x == -INFINITY) ? 0.0f : osmos_exp2f(p0.x - mx);
    const float s0 = p0.y * w0, a0 = v0 * w0;
    const float s0o = osmos_other_half(s0), a0o = osmos_other_half(a0);
    if (!hf)
      sum += s0, sum += s0o, acc += a0, acc += a0o;
  }
  if (c < nc && !hf) {
    const float2 p = ml_g[(uint64_t)c * g_heads + hrow];
    const float w =
        (mx == -INFINITY || p.x == -INFINITY) ? 0.0f : osmos_exp2f(p.x - mx);
    sum += p.y * w;
    acc += po_g[(uint64_t)c * po_step] * w;
  }
  return (!hf && sum > 0.0f) ? acc / sum : 0.0f;
}

__device__ inline float merge_wave16(const float* ml, const float* po,
                                     uint32_t kv_heads, uint32_t kvh,
                                     uint32_t dim, uint32_t chunk_base,
                                     uint32_t nc, uint32_t hrow, uint32_t hf) {
  return merge_wave_g(ml, po, kv_heads, kTile, kvh, dim, chunk_base, nc, hrow,
                      hf);
}
#endif  // !defined(__CUDACC__)

}  // namespace attn_g16
