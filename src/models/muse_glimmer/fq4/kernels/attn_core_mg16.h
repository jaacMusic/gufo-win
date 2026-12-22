// Muse-Glimmer-1.5 hybrid attention (G == 16, HD == 128, ATTN_GATE_VALUE, F16 /
// Q8_0 / Q4_1, SWA ring or paged global): fixed absolute chunk boundaries (128
// keys for SWA and Global [0, 4096), 512 keys for Global >= 4096) with unified
// 8-wave / 16-wave shared KV reads across both whole and boundary/tail chunks,
// merged via attn_g16::merge_wave16. Strict 0-ULP identical across M = 1
// decode, M = 16 DFlash-2 verify, M = 512 prefill, and S = 1..64 concurrent
// batches.
#pragma once
#include <cstdint>

#include "attn_g16_common.h"
#include "block.h"
#include "launch.h"
#include "port.h"
#include "quant.h"
#include "x16side.h"

extern "C" {
#include "osmos/gpu/attn_core.h"
#include "osmos/gpu/q4x_ops.h"
}

namespace attn_mg16 {

using launches::ok;
using launches::st;

using attn_g16::f8;
using attn_g16::kCols;
using attn_g16::kHead;
using attn_g16::kKeyLds;
using attn_g16::kRowLds;
using attn_g16::kStep;
using attn_g16::kTile;
#if !defined(__CUDACC__)
using attn_g16::load_q16;
using attn_g16::merge_wave16;
using attn_g16::pv_accum16;
using attn_g16::softmax_pack16;
using attn_g16::store_partial16;
#endif

constexpr uint32_t kSmallChunk = 128;
constexpr uint32_t kBigChunk = 512;
constexpr uint32_t kSmallCnt = 32;
constexpr uint32_t kSmallEnd = kSmallCnt * kSmallChunk;  // 4096
constexpr uint32_t kGrpMax = 16;
constexpr uint32_t kGrpBatch = 32;
constexpr uint32_t kMergeBatch = 128;

// F32 is a gufo-win addition: the Muse runtime's KV cache is F32 rows, so the
// kernel converts to f16 at load instead of storing a second format.
enum class Fmt : uint32_t { F16 = 0, Q8_0 = 1, Q4_1 = 2, F32 = 3 };

__host__ __device__ inline uint32_t chunk_start(uint32_t c, bool swa) {
  if (swa || c < kSmallCnt)
    return c * kSmallChunk;
  return kSmallEnd + (c - kSmallCnt) * kBigChunk;
}
__host__ __device__ inline uint32_t chunk_len(uint32_t c, bool swa) {
  return (swa || c < kSmallCnt) ? kSmallChunk : kBigChunk;
}
__host__ __device__ inline uint32_t chunk_of_pos(uint32_t pos, bool swa) {
  if (swa || pos < kSmallEnd)
    return pos / kSmallChunk;
  return kSmallCnt + (pos - kSmallEnd) / kBigChunk;
}

inline uint64_t scratch_bytes(uint32_t max_tokens, uint32_t heads,
                              uint32_t max_keys, uint32_t window) {
  const bool swa = window != 0;
  const uint64_t max_nc =
      swa ? ((uint64_t)window / kSmallChunk + 2ull)
          : ((uint64_t)chunk_of_pos(max_keys, false) + 2ull);
  const uint64_t toks = max_tokens < 64u ? 64u : max_tokens;
  const uint64_t slots = max_nc * (toks < 64u ? toks : 64u);
  const uint64_t min_slots = max_nc * kGrpMax;
  const uint64_t use = slots > min_slots ? slots : min_slots;
  return use * (uint64_t)heads * (kHead + 2) * sizeof(float);
}

#if !defined(__CUDACC__)

__device__ inline uint64_t row_bytes_of(uint32_t kv_heads, Fmt fmt) {
  if (fmt == Fmt::F32)
    return (uint64_t)kv_heads * kHead * sizeof(float);
  if (fmt == Fmt::F16)
    return (uint64_t)kv_heads * kHead * sizeof(_Float16);
  if (fmt == Fmt::Q8_0)
    return (uint64_t)kv_heads * (kHead / QTYPE_Q8_0_VALUES) * QTYPE_Q8_0_BYTES;
  return (uint64_t)kv_heads * (kHead / QTYPE_Q4_1_VALUES) * QTYPE_Q4_1_BYTES;
}

__device__ inline uint64_t kvh_off_of(uint32_t kvh, Fmt fmt) {
  if (fmt == Fmt::F32)
    return (uint64_t)kvh * kHead * sizeof(float);
  if (fmt == Fmt::F16)
    return (uint64_t)kvh * kHead * sizeof(_Float16);
  if (fmt == Fmt::Q8_0)
    return (uint64_t)kvh * (kHead / QTYPE_Q8_0_VALUES) * QTYPE_Q8_0_BYTES;
  return (uint64_t)kvh * (kHead / QTYPE_Q4_1_VALUES) * QTYPE_Q4_1_BYTES;
}

__device__ inline uint64_t phys_row(uint32_t key_pos, uint32_t ring_slots,
                                    const int32_t* pages, uint32_t page_shift) {
  if (ring_slots)
    return (uint64_t)(key_pos % ring_slots);
  if (!pages)
    return (uint64_t)key_pos;
  const uint32_t pg =
      (uint32_t)osmos_readfirstlane((int)(key_pos >> page_shift));
  const uint32_t pp = (uint32_t)osmos_readfirstlane(pages[pg]);
  return ((uint64_t)pp << page_shift) + (key_pos & ((1u << page_shift) - 1u));
}

// Decode 8 values from KV cache row `base` starting at dim `d` (multiple of 8)
// into 4 packed f16 pairs (uint4)
template<Fmt FMT>
__device__ inline uint4 load8_f16(const uint8_t* base, uint32_t d) {
  if constexpr (FMT == Fmt::F32) {
    // F32 rows: eight floats converted to the same packed f16 pairs the f16
    // path loads (the WMMA operands are f16 everywhere else in this kernel).
    const float* b = (const float*)(base + (uint64_t)d * 4u);
    _Float16 h[8];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const float4 x = ((const float4*)b)[i];
      h[4 * i + 0] = (_Float16)x.x;
      h[4 * i + 1] = (_Float16)x.y;
      h[4 * i + 2] = (_Float16)x.z;
      h[4 * i + 3] = (_Float16)x.w;
    }
    uint4 out;
    __builtin_memcpy(&out, h, 16);
    return out;
  } else if constexpr (FMT == Fmt::F16) {
    return *(const uint4*)(base + d * 2u);
  } else if constexpr (FMT == Fmt::Q8_0) {
    const uint8_t* b = base + (d >> 5) * QTYPE_Q8_0_BYTES;
    const uint32_t d2 = osmos_f16_splat(*(const uint16_t*)b);
    uint64_t q;
    __builtin_memcpy(&q, b + 2u + (d & 31u), 8);
    uint32_t w0, w1, w2, w3;
    osmos_q8_dequant4_u32((uint32_t)q, d2, w0, w1);
    osmos_q8_dequant4_u32((uint32_t)(q >> 32), d2, w2, w3);
    return make_uint4(w0, w1, w2, w3);
  } else {
    // Q4_1: 20 B / 32 vals (f16 d, f16 m, 16 B nibbles: vals 0..15 low
    // nibbles, 16..31 high; 4-byte aligned)
    const uint8_t* b = base + (d >> 5) * QTYPE_Q4_1_BYTES;
    const uint32_t dm = *(const uint32_t*)b;
    const float sc = quant::f16((uint16_t)(dm & 0xFFFFu));
    const float mn = quant::f16((uint16_t)(dm >> 16));
    const uint32_t sub = d & 31u;  // 0, 8, 16, 24
    const uint32_t shift = (sub >= 16u) ? 4u : 0u;
    const uint32_t q0 = *(const uint32_t*)(b + 4u + (sub & 15u));
    const uint32_t q1 = *(const uint32_t*)(b + 8u + (sub & 15u));
    const uint32_t s0 = shift ? (q0 >> 4) : q0;
    const uint32_t s1 = shift ? (q1 >> 4) : q1;
    _Float16 h[8];
    h[0] = (_Float16)__fadd_rn(__fmul_rn(sc, (float)(s0 & 0x0Fu)), mn);
    h[1] = (_Float16)__fadd_rn(__fmul_rn(sc, (float)((s0 >> 8) & 0x0Fu)), mn);
    h[2] = (_Float16)__fadd_rn(__fmul_rn(sc, (float)((s0 >> 16) & 0x0Fu)), mn);
    h[3] = (_Float16)__fadd_rn(__fmul_rn(sc, (float)((s0 >> 24) & 0x0Fu)), mn);
    h[4] = (_Float16)__fadd_rn(__fmul_rn(sc, (float)(s1 & 0x0Fu)), mn);
    h[5] = (_Float16)__fadd_rn(__fmul_rn(sc, (float)((s1 >> 8) & 0x0Fu)), mn);
    h[6] = (_Float16)__fadd_rn(__fmul_rn(sc, (float)((s1 >> 16) & 0x0Fu)), mn);
    h[7] = (_Float16)__fadd_rn(__fmul_rn(sc, (float)((s1 >> 24) & 0x0Fu)), mn);
    uint4 out;
    __builtin_memcpy(&out, h, 16);
    return out;
  }
}

__device__ inline void store_vt8_conflict_free(uint32_t* vtu32, uint4 vw,
                                               uint32_t vd, uint32_t vr,
                                               uint32_t hf) {
  constexpr uint32_t kStride32 = kKeyLds / 2u;
  const uint32_t vr_pair = vr >> 1;
  const bool vr_odd = (vr & 1u) != 0u;
  const uint32_t hf_xor = hf << 1;
  const uint32_t s0 = vr_odd ? vw.x : vw.z, s1 = vr_odd ? vw.y : vw.w;
  const uint32_t p0 = osmos_xor1_u32(s0), p1 = osmos_xor1_u32(s1);
  const uint32_t e0 = vr_odd ? p0 : vw.x, o0 = vr_odd ? vw.z : p0;
  const uint32_t e1 = vr_odd ? p1 : vw.y, o1 = vr_odd ? vw.w : p1;
  uint32_t q0 = (e0 & 0xffffu) | (o0 << 16);
  uint32_t q1 = (e0 >> 16) | (o0 & 0xffff0000u);
  uint32_t q2 = (e1 & 0xffffu) | (o1 << 16);
  uint32_t q3 = (e1 >> 16) | (o1 & 0xffff0000u);
  if (hf) {
    uint32_t t = q0;
    q0 = q2;
    q2 = t;
    t = q1;
    q1 = q3;
    q3 = t;
  }
  const uint32_t db = vd + (vr_odd ? 4u : 0u);
  vtu32[(db + (0u ^ hf_xor)) * kStride32 + vr_pair] = q0;
  vtu32[(db + (1u ^ hf_xor)) * kStride32 + vr_pair] = q1;
  vtu32[(db + (2u ^ hf_xor)) * kStride32 + vr_pair] = q2;
  vtu32[(db + (3u ^ hf_xor)) * kStride32 + vr_pair] = q3;
}

__device__ inline void pv_accum16_masked(const _Float16* vt, osmos_fb pb,
                                         float alpha, uint32_t lo_m,
                                         uint32_t hi_m, f8 o[kCols]) {
  const uint32_t lo_s = (uint32_t)osmos_readfirstlane((int)lo_m);
  const uint32_t hi_s = (uint32_t)osmos_readfirstlane((int)hi_m);
  const bool partial = (lo_s != 0u || hi_s < kStep);
  const uint32_t km = ((1u << hi_s) - 1u) & ~((1u << lo_s) - 1u);
  const bool rescale = __any(alpha != 1.0f);
#pragma unroll
  for (int c = 0; c < kCols; c++) {
    f8 x = o[c];
    if (rescale)
      x = x * alpha;
    osmos_fa va = osmos_load_a(vt + c * kTile * kKeyLds, kKeyLds);
    if (partial) {
      attn_g16::u32x8 aw = __builtin_bit_cast(attn_g16::u32x8, va);
#pragma unroll
      for (int w = 0; w < 8; w++) {
        const uint32_t m0 = ((km >> (2 * w)) & 1u) ? 0x0000FFFFu : 0u;
        const uint32_t m1 = ((km >> (2 * w + 1)) & 1u) ? 0xFFFF0000u : 0u;
        aw[w] &= (m0 | m1);
      }
      va = __builtin_bit_cast(osmos_fa, aw);
    }
    o[c] = osmos_mma(va, pb, x);
  }
}

// Unified NW-wave (NW = 8 for nt <= 8, NW = 16 for nt = 9..16) workgroup kernel
// handling BOTH whole and partial boundary/tail chunks in a single launch:
// per-wave [t_lo, t_hi) masking matches M = 1 step boundaries 0-ULP exactly,
// and NW = 16 splits cooperative K (waves 0..7) and V (waves 8..15) decode
// across 16 query tokens sharing 1 KV read.
struct MgTask {
  const float* q;
  const uint8_t *kc, *vc;
  const int32_t* pages;
  const float* gate;
  float* out;
  void* x16;
  int32_t* overflow;
  uint32_t nt, pos0, c_first, n_ch, x16_row, pad;
  uint32_t chunk_base[kGrpMax];
};

template<uint32_t N>
struct MgTaskBatch {
  MgTask g[N];
};

template<uint32_t NW, uint32_t N, Fmt FMT, bool SWA>
__global__ __launch_bounds__(NW * 32) void fa_mg16_kernel(
    MgTaskBatch<N> b, uint32_t heads, uint32_t kv_heads, uint32_t window,
    uint32_t ring_slots, uint32_t page_shift, uint32_t gate_span, float scale,
    float* ml, float* po) {
  const MgTask& gr = b.g[blockIdx.z];
  if (blockIdx.y >= gr.n_ch)
    return;
  const uint32_t chunk = gr.c_first + blockIdx.y, kvh = blockIdx.x;
  const uint32_t wave = (uint32_t)osmos_readfirstlane((int)(threadIdx.x >> 5));
  const uint32_t lane = threadIdx.x & 31u, hf = lane >> 4, hrow = lane & 15u;
  const uint32_t tid = threadIdx.x;

  const uint32_t k0 = chunk_start(chunk, SWA), clen = chunk_len(chunk, SWA),
                 k_end = k0 + clen;
  const uint32_t lo0 =
      (SWA && gr.pos0 + 1u > window) ? (gr.pos0 + 1u - window) : 0u;
  const uint32_t p_last = gr.pos0 + gr.nt - 1u;
  const uint32_t k_lo_blk = lo0 > k0 ? lo0 : k0;
  const uint32_t k_hi_blk = (p_last + 1u) < k_end ? (p_last + 1u) : k_end;
  if (k_lo_blk >= k_hi_blk)
    return;
  const uint32_t kb_start = k0 + ((k_lo_blk - k0) & ~(kStep - 1u));

  const uint64_t row = row_bytes_of(kv_heads, FMT);
  const uint64_t kvh_off = kvh_off_of(kvh, FMT);
  const uint8_t *kc_h = gr.kc + kvh_off, *vc_h = gr.vc + kvh_off;
  scale *= 1.4426950408889634f;  // log2(e)

  __shared__ __attribute__((aligned(32))) _Float16 ks[kTile * kRowLds],
      vt[kHead * kKeyLds];
  osmos_fa qa[kCols];
  const uint32_t p = gr.pos0 + wave;
  const uint32_t lo = (SWA && p + 1u > window) ? (p + 1u - window) : 0u;
  const uint32_t c0 = chunk_of_pos(lo, SWA), c1 = chunk_of_pos(p, SWA),
                 nc = c1 - c0 + 1u;
  const bool active = (wave < gr.nt) && (chunk >= c0) && (chunk <= c1);
  const uint32_t t_lo = lo > k0 ? lo : k0;
  const uint32_t t_hi = (p + 1u) < k_end ? (p + 1u) : k_end;
  if (active)
    load_q16(gr.q + (uint64_t)wave * heads * kHead, kvh, hrow, qa);

  const uint32_t kr = tid >> 4, kd = (tid & 15u) * 8u;
  const uint32_t lt = (NW == 16u) ? (tid - 256u) : tid;
  const uint32_t vr = lt & 15u, vd = (lt >> 4) * 8u;
  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
  uint32_t* vtu32 = (uint32_t*)vt;

  float m = -INFINITY, l = 0.0f;
  f8 o[kCols] = {};

  if constexpr (NW == 16u) {
    const bool is_k = (wave < 8u);
    auto fetch_half = [&](uint32_t kb) -> uint4 {
      uint4 r = zero4;
      if (is_k) {
        const uint32_t pk = kb + kr;
        if (pk >= k_lo_blk && pk < k_hi_blk)
          r = load8_f16<FMT>(
              kc_h + phys_row(pk, ring_slots, gr.pages, page_shift) * row, kd);
      } else {
        const uint32_t pv = kb + vr;
        if (pv >= k_lo_blk && pv < k_hi_blk)
          r = load8_f16<FMT>(
              vc_h + phys_row(pv, ring_slots, gr.pages, page_shift) * row, vd);
      }
      return r;
    };
    uint4 kv_w = fetch_half(kb_start);
    for (uint32_t kb = kb_start; kb < k_hi_blk; kb += kStep) {
      __syncthreads();
      if (is_k)
        *(uint4*)(ks + kr * kRowLds + kd) = kv_w;
      else
        store_vt8_conflict_free(vtu32, kv_w, vd, vr, hf);
      __syncthreads();
      if (kb + kStep < k_hi_blk)
        kv_w = fetch_half(kb + kStep);
      if (active) {
        const uint32_t lo_m =
            t_lo > kb ? (t_lo - kb < kStep ? t_lo - kb : kStep) : 0u;
        const uint32_t hi_m =
            t_hi > kb ? (t_hi - kb < kStep ? t_hi - kb : kStep) : 0u;
        if (hi_m > lo_m) {
          f8 s0 = {};
#pragma unroll
          for (int g = 0; g < kCols; g++)
            s0 = osmos_mma(osmos_load_a(ks + g * kTile, kRowLds), qa[g], s0);
          float alpha;
          const osmos_fb pb =
              softmax_pack16(s0, lo_m, hi_m, hf, scale, m, l, alpha);
          pv_accum16_masked(vt, pb, alpha, lo_m, hi_m, o);
        }
      }
    }
  } else {
    auto fetch_kv = [&](uint32_t kb, uint4& kw, uint4& vw) {
      kw = zero4;
      vw = zero4;
      const uint32_t pk = kb + kr;
      if (pk >= k_lo_blk && pk < k_hi_blk)
        kw = load8_f16<FMT>(
            kc_h + phys_row(pk, ring_slots, gr.pages, page_shift) * row, kd);
      const uint32_t pv = kb + vr;
      if (pv >= k_lo_blk && pv < k_hi_blk)
        vw = load8_f16<FMT>(
            vc_h + phys_row(pv, ring_slots, gr.pages, page_shift) * row, vd);
    };
    uint4 kw, vw;
    fetch_kv(kb_start, kw, vw);
    for (uint32_t kb = kb_start; kb < k_hi_blk; kb += kStep) {
      __syncthreads();
      *(uint4*)(ks + kr * kRowLds + kd) = kw;
      store_vt8_conflict_free(vtu32, vw, vd, vr, hf);
      __syncthreads();
      if (kb + kStep < k_hi_blk)
        fetch_kv(kb + kStep, kw, vw);
      if (active) {
        const uint32_t lo_m =
            t_lo > kb ? (t_lo - kb < kStep ? t_lo - kb : kStep) : 0u;
        const uint32_t hi_m =
            t_hi > kb ? (t_hi - kb < kStep ? t_hi - kb : kStep) : 0u;
        if (hi_m > lo_m) {
          f8 s0 = {};
#pragma unroll
          for (int g = 0; g < kCols; g++)
            s0 = osmos_mma(osmos_load_a(ks + g * kTile, kRowLds), qa[g], s0);
          float alpha;
          const osmos_fb pb =
              softmax_pack16(s0, lo_m, hi_m, hf, scale, m, l, alpha);
          pv_accum16_masked(vt, pb, alpha, lo_m, hi_m, o);
        }
      }
    }
  }
  if (!active)
    return;

  // Single-chunk fast path (nc == 1): bypasses partial DRAM + merge launch for
  // BOTH M=1 and batched M>1!
  if (nc == 1u) {
    const float lo_l = osmos_other_half(l);
    const float lv = hf ? lo_l : l;
    const uint32_t oh = kvh * kTile + hrow;
    const uint64_t os_tok = (uint64_t)heads * kHead;
    const float* g_tok = gr.gate + (uint64_t)wave * (os_tok / gate_span);
    float* o_tok = gr.out ? gr.out + (uint64_t)wave * os_tok : nullptr;
    const Q4xX16 side = {gr.x16, gr.overflow, heads * kHead, gr.x16_row + wave};
    const float g_head = gate_span != 1u ? sigmoid(g_tok[oh]) : 0.0f;
#pragma unroll
    for (int c = 0; c < kCols; c++) {
      const uint32_t dbase = (uint32_t)c * kTile + hf;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const uint32_t dim = dbase + (uint32_t)j * 2u;
        const uint32_t hi = oh * kHead + dim;
        const float val = lv > 0.0f ? o[c][j] / lv : 0.0f;
        const float out_v =
            val * (gate_span == 1u ? sigmoid(g_tok[hi]) : g_head);
        if (o_tok)
          o_tok[hi] = out_v;
        if (gr.x16)
          x16_side_rc(side, 0u, hi, out_v);
      }
    }
    return;
  }
  store_partial16(ml, po, kv_heads, kvh, hrow, hf, gr.chunk_base[wave], nc,
                  chunk - c0, m, l, o);
}

struct MgMergeItem {
  const float* gate;
  float* out;
  void* x16;
  int32_t* overflow;
  uint32_t chunk_base, nc, x16_row, pad;
};
template<uint32_t N>
struct MgMergeBatch {
  MgMergeItem t[N];
};

template<uint32_t N>
__global__ __launch_bounds__(32) void fa_mg16_merge_kernel(
    MgMergeBatch<N> b, const float* ml, const float* po, uint32_t heads,
    uint32_t kv_heads, uint32_t gate_span) {
  const uint32_t kvh = blockIdx.x >> 7, dim = blockIdx.x & 127u,
                 ti = blockIdx.y;
  const uint32_t lane = threadIdx.x, hf = lane >> 4, hrow = lane & 15u;
  const MgMergeItem& it = b.t[ti];
  const float val =
      merge_wave16(ml, po, kv_heads, kvh, dim, it.chunk_base, it.nc, hrow, hf);
  if (!hf) {
    const uint32_t oh = kvh * kTile + hrow;
    const uint32_t hi = oh * kHead + dim;
    const float out_v = val * sigmoid(it.gate[gate_span == 1u ? hi : oh]);
    if (it.out)
      it.out[hi] = out_v;
    if (it.x16) {
      const Q4xX16 side = {it.x16, it.overflow, heads * kHead, it.x16_row};
      x16_side_rc(side, 0u, hi, out_v);
    }
  }
}

template<uint32_t NW, uint32_t N, Fmt FMT, bool SWA>
inline bool launch_tasks_t(const MgTask* items, uint32_t n, uint32_t max_ch,
                           uint32_t heads, uint32_t kv_heads, uint32_t window,
                           uint32_t ring_slots, uint32_t psh,
                           uint32_t gate_span, float scale, float* ml,
                           float* po, hipStream_t stream) {
  MgTaskBatch<N> b{};
  for (uint32_t i = 0; i < n; i++)
    b.g[i] = items[i];
  fa_mg16_kernel<NW, N, FMT, SWA>
      <<<dim3(kv_heads, max_ch, n), NW * 32u, 0, stream>>>(
          b, heads, kv_heads, window, ring_slots, psh, gate_span, scale, ml,
          po);
  return ok();
}

template<Fmt FMT, bool SWA>
inline bool launch_tasks_fmt(const MgTask* items, uint32_t n, uint32_t max_ch,
                             uint32_t max_nt, uint32_t heads, uint32_t kv_heads,
                             uint32_t window, uint32_t ring_slots, uint32_t psh,
                             uint32_t gate_span, float scale, float* ml,
                             float* po, hipStream_t stream) {
  if (max_nt > 8u) {
    return n <= 8 ? launch_tasks_t<16u, 8, FMT, SWA>(
                        items, n, max_ch, heads, kv_heads, window, ring_slots,
                        psh, gate_span, scale, ml, po, stream)
                  : launch_tasks_t<16u, kGrpBatch, FMT, SWA>(
                        items, n, max_ch, heads, kv_heads, window, ring_slots,
                        psh, gate_span, scale, ml, po, stream);
  }
  return n <= 8 ? launch_tasks_t<8u, 8, FMT, SWA>(
                      items, n, max_ch, heads, kv_heads, window, ring_slots,
                      psh, gate_span, scale, ml, po, stream)
                : launch_tasks_t<8u, kGrpBatch, FMT, SWA>(
                      items, n, max_ch, heads, kv_heads, window, ring_slots,
                      psh, gate_span, scale, ml, po, stream);
}

inline bool launch_tasks(Fmt fmt, bool swa, const MgTask* items, uint32_t n,
                         uint32_t max_ch, uint32_t max_nt, uint32_t heads,
                         uint32_t kv_heads, uint32_t window,
                         uint32_t ring_slots, uint32_t psh, uint32_t gate_span,
                         float scale, float* ml, float* po,
                         hipStream_t stream) {
  if (swa) {
    if (fmt == Fmt::F32)
      return launch_tasks_fmt<Fmt::F32, true>(items, n, max_ch, max_nt, heads,
                                              kv_heads, window, ring_slots, psh,
                                              gate_span, scale, ml, po, stream);
    if (fmt == Fmt::F16)
      return launch_tasks_fmt<Fmt::F16, true>(items, n, max_ch, max_nt, heads,
                                              kv_heads, window, ring_slots, psh,
                                              gate_span, scale, ml, po, stream);
    if (fmt == Fmt::Q8_0)
      return launch_tasks_fmt<Fmt::Q8_0, true>(
          items, n, max_ch, max_nt, heads, kv_heads, window, ring_slots, psh,
          gate_span, scale, ml, po, stream);
    return launch_tasks_fmt<Fmt::Q4_1, true>(items, n, max_ch, max_nt, heads,
                                             kv_heads, window, ring_slots, psh,
                                             gate_span, scale, ml, po, stream);
  }
  if (fmt == Fmt::F32)
    return launch_tasks_fmt<Fmt::F32, false>(items, n, max_ch, max_nt, heads,
                                             kv_heads, window, ring_slots, psh,
                                             gate_span, scale, ml, po, stream);
  if (fmt == Fmt::F16)
    return launch_tasks_fmt<Fmt::F16, false>(items, n, max_ch, max_nt, heads,
                                             kv_heads, window, ring_slots, psh,
                                             gate_span, scale, ml, po, stream);
  if (fmt == Fmt::Q8_0)
    return launch_tasks_fmt<Fmt::Q8_0, false>(items, n, max_ch, max_nt, heads,
                                              kv_heads, window, ring_slots, psh,
                                              gate_span, scale, ml, po, stream);
  return launch_tasks_fmt<Fmt::Q4_1, false>(items, n, max_ch, max_nt, heads,
                                            kv_heads, window, ring_slots, psh,
                                            gate_span, scale, ml, po, stream);
}

template<uint32_t N>
inline bool launch_merges(const MgMergeItem* items, uint32_t n, const float* ml,
                          const float* po, uint32_t heads, uint32_t kv_heads,
                          uint32_t gate_span, hipStream_t stream) {
  MgMergeBatch<N> b{};
  for (uint32_t i = 0; i < n; i++)
    b.t[i] = items[i];
  fa_mg16_merge_kernel<N><<<dim3(kv_heads * kHead, n), 32, 0, stream>>>(
      b, ml, po, heads, kv_heads, gate_span);
  return ok();
}

inline bool run_many(const AttnCoreDesc& d, const AttnStep* steps,
                     uint32_t n_steps, float* scratch, uint64_t scratch_avail,
                     hipStream_t stream) {
  if (!scratch || d.dk != kHead || d.dv != kHead || !d.kv_heads ||
      d.heads % d.kv_heads || d.heads / d.kv_heads != kTile ||
      d.gate == ATTN_GATE_NONE)
    return false;
  const Fmt fmt = d.k_rows == ATTN_ROWS_F32    ? Fmt::F32
                  : d.k_rows == ATTN_ROWS_F16  ? Fmt::F16
                  : d.k_rows == ATTN_ROWS_Q8_0 ? Fmt::Q8_0
                                               : Fmt::Q4_1;
  const bool swa = d.window != 0;
  const uint32_t span = d.gate == ATTN_GATE_HEAD ? d.dv : 1;
  const uint32_t psh = d.page_size ? (uint32_t)__builtin_ctz(d.page_size) : 0u;
  const uint64_t qs = (uint64_t)d.heads * kHead, os = qs, gs = qs / span;
  const uint64_t cap_chunks =
      (scratch_avail / sizeof(float)) / ((uint64_t)d.heads * (kHead + 2));

  MgTask tasks[kGrpBatch];
  MgMergeItem merges[kMergeBatch];
  uint32_t n_task = 0, n_mrg = 0, max_ch = 0, max_nt = 0;
  uint64_t used_chunks = 0;

  float* ml = scratch;
  float* po = scratch + cap_chunks * d.heads * 2;
  auto flush_tasks = [&]() -> bool {
    if (!n_task)
      return true;
    if (!launch_tasks(fmt, swa, tasks, n_task, max_ch, max_nt, d.heads,
                      d.kv_heads, d.window, d.slots, psh, span, d.scaling, ml,
                      po, stream))
      return false;
    n_task = max_ch = max_nt = 0;
    return true;
  };
  auto flush = [&]() -> bool {
    if (!flush_tasks())
      return false;
    if (n_mrg) {
      const bool rm =
          n_mrg <= 8 ? launch_merges<8>(merges, n_mrg, ml, po, d.heads,
                                        d.kv_heads, span, stream)
          : n_mrg <= 64
              ? launch_merges<64>(merges, n_mrg, ml, po, d.heads, d.kv_heads,
                                  span, stream)
              : launch_merges<kMergeBatch>(merges, n_mrg, ml, po, d.heads,
                                           d.kv_heads, span, stream);
      if (!rm)
        return false;
      n_mrg = 0;
    }
    used_chunks = 0;
    return true;
  };

  for (uint32_t s = 0; s < n_steps; s++) {
    const AttnStep& stp = steps[s];
    const AttnKeys& k = stp.keys;
    for (uint32_t t0 = 0; t0 < stp.n_tok; t0 += kGrpMax) {
      const uint32_t nt = stp.n_tok - t0 < kGrpMax ? stp.n_tok - t0 : kGrpMax;
      uint32_t c0_arr[kGrpMax], nc_arr[kGrpMax];
      uint32_t grp_c0 = UINT32_MAX, grp_c1 = 0;
      uint64_t need_chunks = 0;
      uint32_t need_mrgs = 0;
      for (uint32_t j = 0; j < nt; j++) {
        const uint32_t p = stp.pos0 + t0 + j;
        const uint32_t lo =
            (swa && p + 1u > d.window) ? (p + 1u - d.window) : 0u;
        const uint32_t c0 = chunk_of_pos(lo, swa), c1 = chunk_of_pos(p, swa),
                       nc = c1 - c0 + 1u;
        c0_arr[j] = c0, nc_arr[j] = nc;
        if (c0 < grp_c0)
          grp_c0 = c0;
        if (c1 > grp_c1)
          grp_c1 = c1;
        if (nc > 1u)
          need_chunks += nc, need_mrgs++;
      }
      const uint32_t span_ch = grp_c1 - grp_c0 + 1u;
      if (span_ch > launches::kMaxGridY)
        return false;

      auto emit_one = [&](uint32_t j) -> bool {
        const uint32_t nc = nc_arr[j], c0 = c0_arr[j];
        const bool fused1 = (nc == 1u);
        if (!fused1 && nc > cap_chunks)
          return false;
        if ((n_task || n_mrg) && ((!fused1 && used_chunks + nc > cap_chunks) ||
                                  (!fused1 && n_mrg == kMergeBatch))) {
          if (!flush())
            return false;
        }
        const uint32_t cb = (uint32_t)used_chunks;
        if (!fused1)
          used_chunks += nc;
        if (n_task == kGrpBatch && !flush_tasks())
          return false;
        MgTask tk{};
        tk.q = stp.q + (uint64_t)(t0 + j) * qs;
        tk.kc = (const uint8_t*)k.k, tk.vc = (const uint8_t*)k.v,
        tk.pages = k.block_table;
        tk.gate = stp.gate + (uint64_t)(t0 + j) * gs;
        tk.out = stp.out ? stp.out + (uint64_t)(t0 + j) * os : nullptr;
        tk.x16 = stp.x16, tk.overflow = stp.overflow;
        tk.nt = 1u, tk.pos0 = stp.pos0 + t0 + j, tk.c_first = c0, tk.n_ch = nc,
        tk.x16_row = stp.x16_row0 + t0 + j;
        tk.chunk_base[0] = cb;
        tasks[n_task++] = tk;
        if (nc > max_ch)
          max_ch = nc;
        if (1u > max_nt)
          max_nt = 1u;
        if (!fused1)
          merges[n_mrg++] = {
              stp.gate + (uint64_t)(t0 + j) * gs,
              stp.out ? stp.out + (uint64_t)(t0 + j) * os : nullptr,
              stp.x16,
              stp.overflow,
              cb,
              nc,
              stp.x16_row0 + t0 + j,
              0u};
        return true;
      };

      if (need_chunks > cap_chunks) {
        for (uint32_t j = 0; j < nt; j++)
          if (!emit_one(j))
            return false;
        continue;
      }
      if ((n_task || n_mrg) && (used_chunks + need_chunks > cap_chunks ||
                                n_mrg + need_mrgs > kMergeBatch)) {
        if (!flush())
          return false;
      }
      if (n_task == kGrpBatch && !flush_tasks())
        return false;
      MgTask tk{};
      tk.q = stp.q + (uint64_t)t0 * qs;
      tk.kc = (const uint8_t*)k.k, tk.vc = (const uint8_t*)k.v,
      tk.pages = k.block_table;
      tk.gate = stp.gate + (uint64_t)t0 * gs;
      tk.out = stp.out ? stp.out + (uint64_t)t0 * os : nullptr;
      tk.x16 = stp.x16, tk.overflow = stp.overflow;
      tk.nt = nt, tk.pos0 = stp.pos0 + t0, tk.c_first = grp_c0,
      tk.n_ch = span_ch, tk.x16_row = stp.x16_row0 + t0;
      for (uint32_t j = 0; j < nt; j++) {
        tk.chunk_base[j] = (uint32_t)used_chunks;
        if (nc_arr[j] > 1u) {
          used_chunks += nc_arr[j];
          merges[n_mrg++] = {
              stp.gate + (uint64_t)(t0 + j) * gs,
              stp.out ? stp.out + (uint64_t)(t0 + j) * os : nullptr,
              stp.x16,
              stp.overflow,
              tk.chunk_base[j],
              nc_arr[j],
              stp.x16_row0 + t0 + j,
              0u};
        }
      }
      tasks[n_task++] = tk;
      if (span_ch > max_ch)
        max_ch = span_ch;
      if (nt > max_nt)
        max_nt = nt;
    }
  }
  return flush();
}

#else
inline bool run_many(const AttnCoreDesc&, const AttnStep*, uint32_t, float*,
                     uint64_t, hipStream_t) {
  return false;
}
#endif  // !defined(__CUDACC__)

}  // namespace attn_mg16
