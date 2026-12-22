// the matmul for the quantized weights, every step's however many tokens (1 ..
// 16): a wave a tile of 16 rows x 16 tokens, K in steps of 16 - the rows' 16
// weights at that step decoded to f16 (quant_f16.h's decode_h), one WMMA (f32
// <- f16, 16 x 16 x 16) accumulating against the tokens' f16 activations. a
// column's results are the same bits whatever the other columns hold, so a
// token's are whatever it is batched with. (MoE grouped kernels live in
// mm_group.h.)
#pragma once
#include <type_traits>

#include "block.h"
#include "m5_act.h"
#include "port.h"
#include "quant_f16.h"
#include "x16.h"

namespace mm {

typedef _Float16 h16 __attribute__((ext_vector_type(16)));
using quant::h8;
typedef float f8 __attribute__((ext_vector_type(8)));

constexpr int kPad = 8;  // f16s past a row in LDS: rows 2 banks apart, so the
                         // reads do not collide

// a type's tile: SL values a slab, W waves a block (K split W ways), U chunks
// in flight a lane - the decode's latency is what a single token's matmul waits
// on, and LDS bounds the waves that hide it, so each type takes the slab and
// waves that fit it (mm.hip's table)
template<int SL, int W, int U>
struct Shape {
  static constexpr int kSlab = SL, kWaves = W, kUnroll = U;
  static constexpr int kRowLds = SL + kPad;
  static constexpr int kChunks =
      kTile * SL / quant::kChunk;                // a slab's 8-value chunks
  static constexpr int kLane = kChunks / kWave;  // a lane's of them
  static_assert(kLane % U == 0, "a lane's chunks a whole number of U");
  static constexpr int kSlabHalves = W * kTile * kRowLds,
                       kPartHalves = W * 8 * kWave * 2;
  static constexpr int kLdsHalves =
      kSlabHalves > kPartHalves ? kSlabHalves : kPartHalves;
};

// the tiles' x double-buffered (each tile's fragments loaded under the one
// before's WMMAs) for a slab of few fragments: a tile's G fragments are 8 G
// VGPRs, so a second set is cheap at G 2 and ruinous at 8. the order of the
// sums is the same either way: the same bits
template<int G, int CT>
constexpr bool kPipe = CT > 1 && G <= 2;

// one column tile (a decode's 1-16 tokens): each lane decodes its row of WMMA's
// A operand itself (lane l: row l % 16; lanes 0-15 a step's even chunk, 16-31
// its odd, the halves traded across the lane halves), no LDS between the decode
// and the WMMA - the same f16 in the same places, so the same sums. the types
// where it beat the slab through LDS; Q6_K's short rows (64-value slabs) and
// the rest keep the LDS's
template<quant::Type T>
constexpr bool kRegA =
    !osmos_cuda &&
    (T == quant::kQ5_K || T == quant::kQ5_KR || T == quant::kQ6_K ||
     T == quant::kQ8_0 || T == quant::kIQ4_NL || T == quant::kIQ4_XS ||
     T == quant::kQ4_K || T == quant::kQ5_1);
template<quant::Type T, class S>
constexpr bool kRegAShape = kRegA<T> && !(T == quant::kQ6_K && S::kSlab < 128);
__device__ inline h8 lane_other_half(h8 v) {  // lane l ^ 16's 8 halves
  typedef uint32_t u4 __attribute__((ext_vector_type(4)));
  const u4 w = __builtin_bit_cast(u4, v);
  u4 o;
  for (int i = 0; i < 4; i++)
    o[i] = (uint32_t)__shfl_xor((int)w[i], kTile, kWave);
  return __builtin_bit_cast(h8, o);
}

// a block's 16-row tile (row0 ..) x CT tiles of 16 token columns, tokens c0 ..
// c0 + 16 CT (the tiled x16 above, xts its row length) into y (token t's row r
// at y[t * ys + r], the first n tokens). K split over the block's waves: wave
// w the slabs w, w + W, ... - each decoded as the matvec decodes (lanes along a
// row: the loads coalesced) into the wave's LDS as f16 once, read in WMMA's
// layout (lane l: row l % 16) a step of 16 at a time; then a column tile at a
// time its steps' x loaded together and its WMMAs in step order. the waves'
// tiles summed in w's order, through the same LDS. the split is the shape's and
// a column's sums are its own: a token's bits are the same whatever the batch,
// its place in it, or CT
// an epilogue's: y = silu(y scale) - q4x_scale_silu's expression - and its f16
// into x16 (cols wide), for the next matmul (the mixers' down, then up: one
// launch fewer a mixer)
struct Silu {
  float scale;
  _Float16* x16;
  int32_t* overflow;
  uint32_t cols;
  bool plain;  // no silu: y as the tile stores it and its f16 (mm_run_x16:
               // mm_run then mm_x16's bytes)
};

// the chunks a lane decodes together (quant::decode_hn, a group's scales or
// codes once) for the kRuns types: RUN_MAX of a group where a slab's row (CPR
// chunks) and a lane's share (CH) hold whole runs of it, else 2, else 1 (the
// prompt gemm's own choice: group_gemm_kernel's NR)
#ifndef RUN_MAX
#define RUN_MAX 4
#endif
template<quant::Type T>
constexpr bool kRuns =
    T == quant::kQ4_K || T == quant::kQ5_K || T == quant::kQ5_KR ||
    T == quant::kQ6_K || T == quant::kQ2_K || T == quant::kIQ3_XXS ||
    T == quant::kIQ3_S || T == quant::kIQ2_S || T == quant::kIQ2_XXS ||
    T == quant::kIQ2_XS || T == quant::kIQ1_M || T == quant::kIQ1_S ||
    T == quant::kIQ4_NL || T == quant::kIQ4_XS || T == quant::kMXFP4 ||
    T == quant::kMXFP8 || T == quant::kFP8_128 || T == quant::kQ8_0 ||
    T == quant::kQ4_0 || T == quant::kQ2_0;
template<quant::Type T, int CPR, int CH>
constexpr int run_chunks() {
  return !kRuns<T>                                 ? 1
         : CPR % RUN_MAX == 0 && CH % RUN_MAX == 0 ? RUN_MAX
         : CPR % 2 == 0 && CH % 2 == 0             ? 2
                                                   : 1;
}

// the store tile ends with (y's row r of token t); an epilogue's own instead:
// take(ct, j, t, s) for each of the sums - its tile ct, its rows 2 j + half,
// token t (t >= n among them: the epilogue's to skip) - by the thread of wave j
// % waves (a thread's own j every call, so it may keep state for them)
struct StoreY {};
template<quant::Type T, class S, int CT, bool E = false, class Take = StoreY>
__device__ __attribute__((always_inline)) inline void tile(
    const uint8_t* __restrict__ w, uint32_t row0, uint32_t cols,
    const _Float16* __restrict__ x16, uint32_t xts, uint32_t c0, uint32_t n,
    float* __restrict__ y, uint32_t ys, _Float16* lds_all, Silu ep = {},
    Take take = {}) {
  constexpr int SL = S::kSlab, G = SL / kTile;
  // an epilogue with work of its own (the silu, a take): each wave its share of
  // the sums' rows (wave v: rows j = v, v + waves ..), not wave 0 all eight
  // while the others wait - every sum the same waves' parts in the same order
  constexpr bool kSpread = E || !__is_same(Take, StoreY);
  const int lane = threadIdx.x % kWave, wave = threadIdx.x / kWave,
            half = lane / kTile, col = lane % kTile;
  _Float16* lds = lds_all + wave * kTile * S::kRowLds;
  const int tiles = (int)((n - c0 + kTile - 1) / kTile) < CT
                        ? (int)((n - c0 + kTile - 1) / kTile)
                        : CT;
  const _Float16* xb[CT];  // each tile's fragments: a step kFrag on (the lane's
                           // column osmos_load_b's)
  for (int ct = 0; ct < CT; ct++)
    xb[ct] = x16 + x16_at(c0 + ct * kTile, 0, xts);
  f8 acc[CT] = {};
  if constexpr (!osmos_cuda && CT == 1 && T == quant::kNVFP4 &&
                SL == quant::Block<T>::values) {
    // NVFP4 at one tile: a slab one block a row - a lane its row's 36 bytes
    // whole (9 words, lanes l and l + 16 the same), the next slab's in flight
    // under this one's WMMAs, both of a step's chunks decoded where they are
    // (quant::nvfp4_h: decode_h's bits) - A's f16 in kRegA's places, the same
    // sums. a chunk's loads apart (decode_h: a byte and two words each) waited
    // at every step
    constexpr int NW = quant::Block<T>::bytes / 4;
    static_assert(quant::Block<T>::bytes % 4 == 0, "a block whole words");
    uint32_t cw[NW], nw[NW];
    auto fetch = [&](uint32_t k0, uint32_t* v) {
      int kk;
      const uint32_t* b = (const uint32_t*)quant::at<T>(
          w, row0 + col, cols, k0 / quant::kChunk, &kk);
#pragma unroll
      for (int i = 0; i < NW; i++)
        v[i] = b[i];
    };
    // long rows' waves in step (a barrier without the fence a slab step in
    // kLockstep: the loads in flight across it) - a line's 3.5 blocks are 3 or
    // 4 waves', and drifting apart over a long row a line is evicted before its
    // last wave reads it. shorter rows lose more to the barriers than they
    // gain: past kLockstepSlabs alone in step
    constexpr uint32_t kLockstep = 4, kLockstepSlabs = 16;
    const uint32_t slabs = cols / SL;
    // the loop compiled twice: a runtime barrier's branch in the one loop slows
    // the others
    auto run = [&](auto in_step) {
      uint32_t k0 = wave * SL, it = 0;
      if (k0 < cols)
        fetch(k0, cw);
      for (; k0 < cols; k0 += S::kWaves * SL, it++) {
        const uint32_t k1 = k0 + S::kWaves * SL;
        if constexpr (decltype(in_step)::value)
          if (it % kLockstep == 0)
            osmos_s_barrier();
        if (k1 < cols)
          fetch(k1, nw);
        osmos_fb bx[G];
        for (int g = 0; g < G; g++)
          bx[g] = osmos_load_b(xb[0] + (uint64_t)(k0 / kTile + g) * kFrag);
#pragma unroll
        for (int g = 0; g < G; g++) {
          const uint32_t sb = cw[0] >> (8 * g) & 0xFF, q0 = cw[1 + 2 * g],
                         q1 = cw[2 + 2 * g];
          const h8 lo = quant::nvfp4_h(quant::Nvfp4Raw{sb, q0, q1, 2 * g}),
                   hi = quant::nvfp4_h(quant::Nvfp4Raw{sb, q0, q1, 2 * g + 1});
          h16 a;
          for (int j = 0; j < quant::kChunk; j++)
            a[j] = lo[j], a[quant::kChunk + j] = hi[j];
          acc[0] = osmos_mma(a, bx[g], acc[0]);
        }
        for (int i = 0; i < NW; i++)
          cw[i] = nw[i];
      }
    };
    if (slabs % S::kWaves == 0 && slabs / S::kWaves > kLockstepSlabs)
      run(std::true_type{});
    else
      run(std::false_type{});
  } else if constexpr (!osmos_cuda && CT == 1 && T == quant::kMXFP8 &&
                       SL == 64) {
    // Software-pipelined MXFP8 slab loop: prefetch next slab's 33-byte block
    // while running LDS loads + 4 WMMAs (reuses e/qw in place for zero extra
    // VGPRs; exact same LDS layout and MMA order as generic path -> 0-ULP).
    const int r = lane / 2, c = (lane & 1) * 4;
    const uint8_t* p = nullptr;
    uint32_t e = 0;
    uint64_t qw[4] = {};
    auto fetch = [&](uint32_t kk0) {
      int kk;
      p = quant::at<quant::kMXFP8>(w, row0 + r, cols, kk0 / quant::kChunk + c,
                                   &kk);
      e = p[0];
      __builtin_memcpy(qw, p + 1, sizeof qw);
    };
    uint32_t k0 = wave * SL;
    if (k0 < cols)
      fetch(k0);
    for (; k0 < cols; k0 += S::kWaves * SL) {
      h8 hv[4];
      quant::mxfp8_decode_raw<4>(p, 0, e, qw, hv);
      for (int u = 0; u < 4; u++)
        *(h8*)(lds + r * S::kRowLds + (c + u) * quant::kChunk) = hv[u];
      const uint32_t k1 = k0 + S::kWaves * SL;
      if (k1 < cols)
        fetch(k1);
      osmos_wave_barrier();
#pragma unroll
      for (int g = 0; g < G; g++) {
        const osmos_fa ag = osmos_load_a(lds + g * kTile, S::kRowLds);
        const osmos_fb bg =
            osmos_load_b(xb[0] + (uint64_t)(k0 / kTile + g) * kFrag);
        acc[0] = osmos_mma(ag, bg, acc[0]);
      }
      osmos_wave_barrier();
    }
  } else if constexpr (CT == 1 &&
                       kRegAShape<T, S>) {  // the A operand straight from the
                                            // decode (kRegA)
    for (uint32_t k0 = wave * SL; k0 < cols; k0 += S::kWaves * SL) {
      h16 a[G];
      osmos_fb bx[G];
#pragma unroll
      for (int g = 0; g < G; g++) {
        const uint32_t k =
            k0 / quant::kChunk + 2 * g +
            half;  // this lane's chunk of the step: the even, or the odd
        int kk;
        const uint8_t* p = quant::at<T>(w, row0 + col, cols, k, &kk);
        const h8 mine = quant::decode_h<T>(p, kk),
                 theirs = lane_other_half(mine);
        for (int j = 0; j < quant::kChunk; j++)
          a[g][j] = half ? theirs[j] : mine[j],
          a[g][quant::kChunk + j] = half ? mine[j] : theirs[j];
      }
      for (int g = 0; g < G; g++)
        bx[g] = osmos_load_b(xb[0] + (uint64_t)(k0 / kTile + g) * kFrag);
      for (int g = 0; g < G; g++)
        acc[0] = osmos_mma(a[g], bx[g], acc[0]);
    }
  } else
    for (uint32_t k0 = wave * SL; k0 < cols; k0 += S::kWaves * SL) {
      constexpr int CPR = SL / quant::kChunk,
                    NR = run_chunks<T, CPR, S::kLane>();
      if constexpr (NR > 1) {  // a lane NR of a row's chunks a run (decode_hn:
                               // a group's scales once), U chunks in flight
        static_assert(S::kUnroll % NR == 0 || NR % S::kUnroll == 0,
                      "runs whole in the unroll");
        constexpr int RU = S::kUnroll > NR ? S::kUnroll / NR : 1;
#pragma unroll 1
        for (int i0 = 0; i0 < S::kLane / NR; i0 += RU) {
#pragma unroll
          for (int i = i0; i < i0 + RU; i++) {
            const int d = lane + kWave * i, r = d / (CPR / NR),
                      c = (d % (CPR / NR)) * NR;
            int kk;
            h8 hv[NR];
            quant::decode_hn<T, NR>(
                quant::at<T>(w, row0 + r, cols, k0 / quant::kChunk + c, &kk),
                kk, hv);
            for (int u = 0; u < NR; u++)
              *(h8*)(lds + r * S::kRowLds + (c + u) * quant::kChunk) = hv[u];
          }
        }
      } else
#pragma unroll 1
        for (int i0 = 0; i0 < S::kLane; i0 += S::kUnroll) {
#pragma unroll
          for (int i = i0; i < i0 + S::kUnroll; i++) {
            const int d = lane + kWave * i, r = d / (SL / quant::kChunk),
                      c = d % (SL / quant::kChunk);
            const uint32_t k = k0 / quant::kChunk + c;  // the chunk of the row
            int kk;
            const h8 hv =
                quant::decode_h<T>(quant::at<T>(w, row0 + r, cols, k, &kk), kk);
            *(h8*)(lds + r * S::kRowLds + c * quant::kChunk) =
                hv;  // 16 bytes, aligned: kRowLds * 2 a multiple of 16
          }
        }
      osmos_wave_barrier();  // the wave's LDS in order: its writes, then its
                             // reads
      if constexpr (CT == 1 && (T == quant::kBF16R || T == quant::kFP8_128 ||
                                T == quant::kMXFP8)) {
      // Stream one 16x16 fragment at a time at CT==1: cuts ~100 VGPRs
      // (a[G]+bx[G]) for higher wave occupancy while running the exact same
      // osmos_mma chain in g = 0..G-1 order (0-ULP identical)
#pragma unroll
        for (int g = 0; g < G; g++) {
          const osmos_fa ag = osmos_load_a(lds + g * kTile, S::kRowLds);
          const osmos_fb bg =
              osmos_load_b(xb[0] + (uint64_t)(k0 / kTile + g) * kFrag);
          acc[0] = osmos_mma(ag, bg, acc[0]);
        }
        osmos_wave_barrier();
      } else {
        osmos_fa a[G];
        for (int g = 0; g < G; g++)
          a[g] = osmos_load_a(lds + g * kTile, S::kRowLds);
        osmos_wave_barrier();
        if (kPipe<G, CT> && tiles == CT) {  // every tile real: the next tile's
                                            // x loaded under this one's WMMAs
          osmos_fb bc[G], bn[G];
          for (int g = 0; g < G; g++)
            bc[g] = osmos_load_b(xb[0] + (uint64_t)(k0 / kTile + g) * kFrag);
#pragma unroll
          for (int ct = 0; ct < CT; ct++) {
            if (ct + 1 < CT)
              for (int g = 0; g < G; g++)
                bn[g] = osmos_load_b(xb[ct + 1] +
                                     (uint64_t)(k0 / kTile + g) * kFrag);
            for (int g = 0; g < G; g++)
              acc[ct] = osmos_mma(a[g], bc[g], acc[ct]);
            if (ct + 1 < CT)
              for (int g = 0; g < G; g++)
                bc[g] = bn[g];
          }
        } else
#pragma unroll
          for (int ct = 0; ct < CT; ct++)
            if (CT == 1 ||
                ct < tiles) {  // the whole wave: past the tokens, nothing
              osmos_fb bx[G];
              for (int g = 0; g < G; g++)
                bx[g] =
                    osmos_load_b(xb[ct] + (uint64_t)(k0 / kTile + g) * kFrag);
              for (int g = 0; g < G; g++)
                acc[ct] = osmos_mma(a[g], bx[g], acc[ct]);
            }
      }
    }
  float* part = (float*)lds_all;
#pragma unroll
  for (int ct = 0; ct < CT; ct++) {
    if (CT > 1 && ct >= tiles)
      break;          // the block's: every wave the same tiles
    __syncthreads();  // the LDS free: the slabs done, or the tile before summed
    for (int j = 0; j < 8; j++)
      part[(wave * 8 + j) * kWave + lane] = acc[ct][j];
    __syncthreads();
    if (CT == 1 && wave != 0 && !kSpread)
      return;
    if (wave == 0 || kSpread) {
      for (int j = kSpread ? wave : 0; j < 8; j += kSpread ? S::kWaves : 1) {
        const uint32_t t = c0 + ct * kTile + osmos_acc_col(j);
        float s = part[j * kWave + lane];
        for (int v = 1; v < S::kWaves; v++)
          s += part[(v * 8 + j) * kWave + lane];
        if constexpr (E) {
          if (!ep.plain) {
            const float u = s * ep.scale;
            s = silu(u);
          }
          if (t < n)
            x16_put(ep.x16, t, row0 + osmos_acc_row(j), ep.cols, s,
                    ep.overflow);
          else if (ep.plain)
            ep.x16[x16_at(t, row0 + osmos_acc_row(j), ep.cols)] =
                (_Float16)0.0f;  // mm_x16's tile
                                 // past n: zero
        }
        if constexpr (__is_same(Take, StoreY)) {
          if (y && t < n)
            y[(uint64_t)t * ys + row0 + osmos_acc_row(j)] = s;
        } else {
          take(ct, j, t, s);
        }
      }
    }
  }
}

// Shared prompt-GEMM K-partition body for gemm_kernel and
// gemm_gated_mean_kernel: double-buffered LDS, exact tile()-order partition
// schedule (slabs p, p + W, ... summed into run[RM][RN]). For SL < 64, stages
// SP slabs of the same partition per barrier (Q5_K / Q5_KR: SP = 4 -> 128
// K-vals/barrier & NR = 4 decode_hn; Q4_K: SP = 2).
template<quant::Type T, class S>
constexpr int gemm_stage_slabs() {
  return S::kSlab >= 64                              ? 1
         : (T == quant::kQ5_KR || T == quant::kQ5_K) ? 128 / S::kSlab
                                                     : 64 / S::kSlab;
}
template<quant::Type T, class S, int RM, int RN, int WR, int WC, bool AllowRun4,
         bool PipeB = false>
__device__ __attribute__((always_inline)) inline void gemm_body(
    const uint8_t* __restrict__ w, uint32_t row0, uint32_t row_end,
    uint32_t cols, const _Float16* const (&xb)[RN], const bool (&live)[RN],
    int wr,
    _Float16 (
        *lds2)[gemm_stage_slabs<T, S>() * kTile * RM * WR * (S::kSlab + kPad)],
    f8 (&run)[RM][RN]) {
  static_assert(WR * WC * kWave == 256, "8 waves");
  constexpr int SL = S::kSlab, G = SL / kTile, W = S::kWaves,
                BM = kTile * RM * WR;
  constexpr int SP = gemm_stage_slabs<T, S>();
  static_assert(SP == 1 || SP == 2 || SP == 4, "1, 2 or 4 slabs per stage");
  constexpr int RL = SL + kPad, CPR = SL / quant::kChunk, CH = BM * CPR / 256;
  static_assert((BM * CPR) % 256 == 0, "a slab's chunks whole");
  constexpr int NR = (AllowRun4 && kRuns<T> && CPR % 4 == 0 &&
                      (BM * CPR * SP / 4) % 256 == 0 && T != quant::kQ4_K)
                         ? 4
                     : (AllowRun4 && kRuns<T> && CPR % 2 == 0 &&
                        (BM * CPR * SP / 2) % 256 == 0)
                         ? 2
                         : 1;
  constexpr int RUNS = (BM * CPR * SP / NR) / 256;
  constexpr int R_SLAB = BM * CPR / NR;  // runs per single slab
  const uint32_t slabs = cols / SL;
  const int nparts = slabs < (uint32_t)W
                         ? (int)slabs
                         : W;  // (slabs < W: waves nparts..W-1 add +0 in tile)
  auto stage_len = [&](uint32_t s) -> int {
    if constexpr (SP == 1)
      return 1;
    const uint32_t rem = (slabs - 1u - s) / (uint32_t)W + 1u;
    return rem < (uint32_t)SP ? (int)rem : SP;
  };
  auto decode_runs = [&](uint32_t s0, int step, h8(*out)[NR]) {
#pragma unroll
    for (int c = 0; c < RUNS; c++) {
      const int idx = threadIdx.x + 256 * c;
      const int sp = SP == 1 ? 0 : idx / R_SLAB;
      if (SP > 1 && sp >= step)
        continue;
      const int u = SP == 1 ? idx : idx % R_SLAB;
      const int r = u / (CPR / NR), ck = (u % (CPR / NR)) * NR;
      const uint32_t row = row0 + r < row_end ? row0 + r : row_end - 1;
      const uint32_t k0 = (s0 + (uint32_t)sp * W) * SL;
      int kk;
      quant::decode_hn<T, NR>(
          quant::at<T>(w, row, cols, k0 / quant::kChunk + ck, &kk), kk, out[c]);
    }
  };
  auto put_runs = [&](_Float16* buf, int step, h8(*v)[NR]) {
#pragma unroll
    for (int c = 0; c < RUNS; c++) {
      const int idx = threadIdx.x + 256 * c;
      const int sp = SP == 1 ? 0 : idx / R_SLAB;
      if (SP > 1 && sp >= step)
        continue;
      const int u = SP == 1 ? idx : idx % R_SLAB;
      const int r = u / (CPR / NR), ck = (u % (CPR / NR)) * NR;
      _Float16* dst = buf + sp * BM * RL;
#pragma unroll
      for (int x = 0; x < NR; x++)
        *(h8*)(dst + r * RL + (ck + x) * quant::kChunk) = v[c][x];
    }
  };
  auto decode = [&](uint32_t s0, int step, h8(*out)[CH]) {
#pragma unroll
    for (int sp = 0; sp < SP; sp++) {
      if (sp >= step)
        break;
      const uint32_t k0 = (s0 + (uint32_t)sp * W) * SL;
#pragma unroll
      for (int c = 0; c < CH; c++) {
        const int d = threadIdx.x + 256 * c, r = d / CPR, ck = d % CPR;
        const uint32_t row = row0 + r < row_end ? row0 + r : row_end - 1;
        int kk;
        out[sp][c] = quant::decode_h<T>(
            quant::at<T>(w, row, cols, k0 / quant::kChunk + ck, &kk), kk);
      }
    }
  };
  auto put = [&](_Float16* buf, int step, const h8(*v)[CH]) {
#pragma unroll
    for (int sp = 0; sp < SP; sp++) {
      if (sp >= step)
        break;
      _Float16* dst = buf + sp * BM * RL;
#pragma unroll
      for (int c = 0; c < CH; c++) {
        const int d = threadIdx.x + 256 * c, r = d / CPR, ck = d % CPR;
        *(h8*)(dst + r * RL + ck * quant::kChunk) = v[sp][c];
      }
    }
  };
  f8 acc[RM][RN];
  for (int i = 0; i < RM; i++)
    for (int j = 0; j < RN; j++)
      acc[i][j] = f8{};
  int cur_step = stage_len(0);
  if constexpr (NR > 1) {
    h8 v[RUNS][NR];
    decode_runs(0, cur_step, v);
    put_runs(lds2[0], cur_step, v);
  } else {
    h8 v[SP][CH];
    decode(0, cur_step, v);
    put(lds2[0], cur_step, v);
  }
  __syncthreads();
  int p = 0, cur = 0;
  uint32_t sl = 0;
  for (;;) {
    const uint32_t next_in_p = sl + (uint32_t)cur_step * W;
    const bool more_p = next_in_p < slabs;
    const int np = more_p ? p : p + 1;
    const uint32_t nsl = more_p ? next_in_p : (uint32_t)np;
    const bool next = np < nparts;
    const int nxt_step = next ? stage_len(nsl) : 0;
    h8 v_run[NR > 1 ? RUNS : 1][NR > 1 ? NR : 1];
    h8 v_one[NR > 1 ? 1 : SP][NR > 1 ? 1 : CH];
    if (next) {
      if constexpr (NR > 1)
        decode_runs(nsl, nxt_step, v_run);
      else
        decode(nsl, nxt_step, v_one);
    }
#pragma unroll
    for (int sp = 0; sp < SP; sp++) {
      if (sp >= cur_step)
        break;
      const uint32_t k0 = (sl + (uint32_t)sp * W) * SL;
      const _Float16* lds = lds2[cur] + sp * BM * RL;
      const uint64_t g_base = (uint64_t)(k0 / kTile) * kFrag;
      if constexpr (PipeB) {
        osmos_fb bc[RN];
        for (int j = 0; j < RN; j++)
          bc[j] = osmos_load_b(xb[j] + g_base);
#pragma unroll
        for (int g = 0; g < G; g++) {
          osmos_fa a[RM];
          osmos_fb bn[RN];
          for (int i = 0; i < RM; i++)
            a[i] =
                osmos_load_a(lds + (wr * RM + i) * kTile * RL + g * kTile, RL);
          if (g + 1 < G) {
            const uint64_t gn_off = g_base + (uint64_t)(g + 1) * kFrag;
            for (int j = 0; j < RN; j++)
              bn[j] = osmos_load_b(xb[j] + gn_off);
          }
          for (int j = 0; j < RN; j++)
            if (live[j])
              for (int i = 0; i < RM; i++)
                acc[i][j] = osmos_mma(a[i], bc[j], acc[i][j]);
          if (g + 1 < G)
            for (int j = 0; j < RN; j++)
              bc[j] = bn[j];
        }
      } else {
#pragma unroll
        for (int g = 0; g < G; g++) {
          osmos_fa a[RM];
          osmos_fb b[RN];
          for (int i = 0; i < RM; i++)
            a[i] =
                osmos_load_a(lds + (wr * RM + i) * kTile * RL + g * kTile, RL);
          const uint64_t g_off = g_base + (uint64_t)g * kFrag;
          for (int j = 0; j < RN; j++)
            b[j] = osmos_load_b(xb[j] + g_off);
          // Guarded WMMA keeps per-j vmcnt waits overlapped with b[j+1..RN-1]
          // loads and prevents LLVM from hoisting all G iterations' global
          // loads at once.
          for (int j = 0; j < RN; j++)
            if (live[j])
              for (int i = 0; i < RM; i++)
                acc[i][j] = osmos_mma(a[i], b[j], acc[i][j]);
        }
      }
    }
    if (!more_p) {  // the partition's sum done: into the running sum, the next
                    // from zero
      for (int i = 0; i < RM; i++)
        for (int j = 0; j < RN; j++) {
          if (p == 0)
            run[i][j] = acc[i][j];
          else
            for (int e = 0; e < 8; e++)
              run[i][j][e] += acc[i][j][e];
          acc[i][j] = f8{};
        }
    }
    if (!next)
      break;
    if constexpr (NR > 1)
      put_runs(lds2[cur ^ 1], nxt_step, v_run);
    else
      put(lds2[cur ^ 1], nxt_step,
          v_one);  // the other buffer: read last before the barrier ending the
                   // slab before
    __syncthreads();
    cur ^= 1, p = np, sl = nsl, cur_step = nxt_step;
  }
}

// a prompt's GEMM (cols >= the shape's W slabs, many tokens): a block BM = 16
// RM WR rows x BN = 16 RN WC tokens
template<quant::Type T, class S, int RM, int RN, int WR, int WC,
         bool PipeB = false>
__global__ __launch_bounds__(256) void gemm_kernel(
    const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1,
    uint32_t rows0, uint32_t rows1, uint32_t cols,
    const _Float16* __restrict__ x16, uint32_t n, float* __restrict__ y0,
    float* __restrict__ y1, uint32_t ys0, uint32_t ys1) {
  static_assert(WR * WC * kWave == 256, "8 waves");
  constexpr int SL = S::kSlab, W = S::kWaves, BM = kTile * RM * WR,
                BN = kTile * RN * WC, RL = SL + kPad;
  __shared__ __attribute__((
      aligned(32))) _Float16 lds2[2][gemm_stage_slabs<T, S>() * BM * RL];
  const uint8_t* w = blockIdx.y ? w1 : w0;
  const uint32_t rows = blockIdx.y ? rows1 : rows0, ys = blockIdx.y ? ys1 : ys0;
  float* y = blockIdx.y ? y1 : y0;
  // 2D L2 tile swizzle: sweep z across groups of 8 row-blocks so concurrent
  // token-blocks share w in L2 (0-ULP).
  uint32_t bx = blockIdx.x, bz = blockIdx.z;
  if (gridDim.z > 1u && gridDim.x > 8u) {
    constexpr uint32_t kGM = 8u;
    const uint32_t lin = bz * gridDim.x + bx;
    const uint32_t group_sz = kGM * gridDim.z;
    const uint32_t grp = lin / group_sz;
    const uint32_t r0 = grp * kGM;
    const uint32_t gm = gridDim.x - r0 < kGM ? gridDim.x - r0 : kGM;
    const uint32_t rem = lin - grp * group_sz;
    bx = r0 + rem % gm;
    bz = rem / gm;
  }
  const uint32_t row0 = bx * BM, c0 = bz * BN;
  if (row0 >= rows)
    return;  // the whole block
  const int wave = threadIdx.x / kWave, wr = wave / WC, wc = wave % WC;
  const _Float16* xb[RN];
  bool live[RN];
  for (int j = 0; j < RN; j++) {
    const uint32_t t0 = c0 + (wc * RN + j) * kTile;
    live[j] = t0 < n, xb[j] = x16 + x16_at(t0 < n ? t0 : c0, 0, cols);
  }
  f8 run[RM][RN];
  gemm_body<T, S, RM, RN, WR, WC, true, PipeB>(w, row0, rows, cols, xb, live,
                                               wr, lds2, run);
  const uint32_t slabs = cols / SL;
  if constexpr (!osmos_cuda && (T == quant::kBF16 || T == quant::kBF16R)) {
    constexpr int kEpiStride = kTile + 1;
    static_assert(8 * kTile * kEpiStride * sizeof(float) <= sizeof(lds2),
                  "lds2 fits per-wave 16x17 float tile");
    __syncthreads();
    float (*epi)[kEpiStride] = (float (*)[kEpiStride])(
        (uint8_t*)lds2 + wave * kTile * kEpiStride * sizeof(float));
    const int lane = threadIdx.x & 31, half_w = lane >> 4, dr = lane & 15;
    for (int j = 0; j < RN; j++) {
      const uint32_t t_tile = c0 + (wc * RN + j) * kTile;
      if (t_tile >= n)
        continue;
      for (int i = 0; i < RM; i++) {
        const uint32_t r = row0 + (wr * RM + i) * kTile;
        if (r >= rows)
          continue;
#pragma unroll
        for (int e = 0; e < 8; e++)
          epi[osmos_acc_col(e)][osmos_acc_row(e)] =
              slabs < (uint32_t)W ? run[i][j][e] + 0.0f : run[i][j][e];
        osmos_wave_barrier();
        if (r + (uint32_t)dr < rows) {
#pragma unroll
          for (int tk = 0; tk < kTile; tk += 2) {
            const uint32_t t = t_tile + (uint32_t)(tk + half_w);
            if (t < n)
              y[(uint64_t)t * ys + r + (uint32_t)dr] = epi[tk + half_w][dr];
          }
        }
        osmos_wave_barrier();
      }
    }
    return;
  }
  for (int j = 0; j < RN; j++)
    for (int i = 0; i < RM; i++) {
      const uint32_t r = row0 + (wr * RM + i) * kTile;
      if (r >= rows)
        continue;
      for (int e = 0; e < 8; e++) {
        const uint32_t t = c0 + (wc * RN + j) * kTile + osmos_acc_col(e);
        if (t < n)
          y[(uint64_t)t * ys + r + osmos_acc_row(e)] =
              slabs < (uint32_t)W ? run[i][j][e] + 0.0f : run[i][j][e];
      }
    }
}

// Fused dense up + clamped_relu2 -> tiled f16 xe16 prompt GEMM (Mistral 5 dense
// FFN & shared expert): runs gemm_body's exact K-partition sums (0-ULP
// identical to gemm_kernel + m5_clamped_relu2) and writes coalesced 512-byte
// bursts directly into xe16, eliminating the F32 intermediate write+read and
// activation launch.
template<quant::Type T, class S, int RM, int RN, int WR, int WC,
         bool PipeB = false>
__global__ __launch_bounds__(256) void gemm_crelu2_kernel(
    const uint8_t* __restrict__ w, uint32_t rows, uint32_t cols,
    const _Float16* __restrict__ x16, uint32_t n, float clamp_scale,
    float inv_clamp, _Float16* __restrict__ xe16,
    int32_t* __restrict__ overflow) {
  static_assert(WR * WC * kWave == 256, "8 waves");
  constexpr int SL = S::kSlab, W = S::kWaves, BM = kTile * RM * WR,
                BN = kTile * RN * WC, RL = SL + kPad;
  __shared__ __attribute__((
      aligned(32))) _Float16 lds2[2][gemm_stage_slabs<T, S>() * BM * RL];
  uint32_t bx = blockIdx.x, bz = blockIdx.z;
  if (gridDim.z > 1u && gridDim.x > 8u) {
    constexpr uint32_t kGM = 8u;
    const uint32_t lin = bz * gridDim.x + bx;
    const uint32_t group_sz = kGM * gridDim.z;
    const uint32_t grp = lin / group_sz;
    const uint32_t r0 = grp * kGM;
    const uint32_t gm = gridDim.x - r0 < kGM ? gridDim.x - r0 : kGM;
    const uint32_t rem = lin - grp * group_sz;
    bx = r0 + rem % gm;
    bz = rem / gm;
  }
  const uint32_t row0 = bx * BM, c0 = bz * BN;
  if (row0 >= rows)
    return;
  const int wave = threadIdx.x / kWave, lane = threadIdx.x & 31,
            col = lane & 15;
  const int wr = wave / WC, wc = wave % WC;
  const _Float16* xb[RN];
  bool live[RN];
  for (int j = 0; j < RN; j++) {
    const uint32_t t0 = c0 + (wc * RN + j) * kTile;
    live[j] = t0 < n, xb[j] = x16 + x16_at(t0 < n ? t0 : c0, 0, cols);
  }
  f8 run[RM][RN];
  gemm_body<T, S, RM, RN, WR, WC, true, PipeB>(w, row0, rows, cols, xb, live,
                                               wr, lds2, run);
  const uint32_t slabs = cols / SL;
  const uint32_t n16 = (n + kTile - 1) / kTile * kTile;
  constexpr int kHStride = kTile + 2;
  static_assert(8 * kTile * kHStride * sizeof(_Float16) <= sizeof(lds2),
                "lds2 fits per-wave 16x18 f16 tile");
  const bool fast_store = !osmos_cuda && (((uintptr_t)xe16 & 15u) == 0u);
  if (fast_store)
    __syncthreads();
  _Float16 (*hepi)[kHStride] = (_Float16 (*)[kHStride])(
      (uint8_t*)lds2 + wave * kTile * kHStride * sizeof(_Float16));
  bool over = false;
#pragma unroll
  for (int j = 0; j < RN; j++) {
    const uint32_t t_tile = c0 + (wc * RN + j) * kTile;
    if (t_tile >= n16)
      continue;
#pragma unroll
    for (int i = 0; i < RM; i++) {
      const uint32_t r0 = row0 + (wr * RM + i) * kTile;
      if (r0 >= rows)
        continue;
      if (fast_store) {
        const uint32_t t = t_tile + (uint32_t)col;
        if (t < n) {
#pragma unroll
          for (int e = 0; e < 8; e++) {
            const float uv =
                slabs < (uint32_t)W ? run[i][j][e] + 0.0f : run[i][j][e];
            float val = m5act::clamped_relu2(uv, clamp_scale, inv_clamp);
            over |= !(fabsf(val) <= kF16Max);
            osmos_keep(val);
            hepi[col][osmos_acc_row(e)] = (_Float16)val;
          }
        } else {
#pragma unroll
          for (int e = 0; e < 8; e++)
            hepi[col][osmos_acc_row(e)] = (_Float16)0.0f;
        }
        osmos_wave_barrier();
        const int tk = lane >> 1, c_off = (lane & 1) * 8;
        const uint32_t* p4 = (const uint32_t*)&hepi[tk][c_off];
        *(uint4*)(xe16 + x16_at(t_tile, r0, rows) + (uint64_t)lane * 8u) =
            uint4{p4[0], p4[1], p4[2], p4[3]};
        osmos_wave_barrier();
      } else {
#pragma unroll
        for (int e = 0; e < 8; e++) {
          const uint32_t t = t_tile + (uint32_t)osmos_acc_col(e);
          const uint32_t r = r0 + (uint32_t)osmos_acc_row(e);
          float val = 0.0f;
          if (t < n) {
            const float uv =
                slabs < (uint32_t)W ? run[i][j][e] + 0.0f : run[i][j][e];
            val = m5act::clamped_relu2(uv, clamp_scale, inv_clamp);
            over |= !(fabsf(val) <= kF16Max);
            osmos_keep(val);
          }
          if (t < n16)
            xe16[x16_at(t, r, rows)] = (_Float16)val;
        }
      }
    }
  }
  if (over)
    atomicOr(overflow, 1);
}

// Fused dense gate + up + SwiGLU prompt GEMM (BM = 64, BN = 128): holds both
// gate and up slabs in XOR-swizzled (HIP, SL >= 64) or padded LDS so x16 is
// loaded once for both WMMAs, then writes tiled f16 xe16 directly (0-ULP
// identical to gemm_kernel / tile + ops_swiglu_x16; pads rows [n .. n16) with
// 0.0f).
template<quant::Type T, class S, int RM, int RN, int WR, int WC>
__global__ __launch_bounds__(256) void gemm_swiglu_kernel(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
    uint32_t rows, uint32_t cols, const _Float16* __restrict__ x16, uint32_t n,
    float lim, _Float16* __restrict__ xe16, int32_t* __restrict__ overflow) {
  static_assert(WR * WC * kWave == 256, "8 waves");
  constexpr int SL = S::kSlab, G = SL / kTile, W = S::kWaves,
                BM = kTile * RM * WR, BN = kTile * RN * WC;
  constexpr int SP = (SL == 32 && kRuns<T>) ? 4 : 1;
  constexpr bool kSwiz = !osmos_cuda && SL >= 64;
  constexpr int RL = kSwiz ? SL : SL + kPad, CPR = SL / quant::kChunk;
  constexpr int NR =
      !kRuns<T>                                                             ? 1
      : CPR % 4 == 0 && (BM * CPR * SP / 4) % 256 == 0 && T != quant::kQ4_K ? 4
      : CPR % 2 == 0 && (BM * CPR * SP / 2) % 256 == 0                      ? 2
                                                                            : 1;
  constexpr int RUNS = (BM * CPR * SP / NR) / 256;
  constexpr int R_SLAB = BM * CPR / NR;
  static_assert(
      (SL == 128 || SL == 64 || SL == 32) && (BM * CPR * SP) % (256 * NR) == 0,
      "swizzled/padded slabs");
  __shared__ __attribute__((aligned(32))) _Float16 lds2[2][SP * BM * RL];
  const uint32_t row0 = blockIdx.x * BM, c0 = blockIdx.y * BN;
  if (row0 >= rows || c0 >= n)
    return;
  const int wave = threadIdx.x / kWave;
  const int wr = wave / WC, wc = wave % WC;
  const _Float16* xb[RN];
  bool live[RN];
  for (int j = 0; j < RN; j++) {
    const uint32_t t0 = c0 + (wc * RN + j) * kTile;
    live[j] = t0 < n, xb[j] = x16 + x16_at(t0 < n ? t0 : c0, 0, cols);
  }
  f8 run_g[RM][RN], acc_g[RM][RN], run_u[RM][RN], acc_u[RM][RN];
  const uint32_t slabs = cols / SL;
  const int nparts = slabs < (uint32_t)W ? (int)slabs : W;
  auto stage_len = [&](uint32_t s) -> int {
    if constexpr (SP == 1)
      return 1;
    const uint32_t rem = (slabs - 1u - s) / (uint32_t)W + 1u;
    return rem < (uint32_t)SP ? (int)rem : SP;
  };
  auto decode_w = [&](const uint8_t* w, uint32_t s0, int step, h8(*out)[NR]) {
#pragma unroll
    for (int c = 0; c < RUNS; c++) {
      const int idx = threadIdx.x + 256 * c;
      const int sp = SP == 1 ? 0 : idx / R_SLAB;
      if (SP > 1 && sp >= step)
        continue;
      const int u = SP == 1 ? idx : idx % R_SLAB;
      const int r = u / (CPR / NR), ck = (u % (CPR / NR)) * NR;
      const uint32_t row = row0 + r < rows ? row0 + r : rows - 1;
      const uint32_t k0 = (s0 + (uint32_t)sp * W) * SL;
      int kk;
      if constexpr (NR > 1)
        quant::decode_hn<T, NR>(
            quant::at<T>(w, row, cols, k0 / quant::kChunk + ck, &kk), kk,
            out[c]);
      else
        out[c][0] = quant::decode_h<T>(
            quant::at<T>(w, row, cols, k0 / quant::kChunk + ck, &kk), kk);
    }
  };
  auto put_w = [&](_Float16* buf, int step, h8(*v)[NR]) {
#pragma unroll
    for (int c = 0; c < RUNS; c++) {
      const int idx = threadIdx.x + 256 * c;
      const int sp = SP == 1 ? 0 : idx / R_SLAB;
      if (SP > 1 && sp >= step)
        continue;
      const int u = SP == 1 ? idx : idx % R_SLAB;
      const int r = u / (CPR / NR), ck = (u % (CPR / NR)) * NR;
      _Float16* dst = buf + sp * BM * RL;
#pragma unroll
      for (int x = 0; x < NR; x++) {
        if constexpr (kSwiz) {
          const int g_tile = ((ck + x) >> 1) ^ (r & (G - 1));
          const int sub = (ck + x) & 1;
          *(h8*)(dst + r * RL + g_tile * 16 + sub * 8) = v[c][x];
        } else {
          *(h8*)(dst + r * RL + (ck + x) * quant::kChunk) = v[c][x];
        }
      }
    }
  };
  for (int i = 0; i < RM; i++)
    for (int j = 0; j < RN; j++)
      acc_g[i][j] = f8{}, acc_u[i][j] = f8{};
  int p = 0;
  uint32_t sl = 0;
  for (;;) {
    const int step = stage_len(sl);
    h8 vg[RUNS][NR], vu[RUNS][NR];
    decode_w(wg, sl, step, vg);
    decode_w(wu, sl, step, vu);
    put_w(lds2[0], step, vg);
    put_w(lds2[1], step, vu);
    __syncthreads();
#pragma unroll
    for (int sp = 0; sp < SP; sp++) {
      if (sp >= step)
        break;
      const uint32_t k0 = (sl + (uint32_t)sp * W) * SL;
      const _Float16* lg = lds2[0] + sp * BM * RL;
      const _Float16* lu = lds2[1] + sp * BM * RL;
      const uint64_t g_base = (uint64_t)(k0 / kTile) * kFrag;
      osmos_fb bc[RN];
      for (int j = 0; j < RN; j++)
        bc[j] = osmos_load_b(xb[j] + g_base);
#pragma unroll
      for (int g = 0; g < G; g++) {
        osmos_fb bn[RN];
        osmos_fa ag[RM], au[RM];
        if (g + 1 < G) {
          const uint64_t gn_off = g_base + (uint64_t)(g + 1) * kFrag;
          for (int j = 0; j < RN; j++)
            bn[j] = osmos_load_b(xb[j] + gn_off);
        }
        for (int i = 0; i < RM; i++) {
          if constexpr (kSwiz) {
            const int lr = (wr * RM + i) * kTile + (threadIdx.x & 15);
            const int gs = g ^ (lr & (G - 1));
            ag[i] = *(const osmos_h16*)(lg + lr * RL + gs * 16);
            au[i] = *(const osmos_h16*)(lu + lr * RL + gs * 16);
          } else {
            ag[i] =
                osmos_load_a(lg + (wr * RM + i) * kTile * RL + g * kTile, RL);
            au[i] =
                osmos_load_a(lu + (wr * RM + i) * kTile * RL + g * kTile, RL);
          }
        }
        for (int j = 0; j < RN; j++)
          if (live[j]) {
            for (int i = 0; i < RM; i++)
              acc_g[i][j] = osmos_mma(ag[i], bc[j], acc_g[i][j]);
            for (int i = 0; i < RM; i++)
              acc_u[i][j] = osmos_mma(au[i], bc[j], acc_u[i][j]);
          }
        if (g + 1 < G)
          for (int j = 0; j < RN; j++)
            bc[j] = bn[j];
      }
    }
    const uint32_t next_in_p = sl + (uint32_t)step * W;
    const bool more_p = next_in_p < slabs;
    const int np = more_p ? p : p + 1;
    const uint32_t nsl = more_p ? next_in_p : (uint32_t)np;
    if (!more_p) {
      for (int i = 0; i < RM; i++)
        for (int j = 0; j < RN; j++) {
          if (p == 0)
            run_g[i][j] = acc_g[i][j], run_u[i][j] = acc_u[i][j];
          else
            for (int e = 0; e < 8; e++)
              run_g[i][j][e] += acc_g[i][j][e],
                  run_u[i][j][e] += acc_u[i][j][e];
          acc_g[i][j] = f8{}, acc_u[i][j] = f8{};
        }
    }
    if (np >= nparts)
      break;
    __syncthreads();
    p = np, sl = nsl;
  }
  const uint32_t n16 = (n + kTile - 1) / kTile * kTile;
  constexpr int kHStride = kTile + 2;
  static_assert(8 * kTile * kHStride * sizeof(_Float16) <= sizeof(lds2),
                "lds2 fits per-wave 16x18 f16 tile");
  const bool fast_store = ((uintptr_t)xe16 & 15u) == 0u;
  if (fast_store)
    __syncthreads();
  _Float16 (*hepi)[kHStride] = (_Float16 (*)[kHStride])(
      (uint8_t*)lds2 + wave * kTile * kHStride * sizeof(_Float16));
  const int lane = threadIdx.x & 31;
  bool over = false;
  for (int j = 0; j < RN; j++) {
    const uint32_t t_base = c0 + (wc * RN + j) * kTile;
    if (t_base >= n16)
      continue;
    for (int i = 0; i < RM; i++) {
      const uint32_t r0 = row0 + (wr * RM + i) * kTile;
      if (r0 >= rows)
        continue;
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const uint32_t tc = (uint32_t)osmos_acc_col(e),
                       tr = (uint32_t)osmos_acc_row(e);
        const uint32_t t = t_base + tc;
        float val = 0.0f;
        if (t < n) {
          const float gv =
              slabs < (uint32_t)W ? run_g[i][j][e] + 0.0f : run_g[i][j][e];
          const float uv =
              slabs < (uint32_t)W ? run_u[i][j][e] + 0.0f : run_u[i][j][e];
          const float g1 = fminf(gv, lim), u1 = fminf(fmaxf(uv, -lim), lim);
          val = silu(g1) * u1;
          over |= !(fabsf(val) <= kF16Max);
          osmos_keep(val);
        }
        if (fast_store)
          hepi[tc][tr] = (_Float16)val;
        else if (t < n16)
          xe16[x16_at(t, r0 + tr, rows)] = (_Float16)val;
      }
      if (fast_store) {
        osmos_wave_barrier();
        const int tk = lane >> 1, c_off = (lane & 1) * 8;
        const uint32_t* p4 = (const uint32_t*)&hepi[tk][c_off];
        *(uint4*)(xe16 + x16_at(t_base, r0, rows) + (uint64_t)lane * 8u) =
            uint4{p4[0], p4[1], p4[2], p4[3]};
        osmos_wave_barrier();
      }
    }
  }
  if (over)
    atomicOr(overflow, 1);
}

// one matrix, or two of one type on the same x16 (blockIdx.y the matrix: a
// pair's blocks in one launch - the shared expert's gate and up, q_a and kv),
// each tile as alone; the grid's rows the larger's, a block past its matrix's
// rows nothing
template<quant::Type T, class S, int CT>
__global__ __launch_bounds__(kWave* S::kWaves) void kernel(
    const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1,
    uint32_t rows0, uint32_t rows1, uint32_t cols,
    const _Float16* __restrict__ x16, uint32_t n, float* __restrict__ y0,
    float* __restrict__ y1, uint32_t ys0, uint32_t ys1) {
  __shared__ __attribute__((aligned(32))) _Float16 lds[S::kLdsHalves];
  const uint32_t row0 = blockIdx.x * kTile;
  if (row0 >= (blockIdx.y ? rows1 : rows0))
    return;  // the whole block
  tile<T, S, CT>(blockIdx.y ? w1 : w0, row0, cols, x16, cols,
                 blockIdx.z * kTile * CT, n, blockIdx.y ? y1 : y0,
                 blockIdx.y ? ys1 : ys0, lds, Silu{}, StoreY{});
}

// a batch's matrices (mm_batch): one type and cols, each its own x16 -
// blockIdx.y the part, each tile as alone
constexpr int kBatch = 8;
struct Parts {
  const uint8_t* w[kBatch];
  const _Float16* x16[kBatch];
  float* y[kBatch];
  uint32_t rows[kBatch], ys[kBatch], tile_end[kBatch];
};
template<quant::Type T, class S, int CT>
__global__ __launch_bounds__(kWave* S::kWaves) void batch_kernel(Parts p,
                                                                 uint32_t count,
                                                                 uint32_t cols,
                                                                 uint32_t n) {
  __shared__ __attribute__((aligned(32))) _Float16 lds[S::kLdsHalves];
  const uint32_t ti = blockIdx.x;
  uint32_t b = 0;
  while (b + 1 < count && ti >= p.tile_end[b])
    b++;
  const uint32_t row0 = (ti - (b ? p.tile_end[b - 1] : 0)) * kTile;
  tile<T, S, CT>(p.w[b], row0, cols, p.x16[b], cols, blockIdx.z * kTile * CT, n,
                 p.y[b], p.ys[b], lds, Silu{}, StoreY{});
}

struct PartsX16 {
  Parts p;
  _Float16* x16_out[kBatch];
  int32_t* overflow;
};
template<quant::Type T, class S, int CT>
__global__ __launch_bounds__(kWave* S::kWaves) void batch_x16_kernel(
    PartsX16 px, uint32_t count, uint32_t cols, uint32_t n) {
  __shared__ __attribute__((aligned(32))) _Float16 lds[S::kLdsHalves];
  const uint32_t ti = blockIdx.x;
  uint32_t b = 0;
  while (b + 1 < count && ti >= px.p.tile_end[b])
    b++;
  const uint32_t row0 = (ti - (b ? px.p.tile_end[b - 1] : 0)) * kTile;
  const Silu ep = {0.0f, px.x16_out[b], px.overflow, px.p.rows[b], true};
  tile<T, S, CT, true>(px.p.w[b], row0, cols, px.p.x16[b], cols,
                       blockIdx.z * kTile * CT, n, px.p.y[b], px.p.ys[b], lds,
                       ep, StoreY{});
}

// one matrix with the silu epilogue (mm_run_silu)
template<quant::Type T, class S, int CT>
__global__ __launch_bounds__(kWave* S::kWaves) void kernel_silu(
    const uint8_t* __restrict__ w, uint32_t rows, uint32_t cols,
    const _Float16* __restrict__ x16, uint32_t n, float* __restrict__ y,
    uint32_t ys, Silu ep) {
  __shared__ __attribute__((aligned(32))) _Float16 lds[S::kLdsHalves];
  const uint32_t row0 = blockIdx.x * kTile;
  if (row0 >= rows)
    return;
  tile<T, S, CT, true>(w, row0, cols, x16, cols, blockIdx.z * kTile * CT, n, y,
                       ys, lds, ep);
}

// the hyper-connection mixer's up with q4x_hc_gated_mean's mean as its
// epilogue: up's rows hc streams of dim, a block one 16-row tile of each stream
// in turn (tile's own sums, the same bits as mm_run's), each wave keeping its
// rows' sum += xn sigmoid(up) in stream order - the gated mean's expression and
// order - then out = sum / hc and its f16 for the next matmul; up's own F32 (hc
// dim a token) never written nor read back
struct GatedMean {
  const float* xn;  // [token][hc][dim]
  float* out;       // [token][dim]
  _Float16* x16;    // out's f16 (dim wide, its tokens from row0), or nullptr
  int32_t* overflow;
  uint32_t row0, hc, dim;
};
template<quant::Type T, class S, int CT>
__global__ __launch_bounds__(kWave* S::kWaves) void kernel_gated_mean(
    const uint8_t* __restrict__ w, uint32_t cols,
    const _Float16* __restrict__ x16, uint32_t n, GatedMean gm) {
  __shared__ __attribute__((aligned(32))) _Float16 lds[S::kLdsHalves];
  const uint32_t d0 = blockIdx.x * kTile, c0 = blockIdx.z * kTile * CT;

  float sum[CT][8] = {};
  for (uint32_t s = 0; s < gm.hc; s++) {
    tile<T, S, CT, false>(w, s * gm.dim + d0, cols, x16, cols, c0, n, nullptr,
                          0, lds, {}, [&](int ct, int j, uint32_t t, float g) {
                            if (t < n)
                              sum[ct][j] +=
                                  gm.xn[((uint64_t)t * gm.hc + s) * gm.dim +
                                        d0 + osmos_acc_row(j)] *
                                  sigmoid(g);
                          });
    __syncthreads();  // wave 0 done with the sums' LDS before the next stream's
                      // slabs
  }
#pragma unroll
  for (int ct = 0; ct < CT; ct++)
    for (int j = threadIdx.x / kWave; j < 8;
         j += S::kWaves) {  // the rows this wave took (tile's kSpread)
      const uint32_t t = c0 + ct * kTile + osmos_acc_col(j),
                     d = d0 + osmos_acc_row(j);
      if (t >= n)
        continue;
      const float v = sum[ct][j] / (float)gm.hc;
      gm.out[(uint64_t)t * gm.dim + d] = v;
      if (gm.x16)
        x16_put(gm.x16, gm.row0 + t, d, gm.dim, v, gm.overflow);
    }
}

// prompt-sized GEMM for the hyper-connection mixer's up + gated mean:
// gemm_body's exact partition schedule per stream, accumulating sum += xn *
// sigmoid(up) in stream order without materializing up's F32 output (0-ULP
// identical to mm_run + q4x_hc_gated_mean). Hoisting all 8 gm.xn loads ahead of
// the sigmoid loop overlaps DRAM fetches with ALU.
template<quant::Type T, class S, int RM, int RN, int WR, int WC>
__global__ __launch_bounds__(256) void gemm_gated_mean_kernel(
    const uint8_t* __restrict__ w, uint32_t cols,
    const _Float16* __restrict__ x16, uint32_t n, GatedMean gm) {
  static_assert(WR * WC * kWave == 256, "8 waves");
  constexpr int SL = S::kSlab, W = S::kWaves, BM = kTile * RM * WR,
                BN = kTile * RN * WC, RL = SL + kPad;
  constexpr int kEpiStride = kTile + 1;
  __shared__ __attribute__((aligned(32))) union {
    _Float16 lds2[2][gemm_stage_slabs<T, S>() * BM * RL];
    float epi[8][kTile][kEpiStride];
  } smem;
  const uint32_t d0 = blockIdx.x * BM, c0 = blockIdx.z * BN;
  if (d0 >= gm.dim)
    return;
  const int wave = threadIdx.x / kWave, wr = wave / WC, wc = wave % WC;
  const _Float16* xb[RN];
  bool live[RN];
  for (int j = 0; j < RN; j++) {
    const uint32_t t0 = c0 + (wc * RN + j) * kTile;
    live[j] = t0 < n, xb[j] = x16 + x16_at(t0 < n ? t0 : c0, 0, cols);
  }
  const uint32_t slabs = cols / SL;
  // Hold sum_t directly in coalesced (token, dim) layout: each lane owns dim =
  // d_base + (lane & 15) across 8 tokens (tk = 2*k + (lane >> 4)). Transposing
  // each stream's run[i][j] through smem.epi turns 32 KB-strided gm.xn loads
  // and 8 KB-strided gm.out / gm.x16 stores into 100%-coalesced 64-byte
  // full-line transactions at strict 0-ULP.
  float (*epi)[kEpiStride] = smem.epi[wave];
  const int lane = threadIdx.x & 31, half_w = lane >> 4, dr = lane & 15;
  float sum_t[RM][RN][8];
#pragma unroll
  for (int i = 0; i < RM; i++)
#pragma unroll
    for (int j = 0; j < RN; j++)
#pragma unroll
      for (int k = 0; k < 8; k++)
        sum_t[i][j][k] = 0.0f;
  for (uint32_t s = 0; s < gm.hc; s++) {
    f8 run[RM][RN];
    gemm_body<T, S, RM, RN, WR, WC, true, true>(w, s * gm.dim + d0,
                                                (s + 1) * gm.dim, cols, xb,
                                                live, wr, smem.lds2, run);
    __syncthreads();  // all waves done reading smem.lds2 in gemm_body
    for (int j = 0; j < RN; j++) {
      const uint32_t t_tile = c0 + (wc * RN + j) * kTile;
      if (t_tile >= n)
        continue;
      for (int i = 0; i < RM; i++) {
        const uint32_t d_base = d0 + (wr * RM + i) * kTile;
        if (d_base >= gm.dim)
          continue;
#pragma unroll
        for (int e = 0; e < 8; e++)
          epi[osmos_acc_col(e)][osmos_acc_row(e)] =
              slabs < (uint32_t)W ? run[i][j][e] + 0.0f : run[i][j][e];
        osmos_wave_barrier();
        const uint32_t d = d_base + (uint32_t)dr;
        if (d < gm.dim) {
#pragma unroll
          for (int k = 0; k < 8; k++) {
            const uint32_t t = t_tile + (uint32_t)(2 * k + half_w);
            if (t < n) {
              const float* xp = gm.xn + ((uint64_t)t * gm.hc + s) * gm.dim + d;
#if defined(__HIP__)
              const float xv = __builtin_nontemporal_load(xp);
#else
              const float xv = *xp;
#endif
              sum_t[i][j][k] += xv * sigmoid(epi[2 * k + half_w][dr]);
            }
          }
        }
        osmos_wave_barrier();
      }
    }
    if (s + 1 < gm.hc)
      __syncthreads();  // smem free for the next stream's gemm_body
  }
  bool over = false;
  for (int j = 0; j < RN; j++) {
    const uint32_t t_tile = c0 + (wc * RN + j) * kTile;
    if (t_tile >= n)
      continue;
    for (int i = 0; i < RM; i++) {
      const uint32_t d_base = d0 + (wr * RM + i) * kTile;
      if (d_base >= gm.dim)
        continue;
      const uint32_t d = d_base + (uint32_t)dr;
      if (d >= gm.dim)
        continue;
#pragma unroll
      for (int k = 0; k < 8; k++) {
        const uint32_t t = t_tile + (uint32_t)(2 * k + half_w);
        if (t < n) {
          float v = sum_t[i][j][k] / (float)gm.hc;
          gm.out[(uint64_t)t * gm.dim + d] = v;
          if (gm.x16) {
            over |= !(fabsf(v) <= kF16Max);
            osmos_keep(v);
            gm.x16[x16_at(gm.row0 + t, d, gm.dim)] = (_Float16)v;
          }
        }
      }
    }
  }
  if (over)
    atomicOr(gm.overflow, 1);
}

}  // namespace mm
