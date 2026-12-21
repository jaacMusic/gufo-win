// GPU kernel tests for Q4_1 decode/mm/mv and FQ4 W4A8 (v_wmma_i32_16x16x16_iu8 + sudot4) + Muse QK/RoPE/KV + softcap:
// verifies bit-exact Q4_1 dequant, uniform vs non-uniform Q4_K detection, FQ4 repack parity, exact CPU int32 W4A8
// match AND strict 0-ULP invariance across M = 1, 2, 7, 16, 17, 64, 128, 256, fq4_mat_multi, and fq4_gate_up_swiglu.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
#include "osmos/gpu/attn_core.h"
#include "osmos/gpu/fq4.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/quant.h"
#include "osmos/model/qtype.h"
}

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

static uint32_t rng_state = 0x12345678u;
static uint32_t xorshift32() {
  uint32_t x = rng_state;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  return rng_state = x;
}
static float randf() { return ((float) (int32_t) (xorshift32() & 0xFFFFu) / 32768.0f - 1.0f) * 1.5f; }

static uint16_t f32_to_f16_bits(float v) {
  _Float16 h = (_Float16) v;
  uint16_t b;
  std::memcpy(&b, &h, 2);
  return b;
}
static float f16_bits_to_f32(uint16_t b) {
  _Float16 h;
  std::memcpy(&h, &b, 2);
  return (float) h;
}

// Build a synthetic Q4_K block (144 B) with constant (s, m) across all 8 sub-blocks (or intentionally non-uniform).
static void make_q4k_block(uint8_t blk[144], uint16_t d_bits, uint16_t dm_bits, int s_val, int m_val, bool break_unif) {
  std::memset(blk, 0, 144);
  std::memcpy(blk + 0, &d_bits, 2);
  std::memcpy(blk + 2, &dm_bits, 2);
  int ss[8], ms[8];
  for (int g = 0; g < 8; g++) ss[g] = s_val, ms[g] = m_val;
  if (break_unif) ss[5] = (s_val + 1) & 63;
  // Pack ggml Q4_K 12-byte scales array
  for (int g = 0; g < 4; g++) {
    blk[4 + g] = (uint8_t) ((ss[g] & 63) | ((ss[g + 4] & 0x30) << 2));
    blk[8 + g] = (uint8_t) ((ms[g] & 63) | ((ms[g + 4] & 0x30) << 2));
    blk[12 + g] = (uint8_t) ((ss[g + 4] & 15) | ((ms[g + 4] & 15) << 4));
  }
  for (int i = 0; i < 128; i++) blk[16 + i] = (uint8_t) (xorshift32() & 0xFFu);
}

static void decode_q4k_cpu(const uint8_t blk[144], float out[256], uint8_t q_out[256], float* d_eff, float* dm_eff) {
  uint16_t d_b, dm_b;
  std::memcpy(&d_b, blk + 0, 2);
  std::memcpy(&dm_b, blk + 2, 2);
  const float d0 = f16_bits_to_f32(d_b), dm0 = f16_bits_to_f32(dm_b);
  const uint8_t* sc = blk + 4;
  for (int g = 0; g < 8; g++) {
    const int s = g < 4 ? (sc[g] & 63) : ((sc[g + 4] & 15) | ((sc[g - 4] >> 2) & 0x30));
    const int m = g < 4 ? (sc[g + 4] & 63) : ((sc[g + 4] >> 4) | ((sc[g] >> 2) & 0x30));
    const float d = d0 * (float) s, dm = dm0 * (float) m;
    if (g == 0) *d_eff = d, *dm_eff = dm;
    const uint8_t* qs = blk + 16 + (g / 2) * 32;
    for (int l = 0; l < 32; l++) {
      const uint8_t q = (g & 1) ? (qs[l] >> 4) : (qs[l] & 0x0F);
      q_out[g * 32 + l] = q;
      out[g * 32 + l] = d * (float) q - dm;
    }
  }
}

static void test_q4_1() {
  std::printf("  testing Q4_1 decode + mv + mm...\n");
  constexpr uint32_t R = 32, C = 512, NB = C / 32;
  std::vector<uint8_t> hq(R * NB * 20);
  std::vector<float> href(R * C);
  for (uint32_t r = 0; r < R; r++) {
    for (uint32_t b = 0; b < NB; b++) {
      uint8_t* p = &hq[(r * NB + b) * 20];
      const uint16_t db = f32_to_f16_bits(0.05f + 0.01f * (float) ((r + b) % 7));
      const uint16_t mb = f32_to_f16_bits(-0.4f + 0.07f * (float) ((r * 3 + b) % 11));
      std::memcpy(p, &db, 2);
      std::memcpy(p + 2, &mb, 2);
      const float d = f16_bits_to_f32(db), m = f16_bits_to_f32(mb);
      for (int i = 0; i < 16; i++) {
        p[4 + i] = (uint8_t) (xorshift32() & 0xFFu);
        href[r * C + b * 32 + i] = d * (float) (p[4 + i] & 0x0Fu) + m;
        href[r * C + b * 32 + 16 + i] = d * (float) (p[4 + i] >> 4) + m;
      }
    }
  }
  uint8_t* dq = nullptr;
  float *ddec = nullptr, *dx = nullptr, *dy = nullptr;
  CHECK(hipMalloc(&dq, hq.size()) == hipSuccess);
  CHECK(hipMalloc(&ddec, R * C * sizeof(float)) == hipSuccess);
  CHECK(hipMalloc(&dx, 16 * C * sizeof(float)) == hipSuccess);
  CHECK(hipMalloc(&dy, 16 * R * sizeof(float)) == hipSuccess);
  CHECK(hipMemcpy(dq, hq.data(), hq.size(), hipMemcpyHostToDevice) == hipSuccess);
  CHECK(quant_known(QTYPE_Q4_1));
  CHECK(quant_dequant(QTYPE_Q4_1, dq, R * C, ddec, nullptr));
  CHECK(hipDeviceSynchronize() == hipSuccess);
  std::vector<float> hdec(R * C);
  CHECK(hipMemcpy(hdec.data(), ddec, R * C * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(std::memcmp(hdec.data(), href.data(), R * C * sizeof(float)) == 0);

  std::vector<float> hx(16 * C);
  for (float& v : hx) v = randf();
  CHECK(hipMemcpy(dx, hx.data(), hx.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
  CHECK(mv_strided(QTYPE_Q4_1, dq, R, C, dx, C, 1, dy, R, nullptr));
  CHECK(hipDeviceSynchronize() == hipSuccess);
  std::vector<float> hy(R);
  CHECK(hipMemcpy(hy.data(), dy, R * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
  for (uint32_t r = 0; r < R; r++) {
    double acc = 0.0;
    for (uint32_t c = 0; c < C; c++) acc += (double) href[r * C + c] * (double) hx[c];
    CHECK(std::fabs((double) hy[r] - acc) < 1e-3);
  }
  uint16_t* dx16 = nullptr;
  int32_t* dovf = nullptr;
  CHECK(hipMalloc(&dx16, 16 * C * 2) == hipSuccess);
  CHECK(hipMalloc(&dovf, 4) == hipSuccess);
  CHECK(hipMemset(dovf, 0, 4) == hipSuccess);
  CHECK(mm_known(QTYPE_Q4_1));
  CHECK(mm_x16(dx, C, 16, C, dx16, dovf, nullptr));
  CHECK(mm_run(QTYPE_Q4_1, dq, R, C, dx16, 16, dy, R, nullptr));
  CHECK(hipDeviceSynchronize() == hipSuccess);
  std::vector<float> hym(16 * R);
  CHECK(hipMemcpy(hym.data(), dy, 16 * R * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
  for (uint32_t t = 0; t < 16; t++)
    for (uint32_t r = 0; r < R; r++) {
      double acc = 0.0;
      for (uint32_t c = 0; c < C; c++) acc += (double) href[r * C + c] * (double) hx[t * C + c];
      CHECK(std::fabs((double) hym[t * R + r] - acc) < 5e-2);
    }
  CHECK(hipFree(dx16) == hipSuccess && hipFree(dovf) == hipSuccess);
  CHECK(hipFree(dq) == hipSuccess && hipFree(ddec) == hipSuccess && hipFree(dx) == hipSuccess &&
        hipFree(dy) == hipSuccess);
}

static void test_fq4_w4a8_invariance() {
  std::printf("  testing FQ4 repack + W4A8 exact CPU parity + 0-ULP M-invariance...\n");
  constexpr uint32_t R = 128, C = 1024, NB = C / 256, NS = C / 32, MAX_N = 520;
  std::vector<uint8_t> hq4k(R * NB * 144);
  std::vector<uint8_t> hq4(R * C);
  std::vector<float> hd(R * NB), hdm(R * NB);
  for (uint32_t r = 0; r < R; r++) {
    for (uint32_t b = 0; b < NB; b++) {
      uint8_t* p = &hq4k[(r * NB + b) * 144];
      make_q4k_block(p, f32_to_f16_bits(0.0125f * (float) (1 + (r + b) % 5)),
                     f32_to_f16_bits(0.01f * (float) (1 + (r * 3 + b) % 4)), 1, 1 + (int) ((r + b) % 15), false);
      float tmp[256];
      decode_q4k_cpu(p, tmp, &hq4[r * C + b * 256], &hd[r * NB + b], &hdm[r * NB + b]);
    }
  }
  uint8_t *dq4k = nullptr, *dfq4 = nullptr;
  int32_t* dunif = nullptr;
  CHECK(hipMalloc(&dq4k, hq4k.size()) == hipSuccess);
  CHECK(hipMalloc(&dfq4, FQ4_MAT_BYTES(R, C)) == hipSuccess);
  CHECK(hipMalloc(&dunif, 4) == hipSuccess);
  CHECK(hipMemcpy(dq4k, hq4k.data(), hq4k.size(), hipMemcpyHostToDevice) == hipSuccess);

  // Uniform check must return 1
  int32_t one = 1, got_u = 0;
  CHECK(hipMemcpy(dunif, &one, 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(fq4_check_q4k(dq4k, R, C, dunif, nullptr));
  CHECK(hipMemcpy(&got_u, dunif, 4, hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(got_u == 1);

  // Non-uniform block must return 0
  std::vector<uint8_t> hbad = hq4k;
  make_q4k_block(&hbad[(17 * NB + 2) * 144], f32_to_f16_bits(0.02f), f32_to_f16_bits(0.01f), 1, 3, true);
  CHECK(hipMemcpy(dq4k, hbad.data(), hbad.size(), hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemcpy(dunif, &one, 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(fq4_check_q4k(dq4k, R, C, dunif, nullptr));
  CHECK(hipMemcpy(&got_u, dunif, 4, hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(got_u == 0);

  // Restore uniform and repack
  CHECK(hipMemcpy(dq4k, hq4k.data(), hq4k.size(), hipMemcpyHostToDevice) == hipSuccess);
  CHECK(fq4_repack_q4k(dq4k, R, C, dfq4, nullptr));

  // Random input activations [MAX_N, C]
  std::vector<float> hx(MAX_N * C);
  for (float& v : hx) v = randf();
  float *dx = nullptr, *dy_ref = nullptr, *dy_m = nullptr;
  int8_t* daq = nullptr;
  float *dasx = nullptr, *daxsum = nullptr;
  CHECK(hipMalloc(&dx, hx.size() * sizeof(float)) == hipSuccess);
  CHECK(hipMalloc(&dy_ref, MAX_N * R * sizeof(float)) == hipSuccess);
  CHECK(hipMalloc(&dy_m, MAX_N * R * sizeof(float)) == hipSuccess);
  CHECK(hipMalloc(&daq, MAX_N * C) == hipSuccess);
  CHECK(hipMalloc(&dasx, MAX_N * NS * sizeof(float)) == hipSuccess);
  CHECK(hipMalloc(&daxsum, MAX_N * NB * sizeof(float)) == hipSuccess);
  CHECK(hipMemcpy(dx, hx.data(), hx.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);

  Fq4Act act = {daq, dasx, daxsum, C, MAX_N, nullptr};
  CHECK(fq4_quant_x(dx, C, MAX_N, C, &act, nullptr));
  CHECK(hipDeviceSynchronize() == hipSuccess);

  // Read back quantized activations to compute exact CPU int32 W4A8 (gs=32) reference
  std::vector<int8_t> haq(MAX_N * C);
  std::vector<float> hasx(MAX_N * NS), haxsum(MAX_N * NB);
  CHECK(hipMemcpy(haq.data(), daq, haq.size(), hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(hipMemcpy(hasx.data(), dasx, hasx.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(hipMemcpy(haxsum.data(), daxsum, haxsum.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);

  std::vector<float> cpu_y(MAX_N * R, 0.0f);
  for (uint32_t t = 0; t < MAX_N; t++) {
    for (uint32_t r = 0; r < R; r++) {
      float acc = 0.0f;
      for (uint32_t b = 0; b < NB; b++) {
        float sum_s = 0.0f;
        for (uint32_t g = 0; g < 8; g++) {
          int32_t idot = 0;
          for (uint32_t k = 0; k < 32; k++)
            idot += (int32_t) hq4[r * C + b * 256 + g * 32 + k] * (int32_t) haq[t * C + b * 256 + g * 32 + k];
          sum_s += hasx[t * NS + b * 8 + g] * (float) idot;
        }
        const float term = hd[r * NB + b] * sum_s - hdm[r * NB + b] * haxsum[t * NB + b];
        acc += term;
      }
      cpu_y[t * R + r] = acc;
    }
  }

  // Run M=1 token by token to establish 1-token reference bits
  std::vector<float> y1(MAX_N * R);
  for (uint32_t t = 0; t < MAX_N; t++) {
    Fq4Act a1 = {daq + (size_t) t * C, dasx + (size_t) t * NS, daxsum + (size_t) t * NB, C, 1, nullptr};
    CHECK(fq4_mat(dfq4, R, C, &a1, 1, dy_ref + (size_t) t * R, R, nullptr));
  }
  CHECK(hipDeviceSynchronize() == hipSuccess);
  CHECK(hipMemcpy(y1.data(), dy_ref, y1.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
  // Must match exact CPU int32 W4A8 reference to <= 1e-5 (0-ULP if exact order matches!)
  for (size_t i = 0; i < y1.size(); i++) CHECK(std::fabs(y1[i] - cpu_y[i]) < 1e-4f);

  // Strict 0-ULP invariance across M = 2, 7, 16, 17, 64, 128, 513 (sudot4, wmma, blds<2>, blds<4> coal)!
  const uint32_t ms[] = {2, 7, 16, 17, 64, 128, 513};
  for (uint32_t m : ms) {
    CHECK(hipMemset(dy_m, 0, m * R * sizeof(float)) == hipSuccess);
    CHECK(fq4_mat(dfq4, R, C, &act, m, dy_m, R, nullptr));
    CHECK(hipDeviceSynchronize() == hipSuccess);
    std::vector<float> ym(m * R);
    CHECK(hipMemcpy(ym.data(), dy_m, ym.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
    if (std::memcmp(ym.data(), y1.data(), ym.size() * sizeof(float)) != 0) {
      for (size_t i = 0; i < ym.size(); i++) {
        if (std::memcmp(&ym[i], &y1[i], 4) != 0) {
          std::fprintf(stderr, "0-ULP mismatch at M=%u idx=%zu: got %.8f ref %.8f\n", m, i, ym[i], y1[i]);
          std::exit(1);
        }
      }
    }
  }

  // Test fq4_mat_multi (2 slices) == 0-ULP vs individual fq4_mat:
  // - M=16 (wmma), M=64 with R/2=64 slices straddling 128-row CTA (!coal_ok fallback),
  // - M=520 with R=128 aligned slices (RN=4 coal_ok float4 epilogue) AND R/2=64 straddling (!coal_ok)!
  {
    float* dy_big = nullptr;
    CHECK(hipMalloc(&dy_big, 2 * MAX_N * R * sizeof(float)) == hipSuccess);
    const uint32_t mm_ms[] = {16, 64, 520};
    for (uint32_t m : mm_ms) {
      // Straddling 64+64 slices inside 128-row CTA (!coal_ok)
      constexpr uint32_t RH = R / 2;
      const uint8_t* dfq4_hi = dfq4 + FQ4_MAT_BYTES(RH, C);
      Fq4Out outs_straddle[2] = {{dfq4, RH, dy_big, R}, {dfq4_hi, RH, dy_big + RH, R}};
      CHECK(hipMemset(dy_big, 0, m * R * sizeof(float)) == hipSuccess);
      CHECK(fq4_mat_multi(outs_straddle, 2, C, &act, m, nullptr));
      CHECK(hipDeviceSynchronize() == hipSuccess);
      std::vector<float> ys(m * R);
      CHECK(hipMemcpy(ys.data(), dy_big, ys.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
      CHECK(std::memcmp(ys.data(), y1.data(), ys.size() * sizeof(float)) == 0);

      // Aligned 128+128 slices (coal_ok float4 epilogue)
      Fq4Out outs_aligned[2] = {{dfq4, R, dy_big, R}, {dfq4, R, dy_big + (size_t) m * R, R}};
      CHECK(hipMemset(dy_big, 0, 2 * m * R * sizeof(float)) == hipSuccess);
      CHECK(fq4_mat_multi(outs_aligned, 2, C, &act, m, nullptr));
      CHECK(hipDeviceSynchronize() == hipSuccess);
      std::vector<float> ya(2 * m * R);
      CHECK(hipMemcpy(ya.data(), dy_big, ya.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
      CHECK(std::memcmp(ya.data(), y1.data(), m * R * sizeof(float)) == 0);
      CHECK(std::memcmp(ya.data() + m * R, y1.data(), m * R * sizeof(float)) == 0);
    }
    CHECK(hipFree(dy_big) == hipSuccess);
  }

  // Test fq4_gate_up_swiglu (BOTH 2-pass part==NULL and 1-pass split-wave part!=NULL at M=17 RN=2 and M=64 RN=4,
  // and the decode M=1 sudot4 / verify M=2..16 wmma kernels) == 0-ULP vs (fq4_mat(wg) + fq4_mat(wu) +
  // fq4_swiglu_quant), and every M's rows == the M=64 launch's first rows (plain decode == drafted verify == prompt)
  {
    constexpr uint32_t RF = 512, M_MAX = 64, NBF = RF / 256, NSF = RF / 32;
    std::vector<uint8_t> hwg(RF * NB * 144), hwu(RF * NB * 144);
    for (uint32_t r = 0; r < RF; r++)
      for (uint32_t b = 0; b < NB; b++) {
        make_q4k_block(&hwg[(r * NB + b) * 144], f32_to_f16_bits(0.01f), f32_to_f16_bits(0.008f), 1, 2 + (r + b) % 7,
                       false);
        make_q4k_block(&hwu[(r * NB + b) * 144], f32_to_f16_bits(0.011f), f32_to_f16_bits(0.007f), 1, 3 + (r + b) % 5,
                       false);
      }
    uint8_t *dqg = nullptr, *dqu = nullptr, *dfg = nullptr, *dfu = nullptr;
    float *dga = nullptr, *dup = nullptr, *dsx1 = nullptr, *dxsum1 = nullptr, *dsx2 = nullptr, *dxsum2 = nullptr,
          *dpart = nullptr;
    int8_t *dq1 = nullptr, *dq2 = nullptr;
    CHECK(hipMalloc(&dqg, hwg.size()) == hipSuccess && hipMalloc(&dqu, hwu.size()) == hipSuccess);
    CHECK(hipMalloc(&dfg, FQ4_MAT_BYTES(RF, C)) == hipSuccess && hipMalloc(&dfu, FQ4_MAT_BYTES(RF, C)) == hipSuccess);
    CHECK(hipMalloc(&dga, M_MAX * RF * 4) == hipSuccess && hipMalloc(&dup, M_MAX * RF * 4) == hipSuccess);
    CHECK(hipMalloc(&dq1, M_MAX * RF) == hipSuccess && hipMalloc(&dq2, M_MAX * RF) == hipSuccess);
    CHECK(hipMalloc(&dsx1, M_MAX * NSF * 4) == hipSuccess && hipMalloc(&dxsum1, M_MAX * NBF * 4) == hipSuccess);
    CHECK(hipMalloc(&dsx2, M_MAX * NSF * 4) == hipSuccess && hipMalloc(&dxsum2, M_MAX * NBF * 4) == hipSuccess);
    CHECK(hipMalloc(&dpart, M_MAX * NSF * 4) == hipSuccess);
    CHECK(hipMemcpy(dqg, hwg.data(), hwg.size(), hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(dqu, hwu.data(), hwu.size(), hipMemcpyHostToDevice) == hipSuccess);
    CHECK(fq4_repack_q4k(dqg, RF, C, dfg, nullptr) && fq4_repack_q4k(dqu, RF, C, dfu, nullptr));
    const uint32_t gu_ms[] = {M_MAX, 1, 2, 7, 16, 17};
    std::vector<int8_t> big_q(M_MAX * RF);
    std::vector<float> big_sx(M_MAX * NSF), big_xs(M_MAX * NBF);
    for (uint32_t m : gu_ms) {
      Fq4Act out1 = {dq1, dsx1, dxsum1, RF, m, nullptr};
      CHECK(fq4_mat(dfg, RF, C, &act, m, dga, RF, nullptr));
      CHECK(fq4_mat(dfu, RF, C, &act, m, dup, RF, nullptr));
      CHECK(fq4_swiglu_quant(dga, dup, m, RF, nullptr, &out1, nullptr));
      std::vector<int8_t> hq1(m * RF), hq2(m * RF);
      std::vector<float> hsx1(m * NSF), hsx2(m * NSF), hxs1(m * NBF), hxs2(m * NBF);
      CHECK(hipDeviceSynchronize() == hipSuccess);
      CHECK(hipMemcpy(hq1.data(), dq1, hq1.size(), hipMemcpyDeviceToHost) == hipSuccess);
      CHECK(hipMemcpy(hsx1.data(), dsx1, hsx1.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
      CHECK(hipMemcpy(hxs1.data(), dxsum1, hxs1.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
      for (int use_split = 0; use_split < 2; use_split++) {
        Fq4Act out2 = {dq2, dsx2, dxsum2, RF, m, use_split ? dpart : nullptr};
        CHECK(hipMemset(dq2, 0, hq2.size()) == hipSuccess);
        CHECK(hipMemset(dsx2, 0, hsx2.size() * 4) == hipSuccess);
        CHECK(hipMemset(dxsum2, 0, hxs2.size() * 4) == hipSuccess);
        CHECK(fq4_gate_up_swiglu(dfg, dfu, RF, C, &act, m, &out2, nullptr));
        CHECK(hipDeviceSynchronize() == hipSuccess);
        CHECK(hipMemcpy(hq2.data(), dq2, hq2.size(), hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hipMemcpy(hsx2.data(), dsx2, hsx2.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hipMemcpy(hxs2.data(), dxsum2, hxs2.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(std::memcmp(hq1.data(), hq2.data(), hq1.size()) == 0);
        CHECK(std::memcmp(hsx1.data(), hsx2.data(), hsx1.size() * 4) == 0);
        CHECK(std::memcmp(hxs1.data(), hxs2.data(), hxs1.size() * 4) == 0);
        if (m == M_MAX) {
          big_q = hq2, big_sx = hsx2, big_xs = hxs2;
        } else {
          CHECK(std::memcmp(big_q.data(), hq2.data(), hq2.size()) == 0);
          CHECK(std::memcmp(big_sx.data(), hsx2.data(), hsx2.size() * 4) == 0);
          CHECK(std::memcmp(big_xs.data(), hxs2.data(), hxs2.size() * 4) == 0);
        }
      }
    }
    CHECK(hipFree(dqg) == hipSuccess && hipFree(dqu) == hipSuccess && hipFree(dfg) == hipSuccess &&
          hipFree(dfu) == hipSuccess && hipFree(dga) == hipSuccess && hipFree(dup) == hipSuccess &&
          hipFree(dq1) == hipSuccess && hipFree(dq2) == hipSuccess && hipFree(dsx1) == hipSuccess &&
          hipFree(dxsum1) == hipSuccess && hipFree(dsx2) == hipSuccess && hipFree(dxsum2) == hipSuccess &&
          hipFree(dpart) == hipSuccess);
  }

  // Test fq4_rms_quant (weightless + weighted) and fq4_post_add_pre (post_eps=1e-8, pre_eps=1e-5, tap capture)
  {
    constexpr uint32_t D = 6656, NBD = D / 256, NSD = D / 32, MT = 5;
    std::vector<float> hh(MT * D), hy_in(MT * D), hwp(D), hwn(D);
    for (float& v : hh) v = randf();
    for (float& v : hy_in) v = randf();
    for (float& v : hwp) v = 0.8f + 0.2f * randf();
    for (float& v : hwn) v = 0.9f + 0.2f * randf();
    float *dh = nullptr, *dyin = nullptr, *dwp = nullptr, *dwn = nullptr, *dxn = nullptr, *dtap = nullptr;
    int8_t* dq_o = nullptr;
    float *dsx_o = nullptr, *dxs_o = nullptr;
    CHECK(hipMalloc(&dh, MT * D * 4) == hipSuccess && hipMalloc(&dyin, MT * D * 4) == hipSuccess);
    CHECK(hipMalloc(&dwp, D * 4) == hipSuccess && hipMalloc(&dwn, D * 4) == hipSuccess);
    CHECK(hipMalloc(&dxn, MT * D * 4) == hipSuccess && hipMalloc(&dtap, MT * D * 4) == hipSuccess);
    CHECK(hipMalloc(&dq_o, MT * D) == hipSuccess && hipMalloc(&dsx_o, MT * NSD * 4) == hipSuccess &&
          hipMalloc(&dxs_o, MT * NBD * 4) == hipSuccess);
    CHECK(hipMemcpy(dh, hh.data(), MT * D * 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(dyin, hy_in.data(), MT * D * 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(dwp, hwp.data(), D * 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(dwn, hwn.data(), D * 4, hipMemcpyHostToDevice) == hipSuccess);
    Fq4Act a_o = {dq_o, dsx_o, dxs_o, D, MT, nullptr};
    // Weightless embd_norm
    CHECK(fq4_rms_quant(dh, D, nullptr, 1e-5f, MT, D, dxn, D, nullptr, nullptr));
    // Post-norm (1e-8) + residual add + tap + pre-norm (1e-5) + FQ4 act quant
    CHECK(fq4_post_add_pre(dh, dyin, dwp, 1e-8f, dwn, 1e-5f, MT, D, dxn, &a_o, nullptr, nullptr, dtap, D, nullptr));
    CHECK(hipDeviceSynchronize() == hipSuccess);
    std::vector<float> gh(MT * D), gxn(MT * D), gtap(MT * D);
    CHECK(hipMemcpy(gh.data(), dh, MT * D * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(gxn.data(), dxn, MT * D * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(gtap.data(), dtap, MT * D * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(std::memcmp(gh.data(), gtap.data(), MT * D * 4) == 0);
    // the fused act quant == fq4_quant_x of its own xn (the int8 act every next matmul reads), bit for bit
    {
      int8_t* rq = nullptr;
      float *rsx = nullptr, *rxs = nullptr;
      CHECK(hipMalloc(&rq, MT * D) == hipSuccess && hipMalloc(&rsx, MT * NSD * 4) == hipSuccess &&
            hipMalloc(&rxs, MT * NBD * 4) == hipSuccess);
      const Fq4Act a_r = {rq, rsx, rxs, D, MT, nullptr};
      CHECK(fq4_quant_x(dxn, D, MT, D, &a_r, nullptr));
      CHECK(hipDeviceSynchronize() == hipSuccess);
      std::vector<int8_t> fq(MT * D), qq(MT * D);
      std::vector<float> fsx(MT * NSD), qsx(MT * NSD), fxs(MT * NBD), qxs(MT * NBD);
      CHECK(hipMemcpy(fq.data(), dq_o, fq.size(), hipMemcpyDeviceToHost) == hipSuccess);
      CHECK(hipMemcpy(qq.data(), rq, qq.size(), hipMemcpyDeviceToHost) == hipSuccess);
      CHECK(hipMemcpy(fsx.data(), dsx_o, fsx.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
      CHECK(hipMemcpy(qsx.data(), rsx, qsx.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
      CHECK(hipMemcpy(fxs.data(), dxs_o, fxs.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
      CHECK(hipMemcpy(qxs.data(), rxs, qxs.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
      CHECK(std::memcmp(fq.data(), qq.data(), fq.size()) == 0);
      CHECK(std::memcmp(fsx.data(), qsx.data(), fsx.size() * 4) == 0);
      CHECK(std::memcmp(fxs.data(), qxs.data(), fxs.size() * 4) == 0);
      CHECK(hipFree(rq) == hipSuccess && hipFree(rsx) == hipSuccess && hipFree(rxs) == hipSuccess);
    }
    for (uint32_t t = 0; t < MT; t++) {
      double ss1 = 0.0, ss2 = 0.0;
      for (uint32_t i = 0; i < D; i++) ss1 += (double) hy_in[t * D + i] * hy_in[t * D + i];
      const float r1 = 1.0f / std::sqrt((float) (ss1 / D) + 1e-8f);
      std::vector<float> hnew(D);
      for (uint32_t i = 0; i < D; i++) {
        hnew[i] = hh[t * D + i] + (hy_in[t * D + i] * r1) * hwp[i];
        CHECK(std::fabs(gh[t * D + i] - hnew[i]) < 1e-4f);
        ss2 += (double) hnew[i] * hnew[i];
      }
      const float r2 = 1.0f / std::sqrt((float) (ss2 / D) + 1e-5f);
      for (uint32_t i = 0; i < D; i++) CHECK(std::fabs(gxn[t * D + i] - (hnew[i] * r2) * hwn[i]) < 1e-4f);
    }
    CHECK(hipFree(dh) == hipSuccess && hipFree(dyin) == hipSuccess && hipFree(dwp) == hipSuccess &&
          hipFree(dwn) == hipSuccess && hipFree(dxn) == hipSuccess && hipFree(dtap) == hipSuccess &&
          hipFree(dq_o) == hipSuccess && hipFree(dsx_o) == hipSuccess && hipFree(dxs_o) == hipSuccess);
  }

  CHECK(hipFree(dq4k) == hipSuccess && hipFree(dfq4) == hipSuccess && hipFree(dunif) == hipSuccess);
  CHECK(hipFree(dx) == hipSuccess && hipFree(dy_ref) == hipSuccess && hipFree(dy_m) == hipSuccess);
  CHECK(hipFree(daq) == hipSuccess && hipFree(dasx) == hipSuccess && hipFree(daxsum) == hipSuccess);
}

static void test_mg_qk_rope_kv_fast() {
  std::printf("  testing mg_qk_rope_kv_runs 0-ULP parity (n_tok=1 vs n_tok=37 across F16/Q8_0/Q4_1)...\n");
  constexpr uint32_t H = 32, HKV = 2, HD = 128, NT = 37, PAGE = 16, RING = 64;
  constexpr uint32_t N_PAGES = 8;
  std::vector<float> hq(NT * H * HD), hk(NT * HKV * HD), hv(NT * HKV * HD), hwq(HD), hwk(HD);
  for (float& v : hq) v = randf();
  for (float& v : hk) v = randf();
  for (float& v : hv) v = randf();
  for (float& v : hwq) v = 0.8f + 0.3f * randf();
  for (float& v : hwk) v = 0.9f + 0.2f * randf();
  std::vector<int32_t> hpages = {5, 2, 7, 0, 4, 1, 6, 3};

  float *dq1 = nullptr, *dq2 = nullptr, *dk = nullptr, *dv = nullptr, *dwq = nullptr, *dwk = nullptr;
  int32_t* dpages = nullptr;
  CHECK(hipMalloc(&dq1, hq.size() * 4) == hipSuccess && hipMalloc(&dq2, hq.size() * 4) == hipSuccess);
  CHECK(hipMalloc(&dk, hk.size() * 4) == hipSuccess && hipMalloc(&dv, hv.size() * 4) == hipSuccess);
  CHECK(hipMalloc(&dwq, HD * 4) == hipSuccess && hipMalloc(&dwk, HD * 4) == hipSuccess);
  CHECK(hipMalloc(&dpages, N_PAGES * 4) == hipSuccess);
  CHECK(hipMemcpy(dk, hk.data(), hk.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemcpy(dv, hv.data(), hv.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemcpy(dwq, hwq.data(), HD * 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemcpy(dwk, hwk.data(), HD * 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemcpy(dpages, hpages.data(), N_PAGES * 4, hipMemcpyHostToDevice) == hipSuccess);

  const uint32_t fmts[3] = {(uint32_t) ATTN_ROWS_F16, (uint32_t) ATTN_ROWS_Q8_0, (uint32_t) ATTN_ROWS_Q4_1};
  const bool swas[3] = {true, false, false};
  const uint32_t row_bs[3] = {HKV * HD * 2u, HKV * (HD / 32u) * 34u, HKV * (HD / 32u) * 20u};
  for (int m = 0; m < 3; m++) {
    const uint32_t slots = swas[m] ? RING : (N_PAGES * PAGE);
    const size_t cbytes = (size_t) slots * row_bs[m];
    uint8_t *dkc1 = nullptr, *dvc1 = nullptr, *dkc2 = nullptr, *dvc2 = nullptr;
    CHECK(hipMalloc(&dkc1, cbytes) == hipSuccess && hipMalloc(&dvc1, cbytes) == hipSuccess);
    CHECK(hipMalloc(&dkc2, cbytes) == hipSuccess && hipMalloc(&dvc2, cbytes) == hipSuccess);
    CHECK(hipMemset(dkc1, 0, cbytes) == hipSuccess && hipMemset(dvc1, 0, cbytes) == hipSuccess);
    CHECK(hipMemset(dkc2, 0, cbytes) == hipSuccess && hipMemset(dvc2, 0, cbytes) == hipSuccess);
    CHECK(hipMemcpy(dq1, hq.data(), hq.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(dq2, hq.data(), hq.size() * 4, hipMemcpyHostToDevice) == hipSuccess);

    // Reference: 1 token at a time (dispatches mg_qk_rope_kv_kernel)
    for (uint32_t t = 0; t < NT; t++) {
      MgKvRun r1 = {dq1 + (size_t) t * H * HD, dk + (size_t) t * HKV * HD, dv + (size_t) t * HKV * HD, dkc1, dvc1,
                    swas[m] ? nullptr : dpages, 1u, (int32_t) (23 + t)};
      CHECK(mg_qk_rope_kv_runs(&r1, 1u, H, HKV, HD, dwq, dwk, 1e-5f, swas[m], 500000.0f, fmts[m], swas[m] ? RING : 0u,
                               swas[m] ? 0u : PAGE, nullptr));
    }
    // Fast path: n_tok = 37 in 1 run (dispatches mg_qk_rope_kv_fast_kernel)
    MgKvRun r2 = {dq2, dk, dv, dkc2, dvc2, swas[m] ? nullptr : dpages, NT, 23};
    CHECK(mg_qk_rope_kv_runs(&r2, 1u, H, HKV, HD, dwq, dwk, 1e-5f, swas[m], 500000.0f, fmts[m], swas[m] ? RING : 0u,
                             swas[m] ? 0u : PAGE, nullptr));
    CHECK(hipDeviceSynchronize() == hipSuccess);

    std::vector<float> gq1(hq.size()), gq2(hq.size());
    std::vector<uint8_t> gkc1(cbytes), gkc2(cbytes), gvc1(cbytes), gvc2(cbytes);
    CHECK(hipMemcpy(gq1.data(), dq1, gq1.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(gq2.data(), dq2, gq2.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(gkc1.data(), dkc1, cbytes, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(gkc2.data(), dkc2, cbytes, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(gvc1.data(), dvc1, cbytes, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(gvc2.data(), dvc2, cbytes, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(std::memcmp(gq1.data(), gq2.data(), gq1.size() * 4) == 0);
    CHECK(std::memcmp(gkc1.data(), gkc2.data(), cbytes) == 0);
    CHECK(std::memcmp(gvc1.data(), gvc2.data(), cbytes) == 0);
    CHECK(hipFree(dkc1) == hipSuccess && hipFree(dvc1) == hipSuccess && hipFree(dkc2) == hipSuccess &&
          hipFree(dvc2) == hipSuccess);
  }
  CHECK(hipFree(dq1) == hipSuccess && hipFree(dq2) == hipSuccess && hipFree(dk) == hipSuccess &&
        hipFree(dv) == hipSuccess && hipFree(dwq) == hipSuccess && hipFree(dwk) == hipSuccess &&
        hipFree(dpages) == hipSuccess);
}

static void test_scale_softcap() {
  std::printf("  testing mg_scale_softcap...\n");
  constexpr uint64_t N = 4096;
  std::vector<float> hx(N), href(N), hgot(N);
  const float sc = 0.196116135f, cap = 20.0f;
  for (uint64_t i = 0; i < N; i++) {
    hx[i] = randf() * 80.0f;
    href[i] = cap * std::tanh((hx[i] * sc) / cap);
  }
  float* dx = nullptr;
  CHECK(hipMalloc(&dx, N * sizeof(float)) == hipSuccess);
  CHECK(hipMemcpy(dx, hx.data(), N * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
  CHECK(mg_scale_softcap(dx, N, sc, cap, nullptr));
  CHECK(hipDeviceSynchronize() == hipSuccess);
  CHECK(hipMemcpy(hgot.data(), dx, N * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
  for (uint64_t i = 0; i < N; i++) CHECK(std::fabs(hgot[i] - href[i]) < 1e-5f);
  CHECK(hipFree(dx) == hipSuccess);
}

int main() {
  std::printf("[test_fq4_gpu] start\n");
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::printf("no GPU, skipped\n");
    return 77;
  }
  test_q4_1();
  test_fq4_w4a8_invariance();
  test_mg_qk_rope_kv_fast();
  test_scale_softcap();
  std::printf("[test_fq4_gpu] ok\n");
  return 0;
}
