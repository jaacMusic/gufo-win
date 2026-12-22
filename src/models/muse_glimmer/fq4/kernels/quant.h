// the weights' types, decoded on the GPU: 8 values at a time, chunk k of a
// block (values 8k .. 8k + 7), each value the bits gguf-py's dequantize gives
// (the oracle's weights; tests/gpu/test_quant_gpu.hip). most products here are
// exact in F32 (an f16 scale's 11 bits times small integers: Q5_K's d * sc * q
// is 22 bits), so their order cannot change a bit; Q6_K's (25 bits) and the
// last subtract are rounded once each, as numpy rounds them. the products are
// __fmul_rn / __fsub_rn all the same, so no contraction into an FMA changes
// that when a decoder changes.
#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

#include "osmos/model/qtype.h"
#include "port.h"
#include "quant_grids.h"
#include "round.h"

namespace quant {

// the table's ids (osmos/model/qtype.h)
enum Type : uint32_t {
  kF32 = QTYPE_F32,
  kQ8_0 = QTYPE_Q8_0,
  kQ5_K = QTYPE_Q5_K,
  kQ6_K = QTYPE_Q6_K,
  kIQ2_XXS = QTYPE_IQ2_XXS,
  kIQ2_XS = QTYPE_IQ2_XS,
  kIQ1_S = QTYPE_IQ1_S,
  kIQ4_NL = QTYPE_IQ4_NL,
  kIQ2_S = QTYPE_IQ2_S,
  kIQ1_M = QTYPE_IQ1_M,
  kBF16 = QTYPE_BF16,
  kMXFP4 = QTYPE_MXFP4,
  kMXFP8 = QTYPE_MXFP8,
  kFP8_128 = QTYPE_FP8_128,
  kIQ3_XXS = QTYPE_IQ3_XXS,
  kIQ3_S = QTYPE_IQ3_S,
  kIQ4_XS = QTYPE_IQ4_XS,
  kQ4_0 = QTYPE_Q4_0,
  kQ4_1 = QTYPE_Q4_1,
  kQ2_0 = QTYPE_Q2_0,
  kQ2_K = QTYPE_Q2_K,
  kQ4_K = QTYPE_Q4_K,
  kQ3_K = QTYPE_Q3_K,
  kQ5_1 = QTYPE_Q5_1,
  kNVFP4 = QTYPE_NVFP4,
  kF8_E4M3 = QTYPE_F8_E4M3,
  kQ5_KR = 0x100 | kQ5_K,  // Q5_K repacked a 16-row tile at a time (below; not
                           // a GGUF's: the forward's, at load)
  kBF16R = 0x100 | kBF16,  // BF16 row-rotated (row r left by (r & 15) * 128
                           // vals): mm's, breaks 4/8/16 KB channel camping
};

constexpr int kChunk = 8;
constexpr int kQK = 256;    // a K-quant's or an IQ type's values a block
constexpr int kQ128 = 128;  // FP8_128's values a block
constexpr int kQ32 = 32;    // Q8_0's, IQ4_NL's and Q4_0's
constexpr int kQ64 = 64;    // Q2_0's and NVFP4's
constexpr float kIq1Delta = 0.125f;
constexpr int8_t kIq4nlLut[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                  1,    13,   25,  38,  53,  69,  89,  113};
constexpr int8_t kMxfp4Lut[16] = {0, 1,  2,  3,  4,  6,  8,  12,
                                  0, -1, -2, -3, -4, -6, -8, -12};

template<Type T>
struct Block;
#define QUANT_BLOCK(name)                                \
  template<>                                             \
  struct Block<k##name> {                                \
    static constexpr int values = QTYPE_##name##_VALUES, \
                         bytes = QTYPE_##name##_BYTES;   \
  };
QUANT_BLOCK(Q8_0)
QUANT_BLOCK(Q5_K)
QUANT_BLOCK(Q6_K)
QUANT_BLOCK(IQ2_XXS)
QUANT_BLOCK(IQ2_XS)
QUANT_BLOCK(IQ4_NL)
QUANT_BLOCK(IQ1_M)
QUANT_BLOCK(MXFP4)
QUANT_BLOCK(MXFP8)
QUANT_BLOCK(FP8_128)
QUANT_BLOCK(IQ1_S)
QUANT_BLOCK(IQ2_S)
QUANT_BLOCK(IQ3_XXS)
QUANT_BLOCK(IQ4_XS)
QUANT_BLOCK(Q4_0)
QUANT_BLOCK(Q4_1)
QUANT_BLOCK(Q2_0)
QUANT_BLOCK(Q2_K)
QUANT_BLOCK(Q3_K)
QUANT_BLOCK(Q4_K)
QUANT_BLOCK(Q5_1)
QUANT_BLOCK(NVFP4)
QUANT_BLOCK(IQ3_S)
#undef QUANT_BLOCK
template<>
struct Block<kQ5_KR> {
  static constexpr int values = kQK, bytes = 180;
};  // a row's share of a tile's
// no block: a chunk of the table's one-value "blocks"
template<>
struct Block<kF32> {
  static constexpr int values = kChunk, bytes = QTYPE_F32_BYTES * kChunk;
};
template<>
struct Block<kBF16> {
  static constexpr int values = kChunk, bytes = QTYPE_BF16_BYTES * kChunk;
};
template<>
struct Block<kBF16R> {
  static constexpr int values = kChunk, bytes = QTYPE_BF16_BYTES * kChunk;
};
template<>
struct Block<kF8_E4M3> {
  static constexpr int values = kChunk, bytes = QTYPE_F8_E4M3_BYTES * kChunk;
};
static_assert(QTYPE_F32_VALUES == 1 && QTYPE_BF16_VALUES == 1 &&
                  QTYPE_F8_E4M3_VALUES == 1,
              "F32, BF16 and F8_E4M3 decode a value at a time");
static_assert(
    Block<kQ8_0>::values == kQ32 && Block<kIQ4_NL>::values == kQ32 &&
        Block<kMXFP4>::values == kQ32 && Block<kMXFP8>::values == kQ32 &&
        Block<kFP8_128>::values == kQ128 && Block<kQ5_K>::values == kQK &&
        Block<kQ6_K>::values == kQK && Block<kIQ1_M>::values == kQK &&
        Block<kIQ2_XXS>::values == kQK && Block<kIQ2_XS>::values == kQK &&
        Block<kIQ1_S>::values == kQK && Block<kIQ2_S>::values == kQK &&
        Block<kIQ3_XXS>::values == kQK && Block<kIQ3_S>::values == kQK &&
        Block<kIQ4_XS>::values == kQK && Block<kQ4_0>::values == kQ32 &&
        Block<kQ4_1>::values == kQ32 && Block<kQ2_0>::values == kQ64 &&
        Block<kQ2_K>::values == kQK && Block<kQ3_K>::values == kQK &&
        Block<kQ4_K>::values == kQK && Block<kQ5_1>::values == kQ32 &&
        Block<kNVFP4>::values == kQ64,
    "the decoders' block lengths");

// every block's size is even (34, 18, 66, 74, 210 ... bytes; MXFP4's and
// MXFP8's odd: unaligned-safe memcpy) and every row starts even: 16-bit loads,
// never wider on direct derefs
__device__ inline uint32_t ld16(const uint8_t* p) {
  return *(const uint16_t*)p;
}
__device__ inline uint32_t ld32(const uint8_t* p) {
  return ld16(p) | ld16(p + 2) << 16;
}
__device__ inline uint32_t ld32_u(const uint8_t* p) {
  uint32_t v;
  __builtin_memcpy(&v, p, sizeof v);
  return v;
}
__device__ inline uint64_t ld64_u(const uint8_t* p) {
  uint64_t v;
  __builtin_memcpy(&v, p, sizeof v);
  return v;
}
// E8M0 power-of-two scales as exact F32 bits for all e in 0..255 (0-ULP
// identical to ldexpf(1.0f, e - 128 / 127))
__device__ inline float e8m0_m128(uint32_t e) {
  return __uint_as_float(e >= 2u ? ((e - 1u) << 23) : (1u << (21u + e)));
}
__device__ inline float e8m0_m127(uint32_t e) {
  return __uint_as_float(e ? (e << 23) : (1u << 22));
}
__device__ inline float f16(uint32_t bits) {
  return __half2float(__ushort_as_half((unsigned short)bits));
}
__device__ inline float mul(float a, float b) {
  return __fmul_rn(a, b);
}

template<Type T>
__device__ void decode(const uint8_t* b, int k, float* v);

// d * x (wide 64-bit load of the 8 int8 codes: 0-ULP identical to byte loads)
template<>
__device__ inline void decode<kQ8_0>(const uint8_t* b, int k, float* v) {
  const float d = f16(ld16(b));
  uint64_t q;
  __builtin_memcpy(&q, b + 2 + k * kChunk, sizeof q);
  const int8_t* qs = (const int8_t*)&q;
  for (int j = 0; j < kChunk; j++)
    v[j] = mul((float)qs[j], d);
}

// (d * sc) * q - (dmin * m); 8 groups of 32, q 4 low bits from qs and a fifth
// from qh. a block is 176 bytes and every one 16-aligned (a tensor's data
// 32-aligned, its rows whole blocks): wide loads
template<>
__device__ inline void decode<kQ5_K>(const uint8_t* b, int k, float* v) {
  const int g = k / 4, l0 = (k % 4) * kChunk;
  const uint32_t dd = *(const uint32_t*)b;
  const uint32_t s0 = *(const uint32_t*)(b + 4), s1 = *(const uint32_t*)(b + 8),
                 s2 = *(const uint32_t*)(b + 12);
  auto byte = [&](int i) {
    return (int)(((i < 4 ? s0 : i < 8 ? s1 : s2) >> (8 * (i % 4))) & 0xFF);
  };
  const int s = g < 4 ? byte(g) & 0x3F
                      : (byte(g + 4) & 0x0F) | ((byte(g - 4) >> 2) & 0x30);
  const int m =
      g < 4 ? byte(g + 4) & 0x3F : (byte(g + 4) >> 4) | ((byte(g) >> 2) & 0x30);
  const float d = mul(f16(dd & 0xFFFF), (float)s),
              dm = mul(f16(dd >> 16), (float)m);
  const uint64_t qh = *(const uint64_t*)(b + 16 + l0);
  const uint64_t qs = *(const uint64_t*)(b + 48 + (g / 2) * 32 + l0);
  for (int j = 0; j < kChunk; j++) {
    const int q = (int)((qs >> (8 * j + 4 * (g % 2))) & 0x0F) |
                  (int)(((qh >> (8 * j + g)) & 1) << 4);
    v[j] = __fsub_rn(mul(d, (float)q), dm);
  }
}

// (d * sc) * q - (dmin * m); Q5_K's scales and layout without the fifth bit: 8
// groups of 32, q the low (even group) or high (odd) nibbles of qs's 32 bytes a
// pair of groups. 144 bytes a block, every one 16-aligned: wide loads
template<>
__device__ inline void decode<kQ4_K>(const uint8_t* b, int k, float* v) {
  const int g = k / 4, l0 = (k % 4) * kChunk;
  const uint32_t dd = *(const uint32_t*)b;
  const uint32_t s0 = *(const uint32_t*)(b + 4), s1 = *(const uint32_t*)(b + 8),
                 s2 = *(const uint32_t*)(b + 12);
  auto byte = [&](int i) {
    return (int)(((i < 4 ? s0 : i < 8 ? s1 : s2) >> (8 * (i % 4))) & 0xFF);
  };
  const int s = g < 4 ? byte(g) & 0x3F
                      : (byte(g + 4) & 0x0F) | ((byte(g - 4) >> 2) & 0x30);
  const int m =
      g < 4 ? byte(g + 4) & 0x3F : (byte(g + 4) >> 4) | ((byte(g) >> 2) & 0x30);
  const float d = mul(f16(dd & 0xFFFF), (float)s),
              dm = mul(f16(dd >> 16), (float)m);
  const uint64_t qs = *(const uint64_t*)(b + 16 + (g / 2) * 32 + l0);
  for (int j = 0; j < kChunk; j++)
    v[j] = __fsub_rn(mul(d, (float)((qs >> (8 * j + 4 * (g % 2))) & 0x0F)), dm);
}

// d * q + m; 32 values, q the low (values 0 .. 15) or high (16 .. 31) nibbles
// of qs's 16 bytes and a fifth bit, value i's bit i of qh. 24 bytes a block,
// every one 8-aligned
template<>
__device__ inline void decode<kQ5_1>(const uint8_t* b, int k, float* v) {
  const float d = f16(ld16(b)), m = f16(ld16(b + 2));
  const uint32_t qh = ld32(b + 4) >> (k * kChunk);
  const uint64_t qs = *(const uint64_t*)(b + 8 + (k % 2) * kChunk);
  for (int j = 0; j < kChunk; j++) {
    const int q = (int)((qs >> (8 * j + 4 * (k / 2))) & 0x0F) |
                  (int)(((qh >> j) & 1) << 4);
    v[j] = __fadd_rn(mul(d, (float)q), m);
  }
}

// Q5_K repacked (kQ5_KR): rows in tiles of 16 (the matmul's), a tile's block of
// 256 columns kQ5rTile bytes - the 16 rows' d and dmin (kQ5rHead: 4 B a row),
// then a segment a sub-block g of 32 columns (kQ5rSeg): the 32 slots of 16
// values (slot half * 16 + r: row r's chunks 4g + half and 4g + 2 + half - a
// lane's two chunks of mm's one-token step) as 8 B of low nibbles (value i at
// nibble i) at slot * 8, their fifth bits (bit i) as 2 B at 256 + slot * 2,
// then each row's 6-bit (s, m) as 2 B at 320 + r * 2. 16 x 180 bytes a tile's
// block (+2.3%): a wave's loads of a step side by side, the scales unpacked
// once. the same (d * sc) * q - dmin * m: decode<kQ5_K>'s bits
constexpr int kQ5rRows = 16, kQ5rHead = kQ5rRows * 4, kQ5rSeg = 352,
              kQ5rTile = kQ5rRows * 180;
constexpr int kQ5rQh = 256, kQ5rSm = 320;
static_assert(kQ5rHead + 8 * kQ5rSeg == kQ5rTile,
              "a tile's block: its head and 8 segments");

// where a row's chunk c is - a block's bytes and the chunk in it (decode<T>'s b
// and k), in two halves: the row's base (a matvec keeps one a row) and its
// chunk's place from it. Q5_KR's base its tile's, the chunk its block's in it
// at (row % 16) * 32 + c's chunk in the block; any other type's the row's start
// and its block's
template<Type T>
__device__ inline const uint8_t* row_base(const uint8_t* w, uint32_t row,
                                          uint32_t cols) {
  using B = Block<T>;
  const uint64_t nb = cols / B::values;
  if constexpr (T == kQ5_KR)
    return w + (uint64_t)(row / kQ5rRows) * nb * kQ5rTile;
  else
    return w + (uint64_t)row * nb * B::bytes;
}

template<Type T>
__device__ inline const uint8_t* chunk_at(const uint8_t* base, uint32_t row,
                                          uint32_t c, int* k) {
  using B = Block<T>;
  constexpr int per = B::values / kChunk;
  if constexpr (T == kQ5_KR) {
    *k = (int)(row % kQ5rRows) * per + (int)(c % per);
    return base + (uint64_t)(c / per) * kQ5rTile;
  } else {
    (void)row;
    *k = (int)(c % per);
    return base + (uint64_t)(c / per) * B::bytes;
  }
}

template<Type T>
__device__ inline const uint8_t* at(const uint8_t* w, uint32_t row,
                                    uint32_t cols, uint32_t c, int* k) {
  if constexpr (T == kBF16R) {
    *k = 0;
    const uint32_t cpr = cols / kChunk;
    const uint32_t c_rot = (c + ((row & 15u) << 4)) & (cpr - 1u);
    return w + ((uint64_t)row * cpr + c_rot) * Block<kBF16R>::bytes;
  }
  return chunk_at<T>(row_base<T>(w, row, cols), row, c, k);
}

template<>
__device__ inline void decode<kQ5_KR>(const uint8_t* b, int k, float* v) {
  const int r = k / 32, c = k % 32, g = c / 4, half = c % 2, gg = (c % 4) / 2,
            slot = half * kQ5rRows + r;
  const uint8_t* seg = b + kQ5rHead + g * kQ5rSeg;
  const uint32_t dd = *(const uint32_t*)(b + r * 4);
  const uint32_t qs =
      (uint32_t)(*(const uint64_t*)(seg + slot * 8) >> (32 * gg));
  const uint32_t qh = ld16(seg + kQ5rQh + slot * 2) >> (8 * gg),
                 sm = ld16(seg + kQ5rSm + r * 2);
  const float d = mul(f16(dd & 0xFFFF), (float)(sm & 0xFF)),
              dm = mul(f16(dd >> 16), (float)(sm >> 8));
  for (int j = 0; j < kChunk; j++) {
    const int q = (int)((qs >> (4 * j)) & 0x0F) | (int)(((qh >> j) & 1) << 4);
    v[j] = __fsub_rn(mul(d, (float)q), dm);
  }
}

// (d * sc) * (q - 32); 16 scales of 16, q 4 bits from ql and 2 from qh
template<>
__device__ inline void decode<kQ6_K>(const uint8_t* b, int k, float* v) {
  const uint8_t* ql = b;
  const uint8_t* qh = b + 128;
  const int8_t* sc = (const int8_t*)(b + 192);
  const float d0 = f16(ld16(b + 208));
  const int g = k / 4, h = g / 4, r = g % 4, l0 = (k % 4) * kChunk;
  const float d = mul(d0, (float)sc[(g * 32 + l0) / 16]);
  for (int j = 0; j < kChunk; j++) {
    const int l = l0 + j;
    const int lo = (ql[h * 64 + (r % 2) * 32 + l] >> (4 * (r / 2))) & 0x0F;
    const int hi = (qh[h * 32 + l] >> (2 * r)) & 0x03;
    v[j] = mul(d, (float)((lo | hi << 4) - 32));
  }
}

// (d * (0.5 + s) * 0.25) * grid * sign; 8 groups of 32, each two words: 4 grid
// bytes, then 4 7-bit signs and s
template<>
__device__ inline void decode<kIQ2_XXS>(const uint8_t* b, int k, float* v) {
  const uint8_t* q = b + 2 + (k / 4) * 8;
  const uint32_t aux = ld32(q + 4);
  const float db = mul(mul(f16(ld16(b)), 0.5f + (float)(aux >> 28)), 0.25f);
  const uint64_t grid = kIq2xxsGrid[q[k % 4]];
  const uint8_t signs = kKsigns[(aux >> (7 * (k % 4))) & 0x7F];
  for (int j = 0; j < kChunk; j++) {
    const float x = mul(db, (float)(uint8_t)(grid >> (8 * j)));
    v[j] = (signs >> j) & 1 ? -x : x;
  }
}

// as IQ2_XXS, a 16-bit word a chunk: 9 grid bits, 7 sign bits; a 4-bit scale
// every two chunks
template<>
__device__ inline void decode<kIQ2_XS>(const uint8_t* b, int k, float* v) {
  const uint32_t q = ld16(b + 2 + 2 * k);
  const int s = (b[66 + k / 4] >> (4 * ((k / 2) % 2))) & 0x0F;
  const float db = mul(mul(f16(ld16(b)), 0.5f + (float)s), 0.25f);
  const uint64_t grid = kIq2xsGrid[q & 511];
  const uint8_t signs = kKsigns[q >> 9];
  for (int j = 0; j < kChunk; j++) {
    const float x = mul(db, (float)(uint8_t)(grid >> (8 * j)));
    v[j] = (signs >> j) & 1 ? -x : x;
  }
}

// d * kvalues[q]; values 0-15 the low nibbles, 16-31 the high
template<>
__device__ inline void decode<kIQ4_NL>(const uint8_t* b, int k, float* v) {
  const float d = f16(ld16(b));
  const uint8_t* qs = b + 2 + (k % 2) * kChunk;
  for (int j = 0; j < kChunk; j++)
    v[j] = mul(d, (float)kIq4nlValues[(qs[j] >> (4 * (k / 2))) & 0x0F]);
}

// (d * (0.5 + s) * 0.5) * grid * sign; 8 groups of 32: 8 grid bytes (4 values
// each), and after the 64 a word a group - 4 7-bit signs, then s
template<>
__device__ inline void decode<kIQ3_XXS>(const uint8_t* b, int k, float* v) {
  const uint8_t* q = b + 2 + (k / 4) * 8 + (k % 4) * 2;
  const uint32_t aux = ld32(b + 2 + 64 + (k / 4) * 4);
  const float db = mul(mul(f16(ld16(b)), 0.5f + (float)(aux >> 28)), 0.5f);
  const uint8_t signs = kKsigns[(aux >> (7 * (k % 4))) & 0x7F];
  for (int j = 0; j < kChunk; j++) {
    const float x =
        mul(db, (float)(uint8_t)(kIq3xxsGrid[q[j / 4]] >> (8 * (j % 4))));
    v[j] = (signs >> j) & 1 ? -x : x;
  }
}

// IQ3_S: (d * (2s + 1)) * grid * sign, every product exact in F32 (an f16's 11
// bits, an odd 1 .. 31, a grid value 1 .. 15: 20 bits). 8 groups of 32: d, qs
// (64 low index bytes, two a chunk), qh (a byte a group: chunk c's two ninth
// bits at 2c, 2c + 1), signs (a byte a chunk), scales (a nibble a group)
constexpr int kIq3sQs = 2, kIq3sQh = 66, kIq3sSigns = 74, kIq3sScales = 106;
__device__ inline uint64_t iq3s_grid(const uint8_t* b, int k) {
  const uint32_t qh = b[kIq3sQh + k / 4] >> (2 * (k % 4));
  const uint32_t w = ld16(b + kIq3sQs + 2 * k);
  return (uint64_t)kIq3sGrid[(w & 0xFFu) | (qh & 1u) << 8] |
         (uint64_t)kIq3sGrid[(w >> 8) | (qh & 2u) << 7] << 32;
}
__device__ inline int iq3s_s21(const uint8_t* b, int g) {
  return 2 * ((b[kIq3sScales + g / 2] >> (4 * (g % 2))) & 0x0F) + 1;
}
template<>
__device__ inline void decode<kIQ3_S>(const uint8_t* b, int k, float* v) {
  const float db = mul(f16(ld16(b)), (float)iq3s_s21(b, k / 4));
  const uint64_t grid = iq3s_grid(b, k);
  const uint8_t signs = b[kIq3sSigns + k];
  for (int j = 0; j < kChunk; j++) {
    const float x = mul(db, (float)(uint8_t)(grid >> (8 * j)));
    v[j] = (signs >> j) & 1 ? -x : x;
  }
}

// (d * (ls - 32)) * IQ4_NL's value; 8 groups of 32, each a 6-bit ls (its low 4
// bits a nibble of bytes 4 .. 7, its high 2 of the 16-bit word at 2), its
// values IQ4_NL's layout in 16 bytes
template<>
__device__ inline void decode<kIQ4_XS>(const uint8_t* b, int k, float* v) {
  const int g = k / 4, j0 = (k % 4) * kChunk;
  const int ls = ((b[4 + g / 2] >> (4 * (g % 2))) & 0x0F) |
                 ((ld16(b + 2) >> (2 * g)) & 0x03) << 4;
  const float dl = mul(f16(ld16(b)), (float)(ls - 32));
  const uint8_t* qs = b + 8 + 16 * g + j0 % 16;
  for (int j = 0; j < kChunk; j++)
    v[j] = mul(dl, (float)kIq4nlValues[(qs[j] >> (4 * (j0 / 16))) & 0x0F]);
}

// d * (code - 8): IQ4_NL's layout (values 0-15 the low nibbles, 16-31 the
// high), the code itself for its table - an f16 times a 4-bit integer, exact in
// F32 (ggml's dequantize_row_q4_0); wide 64-bit load, 0-ULP identical to byte
// loads
template<>
__device__ inline void decode<kQ4_0>(const uint8_t* b, int k, float* v) {
  const float d = f16(ld16(b));
  const uint64_t q = ld64_u(b + 2 + (k % 2) * kChunk);
  const uint32_t sh = 4 * (k / 2);
  const uint32_t w0 = ((uint32_t)q >> sh) & 0x0F0F0F0Fu;
  const uint32_t w1 = ((uint32_t)(q >> 32) >> sh) & 0x0F0F0F0Fu;
#pragma unroll
  for (int j = 0; j < 4; j++)
    v[j] = mul(d, (float)((int)((w0 >> (8 * j)) & 0x0Fu) - 8));
#pragma unroll
  for (int j = 0; j < 4; j++)
    v[4 + j] = mul(d, (float)((int)((w1 >> (8 * j)) & 0x0Fu) - 8));
}

// d * q + m: 32 values, f16 d, f16 m, 16 bytes of 4-bit codes (values 0-15 low
// nibbles, 16-31 high), 20 bytes/block
template<>
__device__ inline void decode<kQ4_1>(const uint8_t* b, int k, float* v) {
  const float d = f16(ld16(b)), m = f16(ld16(b + 2));
  const uint64_t q = ld64_u(b + 4 + (k % 2) * kChunk);
  const uint32_t sh = 4 * (k / 2);
  const uint32_t w0 = ((uint32_t)q >> sh) & 0x0F0F0F0Fu;
  const uint32_t w1 = ((uint32_t)(q >> 32) >> sh) & 0x0F0F0F0Fu;
#pragma unroll
  for (int j = 0; j < 4; j++)
    v[j] = __fadd_rn(mul(d, (float)((w0 >> (8 * j)) & 0x0Fu)), m);
#pragma unroll
  for (int j = 0; j < 4; j++)
    v[4 + j] = __fadd_rn(mul(d, (float)((w1 >> (8 * j)) & 0x0Fu)), m);
}

// d * (code - 1): 64 values, an f16 then 2-bit codes, value i bits 2 (i % 4) of
// byte i / 4
template<>
__device__ inline void decode<kQ2_0>(const uint8_t* b, int k, float* v) {
  const float d = f16(ld16(b));
  const uint8_t* qs = b + 2 + 2 * k;
  for (int j = 0; j < kChunk; j++)
    v[j] = mul(d, (float)(((qs[j / 4] >> (2 * (j % 4))) & 0x03) - 1));
}

// (d * sc) * q - (dmin * m); 16 groups of 16, each a byte of scales (sc its low
// nibble, m its high), q 2 bits: value i's of byte qs[32 (i / 128) + i % 32] at
// shift 2 ((i % 128) / 32). bytes: scales (16), qs (64), d, dmin. the products
// exact in F32 (an f16 times 4 bits, times 2): the subtract alone rounds, as
// numpy's
template<>
__device__ inline void decode<kQ2_K>(const uint8_t* b, int k, float* v) {
  const int g = k / 2, l0 = (k % 4) * kChunk, shift = 2 * ((k % 16) / 4);
  const uint8_t* qs = b + 16 + 32 * (k / 16) + l0;
  const float dl = mul(f16(ld16(b + 80)), (float)(b[g] & 0x0F));
  const float ml = mul(f16(ld16(b + 82)), (float)(b[g] >> 4));
  for (int j = 0; j < kChunk; j++)
    v[j] = __fsub_rn(mul(dl, (float)((qs[j] >> shift) & 0x03)), ml);
}

// ggml's dequantize_row_q3_K: 16 groups of 16, value i = d * (sc - 32) * (q -
// (hm ? 0 : 4)) - q 2 bits of byte qs[32 (i / 128) + i % 32] at shift 2 ((i %
// 128) / 32), its high bit hmask[i % 32]'s bit 4 (i / 128) + (i % 128) / 32 set
// (else 4 off); sc the group's 6 bits (low 4 a nibble of scales[0..7], high 2
// of scales[8..11]). bytes: hmask (32), qs (64), scales (12), d. every product
// exact in F32 (an f16 times 6 bits times 3): the order changes no bit
template<>
__device__ inline void decode<kQ3_K>(const uint8_t* b, int k, float* v) {
  const int i0 = k * kChunk, n = i0 / 128, r = i0 % 128, j = r / 32,
            sub = (r % 32) / 16, l0 = r % 16;
  const int g = 8 * n + 2 * j + sub, grp = g / 4, w = g % 4;
  const uint8_t* sc = b + 96;
  const int low = (grp & 1 ? sc[4 + w] : sc[w]) >> (grp & 2 ? 4 : 0) & 0x0F;
  const int sc6 = low | ((sc[8 + w] >> (2 * grp)) & 0x03) << 4;
  const float dl = mul(f16(ld16(b + 108)), (float)(sc6 - 32));
  const uint8_t* qs = b + 32 + 32 * n + 16 * sub + l0;
  const uint8_t* hm = b + 16 * sub + l0;
  const int bit = 4 * n + j;
  for (int jj = 0; jj < kChunk; jj++)
    v[jj] = mul(dl, (float)(((qs[jj] >> (2 * j)) & 0x03) -
                            ((hm[jj] >> bit) & 1 ? 0 : 4)));
}

// DSpark's experts: an E8M0 scale e (2^(e - 128), exact at every e: the low
// ones subnormal), then E2M1 codes as IQ4_NL lays them out (value j < 16 byte
// j's low nibble, 16 + j its high), worth E2M1 doubled {0, 1, 2, 3, 4, 6, 8,
// 12} and their negatives
template<>
__device__ inline void decode<kMXFP4>(const uint8_t* b, int k, float* v) {
  const float d = e8m0_m128(b[0]);
  const uint8_t* qs = b + 1 + (k % 2) * kChunk;
  for (int j = 0; j < kChunk; j++)
    v[j] = mul(d, (float)kMxfp4Values[(qs[j] >> (4 * (k / 2))) & 0x0F]);
}

// NVFP4 (ggml 40): 4 UE4M3 scales (sub-block s: values 16s .. 16s + 15), then
// 32 bytes - sub-block s's value j in byte 4 + 8s + j's low nibble, value j + 8
// its high one; ggml's dequantize_row_nvfp4: E2M1 doubled (kMxfp4Values) times
// half the scale, the scale's sign bit not read and the code 0x7F zero
// (rnd::ue4m3_value). every product exact (an E2M1 code's 2 bits by a scale's
// 4: 6 significant bits). a tensor's own scale is not the block's: applied by
// the role that reads it (one a tensor, or one an expert)
template<>
__device__ inline void decode<kNVFP4>(const uint8_t* b, int k, float* v) {
  const float d = mul(rnd::ue4m3_value(b[k / 2]), 0.5f);
  const uint8_t* qs = b + 4 + (k / 2) * kChunk;
  for (int j = 0; j < kChunk; j++)
    v[j] = mul(d, (float)kMxfp4Values[(qs[j] >> (4 * (k % 2))) & 0x0F]);
}

// unsloth's Engram tables: an E8M0 scale e (2^(e - 127)), then 32 E4M3 codes,
// value j byte 1 + j (a code 0x7F / 0xFF NaN, as torch's float8_e4m3fn); each
// product exact (4 significant bits, the smallest 2^-136: no rounding)
template<>
__device__ inline void decode<kMXFP8>(const uint8_t* b, int k, float* v) {
  const float d = e8m0_m127(b[0]);
  for (int j = 0; j < kChunk; j++)
    v[j] = mul(d, rnd::e4m3_value(b[1 + k * kChunk + j]));
}

// FP8_128 (id 60): 128 values, 4-byte F32 scale then 128 E4M3FN codes (132
// bytes, 4-byte aligned): lossless 1x128 block-scaled FP8 matching PyTorch
// float8_e4m3fn * float32 weight_scale_inv
template<>
__device__ inline void decode<kFP8_128>(const uint8_t* b, int k, float* v) {
  const float d = __uint_as_float(*(const uint32_t*)b);
  const uint32_t q0 = *(const uint32_t*)(b + 4 + k * kChunk);
  const uint32_t q1 = *(const uint32_t*)(b + 8 + k * kChunk);
  for (int j = 0; j < 4; j++)
    v[j] = mul(d, rnd::e4m3_value((uint8_t)(q0 >> (8 * j))));
  for (int j = 0; j < 4; j++)
    v[4 + j] = mul(d, rnd::e4m3_value((uint8_t)(q1 >> (8 * j))));
}

// (d * (2s + 1)) * (grid + delta); d an f16 in the top nibbles of the four
// scale words, a 3-bit s each 16 values IQ2_XS's sums with a grid of 1024 and
// the signs stored: d, qs (32 index bytes), signs (32), qh (2 high index bits
// for each 8), scales (a nibble for each 16)
template<>
__device__ inline void decode<kIQ2_S>(const uint8_t* b, int k, float* v) {
  const int s = (b[74 + k / 4] >> (4 * ((k / 2) % 2))) & 0x0F;
  const float db = mul(mul(f16(ld16(b)), 0.5f + (float)s), 0.25f);
  const uint64_t grid =
      kIq2sGrid[b[2 + k] | ((b[66 + k / 4] >> (2 * (k % 4))) & 0x03) << 8];
  const uint8_t signs = b[34 + k];
  for (int j = 0; j < kChunk; j++) {
    const float x = mul(db, (float)(uint8_t)(grid >> (8 * j)));
    v[j] = (signs >> j) & 1 ? -x : x;
  }
}
// IQ1_M's grid with one scale and delta for each 32: d, qs (32 low index
// bytes), qh (a u16 for each 32: 3 high index bits for each 8, the scale in
// bits 12-14, the delta's sign in bit 15)
template<>
__device__ inline void decode<kIQ1_S>(const uint8_t* b, int k, float* v) {
  const uint32_t h = ld16(b + 34 + 2 * (k / 4));
  const float dl = mul(f16(ld16(b)), (float)(2 * ((h >> 12) & 0x07) + 1));
  const float delta = h & 0x8000 ? -kIq1Delta : kIq1Delta;
  const uint64_t grid =
      kIq1sGrid[b[2 + k] | ((h >> (3 * (k % 4))) & 0x07) << 8];
  for (int j = 0; j < kChunk; j++)
    v[j] = mul(dl, (float)(int8_t)(grid >> (8 * j)) + delta);
}
template<>
__device__ inline void decode<kIQ1_M>(const uint8_t* b, int k, float* v) {
  const uint8_t* qs = b;
  const uint8_t* qh = b + 32;
  const uint64_t sc =
      *(const uint64_t*)(b + 48);  // a block is 56 bytes, every one 8-aligned
  const uint32_t s0 = (uint32_t)sc & 0xFFFF, s1 = (uint32_t)(sc >> 16) & 0xFFFF;
  const uint32_t s2 = (uint32_t)(sc >> 32) & 0xFFFF, s3 = (uint32_t)(sc >> 48);
  const float d = f16((s0 >> 12) | ((s1 >> 8) & 0x00F0) | ((s2 >> 4) & 0x0F00) |
                      (s3 & 0xF000));
  const int s = (int)((sc >> (16 * (k / 8) + 3 * ((k / 2) % 4))) & 0x07);
  const float dl = mul(d, (float)(2 * s + 1));
  const uint32_t h = (qh[k / 2] >> (4 * (k % 2))) & 0x0F;
  const float delta = h & 0x08 ? -kIq1Delta : kIq1Delta;
  const uint64_t grid = kIq1sGrid[qs[k] | (h & 0x07) << 8];
  for (int j = 0; j < kChunk; j++)
    v[j] = mul(dl, (float)(int8_t)(grid >> (8 * j)) + delta);
}

// upstream's F8_E4M3: a byte a value, no scale (a code 0x7F / 0xFF NaN, as
// torch's float8_e4m3fn); exact
template<>
__device__ inline void decode<kF8_E4M3>(const uint8_t* b, int k, float* v) {
  for (int j = 0; j < kChunk; j++)
    v[j] = rnd::e4m3_value(b[k * kChunk + j]);
}

// the top half of an F32; 8 values a chunk like the others
template<>
__device__ inline void decode<kBF16>(const uint8_t* b, int k, float* v) {
  for (int j = 0; j < kChunk; j++)
    v[j] = __uint_as_float(ld16(b + 2 * (k * kChunk + j)) << 16);
}
template<>
__device__ inline void decode<kBF16R>(const uint8_t* b, int k, float* v) {
  decode<kBF16>(b, k, v);
}

template<>
__device__ inline void decode<kF32>(const uint8_t* b, int k, float* v) {
  const uint8_t* p = b + 4 * (k * kChunk);
  if (((uintptr_t)p & 15u) == 0u) {
    const float4* fp = (const float4*)p;
    const float4 a = fp[0], c = fp[1];
    v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w;
    v[4] = c.x, v[5] = c.y, v[6] = c.z, v[7] = c.w;
  } else {
    for (int j = 0; j < kChunk; j++)
      v[j] = __uint_as_float(ld32(p + 4 * j));
  }
}

}  // namespace quant
