// the GPU's own instructions behind one name each (DESIGN.md, "a second GPU:
// CUDA"): on HIP (gfx1151) each is the builtin itself; on CUDA (sm_120, clang's
// CUDA mode) the same result by CUDA's means. the WMMA tiles keep RDNA's wave32
// layout lane for lane - a lane l < 16 holds A's row l and B's column l (16
// values), lanes 16 .. 31 the same again; D's element j of lane l is row 2j + l
// / 16, column l % 16 - so a kernel's loads and stores are the same code on
// both
#pragma once
#include <hip/hip_runtime.h>

#include <cstdint>

#if defined(__HIP__)
#include <hip/hip_fp16.h>

#define osmos_waves_per_eu(...) \
  __attribute__((amdgpu_waves_per_eu(__VA_ARGS__)))
#define osmos_sleep(n) __builtin_amdgcn_s_sleep(n)
// an F32 kept in a register as it is: no fused v_fma_mixlo_f16 across a product
// and its f16 conversion
#define osmos_keep(x) asm("" : "+v"(x))
#define osmos_keep3(a, b, c) asm("" : "+v"(a), "+v"(b), "+v"(c))
__device__ inline void osmos_wave_barrier() {
  __builtin_amdgcn_wave_barrier();
}
__device__ inline void osmos_s_barrier() {
  __builtin_amdgcn_s_barrier();
}
__device__ inline int osmos_readfirstlane(int v) {
  return __builtin_amdgcn_readfirstlane(v);
}
__device__ inline float osmos_other_half(float v) {
  return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(
                                       0, __builtin_bit_cast(int, v),
                                       0x76543210u, 0xfedcba98u, false, false));
}
__device__ inline uint32_t osmos_other_half_u(uint32_t v) {
  return (uint32_t)__builtin_amdgcn_permlanex16(0, (int)v, 0x76543210u,
                                                0xfedcba98u, false, false);
}
__device__ inline float osmos_exp2f(float x) {
  return __builtin_amdgcn_exp2f(x);
}
__device__ inline uint32_t osmos_cvt_pkrtz_u32(float a, float b) {
  return __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(a, b));
}
__device__ inline void osmos_wave_fence() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
}
__device__ inline uint32_t osmos_perm(uint32_t a, uint32_t b, uint32_t sel) {
  return __builtin_amdgcn_perm(a, b, sel);
}
__device__ inline int osmos_sudot4(int a, int b, int c) {
  return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
}
__device__ inline uint32_t osmos_load_acquire_system(const uint32_t* p) {
  return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ inline uint64_t osmos_wall_clock() {
  return wall_clock64();
}

typedef _Float16 osmos_h16 __attribute__((ext_vector_type(16)));
typedef float osmos_f8 __attribute__((ext_vector_type(8)));
typedef int osmos_i4 __attribute__((ext_vector_type(4)));
typedef int osmos_i8 __attribute__((ext_vector_type(8)));
__device__ inline osmos_f8 osmos_wmma_f16(osmos_h16 a, osmos_h16 b,
                                          osmos_f8 c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}
__device__ inline osmos_i8 osmos_wmma_iu8(osmos_i4 a, osmos_i4 b, osmos_i8 c) {
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, a, true, b, c,
                                                    false);
}

// a 16 x 16 x 16 f16 tile in the backend's own fragments (mm.h): A's 16 rows at
// `rows` (row r at rows + r stride, 16 of K each), B's 16 columns in an x16
// fragment (column c's 16 of K at frag + 16 c), D an osmos_f8 a lane whose
// element j is row osmos_acc_row(j), column osmos_acc_col(j). here RDNA's: a
// lane row / column lane % 16 whole
constexpr bool osmos_cuda = false;
typedef osmos_h16 osmos_fa;
typedef osmos_h16 osmos_fb;
__device__ inline osmos_fa osmos_load_a(const _Float16* rows, int stride) {
  return *(const osmos_h16*)(rows + (threadIdx.x % 32 % 16) * stride);
}
__device__ inline osmos_fb osmos_load_b(const _Float16* frag) {
  return *(const osmos_h16*)(frag + threadIdx.x % 32 % 16 * 16);
}
__device__ inline osmos_f8 osmos_mma(osmos_fa a, osmos_fb b, osmos_f8 c) {
  return osmos_wmma_f16(a, b, c);
}
__device__ inline int osmos_acc_row(int j) {
  return 2 * j + threadIdx.x % 32 / 16;
}
__device__ inline int osmos_acc_col(int) {
  return threadIdx.x % 32 % 16;
}
// B's columns `stride` apart (a column's 16 of K contiguous): column c at frag
// + c stride
__device__ inline osmos_fb osmos_load_b_s(const _Float16* frag, int stride) {
  return *(const osmos_h16*)(frag + threadIdx.x % 32 % 16 * stride);
}
// a lane's rows: its D elements' rows, each a slot (a row's running state a
// slot's); element j in slot osmos_slot(j), the slot's row osmos_slot_row(s) -
// here a lane 8 rows, one element each; a row's 16 columns on the 16 lanes of a
// half
constexpr int osmos_slots = 8;
__device__ constexpr int osmos_slot(int j) {
  return j;
}
__device__ inline int osmos_slot_row(int s) {
  return 2 * s + threadIdx.x % 32 / 16;
}
// lane ^ o within its row of 16 (o < 16): DPP's row_xmask - a VALU op, not
// __shfl_xor's ds_bpermute through the LDS (the WMMA operands' pipe); the same
// lanes, so the same values
template<int O>
__device__ inline float osmos_xor16(float v) {
  static_assert(O > 0 && O < 16, "within a row of 16");
  return __builtin_bit_cast(
      float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v),
                                         0x160 + O, 0xf, 0xf, false));
}
template<int O>
__device__ inline float osmos_max_xor16(float v) {
  static_assert(O > 0 && O < 16, "within a row of 16");
  float r;
  asm volatile(
      "v_max_f32_dpp %0, %1, %1 row_xmask:%2 row_mask:0xf bank_mask:0xf "
      "bound_ctrl:1"
      : "=v"(r)
      : "v"(v), "i"(O));
  return r;
}
__device__ inline float osmos_row_max(
    float v) {  // over the lanes holding the row's other columns
  v = fmaxf(v, osmos_xor16<1>(v)), v = fmaxf(v, osmos_xor16<2>(v));
  v = fmaxf(v, osmos_xor16<4>(v)), v = fmaxf(v, osmos_xor16<8>(v));
  return v;
}
__device__ inline float osmos_row_sum(float v) {
  v += osmos_xor16<1>(v), v += osmos_xor16<2>(v), v += osmos_xor16<4>(v),
      v += osmos_xor16<8>(v);
  return v;
}
__device__ inline uint32_t osmos_xor1_u32(uint32_t v) {
  return (uint32_t)__builtin_amdgcn_update_dpp(0, (int)v, 0x161, 0xf, 0xf,
                                               false);
}
__device__ inline float osmos_shfl_xor_f(float v, int mask) {
  return __shfl_xor(v, mask, 32);
}
__device__ inline uint32_t osmos_shfl_xor_u32(uint32_t v, int mask) {
  return (uint32_t)__shfl_xor((int)v, mask, 32);
}
__device__ inline float osmos_shfl_f(float v, int lane) {
  return __shfl(v, lane, 32);
}
// Q8_0 packed-f16 dequant: 4 int8 codes (u32) x f16 scale (bits in u16) -> 2
// packed f16 pairs (lo, hi). Hardware-verified 0-ULP exact with
// (_Float16)((float)scale * (float)(int8_t)q) across all 2^24 (f16, int8) pairs
// on gfx1151.
__device__ inline uint32_t osmos_f16_splat(uint16_t scale_bits) {
  return __builtin_bit_cast(
      uint32_t, __half2half2(__builtin_bit_cast(__half, scale_bits)));
}
__device__ inline void osmos_q8_dequant4_u32(uint32_t q4, uint32_t d2_bits,
                                             uint32_t& lo, uint32_t& hi) {
  const __half2 d2 = __builtin_bit_cast(__half2, d2_bits);
  const __half2 bias =
      __halves2half2(__float2half(-1152.0f), __float2half(-1152.0f));
  const uint32_t ux = q4 ^ 0x80808080u;
  const uint32_t h0 = __builtin_amdgcn_perm(0x64006400u, ux, 0x05010500u);
  const uint32_t h1 = __builtin_amdgcn_perm(0x64006400u, ux, 0x05030502u);
  lo = __builtin_bit_cast(
      uint32_t, __hmul2(__hadd2(__builtin_bit_cast(__half2, h0), bias), d2));
  hi = __builtin_bit_cast(
      uint32_t, __hmul2(__hadd2(__builtin_bit_cast(__half2, h1), bias), d2));
}
// Q4_0 packed-f16 dequant: 4 unsigned 4-bit codes in byte low nibbles (0..15) x
// f16 scale -> 2 packed f16 pairs. 0-ULP exact with (_Float16)((float)scale *
// (float)((int)nibble - 8)) across all 2^20 (f16, nibble) pairs.
__device__ inline void osmos_q4_dequant4_u32(uint32_t nib4, uint32_t d2_bits,
                                             uint32_t& lo, uint32_t& hi) {
  const __half2 d2 = __builtin_bit_cast(__half2, d2_bits);
  const __half2 bias =
      __halves2half2(__float2half(-1032.0f), __float2half(-1032.0f));
  const uint32_t h0 = __builtin_amdgcn_perm(0x64006400u, nib4, 0x05010500u);
  const uint32_t h1 = __builtin_amdgcn_perm(0x64006400u, nib4, 0x05030502u);
  lo = __builtin_bit_cast(
      uint32_t, __hmul2(__hadd2(__builtin_bit_cast(__half2, h0), bias), d2));
  hi = __builtin_bit_cast(
      uint32_t, __hmul2(__hadd2(__builtin_bit_cast(__half2, h1), bias), d2));
}

#else  // CUDA

#define osmos_waves_per_eu(...)
#define osmos_sleep(n) \
  __nanosleep(64u * (n))  // s_sleep's unit: 64 clocks (a back-off, not a time)
#define osmos_keep(x) asm volatile("" : "+f"(x))
#define osmos_keep3(a, b, c) asm volatile("" : "+f"(a), "+f"(b), "+f"(c))
__device__ inline void osmos_wave_barrier() {
  __syncwarp();
}
__device__ inline void osmos_s_barrier() {
  __syncthreads();
}
__device__ inline int osmos_readfirstlane(int v) {
  return __shfl_sync(0xFFFFFFFFu, v, 0);
}
__device__ inline float osmos_other_half(float v) {
  return __shfl_xor_sync(0xFFFFFFFFu, v, 16);
}
__device__ inline uint32_t osmos_other_half_u(uint32_t v) {
  return __shfl_xor_sync(0xFFFFFFFFu, v, 16);
}
__device__ inline float osmos_exp2f(float x) {
  return exp2f(x);
}
__device__ inline uint32_t osmos_cvt_pkrtz_u32(float a, float b) {
  uint16_t ha, hb;
  asm("cvt.rz.f16.f32 %0, %1;" : "=h"(ha) : "f"(a));
  asm("cvt.rz.f16.f32 %0, %1;" : "=h"(hb) : "f"(b));
  return (uint32_t)ha | ((uint32_t)hb << 16);
}
__device__ inline void osmos_wave_fence() {
  __syncwarp();
}  // __syncwarp orders the warp's shared memory too

// v_perm_b32: each byte of the result chosen by sel's byte from {a, b} as
// bytes 7..4 = a, 3..0 = b; 8 .. 11 a sign (bytes 1, 3, 5, 7's top bit spread),
// 12 zero, 13 .. 255 0xFF
__device__ inline uint32_t osmos_perm(uint32_t a, uint32_t b, uint32_t sel) {
  const uint64_t v = (uint64_t)a << 32 | b;
  uint32_t r = 0;
  for (int i = 0; i < 4; i++) {
    const uint32_t s = sel >> 8 * i & 0xFFu;
    uint32_t byte;
    if (s < 8)
      byte = (uint32_t)(v >> 8 * s) & 0xFFu;
    else if (s < 12)
      byte = (v >> (16 * (s - 8) + 15) & 1) ? 0xFFu : 0u;
    else
      byte = s == 12 ? 0u : 0xFFu;
    r |= byte << 8 * i;
  }
  return r;
}
__device__ inline int osmos_sudot4(int a, int b, int c) {
  return __dp4a(a, b, c);
}
__device__ inline uint32_t osmos_load_acquire_system(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
               : "=r"(v)
               : "l"(p)
               : "memory");
  return v;
}
__device__ inline uint64_t
osmos_wall_clock() {  // ns (the host's hipDeviceAttributeWallClockRate:
                      // 1,000,000 kHz)
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

typedef _Float16 osmos_h16 __attribute__((ext_vector_type(16)));
typedef float osmos_f8 __attribute__((ext_vector_type(8)));
typedef int osmos_i4 __attribute__((ext_vector_type(4)));
typedef int osmos_i8 __attribute__((ext_vector_type(8)));

__device__ inline osmos_i8 osmos_wmma_iu8(osmos_i4 a, osmos_i4 b, osmos_i8 c) {
  const int lane = threadIdx.x & 31, half = lane >> 4;
  osmos_i8 d = c;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const int m = 2 * j + half;
    int acc = d[j];
#pragma unroll
    for (int w = 0; w < 4; w++)
      acc = __dp4a(__shfl_sync(0xFFFFFFFFu, a[w], m), b[w], acc);
    d[j] = acc;
  }
  return d;
}

// RDNA's tile, lane for lane: lane l's D[j] = C[j] + sum_k A[2j + l/16][k]
// B[k][l % 16], k ascending, each product fused. A's row m lives in lane m; B's
// column l % 16 in lane l itself (lanes 16 .. 31 repeat 0 .. 15)
__device__ inline osmos_f8 osmos_wmma_f16(osmos_h16 a, osmos_h16 b,
                                          osmos_f8 c) {
  const int lane = threadIdx.x & 31, half = lane >> 4;
  typedef _Float16 h2 __attribute__((ext_vector_type(2)));
  uint32_t aw[8];
  for (int w = 0; w < 8; w++)
    aw[w] = __builtin_bit_cast(uint32_t, h2{a[2 * w], a[2 * w + 1]});
  osmos_f8 d = c;
  for (int j = 0; j < 8; j++) {
    const int m = 2 * j + half;
    float acc = d[j];
    for (int w = 0; w < 8; w++) {
      const h2 x = __builtin_bit_cast(h2, __shfl_sync(0xFFFFFFFFu, aw[w], m));
      acc = __fmaf_rn((float)x[0], (float)b[2 * w], acc);
      acc = __fmaf_rn((float)x[1], (float)b[2 * w + 1], acc);
    }
    d[j] = acc;
  }
  return d;
}

// the tile in mma.sync's fragments (m16n8k16, row.col, f16 -> f32), two n8
// halves a 16 x 16: lane l, g = l / 4, q = l % 4 - A's pairs (row g | g + 8, K
// 2q | 2q + 8), B's (K 2q | 2q + 8, column g | 8 + g), D's (row g | g + 8,
// column 2q, 2q + 1 | 8 + those). every pair two adjacent f16s: one 32-bit load
constexpr bool osmos_cuda = true;
struct osmos_fa {
  uint32_t r[4];
};
struct osmos_fb {
  uint32_t r[4];
};  // [n half][K 2q, 2q + 8]
__device__ inline uint32_t osmos_pair(const _Float16* p) {
  return *(const uint32_t*)p;
}
__device__ inline osmos_fa osmos_load_a(const _Float16* rows, int stride) {
  const int g = threadIdx.x % 32 / 4, q = threadIdx.x % 4;
  return {{osmos_pair(rows + g * stride + 2 * q),
           osmos_pair(rows + (g + 8) * stride + 2 * q),
           osmos_pair(rows + g * stride + 2 * q + 8),
           osmos_pair(rows + (g + 8) * stride + 2 * q + 8)}};
}
__device__ inline osmos_fb osmos_load_b(const _Float16* frag) {
  const int g = threadIdx.x % 32 / 4, q = threadIdx.x % 4;
  return {{osmos_pair(frag + g * 16 + 2 * q),
           osmos_pair(frag + g * 16 + 2 * q + 8),
           osmos_pair(frag + (8 + g) * 16 + 2 * q),
           osmos_pair(frag + (8 + g) * 16 + 2 * q + 8)}};
}
__device__ inline osmos_f8 osmos_mma(osmos_fa a, osmos_fb b, osmos_f8 c) {
  float d[8];
  for (int e = 0; e < 8; e++)
    d[e] = c[e];
  for (int h = 0; h < 2; h++)
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, "
        "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[4 * h]), "+f"(d[4 * h + 1]), "+f"(d[4 * h + 2]),
          "+f"(d[4 * h + 3])
        : "r"(a.r[0]), "r"(a.r[1]), "r"(a.r[2]), "r"(a.r[3]), "r"(b.r[2 * h]),
          "r"(b.r[2 * h + 1]));
  osmos_f8 r;
  for (int e = 0; e < 8; e++)
    r[e] = d[e];
  return r;
}
__device__ inline int osmos_acc_row(int j) {
  return threadIdx.x % 32 / 4 + 8 * (j % 4 / 2);
}
__device__ inline int osmos_acc_col(int j) {
  return j / 4 * 8 + 2 * (threadIdx.x % 4) + j % 2;
}
__device__ inline osmos_fb osmos_load_b_s(const _Float16* frag, int stride) {
  const int g = threadIdx.x % 32 / 4, q = threadIdx.x % 4;
  return {{osmos_pair(frag + g * stride + 2 * q),
           osmos_pair(frag + g * stride + 2 * q + 8),
           osmos_pair(frag + (8 + g) * stride + 2 * q),
           osmos_pair(frag + (8 + g) * stride + 2 * q + 8)}};
}
// a lane 2 rows (g, g + 8), 4 elements each (elements 0, 1, 4, 5 row g; 2, 3,
// 6, 7 row g + 8); a row's 16 columns on the 4 lanes of a quad, 4 each
constexpr int osmos_slots = 2;
__device__ constexpr int osmos_slot(int j) {
  return j % 4 / 2;
}
__device__ inline int osmos_slot_row(int s) {
  return threadIdx.x % 32 / 4 + 8 * s;
}
template<int O>
__device__ inline float osmos_xor16(float v) {
  static_assert(O > 0 && O < 16, "within a row of 16");
  return __shfl_xor_sync(0xFFFFFFFFu, v, O);
}
template<int O>
__device__ inline float osmos_max_xor16(float v) {
  static_assert(O > 0 && O < 16, "within a row of 16");
  return fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, O));
}
__device__ inline float osmos_row_max(float v) {
  for (int o = 1; o < 4; o <<= 1)
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
  return v;
}
__device__ inline float osmos_row_sum(float v) {
  for (int o = 1; o < 4; o <<= 1)
    v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
  return v;
}
__device__ inline uint32_t osmos_xor1_u32(uint32_t v) {
  return __shfl_xor_sync(0xFFFFFFFFu, v, 1);
}
__device__ inline float osmos_shfl_xor_f(float v, int mask) {
  return __shfl_xor_sync(0xFFFFFFFFu, v, mask);
}
__device__ inline uint32_t osmos_shfl_xor_u32(uint32_t v, int mask) {
  return __shfl_xor_sync(0xFFFFFFFFu, v, mask);
}
__device__ inline float osmos_shfl_f(float v, int lane) {
  return __shfl_sync(0xFFFFFFFFu, v, lane);
}
__device__ inline uint32_t osmos_f16_splat(uint16_t scale_bits) {
  return (uint32_t)scale_bits | ((uint32_t)scale_bits << 16);
}
__device__ inline void osmos_q8_dequant4_u32(uint32_t q4, uint32_t d2_bits,
                                             uint32_t& lo, uint32_t& hi) {
  typedef _Float16 h2 __attribute__((ext_vector_type(2)));
  const float d = (float)__builtin_bit_cast(_Float16, (uint16_t)d2_bits);
  lo = __builtin_bit_cast(uint32_t,
                          h2{(_Float16)(d * (float)(int8_t)(q4 >> 0)),
                             (_Float16)(d * (float)(int8_t)(q4 >> 8))});
  hi = __builtin_bit_cast(uint32_t,
                          h2{(_Float16)(d * (float)(int8_t)(q4 >> 16)),
                             (_Float16)(d * (float)(int8_t)(q4 >> 24))});
}
__device__ inline void osmos_q4_dequant4_u32(uint32_t nib4, uint32_t d2_bits,
                                             uint32_t& lo, uint32_t& hi) {
  typedef _Float16 h2 __attribute__((ext_vector_type(2)));
  const float d = (float)__builtin_bit_cast(_Float16, (uint16_t)d2_bits);
  lo = __builtin_bit_cast(
      uint32_t, h2{(_Float16)(d * (float)((int)((nib4 >> 0) & 0x0Fu) - 8)),
                   (_Float16)(d * (float)((int)((nib4 >> 8) & 0x0Fu) - 8))});
  hi = __builtin_bit_cast(
      uint32_t, h2{(_Float16)(d * (float)((int)((nib4 >> 16) & 0x0Fu) - 8)),
                   (_Float16)(d * (float)((int)((nib4 >> 24) & 0x0Fu) - 8))});
}

#endif
