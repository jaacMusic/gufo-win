// Tiled f16 activation layout (x16) shared by mm.h and kernels that emit or
// read x16 directly (ops, attn_core, ink2, npu_pack, x16side) without pulling
// in quant_f16.h's decoders or WMMA matmul kernels.
#pragma once
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

#include "port.h"

namespace mm {

constexpr int kTile = 16;
constexpr int kWave = 32;
constexpr int kFrag = kTile * kTile;

// token t's column c at (t / 16) * 16 * xts + (c / 16) * 256 + (t % 16) * 16 +
// c % 16, xts the row's length: each 16x16 WMMA fragment is 512 contiguous
// bytes.
__host__ __device__ inline uint64_t x16_at(uint32_t t, uint32_t c,
                                           uint32_t xts) {
  return (uint64_t)(t / kTile) * kTile * xts + (c / kTile) * kFrag +
         (t % kTile) * kTile + c % kTile;
}

// a value into the tiled x16 as mm_x16 puts it: f16, nearest; past f16's range
// (or NaN) the overflow flag set.
constexpr float kF16Max = 65504.0f;
__device__ inline void x16_put(_Float16* x16, uint32_t t, uint32_t c,
                               uint32_t xts, float v, int32_t* overflow) {
  if (!(fabsf(v) <= kF16Max))
    atomicOr(overflow, 1);
  osmos_keep(v);
  x16[x16_at(t, c, xts)] = (_Float16)v;
}

// 4 contiguous columns c .. c + 3 (c % 4 == 0) in one 8-byte store, preserving
// osmos_keep + single overflow atomic.
__device__ inline void x16_put4(_Float16* x16, uint32_t t, uint32_t c,
                                uint32_t xts, float4 v, int32_t* overflow) {
  const float vals[4] = {v.x, v.y, v.z, v.w};
  bool over = false;
  _Float16 h[4];
#pragma unroll
  for (int j = 0; j < 4; j++) {
    over |= !(fabsf(vals[j]) <= kF16Max);
    float fj = vals[j];
    osmos_keep(fj);
    h[j] = (_Float16)fj;
  }
  if (over)
    atomicOr(overflow, 1);
  __builtin_memcpy(x16 + x16_at(t, c, xts), h, sizeof h);
}

}  // namespace mm
