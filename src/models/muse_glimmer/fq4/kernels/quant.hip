// quant_dequant (include/osmos/gpu/quant.h): a thread an 8-value chunk
#include "quant_f16.h"

extern "C" {
#include "osmos/gpu/quant.h"
}

namespace {

constexpr int kThreads = 256;
constexpr uint64_t kMaxBlocks = 1 << 16;

template <quant::Type T>
__global__ void dequant_kernel(const uint8_t* __restrict__ src, uint64_t chunks, float* __restrict__ dst) {
  constexpr int per = quant::Block<T>::values / quant::kChunk;
  const uint64_t stride = (uint64_t) gridDim.x * blockDim.x;
  for (uint64_t c = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x; c < chunks; c += stride) {
    float v[quant::kChunk];
    quant::decode<T>(src + (c / per) * quant::Block<T>::bytes, (int) (c % per), v);
    for (int j = 0; j < quant::kChunk; j++) dst[c * quant::kChunk + j] = v[j];
  }
}

template <quant::Type T>
__global__ void dequant_h_kernel(const uint8_t* __restrict__ src, uint64_t chunks, quant::h8* __restrict__ dst) {
  constexpr int per = quant::Block<T>::values / quant::kChunk;
  const uint64_t stride = (uint64_t) gridDim.x * blockDim.x;
  for (uint64_t c = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x; c < chunks; c += stride)
    dst[c] = quant::decode_h<T>(src + (c / per) * quant::Block<T>::bytes, (int) (c % per));
}

template <quant::Type T>
bool launch_h(const void* src, uint64_t values, void* dst, hipStream_t stream) {
  if (!src || !dst || !values || values % quant::Block<T>::values) return false;
  const uint64_t chunks = values / quant::kChunk;
  const uint64_t blocks = chunks / kThreads + 1 < kMaxBlocks ? chunks / kThreads + 1 : kMaxBlocks;
  dequant_h_kernel<T><<<(unsigned) blocks, kThreads, 0, stream>>>((const uint8_t*) src, chunks, (quant::h8*) dst);
  return hipGetLastError() == hipSuccess;
}

template <quant::Type T>
bool launch(const void* src, uint64_t values, float* dst, hipStream_t stream) {
  if (!src || !dst || !values || values % quant::Block<T>::values) return false;
  const uint64_t chunks = values / quant::kChunk;
  const uint64_t blocks = chunks / kThreads + 1 < kMaxBlocks ? chunks / kThreads + 1 : kMaxBlocks;
  dequant_kernel<T><<<(unsigned) blocks, kThreads, 0, stream>>>((const uint8_t*) src, chunks, dst);
  return hipGetLastError() == hipSuccess;
}

// a thread a row's block: its tile's block's head word, then per sub-block its (s, m) and its two slots - Q5_K's
// fields moved, none computed (kernels/quant.h: kQ5_KR)
__global__ void repack_q5k_kernel(const uint8_t* __restrict__ src, uint64_t items, uint32_t nb,
                                  uint8_t* __restrict__ dst) {
  using namespace quant;
  const uint64_t stride = (uint64_t) gridDim.x * blockDim.x;
  for (uint64_t i = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x; i < items; i += stride) {
    const uint64_t tb = i / kQ5rRows, t = tb / nb, b = tb % nb;
    const int r = (int) (i % kQ5rRows);
    const uint8_t* blk = src + ((t * kQ5rRows + r) * nb + b) * Block<kQ5_K>::bytes;
    uint8_t* out = dst + tb * kQ5rTile;
    for (int j = 0; j < 4; j++) out[r * 4 + j] = blk[j];
    auto byte = [&](int x) { return (int) blk[4 + x]; };
    for (int g = 0; g < 8; g++) {
      uint8_t* seg = out + kQ5rHead + g * kQ5rSeg;
      const int sc = g < 4 ? byte(g) & 0x3F : (byte(g + 4) & 0x0F) | ((byte(g - 4) >> 2) & 0x30);
      const int m = g < 4 ? byte(g + 4) & 0x3F : (byte(g + 4) >> 4) | ((byte(g) >> 2) & 0x30);
      seg[kQ5rSm + r * 2] = (uint8_t) sc, seg[kQ5rSm + r * 2 + 1] = (uint8_t) m;
      for (int half = 0; half < 2; half++) {
        uint64_t qs = 0;
        uint32_t qh = 0;
        for (int v = 0; v < 16; v++) {  // value v: chunk 4g + 2 (v / 8) + half's value v % 8
          const int l0 = (2 * (v / 8) + half) * kChunk, j = v % 8;
          const int lo = (blk[48 + (g / 2) * 32 + l0 + j] >> (4 * (g % 2))) & 0x0F, hi = (blk[16 + l0 + j] >> g) & 1;
          const int q = lo | hi << 4;
          qs |= (uint64_t) (q & 0x0F) << (4 * v), qh |= (uint32_t) (q >> 4) << v;
        }
        const int slot = half * kQ5rRows + r;
        for (int j = 0; j < 8; j++) seg[slot * 8 + j] = (uint8_t) (qs >> (8 * j));
        seg[kQ5rQh + slot * 2] = (uint8_t) qh, seg[kQ5rQh + slot * 2 + 1] = (uint8_t) (qh >> 8);
      }
    }
  }
}

// row r rotated right by (r & 15) * 16 chunks ((r & 15) * 128 BF16 values = (r & 15) * 256 bytes) mod cpr; staging
// each row in dynamic LDS makes src == dst in-place repack race-free with zero extra GPU memory
__global__ void repack_bf16r_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst, uint32_t rows,
                                    uint32_t cpr) {
  extern __shared__ uint4 row_lds[];
  const uint32_t mask = cpr - 1u;
  for (uint32_t r = blockIdx.x; r < rows; r += gridDim.x) {
    const uint64_t off = (uint64_t) r * cpr;
    for (uint32_t k = threadIdx.x; k < cpr; k += kThreads) row_lds[k] = src[off + k];
    __syncthreads();
    const uint32_t shift = (r & 15u) << 4;
    for (uint32_t k = threadIdx.x; k < cpr; k += kThreads) dst[off + ((k + shift) & mask)] = row_lds[k];
    __syncthreads();
  }
}

// quantize F32 values (multiple of 32) into ggml's Q4_0 layout (18 B / 32 values: f16 d = v_max / -8, 16 nibble bytes);
// its codes from the f16 d the decoder reads (ggml's quantize_row_q4_0 from the F32 d: a code may differ)
__global__ void pack_q4_0_kernel(const float* __restrict__ src, uint64_t blocks, uint8_t* __restrict__ dst) {
  const uint64_t stride = (uint64_t) gridDim.x * blockDim.x;
  for (uint64_t b = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x; b < blocks; b += stride) {
    const float* x = src + b * 32;
    float amax = 0.0f, vmax = 0.0f;
    bool has_nan = false;
#pragma unroll
    for (int i = 0; i < 32; i++) {
      const float v = x[i], av = fabsf(v);
      has_nan |= isnan(v);
      if (av > amax) amax = av, vmax = v;
    }
    uint8_t* out = dst + b * quant::Block<quant::kQ4_0>::bytes;
    if (has_nan) {
      out[0] = 0x00u;
      out[1] = 0x7Eu; /* f16 qNaN so NaN propagates on dequant */
#pragma unroll
      for (int j = 0; j < 16; j++) out[2 + j] = 0u;
      continue;
    }
    const _Float16 dh = (_Float16) (vmax / -8.0f);
    const float df = (float) dh;
    const float id = df != 0.0f ? 1.0f / df : 0.0f;
    uint16_t bits;
    __builtin_memcpy(&bits, &dh, 2);
    out[0] = (uint8_t) (bits & 0xFFu);
    out[1] = (uint8_t) (bits >> 8);
#pragma unroll
    for (int j = 0; j < 16; j++) {
      int q0 = (int) floorf(x[j] * id + 8.5f);
      int q1 = (int) floorf(x[j + 16] * id + 8.5f);
      q0 = q0 < 0 ? 0 : (q0 > 15 ? 15 : q0);
      q1 = q1 < 0 ? 0 : (q1 > 15 ? 15 : q1);
      out[2 + j] = (uint8_t) (q0 | (q1 << 4));
    }
  }
}

}  // namespace

extern "C" bool quant_pack_q4_0(const float* src, uint64_t values, void* dst, void* stream) {
  if (!src || !dst || !values || values % quant::Block<quant::kQ4_0>::values) return false;
  const uint64_t nblk = values / quant::Block<quant::kQ4_0>::values;
  const uint64_t grid = nblk / kThreads + 1 < kMaxBlocks ? nblk / kThreads + 1 : kMaxBlocks;
  pack_q4_0_kernel<<<(unsigned) grid, kThreads, 0, (hipStream_t) stream>>>(src, nblk, (uint8_t*) dst);
  return hipGetLastError() == hipSuccess;
}

extern "C" bool quant_repack_bf16r(const void* src, uint32_t rows, uint32_t cols, void* dst, void* stream) {
  if (!src || !dst || (uintptr_t) src % 16 || (uintptr_t) dst % 16 || !rows || rows % 16 || cols < 2048 ||
      cols > 16384 || (cols & (cols - 1)))
    return false;
  const uint32_t cpr = cols / quant::kChunk;
  const uint32_t blocks = rows < kMaxBlocks ? rows : (uint32_t) kMaxBlocks;
  repack_bf16r_kernel<<<blocks, kThreads, (size_t) cols * QTYPE_BF16_BYTES, (hipStream_t) stream>>>(
      (const uint4*) src, (uint4*) dst, rows, cpr);
  return hipGetLastError() == hipSuccess;
}

extern "C" bool quant_repack_q5k(const void* src, uint32_t rows, uint32_t cols, void* dst, void* stream) {
  if (!src || !dst || src == dst || !rows || rows % quant::kQ5rRows || !cols || cols % quant::kQK) return false;
  const uint64_t items = (uint64_t) rows * (cols / quant::kQK);
  const uint64_t blocks = items / kThreads + 1 < kMaxBlocks ? items / kThreads + 1 : kMaxBlocks;
  repack_q5k_kernel<<<(unsigned) blocks, kThreads, 0, (hipStream_t) stream>>>((const uint8_t*) src, items,
                                                                              cols / quant::kQK, (uint8_t*) dst);
  return hipGetLastError() == hipSuccess;
}

extern "C" bool quant_known(uint32_t type) { return qtype_paths(type) & QTYPE_DECODE; }

extern "C" bool quant_dequant(uint32_t type, const void* src, uint64_t values, float* dst, void* stream) {
  const hipStream_t s = (hipStream_t) stream;
  switch (type) {
    case quant::kQ8_0: return launch<quant::kQ8_0>(src, values, dst, s);
    case quant::kQ5_K: return launch<quant::kQ5_K>(src, values, dst, s);
    case quant::kQ6_K: return launch<quant::kQ6_K>(src, values, dst, s);
    case quant::kIQ2_XXS: return launch<quant::kIQ2_XXS>(src, values, dst, s);
    case quant::kIQ2_XS: return launch<quant::kIQ2_XS>(src, values, dst, s);
    case quant::kIQ4_NL: return launch<quant::kIQ4_NL>(src, values, dst, s);
    case quant::kIQ1_M: return launch<quant::kIQ1_M>(src, values, dst, s);
    case quant::kIQ1_S: return launch<quant::kIQ1_S>(src, values, dst, s);
    case quant::kIQ2_S: return launch<quant::kIQ2_S>(src, values, dst, s);
    case quant::kBF16: return launch<quant::kBF16>(src, values, dst, s);
    case quant::kMXFP4: return launch<quant::kMXFP4>(src, values, dst, s);
    case quant::kMXFP8: return launch<quant::kMXFP8>(src, values, dst, s);
    case quant::kFP8_128: return launch<quant::kFP8_128>(src, values, dst, s);
    case quant::kNVFP4: return launch<quant::kNVFP4>(src, values, dst, s);
    case quant::kIQ3_XXS: return launch<quant::kIQ3_XXS>(src, values, dst, s);
    case quant::kIQ3_S: return launch<quant::kIQ3_S>(src, values, dst, s);
    case quant::kIQ4_XS: return launch<quant::kIQ4_XS>(src, values, dst, s);
    case quant::kQ4_0: return launch<quant::kQ4_0>(src, values, dst, s);
    case quant::kQ4_1: return launch<quant::kQ4_1>(src, values, dst, s);
    case quant::kQ2_0: return launch<quant::kQ2_0>(src, values, dst, s);
    case quant::kQ2_K: return launch<quant::kQ2_K>(src, values, dst, s);
    case quant::kQ3_K: return launch<quant::kQ3_K>(src, values, dst, s);
    case quant::kQ4_K: return launch<quant::kQ4_K>(src, values, dst, s);
    case quant::kQ5_1: return launch<quant::kQ5_1>(src, values, dst, s);
    case quant::kF8_E4M3: return launch<quant::kF8_E4M3>(src, values, dst, s);
    default: return false;
  }
}

extern "C" bool quant_dequant_f16(uint32_t type, const void* src, uint64_t values, void* dst, void* stream) {
  const hipStream_t s = (hipStream_t) stream;
  switch (type) {
#define H(t) \
  case quant::t: return launch_h<quant::t>(src, values, dst, s);
    H(kQ8_0) H(kQ5_K) H(kQ6_K) H(kIQ2_XXS) H(kIQ2_XS) H(kIQ4_NL) H(kIQ1_M) H(kBF16) H(kMXFP4) H(kMXFP8) H(kFP8_128) H(kNVFP4) H(kIQ1_S) H(kIQ2_S)
    H(kIQ3_XXS) H(kIQ3_S) H(kIQ4_XS) H(kQ4_0) H(kQ4_1) H(kQ2_0) H(kQ2_K) H(kQ3_K) H(kQ4_K) H(kQ5_1) H(kF8_E4M3)
#undef H
    default: return false;
  }
}
