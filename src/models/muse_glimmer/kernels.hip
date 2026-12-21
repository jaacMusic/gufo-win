// Muse-Glimmer-1.5-30B Stage-1 kernels (see kernels.hpp).
#include "src/models/muse_glimmer/kernels.hpp"

namespace gufo::models::muse_glimmer {
namespace {

constexpr unsigned kThreads = 256;

// Block-wide sum over 128-thread (4 warp) or 256-thread (8 warp) blocks.
// `red` must not be reused by another BlockSum without a __syncthreads()
// between the read and the next write.
template <int kWarps>
__device__ __forceinline__ float BlockSum(float v, float* red) {
  const unsigned lane = threadIdx.x & 31u;
  const unsigned warp = threadIdx.x >> 5;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    v += __shfl_xor(v, offset);
  if (lane == 0) red[warp] = v;
  __syncthreads();
  float sum = 0.0F;
#pragma unroll
  for (int i = 0; i < kWarps; ++i) sum += red[i];
  return sum;
}

constexpr unsigned kAttnWarps = 4;

__global__ void EmbedRmsNormKernel(const std::int32_t* tokens,
                                   const __half* embd, float* h, float eps,
                                   std::uint32_t hidden) {
  const std::uint32_t i = blockIdx.x;
  const __half* row = embd + static_cast<std::size_t>(tokens[i]) * hidden;
  __shared__ float red[8];
  float ms = 0.0F;
  for (std::uint32_t c = threadIdx.x; c < hidden; c += blockDim.x) {
    const float v = __half2float(row[c]);
    ms += v * v;
  }
  const float mean =
      BlockSum<8>(ms, red) / static_cast<float>(hidden);
  const float scale = 1.0F / sqrtf(mean + eps);
  for (std::uint32_t c = threadIdx.x; c < hidden; c += blockDim.x)
    h[static_cast<std::size_t>(i) * hidden + c] =
        __half2float(row[c]) * scale;
}

__global__ void RmsNorm32Kernel(const float* h, const float* w, float* out,
                                float eps, std::uint32_t cols) {
  const std::uint32_t i = blockIdx.x;
  const float* row = h + static_cast<std::size_t>(i) * cols;
  float* dst = out + static_cast<std::size_t>(i) * cols;
  __shared__ float red[8];
  float ms = 0.0F;
  for (std::uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
    const float v = row[c];
    ms += v * v;
  }
  const float mean = BlockSum<8>(ms, red) / static_cast<float>(cols);
  const float scale = 1.0F / sqrtf(mean + eps);
  for (std::uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
    float v = row[c] * scale;
    if (w != nullptr) v *= w[c];
    dst[c] = v;
  }
}

__global__ void QkNormRopeKernel(float* q, float* k, const float* q_norm,
                                 const float* k_norm, const float* rope_inv,
                                 float eps, std::uint32_t pos_base,
                                 int apply_rope, std::uint32_t heads,
                                 std::uint32_t kv_heads,
                                 std::uint32_t head_dim) {
  const std::uint32_t i = blockIdx.x;
  const std::uint32_t hh = blockIdx.y;  // 0..heads+kv_heads-1
  const std::uint32_t d = threadIdx.x;  // 0..head_dim-1 (block = head_dim)
  float* base;
  const float* w;
  if (hh < heads) {
    base = q + static_cast<std::size_t>(i) * (heads * head_dim) + hh * head_dim;
    w = q_norm;
  } else {
    base =
        k + static_cast<std::size_t>(i) * (kv_heads * head_dim) +
        (hh - heads) * head_dim;
    w = k_norm;
  }
  __shared__ float red[4];
  __shared__ float tile[128];

  float x = base[d];
  float ms = x * x;
  for (int offset = 16; offset > 0; offset >>= 1)
    ms += __shfl_xor(ms, offset);
  if ((d & 31u) == 0) red[d >> 5] = ms;
  __syncthreads();
  const float mean = (red[0] + red[1] + red[2] + red[3]) /
                     static_cast<float>(head_dim);
  x *= (1.0F / sqrtf(mean + eps)) * w[d];
  __syncthreads();

  if (apply_rope != 0) {
    tile[d] = x;
    __syncthreads();
    const std::uint32_t j = d >> 1;  // adjacent pair (2j, 2j+1)
    const float angle =
        static_cast<float>(pos_base + i) * rope_inv[j];
    const float c = cosf(angle);
    const float s = sinf(angle);
    const float xp = tile[d ^ 1u];
    x = (d & 1u) == 0 ? x * c - xp * s : xp * s + x * c;
  }
  base[d] = x;
}

__global__ void KvWriteKernel(const float* k, const float* v, float* k_base,
                              float* v_base, int ring, std::uint32_t ring_rows,
                              std::uint32_t pos_base, std::uint32_t n,
                              std::uint32_t kv_dim) {
  const std::uint32_t i = blockIdx.x;
  if (i >= n) return;
  const std::uint32_t position = pos_base + i;
  const std::size_t row =
      ring != 0 ? static_cast<std::size_t>(position % ring_rows)
                : static_cast<std::size_t>(position);
  const float* krow = k + static_cast<std::size_t>(i) * kv_dim;
  const float* vrow = v + static_cast<std::size_t>(i) * kv_dim;
  float* kd = k_base + row * kv_dim;
  float* vd = v_base + row * kv_dim;
  for (std::uint32_t d = threadIdx.x; d < kv_dim; d += blockDim.x) {
    kd[d] = krow[d];
    vd[d] = vrow[d];
  }
}

// One block (kAttnWarps warps) per (query, head). Each warp owns 4 of the 128
// head dims per lane and walks every kAttnWarps-th key with pure warp shuffles
// (no block sync per key); the warps merge their online-softmax states once at
// the end. head_dim == 128 is pinned by Runtime::Init.
template <unsigned kWarps>
__global__ void AttnKernel(const float* __restrict__ q,
                           const float* __restrict__ k_base,
                           const float* __restrict__ v_base,
                           const float* __restrict__ gate,
                           float* __restrict__ att, int swa,
                           std::uint32_t ring_rows, std::uint32_t window,
                           std::uint32_t pos_base, std::uint32_t heads,
                           std::uint32_t kv_heads, std::uint32_t head_dim,
                           float scale) {
  const std::uint32_t i = blockIdx.x;
  const std::uint32_t h = blockIdx.y;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t warp = threadIdx.x >> 5u;
  const std::uint32_t gpos = pos_base + i;
  const std::uint32_t kvh = h / (heads / kv_heads);
  const std::uint32_t start =
      swa != 0 ? (gpos >= window - 1 ? gpos - (window - 1) : 0) : 0;
  const std::uint32_t end = gpos;
  const std::size_t qdim = static_cast<std::size_t>(heads) * head_dim;
  const std::size_t kvdim = static_cast<std::size_t>(kv_heads) * head_dim;
  const std::size_t qoff = static_cast<std::size_t>(i) * qdim +
                           static_cast<std::size_t>(h) * head_dim;

  float qv[4];
#pragma unroll
  for (int k = 0; k < 4; ++k)
    qv[k] = q[qoff + lane + 32u * k];

  float m = -INFINITY;
  float l = 0.0F;
  float acc[4] = {0.0F, 0.0F, 0.0F, 0.0F};
  for (std::uint32_t t = start + warp; t <= end; t += kWarps) {
    const std::size_t row =
        swa != 0 ? static_cast<std::size_t>(t % ring_rows)
                 : static_cast<std::size_t>(t);
    const float* kp =
        k_base + row * kvdim + static_cast<std::size_t>(kvh) * head_dim;
    const float* vp =
        v_base + row * kvdim + static_cast<std::size_t>(kvh) * head_dim;
    float s = 0.0F;
#pragma unroll
    for (int k = 0; k < 4; ++k) s += qv[k] * kp[lane + 32u * k];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor(s, off);
    s *= scale;
    const float m_new = fmaxf(m, s);
    const float rescale = expf(m - m_new);
    const float p = expf(s - m_new);
    l = l * rescale + p;
#pragma unroll
    for (int k = 0; k < 4; ++k)
      acc[k] = acc[k] * rescale + p * vp[lane + 32u * k];
    m = m_new;
  }

  __shared__ float sm[kWarps];
  __shared__ float sl[kWarps];
  __shared__ float sacc[kWarps][128];
  if (lane == 0) {
    sm[warp] = m;
    sl[warp] = l;
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) sacc[warp][lane + 32u * k] = acc[k];
  for (int k = 0; k < 4; ++k) sacc[warp][lane + 32u * k] = acc[k];
  __syncthreads();

  float mg = sm[0];
#pragma unroll
  for (unsigned w = 1; w < kWarps; ++w) mg = fmaxf(mg, sm[w]);
  float lg = 0.0F;
  float ag[4] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
  for (unsigned w = 0; w < kWarps; ++w) {
    const float f = sl[w] > 0.0F ? expf(sm[w] - mg) : 0.0F;
    lg += sl[w] * f;
#pragma unroll
    for (int k = 0; k < 4; ++k) ag[k] += sacc[w][lane + 32u * k] * f;
  }
  const float inv_l = 1.0F / lg;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const std::uint32_t d = lane + 32u * k;
    const float g = gate[qoff + d];
    att[qoff + d] = ag[k] * inv_l / (1.0F + expf(-g));
  }
}

// Multi-head prefill attention: one block per (query row, KV head). Each of
// the kWarps warps owns kHeadsPerWarp of the `heads / kv_heads` query heads
// sharing that KV head, so a K/V row is read once per block instead of once
// per query head (GQA 16:1 here: 4 warps x 4 heads). Each warp walks the
// whole key range for its heads, so no cross-warp merge is needed. The
// softmax keeps one expf per key: the rescale factor is expf(0) = 1 whenever
// the score does not raise the running max.
template <unsigned kWarps, unsigned kHeadsPerWarp>
__global__ void AttnKernelMH(const float* __restrict__ q,
                             const float* __restrict__ k_base,
                             const float* __restrict__ v_base,
                             const float* __restrict__ gate,
                             float* __restrict__ att, int swa,
                             std::uint32_t ring_rows, std::uint32_t window,
                             std::uint32_t pos_base, std::uint32_t heads,
                             std::uint32_t kv_heads, std::uint32_t head_dim,
                             float scale) {
  const std::uint32_t i = blockIdx.x;
  const std::uint32_t kvh = blockIdx.y;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t warp = threadIdx.x >> 5u;
  const std::uint32_t gpos = pos_base + i;
  const std::uint32_t group = heads / kv_heads;
  const std::uint32_t start =
      swa != 0 ? (gpos >= window - 1 ? gpos - (window - 1) : 0) : 0;
  const std::uint32_t end = gpos;
  const std::size_t qdim = static_cast<std::size_t>(heads) * head_dim;
  const std::size_t kvdim = static_cast<std::size_t>(kv_heads) * head_dim;
  const std::size_t kvoff = static_cast<std::size_t>(kvh) * head_dim;

  float qv[kHeadsPerWarp][4];
  float acc[kHeadsPerWarp][4] = {};
  float m[kHeadsPerWarp];
  float l[kHeadsPerWarp] = {};
#pragma unroll
  for (unsigned hh = 0; hh < kHeadsPerWarp; ++hh) {
    const std::size_t qoff =
        static_cast<std::size_t>(i) * qdim +
        static_cast<std::size_t>(kvh * group + warp * kHeadsPerWarp + hh) *
            head_dim;
#pragma unroll
    for (int k = 0; k < 4; ++k) qv[hh][k] = q[qoff + lane + 32u * k];
    m[hh] = -INFINITY;
  }

  float kr[4], vr[4], kr_n[4], vr_n[4];
  auto load_kv = [&](std::uint32_t t, float* dst_k, float* dst_v) {
    const std::size_t row =
        swa != 0 ? static_cast<std::size_t>(t % ring_rows)
                 : static_cast<std::size_t>(t);
    const float* kp = k_base + row * kvdim + kvoff;
    const float* vp = v_base + row * kvdim + kvoff;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      dst_k[k] = kp[lane + 32u * k];
      dst_v[k] = vp[lane + 32u * k];
    }
  };
  load_kv(start, kr, vr);
  for (std::uint32_t t = start; t <= end; ++t) {
    const bool more = t + 1 <= end;
    if (more) load_kv(t + 1, kr_n, vr_n);
#pragma unroll
    for (unsigned hh = 0; hh < kHeadsPerWarp; ++hh) {
      float s = 0.0F;
#pragma unroll
      for (int k = 0; k < 4; ++k) s += qv[hh][k] * kr[k];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) s += __shfl_xor(s, off);
      s *= scale;
      if (s > m[hh]) {
        const float r = expf(m[hh] - s);
        l[hh] = l[hh] * r + 1.0F;
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[hh][k] = acc[hh][k] * r + vr[k];
        m[hh] = s;
      } else {
        const float p = expf(s - m[hh]);
        l[hh] += p;
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[hh][k] += p * vr[k];
      }
    }
    if (more) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        kr[k] = kr_n[k];
        vr[k] = vr_n[k];
      }
    }
  }

#pragma unroll
  for (unsigned hh = 0; hh < kHeadsPerWarp; ++hh) {
    const std::size_t qoff =
        static_cast<std::size_t>(i) * qdim +
        static_cast<std::size_t>(kvh * group + warp * kHeadsPerWarp + hh) *
            head_dim;
    const float inv_l = 1.0F / l[hh];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const std::uint32_t d = lane + 32u * k;
      const float g = gate[qoff + d];
      att[qoff + d] = acc[hh][k] * inv_l / (1.0F + expf(-g));
    }
  }
}

__global__ void SwiGLUKernel(const float* ga, const float* up, float* out,
                             std::uint64_t count) {
  const std::uint64_t stride =
      static_cast<std::uint64_t>(blockDim.x) * gridDim.x;
  for (std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
                           threadIdx.x;
       i < count; i += stride) {
    const float g = ga[i];
    out[i] = g / (1.0F + expf(-g)) * up[i];
  }
}

__global__ void AddNormKernel(const float* y, const float* h, const float* w,
                              float* h_out, float eps, std::uint32_t cols) {
  const std::uint32_t i = blockIdx.x;
  const float* yrow = y + static_cast<std::size_t>(i) * cols;
  const float* hrow = h + static_cast<std::size_t>(i) * cols;
  float* dst = h_out + static_cast<std::size_t>(i) * cols;
  __shared__ float red[8];
  float ms = 0.0F;
  for (std::uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
    const float v = yrow[c];
    ms += v * v;
  }
  const float mean = BlockSum<8>(ms, red) / static_cast<float>(cols);
  const float scale = 1.0F / sqrtf(mean + eps);
  for (std::uint32_t c = threadIdx.x; c < cols; c += blockDim.x)
    dst[c] = hrow[c] + yrow[c] * scale * w[c];
}

__global__ void SoftcapKernel(float* logits, float scale, float cap,
                              std::uint64_t count) {
  const std::uint64_t stride =
      static_cast<std::uint64_t>(blockDim.x) * gridDim.x;
  for (std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
                           threadIdx.x;
       i < count; i += stride)
    logits[i] = cap * tanhf(logits[i] * scale / cap);
}

__global__ void DfGatherEmbedKernel(const std::int32_t* tokens,
                                   const __half* embd, float* h,
                                   std::uint32_t hidden) {
  const std::uint32_t i = blockIdx.x;
  const __half* row = embd + static_cast<std::size_t>(tokens[i]) * hidden;
  float* dst = h + static_cast<std::size_t>(i) * hidden;
  for (std::uint32_t c = threadIdx.x; c < hidden; c += blockDim.x)
    dst[c] = __half2float(row[c]);
}

__global__ void DfAddRmsNormKernel(float* h, const float* add, const float* w,
                                   float* xn, float eps,
                                   std::uint32_t cols) {
  const std::uint32_t i = blockIdx.x;
  float* row = h + static_cast<std::size_t>(i) * cols;
  float* dst = xn + static_cast<std::size_t>(i) * cols;
  __shared__ float red[8];
  float ms = 0.0F;
  for (std::uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
    if (add != nullptr) row[c] += add[static_cast<std::size_t>(i) * cols + c];
    ms += row[c] * row[c];
  }
  const float mean = BlockSum<8>(ms, red) / static_cast<float>(cols);
  const float scale = 1.0F / sqrtf(mean + eps);
  for (std::uint32_t c = threadIdx.x; c < cols; c += blockDim.x)
    dst[c] = row[c] * scale * w[c];
}

// DFlash variant of QkNormRopeKernel: one position for a whole draft block
// (pos_step 0) or consecutive positions (context seeding), q optional.
__global__ void DfQkNormRopeKernel(float* q, float* k, const float* q_norm,
                                   const float* k_norm,
                                   const float* rope_inv, float eps,
                                   std::uint32_t pos_base,
                                   std::uint32_t pos_step,
                                   std::uint32_t heads, std::uint32_t kv_heads,
                                   std::uint32_t head_dim) {
  const std::uint32_t i = blockIdx.x;
  const std::uint32_t d = threadIdx.x;
  const std::uint32_t nq = q != nullptr ? heads : 0;
  if (blockIdx.y >= nq + kv_heads) return;
  const bool is_q = blockIdx.y < nq;
  const std::size_t width =
      static_cast<std::size_t>(is_q ? heads : kv_heads) * head_dim;
  float* base = (is_q ? q : k) + static_cast<std::size_t>(i) * width +
                (is_q ? blockIdx.y : blockIdx.y - nq) * head_dim;
  const float* w = is_q ? q_norm : k_norm;
  __shared__ float red[4];
  __shared__ float tile[128];
  float x = base[d];
  float ms = x * x;
  for (int offset = 16; offset > 0; offset >>= 1)
    ms += __shfl_xor(ms, offset);
  if ((d & 31u) == 0) red[d >> 5] = ms;
  __syncthreads();
  const float mean =
      (red[0] + red[1] + red[2] + red[3]) / static_cast<float>(head_dim);
  x *= (1.0F / sqrtf(mean + eps)) * w[d];
  __syncthreads();
  tile[d] = x;
  __syncthreads();
  // DFlash-2 rotates half-split pairs (d, d + head_dim/2) - libosmos
  // q4x_dflash.hip qk_rms_rope_kernel - unlike the trunk's adjacent pairs.
  const std::uint32_t half = head_dim / 2;
  if (d < half) {
    const float angle =
        static_cast<float>(pos_base + i * pos_step) * rope_inv[d];
    const float c = cosf(angle);
    const float s = sinf(angle);
    const float x1 = tile[d];
    const float x2 = tile[d + half];
    base[d] = x1 * c - x2 * s;
    base[d + half] = x2 * c + x1 * s;
  }
}

}  // namespace

void KEmbedRmsNorm(const std::int32_t* tokens, const void* embd_f16, float* h,
                   float eps, std::uint32_t n, std::uint32_t hidden,
                   hipStream_t stream) {
  EmbedRmsNormKernel<<<n, kThreads, 0, stream>>>(
      tokens, static_cast<const __half*>(embd_f16), h, eps, hidden);
}

void KRmsNorm32(const float* h, const float* w, float* out, float eps,
                std::uint32_t rows, std::uint32_t cols, hipStream_t stream) {
  RmsNorm32Kernel<<<rows, kThreads, 0, stream>>>(h, w, out, eps, cols);
}

void KQkNormRope(float* q, float* k, const float* q_norm, const float* k_norm,
                 const float* rope_inv, float eps, std::uint32_t pos_base,
                 int apply_rope, std::uint32_t n, std::uint32_t heads,
                 std::uint32_t kv_heads, std::uint32_t head_dim,
                 hipStream_t stream) {
  dim3 grid(n, heads + kv_heads);
  QkNormRopeKernel<<<grid, head_dim, 0, stream>>>(
      q, k, q_norm, k_norm, rope_inv, eps, pos_base, apply_rope, heads,
      kv_heads, head_dim);
}

void KKvWrite(const float* k, const float* v, void* k_base, void* v_base,
              int ring, std::uint32_t ring_rows, std::uint32_t pos_base,
              std::uint32_t n, std::uint32_t kv_dim, hipStream_t stream) {
  KvWriteKernel<<<n, kThreads, 0, stream>>>(
      k, v, static_cast<float*>(k_base), static_cast<float*>(v_base), ring,
      ring_rows, pos_base, n, kv_dim);
}

void KAttn(const float* q, const void* k_base, const void* v_base,
           const float* gate, float* att, int swa, std::uint32_t ring_rows,
           std::uint32_t window, std::uint32_t pos_base, std::uint32_t n,
           std::uint32_t heads, std::uint32_t kv_heads,
           std::uint32_t head_dim, float scale, void* scratch,
           std::uint64_t scratch_bytes, hipStream_t stream) {
  // WMMA core for the pinned geometry at prefill and verify sizes: tensor-core
  // scores over the 16 query heads sharing a KV head, split-chunk softmax with
  // a merge pass. The scalar per-row kernel stays for single-token decode
  // (n == 1) and as the fallback if the core refuses the step.
  if (n >= 2 && head_dim == 128 && heads == 32 && kv_heads == 2) {
    if (scratch != nullptr &&
        KAttnWmma(q, static_cast<const float*>(k_base),
                  static_cast<const float*>(v_base), gate, att, swa, ring_rows,
                  window, pos_base, n, heads, kv_heads, head_dim, scale, scratch,
                  scratch_bytes, stream))
      return;
    AttnKernelMH<kAttnWarps, 4><<<dim3(n, kv_heads), kAttnWarps * 32, 0,
        stream>>>(q, static_cast<const float*>(k_base),
                  static_cast<const float*>(v_base), gate, att, swa, ring_rows,
                  window, pos_base, heads, kv_heads, head_dim, scale);
    return;
  }
  dim3 grid(n, heads);
  AttnKernel<kAttnWarps><<<grid, kAttnWarps * 32, 0, stream>>>(
      q, static_cast<const float*>(k_base), static_cast<const float*>(v_base),
      gate, att, swa, ring_rows, window, pos_base, heads, kv_heads, head_dim,
      scale);
}

void KSwiGLU(const float* ga, const float* up, float* out,
             std::uint64_t n_elem, hipStream_t stream) {
  const std::uint32_t blocks = static_cast<std::uint32_t>(
      (n_elem + kThreads - 1) / kThreads);
  SwiGLUKernel<<<blocks, kThreads, 0, stream>>>(ga, up, out, n_elem);
}

void KAddNorm(const float* y, const float* h, const float* w, float* h_out,
              float eps, std::uint32_t rows, std::uint32_t cols,
              hipStream_t stream) {
  AddNormKernel<<<rows, kThreads, 0, stream>>>(y, h, w, h_out, eps, cols);
}

void KDfGatherEmbed(const std::int32_t* tokens, const void* embd_f16,
                    float* h, std::uint32_t rows, std::uint32_t hidden,
                    hipStream_t stream) {
  DfGatherEmbedKernel<<<rows, kThreads, 0, stream>>>(
      tokens, static_cast<const __half*>(embd_f16), h, hidden);
}

void KDfAddRmsNorm(float* h, const float* add, const float* w, float* xn,
                   float eps, std::uint32_t rows, std::uint32_t cols,
                   hipStream_t stream) {
  DfAddRmsNormKernel<<<rows, kThreads, 0, stream>>>(h, add, w, xn, eps, cols);
}

void KDfKRope(float* k, const float* k_norm, const float* rope_inv, float eps,
              std::uint32_t pos_base, std::uint32_t pos_step,
              std::uint32_t rows, std::uint32_t kv_heads,
              std::uint32_t head_dim, hipStream_t stream) {
  DfQkNormRopeKernel<<<dim3(rows, kv_heads), head_dim, 0, stream>>>(
      nullptr, k, nullptr, k_norm, rope_inv, eps, pos_base, pos_step, 0,
      kv_heads, head_dim);
}

void KDfQkNormRope(float* q, float* k, const float* q_norm,
                   const float* k_norm, const float* rope_inv, float eps,
                   std::uint32_t pos_base, std::uint32_t pos_step,
                   std::uint32_t rows, std::uint32_t heads,
                   std::uint32_t kv_heads, std::uint32_t head_dim,
                   hipStream_t stream) {
  DfQkNormRopeKernel<<<dim3(rows, heads + kv_heads), head_dim, 0, stream>>>(
      q, k, q_norm, k_norm, rope_inv, eps, pos_base, pos_step, heads, kv_heads,
      head_dim);
}

void KSoftcap(float* logits, float scale, float cap, std::uint64_t n,
              hipStream_t stream) {
  const std::uint32_t blocks = static_cast<std::uint32_t>(
      (n + kThreads - 1) / kThreads);
  SoftcapKernel<<<blocks, kThreads, 0, stream>>>(logits, scale, cap, n);
}

}  // namespace gufo::models::muse_glimmer