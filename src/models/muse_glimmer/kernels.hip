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

// One element of a cached K/V row: row = ring slot or absolute position.
__device__ __forceinline__ float krow_load(const float* base,
                                           std::size_t row,
                                           std::size_t kvdim,
                                           std::uint32_t kvh,
                                           std::uint32_t head_dim,
                                           std::uint32_t d) {
  return base[row * kvdim + static_cast<std::size_t>(kvh) * head_dim + d];
}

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

__global__ void AttnKernel(const float* q, const float* k_base,
                           const float* v_base, const float* gate,
                           float* att, int swa, std::uint32_t ring_rows,
                           std::uint32_t window, std::uint32_t pos_base,
                           std::uint32_t heads, std::uint32_t kv_heads,
                           std::uint32_t head_dim, float scale) {
  const std::uint32_t i = blockIdx.x;   // position within the chunk
  const std::uint32_t h = blockIdx.y;   // query head
  const std::uint32_t d = threadIdx.x;  // 0..head_dim-1 (block = head_dim)
  const std::uint32_t gpos = pos_base + i;
  const std::uint32_t kvh = h / (heads / kv_heads);
  const std::uint32_t start =
      swa != 0 ? (gpos >= window - 1 ? gpos - (window - 1) : 0) : 0;
  const std::uint32_t end = gpos;  // inclusive
  const std::size_t qdim = static_cast<std::size_t>(heads) * head_dim;
  const std::size_t kvdim = static_cast<std::size_t>(kv_heads) * head_dim;

  __shared__ float red[4];
  const float qv =
      q[static_cast<std::size_t>(i) * qdim + h * head_dim + d];

  float m = -INFINITY;
  float l = 0.0F;
  float acc = 0.0F;
  for (std::uint32_t t = start; t <= end; ++t) {
    const std::size_t row = swa != 0
                                ? static_cast<std::size_t>(t % ring_rows)
                                : static_cast<std::size_t>(t);
    const float kv = krow_load(k_base, row, kvdim, kvh, head_dim, d);
    float s = qv * kv;
    for (int offset = 16; offset > 0; offset >>= 1)
      s += __shfl_xor(s, offset);
    if ((d & 31u) == 0) red[d >> 5] = s;
    __syncthreads();
    s = (red[0] + red[1] + red[2] + red[3]) * scale;

    const float m_new = fmaxf(m, s);
    const float rescale = expf(m - m_new);
    const float p = expf(s - m_new);
    const float vv = krow_load(v_base, row, kvdim, kvh, head_dim, d);
    acc = acc * rescale + p * vv;
    l = l * rescale + p;
    m = m_new;
    __syncthreads();
  }

  float out = acc / l;
  const float g = gate[static_cast<std::size_t>(i) * qdim + h * head_dim + d];
  out *= 1.0F / (1.0F + expf(-g));
  att[static_cast<std::size_t>(i) * qdim + h * head_dim + d] = out;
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
           std::uint32_t head_dim, float scale, hipStream_t stream) {
  dim3 grid(n, heads);
  AttnKernel<<<grid, head_dim, 0, stream>>>(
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

void KSoftcap(float* logits, float scale, float cap, std::uint64_t n,
              hipStream_t stream) {
  const std::uint32_t blocks = static_cast<std::uint32_t>(
      (n + kThreads - 1) / kThreads);
  SoftcapKernel<<<blocks, kThreads, 0, stream>>>(logits, scale, cap, n);
}

}  // namespace gufo::models::muse_glimmer