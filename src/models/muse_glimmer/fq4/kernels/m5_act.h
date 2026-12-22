// Shared Mistral 5 Clamped Squared-ReLU helper (included by m5_ops.hip and
// mm_group.h for 0-ULP consistency)
#pragma once
#include "port.h"

namespace m5act {

// Hardware-accelerated tanh(z) for z > 0 (< 2e-7 abs / < 4e-7 rel error across
// all z > 0, 0-ULP consistent across prefill/decode/Q8/x16): 4-term minimax
// Taylor for z < 0.25, hardware v_exp_f32 (osmos_exp2f) for z >= 0.25.
__device__ inline float fast_tanh_pos(float z) {
  if (z < 0.25f) {
    const float z2 = z * z;
    const float p =
        fmaf(z2, fmaf(z2, -0.053968254f, 0.13333334f), -0.33333334f);
    return z * fmaf(z2, p, 1.0f);
  }
  const float e = osmos_exp2f(-2.8853900817779268f * z);
  return (1.0f - e) / (1.0f + e);
}

__device__ inline float clamped_relu2(float x, float clamp_scale,
                                      float inv_clamp) {
  if (!(x > 0.0f))
    return 0.0f;
  const float c = clamp_scale * fast_tanh_pos(x * inv_clamp);
  return c * c;
}

}  // namespace m5act
