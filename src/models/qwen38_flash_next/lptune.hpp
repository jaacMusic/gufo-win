#pragma once

#include <string>
#include <vector>

namespace gufo::models::qwen38_flash_next {

// LPTune (LatentPort, Apache-2.0): a one-shot learned edit to the live
// recurrent state of the 30 Gated DeltaNet layers, applied right before the
// first generated token is consumed; weights are never touched. Ported from
// LatentPort/latentport integrations/llama.cpp/lptune.{cpp,cu}; the adapter
// artifact is pinned in docs/LPTUNE-REVIEW.md.
//
// Adapter safetensors (latentport/LPTune-Qwen4-35b-Efficient):
//   B F32 [30, 32, 128, 128] axes [layer, v_head_grouped, key, value]
//   G F32 [30, 32, 128, 1]   axes [layer, v_head_grouped, key, value]
// Runtime layout after LoadLptuneWeights (transpose + grouped->tiled head
// reorder g(h) = (h % 16) * 2 + h / 16, matching lptune.cpp prepare()):
//   bias[l][h][v][k] and gain[l][h][k], lining up with this engine's
//   LinearState [v_heads][v][k] (reference.hpp).
// Edit per layer l, head h, key column k (lptune.cu apply_lptune):
//   rms       = sqrt(mean_v(S[v*128+k]^2) + 1e-12)
//   S[v*128+k] += (0.07 * strength) * (bias + gain * S_old / rms)
struct LptuneWeights {
  std::vector<float>
      bias;  ///< 30*32*128*128 floats at (l*32+h)*16384 + v*128 + k.
  std::vector<float> gain;  ///< 30*32*128 floats at (l*32+h)*128 + k.
  float scale =
      0.07F;  ///< Adapter config "scale"; lptune.cu hardcodes it at launch.
};

// Maps a trunk layer to its adapter index (0..29), or -1 for the 10
// full-attention trunk layers (i % 4 == 3), which carry no recurrent state.
inline int LptuneAdapterIndex(int trunk_layer) {
  return trunk_layer % 4 == 3 ? -1 : 3 * (trunk_layer / 4) + trunk_layer % 4;
}

// Loads lptune.safetensors, validates tensor names, F32 dtype and exact
// element counts (B 15,728,640; G 122,880), and converts it into the runtime
// layout. SHA-256 verification belongs to fetch-lptune.ps1 (the artifact is
// pinned); this loader checks structure only.
bool LoadLptuneWeights(const std::string& path, LptuneWeights* out,
                       std::string* error);

// Applies the edit to one GDN layer's recurrent state in place: 32*128*128
// F32 floats in [v_heads][v][k] layout (row stride 128 over k), as held by
// LinearState. `layer` is the adapter index 0..29 (LptuneAdapterIndex maps
// trunk layers). strength <= 0 or NaN is an exact no-op, matching lptune.cu
// not launching the kernel at strength 0.
void ApplyLptuneEdit(const LptuneWeights& weights, int layer, float strength,
                     float* state);

}  // namespace gufo::models::qwen38_flash_next