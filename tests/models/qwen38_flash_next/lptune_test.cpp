// LPTune loader/converter/edit check (CPU). Conversion is verified against
// the direct grouped->tiled index reference from lptune.cpp prepare(); the
// in-place edit is verified against a reference reimplementation of
// adapter.py::_edit in adapter (grouped, [k][v]) space. Mirrors the
// timed_router_test pattern.
#include "src/models/qwen38_flash_next/lptune.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using gufo::models::qwen38_flash_next::ApplyLptuneEdit;
using gufo::models::qwen38_flash_next::LoadLptuneWeights;
using gufo::models::qwen38_flash_next::LptuneAdapterIndex;
using gufo::models::qwen38_flash_next::LptuneWeights;

namespace {

constexpr int kLayers = 30;
constexpr int kHeads = 32;
constexpr int kDim = 128;
constexpr std::size_t kStateCount =
    static_cast<std::size_t>(kHeads) * kDim * kDim;  // per layer
constexpr std::size_t kBiasCount =
    static_cast<std::size_t>(kLayers) * kStateCount;  // 15,728,640
constexpr std::size_t kGainCount =
    static_cast<std::size_t>(kLayers) * kHeads * kDim;  // 122,880
constexpr float kScale = 0.07F;
constexpr float kEps = 1e-12F;

int GroupedToTiled(int h) {
  return (h % 16) * 2 + h / 16;
}

std::vector<float> RandomFloats(std::size_t count, std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
  std::vector<float> values(count);
  for (float& value : values)
    value = dist(rng);
  return values;
}

std::string SafetensorsHeader(std::size_t b_bytes, std::size_t g_bytes,
                              const std::string& dtype) {
  return "{\"B\":{\"dtype\":\"" + dtype +
         "\",\"shape\":[30,32,128,128],"
         "\"data_offsets\":[0," +
         std::to_string(b_bytes) +
         "]},"
         "\"G\":{\"dtype\":\"F32\",\"shape\":[30,32,128,1],"
         "\"data_offsets\":[" +
         std::to_string(b_bytes) + "," + std::to_string(b_bytes + g_bytes) +
         "]}}";
}

void WriteSafetensors(const std::string& path, const std::vector<float>& b,
                      const std::vector<float>& g,
                      const std::string& dtype = "F32") {
  const std::string header =
      SafetensorsHeader(b.size() * 4, g.size() * 4, dtype);
  std::ofstream out(path, std::ios::binary);
  const std::uint64_t length = header.size();
  out.write(reinterpret_cast<const char*>(&length), 8);
  out.write(header.data(), header.size());
  out.write(reinterpret_cast<const char*>(b.data()),
            static_cast<std::streamsize>(b.size() * 4));
  out.write(reinterpret_cast<const char*>(g.data()),
            static_cast<std::streamsize>(g.size() * 4));
}

// adapter.py::_edit in adapter space: state [l][g][k][v], RMS over the
// value (last) axis, S' = S + scale*strength*(B + G*feature).
void ReferenceEdit(const std::vector<float>& b, const std::vector<float>& g,
                   float strength, std::vector<float>* state) {
  for (int l = 0; l < kLayers; ++l) {
    for (int h = 0; h < kHeads; ++h) {
      for (int k = 0; k < kDim; ++k) {
        const std::size_t row =
            (static_cast<std::size_t>(l) * kHeads + h) * kDim + k;
        float sum = 0.0F;
        for (int v = 0; v < kDim; ++v) {
          const float x = (*state)[row * kDim + v];
          sum += x * x;
        }
        const float rms = std::sqrt(sum / kDim + kEps);
        for (int v = 0; v < kDim; ++v) {
          const std::size_t idx = row * kDim + v;
          const float feature = (*state)[idx] / rms;
          (*state)[idx] +=
              kScale * strength *
              (b[row * kDim + v] +
               g[(static_cast<std::size_t>(l) * kHeads + h) * kDim + k] *
                   feature);
        }
      }
    }
  }
}

}  // namespace

int main() {
  const std::string path =
      (std::filesystem::temp_directory_path() / "gufo_lptune_test.safetensors")
          .string();
  const auto b_adapter = RandomFloats(kBiasCount, 7);
  const auto g_adapter = RandomFloats(kGainCount, 8);
  WriteSafetensors(path, b_adapter, g_adapter);

  // 1. Loader accepts the well-formed file.
  LptuneWeights weights;
  std::string error;
  if (!LoadLptuneWeights(path, &weights, &error)) {
    std::fprintf(stderr, "load failed: %s\n", error.c_str());
    return 1;
  }

  // 2. Conversion: bias[l][h][v][k] == B_adapter[l][g(h)][k][v], and the
  //    same head reorder for gain (exact copies, so bit-exact).
  for (int l = 0; l < kLayers; ++l) {
    for (int h = 0; h < kHeads; ++h) {
      const int g = GroupedToTiled(h);
      for (int v = 0; v < kDim; ++v) {
        for (int k = 0; k < kDim; ++k) {
          const float got =
              weights
                  .bias[(((std::size_t)l * kHeads + h) * kDim + v) * kDim + k];
          const float want =
              b_adapter[(((std::size_t)l * kHeads + g) * kDim + k) * kDim + v];
          if (got != want) {
            std::fprintf(stderr, "bias mismatch l=%d h=%d v=%d k=%d\n", l, h, v,
                         k);
            return 1;
          }
        }
      }
      for (int k = 0; k < kDim; ++k) {
        const float got =
            weights.gain[((std::size_t)l * kHeads + h) * kDim + k];
        const float want = g_adapter[((std::size_t)l * kHeads + g) * kDim + k];
        if (got != want) {
          std::fprintf(stderr, "gain mismatch l=%d h=%d k=%d\n", l, h, k);
          return 1;
        }
      }
    }
  }

  // 3. Edit equivalence: reference edit in grouped [k][v] space == the
  //    converted-weights in-place edit on the tiled [v][k] state, mapped
  //    back through the same head permutation.
  auto s_grouped = RandomFloats(kLayers * kStateCount, 9);
  auto s_ref = s_grouped;
  ReferenceEdit(b_adapter, g_adapter, 1.0F, &s_ref);

  auto s_tiled = std::vector<float>(s_grouped.size(), 0.0F);
  for (int l = 0; l < kLayers; ++l) {
    for (int h = 0; h < kHeads; ++h) {
      const int g = GroupedToTiled(h);
      for (int v = 0; v < kDim; ++v) {
        for (int k = 0; k < kDim; ++k) {
          s_tiled[(((std::size_t)l * kHeads + h) * kDim + v) * kDim + k] =
              s_grouped[(((std::size_t)l * kHeads + g) * kDim + k) * kDim + v];
        }
      }
    }
  }
  for (int l = 0; l < kLayers; ++l) {
    ApplyLptuneEdit(weights, l, 1.0F,
                    s_tiled.data() + static_cast<std::size_t>(l) * kStateCount);
  }
  auto s_out = std::vector<float>(s_grouped.size(), 0.0F);
  for (int l = 0; l < kLayers; ++l) {
    for (int h = 0; h < kHeads; ++h) {
      const int g = GroupedToTiled(h);
      for (int v = 0; v < kDim; ++v) {
        for (int k = 0; k < kDim; ++k) {
          s_out[(((std::size_t)l * kHeads + g) * kDim + k) * kDim + v] =
              s_tiled[(((std::size_t)l * kHeads + h) * kDim + v) * kDim + k];
        }
      }
    }
  }
  float max_diff = 0.0F;
  for (std::size_t i = 0; i < s_out.size(); ++i) {
    max_diff = std::max(max_diff, std::fabs(s_out[i] - s_ref[i]));
  }
  if (!(max_diff < 1e-4F)) {
    std::fprintf(stderr, "edit mismatch: max_diff=%g\n", max_diff);
    return 1;
  }

  // 4. strength <= 0 / NaN is an exact no-op.
  auto s_zero = RandomFloats(kStateCount, 10);
  const auto s_zero_copy = s_zero;
  ApplyLptuneEdit(weights, 0, 0.0F, s_zero.data());
  ApplyLptuneEdit(weights, 0, -1.0F, s_zero.data());
  ApplyLptuneEdit(weights, 0, std::nanf(""), s_zero.data());
  if (s_zero != s_zero_copy) {
    std::fprintf(stderr, "non-positive strength was not a no-op\n");
    return 1;
  }

  // 5. Validation rejects malformed inputs.
  LptuneWeights rejected;
  if (LoadLptuneWeights(path + ".missing", &rejected, &error)) {
    std::fprintf(stderr, "missing file accepted\n");
    return 1;
  }
  WriteSafetensors(path, b_adapter, g_adapter, "BF16");
  if (LoadLptuneWeights(path, &rejected, &error)) {
    std::fprintf(stderr, "BF16 dtype accepted\n");
    return 1;
  }
  {
    // Full header, truncated payload.
    const std::string header =
        SafetensorsHeader(b_adapter.size() * 4, g_adapter.size() * 4, "F32");
    std::ofstream out(path, std::ios::binary);
    const std::uint64_t length = header.size();
    out.write(reinterpret_cast<const char*>(&length), 8);
    out.write(header.data(), header.size());
    out.write(reinterpret_cast<const char*>(b_adapter.data()),
              static_cast<std::streamsize>(b_adapter.size() * 2));
  }
  if (LoadLptuneWeights(path, &rejected, &error)) {
    std::fprintf(stderr, "truncated payload accepted\n");
    return 1;
  }
  std::filesystem::remove(path);

  // 6. Trunk-layer mapping matches the adapter's GDN layer list.
  const int gdn[] = {0,  1,  2,  4,  5,  6,  8,  9,  10, 12,
                     13, 14, 16, 17, 18, 20, 21, 22, 24, 25,
                     26, 28, 29, 30, 32, 33, 34, 36, 37, 38};
  for (int i = 0; i < 40; ++i) {
    const int want = i % 4 == 3 ? -1 : 3 * (i / 4) + i % 4;
    if (LptuneAdapterIndex(i) != want) {
      std::fprintf(stderr, "adapter index mismatch at trunk %d\n", i);
      return 1;
    }
  }
  for (int j = 0; j < 30; ++j) {
    if (LptuneAdapterIndex(gdn[j]) != j) {
      std::fprintf(stderr, "adapter index mismatch at GDN layer %d\n", gdn[j]);
      return 1;
    }
  }

  std::printf(
      "lptune_test PASS (conversion exact, edit max_diff=%g, no-ops "
      "hold, validation rejects)\n",
      max_diff);
  return 0;
}