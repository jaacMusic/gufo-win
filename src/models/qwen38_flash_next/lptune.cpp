#include "src/models/qwen38_flash_next/lptune.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <istream>

#include "src/core/json.hpp"

namespace gufo::models::qwen38_flash_next {

namespace {

constexpr int kLayers = 30;
constexpr int kHeads = 32;
constexpr int kDim = 128;
constexpr std::size_t kPerHead =
    static_cast<std::size_t>(kDim) * kDim;  // 16,384
constexpr std::size_t kPerLayer =
    static_cast<std::size_t>(kHeads) * kPerHead;  // 524,288
constexpr std::size_t kBiasCount =
    static_cast<std::size_t>(kLayers) * kPerLayer;  // 15,728,640
constexpr std::size_t kGainCount =
    static_cast<std::size_t>(kLayers) * kHeads * kDim;  // 122,880
constexpr float kEpsilon = 1e-12F;

// Adapter grouped head -> runtime tiled head (lptune.cpp prepare()).
constexpr int GroupedToTiled(int h) {
  return (h % 16) * 2 + h / 16;
}

// Reads one F32 tensor by name out of the open safetensors payload; the
// loop_adapter.cpp TensorFile pattern trimmed to LPTune's two tensors.
bool ReadF32Tensor(std::ifstream& in, const json::Value& header,
                   const char* name, std::size_t count, std::uint64_t data_base,
                   std::vector<float>* out, std::string* error) {
  const json::Value* entry = header.find(name);
  if (entry == nullptr || !entry->is_object()) {
    *error = std::string("missing safetensors tensor ") + name;
    return false;
  }
  const json::Value* dtype = entry->find("dtype");
  const json::Value* offsets = entry->find("data_offsets");
  if (dtype == nullptr || !dtype->is_string() || dtype->str() != "F32" ||
      offsets == nullptr || !offsets->is_array() || offsets->size() != 2 ||
      !offsets->items()[0].is_number() || !offsets->items()[1].is_number()) {
    *error = std::string("unsupported safetensors tensor ") + name;
    return false;
  }
  const std::uint64_t begin = offsets->items()[0].as_size();
  const std::uint64_t end = offsets->items()[1].as_size();
  if (end <= begin || end - begin != count * 4) {
    *error = std::string("unexpected shape of safetensors tensor ") + name;
    return false;
  }
  out->assign(count, 0.0F);
  in.clear();
  in.seekg(static_cast<std::streamoff>(data_base + begin));
  if (!in.read(reinterpret_cast<char*>(out->data()),
               static_cast<std::streamsize>(end - begin))) {
    *error = std::string("cannot read safetensors tensor ") + name;
    return false;
  }
  return true;
}

}  // namespace

bool LoadLptuneWeights(const std::string& path, LptuneWeights* out,
                       std::string* error) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    *error = "cannot open " + path;
    return false;
  }
  in.seekg(0, std::ios::end);
  const auto end = in.tellg();
  in.seekg(0);
  std::array<char, 8> length_bytes{};
  if (!in.read(length_bytes.data(), 8) || end < 8) {
    *error = "invalid safetensors header length in " + path;
    return false;
  }
  std::uint64_t header_length = 0;
  std::memcpy(&header_length, length_bytes.data(), 8);
  if (header_length == 0 ||
      header_length > static_cast<std::uint64_t>(end) - 8) {
    *error = "invalid safetensors header size in " + path;
    return false;
  }
  std::string header_text(header_length, '\0');
  if (!in.read(header_text.data(),
               static_cast<std::streamsize>(header_length))) {
    *error = "cannot read safetensors header in " + path;
    return false;
  }
  json::Value header;
  try {
    header = json::parse(header_text);
  } catch (const std::exception& e) {
    *error = std::string("invalid safetensors header JSON: ") + e.what();
    return false;
  }
  std::vector<float> bias_adapter, gain_adapter;
  const std::uint64_t data_base = 8 + header_length;
  if (!ReadF32Tensor(in, header, "B", kBiasCount, data_base, &bias_adapter,
                     error) ||
      !ReadF32Tensor(in, header, "G", kGainCount, data_base, &gain_adapter,
                     error)) {
    return false;
  }
  // Transpose key<->value and reorder grouped->tiled heads (prepare()).
  out->bias.assign(kBiasCount, 0.0F);
  out->gain.assign(kGainCount, 0.0F);
  out->scale = 0.07F;
  for (int l = 0; l < kLayers; ++l) {
    for (int h = 0; h < kHeads; ++h) {
      const int g = GroupedToTiled(h);
      const std::size_t dst_head =
          (static_cast<std::size_t>(l) * kHeads + h) * kPerHead;
      const std::size_t src_head =
          (static_cast<std::size_t>(l) * kHeads + g) * kPerHead;
      for (int v = 0; v < kDim; ++v) {
        for (int k = 0; k < kDim; ++k) {
          out->bias[dst_head + v * kDim + k] =
              bias_adapter[src_head + k * kDim + v];
        }
      }
      for (int k = 0; k < kDim; ++k) {
        out->gain[(static_cast<std::size_t>(l) * kHeads + h) * kDim + k] =
            gain_adapter[(static_cast<std::size_t>(l) * kHeads + g) * kDim + k];
      }
    }
  }
  return true;
}

void ApplyLptuneEdit(const LptuneWeights& weights, int layer, float strength,
                     float* state) {
  if (!(strength > 0.0F) || layer < 0 || layer >= kLayers || state == nullptr) {
    return;
  }
  const float scale = weights.scale * strength;
  const float* bias =
      weights.bias.data() + static_cast<std::size_t>(layer) * kPerLayer;
  const float* gain =
      weights.gain.data() + static_cast<std::size_t>(layer) * kHeads * kDim;
  for (int h = 0; h < kHeads; ++h) {
    float* s = state + static_cast<std::size_t>(h) * kPerHead;
    const float* bh = bias + static_cast<std::size_t>(h) * kPerHead;
    const float* gh = gain + static_cast<std::size_t>(h) * kDim;
    for (int k = 0; k < kDim; ++k) {
      // Column RMS over the value dim (lptune.cu: sum_v s[v*128+k]^2).
      float sum = 0.0F;
      for (int v = 0; v < kDim; ++v) {
        const float x = s[v * kDim + k];
        sum += x * x;
      }
      const float inv_rms = 1.0F / std::sqrt(sum / kDim + kEpsilon);
      for (int v = 0; v < kDim; ++v) {
        const float old = s[v * kDim + k];
        s[v * kDim + k] =
            old + scale * (bh[v * kDim + k] + gh[k] * (old * inv_rms));
      }
    }
  }
}

}  // namespace gufo::models::qwen38_flash_next