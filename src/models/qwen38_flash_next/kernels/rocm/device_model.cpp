#include "src/models/qwen38_flash_next/kernels/rocm/device_model.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <thread>
#include <vector>

#include "src/core/hip/weight_upload.hpp"
#include "src/core/platform/tuning.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/mmq/qfn_mmq.h"
#ifdef GUFO_NPU
#include "src/cli/serve/logging.hpp"
#include "src/models/qwen38_flash_next/npu/linear_z.hpp"
#include "src/models/qwen38_flash_next/npu/projection.hpp"
#include "src/models/qwen38_flash_next/npu/server_prefill.hpp"
#endif

namespace gufo::models::qwen38_flash_next::rocm {
using core::GgmlType;
namespace {

/// The quantized GEMM tier reads whole 256-element k-iterations, so a row
/// whose length is only a multiple of 32 over-reads into the next row and,
/// on the last row, past the tensor. Every upload carries this tail so the
/// over-read stays inside the allocation (the extra bytes meet zeroed
/// activation padding and contribute nothing).
constexpr std::size_t kTailMargin = 4096;

struct Conversion {
  void* source;
  void* destination;
  std::size_t count;
  /// Expands Q8_0 weights to F32 instead of narrowing F32 to F16.
  bool expand_q8{false};
  std::size_t source_bytes{0};
};

using DequantizeRowFn = void (*)(const void*, float*, std::size_t);

/// Re-encodes K-quant rows as Q8_0 (fp16 scale + 32 int8 per block).
/// Q8_0's per-32 step is about a quarter of the K-quant per-16 step, so the
/// added rounding is small next to the quantization it sits on.
void RowsToQ8_0(const std::uint8_t* src, std::uint8_t* dst, std::size_t rows,
                std::size_t cols, std::size_t src_row,
                DequantizeRowFn dequantize) {
  const std::size_t dst_row = cols / 32 * 34;
  std::vector<float> values(cols);
  for (std::size_t r = 0; r < rows; ++r) {
    dequantize(src + r * src_row, values.data(), cols);
    std::uint8_t* out = dst + r * dst_row;
    for (std::size_t b = 0; b < cols / 32; ++b) {
      const float* x = values.data() + b * 32;
      float amax = 0.0F;
      for (int i = 0; i < 32; ++i)
        amax = std::max(amax, std::fabs(x[i]));
      const auto scale = static_cast<_Float16>(amax / 127.0F);
      const float d = static_cast<float>(scale);
      const float inverse = d != 0.0F ? 1.0F / d : 0.0F;
      std::memcpy(out + b * 34, &scale, sizeof(scale));
      auto* q = reinterpret_cast<std::int8_t*>(out + b * 34 + 2);
      for (int i = 0; i < 32; ++i) {
        const float v = std::nearbyint(x[i] * inverse);
        q[i] = static_cast<std::int8_t>(std::clamp(v, -127.0F, 127.0F));
      }
    }
  }
}

struct Uploader {
  hip::WeightUpload& stager;
  std::vector<Conversion>& conversions;
  std::vector<void*>& allocations;
  std::size_t& bytes;
  std::size_t& max_half_cols;
  std::size_t& max_q8_cols;
  std::string* error;
  bool ok{true};
  std::uint32_t shard_base{0};
  /// Layer() leaves the routed experts for a later Experts() pass.
  bool defer_experts{false};

  void Fail(const std::string& message) {
    if (ok && error != nullptr) {
      *error = message;
    }
    ok = false;
  }

  DeviceTensor Copy(const TensorRef& t) {
    DeviceTensor d;
    if (t.empty() || !ok) {
      return d;
    }
    const std::size_t size = t.SizeBytes();
    void* ptr = nullptr;
    if (hipMalloc(&ptr, size + kTailMargin) != hipSuccess) {
      Fail("hipMalloc failed for " + std::string(t.name) + " (" +
           std::to_string(size) + " bytes)");
      return d;
    }
    allocations.push_back(ptr);
    bytes += size + kTailMargin;
    if (!stager.Copy(shard_base + t.shard, t.file_offset, size, ptr, error)) {
      Fail("upload failed for " + std::string(t.name) +
           (error != nullptr ? ": " + *error : std::string()));
      return d;
    }
    (void)hipMemsetAsync(static_cast<std::uint8_t*>(ptr) + size, 0, kTailMargin,
                         nullptr);
    d.data = ptr;
    d.type = t.type;
    d.cols = static_cast<std::uint32_t>(t.cols);
    d.rows = static_cast<std::uint32_t>(t.rows);
    d.experts = static_cast<std::uint32_t>(t.experts);
    if (t.type == core::GgmlType::kBF16 || t.type == core::GgmlType::kF16) {
      max_half_cols = std::max<std::size_t>(max_half_cols, t.cols);
    }
    if (t.type == core::GgmlType::kQ8_0 && t.experts == 1) {
      max_q8_cols = std::max<std::size_t>(max_q8_cols, t.cols);
    }
    return d;
  }

  /// Uploads a narrow projection the quantized tier does not cover (the
  /// hyper-connection inject) as F32. A Q8_0 tensor is uploaded as is and
  /// expanded once the disk pipeline drains, so it runs the F32 kernels with
  /// its dequantized values instead of quantizing their activations. A BF16
  /// tensor is widened exactly on the host (see HcInjectUploadFor).
  DeviceTensor CopyF32(const TensorRef& t) {
    if (t.empty() || !ok) {
      return Copy(t);
    }
    switch (HcInjectUploadFor(t.type)) {
      case HcInjectUpload::kCopy:
        return Copy(t);
      case HcInjectUpload::kWidenBF16:
        return UploadWidened(t);
      case HcInjectUpload::kDequantQ5_K:
        return UploadDequantF32(t, gufo::quant::DequantizeQ5_K);
      case HcInjectUpload::kExpandQ8_0:
        break;
    }
    DeviceTensor d = Copy(t);
    const std::size_t count = t.cols * t.rows * t.experts;
    void* f32 = nullptr;
    if (!ok ||
        hipMalloc(&f32, count * sizeof(float) + kTailMargin) != hipSuccess) {
      Fail("device allocation failed for " + std::string(t.name));
      return {};
    }
    allocations.push_back(f32);
    bytes += count * sizeof(float) + kTailMargin;
    conversions.push_back({d.data, f32, count, true, t.SizeBytes()});
    (void)hipMemsetAsync(static_cast<std::uint8_t*>(f32) + count * 4, 0,
                         kTailMargin, nullptr);
    d.data = f32;
    d.type = core::GgmlType::kF32;
    return d;
  }

  /// An F16 or BF16 tensor widened to F32 rows on the host, exactly, so the
  /// fused F32 inject kernels keep their pass-width-independent sums and
  /// PleConv sees the stored values.
  DeviceTensor UploadWidened(const TensorRef& t) {
    DeviceTensor d;
    const std::size_t count = t.cols * t.rows * t.experts;
    void* f32 = nullptr;
    if (hipMalloc(&f32, count * sizeof(float) + kTailMargin) != hipSuccess) {
      Fail("hipMalloc failed for " + std::string(t.name));
      return d;
    }
    allocations.push_back(f32);
    bytes += count * sizeof(float) + kTailMargin;
    std::vector<float> host(count);
    if (t.type == core::GgmlType::kF16) {
      WidenF16(static_cast<const std::uint16_t*>(t.data), host.data(), count);
    } else {
      WidenBF16(static_cast<const std::uint16_t*>(t.data), host.data(), count);
    }
    if (hipMemcpy(f32, host.data(), count * sizeof(float),
                  hipMemcpyHostToDevice) != hipSuccess) {
      Fail("upload failed for " + std::string(t.name));
      return d;
    }
    (void)hipMemset(static_cast<std::uint8_t*>(f32) + count * sizeof(float), 0,
                    kTailMargin);
    d.data = f32;
    d.type = core::GgmlType::kF32;
    d.cols = static_cast<std::uint32_t>(t.cols);
    d.rows = static_cast<std::uint32_t>(t.rows);
    d.experts = static_cast<std::uint32_t>(t.experts);
    return d;
  }

  /// A Q5_K inject projection dequantized to F32 rows on the host, so the
  /// fused F32 inject kernels keep their pass-width-independent sums.
  DeviceTensor UploadDequantF32(const TensorRef& t,
                                DequantizeRowFn dequantize) {
    DeviceTensor d;
    const std::size_t rows = t.rows * t.experts;
    const std::size_t count = t.cols * rows;
    void* f32 = nullptr;
    if (hipMalloc(&f32, count * sizeof(float) + kTailMargin) != hipSuccess) {
      Fail("hipMalloc failed for " + std::string(t.name));
      return d;
    }
    allocations.push_back(f32);
    bytes += count * sizeof(float) + kTailMargin;
    std::vector<float> host(count);
    const std::size_t src_row = RowBytes(t.type, t.cols);
    for (std::size_t r = 0; r < rows; ++r) {
      dequantize(static_cast<const std::uint8_t*>(t.data) + r * src_row,
                 host.data() + r * t.cols, t.cols);
    }
    if (hipMemcpy(f32, host.data(), count * sizeof(float),
                  hipMemcpyHostToDevice) != hipSuccess) {
      Fail("upload failed for " + std::string(t.name));
      return d;
    }
    (void)hipMemset(static_cast<std::uint8_t*>(f32) + count * sizeof(float), 0,
                    kTailMargin);
    d.data = f32;
    d.type = core::GgmlType::kF32;
    d.cols = static_cast<std::uint32_t>(t.cols);
    d.rows = static_cast<std::uint32_t>(t.rows);
    d.experts = static_cast<std::uint32_t>(t.experts);
    return d;
  }

  /// Copies a plain F32 host buffer (loop adapter overlay) to the device.
  const float* CopyHostF32(std::span<const float> host, const char* name) {
    if (host.empty() || !ok) {
      return nullptr;
    }
    void* ptr = nullptr;
    const std::size_t size = host.size() * sizeof(float);
    if (hipMalloc(&ptr, size + kTailMargin) != hipSuccess) {
      Fail(std::string("hipMalloc failed for loop adapter ") + name);
      return nullptr;
    }
    allocations.push_back(ptr);
    bytes += size + kTailMargin;
    if (hipMemcpy(ptr, host.data(), size, hipMemcpyHostToDevice) !=
        hipSuccess) {
      Fail(std::string("upload failed for loop adapter ") + name);
      return nullptr;
    }
    (void)hipMemset(static_cast<std::uint8_t*>(ptr) + size, 0, kTailMargin);
    return static_cast<const float*>(ptr);
  }

  /// One loop overlay tensor: [rows][cols] row-major F32.
  DeviceTensor CopyHostTensor(std::span<const float> host, std::uint32_t rows,
                              std::uint32_t cols, const char* name) {
    DeviceTensor d;
    d.data =
        const_cast<void*>(static_cast<const void*>(CopyHostF32(host, name)));
    d.type = core::GgmlType::kF32;
    d.rows = rows;
    d.cols = cols;
    return d;
  }

  DeviceLoopLora CopyLoopLora(const std::optional<LoopAdapter::LoopLora>& l,
                              const char* name) {
    DeviceLoopLora d;
    if (!l || l->a.empty()) {
      return d;
    }
    d.a = CopyHostTensor(l->a, LoopAdapter::kLoraRank, l->in, name);
    d.b = CopyHostTensor(l->b, l->out, LoopAdapter::kLoraRank, name);
    d.gates = l->gates.empty() ? nullptr : CopyHostF32(l->gates, name);
    return d;
  }

  DeviceLoopLayer CopyLoopLayer(const LoopAdapter::LayerLoras& l) {
    DeviceLoopLayer d;
    d.in_qkv = CopyLoopLora(l.in_qkv, "in_qkv");
    d.in_z = CopyLoopLora(l.in_z, "in_z");
    d.in_a = CopyLoopLora(l.in_a, "in_a");
    d.in_b = CopyLoopLora(l.in_b, "in_b");
    d.out_proj = CopyLoopLora(l.out_proj, "out_proj");
    d.q = CopyLoopLora(l.q, "q");
    d.k = CopyLoopLora(l.k, "k");
    d.v = CopyLoopLora(l.v, "v");
    d.o = CopyLoopLora(l.o, "o");
    d.router = CopyLoopLora(l.router, "router");
    d.shexp_gate = CopyLoopLora(l.shexp_gate, "shexp_gate");
    d.shexp_up = CopyLoopLora(l.shexp_up, "shexp_up");
    d.shexp_down = CopyLoopLora(l.shexp_down, "shexp_down");
    return d;
  }

  /// Uploads the whole loop overlay; null when the adapter is inactive
  /// (pass 0 alone is the stock forward). `hc_dim` is the trunk's.
  std::unique_ptr<DeviceLoop> LoopOverlay(const LoopAdapter& loop,
                                          std::uint32_t hc_dim) {
    if (!ok || !loop.Active()) {
      return nullptr;
    }
    std::unique_ptr<DeviceLoop> d(new DeviceLoop());
    d->passes = loop.Passes();
    d->core_start = loop.CoreStart();
    d->s_hat_rms_match = loop.S_hatRmsMatch() ? 1U : 0U;
    d->delta_rms_match = loop.DeltaRmsMatch() ? 1U : 0U;
    d->hc_dim = hc_dim;
    d->entry.norm_s = CopyHostTensor(loop.entry.norm_s, 1, hc_dim, "norm_s");
    d->entry.norm_a = CopyHostTensor(loop.entry.norm_a, 1, hc_dim, "norm_a");
    d->entry.a = CopyHostTensor(loop.entry.a, 128, 2 * hc_dim, "entry_a");
    d->entry.b = CopyHostTensor(loop.entry.b, hc_dim, 128, "entry_b");
    d->entry.gs = CopyHostF32(loop.entry_gs, "entry_gs");
    d->entry.gm = CopyHostF32(loop.entry_gm, "entry_gm");
    for (std::uint32_t i = 0; i < LoopAdapter::kCoreSteps; ++i) {
      if (!loop.mixers[i].norm.empty()) {
        d->mixers[i].norm =
            CopyHostTensor(loop.mixers[i].norm, 1, hc_dim, "mixer_norm");
        d->mixers[i].a = CopyHostTensor(loop.mixers[i].a, 128, hc_dim, "mix_a");
        d->mixers[i].b = CopyHostTensor(loop.mixers[i].b, hc_dim, 128, "mix_b");
      }
      d->core[i] = CopyLoopLayer(loop.core[i]);
      if (!ok) {
        return nullptr;
      }
    }
    for (std::uint32_t i = 0; i < LoopAdapter::kCodaLayers; ++i) {
      d->coda[i] = CopyLoopLayer(loop.coda[i]);
    }
    d->mixer_g = CopyHostF32(loop.mixer_g, "mixer_g");
    d->mixer_dk = CopyHostF32(loop.mixer_dk, "mixer_dk");
    return d;
  }

  /// Uploads the Loop4-HC v3.0 overlay (bridges only; the trunk runs
  /// stock). Null when inactive.
  std::unique_ptr<DeviceLoop4> Loop4Overlay(const Loop4Hc& loop,
                                            std::uint32_t hc_dim,
                                            std::uint32_t hidden,
                                            std::uint32_t hc) {
    if (!ok || !loop.Active()) {
      return nullptr;
    }
    std::unique_ptr<DeviceLoop4> d(new DeviceLoop4());
    d->prompt_split = loop.PromptSplit() ? 1U : 0U;
    d->mixer_steps = loop.MixerSteps();
    const auto bridge = [&](const Loop4Hc::Bridge& src,
                            DeviceLoop4Bridge* dst) {
      dst->q_proj = CopyHostTensor(src.q_proj, hc * hidden, 64, "l4_q_proj");
      dst->k_proj = CopyHostTensor(src.k_proj, hc * hidden, 64, "l4_k_proj");
      const std::uint32_t cols = src.norm2.empty() ? hc_dim : 2 * hc_dim;
      dst->a = CopyHostTensor(src.a, 128, cols, "l4_a");
      dst->b = CopyHostTensor(src.b, hc_dim, 128, "l4_b");
      dst->norm = CopyHostTensor(src.norm, 1, hc * hidden, "l4_norm");
      if (!src.norm2.empty()) {
        dst->norm2 = CopyHostTensor(src.norm2, 1, hc * hidden, "l4_norm2");
      }
      dst->q_horizon = CopyHostF32(src.q_horizon, "l4_q_horizon");
      dst->slot_bias = CopyHostF32(src.slot_bias, "l4_slot_bias");
      dst->gate1 = CopyHostF32(src.gate1, "l4_gate1");
      dst->gate2 = CopyHostF32(src.gate2, "l4_gate2");
    };
    bridge(loop.entry, &d->entry);
    for (std::uint32_t i = 0; i < 4; ++i) {
      bridge(loop.mixers[i], &d->mixers[i]);
    }
    if (!ok) {
      return nullptr;
    }
    return d;
  }

  /// A Q6_K/Q5_K matrix (the output head or embedding of unsloth UD-IQ4_XS,
  /// or routed expert down matrices) re-encoded as Q8_0 on the host, so it
  /// runs on the tuned Q8_0 dense/routed tier instead of a path the HIP
  /// kernels do not have.
  DeviceTensor CopyKQuantAsQ8_0(const TensorRef& t, std::size_t src_row,
                                DequantizeRowFn dequantize) {
    DeviceTensor d;
    if (t.empty() || !ok) {
      return d;
    }
    if (t.cols % 256 != 0) {
      Fail(std::string(t.name) + " has an unsupported shape");
      return d;
    }
    const std::size_t dst_row = t.cols / 32 * 34;
    const std::size_t matrix = dst_row * t.rows;
    const std::size_t size = matrix * t.experts;
    void* ptr = nullptr;
    if (hipMalloc(&ptr, size + kTailMargin) != hipSuccess) {
      Fail("hipMalloc failed for " + std::string(t.name));
      return d;
    }
    allocations.push_back(ptr);
    bytes += size + kTailMargin;
    const auto* src = static_cast<const std::uint8_t*>(t.data);
    constexpr std::size_t kChunkRows = 16384;
    std::vector<std::uint8_t> host(kChunkRows * dst_row);
    const std::size_t workers =
        std::max<std::size_t>(1, std::thread::hardware_concurrency());
    for (std::size_t e = 0; e < t.experts; ++e) {
      const auto* e_src = src + e * t.rows * src_row;
      const std::size_t e_dst = e * matrix;
      for (std::size_t r0 = 0; r0 < t.rows; r0 += kChunkRows) {
        const std::size_t rows = std::min<std::size_t>(kChunkRows, t.rows - r0);
        const std::size_t per = (rows + workers - 1) / workers;
        std::vector<std::jthread> pool;
        for (std::size_t w = 0; w < workers && w * per < rows; ++w) {
          const std::size_t begin = w * per;
          const std::size_t count = std::min(per, rows - begin);
          pool.emplace_back([&, begin, count] {
            RowsToQ8_0(e_src + (r0 + begin) * src_row,
                       host.data() + begin * dst_row, count, t.cols, src_row,
                       dequantize);
          });
        }
        pool.clear();
        if (hipMemcpy(static_cast<std::uint8_t*>(ptr) + e_dst + r0 * dst_row,
                      host.data(), rows * dst_row,
                      hipMemcpyHostToDevice) != hipSuccess) {
          Fail("upload failed for " + std::string(t.name));
          return d;
        }
      }
    }
    (void)hipMemset(static_cast<std::uint8_t*>(ptr) + size, 0, kTailMargin);
    d.data = ptr;
    d.type = core::GgmlType::kQ8_0;
    d.cols = static_cast<std::uint32_t>(t.cols);
    d.rows = static_cast<std::uint32_t>(t.rows);
    d.experts = static_cast<std::uint32_t>(t.experts);
    max_q8_cols = std::max<std::size_t>(max_q8_cols, t.cols);
    return d;
  }

  // GGUF packs [fc_embedding | fc_hidden] across each row. Split on a
  // quantization-block boundary without dequantizing or changing any weight.
  void SplitMtpProjection(const TensorRef& t, DeviceTensor& embedding,
                          DeviceTensor& hidden) {
    if (t.empty() || !ok)
      return;
    const auto combined = DenseCopy(t);
    if (!ok || !stager.Finish(error)) {
      Fail("MTP projection upload failed");
      return;
    }
    const std::size_t row_bytes = RowBytes(combined.type, combined.cols / 2);
    const std::size_t part_bytes = row_bytes * t.rows;
    if (row_bytes == 0 ||
        row_bytes * 2 != RowBytes(combined.type, combined.cols)) {
      Fail("MTP projection split is not block-aligned");
      return;
    }
    const std::size_t combined_bytes = RowBytes(combined.type, combined.cols) *
                                       combined.rows * combined.experts;
    for (std::uint32_t part = 0; part < 2; ++part) {
      auto& dst = part == 0 ? embedding : hidden;
      dst = combined;
      dst.cols /= 2;
      if (hipMalloc(&dst.data, part_bytes + kTailMargin) != hipSuccess) {
        Fail("MTP split projection allocation failed");
        return;
      }
      allocations.push_back(dst.data);
      bytes += part_bytes + kTailMargin;
      const auto* src =
          static_cast<const std::uint8_t*>(combined.data) + part * row_bytes;
      if (hipMemcpy2D(dst.data, row_bytes, src, 2 * row_bytes, row_bytes,
                      t.rows, hipMemcpyDeviceToDevice) != hipSuccess ||
          hipMemset(static_cast<std::uint8_t*>(dst.data) + part_bytes, 0,
                    kTailMargin) != hipSuccess) {
        Fail("MTP split projection copy failed");
        return;
      }
    }
    std::erase(allocations, combined.data);
    (void)hipFree(combined.data);
    bytes -= combined_bytes + kTailMargin;
  }

  /// Uploads matrices of one type stacked along rows; every input shares
  /// `cols`. An F32 stack (router logits, GDN alpha/beta: the only
  /// unquantized projections) is narrowed to F16, which the wide-batch GEMM
  /// tier runs at speed. A Q8_0 stack merges projections of one input into
  /// a single decode GEMV, unless `expand_q8` asks for the F32 stack's F16
  /// route over its dequantized values.
  DeviceTensor Stack(std::initializer_list<const TensorRef*> parts,
                     bool expand_q8 = false) {
    DeviceTensor d;
    if (!ok) {
      return d;
    }
    std::size_t rows = 0;
    std::size_t size = 0;
    const core::GgmlType type = (*parts.begin())->type;
    for (const TensorRef* t : parts) {
      if (t->empty() || t->type != type || t->cols != (*parts.begin())->cols ||
          (type != core::GgmlType::kF32 && type != core::GgmlType::kQ8_0)) {
        Fail("stacked upload needs F32 or Q8_0 tensors of one shape");
        return d;
      }
      rows += t->rows;
      size += t->SizeBytes();
    }
    void* ptr = nullptr;
    if (hipMalloc(&ptr, size + kTailMargin) != hipSuccess) {
      Fail("hipMalloc failed for stacked tensor");
      return d;
    }
    allocations.push_back(ptr);
    bytes += size + kTailMargin;
    std::size_t offset = 0;
    for (const TensorRef* t : parts) {
      if (!stager.Copy(shard_base + t->shard, t->file_offset, t->SizeBytes(),
                       static_cast<std::uint8_t*>(ptr) + offset, error)) {
        Fail("upload failed for " + std::string(t->name));
        return d;
      }
      offset += t->SizeBytes();
    }
    if (type == core::GgmlType::kQ8_0 && !expand_q8) {
      (void)hipMemsetAsync(static_cast<std::uint8_t*>(ptr) + size, 0,
                           kTailMargin, nullptr);
      d.data = ptr;
      d.type = type;
      d.cols = static_cast<std::uint32_t>((*parts.begin())->cols);
      d.rows = static_cast<std::uint32_t>(rows);
      max_q8_cols = std::max<std::size_t>(max_q8_cols, d.cols);
      return d;
    }
    void* f32 = ptr;
    std::size_t f32_bytes = size;
    if (type == core::GgmlType::kQ8_0) {
      const std::size_t elements = rows * (*parts.begin())->cols;
      f32_bytes = elements * sizeof(float);
      if (hipMalloc(&f32, f32_bytes + kTailMargin) != hipSuccess) {
        Fail("stacked tensor allocation failed");
        return d;
      }
      allocations.push_back(f32);
      bytes += f32_bytes + kTailMargin;
      conversions.push_back({ptr, f32, elements, true, size});
    }
    const std::size_t count = f32_bytes / sizeof(float);
    void* half = nullptr;
    if (hipMalloc(&half, count * sizeof(std::uint16_t) + kTailMargin) !=
        hipSuccess) {
      Fail("hipMalloc failed for stacked tensor");
      return d;
    }
    allocations.push_back(half);
    bytes += count * sizeof(std::uint16_t) + kTailMargin;
    // Keep the small F32 stacks until the disk pipeline drains. Converting
    // each router immediately would serialize every layer's uploads.
    conversions.push_back({f32, half, count, false, f32_bytes});
    (void)hipMemsetAsync(static_cast<std::uint8_t*>(half) + count * 2, 0,
                         kTailMargin, nullptr);
    d.data = half;
    d.type = core::GgmlType::kF16;
    d.cols = static_cast<std::uint32_t>((*parts.begin())->cols);
    d.rows = static_cast<std::uint32_t>(rows);
    max_half_cols = std::max<std::size_t>(max_half_cols, d.cols);
    return d;
  }

  DeviceMixer Mixer(const HcMixer& m) {
    return {Copy(m.norm), DenseCopy(m.down), DenseCopy(m.up),
            CopyF32(m.inject)};
  }

  /// Dense projections feed the Q8_0/GEMV tiers; the mixer and routed-expert
  /// kernels read Q5_K directly. Unsloth's Q5_K MTP block reaches Dense()
  /// through the small-GEMM fallback, which has no Q5_K type, so re-encode it.
  DeviceTensor DenseCopy(const TensorRef& t) {
    if (t.type == core::GgmlType::kQ4_K && t.cols % 256 == 0)
      return CopyKQuantAsQ8_0(t, t.cols / 256 * 144,
                              gufo::quant::DequantizeQ4_K);
    if (t.type == core::GgmlType::kQ5_K && t.cols % 256 == 0)
      return CopyKQuantAsQ8_0(t, t.cols / 256 * 176,
                              gufo::quant::DequantizeQ5_K);
    return Copy(t);
  }

  DeviceLayer Layer(const LayerWeights& l) {
    DeviceLayer d;
    d.linear = l.linear;
    d.hc_attn = Mixer(l.hc_attn);
    d.hc_ffn = Mixer(l.hc_ffn);
    // Projections of one input are stacked into one Q8_0 GEMV where the
    // quantization allows; otherwise they stay separate.
    const auto stackable = [](std::initializer_list<const TensorRef*> parts) {
      for (const TensorRef* t : parts) {
        if (t->empty() || t->type != core::GgmlType::kQ8_0 ||
            t->cols != (*parts.begin())->cols) {
          return false;
        }
      }
      return true;
    };
    if (l.linear && stackable({&l.ssm_qkv, &l.ssm_gate})) {
      d.ssm_in = Stack({&l.ssm_qkv, &l.ssm_gate});
    } else {
      d.ssm_qkv = DenseCopy(l.ssm_qkv);
      d.ssm_gate = DenseCopy(l.ssm_gate);
    }
    d.ssm_conv1d = Copy(l.ssm_conv1d);
    if (l.linear) {
      d.ssm_alpha_beta = Stack({&l.ssm_alpha, &l.ssm_beta}, true);
    }
    d.ssm_dt = Copy(l.ssm_dt);
    d.ssm_a = Copy(l.ssm_a);
    d.ssm_norm = Copy(l.ssm_norm);
    d.ssm_out = Copy(l.ssm_out);
    if (!l.linear && stackable({&l.attn_q, &l.attn_k, &l.attn_v})) {
      d.attn_qkv = Stack({&l.attn_q, &l.attn_k, &l.attn_v});
    } else {
      d.attn_q = DenseCopy(l.attn_q);
      d.attn_k = DenseCopy(l.attn_k);
      d.attn_v = DenseCopy(l.attn_v);
    }
    d.attn_out = DenseCopy(l.attn_out);
    d.attn_q_norm = Copy(l.attn_q_norm);
    d.attn_k_norm = Copy(l.attn_k_norm);
    d.indexer_q = Copy(l.indexer_q);
    d.indexer_k = Copy(l.indexer_k);
    d.indexer_q_norm = Copy(l.indexer_q_norm);
    d.indexer_k_norm = Copy(l.indexer_k_norm);
    d.ple_key = Copy(l.ple_key);
    d.ple_value = Copy(l.ple_value);
    d.ple_norm_key = Copy(l.ple_norm_key);
    d.ple_norm_query = Copy(l.ple_norm_query);
    d.ple_norm_conv = Copy(l.ple_norm_conv);
    // PleConv reads f32(); Qwen4 GGUFs store this tensor as F16.
    d.ple_conv1d = l.ple_conv1d.type == core::GgmlType::kF16
                       ? UploadWidened(l.ple_conv1d)
                       : Copy(l.ple_conv1d);
    d.router = Stack({&l.router, &l.shexp_gate_inp});
    if (!defer_experts) {
      Experts(l, d);
    }
    d.shexp_gate = DenseCopy(l.shexp_gate);
    d.shexp_up = DenseCopy(l.shexp_up);
    d.shexp_down = DenseCopy(l.shexp_down);
    d.nextn_enorm = Copy(l.nextn_enorm);
    d.nextn_hnorm = Copy(l.nextn_hnorm);
    SplitMtpProjection(l.nextn_eh_proj, d.nextn_fc_embedding,
                       d.nextn_fc_hidden);
    d.nextn_head = Mixer(l.nextn_head);
    return d;
  }

  void Experts(const LayerWeights& l, DeviceLayer& d) {
    d.ffn_gate_exps = Copy(l.ffn_gate_exps);
    d.ffn_up_exps = Copy(l.ffn_up_exps);
    d.ffn_down_exps = Copy(l.ffn_down_exps);
  }
};

}  // namespace

DeviceModel::~DeviceModel() {
  for (void* p : allocations_) {
    (void)hipFree(p);
  }
}

bool DeviceModel::SetDraftVocab(std::uint32_t prefix_rows,
                                std::vector<std::int32_t> specials,
                                std::string* error_msg) {
  const auto fail = [&](const std::string& message) {
    if (error_msg != nullptr)
      *error_msg = message;
    return false;
  };
  if (output_.empty() || output_.rows == 0 || output_bytes_ % output_.rows != 0)
    return fail("draft vocabulary needs a row-addressable output head");
  if (prefix_rows == 0 || prefix_rows >= output_.rows)
    return fail("draft vocabulary prefix must leave rows out");
  for (const auto id : specials) {
    if (id < static_cast<std::int32_t>(prefix_rows) ||
        static_cast<std::uint32_t>(id) >= output_.rows)
      return fail("draft special tokens must lie above the prefix");
  }
  // The prefix is the head's own leading rows: no copy.
  draft_output_ = output_;
  draft_output_.rows = prefix_rows;
  draft_specials_ = std::move(specials);
  return true;
}

void WidenBF16(const std::uint16_t* src, float* dst,
               std::size_t count) noexcept {
  for (std::size_t i = 0; i < count; ++i) {
    const std::uint32_t bits = static_cast<std::uint32_t>(src[i]) << 16;
    std::memcpy(dst + i, &bits, sizeof(float));
  }
}

std::unique_ptr<DeviceModel> DeviceModel::Upload(
    const ModelWeights& w, const core::GgufReader& reader,
    const MtpWeights* mtp, const core::GgufReader* mtp_reader,
    const LoopAdapter* loop, std::string* error_msg, const Loop4Hc* loop4
#ifdef GUFO_NPU
    ,
    std::shared_ptr<npu::ServerPrefill> prefill
#endif
) {
  // The CPU reference also reads Q6_K, but the production embedding and
  // dense kernels do not. Reject it before allocating device weights; the
  // embedding and output head are re-encoded as Q8_0 instead. Routed Q6_K
  // downs are read natively by the expert kernels (layer_supported below).
  const auto supported = [&](const TensorRef& t) {
    if (t.type != core::GgmlType::kQ6_K || &t == &w.token_embd ||
        &t == &w.output)
      return true;
    if (error_msg != nullptr)
      *error_msg = "unsupported HIP tensor format Q6_K: " + std::string(t.name);
    return false;
  };
  const auto layer_supported = [&](const LayerWeights& l) {
    // Routed Q6_K downs go to the device as stored; the expert kernels
    // decode them natively.
    return supported(l.ffn_gate_exps) && supported(l.ffn_up_exps) &&
           (l.ffn_down_exps.type == core::GgmlType::kQ6_K ||
            supported(l.ffn_down_exps));
  };
  if (!supported(w.token_embd) || !supported(w.output) ||
      !std::all_of(w.layers.begin(), w.layers.end(), layer_supported) ||
      (mtp != nullptr && !layer_supported(mtp->block))) {
    return nullptr;
  }
  std::unique_ptr<DeviceModel> m(new DeviceModel());
  m->config_ = w.config;
#ifdef GUFO_NPU
  // Stage before GPU uploads. Only a successfully started authorized service
  // can be injected; direct model callers default to no capability. A staging
  // failure disables the NPU lane only: the GPU path still loads the model.
  // Only the linear-z and shared-expert lanes have call sites; the query/gate
  // plan would be staged and made resident without ever being dispatched.
  // Qwen4 reuses the pinned K=2560 kernel with its K=2048 rows zero-padded.
  const bool npu_shapes =
      w.config.full_attention_interval == 4 &&
      ((w.config.hidden_size == 2560 && w.config.SsmConvChannels() == 10240 &&
        w.config.SsmValueDim() == 6144) ||
       (w.config.hidden_size == 2048 && w.config.SsmConvChannels() == 8192 &&
        w.config.SsmValueDim() == 4096));
  std::vector<std::shared_ptr<const npu::LinearZWeights>> z;
  std::vector<std::shared_ptr<const npu::ProjectionWeights>> shared;
  if (prefill && prefill->ready() && npu_shapes) {
    try {
      z.resize(w.layers.size());
      shared.resize(w.layers.size());
      const auto matrix = [](const TensorRef& t) {
        return npu::Q8Matrix{
            t.type,
            t.rows,
            t.cols,
            {static_cast<const std::byte*>(t.data), t.SizeBytes()}};
      };
      // Qwen4's 2048-wide K pays 25% padding on the 2560-wide kernel and is
      // slower per row than Flash-Next; two slices are fully hidden behind the
      // GPU prefix, while more slices idle the GPU (docs/npu.md).
      const unsigned slices =
          w.config.hidden_size == 2048 && !prefill->knobs().slices_explicit
              ? std::min(prefill->knobs().slices, 2U)
              : prefill->knobs().slices;
      for (std::size_t i = 0; i < w.layers.size(); ++i) {
        const auto& l = w.layers[i];
        // Validate metadata before constructing any byte span/SizeBytes.
        if (!l.linear || l.ssm_qkv.experts != 1 || l.ssm_gate.experts != 1 ||
            l.ssm_qkv.empty() || l.ssm_gate.empty() ||
            l.ssm_qkv.type != core::GgmlType::kQ8_0 ||
            l.ssm_gate.type != core::GgmlType::kQ8_0 ||
            l.ssm_qkv.cols != w.config.hidden_size ||
            l.ssm_gate.cols != w.config.hidden_size ||
            l.ssm_qkv.rows != w.config.SsmConvChannels() ||
            l.ssm_gate.rows != w.config.SsmValueDim())
          continue;
        z[i] =
            npu::PrepareLinearZ(matrix(l.ssm_qkv), matrix(l.ssm_gate), slices);
      }
      const auto q8 = [](const TensorRef& t, unsigned rows) {
        return !t.empty() && t.experts == 1 &&
               t.type == core::GgmlType::kQ8_0 && t.cols == npu::kK &&
               t.rows == rows;
      };
      for (std::size_t i = 0; i < w.layers.size(); ++i) {
        const auto& l = w.layers[i];
        if (w.config.shared_expert_ff > 0 &&
            w.config.shared_expert_ff <= 1024 &&
            w.config.shared_expert_ff % 32 == 0 &&
            q8(l.shexp_gate, w.config.shared_expert_ff) &&
            q8(l.shexp_up, w.config.shared_expert_ff) &&
            !l.shexp_down.empty() && l.shexp_down.experts == 1 &&
            l.shexp_down.type == core::GgmlType::kQ8_0 &&
            l.shexp_down.rows == 2560 &&
            l.shexp_down.cols == w.config.shared_expert_ff)
          shared[i] =
              npu::PrepareSharedExpert(matrix(l.shexp_gate), matrix(l.shexp_up),
                                       prefill->knobs().shared_expert);
      }
      for (const auto& weights : z)
        if (weights)
          for (const auto& b : weights->b)
            prefill->session().PrepareWeight(std::as_bytes(std::span(b)));
      for (const auto& weights : shared)
        if (weights)
          for (const auto& b : weights->b)
            prefill->session().PrepareWeight(std::as_bytes(std::span(b)));
      server::Logger::Info(
          "npu",
          "linear-z qualified layers=" +
              std::to_string(std::count_if(
                  z.begin(), z.end(), [](const auto& p) { return bool(p); })) +
              "; slices=" + std::to_string(slices) +
              "; shared gate/up qualified layers=" +
              std::to_string(
                  std::count_if(shared.begin(), shared.end(),
                                [](const auto& p) { return bool(p); })) +
              "; other weight shapes and non-full prefill use GPU "
              "fallback");
      m->npu_prefill_ = std::move(prefill);
    } catch (const std::exception& e) {
      z.clear();
      shared.clear();
      prefill->Reject(e.what());
      server::Logger::Warn("npu", std::string("linear-z staging failed (") +
                                      e.what() +
                                      "); falling back to the GPU "
                                      "path");
    }
  } else if (prefill && prefill->ready()) {
    server::Logger::Warn("npu",
                         "model shape not qualified for linear-z; "
                         "falling back to the GPU path");
  }
#endif
  const auto regions = reader.GetMappedRegions();
  std::vector<core::GgufMappedRegion> shards(regions.begin(), regions.end());
  const auto shard_count = static_cast<std::uint32_t>(shards.size());
  if (mtp != nullptr) {
    if (mtp_reader == nullptr) {
      if (error_msg)
        *error_msg = "MTP weights require their bound reader";
      return nullptr;
    }
    const auto extra = mtp_reader->GetMappedRegions();
    shards.insert(shards.end(), extra.begin(), extra.end());
  }
  auto stager = hip::WeightUpload::Create(shards, error_msg);
  if (!stager) {
    return nullptr;
  }
  std::vector<Conversion> conversions;
  Uploader up{*stager,           conversions,     m->allocations_, m->bytes_,
              m->max_half_cols_, m->max_q8_cols_, error_msg};
  const auto head = [&](const TensorRef& t) {
    if (t.type == core::GgmlType::kQ6_K)
      return up.CopyKQuantAsQ8_0(t, t.cols / 256 * 210,
                                 gufo::quant::DequantizeQ6_K);
    if (t.type == core::GgmlType::kQ5_K)
      return up.CopyKQuantAsQ8_0(t, t.cols / 256 * 176,
                                 gufo::quant::DequantizeQ5_K);
    if (t.type == core::GgmlType::kIQ4_NL)
      return up.CopyKQuantAsQ8_0(t, t.cols / 32 * 18,
                                 gufo::quant::DequantizeIQ4_NL);
    return up.Copy(t);
  };
  // Tuning::hot_first_upload: allocation order decides placement. Once most
  // of the GPU memory is taken, later allocations get slower memory (up to
  // ~20% lower GEMV bandwidth at the tail on gfx1151 under Windows).
  // Everything read in full on every token goes first: the output head,
  // then every dense projection (target and MTP). The routed experts follow
  // (each byte is read by a few percent of tokens), and the token embedding,
  // a row gather, comes last.
  const bool hot_first = platform::PlatformTuning().hot_first_upload;
  const bool tied = w.output.data == w.token_embd.data;
  if (tied || !hot_first) {
    m->token_embd_ = head(w.token_embd);
  }
  m->output_ = tied ? m->token_embd_ : head(w.output);
  m->hc_head_ = up.Mixer(w.hc_head);
  up.defer_experts = hot_first;
  m->layers_.reserve(w.layers.size());
  for (const auto& l : w.layers) {
    m->layers_.push_back(up.Layer(l));
#ifdef GUFO_NPU
    if (m->layers_.size() <= z.size()) {
      m->layers_.back().npu_z = std::move(z[m->layers_.size() - 1]);
      m->layers_.back().npu_shared = std::move(shared[m->layers_.size() - 1]);
    }
#endif
    if (!up.ok) {
      return nullptr;
    }
  }
  if (mtp != nullptr) {
    // The sidecar has its own shard index; reuse the target's readers and
    // staging pool.
    up.shard_base = shard_count;
    m->mtp_ = up.Layer(mtp->block);
    m->has_mtp_ = true;
    up.shard_base = 0;
  }
  if (loop4 != nullptr) {
    // Loop4-HC v3.0: DeviceLoop carries the pass geometry the session and
    // snapshot code share, plus the bridge set the executor reads.
    m->loop_.reset(new DeviceLoop());
    m->loop_->passes = loop4->Passes();
    m->loop_->core_start = loop4->CoreStart();
    m->loop_->hc_dim = w.config.HcDim();
    m->loop_->loop4 = up.Loop4Overlay(*loop4, w.config.HcDim(),
                                      w.config.hidden_size, w.config.hc_count);
    if (!up.ok) {
      return nullptr;
    }
  } else if (loop != nullptr) {
    m->loop_ = up.LoopOverlay(*loop, w.config.HcDim());
    if (!up.ok) {
      return nullptr;
    }
  }
  if (hot_first) {
    for (std::size_t i = 0; i < w.layers.size() && up.ok; ++i) {
      up.Experts(w.layers[i], m->layers_[i]);
    }
    if (mtp != nullptr && up.ok) {
      up.shard_base = shard_count;
      up.Experts(mtp->block, m->mtp_);
      up.shard_base = 0;
    }
    if (!tied) {
      m->token_embd_ = head(w.token_embd);
    }
  }
  if (!up.ok || !stager->Finish(error_msg)) {
    return nullptr;
  }
  // A Q5_K/Q6_K/IQ4_NL output is re-encoded to Q8_0 above, so the draft
  // table's row stride must come from the resident tensor, not the source.
  m->output_bytes_ =
      RowBytes(m->output_.type, m->output_.cols) * m->output_.rows;
  for (const auto& c : conversions) {
    if (c.expand_q8) {
      ExpandQ8_0(c.source, static_cast<float*>(c.destination), c.count,
                 nullptr);
    } else {
      NarrowActivations(static_cast<const float*>(c.source), c.destination,
                        false, c.count, nullptr);
    }
  }
  const auto status = hipDeviceSynchronize();
  if (status != hipSuccess) {
    if (error_msg != nullptr) {
      *error_msg =
          "weight conversion failed: " + std::string(hipGetErrorString(status));
    }
    return nullptr;
  }
  for (const auto& c : conversions) {
    std::erase(m->allocations_, c.source);
    (void)hipFree(c.source);
    m->bytes_ -= c.source_bytes + kTailMargin;
  }

  // Q4_1 decode copies: requantize hot decode matrices so the decode GEMV
  // reads 20 instead of 34 bytes per 32 elements. Opt-in "off"; default
  // "balanced" copies the small dense stack + shared expert;
  // GUFO_DECODE_COPY=q2 uses 2-bit copies for the dense stack (lm_head
  // stays Q4_1). attn_out and the hyper-connection mixers are on by
  // default too: +0.5 GiB, +1% AR, and the changed trunk numerics double
  // MTP acceptance at depth (bench 2048/128 d16k, 44 -> 95 tok/s,
  // Nov 2026).
  // Q8_0 weights stay resident and serve prefill and wide batches, so copies
  // only add memory.
  {
    const std::string mode = getenv("GUFO_DECODE_COPY") != nullptr
                                 ? getenv("GUFO_DECODE_COPY")
                                 : "balanced";
    if (mode == "off") {
      fprintf(stderr, "decode Q4_1 copies: off\n");
    } else {
      // Qwen4's MTP draft alignment is sensitive to requantization noise:
      // bisect 2026-12-21 (bench 2048/128 d0, MTP) measured acceptance
      // 62% -> 79% with attn_out Q4_1 (+13% tg), but 57% with ssm_out and
      // 67% with attn_out+hc combined, so Qwen4 defaults to attn_out only.
      const bool qwen4 =
          w.config.hidden_size == 2048 && w.config.hc_low_rank == 256;
      std::string classes =
          getenv("GUFO_DECODE_COPY_CLASSES") != nullptr
              ? getenv("GUFO_DECODE_COPY_CLASSES")
              : (qwen4 ? "ssm_in,attn_qkv,shexp,lm_head,attn_out"
                       : "ssm_in,ssm_out,attn_qkv,shexp,lm_head,"
                         "attn_out,hc");
      // shortcut: q2 covers only plain dense projections; gated/HC decode
      // paths have no Q2_K route, so they stay on their original weights
      const bool q2_on = mode == "q2";
      const auto wants = [&classes](const char* cls) {
        return classes.find(cls) != std::string::npos;
      };
      // Gates scale with the profile: these products reproduce the
      // flash-next constants (2560*6144 / 320*10240) exactly; Qwen4's dense
      // stack and HC mixers are smaller (2048*16*256 / 256*8192), and fixed
      // flash-next constants left its ssm_out, attn_out and HC mixers on
      // Q8_0 for decode.
      const std::size_t kMinElements =
          std::size_t{w.config.hidden_size} * w.config.AttentionQDim();
      const std::size_t kHcElements =
          std::size_t{w.config.hc_low_rank} * w.config.HcDim();
      constexpr std::size_t kBlkBytes = 20;    // Q4_1
      constexpr std::size_t kBlkBytesQ2 = 84;  // Q2_K
      std::size_t copied = 0;
      const auto add = [&](DeviceTensor& t, std::size_t min_elements,
                           bool use_q2 = false) {
        if (t.type != core::GgmlType::kQ8_0 || t.data == nullptr ||
            t.cols % 32 != 0) {
          return;
        }
        const std::size_t rows = std::size_t{t.rows} * t.experts;
        const std::size_t block_elts = use_q2 ? 256 : 32;
        const std::size_t blocks = rows * t.cols / block_elts;
        if (rows * t.cols < min_elements || blocks == 0 ||
            rows * t.cols % block_elts != 0) {
          return;
        }
        const std::size_t blk_bytes = use_q2 ? kBlkBytesQ2 : kBlkBytes;
        void* copy = nullptr;
        if (hipMalloc(&copy, blocks * blk_bytes + kTailMargin) != hipSuccess) {
          return;
        }
        m->allocations_.push_back(copy);
        m->bytes_ += blocks * blk_bytes + kTailMargin;
        if (use_q2) {
          rocm::RequantQ8_0ToQ2_K(t.data, copy, blocks, nullptr);
        } else {
          rocm::RequantQ8_0ToQ4_1(t.data, copy, blocks, nullptr);
        }
        if (hipGetLastError() != hipSuccess) {
          (void)hipFree(copy);
          return;
        }
        t.decode_data = copy;
        t.decode_type = use_q2 ? core::GgmlType::kQ2_K : core::GgmlType::kQ4_1;
        copied += blocks * blk_bytes;
      };
      // Q2_K is lossy enough to loop greedy output on some projections, so
      // the q2 class set is bisectable via GUFO_Q2_CLASSES. Default excludes
      // attn_out and ssm_out: 2-bit noise compounds across classes and loops
      // greedy decode (bisected with temp-0 generations; ssm_in+attn_qkv
      // stayed clean while every set containing ssm_out looped).
      std::string q2_classes = getenv("GUFO_Q2_CLASSES") != nullptr
                                   ? getenv("GUFO_Q2_CLASSES")
                                   : "ssm_in,attn_qkv";
      const auto wants_q2 = [&q2_classes](const char* cls) {
        return q2_classes.find(cls) != std::string::npos;
      };
      const auto wants_layer = [&](DeviceLayer& l) {
        // Full 2-bit on all four projections is additive noise that loops
        // greedy output; classes outside GUFO_Q2_CLASSES fall back to Q4_1.
        const auto q2_or_default = [&](DeviceTensor& t, const char* cls) {
          if (q2_on && wants_q2(cls)) {
            add(t, kMinElements, true);
          } else if (wants(cls)) {
            add(t, kMinElements);
          }
        };
        q2_or_default(l.ssm_in, "ssm_in");
        q2_or_default(l.ssm_out, "ssm_out");
        q2_or_default(l.attn_qkv, "attn_qkv");
        q2_or_default(l.attn_out, "attn_out");
        if (wants("hc")) {
          for (DeviceMixer* mx : {&l.hc_attn, &l.hc_ffn}) {
            add(mx->down, kHcElements);
            add(mx->up, kHcElements);
          }
        }
        if (wants("shexp")) {
          add(l.shexp_up, 1);
          add(l.shexp_gate, 1);
          add(l.shexp_down, 1);
        }
      };
      for (auto& l : m->layers_) {
        wants_layer(l);
      }
      // The LM head is the largest single read of a decode token (644 MiB
      // Q8_0, 16% of an AR token at d0); a Q4_1 copy halves it. Numerics
      // change, so it stays its own class. Default on since Nov 2026: the
      // greedy probe stays coherent, AR +18% (BENCHMARKS.md) and MTP +4.8%
      // (bench 2048/128 d0, 48.8 -> 51.2 tok/s) with acceptance unharmed.
      // In q2 mode the LM head keeps its Q4_1 copy: logits are the most
      // quality-sensitive read — a Q2_K LM head (GUFO_LM_HEAD_Q2 probe,
      // Nov 2026) collapses greedy decode into loops immediately.
      if (wants("lm_head")) {
        add(m->output_, kMinElements);
      }
      const auto status = hipDeviceSynchronize();
      if (status != hipSuccess) {
        if (error_msg != nullptr) {
          *error_msg = "decode weight conversion failed: " +
                       std::string(hipGetErrorString(status));
        }
        return nullptr;
      }
      fprintf(stderr, "decode %s copies: %.2f GiB\n", q2_on ? "Q2_K" : "Q4_1",
              double(copied) / (1024.0 * 1024.0 * 1024.0));
    }
  }
  return m;
}

}  // namespace gufo::models::qwen38_flash_next::rocm
