// Row-invariance proof for the batch route: the >8-row kernel sequence that
// ForwardBatchImpl dispatches to (DenseBatch/HcMixBatch/MoeBatch/CombineBatch/
// GatedDenseBatch + the head's DenseBatch, batch.cpp:157-215, 696-828,
// 1248-1285) must reproduce the <=8-row decode route's bits for every row, at
// R = 1..16, against an R=1-per-row decode-route baseline (executor.cpp's
// Dense/HcMix/Combine/Moe/GatedDense decode branches). The batch route was
// built for exactly this (commit 2d0ad4417), but no test ran its composed
// sequence above 8 rows: this is Increment 0's gate before anything is wired
// to use the route for 9-16-row spans.
//
// Per R the test runs the engine's one-layer chain (combine -> mixer -> MoE ->
// combine -> head, the order batch.cpp:1248-1285 and executor.cpp use) twice
// over the same synthetic inputs: once as R independent one-row decode-route
// runs (the baseline), once as the batch route's own sequence (rows <= 8
// delegate to the decode route exactly as batch.cpp:163-165, 207-209, 719-720,
// 787-788 do; rows 9..16 take the *Batch branches). Every intermediate the
// next stage reads is compared row by row, bit for bit.
//
// The head uses the Flash-Next shape (Q8_0 output rows 8192 >= 8192, cols
// 2560): DenseBatch chunks it at 32 (batch.cpp:743-745), so rows 9..16 land
// in qfn_mmq_q8_0_dense_vec_preq's mul_mat_q8_decode_batch dispatch
// (mmq/mmvq.hip.cpp:695-710), the one Q8 kernel with no bit-test against the
// scalar GEMV. Rows 9..15 also exercise the 320x10240 HC down's exact-8 split
// plus remainder (batch.cpp:737-740) and, at row 16, its single 16-row call
// (mul_mat_vec_q8's two-wave eight-row arithmetic, mmvq.hip.cpp:666-677,
// 712-726).
//
// The decode baseline keeps the executor's own choices: the HC down takes the
// fused SiluScale GEMV when Tuning::fused_hc_down is on (executor.cpp:2366-
// 2384, a Windows default), the epilogue writes its Q8_1 mixed rows at decode
// widths (executor.cpp:2456-2462), and the routed gate/up reads those rows
// through ReadyQ8 (executor.cpp:2098-2104) while MoeBatch quantizes the raw
// rows (batch.cpp:803-807) - the comparison proves the two agree. The fused
// HcMixQ8Fused/HcCombine variants are pinned byte-identical to the separate
// kernels elsewhere (hc_mix_ops_test, n = 1..8), so the baseline models the
// separate sequence.
//
// A report-only check settles HcMixEpilogueVec4 against the scalar
// HcMixEpilogue (kernels.hip.cpp:283/312 pin Materialize around the stream
// sums; the Vec4 kernel at 364-367/394-397 does not): the solo tiled route
// uses Vec4 above 8 rows, so a mismatch there is another reason the tiled
// route cannot reuse decode bits. It never fails the test.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/core/platform/tuning.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/mmq/qfn_mmq.h"

namespace q = gufo::models::qwen38_flash_next::rocm;
namespace {

// Qwen3.8-Flash-Next geometry (config.hpp): hidden 2560, four streams, rank
// 320. The routed expert count is cut to 32 (the model's 512 only changes the
// ids range; every grouped kernel's per-(token, slot) arithmetic is the same)
// and the head's rows to the 8192 threshold (the model's vocab is 248320;
// mul_mat_q8_decode_batch computes each output row independently of the
// total). expert_ff/shared_ff and the HC shapes are the model's.
constexpr std::uint32_t kHidden = 2560;
constexpr std::uint32_t kStreams = 4;
constexpr std::uint32_t kHcDim = kStreams * kHidden;
constexpr std::uint32_t kRank = 320;
constexpr std::uint32_t kExperts = 32;
constexpr std::uint32_t kUsed = 10;
constexpr std::uint32_t kExpertFf = 640;
constexpr std::uint32_t kHeadRows = 8192;
constexpr float kEps = 1e-6F;
constexpr std::uint32_t kMaxR = 16;

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
  }
}

void RequireQ(int status, const char* operation) {
  if (status != 0)
    throw std::runtime_error(std::string(operation) + " failed");
}

std::uint32_t NextRandom(std::uint32_t* state) noexcept {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

std::vector<float> MakeValues(std::size_t count, std::uint32_t seed,
                              float scale) {
  std::vector<float> values(count);
  for (float& value : values) {
    value = scale *
            static_cast<float>(static_cast<int>(NextRandom(&seed) & 0xFFFFU) -
                               32768) /
            32768.0F;
  }
  return values;
}

/// Q8_0 rows [rows][cols] with small F16 scales (hc_route_ops_test's form).
std::vector<std::uint8_t> MakeQ8_0(std::size_t rows, std::size_t cols,
                                   std::uint32_t seed) {
  std::vector<std::uint8_t> weights(rows * cols / 32 * 34);
  for (std::size_t block = 0; block < weights.size() / 34; ++block) {
    const __half scale = __float2half_rn(
        static_cast<float>(1 + NextRandom(&seed) % 13) / 8192.0F);
    std::memcpy(weights.data() + block * 34, &scale, sizeof(scale));
    for (std::size_t j = 0; j < 32; ++j) {
      weights[block * 34 + 2 + j] = static_cast<std::uint8_t>(
          static_cast<int>(NextRandom(&seed) % 255) - 127);
    }
  }
  return weights;
}

/// Random Q4_K blocks with the real 6-bit scale/min packing
/// (routed_wmma_ops_test's form). k must be a multiple of 256.
std::vector<std::uint8_t> MakeQ4K(std::size_t experts, std::size_t m,
                                  std::size_t k, std::uint32_t seed) {
  std::vector<std::uint8_t> packed(experts * m * (k / 256) * 144);
  for (std::size_t b = 0; b < packed.size() / 144; ++b) {
    std::uint8_t* blk = packed.data() + b * 144;
    const __half d = __float2half(
        0.03F + 0.02F * static_cast<float>(NextRandom(&seed) % 1000) / 1000.0F);
    const __half dmin = __float2half(
        0.015F +
        0.01F * static_cast<float>(NextRandom(&seed) % 1000) / 1000.0F);
    std::memcpy(blk, &d, 2);
    std::memcpy(blk + 2, &dmin, 2);
    std::uint8_t sc[8], mn[8];
    for (int i = 0; i < 8; ++i) {
      sc[i] = static_cast<std::uint8_t>(NextRandom(&seed) % 64);
      mn[i] = static_cast<std::uint8_t>(NextRandom(&seed) % 64);
    }
    std::uint8_t* scales = blk + 4;
    for (int i = 0; i < 4; ++i) {
      scales[i] = static_cast<std::uint8_t>(sc[i] | ((sc[i + 4] >> 4) << 6));
      scales[i + 4] =
          static_cast<std::uint8_t>(mn[i] | ((mn[i + 4] >> 4) << 6));
      scales[i + 8] = static_cast<std::uint8_t>((sc[i + 4] & 0xF) |
                                                ((mn[i + 4] & 0xF) << 4));
    }
    std::uint8_t* qs = blk + 16;
    for (int i = 0; i < 128; ++i)
      qs[i] = static_cast<std::uint8_t>(NextRandom(&seed) & 0xFF);
  }
  return packed;
}

template<typename T>
class HipBuffer {
public:
  explicit HipBuffer(std::size_t count) : count_(count) {
    void* allocation = nullptr;
    CheckHip(hipMalloc(&allocation, count * sizeof(T)), "hipMalloc");
    data_ = static_cast<T*>(allocation);
  }
  ~HipBuffer() {
    if (data_ != nullptr)
      (void)hipFree(data_);
  }
  HipBuffer(const HipBuffer&) = delete;
  HipBuffer& operator=(const HipBuffer&) = delete;
  HipBuffer(HipBuffer&&) = delete;
  HipBuffer& operator=(HipBuffer&&) = delete;

  [[nodiscard]] T* get() noexcept { return data_; }
  [[nodiscard]] const T* get() const noexcept { return data_; }
  [[nodiscard]] std::size_t bytes() const noexcept {
    return count_ * sizeof(T);
  }

private:
  T* data_{nullptr};
  std::size_t count_{0};
};

/// Fixed synthetic inputs: the residual, the block output the first combine
/// settles, and the previous layer's mixer inject partials. Rows [0, R) of
/// every R are the same data, so a row's baseline never depends on R.
struct Inputs {
  explicit Inputs(std::uint32_t parts)
      : res(MakeValues(std::size_t{kMaxR} * kHcDim, 0x8A100001U, 1.0F)),
        block_out(MakeValues(std::size_t{kMaxR} * kHidden, 0x8A100002U, 0.3F)),
        inject(MakeValues(std::size_t{kMaxR} * kStreams * parts, 0x8A100003U,
                          0.5F)) {}
  std::vector<float> res, block_out, inject;
};

/// Device weights of the one-layer chain plus the head.
struct Weights {
  Weights() {
    Upload(hc_down, MakeQ8_0(kRank, kHcDim, 0x3E1C0001U));
    Upload(hc_up, MakeQ8_0(kHcDim, kRank, 0x3E1C0002U));
    Upload(gamma_ffn, MakeValues(kHcDim, 0x3E1C0003U, 0.25F));
    Upload(gamma_attn, MakeValues(kHcDim, 0x3E1C0004U, 0.25F));
    Upload(gamma_head, MakeValues(kHcDim, 0x3E1C0005U, 0.25F));
    Upload(inject_w,
           MakeValues(std::size_t{kStreams} * kHcDim, 0x3E1C0006U, 0.02F));
    Upload(router, MakeValues((kExperts + 1) * kHidden, 0x3E1C0007U, 0.05F));
    Upload(shexp_up, MakeQ8_0(kExpertFf, kHidden, 0x3E1C0008U));
    Upload(shexp_gate, MakeQ8_0(kExpertFf, kHidden, 0x3E1C0009U));
    Upload(shexp_down, MakeQ8_0(kHidden, kExpertFf, 0x3E1C000AU));
    Upload(exp_gate, MakeQ4K(kExperts, kExpertFf, kHidden, 0x3E1C000BU));
    Upload(exp_up, MakeQ4K(kExperts, kExpertFf, kHidden, 0x3E1C000CU));
    Upload(exp_down, MakeQ8_0(kHidden, kExpertFf, 0x3E1C000DU));
    Upload(head_out, MakeQ8_0(kHeadRows, kHidden, 0x3E1C000EU));
    CheckHip(hipMalloc(&router_state, q::RouterFusedStateBytes()),
             "router state");
    CheckHip(hipMemset(router_state, 0, q::RouterFusedStateBytes()),
             "zero router state");
  }
  ~Weights() {
    if (router_state != nullptr)
      (void)hipFree(router_state);
  }
  Weights(const Weights&) = delete;
  Weights& operator=(const Weights&) = delete;

  template<typename T>
  void Upload(HipBuffer<T>& dst, const std::vector<T>& src) const {
    CheckHip(hipMemcpy(dst.get(), src.data(), src.size() * sizeof(T),
                       hipMemcpyHostToDevice),
             "upload weights");
  }

  HipBuffer<std::uint8_t> hc_down{std::size_t{kRank} * kHcDim / 32 * 34},
      hc_up{std::size_t{kHcDim} * kRank / 32 * 34},
      shexp_up{std::size_t{kExpertFf} * kHidden / 32 * 34},
      shexp_gate{std::size_t{kExpertFf} * kHidden / 32 * 34},
      shexp_down{std::size_t{kHidden} * kExpertFf / 32 * 34},
      exp_gate{std::size_t{kExperts} * kExpertFf * kHidden / 256 * 144},
      exp_up{std::size_t{kExperts} * kExpertFf * kHidden / 256 * 144},
      exp_down{std::size_t{kExperts} * kHidden * kExpertFf / 32 * 34},
      head_out{std::size_t{kHeadRows} * kHidden / 32 * 34};
  HipBuffer<float> gamma_ffn{kHcDim}, gamma_attn{kHcDim}, gamma_head{kHcDim},
      inject_w{std::size_t{kStreams} * kHcDim},
      router{std::size_t{(kExperts + 1)} * kHidden};
  void* router_state{nullptr};
};

/// One route's full chain over R rows, downloaded.
struct Pass {
  std::uint32_t n = 0;
  std::vector<float> res1, xn1;
  std::vector<float> lo, hc_gate, mixed, inject;
  std::vector<float> router;
  std::vector<std::int32_t> ids;
  std::vector<float> weights;
  std::vector<float> shexp_up, shexp_out;
  std::vector<float> gate_e, down_e, block_out;
  std::vector<float> res2, xn2;
  std::vector<float> head_mixed, logits;
};

/// ULP distance through zero, as a count of representable floats (the
/// monotone sign-magnitude key map); diagnostics only.
std::uint64_t Ulps(float a, float b) {
  const auto key = [](float f) -> std::uint64_t {
    const std::uint32_t x = std::bit_cast<std::uint32_t>(f);
    const std::uint64_t mag = x & 0x7FFFFFFFU;
    return (x & 0x80000000U) ? (std::uint64_t{1} << 31) - mag
                             : (std::uint64_t{1} << 31) + mag;
  };
  const std::uint64_t ka = key(a), kb = key(b);
  return ka > kb ? ka - kb : kb - ka;
}

struct FieldDiff {
  std::size_t rows = 0;
  double max_abs = 0.0;
  std::uint64_t max_ulp = 0;
};

template<typename T>
FieldDiff CompareRows(const std::vector<T>& ref, const std::vector<T>& cand,
                      std::size_t row_elems) {
  FieldDiff diff;
  for (std::size_t r = 0; r * row_elems < cand.size(); ++r) {
    const T* a = ref.data() + r * row_elems;
    const T* b = cand.data() + r * row_elems;
    if (std::memcmp(a, b, row_elems * sizeof(T)) != 0) {
      ++diff.rows;
      if constexpr (std::is_same_v<T, float>) {
        for (std::size_t i = 0; i < row_elems; ++i) {
          if (a[i] == b[i])
            continue;
          diff.max_abs = std::max(diff.max_abs,
                                  std::fabs(static_cast<double>(a[i]) - b[i]));
          diff.max_ulp = std::isfinite(a[i]) && std::isfinite(b[i])
                             ? std::max(diff.max_ulp, Ulps(a[i], b[i]))
                             : ~std::uint64_t{0};
        }
      }
    }
  }
  return diff;
}

/// Reports one field; adds the differing row count to `failures`.
template<typename T>
void Report(const char* name, const std::vector<T>& ref,
            const std::vector<T>& cand, std::size_t row_elems,
            std::size_t& failures) {
  const FieldDiff diff = CompareRows(ref, cand, row_elems);
  if (diff.rows == 0)
    return;
  failures += diff.rows;
  std::cout << "    " << name << ": " << diff.rows << " of "
            << cand.size() / row_elems << " rows differ";
  if constexpr (std::is_same_v<T, float>) {
    std::cout << std::scientific << ", max_abs " << diff.max_abs << ", max_ulp "
              << diff.max_ulp << std::defaultfloat;
  }
  std::cout << '\n';
}

/// The decode route's one-row kernel sequence over row r of the inputs, as
/// Executor::Combine/HcMix/Moe/MoeExperts/GatedDense/Dense run it for a
/// single verify row. Mirrors executor.cpp line by line; see the file header
/// for the fused choices it keeps.
void RunDecodeRow(const Weights& w, const Inputs& in, std::uint32_t parts,
                  std::uint32_t r, Pass* out) {
  const float inv_streams = 1.0F / static_cast<float>(kStreams);
  const bool fused_silu = gufo::platform::PlatformTuning().fused_hc_down;
  // One-row scratch, reused across rows.
  HipBuffer<float> res{kHcDim}, xn1{kHcDim}, xn2{kHcDim}, lo{kRank},
      hc_gate{kHcDim}, mixed{kHidden}, inject{std::size_t{kStreams} * parts},
      xn_q8{qfn_mmq_q8_1_bytes(1, static_cast<int>(kHcDim))},
      mixed_q8{qfn_mmq_q8_1_bytes(1, static_cast<int>(kHidden))},
      xq_norm{qfn_mmq_q8_1_bytes(1, static_cast<int>(kHcDim))},
      xq_lo{qfn_mmq_q8_1_bytes(1, static_cast<int>(kRank))},
      xq_shexp{qfn_mmq_q8_1_bytes(1, static_cast<int>(kExpertFf))},
      router{kExperts + 1}, shexp_up{kExpertFf}, shexp_out{kHidden},
      block_out{kHidden}, head_xn{kHcDim}, head_lo{kRank}, head_gate{kHcDim},
      head_mixed{kHidden},
      head_mq{qfn_mmq_q8_1_bytes(1, static_cast<int>(kHidden))},
      head_logits{kHeadRows};
  HipBuffer<std::int32_t> ids{kUsed};
  HipBuffer<float> expert_weights{kUsed},
      gate_e{std::size_t{kUsed} * kExpertFf},
      down_e{std::size_t{kUsed} * kHidden};

  const auto upload = [&](void* dst, const float* src, std::size_t count) {
    CheckHip(hipMemcpy(dst, src, count * sizeof(float), hipMemcpyHostToDevice),
             "upload row");
  };
  const auto download = [&](float* dst, const float* src, std::size_t count) {
    CheckHip(hipMemcpy(dst, src, count * sizeof(float), hipMemcpyDeviceToHost),
             "download row");
  };
  upload(res.get(), in.res.data() + std::size_t{r} * kHcDim, kHcDim);
  upload(inject.get(), in.inject.data() + std::size_t{r} * kStreams * parts,
         std::size_t{kStreams} * parts);
  upload(block_out.get(), in.block_out.data() + std::size_t{r} * kHidden,
         kHidden);

  // Combine 1 (executor.cpp:2238-2243): res += block_out * 2*sigmoid(inject/
  // streams) and the FFN mixer's grouped norm. The Q8_1 rows it can write feed
  // only the fused mixer, which hc_mix_ops_test pins byte-identical; the
  // baseline quantizes xn itself.
  if (!q::HcCombineQ8_1(res.get(), block_out.get(), inject.get(), parts,
                        w.gamma_ffn.get(), xn1.get(), nullptr, 1, kHidden,
                        kStreams, kEps, nullptr))
    throw std::runtime_error("decode combine rejected");
  download(out->res1.data() + std::size_t{r} * kHcDim, res.get(), kHcDim);
  download(out->xn1.data() + std::size_t{r} * kHcDim, xn1.get(), kHcDim);

  // HcMix with normed=true (executor.cpp:2338-2463): the down projection,
  // SiluScale, the up projection and the scalar epilogue.
  RequireQ(qfn_mmq_quantize_q8_1(xn1.get(), xq_norm.get(), 1,
                                 static_cast<int>(kHcDim), nullptr),
           "quantize norm");
  if (fused_silu) {
    RequireQ(qfn_mmq_q8_0_hc_down_silu(w.hc_down.get(), xq_norm.get(), lo.get(),
                                       1, inv_streams, nullptr),
             "fused HC down");
  } else {
    RequireQ(
        qfn_mmq_q8_0_dense_vec_preq(w.hc_down.get(), nullptr, xq_norm.get(),
                                    lo.get(), kRank, 1, kHcDim, nullptr),
        "HC down");
    q::SiluScale(lo.get(), inv_streams, kRank, nullptr);
  }
  RequireQ(qfn_mmq_quantize_q8_1(lo.get(), xq_lo.get(), 1,
                                 static_cast<int>(kRank), nullptr),
           "quantize lo");
  RequireQ(
      qfn_mmq_q8_0_dense_vec_preq(w.hc_up.get(), nullptr, xq_lo.get(),
                                  hc_gate.get(), kHcDim, 1, kRank, nullptr),
      "HC up");
  // The decode epilogue writes mixed's Q8_1 rows (executor.cpp:2456-2462);
  // the batch route above 8 does not (batch.cpp:186-193).
  q::HcMixEpilogue(xn1.get(), hc_gate.get(), w.inject_w.get(), mixed.get(),
                   inject.get(), 1, kHidden, kStreams, nullptr, mixed_q8.get());
  download(out->lo.data() + std::size_t{r} * kRank, lo.get(), kRank);
  download(out->hc_gate.data() + std::size_t{r} * kHcDim, hc_gate.get(),
           kHcDim);
  download(out->mixed.data() + std::size_t{r} * kHidden, mixed.get(), kHidden);
  download(out->inject.data() + std::size_t{r} * kStreams * parts, inject.get(),
           std::size_t{kStreams} * parts);

  // Moe (executor.cpp:3272-3677) at one token.
  if (!q::RouterFused(w.router.get(), q::WeightType::kF32, mixed.get(),
                      router.get(), 1, kExperts + 1, kHidden, ids.get(),
                      expert_weights.get(), kExperts, kUsed, w.router_state,
                      nullptr))
    throw std::runtime_error("RouterFused rejected");
  download(out->router.data() + std::size_t{r} * (kExperts + 1), router.get(),
           kExperts + 1);
  {
    CheckHip(hipMemcpy(out->ids.data() + std::size_t{r} * kUsed, ids.get(),
                       kUsed * sizeof(std::int32_t), hipMemcpyDeviceToHost),
             "download ids");
  }
  download(out->weights.data() + std::size_t{r} * kUsed, expert_weights.get(),
           kUsed);
  // The shared expert: Quantize + the fused gated GEMV, then the down
  // projection (executor.cpp:1730-1745, 3438-3454). Quantize hits
  // ReadyQ8's mixed rows here (the epilogue wrote them, executor.cpp:1660-
  // 1663), so the fused GEMV reads the epilogue's Q8_1 rows, not a fresh
  // quantization - MoeBatch above 8 does the latter (batch.cpp:761).
  RequireQ(qfn_mmq_q8_0_dense_vec_preq(w.shexp_up.get(), w.shexp_gate.get(),
                                       mixed_q8.get(), shexp_up.get(),
                                       kExpertFf, 1, kHidden, nullptr),
           "shared gated GEMV");
  RequireQ(qfn_mmq_quantize_q8_1(shexp_up.get(), xq_shexp.get(), 1,
                                 static_cast<int>(kExpertFf), nullptr),
           "quantize shexp");
  RequireQ(qfn_mmq_q8_0_dense_vec_preq(w.shexp_down.get(), nullptr,
                                       xq_shexp.get(), shexp_out.get(), kHidden,
                                       1, kExpertFf, nullptr),
           "shared down");
  download(out->shexp_up.data() + std::size_t{r} * kExpertFf, shexp_up.get(),
           kExpertFf);
  download(out->shexp_out.data() + std::size_t{r} * kHidden, shexp_out.get(),
           kHidden);
  // The routed gate/up reads the epilogue's Q8_1 mixed rows through ReadyQ8
  // (executor.cpp:2098-2104); the down sees one row per slot.
  RequireQ(qfn_mmq_moe_gated_vec_preq(
               static_cast<int>(q::WeightType::kQ4_K), w.exp_gate.get(),
               w.exp_up.get(), mixed_q8.get(), ids.get(), gate_e.get(),
               static_cast<int>(kExpertFf), static_cast<int>(kHidden), 1,
               static_cast<int>(kExperts), static_cast<int>(kUsed), nullptr),
           "routed gated vec");
  RequireQ(qfn_mmq_moe_vec(static_cast<int>(q::WeightType::kQ8_0),
                           w.exp_down.get(), gate_e.get(), ids.get(),
                           down_e.get(), static_cast<int>(kHidden),
                           static_cast<int>(kExpertFf), static_cast<int>(kUsed),
                           static_cast<int>(kExperts), 1, nullptr),
           "routed down");
  download(out->gate_e.data() + std::size_t{r} * kUsed * kExpertFf,
           gate_e.get(), std::size_t{kUsed} * kExpertFf);
  download(out->down_e.data() + std::size_t{r} * kUsed * kHidden, down_e.get(),
           std::size_t{kUsed} * kHidden);
  q::MoeEpilogue(down_e.get(), expert_weights.get(), shexp_out.get(),
                 router.get() + kExperts, kExperts + 1, block_out.get(), 1,
                 kUsed, kHidden, nullptr);
  download(out->block_out.data() + std::size_t{r} * kHidden, block_out.get(),
           kHidden);

  // Combine 2 settles the FFN output (with this mixer's inject partials) and
  // writes the next norm; the head then norms the updated residual itself
  // (executor.cpp:4748-4759).
  if (!q::HcCombineQ8_1(res.get(), block_out.get(), inject.get(), parts,
                        w.gamma_attn.get(), xn2.get(), nullptr, 1, kHidden,
                        kStreams, kEps, nullptr))
    throw std::runtime_error("decode combine 2 rejected");
  download(out->res2.data() + std::size_t{r} * kHcDim, res.get(), kHcDim);
  download(out->xn2.data() + std::size_t{r} * kHcDim, xn2.get(), kHcDim);

  q::RmsNormRows(res.get(), w.gamma_head.get(), head_xn.get(), 1, kHcDim,
                 kStreams, kEps, nullptr);
  RequireQ(qfn_mmq_quantize_q8_1(head_xn.get(), xq_norm.get(), 1,
                                 static_cast<int>(kHcDim), nullptr),
           "quantize head norm");
  if (fused_silu) {
    RequireQ(qfn_mmq_q8_0_hc_down_silu(w.hc_down.get(), xq_norm.get(),
                                       head_lo.get(), 1, inv_streams, nullptr),
             "fused head down");
  } else {
    RequireQ(
        qfn_mmq_q8_0_dense_vec_preq(w.hc_down.get(), nullptr, xq_norm.get(),
                                    head_lo.get(), kRank, 1, kHcDim, nullptr),
        "head down");
    q::SiluScale(head_lo.get(), inv_streams, kRank, nullptr);
  }
  RequireQ(qfn_mmq_quantize_q8_1(head_lo.get(), xq_lo.get(), 1,
                                 static_cast<int>(kRank), nullptr),
           "quantize head lo");
  RequireQ(
      qfn_mmq_q8_0_dense_vec_preq(w.hc_up.get(), nullptr, xq_lo.get(),
                                  head_gate.get(), kHcDim, 1, kRank, nullptr),
      "head up");
  q::HcMixEpilogue(head_xn.get(), head_gate.get(), nullptr, head_mixed.get(),
                   nullptr, 1, kHidden, kStreams, nullptr, head_mq.get());
  download(out->head_mixed.data() + std::size_t{r} * kHidden, head_mixed.get(),
           kHidden);
  // Dense(output)'s Quantize hits ReadyQ8's head mixed rows (the epilogue
  // wrote them), so the projection reads the epilogue's Q8_1 rows.
  RequireQ(qfn_mmq_q8_0_dense_vec_preq(
               w.head_out.get(), nullptr, head_mq.get(), head_logits.get(),
               static_cast<int>(kHeadRows), 1, kHidden, nullptr),
           "head projection");
  download(out->logits.data() + std::size_t{r} * kHeadRows, head_logits.get(),
           kHeadRows);
}

/// The batch route's kernel sequence over R rows, mirroring batch.cpp: rows
/// <= 8 delegate to the decode route (HcMixBatch:163-165, CombineBatch:207-
/// 209, DenseBatch:719-720, MoeBatch:787-788); rows 9..16 take the *Batch
/// branches. The delegated decode calls run the whole span in one decode-
/// route launch, exactly as the engine's solo verify does at those widths.
void RunBatchRoute(const Weights& w, const Inputs& in, std::uint32_t parts,
                   std::uint32_t rows, Pass* out) {
  const float inv_streams = 1.0F / static_cast<float>(kStreams);
  const bool fused_silu = gufo::platform::PlatformTuning().fused_hc_down;
  // R-row scratch. x_q8t stands in for the executor's padded tiled activation
  // buffer (batch.cpp:696-715).
  HipBuffer<float> res{std::size_t{kMaxR} * kHcDim},
      xn1{std::size_t{kMaxR} * kHcDim}, xn2{std::size_t{kMaxR} * kHcDim},
      lo{std::size_t{kMaxR} * kRank}, hc_gate{std::size_t{kMaxR} * kHcDim},
      mixed{std::size_t{kMaxR} * kHidden},
      inject{std::size_t{kMaxR} * kStreams * parts},
      router{std::size_t{kMaxR} * (kExperts + 1)},
      shexp_up{std::size_t{kMaxR} * kExpertFf},
      shexp_out{std::size_t{kMaxR} * kHidden},
      gate_e{std::size_t{kMaxR} * kUsed * kExpertFf},
      down_e{std::size_t{kMaxR} * kUsed * kHidden},
      block_out{std::size_t{kMaxR} * kHidden},
      head_xn{std::size_t{kMaxR} * kHcDim}, head_lo{std::size_t{kMaxR} * kRank},
      head_gate{std::size_t{kMaxR} * kHcDim},
      head_mixed{std::size_t{kMaxR} * kHidden},
      head_logits{std::size_t{kMaxR} * kHeadRows};
  HipBuffer<std::uint8_t> x_q8t{
      qfn_mmq_q8_1_bytes(kMaxR, static_cast<int>(kHcDim))};
  HipBuffer<std::uint8_t> mixed_q8{
      qfn_mmq_q8_1_bytes(kMaxR, static_cast<int>(kHidden))};
  HipBuffer<std::int32_t> ids{std::size_t{kMaxR} * kUsed};
  HipBuffer<float> expert_weights{std::size_t{kMaxR} * kUsed};

  const auto download = [&](float* dst, const float* src, std::size_t count) {
    CheckHip(hipMemcpy(dst, src, count * sizeof(float), hipMemcpyDeviceToHost),
             "download");
  };
  CheckHip(hipMemcpy(res.get(), in.res.data(),
                     std::size_t{rows} * kHcDim * sizeof(float),
                     hipMemcpyHostToDevice),
           "upload res");
  CheckHip(hipMemcpy(inject.get(), in.inject.data(),
                     std::size_t{rows} * kStreams * parts * sizeof(float),
                     hipMemcpyHostToDevice),
           "upload inject");
  CheckHip(hipMemcpy(block_out.get(), in.block_out.data(),
                     std::size_t{rows} * kHidden * sizeof(float),
                     hipMemcpyHostToDevice),
           "upload block_out");

  // Quantize (executor.cpp:1651-1675): the decode route's unpadded rows.
  const auto quantize = [&](const float* x, std::uint32_t r,
                            std::uint32_t cols) {
    RequireQ(qfn_mmq_quantize_q8_1(x, x_q8t.get(), static_cast<int>(r),
                                   static_cast<int>(cols), nullptr),
             "quantization");
  };
  // QuantizeBatch (batch.cpp:696-715): pad to a multiple of eight, zero the
  // padding, quantize `rows` rows.
  const auto quantize_batch = [&](const float* x, std::uint32_t r,
                                  std::uint32_t cols) {
    const auto padded = (r + 7) / 8 * 8;
    if (padded != r) {
      CheckHip(
          hipMemset(x_q8t.get() + qfn_mmq_q8_1_bytes(r, static_cast<int>(cols)),
                    0, qfn_mmq_q8_1_bytes(padded - r, static_cast<int>(cols))),
          "zero q8 padding");
    }
    RequireQ(qfn_mmq_quantize_q8_1(x, x_q8t.get(), static_cast<int>(r),
                                   static_cast<int>(cols), nullptr),
             "batched quantization");
  };
  // DenseBatch (batch.cpp:717-751): the decode route at <= 8 rows, SmallGemm
  // for unquantized weights, otherwise quantized Q8 GEMV chunks - the
  // 320x10240 HC down's exact-8 split plus remainder, and the wide head's
  // 32/48-row chunks that land in mul_mat_q8_decode_batch.
  const auto dense_batch = [&](const void* weight, std::uint32_t weight_rows,
                               std::uint32_t weight_cols, bool q8,
                               const float* x, float* out_buf,
                               std::uint32_t r) {
    if (r <= 8) {
      // Dense (executor.cpp:1832-1836, 1677-1722, 1875-1878).
      if (q8) {
        quantize(x, r, weight_cols);
        RequireQ(qfn_mmq_q8_0_dense_vec_preq(
                     weight, nullptr, x_q8t.get(), out_buf,
                     static_cast<int>(weight_rows), static_cast<int>(r),
                     static_cast<int>(weight_cols), nullptr),
                 "dense GEMV");
      } else {
        q::SmallGemm(weight, q::WeightType::kF32, x, out_buf, r, weight_rows,
                     weight_cols, nullptr);
      }
      return;
    }
    if (!q8) {
      // batch.cpp:721-724: the decode route's own narrow GEMM at any width.
      q::SmallGemm(weight, q::WeightType::kF32, x, out_buf, r, weight_rows,
                   weight_cols, nullptr);
      return;
    }
    quantize_batch(x, r, weight_cols);
    const auto project = [&](std::uint32_t first, std::uint32_t count) {
      const auto* input =
          x_q8t.get() +
          qfn_mmq_q8_1_bytes(first, static_cast<int>(weight_cols));
      RequireQ(qfn_mmq_q8_0_dense_vec_preq(
                   weight, nullptr, input,
                   out_buf + static_cast<std::size_t>(first) * weight_rows,
                   static_cast<int>(weight_rows), static_cast<int>(count),
                   static_cast<int>(weight_cols), nullptr),
               "batched Q8 projection");
    };
    if (weight_rows == 320 && weight_cols == 10240) {
      // batch.cpp:737-740: an exact-8 span plus the remainder. At 16 rows
      // this is one 16-row call (the two-wave eight-row-arithmetic kernel).
      const auto full = r / 8 * 8;
      project(0, full);
      if (full != r)
        project(full, r - full);
      return;
    }
    const auto chunk = weight_cols == 2560 && weight_rows >= 8192
                           ? (r > 32 && r <= 48 ? 48U : 32U)
                           : 8U;
    for (std::uint32_t first = 0; first < r; first += chunk)
      project(first, std::min(chunk, r - first));
  };
  // The mixer's down projection with the decode route's fused-silu choice.
  const auto mixer_down = [&](const float* xn, float* lo_buf, std::uint32_t r) {
    if (r <= 8) {
      quantize(xn, r, kHcDim);
      if (fused_silu) {
        RequireQ(qfn_mmq_q8_0_hc_down_silu(w.hc_down.get(), x_q8t.get(), lo_buf,
                                           static_cast<int>(r), inv_streams,
                                           nullptr),
                 "fused HC down");
      } else {
        RequireQ(qfn_mmq_q8_0_dense_vec_preq(
                     w.hc_down.get(), nullptr, x_q8t.get(), lo_buf, kRank,
                     static_cast<int>(r), kHcDim, nullptr),
                 "HC down");
        q::SiluScale(lo_buf, inv_streams, std::size_t{r} * kRank, nullptr);
      }
      return;
    }
    dense_batch(w.hc_down.get(), kRank, kHcDim, true, xn, lo_buf, r);
  };
  // The mixer's up projection (DenseBatch: one decode GEMV at <= 8 rows,
  // eight-row chunks above) + the scalar epilogue.
  const auto mixer_up_epilogue = [&](const float* xn_buf, const float* lo_buf,
                                     float* gate_buf, float* mixed_buf,
                                     float* inject_buf, std::uint32_t r,
                                     const float* inject_w, void* mixed_q8) {
    dense_batch(w.hc_up.get(), kHcDim, kRank, true, lo_buf, gate_buf, r);
    q::HcMixEpilogue(xn_buf, gate_buf, inject_w, mixed_buf, inject_buf, r,
                     kHidden, kStreams, nullptr, mixed_q8);
  };
  // CombineBatch (batch.cpp:202-215): the decode combine at <= 8 rows,
  // HcCombineKernel with decode=true above.
  const auto combine_batch = [&](const float* block, const float* gamma,
                                 float* res_buf, float* xn_buf,
                                 std::uint32_t r) {
    if (r <= 8) {
      if (!q::HcCombineQ8_1(res_buf, block, inject.get(), parts, gamma, xn_buf,
                            nullptr, r, kHidden, kStreams, kEps, nullptr))
        throw std::runtime_error("decode combine rejected");
      return;
    }
    q::HcCombine(res_buf, block, inject.get(), parts, gamma, xn_buf, r, kHidden,
                 kStreams, kEps, nullptr, true);
  };

  // Combine 1 over the whole span.
  combine_batch(block_out.get(), w.gamma_ffn.get(), res.get(), xn1.get(), rows);
  download(out->res1.data(), res.get(), std::size_t{rows} * kHcDim);
  download(out->xn1.data(), xn1.get(), std::size_t{rows} * kHcDim);

  // HcMixBatch (batch.cpp:157-200) with normed=true: the FFN mixer consumes
  // the combine's norm rows. Above 8 the epilogue keeps its scalar reduction
  // and writes no Q8_1 cache (batch.cpp:186-193).
  mixer_down(xn1.get(), lo.get(), rows);
  if (rows > 8)
    q::SiluScale(lo.get(), inv_streams, std::size_t{rows} * kRank, nullptr);
  mixer_up_epilogue(xn1.get(), lo.get(), hc_gate.get(), mixed.get(),
                    inject.get(), rows, w.inject_w.get(),
                    rows <= 8 ? static_cast<void*>(mixed_q8.get()) : nullptr);
  download(out->lo.data(), lo.get(), std::size_t{rows} * kRank);
  download(out->hc_gate.data(), hc_gate.get(), std::size_t{rows} * kHcDim);
  download(out->mixed.data(), mixed.get(), std::size_t{rows} * kHidden);
  download(out->inject.data(), inject.get(),
           std::size_t{rows} * kStreams * parts);

  // MoeBatch (batch.cpp:785-828).
  if (rows <= 8) {
    // The decode route at R tokens: the fused router, the shared expert's
    // fused gated GEMV, the routed gate/up over ReadyQ8's mixed rows.
    if (!q::RouterFused(w.router.get(), q::WeightType::kF32, mixed.get(),
                        router.get(), rows, kExperts + 1, kHidden, ids.get(),
                        expert_weights.get(), kExperts, kUsed, w.router_state,
                        nullptr))
      throw std::runtime_error("RouterFused rejected");
    // The decode route's Quantize hits ReadyQ8's mixed rows (the epilogue
    // wrote them at <= 8), so the fused GEMV reads them, not a fresh
    // quantization.
    RequireQ(
        qfn_mmq_q8_0_dense_vec_preq(w.shexp_up.get(), w.shexp_gate.get(),
                                    mixed_q8.get(), shexp_up.get(), kExpertFf,
                                    static_cast<int>(rows), kHidden, nullptr),
        "shared gated GEMV");
    quantize(shexp_up.get(), rows, kExpertFf);
    RequireQ(qfn_mmq_q8_0_dense_vec_preq(
                 w.shexp_down.get(), nullptr, x_q8t.get(), shexp_out.get(),
                 kHidden, static_cast<int>(rows), kExpertFf, nullptr),
             "shared down");
    RequireQ(qfn_mmq_moe_gated_vec_preq(
                 static_cast<int>(q::WeightType::kQ4_K), w.exp_gate.get(),
                 w.exp_up.get(), mixed_q8.get(), ids.get(), gate_e.get(),
                 static_cast<int>(kExpertFf), static_cast<int>(kHidden),
                 static_cast<int>(rows), static_cast<int>(kExperts),
                 static_cast<int>(kUsed), nullptr),
             "routed gated vec");
    RequireQ(
        qfn_mmq_moe_vec(static_cast<int>(q::WeightType::kQ8_0),
                        w.exp_down.get(), gate_e.get(), ids.get(), down_e.get(),
                        static_cast<int>(kHidden), static_cast<int>(kExpertFf),
                        static_cast<int>(rows) * kUsed,
                        static_cast<int>(kExperts), 1, nullptr),
        "routed down");
  } else {
    // batch.cpp:791-794: the router through DenseBatch (SmallGemm at F32)
    // plus RouterTopK over the whole wave.
    dense_batch(w.router.get(), kExperts + 1, kHidden, false, mixed.get(),
                router.get(), rows);
    q::RouterTopK(router.get(), kExperts + 1, ids.get(), expert_weights.get(),
                  rows, kExperts, kUsed, nullptr);
    // GatedDenseBatch (batch.cpp:753-783): quantize once, then the fused
    // gated GEMV in eight-row chunks.
    quantize_batch(mixed.get(), rows, kHidden);
    for (std::uint32_t first = 0; first < rows; first += 8) {
      const auto count = std::min(8U, rows - first);
      const auto* input =
          x_q8t.get() + qfn_mmq_q8_1_bytes(first, static_cast<int>(kHidden));
      RequireQ(qfn_mmq_q8_0_dense_vec_preq(
                   w.shexp_up.get(), w.shexp_gate.get(), input,
                   shexp_up.get() + std::size_t{first} * kExpertFf,
                   static_cast<int>(kExpertFf), static_cast<int>(count),
                   static_cast<int>(kHidden), nullptr),
               "batched shared gated GEMV");
    }
    dense_batch(w.shexp_down.get(), kHidden, kExpertFf, true, shexp_up.get(),
                shexp_out.get(), rows);
    // batch.cpp:799-816: the Q4_K pair over the whole wave keeps the scalar
    // quantization and dot-product reduction; the down sees every slot.
    RequireQ(qfn_mmq_moe_gated_vec(
                 static_cast<int>(q::WeightType::kQ4_K), w.exp_gate.get(),
                 w.exp_up.get(), mixed.get(), ids.get(), gate_e.get(),
                 static_cast<int>(kExpertFf), static_cast<int>(kHidden),
                 static_cast<int>(rows), static_cast<int>(kExperts),
                 static_cast<int>(kUsed), nullptr),
             "batched routed gated vec");
    RequireQ(
        qfn_mmq_moe_vec(static_cast<int>(q::WeightType::kQ8_0),
                        w.exp_down.get(), gate_e.get(), ids.get(), down_e.get(),
                        static_cast<int>(kHidden), static_cast<int>(kExpertFf),
                        static_cast<int>(rows) * kUsed,
                        static_cast<int>(kExperts), 1, nullptr),
        "batched routed down");
  }
  q::MoeEpilogue(down_e.get(), expert_weights.get(), shexp_out.get(),
                 router.get() + kExperts, kExperts + 1, block_out.get(), rows,
                 kUsed, kHidden, nullptr);
  download(out->router.data(), router.get(),
           std::size_t{rows} * (kExperts + 1));
  CheckHip(hipMemcpy(out->ids.data(), ids.get(),
                     std::size_t{rows} * kUsed * sizeof(std::int32_t),
                     hipMemcpyDeviceToHost),
           "download ids");
  download(out->weights.data(), expert_weights.get(),
           std::size_t{rows} * kUsed);
  download(out->shexp_up.data(), shexp_up.get(), std::size_t{rows} * kExpertFf);
  download(out->shexp_out.data(), shexp_out.get(), std::size_t{rows} * kHidden);
  download(out->gate_e.data(), gate_e.get(),
           std::size_t{rows} * kUsed * kExpertFf);
  download(out->down_e.data(), down_e.get(),
           std::size_t{rows} * kUsed * kHidden);
  download(out->block_out.data(), block_out.get(), std::size_t{rows} * kHidden);

  // Combine 2 and the head (batch.cpp:1265-1285).
  combine_batch(block_out.get(), w.gamma_attn.get(), res.get(), xn2.get(),
                rows);
  download(out->res2.data(), res.get(), std::size_t{rows} * kHcDim);
  download(out->xn2.data(), xn2.get(), std::size_t{rows} * kHcDim);

  // The head mixer norms res itself (no inject); its projection is the
  // Flash-Next head shape whose 9..16-row span lands in
  // mul_mat_q8_decode_batch.
  q::RmsNormRows(res.get(), w.gamma_head.get(), head_xn.get(), rows, kHcDim,
                 kStreams, kEps, nullptr);
  mixer_down(head_xn.get(), head_lo.get(), rows);
  if (rows > 8)
    q::SiluScale(head_lo.get(), inv_streams, std::size_t{rows} * kRank,
                 nullptr);
  mixer_up_epilogue(head_xn.get(), head_lo.get(), head_gate.get(),
                    head_mixed.get(), nullptr, rows, nullptr, nullptr);
  dense_batch(w.head_out.get(), kHeadRows, kHidden, true, head_mixed.get(),
              head_logits.get(), rows);
  download(out->head_mixed.data(), head_mixed.get(),
           std::size_t{rows} * kHidden);
  download(out->logits.data(), head_logits.get(),
           std::size_t{rows} * kHeadRows);
}

/// Compares the batch candidate against the decode baseline, field by field.
void ComparePass(const Pass& ref, const Pass& cand, std::size_t& failures) {
  Report("combine-1 residual", ref.res1, cand.res1, kHcDim, failures);
  Report("combine-1 norm", ref.xn1, cand.xn1, kHcDim, failures);
  Report("mixer low rank", ref.lo, cand.lo, kRank, failures);
  Report("mixer gate", ref.hc_gate, cand.hc_gate, kHcDim, failures);
  Report("mixer mixed", ref.mixed, cand.mixed, kHidden, failures);
  Report("mixer inject partials", ref.inject, cand.inject,
         std::size_t{kStreams} * q::HcInjectParts(kHidden), failures);
  Report("MoE router logits", ref.router, cand.router, kExperts + 1, failures);
  Report("MoE expert ids", ref.ids, cand.ids, kUsed, failures);
  Report("MoE expert weights", ref.weights, cand.weights, kUsed, failures);
  Report("shared expert up", ref.shexp_up, cand.shexp_up, kExpertFf, failures);
  Report("shared expert out", ref.shexp_out, cand.shexp_out, kHidden, failures);
  Report("routed gate/up", ref.gate_e, cand.gate_e,
         std::size_t{kUsed} * kExpertFf, failures);
  Report("routed down", ref.down_e, cand.down_e, std::size_t{kUsed} * kHidden,
         failures);
  Report("FFN block out", ref.block_out, cand.block_out, kHidden, failures);
  Report("combine-2 residual", ref.res2, cand.res2, kHcDim, failures);
  Report("combine-2 norm", ref.xn2, cand.xn2, kHcDim, failures);
  Report("head mixer", ref.head_mixed, cand.head_mixed, kHidden, failures);
  Report("head logits", ref.logits, cand.logits, kHeadRows, failures);
}

/// Report-only: the scalar epilogue (decode and batch route) against the
/// Vec4 epilogue (the solo tiled route above 8 rows). The Vec4 kernel drops
/// the scalar kernel's Materialize pins (kernels.hip.cpp:283/312 vs
/// 364-367/394-397); its inject partials use a different partition, so the
/// inject logits are compared as the sums the combine would take.
void CheckVec4Epilogue(const Weights& w, const std::vector<float>& xn,
                       const std::vector<float>& gate, std::uint32_t rows) {
  const std::uint32_t parts = q::HcInjectParts(kHidden);
  const std::uint32_t parts4 = q::HcInjectPartsVec4(kHidden);
  HipBuffer<float> in_xn{std::size_t{rows} * kHcDim},
      in_gate{std::size_t{rows} * kHcDim}, mixed_s{std::size_t{rows} * kHidden},
      mixed_v{std::size_t{rows} * kHidden},
      inject_s{std::size_t{rows} * kStreams * parts},
      inject_v{std::size_t{rows} * kStreams * parts4};
  CheckHip(hipMemcpy(in_xn.get(), xn.data(), xn.size() * sizeof(float),
                     hipMemcpyHostToDevice),
           "upload xn");
  CheckHip(hipMemcpy(in_gate.get(), gate.data(), gate.size() * sizeof(float),
                     hipMemcpyHostToDevice),
           "upload gate");
  q::HcMixEpilogue(in_xn.get(), in_gate.get(), w.inject_w.get(), mixed_s.get(),
                   inject_s.get(), rows, kHidden, kStreams, nullptr, nullptr);
  q::HcMixEpilogueVec4(in_xn.get(), in_gate.get(), w.inject_w.get(),
                       mixed_v.get(), inject_v.get(), rows, kHidden, kStreams,
                       nullptr);
  CheckHip(hipDeviceSynchronize(), "epilogues");
  std::vector<float> s(mixed_s.bytes() / sizeof(float)),
      v(mixed_v.bytes() / sizeof(float));
  CheckHip(hipMemcpy(s.data(), mixed_s.get(), s.size() * sizeof(float),
                     hipMemcpyDeviceToHost),
           "download mixed scalar");
  CheckHip(hipMemcpy(v.data(), mixed_v.get(), v.size() * sizeof(float),
                     hipMemcpyDeviceToHost),
           "download mixed vec4");
  std::size_t bad = 0;
  double worst = 0.0;
  std::uint64_t worst_ulp = 0;
  for (std::size_t i = 0; i < s.size(); ++i) {
    if (s[i] == v[i])
      continue;
    ++bad;
    worst = std::max(worst, std::fabs(double(s[i]) - v[i]));
    worst_ulp = std::max(worst_ulp, Ulps(s[i], v[i]));
  }
  // The inject logits: sum each layout's partials in order, as the combine
  // does, and compare.
  std::vector<float> is(inject_s.bytes() / sizeof(float)),
      iv(inject_v.bytes() / sizeof(float));
  CheckHip(hipMemcpy(is.data(), inject_s.get(), is.size() * sizeof(float),
                     hipMemcpyDeviceToHost),
           "download inject scalar");
  CheckHip(hipMemcpy(iv.data(), inject_v.get(), iv.size() * sizeof(float),
                     hipMemcpyDeviceToHost),
           "download inject vec4");
  std::size_t bad_inject = 0;
  for (std::uint32_t t = 0; t < rows; ++t) {
    for (std::uint32_t stream = 0; stream < kStreams; ++stream) {
      double a = 0.0, b = 0.0;
      for (std::uint32_t p = 0; p < parts; ++p)
        a += is[(std::size_t{t} * kStreams + stream) * parts + p];
      for (std::uint32_t p = 0; p < parts4; ++p)
        b += iv[(std::size_t{t} * kStreams + stream) * parts4 + p];
      bad_inject += a != b;
    }
  }
  std::cout << "    HcMixEpilogueVec4 vs scalar: mixed " << bad << " of "
            << s.size() << " floats differ (max_abs " << std::scientific
            << worst << ", max_ulp " << worst_ulp << std::defaultfloat
            << "), inject logits " << bad_inject << " of " << rows * kStreams
            << " differ\n";
}

// ---------------------------------------------------------------------------
// Stage 1b divergence localization: the wide path's GDN/attention projections
// at Qwen4's real geometry, with the Q4_1 decode copies the engine's default
// GUFO_DECODE_COPY=balanced creates for Qwen4 (device_model.cpp:978-1098;
// classes ssm_in, attn_qkv, shexp, lm_head, attn_out). The decode route
// (Dense -> Dense(Q8Input), executor.cpp:1685-1697) serves <=8 rows from the
// Q4_1 copy; DenseBatch serves >8 rows from the resident Q8_0 original,
// ignoring w.decode_data (batch.cpp:726-750). This reproduces both routes
// bitwise on the shapes Qwen4 actually copies (R=1..16) and validates the
// proposed fix -- serving the copy in kDecodeRows chunks, the design
// mmvq.hip.cpp:776-779 documents ("the copies serve wide rows through
// kDecodeRows chunks"). Report-only: the current-route divergence is the
// diagnosis target, not a gate.
// ---------------------------------------------------------------------------
struct ProjCase {
  const char* name;
  std::uint32_t rows;  ///< weight rows (per-token output width)
  std::uint32_t cols;  ///< weight cols (per-token input width)
  bool copy;           ///< engine creates a Q4_1 decode copy (Qwen4 default)
  std::uint32_t seed;
};

void RunProjectionRoutes() {
  // Qwen4-35B-A3B real shapes (device print, gpu_probe --rows-audit).
  const ProjCase cases[] = {
      {"ssm_in   (GDN input, 30 linear layers)", 12288, 2048, true,
       0x51A10001U},
      {"attn_qkv (attn input, 10 attn layers)", 9216, 2048, true, 0x51A10002U},
      {"attn_out (attn output, 10 attn layers)", 2048, 4096, true, 0x51A10003U},
      {"ssm_out   (GDN output, no copy)", 2048, 4096, false, 0x51A10004U},
      {"shexp_down (shared-expert down)", 2048, 512, true, 0x51A10005U},
      {"output / lm_head", 248320, 2048, true, 0x51A10006U},
  };
  std::cout << "Stage 1b: Qwen4 projection routes -- decode (Q4_1 copy) vs "
               "DenseBatch>8 (Q8_0 original) vs fixed (copy chunked)\n";
  for (const ProjCase& c : cases) {
    const std::size_t blocks = std::size_t{c.rows} * c.cols / 32;
    HipBuffer<std::uint8_t> orig{blocks * 34};
    const std::vector<std::uint8_t> q8 = MakeQ8_0(c.rows, c.cols, c.seed);
    CheckHip(hipMemcpy(orig.get(), q8.data(), q8.size(), hipMemcpyHostToDevice),
             "upload q8_0");
    HipBuffer<std::uint8_t> copy{blocks * 20 + 4096};  // + tail margin
    if (c.copy) {
      q::RequantQ8_0ToQ4_1(orig.get(), copy.get(), blocks, nullptr);
      CheckHip(hipDeviceSynchronize(), "requant Q4_1");
    }
    const std::vector<float> x =
        MakeValues(std::size_t{kMaxR} * c.cols, c.seed ^ 0x5A5AA5A5U, 0.5F);
    HipBuffer<float> xin{std::size_t{kMaxR} * c.cols};
    CheckHip(hipMemcpy(xin.get(), x.data(), x.size() * sizeof(float),
                       hipMemcpyHostToDevice),
             "upload input");
    HipBuffer<std::uint8_t> xq8{
        qfn_mmq_q8_1_bytes(kMaxR, static_cast<int>(c.cols))};
    HipBuffer<float> base{std::size_t{kMaxR} * c.rows},
        cand{std::size_t{kMaxR} * c.rows}, fix{std::size_t{kMaxR} * c.rows};
    std::vector<float> base_h(base.bytes() / sizeof(float)),
        cand_h(cand.bytes() / sizeof(float)),
        fix_h(fix.bytes() / sizeof(float));

    const auto quantize = [&](std::uint32_t n, bool pad) {
      if (pad) {
        const auto padded = (n + 7) / 8 * 8;
        if (padded != n) {
          CheckHip(
              hipMemset(
                  xq8.get() + qfn_mmq_q8_1_bytes(n, static_cast<int>(c.cols)),
                  0, qfn_mmq_q8_1_bytes(padded - n, static_cast<int>(c.cols))),
              "zero q8 padding");
        }
      }
      RequireQ(qfn_mmq_quantize_q8_1(xin.get(), xq8.get(), static_cast<int>(n),
                                     static_cast<int>(c.cols), nullptr),
               "quantize");
    };
    const auto gemv = [&](const void* w, float* dst, std::uint32_t n, bool q4) {
      RequireQ(q4 ? qfn_mmq_q4_1_dense_vec_preq(
                        w, nullptr, xq8.get(), dst, static_cast<int>(c.rows),
                        static_cast<int>(n), static_cast<int>(c.cols), nullptr)
                  : qfn_mmq_q8_0_dense_vec_preq(
                        w, nullptr, xq8.get(), dst, static_cast<int>(c.rows),
                        static_cast<int>(n), static_cast<int>(c.cols), nullptr),
               "dense GEMV");
    };
    // Bounded per-row diff over the first R rows is inlined in the loop below.
    std::size_t cand_bad = 0, fix_bad = 0;
    for (std::uint32_t cur_R = 1; cur_R <= kMaxR; ++cur_R) {
      const std::uint32_t R = cur_R;
      // Baseline: R independent 1-row decode-route runs (Dense -> Q8Input).
      for (std::uint32_t r = 0; r < R; ++r) {
        RequireQ(qfn_mmq_quantize_q8_1(xin.get() + std::size_t{r} * c.cols,
                                       xq8.get(), 1, static_cast<int>(c.cols),
                                       nullptr),
                 "quantize row");
        gemv(c.copy ? static_cast<const void*>(copy.get())
                    : static_cast<const void*>(orig.get()),
             base.get() + std::size_t{r} * c.rows, 1, c.copy);
      }
      if (R <= 8) {
        // DenseBatch delegates to Dense: one multi-row GEMV on the decode
        // source (the copy when present). The fixed route is identical here.
        quantize(R, false);
        gemv(c.copy ? static_cast<const void*>(copy.get())
                    : static_cast<const void*>(orig.get()),
             cand.get(), R, c.copy);
        CheckHip(hipMemcpy(fix.get(), cand.get(), fix.bytes(),
                           hipMemcpyDeviceToDevice),
                 "copy fix");
      } else {
        quantize(R, true);
        // Current DenseBatch >8: q8 preq chunks over the ORIGINAL weights.
        for (std::uint32_t first = 0; first < R; first += 8) {
          const auto count = std::min(8U, R - first);
          const auto* input =
              xq8.get() + qfn_mmq_q8_1_bytes(first, static_cast<int>(c.cols));
          RequireQ(qfn_mmq_q8_0_dense_vec_preq(
                       orig.get(), nullptr, input,
                       cand.get() + std::size_t{first} * c.rows,
                       static_cast<int>(c.rows), static_cast<int>(count),
                       static_cast<int>(c.cols), nullptr),
                   "batched q8 chunk");
        }
        // Fixed: kDecodeRows chunks over the COPY (q4_1), or the original
        // when no copy exists (then identical to the current route).
        const void* fw = c.copy ? static_cast<const void*>(copy.get())
                                : static_cast<const void*>(orig.get());
        for (std::uint32_t first = 0; first < R; first += 8) {
          const auto count = std::min(8U, R - first);
          const auto* input =
              xq8.get() + qfn_mmq_q8_1_bytes(first, static_cast<int>(c.cols));
          RequireQ(c.copy
                       ? qfn_mmq_q4_1_dense_vec_preq(
                             fw, nullptr, input,
                             fix.get() + std::size_t{first} * c.rows,
                             static_cast<int>(c.rows), static_cast<int>(count),
                             static_cast<int>(c.cols), nullptr)
                       : qfn_mmq_q8_0_dense_vec_preq(
                             fw, nullptr, input,
                             fix.get() + std::size_t{first} * c.rows,
                             static_cast<int>(c.rows), static_cast<int>(count),
                             static_cast<int>(c.cols), nullptr),
                   "fixed chunk");
        }
      }
      CheckHip(hipDeviceSynchronize(), "projection routes");
      CheckHip(hipMemcpy(base_h.data(), base.get(),
                         base_h.size() * sizeof(float), hipMemcpyDeviceToHost),
               "download base");
      CheckHip(hipMemcpy(cand_h.data(), cand.get(),
                         cand_h.size() * sizeof(float), hipMemcpyDeviceToHost),
               "download cand");
      CheckHip(hipMemcpy(fix_h.data(), fix.get(), fix_h.size() * sizeof(float),
                         hipMemcpyDeviceToHost),
               "download fix");
      std::size_t d_cand = 0, d_fix = 0;
      double worst = 0.0;
      for (std::uint32_t r = 0; r < R; ++r) {
        const float* pb = base_h.data() + std::size_t{r} * c.rows;
        const float* pc = cand_h.data() + std::size_t{r} * c.rows;
        const float* pf = fix_h.data() + std::size_t{r} * c.rows;
        if (std::memcmp(pb, pc, std::size_t{c.rows} * sizeof(float)) != 0) {
          ++d_cand;
          for (std::uint32_t i = 0; i < c.rows; ++i)
            if (pb[i] != pc[i])
              worst = std::max(worst, std::fabs(static_cast<double>(pb[i]) -
                                                static_cast<double>(pc[i])));
        }
        if (std::memcmp(pb, pf, std::size_t{c.rows} * sizeof(float)) != 0)
          ++d_fix;
      }
      cand_bad += d_cand;
      fix_bad += d_fix;
      std::cout << "    R=" << R
                << ": current=" << (d_cand == 0 ? "exact" : "DIFFERS") << " ("
                << d_cand << "/" << R << " rows"
                << (d_cand == 0 ? "" : ", max_abs " + std::to_string(worst))
                << ")  fixed=" << (d_fix == 0 ? "exact" : "DIFFERS") << " ("
                << d_fix << "/" << R << ")\n";
    }
    std::cout << "    => " << c.name << ": current route "
              << (cand_bad == 0 ? "exact at all widths"
                                : "DIVERGES above 8 rows")
              << "; fixed (copy chunked) "
              << (fix_bad == 0 ? "exact at all widths" : "DIVERGES") << "\n";
  }
}

std::size_t RunWidths() {
  const std::uint32_t parts = q::HcInjectParts(kHidden);
  const Inputs in(parts);
  const Weights w;
  std::size_t failures = 0;
  std::cout << "batch route vs decode route, Flash-Next shapes (hidden "
            << kHidden << ", rank " << kRank << ", " << kExperts << " experts, "
            << "head rows " << kHeadRows << ")\n";
  for (std::uint32_t rows = 1; rows <= kMaxR; ++rows) {
    Pass reference, candidate;
    reference.n = candidate.n = rows;
    // Both passes carry the same fields; size them together.
    const auto size_pass = [](Pass& p) {
      p.res1.resize(std::size_t{p.n} * kHcDim);
      p.xn1.resize(std::size_t{p.n} * kHcDim);
      p.lo.resize(std::size_t{p.n} * kRank);
      p.hc_gate.resize(std::size_t{p.n} * kHcDim);
      p.mixed.resize(std::size_t{p.n} * kHidden);
      p.inject.resize(std::size_t{p.n} * kStreams * q::HcInjectParts(kHidden));
      p.router.resize(std::size_t{p.n} * (kExperts + 1));
      p.ids.resize(std::size_t{p.n} * kUsed);
      p.weights.resize(std::size_t{p.n} * kUsed);
      p.shexp_up.resize(std::size_t{p.n} * kExpertFf);
      p.shexp_out.resize(std::size_t{p.n} * kHidden);
      p.gate_e.resize(std::size_t{p.n} * kUsed * kExpertFf);
      p.down_e.resize(std::size_t{p.n} * kUsed * kHidden);
      p.block_out.resize(std::size_t{p.n} * kHidden);
      p.res2.resize(std::size_t{p.n} * kHcDim);
      p.xn2.resize(std::size_t{p.n} * kHcDim);
      p.head_mixed.resize(std::size_t{p.n} * kHidden);
      p.logits.resize(std::size_t{p.n} * kHeadRows);
    };
    size_pass(reference);
    size_pass(candidate);
    for (std::uint32_t r = 0; r < rows; ++r)
      RunDecodeRow(w, in, parts, r, &reference);
    RunBatchRoute(w, in, parts, rows, &candidate);
    CheckHip(hipDeviceSynchronize(), "batch route");
    std::cout << "  R=" << rows
              << (rows > 8 ? " (batch route)" : " (delegated)") << ":\n";
    const std::size_t before = failures;
    ComparePass(reference, candidate, failures);
    if (failures == before)
      std::cout << "    exact: all " << rows << " rows, all fields\n";
    if (rows == kMaxR)
      CheckVec4Epilogue(w, candidate.xn1, candidate.hc_gate, rows);
  }
  return failures;
}

}  // namespace

int main() {
  try {
    // Stage 1b diagnostic (report-only): Qwen4 projection routes vs the
    // Q4_1 decode copies the engine's default creates. Runs first so its
    // findings print even if the width gate below were to fail.
    RunProjectionRoutes();
    const std::size_t failures = RunWidths();
    if (failures != 0) {
      std::cerr << "batch route rows depend on the pass width (" << failures
                << " row mismatches)\n";
      return 1;
    }
    std::cout << "batch route exact at R=1..16 (the Vec4 epilogue check is "
                 "report-only)\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}