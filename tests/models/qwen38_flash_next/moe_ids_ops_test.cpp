#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/mmq/qfn_mmq.h"

namespace {

// The model's routing: 512 experts, top-10 without replacement.
constexpr int kExperts = 512;
constexpr int kUsed = 10;

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
  }
}

std::uint32_t NextRandom(std::uint32_t* state) noexcept {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

/// Top-k ids per token without replacement, skewed toward low experts so
/// the buckets are uneven; every 50th token drops one slot (-1).
std::vector<std::int32_t> MakeIds(int n_tokens, std::uint32_t seed) {
  std::vector<std::int32_t> ids(static_cast<std::size_t>(n_tokens) * kUsed);
  for (int t = 0; t < n_tokens; ++t) {
    std::vector<std::int32_t> chosen;
    while (chosen.size() < kUsed) {
      const std::uint32_t r = NextRandom(&seed);
      const int e = static_cast<int>((r % 4 == 0 ? r / 4 : r / 8) % kExperts);
      if (std::find(chosen.begin(), chosen.end(), e) == chosen.end()) {
        chosen.push_back(e);
      }
    }
    if (t % 50 == 7) {
      chosen[3] = -1;
    }
    std::copy(chosen.begin(), chosen.end(),
              ids.begin() + static_cast<std::size_t>(t) * kUsed);
  }
  return ids;
}

struct Maps {
  std::vector<std::int32_t> src1;
  std::vector<std::int32_t> dst;
  std::vector<std::int32_t> bounds;
};

/// llama.cpp's mm_ids_helper contract on the host: rows sorted by expert
/// then assignment order; a negative id is counted below expert 0 and its
/// slot left zero; an id past the experts is dropped.
Maps Reference(const std::vector<std::int32_t>& ids, int n_tokens, int n_used,
               int si1, int sis1) {
  Maps m;
  const std::size_t rows = static_cast<std::size_t>(n_tokens) * n_used;
  m.src1.assign(rows, 0);
  m.dst.assign(rows, 0);
  m.bounds.assign(kExperts + 1, 0);
  std::vector<int> counts(kExperts, 0);
  int negatives = 0;
  for (int t = 0; t < n_tokens; ++t) {
    for (int i = 0; i < n_used; ++i) {
      const std::int32_t e = ids[static_cast<std::size_t>(t) * si1 + i];
      if (e < 0) {
        ++negatives;
      } else if (e < kExperts) {
        ++counts[e];
      }
    }
  }
  int running = negatives;
  for (int e = 0; e < kExperts; ++e) {
    m.bounds[e] = running;
    running += counts[e];
  }
  m.bounds[kExperts] = running;
  std::vector<int> cursor(m.bounds.begin(), m.bounds.end() - 1);
  for (int t = 0; t < n_tokens; ++t) {
    for (int i = 0; i < n_used; ++i) {
      const std::int32_t e = ids[static_cast<std::size_t>(t) * si1 + i];
      if (e < 0 || e >= kExperts) {
        continue;
      }
      const int pos = cursor[e]++;
      m.src1[pos] = t * sis1 + i % 1;
      m.dst[pos] = t * n_used + i;
    }
  }
  return m;
}

Maps Build(const std::vector<std::int32_t>& ids, int n_tokens, int n_used,
           int si1, int sis1) {
  const std::size_t rows = static_cast<std::size_t>(n_tokens) * n_used;
  std::int32_t* d_ids = nullptr;
  std::int32_t* d_src1 = nullptr;
  std::int32_t* d_dst = nullptr;
  std::int32_t* d_bounds = nullptr;
  CheckHip(hipMalloc(&d_ids, ids.size() * 4), "hipMalloc");
  CheckHip(hipMalloc(&d_src1, rows * 4), "hipMalloc");
  CheckHip(hipMalloc(&d_dst, rows * 4), "hipMalloc");
  CheckHip(hipMalloc(&d_bounds, (kExperts + 1) * 4), "hipMalloc");
  CheckHip(hipMemcpy(d_ids, ids.data(), ids.size() * 4, hipMemcpyHostToDevice),
           "upload");
  CheckHip(hipMemset(d_src1, 0, rows * 4), "memset");
  CheckHip(hipMemset(d_dst, 0, rows * 4), "memset");
  if (qfn_mmq_build_ids_maps(d_ids, d_src1, d_dst, d_bounds, kExperts, n_tokens,
                             n_used, 1, si1, sis1, nullptr) != 0) {
    throw std::runtime_error("id map build failed");
  }
  CheckHip(hipDeviceSynchronize(), "id maps");
  Maps m;
  m.src1.resize(rows);
  m.dst.resize(rows);
  m.bounds.resize(kExperts + 1);
  CheckHip(hipMemcpy(m.src1.data(), d_src1, rows * 4, hipMemcpyDeviceToHost),
           "download");
  CheckHip(hipMemcpy(m.dst.data(), d_dst, rows * 4, hipMemcpyDeviceToHost),
           "download");
  CheckHip(hipMemcpy(m.bounds.data(), d_bounds, (kExperts + 1) * 4,
                     hipMemcpyDeviceToHost),
           "download");
  (void)hipFree(d_ids);
  (void)hipFree(d_src1);
  (void)hipFree(d_dst);
  (void)hipFree(d_bounds);
  return m;
}

bool Same(const Maps& a, const Maps& b, const char* what) {
  const bool ok = a.src1 == b.src1 && a.dst == b.dst && a.bounds == b.bounds;
  std::cout << what << ": " << (ok ? "identical" : "DIFFER") << " ("
            << a.bounds.back() << " routed rows)\n";
  if (!ok) {
    for (std::size_t i = 0; i < a.bounds.size(); ++i) {
      if (a.bounds[i] != b.bounds[i]) {
        std::cout << "  first bounds mismatch at " << i << ": " << a.bounds[i]
                  << " vs " << b.bounds[i] << '\n';
        break;
      }
    }
    for (std::size_t i = 0; i < a.src1.size(); ++i) {
      if (a.src1[i] != b.src1[i] || a.dst[i] != b.dst[i]) {
        std::cout << "  first map mismatch at " << i << ": src1 " << a.src1[i]
                  << " vs " << b.src1[i] << ", dst " << a.dst[i] << " vs "
                  << b.dst[i] << '\n';
        break;
      }
    }
  }
  return ok;
}

// Check the router independently of the assignment-map builder: softmax,
// selection without replacement, lowest-index ties, and renormalization.
void CheckRouter(int tokens, int experts, int used, int pattern) {
  namespace q = gufo::models::qwen38_flash_next::rocm;
  const int stride = experts + 1;
  const std::size_t count = static_cast<std::size_t>(tokens) * used;
  constexpr std::int32_t kIdGuard = -771;
  constexpr float kWeightGuard = -71.0F;
  std::vector<float> logits(static_cast<std::size_t>(tokens) * stride,
                            std::numeric_limits<float>::quiet_NaN());
  std::uint32_t random = 0xBADC0FFEU;
  for (int t = 0; t < tokens; ++t) {
    for (int e = 0; e < experts; ++e) {
      const auto bits = NextRandom(&random);
      float value =
          static_cast<float>(static_cast<int>(bits % 16384) - 8192) / 1024.0F;
      if (pattern == 1) {
        value = static_cast<float>(bits % 8);
      } else if (pattern == 2) {
        value = 0.0F;
      } else if (pattern == 3 && e % 3 == 0) {
        value = -std::numeric_limits<float>::infinity();
      }
      logits[static_cast<std::size_t>(t) * stride + e] = value;
    }
  }
  float* d_logits = nullptr;
  float* d_weights = nullptr;
  std::int32_t* d_ids = nullptr;
  CheckHip(hipMalloc(&d_logits, logits.size() * sizeof(float)),
           "router logits");
  CheckHip(hipMalloc(&d_weights, (count + 2) * sizeof(float)),
           "router weights");
  CheckHip(hipMalloc(&d_ids, (count + 2) * sizeof(std::int32_t)), "router ids");
  const std::vector<float> weight_guards(count + 2, kWeightGuard);
  const std::vector<std::int32_t> id_guards(count + 2, kIdGuard);
  CheckHip(hipMemcpy(d_logits, logits.data(), logits.size() * sizeof(float),
                     hipMemcpyHostToDevice),
           "upload logits");
  CheckHip(
      hipMemcpy(d_weights, weight_guards.data(),
                weight_guards.size() * sizeof(float), hipMemcpyHostToDevice),
      "upload weight guards");
  CheckHip(
      hipMemcpy(d_ids, id_guards.data(),
                id_guards.size() * sizeof(std::int32_t), hipMemcpyHostToDevice),
      "upload id guards");
  std::vector<float> first_weights;
  std::vector<std::int32_t> first_ids;
  for (int replay = 0; replay < 2; ++replay) {
    q::RouterTopK(d_logits, stride, d_ids + 1, d_weights + 1, tokens, experts,
                  used, nullptr);
    CheckHip(hipDeviceSynchronize(), "router");
    std::vector<float> weights(count + 2);
    std::vector<std::int32_t> ids(count + 2);
    CheckHip(hipMemcpy(weights.data(), d_weights,
                       weights.size() * sizeof(float), hipMemcpyDeviceToHost),
             "download router weights");
    CheckHip(hipMemcpy(ids.data(), d_ids, ids.size() * sizeof(std::int32_t),
                       hipMemcpyDeviceToHost),
             "download router ids");
    if (weights.front() != kWeightGuard || weights.back() != kWeightGuard ||
        ids.front() != kIdGuard || ids.back() != kIdGuard) {
      throw std::runtime_error("router overwrote output guards");
    }
    if (replay != 0) {
      if (ids != first_ids ||
          !std::equal(weights.begin(), weights.end(), first_weights.begin(),
                      [](float a, float b) {
                        return std::bit_cast<std::uint32_t>(a) ==
                               std::bit_cast<std::uint32_t>(b);
                      })) {
        throw std::runtime_error("router replay differs");
      }
      continue;
    }
    first_weights = weights;
    first_ids = ids;
    for (int t = 0; t < tokens; ++t) {
      const float* row = logits.data() + static_cast<std::size_t>(t) * stride;
      const float maximum = *std::max_element(row, row + experts);
      std::vector<double> probabilities(experts);
      double denominator = 0.0;
      for (int e = 0; e < experts; ++e) {
        probabilities[e] = std::exp(static_cast<double>(row[e]) - maximum);
        denominator += probabilities[e];
      }
      for (double& probability : probabilities) {
        probability /= denominator;
      }
      std::vector<int> order(experts);
      std::iota(order.begin(), order.end(), 0);
      std::partial_sort(order.begin(), order.begin() + used, order.end(),
                        [&](int a, int b) {
                          return probabilities[a] == probabilities[b]
                                     ? a < b
                                     : probabilities[a] > probabilities[b];
                        });
      double sum = 0.0;
      for (int i = 0; i < used; ++i) {
        sum += probabilities[order[i]];
      }
      sum = std::max(sum, 6.103515625e-5);
      for (int i = 0; i < used; ++i) {
        const auto at = 1 + static_cast<std::size_t>(t) * used + i;
        const double expected = probabilities[order[i]] / sum;
        if (ids[at] != order[i] || !std::isfinite(weights[at]) ||
            std::abs(weights[at] - expected) > 2e-6) {
          throw std::runtime_error("router differs from softmax reference");
        }
      }
    }
  }
  (void)hipFree(d_logits);
  (void)hipFree(d_weights);
  (void)hipFree(d_ids);
}

void PutWeightElement(gufo::models::qwen38_flash_next::rocm::WeightType type,
                      std::vector<std::uint8_t>& bytes, std::size_t index,
                      float value) {
  namespace q = gufo::models::qwen38_flash_next::rocm;
  if (type == q::WeightType::kF32) {
    std::memcpy(bytes.data() + index * 4, &value, sizeof(value));
  } else if (type == q::WeightType::kF16) {
    const __half h = __float2half_rn(value);
    std::memcpy(bytes.data() + index * 2, &h, sizeof(h));
  } else {
    const std::uint16_t b =
        static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(value) >> 16);
    std::memcpy(bytes.data() + index * 2, &b, sizeof(b));
  }
}

// RouterFused must match SmallGemm + RouterTopK bit for bit across the
// decode widths, weight types, aligned and scalar paths, guards and replay.
void CheckRouterFused() {
  namespace q = gufo::models::qwen38_flash_next::rocm;
  struct Case {
    q::WeightType type;
    int tokens;
    int experts;
    int k;
    int used;
    int offset;
  };
  const Case cases[] = {
      {q::WeightType::kF32, 1, 256, 2048, 8, 0},
      {q::WeightType::kF32, 4, 256, 2048, 8, 0},
      {q::WeightType::kF32, 8, 512, 512, 10, 0},
      {q::WeightType::kBF16, 3, 64, 517, 6, 0},
      {q::WeightType::kF16, 8, 32, 2048, 4, 0},
      {q::WeightType::kF32, 2, 16, 2048, 3, 1},
  };
  for (const Case& c : cases) {
    const int m = c.experts + 1;
    const std::size_t weight_element = c.type == q::WeightType::kF32 ? 4U : 2U;
    const std::size_t weight_count =
        static_cast<std::size_t>(m) * static_cast<std::size_t>(c.k);
    const std::size_t input_count =
        static_cast<std::size_t>(c.tokens) * static_cast<std::size_t>(c.k);
    std::vector<std::uint8_t> w_bytes((weight_count + c.offset) *
                                      weight_element);
    std::vector<std::uint8_t> x_bytes((input_count + c.offset) * 4U);
    std::uint32_t random =
        0x51A7F00DU ^ static_cast<std::uint32_t>(m * 31 + c.k);
    for (std::size_t i = 0; i < weight_count; ++i) {
      const float v =
          i % 17 == 0
              ? 0.0F
              : (static_cast<float>(NextRandom(&random) % 2001) - 1000.0F) /
                    4000.0F;
      PutWeightElement(c.type, w_bytes, c.offset + i, v);
    }
    for (std::size_t i = 0; i < input_count; ++i) {
      const float v =
          (static_cast<float>(NextRandom(&random) % 2001) - 1000.0F) / 1000.0F;
      PutWeightElement(q::WeightType::kF32, x_bytes, c.offset + i, v);
    }
    void* d_w = nullptr;
    void* d_x = nullptr;
    CheckHip(hipMalloc(&d_w, w_bytes.size()), "router fused weights");
    CheckHip(hipMalloc(&d_x, x_bytes.size()), "router fused input");
    CheckHip(
        hipMemcpy(d_w, w_bytes.data(), w_bytes.size(), hipMemcpyHostToDevice),
        "upload router fused weights");
    CheckHip(
        hipMemcpy(d_x, x_bytes.data(), x_bytes.size(), hipMemcpyHostToDevice),
        "upload router fused input");
    const void* w_ptr =
        static_cast<const std::uint8_t*>(d_w) + c.offset * weight_element;
    const float* x_ptr = reinterpret_cast<const float*>(
        static_cast<const std::uint8_t*>(d_x) + c.offset * 4U);
    const std::size_t logits_count =
        static_cast<std::size_t>(c.tokens) * static_cast<std::size_t>(m);
    const std::size_t slots =
        static_cast<std::size_t>(c.tokens) * static_cast<std::size_t>(c.used);
    float* d_ref_logits = nullptr;
    float* d_ref_weights = nullptr;
    std::int32_t* d_ref_ids = nullptr;
    CheckHip(hipMalloc(&d_ref_logits, logits_count * sizeof(float)),
             "router fused reference logits");
    CheckHip(hipMalloc(&d_ref_weights, slots * sizeof(float)),
             "router fused reference weights");
    CheckHip(hipMalloc(&d_ref_ids, slots * sizeof(std::int32_t)),
             "router fused reference ids");
    q::SmallGemm(w_ptr, c.type, x_ptr, d_ref_logits, c.tokens, m, c.k, nullptr);
    q::RouterTopK(d_ref_logits, m, d_ref_ids, d_ref_weights, c.tokens,
                  c.experts, c.used, nullptr);
    CheckHip(hipDeviceSynchronize(), "router fused reference");
    std::vector<float> ref_logits(logits_count);
    std::vector<float> ref_weights(slots);
    std::vector<std::int32_t> ref_ids(slots);
    CheckHip(hipMemcpy(ref_logits.data(), d_ref_logits,
                       logits_count * sizeof(float), hipMemcpyDeviceToHost),
             "download reference logits");
    CheckHip(hipMemcpy(ref_weights.data(), d_ref_weights, slots * sizeof(float),
                       hipMemcpyDeviceToHost),
             "download reference weights");
    CheckHip(hipMemcpy(ref_ids.data(), d_ref_ids, slots * sizeof(std::int32_t),
                       hipMemcpyDeviceToHost),
             "download reference ids");

    constexpr float kLogitGuard = 12345.0F;
    constexpr float kWeightGuard = -71.0F;
    constexpr std::int32_t kIdGuard = -771;
    void* d_logits = nullptr;
    float* d_weights = nullptr;
    std::int32_t* d_ids = nullptr;
    void* state = nullptr;
    CheckHip(hipMalloc(&d_logits, (logits_count + 2) * sizeof(float)),
             "router fused logits");
    CheckHip(hipMalloc(&d_weights, (slots + 2) * sizeof(float)),
             "router fused weights");
    CheckHip(hipMalloc(&d_ids, (slots + 2) * sizeof(std::int32_t)),
             "router fused ids");
    CheckHip(hipMalloc(&state, q::RouterFusedStateBytes()), "router state");
    CheckHip(hipMemset(state, 0, q::RouterFusedStateBytes()),
             "router state zero");
    for (int replay = 0; replay < 2; ++replay) {
      std::vector<float> logit_guards(logits_count + 2, kLogitGuard);
      std::vector<float> weight_guards(slots + 2, kWeightGuard);
      std::vector<std::int32_t> id_guards(slots + 2, kIdGuard);
      CheckHip(
          hipMemcpy(d_logits, logit_guards.data(),
                    logit_guards.size() * sizeof(float), hipMemcpyHostToDevice),
          "upload logit guards");
      CheckHip(hipMemcpy(d_weights, weight_guards.data(),
                         weight_guards.size() * sizeof(float),
                         hipMemcpyHostToDevice),
               "upload weight guards");
      CheckHip(hipMemcpy(d_ids, id_guards.data(),
                         id_guards.size() * sizeof(std::int32_t),
                         hipMemcpyHostToDevice),
               "upload id guards");
      if (!q::RouterFused(w_ptr, c.type, x_ptr,
                          static_cast<float*>(d_logits) + 1, c.tokens, m, c.k,
                          d_ids + 1, d_weights + 1, c.experts, c.used, state,
                          nullptr)) {
        throw std::runtime_error("router fused rejected a covered shape");
      }
      CheckHip(hipDeviceSynchronize(), "router fused");
      std::vector<float> got_logits(logits_count + 2);
      std::vector<float> got_weights(slots + 2);
      std::vector<std::int32_t> got_ids(slots + 2);
      CheckHip(
          hipMemcpy(got_logits.data(), d_logits,
                    got_logits.size() * sizeof(float), hipMemcpyDeviceToHost),
          "download fused logits");
      CheckHip(
          hipMemcpy(got_weights.data(), d_weights,
                    got_weights.size() * sizeof(float), hipMemcpyDeviceToHost),
          "download fused weights");
      CheckHip(hipMemcpy(got_ids.data(), d_ids,
                         got_ids.size() * sizeof(std::int32_t),
                         hipMemcpyDeviceToHost),
               "download fused ids");
      if (got_logits.front() != kLogitGuard ||
          got_logits.back() != kLogitGuard ||
          got_weights.front() != kWeightGuard ||
          got_weights.back() != kWeightGuard || got_ids.front() != kIdGuard ||
          got_ids.back() != kIdGuard) {
        throw std::runtime_error("router fused overwrote guards");
      }
      const bool logits_match =
          std::memcmp(got_logits.data() + 1, ref_logits.data(),
                      logits_count * sizeof(float)) == 0;
      const bool weights_match =
          std::memcmp(got_weights.data() + 1, ref_weights.data(),
                      slots * sizeof(float)) == 0;
      const bool ids_match = std::memcmp(got_ids.data() + 1, ref_ids.data(),
                                         slots * sizeof(std::int32_t)) == 0;
      if (!logits_match || !weights_match || !ids_match) {
        std::cerr << "fused mismatch type " << static_cast<int>(c.type)
                  << " tokens " << c.tokens << " experts " << c.experts << " k "
                  << c.k << " used " << c.used << " offset " << c.offset
                  << " replay " << replay << " logits " << logits_match
                  << " weights " << weights_match << " ids " << ids_match
                  << '\n';
        for (std::size_t i = 0; i < logits_count; ++i) {
          if (std::bit_cast<std::uint32_t>(got_logits[i + 1]) !=
              std::bit_cast<std::uint32_t>(ref_logits[i])) {
            std::cerr << "  logit " << i << " got " << got_logits[i + 1]
                      << " ref " << ref_logits[i] << '\n';
            break;
          }
        }
        throw std::runtime_error("router fused differs from separate kernels");
      }
    }
    (void)q::RouterFused(w_ptr, q::WeightType::kQ8_0, x_ptr, nullptr, 1, m, c.k,
                         nullptr, nullptr, c.experts, c.used, state, nullptr);
    if (q::RouterFused(w_ptr, c.type, x_ptr, nullptr, 9, m, c.k, nullptr,
                       nullptr, c.experts, c.used, state, nullptr) ||
        q::RouterFused(w_ptr, c.type, x_ptr, nullptr, 1, m, c.k, nullptr,
                       nullptr, c.experts, 33, state, nullptr)) {
      throw std::runtime_error("router fused accepted an uncovered shape");
    }
    (void)hipFree(state);
    (void)hipFree(d_ids);
    (void)hipFree(d_weights);
    (void)hipFree(d_logits);
    (void)hipFree(d_ref_ids);
    (void)hipFree(d_ref_weights);
    (void)hipFree(d_ref_logits);
    (void)hipFree(d_x);
    (void)hipFree(d_w);
  }
  std::cout << "RouterFused exact match, guards and replay: passed\n";
}

// Tail skip: the busiest expert's count sets the cut, assignments below it
// move to that expert with weight 0, guards and negative ids stay untouched,
// and a second pass over the recomputed counts changes nothing.
void CheckTailSkip() {
  namespace q = gufo::models::qwen38_flash_next::rocm;
  constexpr int kTokens = 64;
  constexpr std::int32_t kIdGuard = -771;
  constexpr float kWeightGuard = -71.0F;
  const int slots = kTokens * kUsed;
  std::vector<std::int32_t> ids(static_cast<std::size_t>(slots));
  std::vector<float> weights(static_cast<std::size_t>(slots));
  for (int s = 0; s < slots; ++s) {
    // Expert 0 takes every tenth slot (64 rows); experts 1..200 get a few.
    ids[static_cast<std::size_t>(s)] = s % kUsed == 0 ? 0 : 1 + s % 200;
    weights[static_cast<std::size_t>(s)] = 0.5F + static_cast<float>(s);
  }
  ids[7] = -1;

  std::int32_t* d_ids = nullptr;
  float* d_weights = nullptr;
  std::uint32_t* d_counts = nullptr;
  CheckHip(hipMalloc(&d_ids, (slots + 2) * sizeof(std::int32_t)), "tail ids");
  CheckHip(hipMalloc(&d_weights, (slots + 2) * sizeof(float)), "tail weights");
  CheckHip(hipMalloc(&d_counts, kExperts * sizeof(std::uint32_t)),
           "tail counts");
  std::vector<std::int32_t> guarded_ids(slots + 2, kIdGuard);
  std::vector<float> guarded_weights(slots + 2, kWeightGuard);
  std::copy(ids.begin(), ids.end(), guarded_ids.begin() + 1);
  std::copy(weights.begin(), weights.end(), guarded_weights.begin() + 1);
  CheckHip(hipMemcpy(d_ids, guarded_ids.data(),
                     guarded_ids.size() * sizeof(std::int32_t),
                     hipMemcpyHostToDevice),
           "upload tail ids");
  CheckHip(
      hipMemcpy(d_weights, guarded_weights.data(),
                guarded_weights.size() * sizeof(float), hipMemcpyHostToDevice),
      "upload tail weights");

  std::vector<std::int32_t> last_ids;
  std::vector<float> last_weights;
  for (int pass = 0; pass < 2; ++pass) {
    q::ExpertCounts(d_ids + 1, d_counts, kTokens, kExperts, kUsed, nullptr);
    q::MoeSkipTail(d_ids + 1, d_weights + 1, d_counts, kTokens, kExperts, kUsed,
                   nullptr);
    CheckHip(hipDeviceSynchronize(), "tail skip");
    std::vector<std::int32_t> out_ids(slots + 2);
    std::vector<float> out_weights(slots + 2);
    CheckHip(
        hipMemcpy(out_ids.data(), d_ids, out_ids.size() * sizeof(std::int32_t),
                  hipMemcpyDeviceToHost),
        "download tail ids");
    CheckHip(
        hipMemcpy(out_weights.data(), d_weights,
                  out_weights.size() * sizeof(float), hipMemcpyDeviceToHost),
        "download tail weights");
    if (out_ids.front() != kIdGuard || out_ids.back() != kIdGuard ||
        out_weights.front() != kWeightGuard ||
        out_weights.back() != kWeightGuard) {
      throw std::runtime_error("tail skip overwrote output guards");
    }
    out_ids.erase(out_ids.begin());
    out_ids.pop_back();
    out_weights.erase(out_weights.begin());
    out_weights.pop_back();
    if (pass != 0) {
      if (out_ids != last_ids ||
          !std::equal(out_weights.begin(), out_weights.end(),
                      last_weights.begin())) {
        throw std::runtime_error("tail skip is not idempotent");
      }
      continue;
    }
    for (int s = 0; s < slots; ++s) {
      const auto at = static_cast<std::size_t>(s);
      const bool skipped = ids[at] > 0;
      const std::int32_t expected_id = skipped ? 0 : ids[at];
      const bool id_ok = out_ids[at] == expected_id;
      const bool weight_ok =
          skipped ? out_weights[at] == 0.0F : out_weights[at] == weights[at];
      if (!id_ok || !weight_ok) {
        throw std::runtime_error("tail skip moved the wrong assignments");
      }
    }
    last_ids = out_ids;
    last_weights = out_weights;
  }
  (void)hipFree(d_ids);
  (void)hipFree(d_weights);
  (void)hipFree(d_counts);
  std::cout
      << "Tail skip: cut, target expert, guards and idempotence: passed\n";
}

}  // namespace

int main() {
  try {
    for (int pattern : {0, 1, 2, 3}) {
      CheckRouter(1, 512, 10, pattern);
      CheckRouter(8, 512, 10, pattern);
      CheckRouter(2048, 512, 10, pattern);
    }
    CheckRouter(17, 8, 8, 1);
    CheckRouter(17, 513, 32, 0);
    CheckRouter(17, 1024, 32, 1);
    CheckRouter(17, 1024, 1, 3);
    std::cout << "Router softmax, ties, guards and replay: passed\n";
    CheckRouterFused();
    CheckTailSkip();
    bool ok = true;
    for (int n_tokens : {37, 512, 2048}) {
      const auto ids = MakeIds(n_tokens, 0x1234ABCDU + n_tokens);
      // Gate/up: [n_tokens][kUsed] ids, one activation row per token.
      const Maps pair_ref = Reference(ids, n_tokens, kUsed, kUsed, 1);
      const Maps pair_scan = Build(ids, n_tokens, kUsed, kUsed, 1);
      ok = Same(pair_ref, pair_scan,
                (std::string("gate/up maps, ") + std::to_string(n_tokens) +
                 " tokens")
                    .c_str()) &&
           ok;
      // Down: every (token, slot) row is its own single-expert token.
      const Maps down_ref = Reference(ids, n_tokens * kUsed, 1, 1, 1);
      const Maps down_scan = Build(ids, n_tokens * kUsed, 1, 1, 1);
      ok = Same(down_ref, down_scan,
                (std::string("down maps, ") + std::to_string(n_tokens) +
                 " tokens")
                    .c_str()) &&
           ok;
    }
    return ok ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
