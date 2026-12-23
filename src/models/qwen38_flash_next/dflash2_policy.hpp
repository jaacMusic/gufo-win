#ifndef GUFO_MODELS_QWEN38_FLASH_NEXT_DFLASH2_POLICY_HPP_
#define GUFO_MODELS_QWEN38_FLASH_NEXT_DFLASH2_POLICY_HPP_

// DFlash2 width policy (RadixArk qwen4exp_engine/dflash2_policy.hpp).
// shortcut: priors and timings are the upstream Qwen4-35B-A3B table, not
// measured on this fork; recalibrate if the A/B shows weak widths.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "src/models/qwen38_flash_next/dflash2.hpp"
namespace gufo::models::qwen38_flash_next {

/// Cycle timings (ms) and acceptance priors of Qwen4-35B-A3B with its
/// DFlash2 drafter, measured on gfx1151 (upstream traits.cpp).
struct Dflash2PolicyTable {
  std::array<double, 9> one{}, base{};
  std::array<double, 3> slope{};
  /// What a pass of several sessions adds each time its rows pass a multiple
  /// of eight, where its launches split.
  double step = 0;
  double draft = 0, draft_per_session = 0;
  std::array<double, 14> greedy_prior{}, sampled_prior{};
  bool long_run_rate = false;
};

// RadixArk's DFlash2 drafter (Q4_K_M), gfx1151, UD-Q4_K_XL target (upstream
// traits.cpp, measured 2026-12-22/23). One session's costs are the mean
// cycles of served requests at short context (2,500 cycles, adaptive widths):
// 17.0, 18.9, 20.7, 22.4, 24.3, 26.1, 27.6 and 29.7 ms for 1..8 rows, 1.6 ms
// of them the drafter's pass. Several sessions' costs fit 5,400 served cycles
// of 2, 3, 4, 6 and 8 users (rms 0.3-0.9 ms); 5 and 7 are interpolated.
// Priors measured with every draft verified: 20 prompts (chat, code, maths,
// tool calls; English, German and Spanish) x 320 tokens, thinking on and off,
// greedy and at the default sampling of each mode.
inline constexpr Dflash2PolicyTable kDflash2Policy{
    .one = {0.0, 15.4, 17.3, 19.1, 20.8, 22.7, 24.5, 26.0, 28.1},
    .base = {0.0, 15.4, 19.3, 23.3, 26.9, 30.0, 32.7, 36.5, 40.2},
    .slope = {1.8, 1.6, 1.65},
    .step = 2.5,
    .draft = 1.6,
    .draft_per_session = 0.49,
    .greedy_prior = {0.10, 0.10, 0.17, 0.25, 0.36, 0.45, 0.53, 0.63, 0.72, 0.83,
                     0.91, 0.95, 0.97, 0.995},
    .sampled_prior = {0.14, 0.14, 0.21, 0.29, 0.37, 0.43, 0.49, 0.60, 0.69,
                      0.81, 0.89, 0.94, 0.97, 0.995},
    .long_run_rate = true,
};

/// P(accepted | the drafter's probability), as running counts that start
/// from a measured prior. Tenths below 0.9, then bins by how close to 1.
class Dflash2Calibration {
public:
  static constexpr std::size_t kBins = 14;
  /// The model's measured priors (Dflash2PolicyTable): greedy or sampled.
  /// Sampled positions are binned by their top candidate's probability.
  Dflash2Calibration(const Dflash2PolicyTable& table, bool sampled)
      : Dflash2Calibration(sampled ? table.sampled_prior : table.greedy_prior) {
  }
  explicit Dflash2Calibration(const std::array<double, kBins>& prior) {
    for (std::size_t b = 0; b < kBins; ++b) {
      seen_[b] = kPriorWeight;
      hit_[b] = kPriorWeight * prior[b];
    }
  }
  [[nodiscard]] double Estimate(float p) const {
    const std::size_t b = Bin(p);
    return hit_[b] / seen_[b];
  }
  void Observe(float p, bool accepted) {
    const std::size_t b = Bin(p);
    seen_[b] += 1;
    hit_[b] += accepted ? 1 : 0;
    if (seen_[b] > kWindow) {  // forget slowly
      seen_[b] *= 0.5;
      hit_[b] *= 0.5;
    }
  }

private:
  static constexpr double kPriorWeight = 16, kWindow = 1024;
  static std::size_t Bin(float p) {
    if (p != p)  // NaN: the lowest bin
      p = 0.f;
    if (p < 0.9f)
      return static_cast<std::size_t>(std::clamp(p * 10.f, 0.f, 8.f));
    constexpr std::array<float, 4> edge{0.95f, 0.98f, 0.99f, 0.998f};
    std::size_t b = 9;
    for (const float e : edge)
      b += p >= e ? 1 : 0;
    return b;
  }
  std::array<double, kBins> seen_{}, hit_{};
};

/// An uninformed prior for a calibration of chain survival: each bin starts
/// at its own estimate.
[[nodiscard]] inline std::array<double, Dflash2Calibration::kBins>
Dflash2ChainPrior() {
  return {0.05, 0.15, 0.25,  0.35,  0.45,  0.55,  0.65,
          0.75, 0.85, 0.925, 0.965, 0.985, 0.994, 0.999};
}

/// Observed over estimated survival of recent chains, decaying quickly: a
/// correction for survival estimates whose accuracy depends on context.
class Dflash2ChainRatio {
public:
  [[nodiscard]] double Ratio() const {
    return std::min(observed_ / estimated_, 1.5);
  }
  void Observe(double estimate, bool survived) {
    observed_ = kDecay * observed_ + (survived ? 1.0 : 0.0);
    estimated_ = kDecay * estimated_ + estimate;
  }

private:
  static constexpr double kDecay = 0.8;
  double observed_{1.0}, estimated_{1.0};
};

/// Cycle costs in milliseconds: the model's table (Dflash2PolicyTable), a
/// verification pass over `rows` rows of `sessions` sessions and the
/// drafter's pass over the sessions' blocks. Context costs little (GDN layers
/// and sparse attention): at 30K tokens one session's pass takes about 1 ms
/// more at any width, four sessions' a few ms (Flash-Next's term, every
/// model's).
class Dflash2Costs {
public:
  static constexpr int kMaxRows = 64;
  explicit Dflash2Costs(const Dflash2PolicyTable& table) : t_(&table) {}
  /// Without `stepped` the table's step is spread over the rows, for a search
  /// that ends at the first row that does not pay.
  [[nodiscard]] double Verify(int rows, std::uint32_t context = 0,
                              int sessions = 1, bool stepped = true) const {
    sessions = std::clamp(sessions, 1, 8);
    rows = std::max(rows, sessions);
    double ms;
    if (sessions == 1 && rows <= 8) {
      ms = t_->one[rows];  // one session: measured per width
    } else {
      // sessions x one row, then the per-row slope of a batch
      const double slope = t_->slope[sessions <= 3 ? 0 : sessions == 4 ? 1 : 2];
      ms = t_->base[sessions] + slope * (rows - sessions) +
           t_->step * (stepped ? (rows - 1) / 8 - (sessions - 1) / 8
                               : (rows - sessions) / 8.0);
    }
    const double k = std::min<double>(context, 262144) / 4096.0;
    ms += k * (0.1 * sessions + 0.02 * (rows - sessions));
    return ms;
  }
  [[nodiscard]] double Draft(int sessions) const {
    return t_->draft + t_->draft_per_session * (std::max(sessions, 1) - 1);
  }
  /// Whether a session's width maximises its long-run rate.
  [[nodiscard]] bool long_run_rate() const { return t_->long_run_rate; }

private:
  const Dflash2PolicyTable* t_;
};

/// The number of drafts (0 .. n) to verify after drafting n, given each
/// position's top-candidate probability: argmax over W of E[emitted] / cost,
/// with E = 1 + the survival of each prefix and cost = the drafting already
/// spent + Verify(W + 1). Without `lookahead` (sampled drafts) the first W
/// whose successor does not raise the rate ends the search, so draft W + 1
/// is kept or dropped by p[0..W] alone.
[[nodiscard]] inline int ChooseDflash2Width(const float* p, int n,
                                            const Dflash2Calibration& cal,
                                            const Dflash2Costs& costs,
                                            std::uint32_t context,
                                            double draft_ms, bool lookahead) {
  double survive = 1, expect = 1;
  int best = 0;
  double best_rate = 1 / (draft_ms + costs.Verify(1, context));
  for (int w = 1; w <= n; ++w) {
    survive *= cal.Estimate(p[w - 1]);
    expect += survive;
    const double rate = expect / (draft_ms + costs.Verify(w + 1, context));
    if (rate > best_rate) {
      best_rate = rate;
      best = w;
    } else if (!lookahead) {
      break;
    }
  }
  return best;
}

/// A running estimate of a session's long-run rate (emitted tokens per
/// modeled millisecond): an exponential average over its past cycles of their
/// emitted tokens over the cost table's price of the cycle. Never request
/// timings: a seeded sampled request replays the same widths.
class Dflash2Rate {
public:
  explicit Dflash2Rate(const Dflash2Costs& costs)
      : costs_(costs), rate_(2.0 / (costs.Draft(1) + costs.Verify(2))) {}
  [[nodiscard]] double rate() const { return rate_; }
  void Observe(std::uint32_t emitted, std::uint32_t verified,
               std::uint32_t context) {
    const double ms = costs_.Draft(1) +
                      costs_.Verify(1 + static_cast<int>(verified), context);
    rate_ += kAlpha * (static_cast<double>(emitted) / ms - rate_);
  }

private:
  static constexpr double kAlpha = 0.05;
  Dflash2Costs costs_;
  double rate_;
};

/// The number of drafts (0 .. n) to verify that maximises E[emitted] - rate x
/// cost, `rate` the session's long-run rate (Dflash2Rate): draft w pays when
/// the chance that it survives exceeds rate x its row's price. This
/// maximises the long-run rate (Dinkelbach's rule); ChooseDflash2Width's
/// per-cycle ratio verifies too much in weak cycles and too little in strong
/// ones. Without `lookahead` (sampled drafts) the first draft that does not
/// pay ends the search.
[[nodiscard]] inline int ChooseDflash2WidthAtRate(const float* p, int n,
                                                  const Dflash2Calibration& cal,
                                                  const Dflash2Costs& costs,
                                                  std::uint32_t context,
                                                  double rate, bool lookahead) {
  double survive = 1, gain = 0, best_gain = 0;
  int best = 0;
  for (int w = 1; w <= n; ++w) {
    survive *= cal.Estimate(p[w - 1]);
    gain += survive -
            rate * (costs.Verify(w + 1, context) - costs.Verify(w, context));
    if (gain > best_gain) {
      best_gain = gain;
      best = w;
    } else if (!lookahead) {
      break;
    }
  }
  return best;
}

/// A session's width when it verifies alone (or as a sampled session of a
/// batch): the model's rule (Dflash2Costs::long_run_rate).
[[nodiscard]] inline int ChooseDflash2SessionWidth(
    const float* p, int n, const Dflash2Calibration& cal,
    const Dflash2Costs& costs, const Dflash2Rate& rate, std::uint32_t context,
    bool lookahead) {
  return costs.long_run_rate()
             ? ChooseDflash2WidthAtRate(p, n, cal, costs, context, rate.rate(),
                                        lookahead)
             : ChooseDflash2Width(p, n, cal, costs, context, costs.Draft(1),
                                  lookahead);
}

/// Widths of a batched cycle (several sessions in one verification pass):
/// rows go one at a time to the session whose next draft is the most likely
/// to survive, and the row count that maximises E[emitted] / (draft +
/// Verify(rows)) is kept. `fixed_rows` rows of `fixed_sessions` other
/// sessions share the pass (each counted as one emitted token). Without
/// `lookahead` (a sampled session takes part) the first row that does not
/// raise the rate ends the search, as in ChooseDflash2Width.
/// `copies[i]` (default 1) sessions share session i's history and drafts
/// (identical requests arriving together): each of its drafts takes that many
/// rows, so the copies keep one width and stay in lockstep.
inline void ChooseDflash2BatchWidths(
    int sessions, const float* const* p, const int* n,
    const Dflash2Calibration* const* cal, const Dflash2Costs& costs,
    std::uint32_t context, double draft_ms, bool lookahead, int* w,
    int fixed_rows = 0, int fixed_sessions = 0, const int* copies = nullptr) {
  const auto copy = [&](int i) { return copies ? copies[i] : 1; };
  int all = fixed_sessions;
  for (int i = 0; i < sessions; ++i)
    all += copy(i);
  std::array<double, 8> survive{};
  std::array<int, 8> at{};
  std::array<int, Dflash2Costs::kMaxRows + 1> order{};
  for (int i = 0; i < sessions; ++i) {
    survive[i] = 1;
    w[i] = 0;
  }
  int rows = all - fixed_sessions + fixed_rows;
  double expect = rows;
  double best_rate =
      expect / (draft_ms + costs.Verify(rows, context, all, lookahead));
  int steps = 0, best_steps = 0;
  for (;;) {
    int pick = -1;
    double gain = 0;
    for (int i = 0; i < sessions; ++i) {
      if (at[i] >= n[i] || rows + copy(i) > Dflash2Costs::kMaxRows)
        continue;
      const double g = survive[i] * cal[i]->Estimate(p[i][at[i]]);
      if (pick < 0 || g > gain) {
        pick = i;
        gain = g;
      }
    }
    if (pick < 0)
      break;
    survive[pick] *= cal[pick]->Estimate(p[pick][at[pick]]);
    ++at[pick];
    order[steps++] = pick;
    rows += copy(pick);
    expect += gain * copy(pick);
    const double rate =
        expect / (draft_ms + costs.Verify(rows, context, all, lookahead));
    if (rate > best_rate) {
      best_rate = rate;
      best_steps = steps;
    } else if (!lookahead) {
      break;
    }
  }
  for (int s = 0; s < best_steps; ++s)
    ++w[order[s]];
}

/// Groups `items` into classes of duplicates (`same(a, b)`), in order of
/// first appearance: slot[i] is item i's class, leader[k] the first member of
/// class k and copies[k] its size. Returns the number of classes.
template<typename Same>
int GroupDflash2Copies(int items, Same&& same, int* leader, int* slot,
                       int* copies) {
  int classes = 0;
  for (int i = 0; i < items; ++i) {
    int k = 0;
    while (k < classes && !same(leader[k], i))
      ++k;
    slot[i] = k;
    if (k < classes) {
      ++copies[k];
      continue;
    }
    leader[classes] = i;
    copies[classes++] = 1;
  }
  return classes;
}

/// Whether two proposals drafted the same block after the same anchor.
[[nodiscard]] inline bool SameDflash2Drafts(const Dflash2::Request& x,
                                            const Dflash2::Request& y) {
  return x.anchor == y.anchor && x.n == y.n &&
         std::equal(x.tokens.begin(), x.tokens.begin() + x.n,
                    y.tokens.begin()) &&
         std::equal(x.top.begin(), x.top.begin() + x.n, y.top.begin());
}

}  // namespace gufo::models::qwen38_flash_next

#endif  // GUFO_MODELS_QWEN38_FLASH_NEXT_DFLASH2_POLICY_HPP_
