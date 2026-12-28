#ifndef GUFO_MODELS_QWEN38_FLASH_NEXT_TIMED_ROUTER_HPP_
#define GUFO_MODELS_QWEN38_FLASH_NEXT_TIMED_ROUTER_HPP_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace gufo::models::qwen38_flash_next {

// Timed drafter choice, ported from Super Roc's SUPERROC_FN_DFLASH_TIMED
// (kingjones30/superroc a382cd80, MIT). This header is standalone policy
// only: no engine, device or model-speed constants. The engine times actual
// single-user DecodeStep cycles (greedy or sampled; the target verifies every
// draft either way) with steady_clock and feeds each finished cycle here; the
// router first measures both real alternatives
// (interleaved trial cycles, no shadow decoding), then chooses by aggregate
// elapsed time per accepted draft (anchor excluded), never by averaging
// per-cycle rates. Committed tokens including anchors are tallied and logged
// beside the throughput numbers.
//
// After the decision the locked side is watched in disjoint 12-cycle valid
// windows. A slipped window past the cooldown re-opens the trial (the
// NeuralSplice item-3 cooldown/retry delta); the last locked choice survives
// a reset or an aborted re-trial so the caller can fall back to it.
//
// CPU tests can drive this class directly: construct, ask NextRoute(),
// Observe() synthetic cycles, and check Choice()/DecisionReason(). Useful
// cases: equal costs keep DFlash (hysteresis), a clearly cheaper MTP wins,
// zero-acceptance cycles still decide on committed anchors, stopped/copy/
// partial cycles are invalid and do not fill the trial quota, and Abort()
// leaves Choice() empty so the caller keeps its old policy.

enum class TimedRoute : std::uint32_t { kMtp = 0, kDFlash = 1 };

inline constexpr const char* TimedRouteName(TimedRoute route) noexcept {
  return route == TimedRoute::kDFlash ? "dflash" : "mtp";
}

/// Why a finished cycle did not count as a trial sample.
enum class TimedInvalid : std::uint32_t {
  kNone = 0,
  kError,
  kNotSpeculative,
  kCopy,
  kStopped,
  kPartialBudget,
  kZeroCommitted,
  kBadClock,
  kBadCounts,
};

inline constexpr const char* TimedInvalidName(TimedInvalid why) noexcept {
  switch (why) {
    case TimedInvalid::kNone:
      return "none";
    case TimedInvalid::kError:
      return "error";
    case TimedInvalid::kNotSpeculative:
      return "not_speculative";
    case TimedInvalid::kCopy:
      return "copy";
    case TimedInvalid::kStopped:
      return "stopped";
    case TimedInvalid::kPartialBudget:
      return "partial_budget";
    case TimedInvalid::kZeroCommitted:
      return "zero_committed";
    case TimedInvalid::kBadClock:
      return "bad_clock";
    case TimedInvalid::kBadCounts:
      return "bad_counts";
  }
  return "unknown";
}

/// Engine-side facts about one finished cycle that decide validity. Prefill
/// never reaches here (only DecodeStep is timed).
struct TimedSampleFlags {
  bool ok{true};            ///< the step succeeded
  bool speculative{false};  ///< it attempted a speculative step
  bool copy{false};         ///< prompt-lookup copies were in the chain
  bool stopped{false};      ///< the step ended on a stop token
  bool partial{false};      ///< the step filled the remaining token budget
};

/// Aggregate nanoseconds per accepted draft for routing. Also keep the
/// cost per committed row for detecting slowdown after a DFlash win.
struct TimedAggregate {
  std::uint32_t cycles{0};   ///< valid trial cycles
  std::uint32_t invalid{0};  ///< finished cycles rejected by the flags above
  std::int64_t total_ns{0};
  std::uint64_t committed{0};  ///< committed rows, guaranteed anchor included
  std::uint64_t accepted{0};   ///< accepted speculative tokens, anchor excluded
  [[nodiscard]] std::optional<double> NsPerAccepted() const noexcept {
    if (accepted == 0 || total_ns <= 0)
      return std::nullopt;
    return static_cast<double>(total_ns) / static_cast<double>(accepted);
  }
  [[nodiscard]] std::optional<double> NsPerToken() const noexcept {
    if (committed == 0 || total_ns <= 0)
      return std::nullopt;
    return static_cast<double>(total_ns) / static_cast<double>(committed);
  }
};

class TimedRouter {
public:
  struct Config {
    /// Valid cycles measured per side before choosing (8 MTP + 8 DFlash).
    std::uint32_t trial_cycles{8};
    /// Total observations (valid + invalid) before the trial gives up and
    /// the caller falls back to its previous policy.
    std::uint32_t max_observations{32};
    /// Hysteresis band bounds. The band itself is measured (see Decide);
    /// these only keep it sane. They are policy fractions, not speeds.
    double min_band{0.02};
    double max_band{0.06};
    /// Post-decision cycles before a slipped watch window may re-open the
    /// trial (cooldown between decisions, as in the NeuralSplice router).
    std::uint32_t cooldown_cycles{24};
  };

  TimedRouter() noexcept : TimedRouter(Config{}) {}
  explicit TimedRouter(Config config) noexcept : config_(config) {
    config_.trial_cycles =
        std::clamp<std::uint32_t>(config_.trial_cycles, 1, 16);
    config_.max_observations =
        std::max(config_.max_observations, 2 * config_.trial_cycles);
    config_.min_band = std::clamp(config_.min_band, 0.0, 0.5);
    config_.max_band = std::clamp(config_.max_band, config_.min_band, 0.5);
  }

  /// Start a fresh trial (initial measurement or post-slip re-measure). The
  /// last locked choice persists for LockedRoute() across reset and abort.
  void Reset() noexcept {
    sides_ = {};
    watch_ = {};
    costs_ = {};
    observations_ = 0;
    post_decision_cycles_ = 0;
    decided_ = false;
    aborted_ = false;
    choice_ = TimedRoute::kDFlash;
    reason_ = "none";
    abort_reason_ = "none";
    band_ = 0.0;
  }

  [[nodiscard]] const Config& config() const noexcept { return config_; }
  [[nodiscard]] bool InTrial() const noexcept { return !decided_ && !aborted_; }
  [[nodiscard]] bool Decided() const noexcept { return decided_; }
  [[nodiscard]] bool Aborted() const noexcept { return aborted_; }
  /// The chosen route once Decided(); empty while trialling or after Abort,
  /// so an aborted trial can never silently pick a side.
  [[nodiscard]] std::optional<TimedRoute> Choice() const noexcept {
    if (!decided_)
      return std::nullopt;
    return choice_;
  }
  /// Last decided route, kept across Reset()/Abort() of a later trial so a
  /// failed re-measurement falls back to the lock instead of the default.
  [[nodiscard]] std::optional<TimedRoute> LockedRoute() const noexcept {
    return locked_;
  }
  [[nodiscard]] const char* DecisionReason() const noexcept { return reason_; }
  [[nodiscard]] const char* AbortReason() const noexcept {
    return abort_reason_;
  }
  /// Measured hysteresis band used by Decide(); 0 before any decision.
  [[nodiscard]] double Band() const noexcept { return band_; }
  [[nodiscard]] bool AnySamples() const noexcept { return observations_ != 0; }
  [[nodiscard]] const TimedAggregate& Aggregate(TimedRoute r) const noexcept {
    return sides_[static_cast<std::size_t>(r)];
  }

  /// Route the next eligible cycle should take. Trial cycles interleave the
  /// two sides so both are measured on nearby text; after a decision this is
  /// the choice; after Abort it is empty (caller keeps its old policy).
  [[nodiscard]] std::optional<TimedRoute> NextRoute() const noexcept {
    if (aborted_)
      return std::nullopt;
    if (decided_)
      return choice_;
    const auto& mtp = Aggregate(TimedRoute::kMtp);
    const auto& dfl = Aggregate(TimedRoute::kDFlash);
    if (mtp.cycles >= config_.trial_cycles)
      return TimedRoute::kDFlash;
    if (dfl.cycles >= config_.trial_cycles)
      return TimedRoute::kMtp;
    return mtp.cycles <= dfl.cycles ? TimedRoute::kMtp : TimedRoute::kDFlash;
  }

  struct Observation {
    bool counted{false};  ///< filled one trial slot
    TimedInvalid invalid{TimedInvalid::kNone};
    bool decided_now{false};  ///< this sample completed the trial
    bool aborted_now{false};  ///< this sample exhausted the trial
    bool retrial_now{false};  ///< locked route slipped after cooldown
  };

  /// Records one finished actual cycle. `committed` includes the guaranteed
  /// anchor; `accepted_spec` excludes it. A zero-acceptance cycle is valid:
  /// its committed anchor still prices the side honestly. Invalid cycles are
  /// tallied per side and never fill the quota.
  Observation Observe(TimedRoute route, std::int64_t elapsed_ns,
                      std::uint32_t committed, std::uint32_t accepted_spec,
                      TimedSampleFlags flags) noexcept {
    if (aborted_)
      return {};
    if (decided_) {
      // Watch only the locked route's valid cycles; invalid ones still count
      // toward the cooldown so a flaky stretch cannot re-open the trial.
      ++post_decision_cycles_;
      if (route != choice_ || Classify(elapsed_ns, committed, accepted_spec,
                                       flags) != TimedInvalid::kNone)
        return {};
      watch_.total_ns += elapsed_ns;
      watch_.committed += committed;
      watch_.accepted += accepted_spec;
      if (++watch_.cycles < kWatchCycles)
        return {};
      const auto active_a = watch_.NsPerAccepted();
      const auto active_t = watch_.NsPerToken();
      const auto& other =
          Aggregate(route == TimedRoute::kDFlash ? TimedRoute::kMtp
                                                 : TimedRoute::kDFlash);
      const auto other_a = other.NsPerAccepted();
      const auto other_t = other.NsPerToken();
      const bool slipped = !active_a ||
                           (other_a && *active_a > *other_a * (1.0 + band_)) ||
                           (other_t && *active_t > *other_t * (1.0 + band_));
      watch_ = {};
      const bool retrial =
          slipped && post_decision_cycles_ >= config_.cooldown_cycles;
      return {.counted = false, .retrial_now = retrial};
    }
    if (Aggregate(route).cycles >= config_.trial_cycles)
      return {};
    ++observations_;
    auto& side = sides_[static_cast<std::size_t>(route)];
    const TimedInvalid why =
        Classify(elapsed_ns, committed, accepted_spec, flags);
    if (why != TimedInvalid::kNone) {
      ++side.invalid;
      Observation out{.counted = false, .invalid = why};
      if (observations_ >= config_.max_observations) {
        Abort("trial_exhausted");
        out.aborted_now = true;
      }
      return out;
    }
    side.total_ns += elapsed_ns;
    side.committed += committed;
    side.accepted += accepted_spec;
    // Per-cycle costs only measure spread for the hysteresis band; the
    // decision itself uses the aggregates above.
    auto& costs = costs_[static_cast<std::size_t>(route)];
    if (side.cycles < costs.size()) {
      costs[side.cycles] =
          static_cast<double>(elapsed_ns) / static_cast<double>(committed);
    }
    ++side.cycles;
    Observation out{.counted = true};
    if (Aggregate(TimedRoute::kMtp).cycles >= config_.trial_cycles &&
        Aggregate(TimedRoute::kDFlash).cycles >= config_.trial_cycles) {
      Decide();
      out.decided_now = decided_;
      out.aborted_now = aborted_;
    } else if (observations_ >= config_.max_observations) {
      Abort("trial_exhausted");
      out.aborted_now = true;
    }
    return out;
  }

  /// Gives up without choosing (bridge desync, step error, route mismatch).
  /// `reason` must be a string literal; the caller logs it verbatim.
  void Abort(const char* reason) noexcept {
    if (!InTrial())
      return;
    aborted_ = true;
    abort_reason_ = reason != nullptr ? reason : "abort";
    reason_ = abort_reason_;
  }

private:
  static TimedInvalid Classify(std::int64_t elapsed_ns, std::uint32_t committed,
                               std::uint32_t accepted_spec,
                               TimedSampleFlags f) noexcept {
    if (!f.ok)
      return TimedInvalid::kError;
    if (!f.speculative)
      return TimedInvalid::kNotSpeculative;
    if (f.copy)
      return TimedInvalid::kCopy;
    if (f.stopped)
      return TimedInvalid::kStopped;
    if (f.partial)
      return TimedInvalid::kPartialBudget;
    if (committed == 0)
      return TimedInvalid::kZeroCommitted;
    if (elapsed_ns <= 0)
      return TimedInvalid::kBadClock;
    // Accepted speculative tokens can never exceed committed minus the anchor.
    if (static_cast<std::uint64_t>(accepted_spec) + 1 != committed)
      return TimedInvalid::kBadCounts;
    return TimedInvalid::kNone;
  }

  /// Relative per-cycle cost range of one side; 0 with fewer than 2 cycles.
  [[nodiscard]] double Spread(TimedRoute r) const noexcept {
    const auto& side = Aggregate(r);
    const auto cost = side.NsPerToken();
    if (!cost || side.cycles < 2 || *cost <= 0.0)
      return 0.0;
    const auto& costs = costs_[static_cast<std::size_t>(r)];
    double lo = costs[0], hi = costs[0];
    for (std::uint32_t i = 1; i < side.cycles && i < costs.size(); ++i) {
      lo = std::min(lo, costs[i]);
      hi = std::max(hi, costs[i]);
    }
    return (hi - lo) / *cost;
  }

  void Decide() noexcept {
    const auto& m = Aggregate(TimedRoute::kMtp);
    const auto& d = Aggregate(TimedRoute::kDFlash);
    const auto mtp = m.NsPerAccepted();
    const auto dfl = d.NsPerAccepted();
    // Failed proposals still cost time. When neither path accepts even
    // one draft, compare the real cost of the guaranteed anchors.
    if (!mtp && !dfl) {
      Finish(m.total_ns <= d.total_ns ? TimedRoute::kMtp : TimedRoute::kDFlash,
             "anchors_only");
      return;
    }
    if (!mtp) {
      Finish(TimedRoute::kDFlash, "no_mtp_accept");
      return;
    }
    if (!dfl) {
      Finish(TimedRoute::kMtp, "no_dflash_accept");
      return;
    }
    // Measured hysteresis: noisier trials (wider per-cycle spread on either
    // side) demand a larger aggregate win before leaving the incumbent.
    // DFlash is the incumbent because it is today's eligible default route.
    band_ = std::clamp(
        0.25 * (Spread(TimedRoute::kMtp) + Spread(TimedRoute::kDFlash)),
        config_.min_band, config_.max_band);
    if (*mtp < *dfl * (1.0 - band_)) {
      Finish(TimedRoute::kMtp, "mtp_faster");
      return;
    }
    if (*dfl < *mtp * (1.0 - band_)) {
      Finish(TimedRoute::kDFlash, "dflash_faster");
      return;
    }
    Finish(TimedRoute::kDFlash, "hysteresis_dflash");
  }

  void Finish(TimedRoute choice, const char* reason) noexcept {
    decided_ = true;
    choice_ = choice;
    locked_ = choice;
    reason_ = reason;
    watch_ = {};
    post_decision_cycles_ = 0;
  }

  static constexpr std::uint32_t kWatchCycles = 12;

  TimedAggregate watch_{};
  Config config_;
  std::array<TimedAggregate, 2> sides_{};
  std::array<std::array<double, 16>, 2> costs_{};
  std::uint32_t observations_{0};
  std::uint32_t post_decision_cycles_{0};
  bool decided_{false};
  bool aborted_{false};
  TimedRoute choice_{TimedRoute::kDFlash};
  std::optional<TimedRoute> locked_;
  const char* reason_{"none"};
  const char* abort_reason_{"none"};
  double band_{0.0};
};

}  // namespace gufo::models::qwen38_flash_next

#endif  // GUFO_MODELS_QWEN38_FLASH_NEXT_TIMED_ROUTER_HPP_