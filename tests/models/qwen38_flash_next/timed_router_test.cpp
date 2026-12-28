// Timed drafter routing policy (timed_router.hpp): ported from Super Roc's
// SUPERROC_FN_DFLASH_TIMED (a382cd80). Interleaved trial cycles of both
// drafters decide by aggregate elapsed per accepted draft behind a measured
// hysteresis band; invalid cycles never fill the quota; an aborted or
// undecided trial leaves the choice empty so the caller keeps its old policy.
#include "src/models/qwen38_flash_next/timed_router.hpp"

#include <cstdio>
#include <string_view>

namespace qfn = gufo::models::qwen38_flash_next;

namespace {
int g_fail = 0;
#define REQUIRE(c)                                                      \
  do {                                                                  \
    if (!(c)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
      ++g_fail;                                                         \
    }                                                                   \
  } while (0)

qfn::TimedSampleFlags Greedy() {
  qfn::TimedSampleFlags flags;
  flags.ok = true;
  flags.speculative = true;
  return flags;
}

// One finished cycle. Committed rows include the guaranteed anchor; accepted
// speculative tokens exclude it (a valid cycle has accepted + 1 == committed).
qfn::TimedRouter::Observation Feed(
    qfn::TimedRouter& router, qfn::TimedRoute route, std::int64_t ns,
    std::uint32_t committed, std::uint32_t accepted,
    const qfn::TimedSampleFlags& flags = Greedy()) {
  return router.Observe(route, ns, committed, accepted, flags);
}
}  // namespace

int main() {
  REQUIRE(std::string_view(qfn::TimedRouteName(qfn::TimedRoute::kMtp)) ==
          "mtp");
  REQUIRE(std::string_view(qfn::TimedRouteName(qfn::TimedRoute::kDFlash)) ==
          "dflash");
  REQUIRE(std::string_view(qfn::TimedInvalidName(
              qfn::TimedInvalid::kBadCounts)) == "bad_counts");

  // Config clamps: trial 1..16, observations at least 2*trial, bands within
  // [0, 0.5] with min <= max.
  {
    qfn::TimedRouter router{qfn::TimedRouter::Config{.trial_cycles = 99,
                                                     .max_observations = 1,
                                                     .min_band = 0.9,
                                                     .max_band = 0.01}};
    REQUIRE(router.config().trial_cycles == 16);
    REQUIRE(router.config().max_observations == 32);
    REQUIRE(router.config().min_band == 0.5);
    REQUIRE(router.config().max_band == 0.5);
  }

  // The trial interleaves both sides (MTP first); equal costs keep the
  // incumbent DFlash behind the measured hysteresis band.
  {
    qfn::TimedRouter router{qfn::TimedRouter::Config{.trial_cycles = 2}};
    REQUIRE(router.InTrial());
    REQUIRE(!router.Choice().has_value());
    REQUIRE(router.NextRoute() == qfn::TimedRoute::kMtp);
    REQUIRE(Feed(router, qfn::TimedRoute::kMtp, 1000, 5, 4).counted);
    REQUIRE(router.NextRoute() == qfn::TimedRoute::kDFlash);
    REQUIRE(Feed(router, qfn::TimedRoute::kDFlash, 1000, 5, 4).counted);
    REQUIRE(router.NextRoute() == qfn::TimedRoute::kMtp);
    REQUIRE(Feed(router, qfn::TimedRoute::kMtp, 1000, 5, 4).counted);
    REQUIRE(router.NextRoute() == qfn::TimedRoute::kDFlash);
    const auto last = Feed(router, qfn::TimedRoute::kDFlash, 1000, 5, 4);
    REQUIRE(last.counted);
    REQUIRE(last.decided_now);
    REQUIRE(router.Decided());
    REQUIRE(router.Choice() == qfn::TimedRoute::kDFlash);
    REQUIRE(std::string_view(router.DecisionReason()) == "hysteresis_dflash");
    REQUIRE(router.Band() > 0.0);
    REQUIRE(router.NextRoute() == qfn::TimedRoute::kDFlash);
    // A decided router ignores further cycles.
    REQUIRE(!Feed(router, qfn::TimedRoute::kMtp, 1000, 5, 4).counted);
  }

  // Sampled cycles count like greedy ones (the console's default sampling
  // must still let the router trial, decide and watch).
  {
    qfn::TimedRouter router{qfn::TimedRouter::Config{.trial_cycles = 2}};
    for (int i = 0; i < 2; ++i) {
      REQUIRE(Feed(router, qfn::TimedRoute::kMtp, 500, 5, 4).counted);
      REQUIRE(Feed(router, qfn::TimedRoute::kDFlash, 1000, 5, 4).counted);
    }
    REQUIRE(router.Decided());
    REQUIRE(router.Choice() == qfn::TimedRoute::kMtp);
    REQUIRE(std::string_view(router.DecisionReason()) == "mtp_faster");
    // Post-decision watch fills the same 12-cycle window.
    for (int i = 0; i < 23; ++i)
      REQUIRE(!Feed(router, qfn::TimedRoute::kMtp, 1500, 5, 4).retrial_now);
    REQUIRE(Feed(router, qfn::TimedRoute::kMtp, 1500, 5, 4).retrial_now);
  }

  // A clearly cheaper side wins on aggregate elapsed per accepted draft.
  {
    qfn::TimedRouter router{qfn::TimedRouter::Config{.trial_cycles = 2}};
    for (int i = 0; i < 2; ++i) {
      Feed(router, qfn::TimedRoute::kMtp, 500, 5, 4);
      Feed(router, qfn::TimedRoute::kDFlash, 1000, 5, 4);
    }
    REQUIRE(router.Decided());
    REQUIRE(router.Choice() == qfn::TimedRoute::kMtp);
    REQUIRE(std::string_view(router.DecisionReason()) == "mtp_faster");
  }
  {
    qfn::TimedRouter router{qfn::TimedRouter::Config{.trial_cycles = 2}};
    for (int i = 0; i < 2; ++i) {
      Feed(router, qfn::TimedRoute::kMtp, 1000, 5, 4);
      Feed(router, qfn::TimedRoute::kDFlash, 500, 5, 4);
    }
    REQUIRE(router.Decided());
    REQUIRE(router.Choice() == qfn::TimedRoute::kDFlash);
    REQUIRE(std::string_view(router.DecisionReason()) == "dflash_faster");
  }

  // Zero-acceptance cycles are valid: the committed anchor still prices the
  // side, and with neither side accepting, total anchor cost decides.
  {
    qfn::TimedRouter router{qfn::TimedRouter::Config{.trial_cycles = 2}};
    for (int i = 0; i < 2; ++i) {
      Feed(router, qfn::TimedRoute::kMtp, 100, 1, 0);
      Feed(router, qfn::TimedRoute::kDFlash, 200, 1, 0);
    }
    REQUIRE(router.Decided());
    REQUIRE(router.Choice() == qfn::TimedRoute::kMtp);
    REQUIRE(std::string_view(router.DecisionReason()) == "anchors_only");
  }
  // One side that never accepts loses to the side that does.
  {
    qfn::TimedRouter router{qfn::TimedRouter::Config{.trial_cycles = 2}};
    for (int i = 0; i < 2; ++i) {
      Feed(router, qfn::TimedRoute::kMtp, 100, 1, 0);
      Feed(router, qfn::TimedRoute::kDFlash, 1000, 5, 4);
    }
    REQUIRE(router.Choice() == qfn::TimedRoute::kDFlash);
    REQUIRE(std::string_view(router.DecisionReason()) == "no_mtp_accept");
  }
  {
    qfn::TimedRouter router{qfn::TimedRouter::Config{.trial_cycles = 2}};
    for (int i = 0; i < 2; ++i) {
      Feed(router, qfn::TimedRoute::kMtp, 1000, 5, 4);
      Feed(router, qfn::TimedRoute::kDFlash, 100, 1, 0);
    }
    REQUIRE(router.Choice() == qfn::TimedRoute::kMtp);
    REQUIRE(std::string_view(router.DecisionReason()) == "no_dflash_accept");
  }

  // Every invalid class is tallied per side and never fills the quota.
  {
    qfn::TimedRouter router{qfn::TimedRouter::Config{.trial_cycles = 4}};
    qfn::TimedSampleFlags flags;
    flags.ok = false;
    flags.speculative = true;
    REQUIRE(Feed(router, qfn::TimedRoute::kMtp, 1000, 5, 4, flags).invalid ==
            qfn::TimedInvalid::kError);
    flags = Greedy();
    flags.speculative = false;
    REQUIRE(Feed(router, qfn::TimedRoute::kMtp, 1000, 5, 4, flags).invalid ==
            qfn::TimedInvalid::kNotSpeculative);
    flags = Greedy();
    flags.copy = true;
    REQUIRE(Feed(router, qfn::TimedRoute::kDFlash, 1000, 5, 4, flags).invalid ==
            qfn::TimedInvalid::kCopy);
    flags = Greedy();
    flags.stopped = true;
    REQUIRE(Feed(router, qfn::TimedRoute::kDFlash, 1000, 5, 4, flags).invalid ==
            qfn::TimedInvalid::kStopped);
    flags = Greedy();
    flags.partial = true;
    REQUIRE(Feed(router, qfn::TimedRoute::kDFlash, 1000, 5, 4, flags).invalid ==
            qfn::TimedInvalid::kPartialBudget);
    REQUIRE(Feed(router, qfn::TimedRoute::kDFlash, 1000, 0, 0).invalid ==
            qfn::TimedInvalid::kZeroCommitted);
    REQUIRE(Feed(router, qfn::TimedRoute::kDFlash, 0, 5, 4).invalid ==
            qfn::TimedInvalid::kBadClock);
    REQUIRE(Feed(router, qfn::TimedRoute::kDFlash, 1000, 5, 3).invalid ==
            qfn::TimedInvalid::kBadCounts);
    REQUIRE(router.Aggregate(qfn::TimedRoute::kMtp).cycles == 0);
    REQUIRE(router.Aggregate(qfn::TimedRoute::kDFlash).cycles == 0);
    REQUIRE(router.Aggregate(qfn::TimedRoute::kMtp).invalid == 2);
    REQUIRE(router.Aggregate(qfn::TimedRoute::kDFlash).invalid == 6);
    REQUIRE(router.AnySamples());
    REQUIRE(router.InTrial());
  }

  // A full side drops further observations; with one trial cycle per side
  // the second valid cycle decides.
  {
    qfn::TimedRouter router{qfn::TimedRouter::Config{.trial_cycles = 1}};
    REQUIRE(Feed(router, qfn::TimedRoute::kMtp, 1000, 5, 4).counted);
    const auto dropped = Feed(router, qfn::TimedRoute::kMtp, 1000, 5, 4);
    REQUIRE(!dropped.counted);
    REQUIRE(dropped.invalid == qfn::TimedInvalid::kNone);
    REQUIRE(router.Aggregate(qfn::TimedRoute::kMtp).cycles == 1);
    REQUIRE(router.NextRoute() == qfn::TimedRoute::kDFlash);
    const auto last = Feed(router, qfn::TimedRoute::kDFlash, 2000, 5, 4);
    REQUIRE(last.counted);
    REQUIRE(last.decided_now);
    REQUIRE(router.Choice() == qfn::TimedRoute::kMtp);
    REQUIRE(std::string_view(router.DecisionReason()) == "mtp_faster");
  }

  // An all-invalid trial exhausts max_observations and aborts without
  // choosing; the caller keeps its old policy.
  {
    qfn::TimedRouter router{qfn::TimedRouter::Config{.trial_cycles = 2}};
    qfn::TimedSampleFlags flags = Greedy();
    flags.copy = true;
    qfn::TimedRouter::Observation last{};
    for (int i = 0; i < 32; ++i) {
      last =
          Feed(router, i % 2 ? qfn::TimedRoute::kDFlash : qfn::TimedRoute::kMtp,
               1000, 5, 4, flags);
    }
    REQUIRE(last.invalid == qfn::TimedInvalid::kCopy);
    REQUIRE(last.aborted_now);
    REQUIRE(router.Aborted());
    REQUIRE(!router.Choice().has_value());
    REQUIRE(std::string_view(router.AbortReason()) == "trial_exhausted");
    REQUIRE(router.NextRoute() == std::nullopt);
    REQUIRE(!router.InTrial());
    REQUIRE(router.Aggregate(qfn::TimedRoute::kMtp).cycles == 0);
    REQUIRE(router.Aggregate(qfn::TimedRoute::kDFlash).cycles == 0);
    REQUIRE(router.Aggregate(qfn::TimedRoute::kMtp).invalid == 16);
    REQUIRE(router.Aggregate(qfn::TimedRoute::kDFlash).invalid == 16);
  }

  // An explicit abort leaves the choice empty; an abort after a decision is
  // a no-op and the choice stands.
  {
    qfn::TimedRouter router;
    router.Abort("bridge_desync");
    REQUIRE(router.Aborted());
    REQUIRE(!router.Choice().has_value());
    REQUIRE(router.NextRoute() == std::nullopt);
    REQUIRE(std::string_view(router.AbortReason()) == "bridge_desync");
    REQUIRE(!router.InTrial());
    REQUIRE(!Feed(router, qfn::TimedRoute::kMtp, 1000, 5, 4).counted);
  }
  {
    qfn::TimedRouter router{qfn::TimedRouter::Config{.trial_cycles = 1}};
    Feed(router, qfn::TimedRoute::kMtp, 1000, 5, 4);
    Feed(router, qfn::TimedRoute::kDFlash, 2000, 5, 4);
    REQUIRE(router.Decided());
    router.Abort("too_late");
    REQUIRE(!router.Aborted());
    REQUIRE(router.Choice() == qfn::TimedRoute::kMtp);
    REQUIRE(std::string_view(router.DecisionReason()) == "mtp_faster");
  }

  // Reset returns to a fresh trial.
  {
    qfn::TimedRouter router{qfn::TimedRouter::Config{.trial_cycles = 1}};
    Feed(router, qfn::TimedRoute::kMtp, 1000, 5, 4);
    Feed(router, qfn::TimedRoute::kDFlash, 2000, 5, 4);
    REQUIRE(router.Decided());
    router.Reset();
    REQUIRE(router.InTrial());
    REQUIRE(!router.AnySamples());
    REQUIRE(router.Aggregate(qfn::TimedRoute::kMtp).cycles == 0);
    REQUIRE(router.NextRoute() == qfn::TimedRoute::kMtp);
  }

  // After a decision the locked route is watched in disjoint 12-cycle valid
  // windows; a slipped window re-opens the trial only after the cooldown.
  {
    qfn::TimedRouter router{qfn::TimedRouter::Config{.trial_cycles = 2}};
    REQUIRE(!router.LockedRoute().has_value());
    for (int i = 0; i < 2; ++i) {
      Feed(router, qfn::TimedRoute::kMtp, 1000, 5, 4);
      Feed(router, qfn::TimedRoute::kDFlash, 1000, 5, 4);
    }
    REQUIRE(router.Choice() == qfn::TimedRoute::kDFlash);
    REQUIRE(router.LockedRoute() == qfn::TimedRoute::kDFlash);
    // First 12-cycle window is parity with MTP: no slip.
    for (int i = 0; i < 12; ++i)
      REQUIRE(!Feed(router, qfn::TimedRoute::kDFlash, 1000, 5, 4).retrial_now);
    // Second window slips and ends exactly at the 24-cycle cooldown.
    for (int i = 0; i < 11; ++i)
      REQUIRE(!Feed(router, qfn::TimedRoute::kDFlash, 2000, 5, 4).retrial_now);
    REQUIRE(Feed(router, qfn::TimedRoute::kDFlash, 2000, 5, 4).retrial_now);
  }

  // The cooldown gates re-decisions: slip windows inside it are discarded.
  {
    qfn::TimedRouter router{
        qfn::TimedRouter::Config{.trial_cycles = 2, .cooldown_cycles = 30}};
    for (int i = 0; i < 2; ++i) {
      Feed(router, qfn::TimedRoute::kMtp, 1000, 5, 4);
      Feed(router, qfn::TimedRoute::kDFlash, 1000, 5, 4);
    }
    REQUIRE(router.Choice() == qfn::TimedRoute::kDFlash);
    // Windows end at cycles 12, 24 and 36; only the last is past cooldown.
    for (int i = 0; i < 35; ++i)
      REQUIRE(!Feed(router, qfn::TimedRoute::kDFlash, 2000, 5, 4).retrial_now);
    REQUIRE(Feed(router, qfn::TimedRoute::kDFlash, 2000, 5, 4).retrial_now);
  }

  // Watch reads only valid cycles of the locked route; other routes and
  // flagged cycles fill no window but still step the cooldown clock.
  {
    qfn::TimedRouter router{qfn::TimedRouter::Config{.trial_cycles = 2}};
    for (int i = 0; i < 2; ++i) {
      Feed(router, qfn::TimedRoute::kMtp, 1000, 5, 4);
      Feed(router, qfn::TimedRoute::kDFlash, 1000, 5, 4);
    }
    qfn::TimedSampleFlags copy = Greedy();
    copy.copy = true;
    for (int i = 0; i < 12; ++i)
      REQUIRE(!Feed(router, qfn::TimedRoute::kMtp, 2000, 5, 4).retrial_now);
    for (int i = 0; i < 12; ++i)
      REQUIRE(!Feed(router, qfn::TimedRoute::kDFlash, 2000, 5, 4, copy)
                   .retrial_now);
    // 24 post-decision steps have passed but no valid window has completed.
    for (int i = 0; i < 11; ++i)
      REQUIRE(!Feed(router, qfn::TimedRoute::kDFlash, 2000, 5, 4).retrial_now);
    REQUIRE(Feed(router, qfn::TimedRoute::kDFlash, 2000, 5, 4).retrial_now);
  }

  // The watch is symmetric: an MTP lock re-measures when MTP later slips
  // past DFlash's stored aggregate.
  {
    qfn::TimedRouter router{qfn::TimedRouter::Config{.trial_cycles = 2}};
    for (int i = 0; i < 2; ++i) {
      Feed(router, qfn::TimedRoute::kMtp, 500, 5, 4);
      Feed(router, qfn::TimedRoute::kDFlash, 1000, 5, 4);
    }
    REQUIRE(router.Choice() == qfn::TimedRoute::kMtp);
    REQUIRE(router.LockedRoute() == qfn::TimedRoute::kMtp);
    for (int i = 0; i < 23; ++i)
      REQUIRE(!Feed(router, qfn::TimedRoute::kMtp, 2000, 5, 4).retrial_now);
    REQUIRE(Feed(router, qfn::TimedRoute::kMtp, 2000, 5, 4).retrial_now);
  }

  // The last lock persists across a new trial and an aborted re-trial.
  {
    qfn::TimedRouter router{qfn::TimedRouter::Config{.trial_cycles = 1}};
    Feed(router, qfn::TimedRoute::kMtp, 1000, 5, 4);
    Feed(router, qfn::TimedRoute::kDFlash, 2000, 5, 4);
    REQUIRE(router.Choice() == qfn::TimedRoute::kMtp);
    router.Reset();
    REQUIRE(router.InTrial());
    REQUIRE(!router.Choice().has_value());
    REQUIRE(router.LockedRoute() == qfn::TimedRoute::kMtp);
    REQUIRE(router.NextRoute() == qfn::TimedRoute::kMtp);
    router.Abort("trial_exhausted");
    REQUIRE(!router.Choice().has_value());
    REQUIRE(router.LockedRoute() == qfn::TimedRoute::kMtp);
  }

  if (g_fail != 0) {
    std::fprintf(stderr, "%d failure(s)\n", g_fail);
    return 1;
  }
  return 0;
}