#pragma once

// TTFT anatomy probe: GUFO_TTFT_DEBUG=1 prints per-chunk pass durations,
// n-gram wait totals, capture-task start/finish and join block times to
// stderr, all on one timestamp (ms since the first Request::Prefill entry).
// Timestamp helper shared by the serve layer and the model engine so every
// mark lands on the same clock. See docs/models/qwen3.8-flash-next/
// TTFT-WARM-PATH.md.

#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>

namespace gufo::ttft_probe {

inline bool On() {
  static const bool on = std::getenv("GUFO_TTFT_DEBUG") != nullptr;
  return on;
}

inline double NowMs() {
  static const auto epoch = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - epoch)
      .count();
}

inline void Log(const char* what, double /*ms*/, std::size_t a,
                double b = 0.0) {
  if (On()) {
    std::fprintf(stderr, "[ttft] %.1f %s n=%zu dt=%.1f\n", NowMs(), what, a, b);
  }
}

}  // namespace gufo::ttft_probe
