// The adaptive copy-width policy (copy_width.hpp): start at the 8-row decode
// cap, widen only while copy rounds commit their full proposed width, reset
// on a partial miss, keep the width when a match runs out short. Ported from
// Super Roc's COPY_VERIFY_ADAPT (a382cd80), re-knoted for this engine's
// 8-row wide segments.
#include "src/models/qwen38_flash_next/copy_width.hpp"

#include <cstdio>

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
}  // namespace

int main() {
  // Unset (GUFO_WIDE_SPAN=0 -> ceiling 8): the wide path stays opt-in, so
  // even fully committed copy rounds never widen.
  {
    qfn::CopyWidthPolicy policy{0};
    REQUIRE(policy.Span() == 8);
    policy.Observe(8, 8);
    REQUIRE(policy.Span() == 8);
    policy.Observe(63, 63);
    REQUIRE(policy.Span() == 8);
  }
  // Full-width commits climb the knots to the ceiling.
  {
    qfn::CopyWidthPolicy policy{64};
    REQUIRE(policy.Span() == 8);
    policy.Observe(8, 8);
    REQUIRE(policy.Span() == 15);
    policy.Observe(15, 15);
    REQUIRE(policy.Span() == 31);
    policy.Observe(31, 31);
    REQUIRE(policy.Span() == 63);
    policy.Observe(63, 63);
    REQUIRE(policy.Span() == 64);
    policy.Observe(64, 64);
    REQUIRE(policy.Span() == 64);
  }
  // A partially rejected copy round returns to the cap.
  {
    qfn::CopyWidthPolicy policy{64};
    policy.Observe(8, 8);
    REQUIRE(policy.Span() == 15);
    policy.Observe(15, 14);
    REQUIRE(policy.Span() == 8);
    policy.Observe(8, 0);
    REQUIRE(policy.Span() == 8);
  }
  // A match that runs out short of the width is not a rejection: the width
  // stays (the next match may be longer).
  {
    qfn::CopyWidthPolicy policy{64};
    policy.Observe(8, 8);
    REQUIRE(policy.Span() == 15);
    policy.Observe(6, 6);
    REQUIRE(policy.Span() == 15);
    policy.Observe(0, 0);
    REQUIRE(policy.Span() == 15);
  }
  // A non-knot ceiling is reachable as the last step.
  {
    qfn::CopyWidthPolicy policy{20};
    policy.Observe(8, 8);
    REQUIRE(policy.Span() == 15);
    policy.Observe(15, 15);
    REQUIRE(policy.Span() == 20);
    policy.Observe(20, 20);
    REQUIRE(policy.Span() == 20);
  }
  // A new request starts its own copy pattern at the cap.
  {
    qfn::CopyWidthPolicy policy{64};
    policy.Observe(8, 8);
    policy.Observe(15, 15);
    REQUIRE(policy.Span() == 31);
    policy.Reset();
    REQUIRE(policy.Span() == 8);
  }
  if (g_fail != 0) {
    std::fprintf(stderr, "%d failure(s)\n", g_fail);
    return 1;
  }
  return 0;
}