#ifndef GUFO_MODELS_QWEN38_FLASH_NEXT_COPY_WIDTH_HPP_
#define GUFO_MODELS_QWEN38_FLASH_NEXT_COPY_WIDTH_HPP_

#include <algorithm>
#include <cstddef>

namespace gufo::models::qwen38_flash_next {

// Adaptive width for history-copy verify rounds (Super Roc's COPY_VERIFY_ADAPT,
// a382cd80). A copy-heavy round (re-emitting a file with small edits) can
// verify many copied rows at once for one wide segment chain; a round whose
// copies mostly miss pays that width for nothing. Start at the 8-row decode
// cap and widen only while copy rounds keep committing their full proposed
// width; any partially rejected copy round returns to the cap. A copy match
// that runs out short of the current width is not a rejection: the width
// stays (the next match may be longer).
//
// Widths follow the executor's 8-row wide segments (kWideRows = 64): the
// knots are 15, 31 and 63, plus the operator ceiling itself as the last
// reachable width. The ceiling comes from GUFO_WIDE_SPAN (unset keeps the
// 8-row cap: the wide path stays opt-in). Shortcut: no measured cost table
// for copy rounds on this engine; re-measure with the gpu probe before
// pricing widths the way mtp_costs.hpp prices neural drafts.
class CopyWidthPolicy {
public:
  static constexpr std::size_t kStartRows = 8;

  explicit CopyWidthPolicy(std::size_t ceiling) noexcept
      : ceiling_(std::max(ceiling, kStartRows)) {}

  /// Current copy cap for a solo greedy chain: 8 until a full-width copy
  /// round commits, then the next knot up to the ceiling.
  [[nodiscard]] std::size_t Span() const noexcept { return span_; }

  /// A new request starts its own copy pattern at the decode cap.
  void Reset() noexcept { span_ = kStartRows; }

  /// Feed one committed round's copy counts. proposed is the copied rows the
  /// chain carried, accepted the rows the target kept.
  void Observe(std::size_t proposed, std::size_t accepted) noexcept {
    if (proposed == 0)
      return;
    if (accepted < proposed) {
      span_ = kStartRows;
      return;
    }
    // Fully committed. Only a chain that used the whole width is evidence
    // that more copied rows would have committed too.
    if (proposed >= span_ && span_ < ceiling_) {
      std::size_t next = ceiling_;
      for (const std::size_t knot :
           {std::size_t{15}, std::size_t{31}, std::size_t{63}}) {
        if (knot > span_ && knot < next)
          next = knot;
      }
      span_ = std::min(next, ceiling_);
    }
  }

private:
  std::size_t ceiling_;
  std::size_t span_{kStartRows};
};

}  // namespace gufo::models::qwen38_flash_next

#endif  // GUFO_MODELS_QWEN38_FLASH_NEXT_COPY_WIDTH_HPP_