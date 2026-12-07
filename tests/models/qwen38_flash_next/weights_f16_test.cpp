// WidenF16 feeds PleConv, whose Qwen4 weights the converter stores as F16.
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>

#include "src/models/qwen38_flash_next/weights.hpp"

namespace q = gufo::models::qwen38_flash_next;

namespace {

bool Same(float a, float b) {
  return std::isnan(a) ? std::isnan(b) : a == b;
}

}  // namespace

int main() {
  const std::array<std::uint16_t, 9> half = {
      0x0000, 0x0001, 0x3555, 0x3800, 0x3C00, 0xC000, 0x7BFF, 0x7C00, 0x7E00};
  const std::array<float, 9> want = {0.0F,
                                     std::ldexp(1.0F, -24),
                                     0.33325195F,
                                     0.5F,
                                     1.0F,
                                     -2.0F,
                                     65504.0F,
                                     std::numeric_limits<float>::infinity(),
                                     std::numeric_limits<float>::quiet_NaN()};
  std::array<float, half.size()> out{};
  q::WidenF16(half.data(), out.data(), half.size());
  for (std::size_t i = 0; i < half.size(); ++i) {
    if (!Same(out[i], want[i])) {
      std::cerr << "half 0x" << std::hex << half[i] << " widened to " << out[i]
                << '\n';
      return 1;
    }
  }
  std::cout << "F16 widening checks passed.\n";
}
