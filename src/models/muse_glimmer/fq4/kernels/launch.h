// a kernel file's launch helpers, one definition for every file: an elementwise
// kernel's block and the grid for n threads' work, the stream a C caller hands
// over, a launch's error
#pragma once
#include <hip/hip_runtime.h>

namespace launches {

constexpr int kThreads = 256;
// HIP/CUDA gridDim.y ceiling: keep the contiguous inner axis in blockIdx.x
// (avoiding power-of-2 token-stride L2/DRAM conflicts) and grid-stride
// blockIdx.y when tokens exceed 65535.
constexpr uint32_t kMaxGridY = 65535u;

inline bool grid_ok(uint64_t n) {
  return n > 0 && (n - 1) / kThreads < 0xffffffffull;
}
inline unsigned grid(uint64_t n) {
  return n ? (unsigned)((n - 1) / kThreads + 1) : 0u;
}
inline uint32_t grid_y(uint32_t n) {
  return n < kMaxGridY ? n : kMaxGridY;
}
inline hipStream_t st(void* s) {
  return (hipStream_t)s;
}
inline bool ok() {
  return hipGetLastError() == hipSuccess;
}

}  // namespace launches
