// LM-head GEMV bench for Qwen3.8-Flash-Next (2026-12-21 mission, T7).
//
// The steady decode head is 2.6-3.0 ms/token (10-12% of the AR body): one
// Q4_1 dense GEMV, M=248320 (vocab), K=2560, N=1, plus the hc_head mixer.
// The retained route is mul_mat_vec_q8<1,false,1,false,false,true> launched
// one wave per weight row (<<<248320, 32>>>, mmvq.hip.cpp), at roughly
// 130-160 GB/s against the ~240 GB/s large-buffer ceiling.
//
// This bench isolates the GEMV: control = the retained dispatcher, plus a
// read-ceiling kernel (same geometry/addresses, no dot products) and
// rows-per-CTA variants (R waves per CTA; each row keeps the retained
// kernel's exact lane->block mapping and accumulation order, so outputs are
// bit-identical by construction).
//
//   clang++ -x hip --offload-arch=gfx1151 -O3 -std=c++20 ^
//     -I src/models/qwen38_flash_next/kernels/rocm/mmq ^
//     -I compat/win32/hip_include tools/bench/head_gemv_bench.hip ^
//     -o head_gemv_bench.exe -L<rocm lib> -lamdhip64
//
// GB/s counts the weight bytes once per call (397.3 MB); repeats stream the
// same copy from DRAM as the decode loop does (>> 32 MiB MALL).

#include "mmvq.hip.cpp"  // retained tier (prelude + namespace qfn_mmq)

#include <chrono>
#include <cstring>

namespace {

constexpr int kRows = 248320;   // vocab
constexpr int kCols = 2560;     // hidden
constexpr int kBlocks = kCols / QK8_0;  // 80 quant blocks per row
constexpr int kStride = kBlocks;        // GGML_PAD(2560, 512)/32 = 80
constexpr double kWeightBytes =
    double(kRows) * kBlocks * sizeof(qfn_mmq::block_q4_1);

void fail(const char* what) {
  std::fprintf(stderr, "FAIL: %s (%s)\n", what, hipGetErrorString(hipGetLastError()));
  std::exit(1);
}

void check(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "FAIL: %s (%s)\n", what, hipGetErrorString(e));
    std::exit(1);
  }
}

// Deterministic filler: same sequence on every run.
std::uint32_t lcg(std::uint32_t& s) {
  s = s * 1664525u + 1013904223u;
  return s;
}

void fill_weights(qfn_mmq::block_q4_1* w, int rows) {
  std::uint32_t s = 0x9e3779b9u;
  for (int r = 0; r < rows; ++r) {
    qfn_mmq::block_q4_1* row = w + r * kBlocks;
    for (int b = 0; b < kBlocks; ++b) {
      const float d = 0.02f + 0.001f * float((r + b) & 7);
      const float m = 0.005f + 0.001f * float((r ^ b) & 3);
      row[b].dm = __floats2half2_rn(d, m);
      for (int i = 0; i < 16; ++i) row[b].qs[i] = std::uint8_t(lcg(s));
    }
  }
}

void fill_input(qfn_mmq::block_q8_1* x) {
  std::uint32_t s = 0xcd9e77b1u;
  for (int b = 0; b < kBlocks + 16; ++b) {
    const float d = 0.03f + 0.001f * float(b & 3);
    x[b].ds = __floats2half2_rn(d, 0.0f);
    for (int i = 0; i < 32; ++i) x[b].qs[i] = std::int8_t(int(lcg(s)) & 0x7f);
  }
}

// Retained lane->block mapping, spelled with the tier's own constants so the
// bench cannot drift from production if a constant changes.
constexpr int kQi = QI4_1;
constexpr int kVdr = VDR_Q4_1_Q8_1_MMVQ;
constexpr int kLanePer = kQi / kVdr;          // lanes sharing one kqs group
constexpr int kBlocksPerIter = kVdr * 32 / kQi;

// Read ceiling: identical geometry and load addresses as the retained
// kernel, dot products removed; loads are accumulated into one dummy so
// nothing is dead-code-eliminated.
template <int R>
__launch_bounds__(32 * R, 1) __global__ void read_ceiling(
    const qfn_mmq::block_q4_1* __restrict__ weights,
    const qfn_mmq::block_q8_1* __restrict__ input, unsigned* __restrict__ sink,
    int rows_per_cta, int blocks_per_row, int stride_col) {
  const int lane = threadIdx.x % 32;
  const int wave = threadIdx.x / 32;
  const int row = blockIdx.x * rows_per_cta + wave;
  if (row >= kRows) return;
  const int row_offset = row * blocks_per_row;
  const int kqs = kVdr * (lane % kLanePer);
  unsigned acc = 0;
  for (int kbx = lane / kLanePer; kbx < blocks_per_row; kbx += kBlocksPerIter) {
    const qfn_mmq::block_q4_1* bq = weights + row_offset + kbx;
    const qfn_mmq::block_q8_1* y = input + kbx;
#pragma unroll
    for (int i = 0; i < kVdr; ++i) {
      acc += qfn_mmq::get_int_b4(bq->qs, kqs + i);
      acc += qfn_mmq::get_int_b4(y->qs, kqs + i);
      acc += qfn_mmq::get_int_b4(y->qs, kqs + i + kQi);
    }
    acc += *reinterpret_cast<const unsigned*>(&bq->dm);
    acc += *reinterpret_cast<const unsigned*>(&y->ds);
  }
  if (lane == 0) sink[row] = acc;
}

// Rows-per-CTA variant of the retained kernel: wave w of the CTA owns row
// blockIdx.x*R + w and runs the retained lane->block mapping verbatim, so
// every row's products and accumulation order are unchanged.
template <int R>
__launch_bounds__(32 * R, 1) __global__ void rows_per_cta(
    const void* __restrict__ weights, const qfn_mmq::block_q8_1* __restrict__ input,
    float* __restrict__ output, int ncols_x, int nrows_x, int stride_col_y) {
  const int lane = threadIdx.x % 32;
  const int wave = threadIdx.x / 32;
  const int row = blockIdx.x * R + wave;
  if (row >= nrows_x) return;
  const int blocks_per_row = ncols_x / QK8_0;
  const int row_offset = row * blocks_per_row;
  const int kqs = kVdr * (lane % kLanePer);
  float sum = 0.0f;
  for (int kbx = lane / kLanePer; kbx < blocks_per_row; kbx += kBlocksPerIter) {
    sum += qfn_mmq::vec_dot_q4_1_q8_1(weights, input + kbx, row_offset + kbx, kqs);
  }
  sum = qfn_mmq::warp_reduce_sum<32>(sum);
  if (lane == 0) output[row] = sum;
}

template <typename F>
double time_ms(F fn, int iters, hipStream_t stream) {
  hipEvent_t begin, end;
  check(hipEventCreate(&begin), "event");
  check(hipEventCreate(&end), "event");
  double best = 1e30, total = 0;
  fn();  // warm
  check(hipStreamSynchronize(stream), "warm sync");
  for (int i = 0; i < iters; ++i) {
    check(hipEventRecord(begin, stream), "record");
    fn();
    check(hipEventRecord(end, stream), "record");
    check(hipEventSynchronize(end), "sync");
    float ms = 0;
    check(hipEventElapsedTime(&ms, begin, end), "elapsed");
    best = std::min(best, double(ms));
    total += ms;
  }
  hipEventDestroy(begin);
  hipEventDestroy(end);
  return best;  // min ms (least-contaminated per-iteration GPU time)
}

}  // namespace

int main(int argc, char** argv) {
  const int iters = argc > 1 ? std::atoi(argv[1]) : 30;
  check(hipSetDevice(0), "set device");

  qfn_mmq::block_q4_1* weights = nullptr;
  qfn_mmq::block_q8_1* input = nullptr;
  float* out_ref = nullptr;
  float* out_var = nullptr;
  unsigned* sink = nullptr;
  check(hipMalloc(&weights, kWeightBytes), "weights");
  check(hipMalloc(&input, (kBlocks + 16) * sizeof(qfn_mmq::block_q8_1)), "input");
  check(hipMalloc(&out_ref, kRows * sizeof(float)), "out_ref");
  check(hipMalloc(&out_var, kRows * sizeof(float)), "out_var");
  check(hipMalloc(&sink, kRows * sizeof(unsigned)), "sink");
  check(hipMemset(out_ref, 0, kRows * sizeof(float)), "memset");
  check(hipMemset(out_var, 0, kRows * sizeof(float)), "memset");

  // Deterministic host-side fill, then upload.
  std::vector<qfn_mmq::block_q4_1> hw(size_t(kRows) * kBlocks);
  fill_weights(hw.data(), kRows);
  check(hipMemcpy(weights, hw.data(), kWeightBytes, hipMemcpyHostToDevice), "up w");
  hw.clear();
  hw.shrink_to_fit();
  std::vector<qfn_mmq::block_q8_1> hx(kBlocks + 16);
  fill_input(hx.data());
  check(hipMemcpy(input, hx.data(), (kBlocks + 16) * sizeof(qfn_mmq::block_q8_1),
                  hipMemcpyHostToDevice),
          "up x");

  hipStream_t stream = nullptr;
  check(hipStreamCreate(&stream), "stream");

  // Control: retained dispatcher (the engine's exact call).
  const double ctl_ms = time_ms(
      [&] {
        qfn_mmq::mul_mat_vec_q4_1_dispatch(
            weights, nullptr, input, out_ref, kCols, kRows, 1, kStride, stream);
      },
      iters, stream);
  check(hipStreamSynchronize(stream), "ctl sync");

  // Read ceiling at the retained geometry (1 wave/row).
  const double ceil1_ms = time_ms(
      [&] {
        read_ceiling<1><<<kRows, 32, 0, stream>>>(weights, input, sink, 1, kBlocks,
                                                  kStride);
      },
      iters, stream);

  struct Row { const char* name; double ms; };
  std::vector<Row> rows{{"control (retained <<<248320,32>>>)", ctl_ms},
                        {"read ceiling <<<248320,32>>>", ceil1_ms}};

  // Rows-per-CTA variants.
  auto run_rows = [&](int R, auto kernel) {
    const int grid = (kRows + R - 1) / R;
    const double ms = time_ms(
        [&] {
          kernel<<<grid, 32 * R, 0, stream>>>(weights, input, out_var, kCols,
                                              kRows, kStride);
        },
        iters, stream);
    check(hipStreamSynchronize(stream), "var sync");
    // Bit-identity against the retained dispatcher.
    std::vector<float> a(kRows), b(kRows);
    check(hipMemcpy(a.data(), out_ref, kRows * sizeof(float),
                    hipMemcpyDeviceToHost),
            "down ref");
    check(hipMemcpy(b.data(), out_var, kRows * sizeof(float),
                    hipMemcpyDeviceToHost),
            "down var");
    size_t mism = 0;
    float max_ulp = 0;
    for (int i = 0; i < kRows; ++i) {
      if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
        ++mism;
        int u = 0;
        std::memcpy(&u, &a[i], sizeof(int));
        int v = 0;
        std::memcpy(&v, &b[i], sizeof(int));
        max_ulp = std::max(max_ulp, float(std::abs(u - v)));
      }
    }
    std::printf("rows_per_cta<%d>: %.3f ms (min)  %.1f GB/s  mismatches=%zu"
                "  max_ulp=%g\n",
                R, ms, kWeightBytes / (ms * 1e6), mism, max_ulp);
    rows.push_back({nullptr, ms});
    return mism;
  };

  int total_mism = 0;
  total_mism += run_rows(2, rows_per_cta<2>);
  total_mism += run_rows(4, rows_per_cta<4>);
  total_mism += run_rows(8, rows_per_cta<8>);

  std::printf("\n%-42s %10s %10s\n", "variant", "min ms", "GB/s");
  for (const auto& r : rows) {
    if (r.name)
      std::printf("%-42s %10.3f %10.1f\n", r.name, r.ms,
                  kWeightBytes / (r.ms * 1e6));
  }
  std::printf("\nheadroom: control/ceiling = %.2fx\n", ctl_ms / ceil1_ms);
  std::printf(total_mism == 0 ? "ALL VARIANTS BIT-IDENTICAL\n"
                              : "MISMATCHES PRESENT\n");

  check(hipFree(weights), "free");
  check(hipFree(input), "free");
  check(hipFree(out_ref), "free");
  check(hipFree(out_var), "free");
  check(hipFree(sink), "free");
  check(hipStreamDestroy(stream), "destroy");
  return total_mism == 0 ? 0 : 1;
}
