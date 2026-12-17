# Loom (`ROCm/hrx-system`) and `loom-fun/loom-skills` review — 2026-12-13

Read-only: what is portable to this HIP C++ engine, what is not, and the one
calibration fact worth adopting. Standing goal from
[LINUX-PERF-PORT.md](LINUX-PERF-PORT.md) applies: prefill, decode, TTFT speed and
fixes only.

`ROCm/hrx-system` (Apache-2.0, 15.9k files) is Loom: a JIT compiler and runtime
for CPU/GPU/NPU programs, its model programs, `libamdf` (native AMD GPU/NPU
access without ROCr) and `libhrx` (C API plus a HIP compatibility layer).
`loom-fun/loom-skills` (MIT) is the agent workflow and benchmark harness around
`loom-serve`, plus per-device knowledge for Strix Halo in
`skills/loom-kb/device/rdna3/strix-halo/`.

## 1. Portable: learned WMMA bandwidth is not the operand-free peak

`tools/bench/gfx1151_peak.hip` feeds **constant** operands to every WMMA path
(`a = 1.0, b = 0.5` for f16/bf16; `0x01010101` for int8). Loom measured the same
silicon (gfx1151, register-only MMA loop, same class of kernel) and found the
rate depends on operand entropy:

| operands | TFLOP/s |
| --- | --- |
| f16/bf16 constants (and int8 constants) | 54.5–54.7 @ 85 W |
| f16 random (-1..1) | 43.8 @ 85 W, 48.4 @ 123 W |
| int8 random | 43.9 @ 85 W |

Source: `loom-skills/skills/loom-kb/device/rdna3/strix-halo/prefill.md` ("WMMA
peak"), 25 s samples after the boost window, hwmon PPT, two machines agreeing
within 3 %. Per clock the pipe tops out at ~91 % of 40 CU x 512 whatever the
kernel, so the remaining gap is the data and the power limit, not loop overhead.

Consequences here:

- Any "% of peak" built on this bench uses the **constant** rate and overstates
  the real-data ceiling by ~20 %. `docs/PERF-REVIEW-PLAN.md` reads the
  "35 -> 55 TFLOP/s" prefill gap as sustained clock/power sharing. Against
  real-weight data the ceiling is ~44 TFLOP/s at 85 W, so 35 is ~80 % of it.
- The power mode is part of the number: 85 W (BIOS balanced, Loom's DevLab
  runners) versus ~123 W (BIOS performance). Quote the mode beside every peak.
- Not levers, per the same measurements: int8 instead of f16, 4-bit-valued
  weights, and the parked versus spinning completion wait.

Port, if someone runs the calibration again: add seeded random-operand variants
beside the constant ones (and keep the checksum path, since hoisting is the
failure this bench exists to catch) and record the BIOS power mode in the run
output. No production code is affected.

## 2. Portable: the Windows decode deficit budget

`loom-skills/skills/loom-kb/device/rdna3/strix-halo/README.md` reports Windows
decode at **0.61–0.91x Linux** across their cards and splits the loss:

| Cause | Share of Windows decode time | Gufo coverage |
| --- | --- | --- |
| Completion spin is a no-op (WDDM exposes only KERNEL queues) | 4–20 % | covered: `flag_waits` |
| UCLK drops while CPU and GPU are idle (4 busy threads restore it) | 0–9 % | **not covered** |
| ~30 us extra per submit+wait through the KMD | 4–7 % | partly: `flush_before_wait`, `copy_kernels` |
| Memory-bound kernels slower even at max X2/SOCCLK (FCLK suspected) | up to 10 % | not addressable from user mode |

One cheap experiment is open: during a decode loop the host mostly polls, so a
keepalive that keeps four cores busy could recover part of the 0–9 % UCLK share.
A/B it as a background load, not a code change; discard runs with more than 5 %
background CPU, as they do. Clocks are readable on Windows through ADL PMLog
(`atiadlxx.dll` via ctypes), which would make the effect measurable rather than
inferred.

## 3. No port

| Item | Why not |
| --- | --- |
| Loom compiler, IR, model programs | Model code is Loom IR / a C++ subset compiled by their JIT; it cannot feed HIP C++ |
| `libamdf`, `libhrx`, their HSACO loader | Replaces the HIP runtime Gufo targets; the Windows WDDM path is per their own notes incomplete (`no-op` completion spin) |
| `loom-serve` args, packaging, `--pool_backing`, `--parameter_mode` | Their host/backing model; nothing equivalent here |
| `loom-skills` gates (KL, golden, agent tool loop, sampling, consistency) | Built against their OpenAI server and logits dumps; this tree has `gufo eval`, per-model KL in `docs/models/*/QUALITY.md`, and the bench sentinels |
| Their 50-model catalog (loom-fun on HF) | Loom package format |
| `data/drafting_classification.md` | llama.cpp/Loom spec choices (MTP vs DFlash vs ngram per card); this tree's choices are per model already |

## 4. Useful as reference, not as a port

- `docs/reference/amd/gpu/` (PM4, AQL, SDMA, WDDM, `cache-residency.md`,
  `scheduling.md`, `aql/value-waits.md`) is the deepest public description of
  what sits below HIP on this hardware. Read it when a symptom is below HIP:
  MALL residency, wait semantics, submit cost on Windows.
- Their prefill findings match ours: end-to-end prefill lands at 0.25–0.33 of the
  WMMA peak because norms, row scales and attention ran as separate DRAM passes;
  their fix is fusing them into the GEMM prologue/epilogue, which this tree
  already does (`GdnEpilogueKernel`, `HcMixEpilogue`, SwiGLU epilogues).
- The 32 MB MALL trap (a kernel benchmark that fits in cache reports 2–5x the
  DRAM bandwidth) is already in [PERFORMANCE.md](PERFORMANCE.md); their measured
  228 GB/s streaming read is a cross-check for `bandwidth.cpp`.

## 5. Their model kernels (`ROCm/hrx-loom-library`) — checked, nothing to port

Their library (`motif/`, `kernel/`) is Loom IR, but the scheduling ideas are
readable. The strongest one, `motif/tensor/attention_shared_k32.loom`, keeps a
32-key tile double-buffered with the next K/V packets carried in loop arguments,
issues the current mask loads before the future K/V packets so mask readiness
does not drain the prefetch through the ordered VMEM count, shares one K/V stage
between four query heads, and barriers at subgroup scope between PV fragments.
This tree already does the first and third by hand: next-tile K/V is prefetched
into registers behind the current tile's scores and the reason is written down
(`src/models/qwen38_flash_next/kernels/rocm/kernels.hip.cpp` ~3959–3974). Their
`motif/linear` is GGML-compatible q4_k/q5_k/q6_k, the same semantics `mmq/`
vendors. Qwen3.8-Flash-Next QSA, indexer selection and hyperconnection are all
present here (`src/models/qwen38_flash_next/weights.hpp`).

## Closed — do not re-review

- Loom compiler/runtime/libamdf/libhrx/HIP binding: not portable (20261213).
- `loom-serve` serving and packaging options: not portable (20261213).
- `loom-skills` benchmark harness and model catalog: not portable (20261213).
- Operand-entropy calibration: adopted as a documented caveat; re-open only when
  `gfx1151_peak` grows random-operand variants (20261213).
- Windows UCLK keepalive: one experiment, no code; re-open with a measured A/B
  (20261213).
- `hrx-loom-library` motifs/kernels: no port; the scheduling ideas are already in
  the model kernels (20261213).
