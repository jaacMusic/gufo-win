# Muse-Glimmer-1.5-30B benchmarks

Status: **current baseline** — retained numbers of the 2026-12-20/21 optimization
mission, measured at final commit `37a90bc47` (docs head `284dd0b78`). One machine, one
artifact pair. **The next optimization task measures against these numbers: re-run a
cell, beat it with an interleaved A/B, and log the decision in
[EXPERIMENTS.md](EXPERIMENTS.md).** Ranked improvement opportunities (tree
verification, Q4_K→Q8_0 pre-dequant, larger admission budget, GEMV n==1, stream
capture) are in [MISSION-REPORT.md](MISSION-REPORT.md) §5; community evidence in
[PERF-RESEARCH.md](PERF-RESEARCH.md).

## Environment

| Item | Value |
| --- | --- |
| Date | 2026-12-21 |
| OS | Windows 11 |
| GPU | AMD Strix Halo `gfx1151` (Ryzen AI Max+ 395 / Radeon 8060S) |
| Unified memory | 128 GB, ~96 GB dedicated carve |
| Build | Release, `build/release/gufo.exe` (TheRock clang++, HIP gfx1151) |
| Trunk | `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (14.61 GiB) |
| Drafter | `MTP/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (DFlash-2, 15 drafts) |
| Serve | `--sessions 1 --context 32768 --think on --speculative dflash2 --draft-tokens 15` |
| Profiling | No rocprofv3/nix on this host — wall-clock + temporary chrono instrumentation |

The UD-Q4_K_XL + Q8_0 drafter pair is the quality-oriented alternative (99.90% vs
96.59% QAT-exact); the INT4 pair measured faster in every cell and is the bench
config. The Q8_0 drafter alone was A/B'd and rejected (E4a: reasoning cells −10…−12%).

## Throughput (medians, exclusive runs)

HTTP rig (`muse_ab.py` 3 rounds / `muse_depth.py` 2 rounds, temperature per cell).
`pp` = prompt tokens/s, `tg` = decode tokens/s. The `Current baseline 37a90bc47` column
is the **baseline the next task must beat**; `Baseline 7c136b250` is the pre-mission
starting point, kept for reference only.

| Cell | Baseline `7c136b250` | Current baseline `37a90bc47` | Δ |
| --- | ---: | ---: | ---: |
| prefill 3.2K tok (pp) | 298.0 | 396.0 | +32.9% |
| prefill 8K tok (pp) | 268.0 | 394.5 | +47.2% |
| prefill 16K tok (pp) | 232.7 | 386.6 | +66.1% |
| TTFT 16K (s) | 69.01 | 41.53 | −39.8% |
| TTFT 3.2K (s) | 10.9 | 8.4 | −23% |
| decode-greedy 256 (tg) | 14.5 | 20.9 (best 22.9) | +44.1% |
| ITL decode-greedy (ms/tok) | 69 | 48 | −30% |
| effort-low 512 (tg) | 27.4 | 36.5 | +33.2% |
| effort-xhigh 512 (tg) | 23.4 | 32.0 | +36.8%† |
| prod-sampling 256 (tg) | 25.2 | 33.4 (31.4-46.1 across runs) | +32.5%‡ |
| gen512 @1K prompt (tg) | 13.9‡ | 32.3 | +16% vs E7 |
| long-ctx decode p8k gen128 (tg) | — | 17.5 | +39% (E7+E9+E10) |
| multi-turn turn-2 prefill | full prompt | 26/249 tok (−89%) | new (E5) |
| load time | ~24 s | ~24 s | — |

† Machine-state artifact: the baseline session measured 23.3-23.4 on this cell while
the identical pre-E6 binary measured 19.9 in a later session; interleaved same-machine
runs are the decision-grade comparison (E6 vs E5: 25.2 vs 19.9, +27%; E9 vs
E7 same-day: 32.0 vs 30.7, +4.2%).
‡ Sampling cell: ±20% run-to-run variance; use best-of-3 with care.

Memory: +96 MiB device (WMMA attention scratch cap) + ~110 MiB (ring/tap slack from
chunk 1024); continuation-cache snapshots are host RAM, budget-managed (~1.2 GiB RSS
observed with several 3.2K-token conversations retained; 16.5 GiB budget).

## Decode round anatomy (post-E6 instrumentation; E7 not re-instrumented)

Draft 22 ms + verify 158 ms per round at ~1K context (verify = 417 Q4_K GEMMs at
batch ≤17 + scalar attention + head). The 32-token WMMA tile (E6) cut verify from
193 ms; the remaining GEMM floor is ~115 ms (weights read once per verify ≈ 15.4 GB
≈ 134 GB/s effective). E7 moved the verify attention itself onto the WMMA core
(n≥2), cutting the scalar-attention share of verify — decode-greedy 16.8→20.2 t/s,
long-ctx p8k decode 12.6→15.5 t/s. E9's 8x1 warp layout for the small-batch K-quant
tiles then cut those GEMMs another 4-8% (decode-greedy →20.7, best 23.5). E10
routes 129-192-row prompt tails to the mid tile (+1% prefill at 3.2K). Draft
acceptance on reasoning cells ≈ 27-35%, prose ≈ 12-15%.

## Known measurement caveats

- Long sessions drift: effort-xhigh read 23.3 in the baseline session and 19.9 on the
  identical binary ~2 h later (clock/thermal state after hours of benchmarking). Always
  interleave A/B arms when a cell matters.
- The harness reaps detached server process trees when the launching foreground command
  exits non-zero — benchmark scripts must end successfully or the server dies mid-run.
- `gufo bench` CLI filler repeats the prompt and inflates drafted decode (drafts copy
  the repetition); the HTTP rig with varied prose is the honest measurement.