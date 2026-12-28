# CURRENT STATE — Muse Glimmer 1.5 optimization mission (2026-12-28)

Mission window: 2026-12-28 ~01:17 local, 10 h max (deadline ~11:17). Objective:
greatest defensible performance improvement, measured, preserved, documented.
Working record lives in this directory (the mission files); published tables
remain BENCHMARKS.md / EXPERIMENTS.md / QUALITY.md / MISSION-REPORT.md.

## Git state

- Branch `main`, HEAD `2c2562a55` (EXP-3: batch 9–16 dispatch in
  `prefill_quant_gemm.hip` + docs) + EXP-4 commit (multi-matrix small-M projection
  merge + docs), pushed to `origin/main`.
- **Uncommitted USER WIP — never stage/revert:** docs/models/qwen4-35b-a3b/
  {BENCHMARKS,EXPERIMENTS}.md, fetch-qwen4-35b-dflash2.ps1, fetch-qwen4-35b-ud-q4_k_xl.ps1,
  src/models/qwen38_flash_next/{engine.cpp, timed_router.hpp},
  tests/models/qwen38_flash_next/timed_router_test.cpp, tools/windows/launcher.ps1
  (qwen4/qwen38/desk work, unrelated to Muse).
- `build/release/gufo.exe` (119 MB) built 2026-12-28 from HEAD (`2c2562a55`) + EXP-4
  edits. Greedy SHA gate `muse_greedy_fix.py mproj2 128` = 4/4 match vs
  muse_greedy_final.json → bit-identical output.
- **Code changed this session:** `src/models/muse_glimmer/text_runner.cpp` (T0
  continuation-cache restore fix, commit `ef10eebff`),
  `src/models/qwen/hip/kernels/prefill_quant_gemm.{hpp,hip}`,
  `prefill_quant_wave64.hip`, `src/models/qwen/hip/ops/gemm.hpp`,
  `src/models/qwen38_flash_next/kernels/rocm/w8a8_wave64.hip` (EXP-3 batch 9–16 tile
  dispatch + EXP-4 `MultiMatRows`/`LaunchBatchedQuantGEMMPreQuantizedMulti`),
  `src/models/muse_glimmer/runtime.cpp` (verify q/k/v/gate merged launch) and
  `dflash.cpp` (drafter q/k/v merged launch). No checkpoint/model change; Muse
  lineage still `37a90bc47` + T0 fix (E2–E10 all present).

## Hardware (re-verified this session)

- CPU: AMD Ryzen AI MAX+ 395 (Strix Halo), 16 cores / 32 threads.
- GPU: integrated Radeon 8060S = **gfx1151**, driver 32.0.32015.7029.
- Memory: 128 GiB LPDDR5X installed; OS-visible 31.6 GiB, ~96 GiB GPU UMA carve.
- OS: Windows 11 Pro build 26300, BIOS 3.10 (03/08/2026). HIP via TheRock
  (`C:\TheRock\build`). No rocprofv3 → profiling = wall-clock + chrono.

## Model (unchanged; verified from tensor dump in prior sessions, NOT MoE)

`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (14.61 GiB) — dense, 52 layers, hidden
6656, ffn 19968, vocab 202048, GQA 32 Q / 2 KV heads (head_dim 128), gated
attention + QK-norm. Drafter: DFlash-2 INT4 sidecar (5 layers, block 16, taps
layers 2/14/26/38/50, SWA 2048). MoE sections of the mission brief are **N/A**.

## Last known-good baseline (12-28, tags s1base, dfix1, mproj1, mproj2)

`muse_ab.py 3 s1base` medians: prefill 3.2K **389.7** (best 409.6), decode-greedy
**20.3** (best 22.8), effort-low 37.4, effort-xhigh 31.4, prod-sampling 34.5.
`muse_ab.py 3 dfix1` (EXP-3 dispatch kept): decode-greedy **22.2** (+9.4%), effort-low
**41.8** (+11.8%), effort-xhigh **35.3** (+12.4%), prod-sampling 46.9 (acceptance
variance; 33.1→39–47%), cold prefill ~400–412 tok/s (unchanged; the `muse_ab` prefill
cell is now a ~30 ms cache hit since T0).
`muse_ab.py 3 mproj2` (EXP-4 multi-matrix merge, runtime + drafter; `mproj1` runtime
only 23.9/45.4/38.3/46.9): decode-greedy **24.0** (+18.2% vs s1base), effort-low
**45.5** (+21.7%), effort-xhigh **38.4** (+22.3%), prod-sampling 42.8 (acceptance
variance; 42.8–46.9), cold prefill unchanged. Greedy SHA gate 4/4 on all. Full
tables: BENCHMARK_RESULTS.md.

## Current bottleneck

- **Decode (tok/s), MEASURED 12-28 (EXP-3 hipEvent profile, reverted; post-EXP-4
  inferred):** pre-EXP-3 full-width verify (rows=16) = draft 21.4 + verify GPU 152.4
  + accept 0.5 ≈ 175 ms; shrunk prose (rows=5) ≈ 147 ms; rows=1 GEMV = 89 ms.
  Verify is 94% GEMM: rows=16 GEMM 143.0 ms for 14.911 GB → **104 GB/s** (proj 44,
  aout 105, ffn_gu 135, ffn_down 115, head 137 GB/s); non-GEMM 9.4 ms; launch gap
  ~0.3 ms. The same matrices stream at 187–213 GB/s through the rows=1 GEMV kernel
  and ~240 GB/s hw ceiling → **the remaining gap is the batched Q4_K WMMA kernel's
  throughput** (256 threads, launch_bounds(…,1), ~40 KB smem staging), NOT launch
  gaps, attention, or tile geometry. EXP-4 drafter profile: draft = 22.8 ms GPU
  (b=16) / 18.7 (b=5); trunk lm_head re-run 5.5 ms (24%), ffn gu 5.8, down 2.7,
  attn 1.2–3.3, selector 0.35–1.34; drafter GEMMs ≈2.04 GB @ 128–137 GB/s. Prefill
  arithmetic: ~21 TFLOPS effective (compute-bound on the same WMMA kernel; weight
  floor 0.25 s vs ~8.3 s actual).
- **Fixed this session:** EXP-3 dispatch — `LaunchKQuantWmmaGEMMTyped` sent batches
  9–16 into the BN=32 tile (empty second 16-token half); `batch <= 8` → `<= 16`
  restores 16-token tile for m<3k (`prefill_quant_gemm.hip`, bit-identical SHA 4/4,
  effort-low/xhigh +12%, decode-greedy +9.4%) → verify GEMM ≈121 ms. EXP-4
  multi-matrix merge — `LaunchBatchedQuantGEMMPreQuantizedMulti` + `MultiMatRows`
  runs verify q/k/v/gate as one 68-CTA `<128,16,4,8,1>` grid and drafter q/k/v as
  one launch per layer (bit-identical SHA 4/4, +8.2–8.8% → decode-greedy 24.0 /
  effort-low 45.5 / effort-xhigh 38.4). Verify GEMM now ≈110 ms / ~135 GB/s at
  rows=16. Remaining = 8–15 h kernel surgery: T4 blocked-W4A8 port (or equivalent
  low-occupancy Q4_K batch kernel) or T2 tree-verify.
- **TTFT / serving (discovered AND FIXED this session — T0):** the continuation cache's
  snapshot-restore path REPLAYED all snapshot tokens (full recompute) instead of using the
  fast `LoadState` path, so every repeated/conversational prompt paid full prefill cost
  (~10–100× TTFT overhead; no tok/s effect). Fixed by restoring unconditionally via
  `LoadState`+`LoadRing`+`RestoreLogits` (commit `ef10eebff`): `cache_restore_ms`
  18.7/26.7 ms, `prefill_tokens=0`, cached TTFT 28/39 ms vs cold 397 ms ≈ **14×**. Details:
  NEXT_RUN_BACKLOG **T0** (now DONE); knowledge: OPTIMIZATION_KNOWLEDGE
  "Continuation-cache restore replays".

## Active experiment

**None running** — EXP-3 (decode-GEMM re-profile + batch 9–16 tile fix) and EXP-4
(multi-matrix small-M projection merge + drafter/prefill profile; always-full-width
retest rejected) DONE, verified, KEPT; T0 DONE. No server running (stop any gufo.exe
before a new engine run; one engine at a time). Instrumentation reverted; release
binary rebuilt clean from HEAD (`2c2562a55`) + EXP-4 edits.

## This session's deliverable (honest)

Baseline re-validation + T0 continuation-cache fix (`ef10eebff`) + **EXP-3: direct
decode verify profile replacing the 134 GB/s estimate, plus the batch 9–16 tile
dispatch fix (+9–12% decode cells, SHA 4/4)** + **EXP-4: multi-matrix small-M
projection launch merge (+8–9% more; verify GEMM ≈110 ms) + drafter/prefill profile
(draft 19–23 ms; prefill compute-bound) + always-full-width retest rejected again** +
grounded handoff. Headline after EXP-4: decode-greedy 24.0 / effort-low 45.5 /
effort-xhigh 38.4 / cold prefill ~400 (vs 20.3 / 37.4 / 31.4 / ~390 at session start).

## Immediate next actions (for the next session)

1. **T0 — DONE** (`ef10eebff`): cached TTFT ~14× cold. Nothing left.
2. **Decode-GEMM re-profile — DONE (EXP-3)**: measured 104–125 GB/s verify GEMM,
   found + fixed batch 9–16 BN=32 dispatch. **EXP-4 projection merge — DONE**:
   +8–9% (verify GEMM ≈110 ms ≈135 GB/s). Remaining rate gap (135–147 vs 187–213
   GEMV vs 240 hw) is the batched WMMA kernel itself, also capping prefill (~21
   TFLOPS) and the drafter.
3. Then decode tok/s: **T4 blocked-W4A8 GEMM port** (direct kernel lever on the
   measured 110 ms → ~65–80 ms verify GEMM; also lifts prefill and draft) or
   **T2 tree-verify** (accepted tokens/round, 8–15 h kernel surgery; verify premise
   measured; drafter attention grows with width). T3 Q4_K→Q8_0 pre-dequant:
   re-check first — Q8_0 doubles bytes and would need ≥271 GB/s to break even.