# CURRENT STATE — Muse Glimmer 1.5 optimization mission (2026-12-28)

Mission window: 2026-12-28 ~01:17 local, 10 h max (deadline ~11:17). Objective:
greatest defensible performance improvement, measured, preserved, documented.
Working record lives in this directory (the mission files); published tables
remain BENCHMARKS.md / EXPERIMENTS.md / QUALITY.md / MISSION-REPORT.md.

## Git state

- Branch `main`, HEAD `ef10eebff` (12-28), in sync with `origin/main`.
- **Uncommitted USER WIP — never stage/revert:** docs/models/qwen4-35b-a3b/
  {BENCHMARKS,EXPERIMENTS}.md, src/models/qwen38_flash_next/{engine.cpp,
  timed_router.hpp}, tests/models/qwen38_flash_next/timed_router_test.cpp,
  tools/windows/launcher.ps1 (qwen4/qwen38/desk work, unrelated to Muse).
- `build/release/gufo.exe` (119 MB) built 2026-12-28 00:56 from that dirty tree.
  Greedy SHA gate `muse_greedy_fix.py s1gate 128` = 4/4 match vs
  muse_greedy_final.json → binary is behaviorally identical to the known-good
  Muse baseline despite the dirty tree.
- **Muse engine code changed this session:** `src/models/muse_glimmer/text_runner.cpp` only —
  the T0 continuation-cache restore fix (commit `ef10eebff`, pushed). No checkpoint/model
  change; Muse lineage still `37a90bc47` + this fix (E2–E10 all present).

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

## Last known-good baseline (RE-VALIDATED this session, tag s1base)

`muse_ab.py 3 s1base` medians: prefill 3.2K **389.7** (best 409.6), decode-greedy
**20.3** (best 22.8), effort-low 37.4, effort-xhigh 31.4, prod-sampling 34.5.
Matches the documented baseline (decode ~20.9, prefill ~390). Greedy SHA gate 4/4.
Server-log draft acceptance: greedy-4k 20.9%, effort-low 40.9%, effort-xhigh
32.2%, prod-sampling 33.1%. Full table in BENCHMARK_RESULTS.md.

## Current bottleneck

- **Decode (tok/s):** verify round = draft 22 ms + verify 158 ms @ ~1K ctx. Verify
  = 417 Q4_K GEMMs at batch ≤17 + attention + head. GEMM floor ≈ 115–120 ms
  (~15.4 GB weights/round ≈ 134 GB/s effective vs ~200 GB/s realistic ceiling).
  Verify batches (5–17) ALREADY run the SMALL_8x1 tile `<128,32,4,8,1>` (opt-e6
  `e78ef6c61` + E9 `e9da6a763`) — **tile geometry is exhausted, not a lever.**
  Remaining decode headroom = kernel surgery only: T2 tree-verify or T3 W4A8
  blocked-GEMM port (8–15 h each). No contained <2 h decode lever exists.
- **TTFT / serving (discovered AND FIXED this session — T0):** the continuation cache's
  snapshot-restore path REPLAYED all snapshot tokens (full recompute) instead of using the
  fast `LoadState` path, so every repeated/conversational prompt paid full prefill cost
  (~10–100× TTFT overhead; no tok/s effect). Fixed by restoring unconditionally via
  `LoadState`+`LoadRing`+`RestoreLogits` (commit `ef10eebff`): `cache_restore_ms`
  18.7/26.7 ms, `prefill_tokens=0`, cached TTFT 28/39 ms vs cold 397 ms ≈ **14×**. Details:
  NEXT_RUN_BACKLOG **T0** (now DONE); knowledge: OPTIMIZATION_KNOWLEDGE
  "Continuation-cache restore replays".

## Active experiment

**T0 continuation-cache restore fix — DONE, verified, KEPT** (commit `ef10eebff`, pushed).
Gates: cold greedy SHA 4/4; repeated-prompt output byte-identical; cached TTFT ~14× cold;
draft acceptance preserved. `muse_ab` A/B (Gate 3) not run — the fix does not touch decode
and acceptance held. Server may still be running (tag s1base, port 8901); stop it before a
new engine run (one engine at a time).

## This session's deliverable (honest)

Baseline re-validation + the continuation-cache-replay discovery + **T0: the fix,
implemented, gated and kept** + dispatch-map / bottleneck confirmation (tile lever
exhausted) + grounded handoff. **Headline tok/s unchanged** (prefill 389.7 /
decode-greedy 20.3): T0 is a restore/TTFT fix, not a decode-kernel change. The
remaining decode levers are 8–15 h kernel surgery.

## Immediate next actions (for the next session)

1. **T0 — DONE** (commit `ef10eebff`, pushed; was top priority): restore now uses
   `LoadState`+`LoadRing`+`RestoreLogits` unconditionally instead of full replay.
   Cached TTFT ~14× cold, cold greedy SHA 4/4, output byte-identical, acceptance
   preserved. Nothing left to do here.
2. **Decode-GEMM re-profile** — close the 134 GB/s → ~200 GB/s verify-GEMM gap before
   committing to kernel surgery.
3. Then decode tok/s: T2 (tree-verify, C1 reasoning) or T3 (W4A8 port).