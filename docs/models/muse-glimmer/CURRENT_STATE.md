# CURRENT STATE — Muse Glimmer 1.5 optimization mission (2026-12-21)

Mission window: 2026-12-21 ~22:50 local, 10 h max. Objective: greatest
defensible performance improvement, measured, preserved, documented. Working
record lives in this directory (the six mission files); published tables remain
BENCHMARKS.md / EXPERIMENTS.md / QUALITY.md / MISSION-REPORT.md.

## Git state

- Branch `main`, HEAD `fdaacf32e` "docs(muse-glimmer): record selector
  greedy-ranking blocker for tree-verify" on top of `41937eaaa` (session docs
  checkpoint: baseline + EXP-1 + grounded backlog). Muse engine code ==
  `53d491a76` (unchanged; EXP-1 reverted). Prior Muse mission final commit
  `37a90bc47` is an **ancestor**, so HEAD contains all Muse E2–E10 optimizations
  plus later qwen3.8 / qwen4 work.
- `build/release/gufo.exe` = known-good baseline build (rebuilt after EXP-1
  revert); Muse code unchanged since `37a90bc47`.
- User-dirty files left untouched and unstaged (qwen4 / gufo-desk work): see
  `git status`. Never stage them.

## Hardware (verified this session)

- CPU: AMD Ryzen AI MAX+ 395 (Strix Halo), 16 cores / 32 threads.
- GPU: integrated Radeon 8060S = **gfx1151**, driver 32.0.32015.7029 (2026-10-17).
- Memory: 128 GiB LPDDR5X installed (8×16 GiB Micron, 8000–8532 MT/s); OS-visible
  31.65 GiB, ~96 GiB dedicated GPU carve (BIOS UMA). Memory is not the constraint.
- OS: Windows 11 Pro build 26300. HIP via TheRock (`C:\TheRock\build`), gfx1151.

## Model (verified from tensor dump, NOT MoE)

`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` — dense transformer, 731 tensors
(418 Q4_K + 313 F32). hidden 6656, vocab 202048, intermediate 19968, **52 layers**,
GQA 32 Q heads / 2 KV heads (head_dim 128), gated attention + QK-norm. Drafter:
DFlash-2 INT4 sidecar (5 layers, block 16). No expert/router tensors → the MoE
sections of the mission brief are **N/A** for this model.

## Last known-good baseline (commit 37a90bc47, INT4 pair, dflash2, 32K ctx)

See BENCHMARKS.md and the table in BENCHMARK_RESULTS.md. Headline: prefill
3.2K/8K/16K ≈ 396/394/387 tok/s, decode-greedy ≈ 20.9 tok/s, TTFT 16K ≈ 41.5 s.

## Current bottleneck (from prior profiling)

Decode verify round = draft 22 ms + verify 158 ms at ~1K ctx. Verify = 417 Q4_K
GEMMs at batch ≤17 + attention + head. GEMM floor ≈ 115 ms (≈15.4 GB weights read
once per verify ≈ 134 GB/s effective) vs ~240 GB/s hardware ceiling → decode GEMM
bandwidth under-utilization is the key headroom. Draft acceptance: reasoning
27–35%, prose 12–15%.

## Active experiment

**None.** EXP-1 (always-full draft width) was tested and REVERTED — see
OPTIMIZATION_LOG.md. Machine is at known-good HEAD `53d491a76` for Muse code;
`text_runner.cpp` restored to the adaptive policy; gufo.exe rebuilt; no server
running.

## Remaining session time / immediate next actions

1. **EXP-1 outcome:** always-full draft width REGRESSED prose decode-greedy
   20.4 → 19.6 median (−3.9%); reasoning unchanged. Shrink-to-quarter policy is
   still correct. Reverted + recorded. Lesson: verify row count is not free at low
   acceptance (bounds tree-verify value on prose).
2. Big levers (T2 tree verification, T3 W4A8 blocked-GEMM port) are grounded +
   documented as executable plans in NEXT_RUN_BACKLOG.md — both exceed the safe
   complete-and-validate window this session (8–15 h kernel surgery each).
3. No further contained code lever identified that is not already at best-in-class
   (draft-width policy confirmed optimal; chunk-2048 hard memory-gated; fq4 W4A8
   inert on this checkpoint). Next session should pursue T2 or T3, or re-profile to
   confirm the 134 GB/s decode GEMM bottleneck before committing.
4. **New T2 blocker found + resolved in-source (this session):** under greedy the
   drafter selector exports only `candidate_ids` (pre-transition order) + one-hot
   probs; the true ranking signal `path_scores` (top_scores + low-rank transition)
   is computed but NOT exported (dflash_kernels.hip FinalizeSelector 530-672). A
   faithful best-first tree must first export `path_scores` (additive change to the
   qwen36_a3b-shared selector → parity gate) or approximate with candidate_ids
   order. Recorded in NEXT_RUN_BACKLOG T2 + OPTIMIZATION_KNOWLEDGE.