# NEXT RUN BACKLOG — Qwen3.8-Flash-Next (2026-12-21 mission)

Statuses: IN PROGRESS / AWAITING VALIDATION / PROMISING-UNINVESTIGATED /
REJECTED. Every unfinished task must appear here with its exact next action.

## T1 — Establish fresh session baseline — COMPLETE (2026-12-21)

- Results recorded in BENCHMARK_RESULTS.md "Session baseline" (AR pp2048
  1619.48/1476.80, tg128 37.07/32.81; MTP pp2048 1567.55/1435.40, tg128
  58.82/63.86; logs base-ar.txt, base-mtp.txt).
- Architecture independently verified from the checkpoint GGUF header
  (shard1.meta.json); matches config.hpp on every value.
- Remaining (optional): more repetitions/depths only if an A/B comparison
  turns out noise-limited; single-rep caveat recorded.
- Next action: none for T1.

## T2 — Profile pp2048 + decode, confirm ceilings — IN PROGRESS

- Status: `GUFO_TRACE=1` phase-level decode traces running now (AR n-gen 1024,
  MTP n-gen 2048; `T2-trace-{ar,mtp}.txt` in the mission dir; reports print
  every ~10 s of decode). Graph mode preserved (no LAYERS flag) so absolutes
  are trustworthy; per-layer attribution via GUFO_TRACE_LAYERS afterwards
  (eager pollution: ratios only).
- Files: `tools/prof/prof.py` needs rocprofv3 — NOT available on this box;
  use GUFO_TRACE/GUFO_TTFT_DEBUG/GUFO_TRACE_LAYERS. `tools/prof/isa_mix.py`
  for kernel ISA questions.
- Next action: read traces; bucket decode ms/token by phase (moe vs attn vs
  gdn vs mix/comb vs host idle); compare vs bandwidth floors; then decide the
  first experiment.

## T3 — Low-width prefill expert sweep (ideas 1/2) — PROMISING-UNINVESTIGATED

- See UNCONVENTIONAL_IDEAS.md 1–2. Biggest documented remaining prefill lever
  (~110 ms/pass floor) but likely at bandwidth ceiling; validate bytes-vs-kernels
  split before any implementation.

## T4 — Warm-turn TTFT floor (131–157 ms) — PROMISING-UNINVESTIGATED

- Dominated by the same per-pass expert floor for small deltas; serving
  relevance high. Depends on T3 findings.

## T5 — PLE layer fusion (qwen4 E5 carry-over) — PROMISING-UNINVESTIGATED

- +11 ms/prefill-pass outlier; deferred on qwen4, open here. Medium prize,
  high complexity.

## T6 — Attention epilogue rewrite (qwen4 future-op #1) — PROMISING-UNINVESTIGATED

- attnproj 19.4 vs ~35 TF/s; ~3% pp at full-attention widths. High complexity,
  sha-gated (accumulation order).