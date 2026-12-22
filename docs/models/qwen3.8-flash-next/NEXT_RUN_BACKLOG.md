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

## T2 — Profile pp2048 + decode, confirm ceilings — COMPLETE (2026-12-21)

- Decode attribution DONE (graph-mode GUFO_TRACE; OPTIMIZATION_KNOWLEDGE.md
  "Decode profile"): AR body 24.7-25.2 ms/token ≈ 232 GB/s = bandwidth
  ceiling; MTP cycle 41-42 ms busy (verify-body 87%, draft cheap, idle 6%).
- Prefill LAYERS attribution DONE (T2-trace-layers-ar.utf8.txt + width sweep
  T2-wsweep-p{256,512,1024}.txt): moe 44% of pp2048 (t(w) = 3.82 ms +
  0.00363 ms/token/layer), GDN chain 28%, HC mix/combine 22%, full-attn 7%,
  head+layer47 5%. Trace semantics documented (head bucket = layer47 + head;
  w0 = overlap calibration; no layer47 bucket).
- Head question RESOLVED (T3-reps5-p256.txt): steady prefill head ≈ 3 ms;
  the 2-sample 55 ms average was a ~130 ms first-call artifact. Prefill head
  is not a bottleneck. Methodology lesson recorded in OPTIMIZATION_KNOWLEDGE.
- Next action: none for T2; experiment selection below.

## T7 — Decode/verify head GEMV — CLOSED: NO MEANINGFUL IMPROVEMENT (2026-12-21)

- Microbench (tools/bench/head_gemv_bench.hip, EXP-1): retained GEMV at
  233.6 GB/s = 1.01× its read ceiling; rows-per-CTA variants bit-identical,
  no gain. Head is honest bandwidth work; screening is correctness-blocked.
- No production change. Bench kept in tools/bench (not wired into engine).
- Next action: none for T7.

## T8 — gdnproj prefill efficiency — CLOSED: premise invalid (2026-12-21)

- EXP-2 (read-only): ssm_in is stacked 2560→16384 (qkv 10240 + z-gate 6144),
  not 2560→10240. gdnproj achieves 34.6 TF/s ≥ the sibling's 32 TF/s WMMA
  ceiling; gdnout 31.7 TF/s. No gap, no change. See OPTIMIZATION_LOG EXP-2.
- Next action: none for T8.

## T9 — MTP idle / host-work audit — CLOSED: no code change (2026-12-21)

- Static itemization done (engine.cpp PrepareDecode/FinishDecode; see
  OPTIMIZATION_LOG EXP-3): chain fully host-known before verify; per-cycle
  host = acceptance loop + sampler + controller + graph-launch gaps; no
  single heavy item; candidate-logits D2H only on sampled fallback.
- Serve measurement (T10 run #1 logs): under prose decode the PLE path does
  ~4200 disk reads + ~3900 cache hits per request (~50% unique-row miss);
  under bench filler the 0.77–0.95 ms prefix-end→body wait is mostly
  overhead, not I/O (high hit rate). Residual critical-path PLE cost ≈ 2%
  of MTP cycle.
- Decision: NO CHANGE tonight. Overlap fixes are constrained by broken
  gfx1151 stream concurrency (UNCONVENTIONAL_IDEAS #8) and the GPU-sync
  structure; PLE table full residency is infeasible at long context (memory
  budget). Parked as serving levers: PLE hot-set residency (idea 2 ext.) and
  graph-launch-count instrumentation (#7 → T12 below).
- Next action: none for T9.

## T10 — MTP flag A/B on current build (serve path) — IN PROGRESS (2026-12-21)

- bench.cpp lacks --mtp-policy/--mtp-draft-vocab → A/B runs through serve.
- Run #1 (single sample, 112-tok prose, 256 tok greedy): decode_tps
  A-default 60.39 / B-latin 62.56 (+3.6%) / C-survival 62.03 (+2.7%) /
  D-both 61.55 (+1.9%); identical draft stats (193 proposed/156 accepted,
  80.8%) across all four. Text oracle failed (model thinks: all 256 tokens
  are reasoning_content, content null) — fixed in v2.
- Run #2 (v2 script, t10-serve-ab-v2.ps1): 4 configs x 2 interleaved rounds,
  reasoning_content text oracle, full http metric lines. RUNNING.
- Decision rule: retain/report a flag only with a consistent measured gain
  across both rounds AND identical greedy text across configs (exact
  verification). qwen4 E10 precedent: production MTP flags were neutral
  there; README documents latin +4.9% / survival+latin +8.7% on the Sept
  board — verify whether they hold on this build.
- Next action: read v2 results, compute per-config means, write EXP-4 in
  OPTIMIZATION_LOG, update report §3, commit.

## T11 — Prefill chunk-tail split (short-prompt TTFT) — PROMISING-UNINVESTIGATED

- Serve run #1 observed: a 112-token cold prompt ran as prefill_chunks=2
  (max chunk 107 tokens). A 5-token tail pass pays the ~110–130 ms fixed
  per-pass cost (TTFT-WARM-PATH) for 5 tokens. If the scheduler can avoid
  splitting short prompts (or batch the tail with the first decode step),
  cold short-prompt TTFT could drop ~25–45%.
- Next action: read text_generation_scheduler.cpp prefill step sizing
  (consumed_tokens accounting ~line 684); find why 112 split into 107+5;
  check whether kMinBoundaryStep=128 (warm-path fix) governs; measure with
  serve (ttft_ms) before/after if a minimal fix exists.

## T12 — Graph-launch-count instrumentation (idea #7 carry-over) — PROMISING-UNINVESTIGATED

- ROCm/rocm-systems#10834 reports graph replay dispatch ~10x Vulkan's. MTP
  idle 2.4–2.7 ms/cycle, host/launch items ~1.5–1.8 ms. Count graph launches
  per cycle (graph pool / capture-replay path in executor.cpp); attribute
  idle fraction to replay dispatch before proposing merges.
- Next action: locate the graph pool replay path; add a temporary counter
  (diagnostic build only, not committed) or read capture/replay site counts
  statically; decide whether merged-graph work is justified.

## T3 — Low-width prefill expert sweep (ideas 1/2) — PROMISING-UNINVESTIGATED

- See UNCONVENTIONAL_IDEAS.md 1–2. Biggest documented remaining prefill lever
  (~110 ms/pass floor). Sweep fit: moe(w) = 3.82 ms fixed + 0.00363 w; the
  fixed part is likely weight gather at/near ceiling for the bench prompt's
  skewed routing (decode-overlap experiment already lost: 9.71 serial vs
  13.78 overlapped). Validate unique-expert counts vs bytes before any
  implementation; likely at ceiling.

## T4 — Warm-turn TTFT floor (131–157 ms) — PROMISING-UNINVESTIGATED

- Dominated by the same per-pass expert floor for small deltas; serving
  relevance high. Depends on T3 findings.

## T5 — PLE layer fusion (qwen4 E5 carry-over) — PROMISING-UNINVESTIGATED

- +11 ms/prefill-pass outlier; deferred on qwen4, open here. Medium prize,
  high complexity.

## T6 — Attention epilogue rewrite (qwen4 future-op #1) — PROMISING-UNINVESTIGATED

- attnproj 19.4 vs ~35 TF/s; ~3% pp at full-attention widths. High complexity,
  sha-gated (accumulation order).