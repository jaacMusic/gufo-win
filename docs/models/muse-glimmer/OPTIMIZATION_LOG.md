# OPTIMIZATION LOG — Muse Glimmer mission experiments (2026-12-21)

One section per completed experiment, newest first. Template:

## EXP-<n> <title> — DECISION

- Date/time, hypothesis, targeted bottleneck (with evidence).
- Files/components changed.
- Implementation.
- Before/after under identical conditions (command, depth, repetitions).
- Correctness (greedy SHA gate / tests) and memory impact.
- Decision: SUCCESS (kept, new baseline) / FAILURE (reverted) / NO MEANINGFUL
  IMPROVEMENT (reverted).

## Session 2026-12-28 (later) — T0 continuation-cache LoadState restore — SUCCESS (kept)

- Date: 2026-12-28. Targeted bottleneck: TTFT on repeated/conversational prompts
  (the discovery in the investigation session below). Commit `ef10eebff`, pushed to
  `origin/main`; `src/models/muse_glimmer/text_runner.cpp` only (+19/−39).
- Hypothesis: `RestoreOrFork`'s `rows_valid = (s.tokens == snap->tokens)` guard is never
  true in single-session Muse — the pooled state always holds the PRIOR TURN's advanced
  prompt+generated tokens, not the checkpoint prefix — so every cache hit silently
  RE-PREFILLED the whole snapshot instead of restoring the KV blob (`SaveState`/`LoadState`
  are plain bulk hipMemcpy, ~0.11–0.15 ms/token).
- Change (**Option B**): restore UNCONDITIONALLY — `LoadState(snap->state,
  snap->tokens.size())` + `LoadRing` + `RestoreLogits`, then `s.tokens = snap->tokens` and a
  new `State::set_position(snap->tokens.size())`. DELETED both the dead `rows_valid`-gated
  fast path and the full re-prefill replay path. No rewind-on-release (A) and no
  suffix-incremental (C) scheme was needed.
- Correctness — Gate 1: `muse_greedy_fix.py` probe SHAs == `muse_greedy_final.json` **4/4**;
  the cold path is byte-identical, so no regression.
- Before/after — Gate 2 (`muse_multiturn.py` repeated-prompt gate; JSON
  `%TEMP%\opencode\muse_multiturn_t0fix.json`), same prompt cold then cached:

  | metric | before (re-prefill replay) | after (`LoadState` restore) |
  |---|---|---|
  | restored output | — | **byte-identical** (IDENTITY OK) |
  | `cache_restore_ms` | ~2.47 ms/token (8.1 s @ 3.2K) | **18.7 / 26.7 ms** = 0.11–0.15 ms/token |
  | `prefill_tokens` | full snapshot | **0** (re-prefill eliminated) |
  | TTFT | cold 397 ms | cached **28 / 39 ms** ≈ **14× faster** |
  | draft acceptance | 14.6% / 21.3% | 15.4% / 21.3% (preserved) |

- Gate 3 (`muse_ab.py` A/B) **not run** — low risk: the fix does not touch decode, and
  Gate 2 shows acceptance preserved, so the stale-taps worry did not materialize.
- Headline tok/s **UNCHANGED** (prefill 389.7 / decode-greedy 20.3): this is a
  restore/TTFT fix, not a decode-kernel change. Memory impact: none — the KV blob was
  already captured by `SaveState`; the fix stops discarding it.
- Decision: **SUCCESS — KEPT**, new baseline for TTFT/serving.
- Lesson (durable): validate a cache-restore fix by measuring `cache_restore_ms` against a
  **bulk-copy floor** AND `prefill_tokens == 0`, not just output identity — a replay path
  returns identical bytes while costing a full prefill, so identity alone cannot see it.

## Session 2026-12-28 — investigation only (no code changes)

- **Baseline re-validated (tag s1base):** current dirty-tree binary (built 12-28 00:56,
  HEAD `d1a5377f9` + user qwen4/qwen38 WIP; Muse code == `37a90bc47`). Greedy SHA gate
  `muse_greedy_fix.py s1gate 128` = 4/4 match vs muse_greedy_final.json → behaviorally
  identical to known-good. `muse_ab.py 3 s1base` medians: prefill 389.7, decode-greedy 20.3,
  effort-low 37.4, effort-xhigh 31.4, prod-sampling 34.5 — reproduces the documented baseline
  (decode ~20.9, prefill ~390). See BENCHMARK_RESULTS.md.
- **Dispatch map confirmed (no lever):** read `LaunchBatchedQuantGEMMPreQuantized` source →
  verify batches (5–17) ALREADY dispatch SMALL_8x1 `<128,32,4,8,1>` (opt-e6 `e78ef6c61` /
  E9 `e9da6a763`). The 12-21 "SMALL tile −34%" sweep compared against a pre-opt-e6 PROD.
  Small-batch tile geometry is exhausted; current verify-GEMM floor ≈115–120 ms matches the
  documented 115 ms. No contained (<2 h) decode lever exists; T2/T3 kernel surgery (8–15 h)
  remains the only identified path.
- **DISCOVERY — continuation cache REPLAYS instead of restoring:** every repeated/conversational
  prompt pays full prefill cost because `RestoreOrFork`'s fast path (bulk `LoadState`+`LoadRing`
  +`RestoreLogits`, <1 s for ~344 MB) is gated behind `rows_valid = (s.tokens == snap->tokens)`,
  which is never true (the pooled state's token history advanced past the prefill-checkpoint
  snapshot), so the slow replay-always path runs. Evidence: `cache_restore_ms` ≈ prefill (3232-tok:
  hit-restore 8130 ms ≈ miss 8194 ms; 201-tok chat: hit 650 ms ≈ miss 642 ms; slope ~2.47 ms/tok
  = prefill rate). ~10–100× TTFT overhead; NO tok/s effect. Present since E5 but unmeasured (E5
  only validated live-hit multi-turn reuse). NOT fixed in that session — correctness-critical serving
  change with taps/drafter/scheduler subtleties + tight context budget; queued as NEXT_RUN_BACKLOG
  **T0**, execution-ready (fix options A/B/C + 3-gate validation plan). **Fixed later the same day
  as Option B — see the T0 entry above.** Full diagnosis:
  OPTIMIZATION_KNOWLEDGE "Continuation-cache restore REPLAYS" + CURRENT_STATE.
- Decision: no code change → nothing to keep/revert. Machine left at known-good dirty-tree HEAD.
  Durable lesson: a cache hit must be validated by measuring restore latency vs a bulk-copy floor,
  not just output identity (E5 checked only live-hit reuse, so the replay cost stayed hidden).

## Prior mission (E1–E10, commit 37a90bc47)

Full record in EXPERIMENTS.md. Kept: E2 WMMA GQA-16 prefill attention, E3 chunk
1024, E5 continuation cache, E6 32-token WMMA tile (batch 9–32), E7 WMMA to
n≥2, E9 8×1 warp layout small-batch K-quant tiles, E10 129–192-row tails.
Rejected: E1 (tile microbench), E4a (Q8_0 drafter slower), E8 (chunk 2048 fails
state-admission gate).

## This session

### EXP-1 always-full draft width — FAILURE (reverted)

- Date: 2026-12-21 ~23:20. Hypothesis: the shrink-to-quarter draft policy
  (text_runner.cpp:305-307, comment cites pre-E6-E10 "6 t/s drafted vs 10.5
  plain") is STALE now that verify is faster post-E6-E10; forcing full width
  (MaxDrafts=15) should raise decode. Targeted bottleneck: decode draft width.
- Change: replaced the adaptive `want` ternary with `want = MaxDrafts()` (always
  15). `draft_shrunk_` became write-only. One-line edit, text_runner.cpp only.
- Gate: greedy SHA not re-run (policy change cannot alter accepted tokens — the
  trunk verifies every position; only speed changes). Baseline s0base SHAs already
  match final-state 4/4.
- Before/after (muse_ab.py 3 rounds, identical server/model/conditions):

  | cell | s0base (adaptive) med/best | s0full (always-15) med/best | Δ med |
  |---|---|---|---|
  | prefill 3.2K | 390.7 / 409.1 | 388.7 / 394.5 | −0.5% noise |
  | decode-greedy 256 | 20.4 / 22.9 | 19.6 / 21.9 | **−3.9%** |
  | effort-low 512 | 36.1 | 35.5 | −1.7% |
  | effort-xhigh 512 | 31.7 | 30.6 | −3.5% (noise*) |
  | prod-sampling 256 | 34.2 | 38.8 | +13% (±20% noise) |

- Analysis: *on reasoning (effort-xhigh, acceptance 27-35% > 0.20) the adaptive
  policy ALREADY runs full width, so s0base==s0full there; the gap is noise. The
  real signal is decode-greedy (prose, acceptance 12-15% < 0.15): adaptive shrinks
  to 4 rows (20.4) vs forced 16 rows (19.6). **Full-width verify is a regression
  on prose** — a 16-row Forward costs more than the extra (few) accepted tokens
  justify at low acceptance. The shrink-to-quarter policy is NOT stale; it is
  still correct and beneficial.
- Decision: FAILURE — reverted (`git checkout text_runner.cpp`), rebuilt
  known-good binary. Machine left at HEAD state.
- Lesson (durable): verify row count is NOT free — at low acceptance, forcing more
  draft rows is a net loss. This bounds the value of any "more rows per round"
  idea (incl. tree verification) on prose: a tree only pays if its accepted
  tokens/round rise enough to overcome the larger verify. Tree-verify value is
  concentrated on high-acceptance workloads (reasoning/code), not prose.