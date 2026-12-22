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