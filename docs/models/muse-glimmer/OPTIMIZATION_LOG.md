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

## Session 2026-12-28 (late follow-up) — EXP-4 multi-matrix small-M projections + drafter profile — SUCCESS (kept)

- Date: 2026-12-28 ~15:30. Three ranked follow-ups to EXP-3: (1) retest
  always-full-width, (2) merge the small-M projection launches, (3) profile the
  drafter and prefill.
- **(1) Always-full-width — REJECTED (reverted):** `want = MaxDrafts()` always
  in `text_runner.cpp`, SHA 4/4; `muse_ab.py 3 full1`: decode-greedy 22.1,
  effort-low 42.0, effort-xhigh 34.7, prod 38.9 vs EXP-3 22.2 / 41.8 / 35.3 —
  flat. Server log: prose acceptance drops to 19.9 / 16.5 / 17.4% at 15 drafts
  (vs ~21% at 4 drafts), so wider drafts buy nothing on prose. Adaptive shrink
  kept.
- **(2) Multi-matrix projection launch — KEPT:** post-EXP-3 proj still ran at
  ~44 GB/s because attn_k/v are m=256 = 2 row tiles (2 CTAs on 40 CUs), q/gate
  m=4096 = 32 CTAs: 4 serialized launches per layer × 52.
  `MultiMatRows` (up to 4 w/y/m pointers) added as kernel arg, opt-in template
  bool `kMultiMat` remaps `blockIdx.y` across the concatenated row-tile spans
  (`prefill_quant_gemm.hpp`). New `LaunchBatchedQuantGEMMPreQuantizedMulti`
  (`prefill_quant_gemm.hip`, declared in ops/gemm.hpp) merges into one
  `<128,16,4,8,1>` launch when all matrices are Q4_K, batch≤16 and m<3k
  (q+k+v+gate = 68 CTAs, matching q/gate alone + k/v now in the same wave);
  otherwise falls back per matrix. Muse verify q/k/v/gate and DFlash drafter
  q/k/v now use it (same quantize + kernel sequence → bit-identical). Other
  WMMA launch sites pass `MultiMatRows{}`.
- Gates: greedy SHA 4/4 (`mproj1`, `mproj2`). `muse_ab.py 3 mproj1` (runtime
  merge): decode-greedy 23.9 (best 27.3), effort-low 45.4, effort-xhigh 38.3,
  prod 46.9. `muse_ab.py 3 mproj2` (+ drafter merge): 24.0 (best 26.8), 45.5,
  38.4, prod 42.8. vs EXP-3 dfix1: +8.2% / +8.8% / +8.8% (≈11 ms of the ~147 ms
  round; drafter merge ~1 ms, in noise). vs original s1base: decode-greedy
  20.3→24.0 (+18.2%), effort-low 37.4→45.5 (+21.7%), effort-xhigh 31.4→38.4
  (+22.3%). Cold prefill unchanged (~400–412 tok/s; the `muse_ab` prefill cell
  remains the T0 cache hit).
- **(3) Drafter profile** (temporary `GUFO_DPROF` hipEvent instrumentation in
  `DFlash::Draft`, reverted; `%TEMP%\opencode\muse_serve_dprof2.err.log`, 47
  rounds b=5 + 84 b=16; SHA 4/4 while instrumented). Medians (ms, layer sections
  summed over the 5 drafter layers):

  | section | b=16 | b=5 |
  |---|---|---|
  | head (sel_hidden + trunk lm_head 0.756 GB Q4_K) | 5.51 | 5.37 |
  | ffn gate+up | 5.83 | 5.73 |
  | ffn down | 2.73 | 2.69 |
  | qkv | 1.91 | 1.89 |
  | attention (bidirectional) | 3.34 | 1.17 |
  | o projection | 0.61 | 0.60 |
  | conv proj + attn/ffn norms | 1.38 | 1.40 |
  | selector | 1.34 | 0.35 |
  | embed + out norm | 0.14 | 0.12 |
  | total | 22.8 | 18.7 |

  Drafter weight GEMMs ≈2.04 GB at 128–137 GB/s (same WMMA ceiling); head
  re-runs the trunk lm_head every draft round = 24% of draft; attention and
  selector scale with width (+2.16 ms att, +1.0 ms sel at b=16 vs b=5); q/k/v
  ran at 45 GB/s — fixed by (2). Prefill not instrumented: 3225 tokens = 4
  chunk-1024 forwards, ~171 TFLOP GEMM in ~8.3 s ≈ 21 TFLOPS vs a 60 GB/240 ≈
  0.25 s weight-read floor → prefill is GEMM-compute-bound on the same WMMA
  kernel (T4 territory), not a separate per-kernel leak.
- Decision: **SUCCESS — items (2) and (3) kept + documented; item (1) rejected.**

## Session 2026-12-28 (later still) — EXP-3 decode-GEMM re-profile + batch 9–16 tile fix — SUCCESS (kept)

- Date: 2026-12-28 ~14:30. Targeted bottleneck: the documented "134 GB/s effective
  verify GEMM (15.4 GB / 115–120 ms)" gap, which was an ESTIMATE, never measured;
  re-profile before committing to the 8–15 h T2/T3 kernel surgery.
- Method (measurement only, reverted): temporary `hipEventRecord` instrumentation in
  `Runtime::Forward` (2+52×12+5 = 631 events; `GUFO_PROF=1` env-gated, prints one
  window-total line per verify Forward) and in `DecodeStep` (`GUFO_ROUND`: draft /
  verify / accept wall times). Built into `build/release/gufo.exe`, ran
  `muse_ab.py 2 rprof2` against it (733 verify rounds logged; greedy SHA gate
  4/4 vs `muse_greedy_final.json` → instrumented binary behavior-identical).
  Log: `%TEMP%\opencode\muse_serve_rprof2.err.log`. Instrumentation reverted before
  the shipped change. The report loop's own `hipEventElapsedTime` queries + log
  writes add ~40 ms/round HOST time (profiled `muse_ab` tok/s deflated 18–22% vs
  baseline); GPU window times are unaffected.
- Head-attribution quirk (documented so nobody misreads it): the event recorded
  right after the head `KRmsNorm32` is timestamped after the head GEMM, so the
  `head` window reads ~0.06 ms while the head GEMM's ~5.5 ms lands in the `hnorm`
  window (`hpre→h0`). Verified by adding a probe mark before the norm (`hgap` 0.02
  ms, i.e. the pre-mark is right at layer 52's end). Report `head` = `hnorm+head`
  (= hpre→h1: norm+quant+head GEMM); all 624 layer windows look sane and sum
  exactly with `gpu_ms`.
- Medians by verify row count (sum of per-window medians; bucket GB = Q4_K
  weights read: proj 1.695 (q,k,v,gate), aout 0.797, ffn_gu 7.775, ffn_down 3.888,
  head 0.756; total 14.911 GB):

  | rows (rounds) | GEMM ms | GB/s | proj | aout | ffn_gu | ffn_down | head | non-GEMM | verify GPU |
  |---|---|---|---|---|---|---|---|---|---|
  | 16 (544, full width) | 143.0 | **104.3** | 38.25 (44.3) | 7.62 (104.6) | 57.76 (134.6) | 33.85 (114.9) | 5.54 (136.5) | 9.4 | 152.4 |
  | 5 (144, prose shrunk) | 118.9 | **125.4** | 25.31 (66.9) | 5.58 (142.8) | 56.22 (138.3) | 26.45 (147.0) | 5.36 (141.2) | 8.8 | 127.7 |
  | 1 (11, plain GEMV) | 79.8 | **186.8** | 10.95 (154.8) | 5.81 (137.4) | 38.68 (201.0) | 20.82 (186.7) | 3.55 (213.2) | 9.3 | 89.1 |

  (rows 8: 118.2 ms / 126 GB/s; rows 9: 133.5 ms / 112 GB/s; rows 10–15 ≈ rows 16.)
  Round anatomy (medians): rows 16 = draft 21.4 + verify GPU 152.4 + accept 0.5
  ≈ 175 ms; rows 5 = draft 18.3 + verify 127.7 + accept 0.3 ≈ 147 ms; rows 1 =
  verify 89.1. Launch gap host−GPU ≈ 0.3 ms (not the problem); non-GEMM GPU 9.4 ms
  total (6%: softcap 1.22, attn 1.19, kv 1.95, addn 2.49, norm+quant 0.62, swiglu
  0.70, rope 0.33, embed+d2h 0.34). **GEMM is 94% of verify; draft is ~12% of the
  round.**
- Findings:
  1. Real full-width verify GEMM is WORSE than the estimate: 143 ms / 104 GB/s
     (not 115–120 ms / 134 GB/s). The 134 figure coincidentally matched the
     row-5 shrunk path (125 GB/s) and the ffn_gu/head buckets (135–137).
  2. Same matrices through the rows=1 GEMV kernel stream at 187–213 GB/s
     (`Q8KBlockGEMVKernel_2Rows`, 128 threads, launch_bounds(…,4), no smem) vs
     ≤141 GB/s through the batched Q4_K WMMA kernel (`<128,…>` 256 threads,
     launch_bounds(…,1), ~40 KB smem staging, Q4_K dequant + int8 WMMA) — the
     kernel path itself leaves ~1.4–1.5× vs the ~240 GB/s hw ceiling.
  3. **Dispatch bug found (fixable in one line):** `LaunchKQuantWmmaGEMMTyped`
     used the 16-token tile (BN=16) only for `batch<=8` at `m<3k`; batches 9–16
     fell into the `9≤batch≤32` branch and ran BN=32 with its second 16-token
     half EMPTY. Natural experiment rows 5 vs 16: proj 66.9→44.3 GB/s, aout
     142.8→104.6, ffn_down 147.0→114.9 while ffn_gu (BN=32 in both, m=19968≥3k)
     stays 138→135.
- Fix (kept): `if (batch <= 8)` → `if (batch <= 16)` in the first branch of
  `LaunchKQuantWmmaGEMMTyped` (`src/models/qwen/hip/kernels/prefill_quant_gemm.hip`)
  + comment. Batches 9–16 with m<3k now take the same 16-token tile as batch≤8
  (m≥3k stays BN=32; `TryLaunchQuantPrefillWave64` untouched). Shared dispatcher:
  also applies to qwen4-35b-a3b verify; tile choice is numerically neutral.
- Gates: greedy SHA `muse_greedy_fix.py dfix1 128` = **4/4 match** vs
  `muse_greedy_final.json` (bit-identical). `muse_ab.py 3 dfix1` (clean build,
  same server flags) vs `s1base` baseline:

  | cell | s1base med | dfix1 med | Δ |
  |---|---|---|---|
  | decode-greedy 256 | 20.3 | **22.2** | +9.4% |
  | effort-low 512 | 37.4 | **41.8** | +11.8% |
  | effort-xhigh 512 | 31.4 | **35.3** | +12.4% |
  | prod-sampling 256 | 34.5 | **46.9** | +36% (acceptance-confounded) |
  | prefill 3.2K (cold, log) | 389.7 | 399–412 (3 cold prefills in log) | unchanged |

  decode-greedy gains at the margin because its acceptance (21.3%) pushes the
  adaptive EMA over 0.20 so it switches to full width for part of the 256 tokens.
  prod-sampling varies with sampling acceptance (33.1% → 39.3–47.3%) — discount it.
  The `muse_ab.py` prefill cell now reads ~17k tok/s: since the T0 fix, a prompt
  already in the session cache restores in ~30 ms (`prefill_tokens=0`), and the
  greedy gate primed the same prompts; use the cold prefills from the same log.
- Remaining headroom after the fix: rows-16 GEMM ≈ 121 ms (143.0 − 22.1 saved on
  proj/aout/ffn_down) → ~124 GB/s effective; ffn_gu (57.8 ms @ 135 GB/s) and head
  (5.5 @ 137) still run the BN=32 tile, and ALL buckets still stream at 135–147
  GB/s vs GEMV's 187–213 and hw ~240. That structural kernel gap is the T4
  `w4a8_blocked` port (or an equivalent low-occupancy-cost Q4_K kernel); T3
  pre-dequant would raise bytes too. T2 tree-verify premise is unchanged: verify
  is weight-stream-bound and row count is nearly free above the shrunk width
  (rows 9–16 now cheaper still).
- Decision: **SUCCESS — KEPT** (dispatch fix + this record). Details in
  BENCHMARK_RESULTS.md EXP-3 and OPTIMIZATION_KNOWLEDGE.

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