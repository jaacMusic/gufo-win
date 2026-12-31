# BENCHMARK RESULTS — Muse Glimmer mission working record (2026-12-21)

Working record for this optimization session. Published/retained tables live in
BENCHMARKS.md; this file carries the session's fresh measurements with exact
conditions. Logs and raw JSON stay in `%TEMP%\opencode\` (muse_* files).

## Conditions

- Host: gfx1151 (Radeon 8060S), Windows 11 build 26300, 128 GiB LPDDR5X (~96 GiB
  GPU carve), OS-visible 31.65 GiB. See CURRENT_STATE.md.
- Binary: `build/release/gufo.exe` rebuilt 2026-12-21 22:49 from HEAD `53d491a76`
  (Muse engine code identical to baseline `37a90bc47`).
- Model: `%USERPROFILE%\models\muse-glimmer-1.5-30b\Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`
  (14.61 GiB) + drafter `MTP\dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (1.75 GiB).
- Server: `gufo serve --host 127.0.0.1 --port 8901 --sessions 1 llm --context 32768
  --think on --speculative dflash2 --dflash-model <draft> --draft-tokens 15`.
- Rig: `%TEMP%\opencode\muse_ab.py` (3-round A/B), `muse_depth.py`, `muse_greedy_fix.py`
  (4-probe greedy SHA gate). One engine at a time; nothing else on the GPU.

## Session 2026-12-31: cache-immune decode re-baseline (C2 anchor follow-up)

Conditions: `build/release/gufo.exe` built 2026-12-31 14:03 from HEAD
`884579f87` — Muse engine code = the 12-28 mproj2 lineage plus dflash2
correctness fixes `5dc8ee9a2`/`243df1080` (C2 FQ4 dispatch reverted, no code
change); includes the user's uncommitted serve WIP. Rig:
`%TEMP%\opencode\muse_rebaseline.py` (C2 anchor method, reusing the
`c2_serve_ab.py` serve pattern). Server A: plain — `--sessions 1 llm --context
32768`, no speculative (port 8903). Server B: documented bench config —
`--think on --speculative dflash2 --dflash-model <INT4-Q4_K drafter>
--draft-tokens 15`. ONE engine process at a time (tasklist-verified before
each start and after each stop).

Method: per rep, two calls with fresh unique nonces (both must miss the
continuation cache): decode rate = `(ct−1)/(w₂−w₁)` with the 2nd call
generating the cell's token count, so the cold prefill cancels. Cache-miss
verified two ways per sample: `usage.cached_tokens=0` in every response, and
the server log parsed at shutdown — plain: 9 misses / 2 hits (the 2 hits are
the deliberate house-demo 2nd calls, `cached_tokens=4018`); drafter: 33
misses / 0 hits. Prompts: muse_ab prose builder (seed 1000+r for the 3.2K cell,
nonce-prefixed) and the C2 fox filler (400 reps → pt≈4.0K; the C2 notes'
"4.4K" label is this same prompt). 3 reps/cell, 2 for chat cells.

| cell | cache-immune rates (t/s) | median [range] | server acc% | documented |
|---|---|---|---|---|
| plain 256 @ 4.0K fox | 10.52 / 10.17 / 10.22 | **10.22** [10.17, 10.52] | n/a | C2 anchor 10.23–10.27 ✓ |
| house same-nonce 256 @ 4.0K | −3.55 / −3.54 (collapse) | — | — | hit call: cached=4018, 2.7 s vs cold 10.0 s; house arm 18.2 (C2) |
| drafter 256 @ 3.2K prose | 18.21 / 18.32 / 28.21 | **18.32** [18.21, 28.21] | 15.3 / 15.1 / 24.9 | 24.0 (mproj2), 20.9 (12-21) |
| drafter 256 @ 4.0K fox | 20.85 / 19.31 / 21.61 | **20.85** [19.31, 21.61] | 15.4 / 18.4 / 20.0 | — |
| drafter 512 @ 1.05K prose | 73.63 / 26.76 / 35.72 | **35.72** [26.76, 73.63] | 68.6 / 23.9 / 35.9 | 32.3 (gen512 @1K) |
| drafter 128 @ 8.0K prose | 22.37 / 22.50 / 18.90 | **22.37** [18.90, 22.50] | 17.6 / 19.3 / 16.8 | 17.5 (12-21, pre-EXP-3/4) |
| drafter effort-low 512 (chat, ct=456) | 51.38 / 51.28 | **51.33** [51.28, 51.38] | 42.9 / 42.9 | 45.5 |
| drafter effort-xhigh 512 (chat, ct=512) | 51.28 / 34.08 | **42.68** [34.08, 51.28] | 44.7 / 30.7 | 38.4 |

Findings:

1. The plain cache-immune anchor reproduces across builds/sessions: 10.22
   [10.17, 10.52] here vs C2's 10.23–10.27 (8 samples, `c2_ab_results.json`)
   on the same fox(400) prompt — the ~10.2 t/s anchor stands.
2. The house same-nonce differential is the artifact: the 256-call hits the
   cache the 1-call populated (cached=4018) and finishes (2.7 s) before the
   cold 1-call's prefill (10.0 s), so `(ct−1)/(w₂−w₁)` is meaningless (−3.5
   t/s); C2's house arm 18.2 vs true 10.2 was the same mechanism with a
   longer continuation. The 12-28 `muse_ab.py` decode cells are hit-state too
   (`cache=memory cached_tokens=3225` in `muse_serve_mproj2.err.log`), so
   their decode medians are not cache-immune reference values.
3. With the drafter, decode rate tracks draft acceptance: same-prompt-family
   reps spanned 15–25% acceptance → 18–28 t/s (3.2K) and 24–69% → 27–74 t/s
   (1K). The documented medians (24.0 / 45.5 / 38.4 / 32.3) sit inside
   today's cache-immune ranges — the old-vs-new gap (e.g. 24.0 vs 18.3 median)
   is acceptance + machine state, not a demonstrated cache inflation. The 8K
   cell is above the 12-21 record (17.5) as expected from the EXP-3/EXP-4
   decode kernels (+18% since): 22.4 [18.9, 22.5].
4. Reference values going forward: the cache-immune medians above; treat
   with-drafter decode point values as session-specific (report the range).
   Decode A/B: fresh nonces + `cached=0` verified (house rule, 12-31).

## Session 2026-12-28 baseline re-validation (tag s1base, dirty-tree binary)

Conditions: `build/release/gufo.exe` built 2026-12-28 00:56 from HEAD `d1a5377f9` + user
uncommitted qwen4/qwen38 WIP (Muse engine code identical to `37a90bc47`). Server tag s1base,
port 8901, same model/drafter/flags as above. Greedy SHA gate `muse_greedy_fix.py s1gate 128`
= 4/4 match vs muse_greedy_final.json (correctness preserved). `muse_ab.py 3 s1base`
(3 rounds, log `muse_ab_s1base.log`, JSON `muse_ab_s1base.json`):

| cell | 37a90bc47 record | 12-21 s0base | **12-28 s1base (median / best)** |
|---|---|---|---|
| prefill 3.2K (pp tok/s) | 396.0 | 390.7 / 409.1 | **389.7 / 409.6** |
| decode-greedy 256 (tg) | 20.9 | 20.4 / 22.9 | **20.3 / 22.8** |
| effort-low 512 | 36.5 | 36.1 | **37.4** |
| effort-xhigh 512 | 32.0 | 31.7 | **31.4** |
| prod-sampling 256 | 33.4 | 34.2 | **34.5** |

Baseline is sound and reproducible across sessions/builds (within noise). Server-log draft
acceptance: greedy-4k 20.9%, effort-low 40.9%, effort-xhigh 32.2%, prod-sampling 33.1%.
No tok/s experiments ran during the baseline re-validation itself; the session's one
experiment came after it — **T0 continuation-cache `LoadState` restore** (EXP-2 below,
commit `ef10eebff`): headline tok/s **UNCHANGED**, cached TTFT ~14× faster. See
CURRENT_STATE.md / NEXT_RUN_BACKLOG T0 (now DONE).

Decode-cell caveat (12-31): the post-T0 decode medians in this file
(dfix1/mproj1/mproj2: 22.2/23.9/24.0) were measured on cache-hit state
(`cached_tokens=3225`); s1base (20.3) predates the T0 fix, when a hit replayed
at ≈ cold-prefill cost, so its differential was ≈ cache-immune. Cache-immune
reference values: the 2026-12-31 session above.

## Session baseline (2026-12-21, build HEAD 53d491a76, Muse code == 37a90bc47)

`muse_ab.py 3 s0base` (3 rounds, log `muse_ab_s0base.log`). Greedy SHA gate
`muse_greedy_fix.py s0base` matches `muse_greedy_final.json` 4/4 (correctness
preserved). Reproduces the published baseline within run-to-run noise.

| cell | 37a90bc47 record | this session (median / best) | Δ vs record |
|---|---|---|---|
| prefill 3.2K (pp tok/s) | 396.0 | 390.7 / 409.1 | −1.3% (noise) |
| decode-greedy 256 (tg) | 20.9 | 20.4 / 22.9 | −2.4% (noise) |
| effort-low 512 | 36.5 | 36.1 | −1.1% (noise) |
| effort-xhigh 512 | 32.0 | 31.7 | −0.9% (noise) |
| prod-sampling 256 | 33.4 | 34.2 | +2.4% (noise) |

Baseline is sound. Any experiment must beat these medians beyond noise (≥~3%
on decode/prefill, interleaved A/B when drift is suspected).

## Experiment measurements (newest first)

### EXP-4 multi-matrix small-M projection launch + drafter/prefill profile — SUCCESS (kept), 2026-12-28

Binary: `build/release/gufo.exe` rebuilt 2026-12-28 from HEAD `2c2562a55` (EXP-3) +
EXP-4 edits: `MultiMatRows` / `kMultiMat` in `WKQuantA8BlockedWmmaGEMMKernel`,
`LaunchBatchedQuantGEMMPreQuantizedMulti` (merges up to 4 Q4_K matrices with batch≤16
and m<3k into one `<128,16,4,8,1>` grid), used by Muse verify q/k/v/gate (one launch,
68 CTAs instead of 4) and DFlash drafter q/k/v (one launch per layer).

1. Always-full-width retest — REJECTED (reverted). `text_runner.cpp` `want =
   MaxDrafts()`, tag `full1`, greedy SHA 4/4, `muse_ab.py 3 full1`: decode-greedy
   22.1 (best 25.1), effort-low 42.0, effort-xhigh 34.7, prod 38.9 vs EXP-3 dfix1
   22.2 / 41.8 / 35.3 — flat. Server log: prose acceptance at 15 drafts 19.9 / 16.5
   / 17.4% (vs ~21% at 4 drafts).
2. Multi-matrix projection merge — KEPT. Greedy SHA 4/4 (`mproj1`, `mproj2`).
   `muse_ab.py 3 mproj1` (runtime merge only): decode-greedy 23.9 (best 27.3),
   effort-low 45.4, effort-xhigh 38.3, prod 46.9.
   `muse_ab.py 3 mproj2` (+ drafter merge): 24.0 (best 26.8), 45.5, 38.4, prod 42.8
   (prefill cell print ~15.9k tok/s is the T0 cache-hit artifact; cold prefill was
   not re-run in this process — unchanged ~400–412 in the EXP-3 log).

| cell | s1base med | EXP-3 dfix1 | EXP-4 mproj1 | EXP-4 mproj2 | vs s1base |
|---|---|---|---|---|---|
| decode-greedy 256 | 20.3 | 22.2 | 23.9 | **24.0** | +18.2% |
| effort-low 512 | 37.4 | 41.8 | 45.4 | **45.5** | +21.7% |
| effort-xhigh 512 | 31.4 | 35.3 | 38.3 | **38.4** | +22.3% |
| prod-sampling 256 | 34.5 | 46.9 | 46.9 | 42.8 | acceptance variance |
| cold prefill 3.2K | 389.7 | ~400–412 | — | — | unchanged |

   EXP-3 → EXP-4 gain +8.2% / +8.8% / +8.8% ≈ 11 ms of the ~147 ms round; verify GEMM
   ≈121 → ≈110 ms ≈135 GB/s effective at rows=16. Drafter merge adds ~1 ms (within
   noise). Inferred post-EXP-4 round: draft ~19–21 + verify ~119 + accept ~0.5.
3. Drafter profile (measurement only, temporary `GUFO_DPROF` hipEvent instrumentation
   in `DFlash::Draft`, reverted; log `%TEMP%\opencode\muse_serve_dprof2.err.log`, 47
   rounds b=5 + 84 b=16; SHA 4/4 while instrumented). Medians (ms, per-section sums
   over the 5 drafter layers):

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

   Drafter weight GEMMs ≈2.04 GB at 128–137 GB/s (same WMMA ceiling); head is re-run
   every draft round (24%); attention/selector scale with width (+3.2 ms at b=16).
   Prefill not instrumented: 3225 tokens = 4 chunk-1024 forwards ≈171 TFLOP GEMM in
   ~8.3 s ≈21 TFLOPS, weight-read floor ~0.25 s → GEMM-compute-bound on the same WMMA
   kernel (T4 lever), no separate leak found. Verdict: SUCCESS — (2)+(3) kept.

### EXP-3 decode-GEMM re-profile + batch 9–16 tile dispatch — SUCCESS (kept), 2026-12-28

Binary: `build/release/gufo.exe` rebuilt 2026-12-28 from HEAD `ef10eebff` + the one-line
dispatch edit in `src/models/qwen/hip/kernels/prefill_quant_gemm.hip` (`LaunchKQuantWmmaGEMMTyped`:
`if (batch <= 8)` → `if (batch <= 16)`, so batches 9–16 with m<3k take the 16-token tile
instead of BN=32 with an empty tile half).

Profile (measurement-only, temporary `GUFO_PROF`/`GUFO_ROUND` hipEvent instrumentation in
`Runtime::Forward` + `DecodeStep`, reverted before the fix; log
`%TEMP%\opencode\muse_serve_rprof2.err.log`, 733 verify rounds; greedy SHA 4/4 while
instrumented). Medians (ms, sum of window medians; per-bucket GB/s in parentheses):
bucket weights (GB) = proj 1.695 (q,k,v,gate), aout 0.797, ffn_gu 7.775, ffn_down 3.888,
head 0.756 → 14.911 total.

| rows (rounds) | verify GPU | GEMM | eff GB/s | proj | aout | ffn_gu | ffn_down | head | non-GEMM |
|---|---|---|---|---|---|---|---|---|---|
| 16 full width (544) | 152.4 | 143.0 | 104.3 | 38.25 (44) | 7.62 (105) | 57.76 (135) | 33.85 (115) | 5.54 (137) | 9.4 |
| 5 prose shrunk (144) | 127.7 | 118.9 | 125.4 | 25.31 (67) | 5.58 (143) | 56.22 (138) | 26.45 (147) | 5.36 (141) | 8.8 |
| 1 plain GEMV (11) | 89.1 | 79.8 | 186.8 | 10.95 (155) | 5.81 (137) | 38.68 (201) | 20.82 (187) | 3.55 (213) | 9.3 |

Round (rows=16): draft 21.4 + verify 152.4 + accept 0.5 ≈ 175 ms. Non-GEMM at rows=16:
softcap 1.22, attn 1.19, kv 1.95, addn 2.49, norm+quant 0.62, swiglu 0.70, rope 0.33,
embed+d2h 0.34. Measurement notes: the event recorded right after the head `KRmsNorm32` is
timestamped after the head GEMM, so `head` above is reported as `hnorm+head` (hpre→h1);
the profiler's own 624 `hipEventElapsedTime` queries + logging added ~40 ms host/round
(profiled muse_ab tok/s deflated 18–22% — not comparable to baselines).

A/B gates (clean build, same server flags):

- Greedy SHA `muse_greedy_fix.py dfix1 128` = **4/4 match** vs `muse_greedy_final.json`.
- `muse_ab.py 3 dfix1` vs `s1base`:

| cell | s1base med | dfix1 med | Δ |
|---|---|---|---|
| prefill 3.2K | 389.7 | **~400 (cold, log)** | unchanged |
| decode-greedy 256 | 20.3 | **22.2** (best 24.2) | +9.4% |
| effort-low 512 | 37.4 | **41.8** | +11.8% |
| effort-xhigh 512 | 31.4 | **35.3** | +12.4% |
| prod-sampling 256 | 34.5 | **46.9** (best 50.3) | +36% (acceptance-confounded) |

`dfix1`'s muse_ab `prefill` cell printed 16993 tok/s — a cache-hit artifact since the T0
fix: the greedy gate primed the same prompts in the same server process, so the cell hit
`prefill_tokens=0 cache_restore_ms≈30` instead of prefilling. Cold prefills in the same
server log (the three greedy-gate prompts): 411.6 / 399.6 / 398.9 tok/s. `prod-sampling`
varies with sampling acceptance (s1base 33.1% → dfix1 39.3/45.0/47.3%), discount it.
Verdict: SUCCESS — kept. Post-fix full-width GEMM ≈121 ms (~124 GB/s); remaining gap to
the rows=1 GEMV kernel (187–213 GB/s) and hw ceiling (~240) is the WMMA kernel itself.

### EXP-2 (T0) continuation-cache `LoadState` restore — SUCCESS (kept), 2026-12-28

Commit `ef10eebff` (pushed). `RestoreOrFork` now restores the KV blob unconditionally via
`LoadState`+`LoadRing`+`RestoreLogits` (+`set_position`) instead of replaying every snapshot
token through the trunk. Rig: `%TEMP%\opencode\muse_multiturn.py` (repeated-prompt gate,
`muse_multiturn_t0fix.json`) + `muse_greedy_fix.py` (cold SHA gate). Headline tok/s is
**unchanged** — this is a TTFT fix and muse_ab tps excludes TTFT.

| metric | before (re-prefill replay) | after (`LoadState` restore) |
|---|---|---|
| `cache_restore_ms` | ~2.47 ms/token (8.1 s @ 3.2K) | **18.7 / 26.7 ms** = 0.11–0.15 ms/token |
| `prefill_tokens` | full snapshot | **0** (re-prefill eliminated) |
| TTFT | cold 397 ms | cached **28 / 39 ms** ≈ **14× faster** |
| restored output | — | **byte-identical** (IDENTITY OK) |
| draft acceptance | 14.6% / 21.3% | 15.4% / 21.3% (preserved) |
| cold greedy SHA gate | 4/4 | **4/4** (no regression) |

Verdict: SUCCESS — kept. Gate 3 (`muse_ab.py` A/B) not run: the fix does not touch decode
and acceptance held, so the stale-taps risk did not materialize. See OPTIMIZATION_LOG.md.

### EXP-1 always-full draft width — FAILURE (reverted), 2026-12-21

muse_ab.py 3 rounds, identical conditions (server s0full, always MaxDrafts=15):

| cell | s0base adaptive med/best | s0full always-15 med/best |
|---|---|---|
| prefill 3.2K | 390.7 / 409.1 | 388.7 / 394.5 |
| decode-greedy 256 | 20.4 / 22.9 | 19.6 / 21.9 |
| effort-low 512 | 36.1 | 35.5 |
| effort-xhigh 512 | 31.7 | 30.6 |
| prod-sampling 256 | 34.2 | 38.8 |

Verdict: full-width regresses decode-greedy (prose, low acceptance) −3.9%; the
adaptive shrink-to-quarter policy is still correct. effort-xhigh gap is noise
(adaptive already runs full width at high acceptance). Reverted; known-good
binary rebuilt. See OPTIMIZATION_LOG.md EXP-1.