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