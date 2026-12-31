# Muse-Glimmer-1.5-30B benchmarks

Status: **current baseline** — retained numbers of the 2026-12-20/21 optimization
mission, measured at final commit `37a90bc47` (docs head `284dd0b78`). One machine, one
artifact pair. **The next optimization task measures against these numbers: re-run a
cell, beat it with an interleaved A/B, and log the decision in
[EXPERIMENTS.md](EXPERIMENTS.md).** Ranked improvement opportunities (tree
verification, Q4_K→Q8_0 pre-dequant, larger admission budget, GEMV n==1, stream
capture) are in [MISSION-REPORT.md](MISSION-REPORT.md) §5; community evidence in
[PERF-RESEARCH.md](PERF-RESEARCH.md).

## Environment

| Item | Value |
| --- | --- |
| Date | 2026-12-21 |
| OS | Windows 11 |
| GPU | AMD Strix Halo `gfx1151` (Ryzen AI Max+ 395 / Radeon 8060S) |
| Unified memory | 128 GB, ~96 GB dedicated carve |
| Build | Release, `build/release/gufo.exe` (TheRock clang++, HIP gfx1151) |
| Trunk | `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (14.61 GiB) |
| Drafter | `MTP/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (DFlash-2, 15 drafts) |
| Serve | `--sessions 1 --context 32768 --think on --speculative dflash2 --draft-tokens 15` |
| Profiling | No rocprofv3/nix on this host — wall-clock + temporary chrono instrumentation |

The UD-Q4_K_XL + Q8_0 drafter pair is the quality-oriented alternative (99.90% vs
96.59% QAT-exact); the INT4 pair measured faster in every cell and is the bench
config. The Q8_0 drafter alone was A/B'd and rejected (E4a: reasoning cells −10…−12%).

## Throughput (medians, exclusive runs)

HTTP rig (`muse_ab.py` 3 rounds / `muse_depth.py` 2 rounds, temperature per cell).
`pp` = prompt tokens/s, `tg` = decode tokens/s. The `Current baseline 37a90bc47` column
is the **baseline the next task must beat**; `Baseline 7c136b250` is the pre-mission
starting point, kept for reference only.

| Cell | Baseline `7c136b250` | Current baseline `37a90bc47` | Δ |
| --- | ---: | ---: | ---: |
| prefill 3.2K tok (pp) | 298.0 | 396.0 | +32.9% |
| prefill 8K tok (pp) | 268.0 | 394.5 | +47.2% |
| prefill 16K tok (pp) | 232.7 | 386.6 | +66.1% |
| TTFT 16K (s) | 69.01 | 41.53 | −39.8% |
| TTFT 3.2K (s) | 10.9 | 8.4 | −23% |
| decode-greedy 256 (tg) | 14.5 | 20.9 (best 22.9) | +44.1% |
| ITL decode-greedy (ms/tok) | 69 | 48 | −30% |
| effort-low 512 (tg) | 27.4 | 36.5 | +33.2% |
| effort-xhigh 512 (tg) | 23.4 | 32.0 | +36.8%† |
| prod-sampling 256 (tg) | 25.2 | 33.4 (31.4-46.1 across runs) | +32.5%‡ |
| gen512 @1K prompt (tg) | 13.9‡ | 32.3 | +16% vs E7 |
| long-ctx decode p8k gen128 (tg) | — | 17.5 | +39% (E7+E9+E10) |
| multi-turn turn-2 prefill | full prompt | 26/249 tok (−89%) | new (E5) |
| load time | ~24 s | ~24 s | — |

**Re-baseline 2026-12-28 (T0 restore fix + EXP-3 batch 9–16 dispatch + EXP-4
multi-matrix projection merge, kept):** `muse_ab.py 3 mproj2` medians: decode-greedy
256 **24.0** (best 26.8), effort-low 512 **45.5**, effort-xhigh 512 **38.4**,
prod-sampling 256 42.8 (sampling acceptance variance), cold prefill 3.2K ~400–412
(unchanged). vs the 12-20/21 baseline: decode-greedy +18%, effort-low +22%,
effort-xhigh +22%. 8K/16K prefill, TTFT and long-context cells were not
re-measured. Greedy SHA gate 4/4. See BENCHMARK_RESULTS.md EXP-3/EXP-4. The
decode/effort medians here are house-method values measured on cache-hit state
(the measuring 256-call logged `cached_tokens=3225`), not cache-immune
reference values — superseded by the 2026-12-31 re-baseline below.

**Re-baseline 2026-12-31 (cache-immune decode, C2 anchor method):** the house
`muse_ab.py` decode cells are not cache-immune — the measuring 256-call hits
the continuation cache an earlier call populated — and a same-nonce
differential measures the cache, not decode: the C2 anchor's house arm read
18.2 vs 10.2 t/s true on the plain build (~1.8× inflated), and re-running the
same-nonce differential on 12-31 collapses outright (the hit call returns in
2.7 s, before the cold call's 10.0 s prefill finishes → −3.5 t/s). Re-measured
cache-immune — fresh unique nonce per call, `cached_tokens=0` verified in every
response and server log, two-call differential `(ct−1)/(w₂−w₁)` — current
release build, INT4-Q4_K trunk + DFlash-2 drafter (15 drafts), 3 reps/cell
(2 chat), one engine process:

| Cell (config) | Cache-immune median (range) | Documented house value |
| --- | ---: | ---: |
| decode-greedy 256 @ 3.2K prose | **18.3** (18.2–28.2) | 24.0 (12-28) / 20.9 (12-21) |
| decode 256 @ 4.0K, plain (no drafter) | **10.2** (10.2–10.5) | C2 anchor 10.2 ✓ reproduced |
| gen512 @ 1.05K prose | **35.7** (26.8–73.6) | 32.3 |
| decode 128 @ 8.0K prose | **22.4** (18.9–22.5) | 17.5 (12-21, pre-EXP-3/4) |
| effort-low 512 (chat) | **51.3** (51.3–51.4) | 45.5 |
| effort-xhigh 512 (chat) | **42.7** (34.1–51.3) | 38.4 |

Spread is drafter-acceptance variance, not cache state: same-prompt-family reps
ran 15–25% acceptance → 18–28 t/s (3.2K) and 24–69% → 27–74 t/s (1K), and the
documented medians sit inside these ranges — so treat with-drafter decode point
values as session-specific (report the range); the plain anchor (10.2 @ ~4K,
±0.2 across sessions/builds) is the tight reproducible one. The "4.4K" label
in the C2 notes is the same fox(400) prompt, pt≈4.0K. prod-sampling not
re-measured (sampling variance, already discounted); prefill/TTFT cells
untouched. Details: BENCHMARK_RESULTS.md "Session 2026-12-31".

† Machine-state artifact: the baseline session measured 23.3-23.4 on this cell while
the identical pre-E6 binary measured 19.9 in a later session; interleaved same-machine
runs are the decision-grade comparison (E6 vs E5: 25.2 vs 19.9, +27%; E9 vs
E7 same-day: 32.0 vs 30.7, +4.2%).
‡ Sampling cell: ±20% run-to-run variance; use best-of-3 with care.

Memory: +96 MiB device (WMMA attention scratch cap) + ~110 MiB (ring/tap slack from
chunk 1024); continuation-cache snapshots are host RAM, budget-managed (~1.2 GiB RSS
observed with several 3.2K-token conversations retained; 16.5 GiB budget).

## Decode round anatomy (measured 2026-12-28, EXP-3 hipEvent profile)

Full width (16 verify rows), before the EXP-3 dispatch fix: draft 21 ms + verify
152 ms GPU + accept 0.5 ms ≈ 175 ms; verify = 417 Q4_K GEMMs 143 ms (14.911 GB →
104 GB/s) + non-GEMM 9.4 ms (softcap, attention, KV write, add-norm, norm+quant,
SwiGLU, rope). Launch gap ~0.3 ms. Shrunk prose width (5 rows): verify 128 ms
(GEMM 119 ms → 125 GB/s), round ≈147 ms. Rows=1 plain GEMV: verify 89 ms (187
GB/s). Per-matrix rate at rows=16 before EXP-3: proj 44 GB/s (k/v = 2 CTAs),
aout 105, ffn_gu 135, ffn_down 115, head 137 — the same weights stream at
187–213 GB/s through the rows=1 GEMV kernel vs ~240 GB/s hw ceiling. The earlier
"GEMM floor ~115 ms / 134 GB/s" was an estimate; EXP-3's `batch <= 16` dispatch
fix (16-token tile for batches 9–16, m<3k) removed ~22 ms of it (full-width GEMM
≈121 ms), and EXP-4's merged multi-matrix launch for verify q/k/v/gate (68 CTAs,
k/v no longer 2-CTA launches) removed ~11 ms more → verify GEMM ≈110 ms (~135 GB/s),
verify GPU ≈119 ms. Drafter (EXP-4 profile): ~19–23 ms GPU (b=5/b=16), of which
trunk lm_head re-run 5.5 ms, ffn gate+up 5.8, down 2.7, attn 1.2–3.3, selector
0.35–1.34; weight GEMMs ~2.04 GB at 128–137 GB/s (same WMMA ceiling). Prior
history: the 32-token WMMA tile (E6) cut verify from 193 ms; E7
moved verify attention onto the WMMA core (decode-greedy 16.8→20.2 t/s,
long-ctx p8k 12.6→15.5 t/s); E9's 8x1 warp layout cut the small-batch GEMMs
another 4–8% (decode-greedy →20.7, best 23.5); E10 routes 129–192-row tails to
the mid tile. Draft acceptance on reasoning cells ≈ 27–35%, prose ≈ 12–15%.

## Known measurement caveats

- Long sessions drift: effort-xhigh read 23.3 in the baseline session and 19.9 on the
  identical binary ~2 h later (clock/thermal state after hours of benchmarking). Always
  interleave A/B arms when a cell matters.
- The harness reaps detached server process trees when the launching foreground command
  exits non-zero — benchmark scripts must end successfully or the server dies mid-run.
- `gufo bench` CLI filler repeats the prompt and inflates drafted decode (drafts copy
  the repetition); the HTTP rig with varied prose is the honest measurement.
- The house `muse_ab.py` differential re-sends one prompt (1 token, then 256);
  post-T0 the 256-call hits the continuation cache the earlier call populated
  (`cached_tokens>0`). Decode A/B must use fresh unique nonces per call with
  `cached=0` verified in the response and server log (C2 anchor, 12-31): a
  same-nonce differential measures the cache, not decode.