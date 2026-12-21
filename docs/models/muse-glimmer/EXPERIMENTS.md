# Muse Glimmer 1.5 — optimization experiment log

Mission: 10-hour autonomous inference-engine optimization (started 2026-12-20 22:17 local).
Objectives: prefill throughput/latency, TTFT, decode throughput, ITL — without quality,
stability or memory regressions. Every experiment below follows: hypothesis → smallest
change → correctness → A/B under identical conditions → KEPT/REVERTED decision.

## Hardware and software

- AMD Ryzen AI Max+ 395 / Radeon 8060S (gfx1151), 128 GB unified memory
  (Windows sees ~31.6 GB system side + ~96 GB GPU carve).
- gufo-win Windows/ROCm build (`build/release`, TheRock clang++ toolchain, HIP gfx1151),
  RelWithDebInfo production flags. One engine process at a time.
- Model: `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (14.61 GB) + drafter
  `MTP/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (1.75 GB) — the measured-faster
  official INT4 pair (PERF-RESEARCH.md §1.1 A/B). UD-Q4_K_XL + Q8_0 drafter is the
  quality-oriented alternative (99.90% vs 96.59% QAT-exact) and is NOT the bench config.
- Serve config (fixed for all runs): `gufo serve --sessions 1 llm --model <trunk>
  --context 32768 --think on --speculative dflash2 --dflash-model <draft>
  --draft-tokens 15 --port 8901` (sampling defaults temp 1.0/top_p 0.95/top_k 20;
  bench cells override temperature per cell).

## Benchmark methodology

- Rig: `%TEMP%\opencode\muse_ab.py` (mirrors muse_bench.py). Per round:
  - prefill: ~16K-char varied-prose prompt (~3.2K tokens), `max_tokens=1`;
    rate = prompt_tokens / wall → also the TTFT cell.
  - decode-greedy: same prompt, 256 tokens temp 0; rate = (ct-1)/(wall256-wall1).
  - effort-low / effort-xhigh: chat reasoning cells, 512 tokens temp 0.
  - prod-sampling: chat, 256 tokens, temp 1.0/top_p 0.95/top_k 64.
- 3 rounds per A/B, medians reported; greedy SHA-256 probes (4 prompts, 128 tok,
  temp 0) gate correctness for every kernel change.
- Baseline commit: `7c136b250` (Stage 2 checkpoint: DFlash-2 drafter + adaptive
  width + MH prefill attention + FQ4 closure + INT4 pairing).

## Baseline (commit 7c136b250, 2026-12-20)

Prior-session medians (PERF-RESEARCH.md §1.1, same rig, INT4 pair):

| cell | median t/s |
|---|---:|
| prefill (3.2K tok) | 305.2 |
| decode-greedy (prose 256) | 13.9 |
| effort-low (512) | 27.3 |
| effort-xhigh (512) | 23.3 |
| prod-sampling (256) | 27.1 |

Fresh mission baseline run (2026-12-20 22:50, tag `m0-base`, 3 rounds, exclusive):

| cell | median t/s | best |
|---|---:|---:|
| prefill (3.2K tok) | 298.0 | 313.0 |
| decode-greedy (prose 256) | 14.5 | 16.3 |
| effort-low (512) | 27.4 | 27.5 |
| effort-xhigh (512) | 23.4 | 23.4 |
| prod-sampling (256) | 25.2 | 26.6 |

Depth sweep (`muse_depth.py`, 2 rounds, same build):

| prompt | tokens | TTFT s | prefill tok/s |
|---|---:|---:|---:|
| 0.2K | 229 | 0.754 | 304.1 |
| 1K | 1026 | 2.909 | 354.1 |
| 3.2K | 3228 | 10.79 | 299.1 |
| 8K | 8042 | 30.01 | 268.0 |
| 16K | 16058 | 69.01 | 232.7 |

gen128 (1K prompt): 15.2 t/s; gen512: 13.9 t/s.
Raw: `%TEMP%\opencode\muse_ab_m0-base.json`, `muse_depth_m0-base.json`.
Note: the first two baseline attempts were invalidated — a stale background
A/B client overlapped the foreground run on the single-session server
(negative/absurd rates in one round). Re-run exclusive; never run two bench
clients against this server.

## Experiment log

| ID | time | change | hypothesis | result | decision |
|---|---|---|---|---|---|
| E2 | 2026-12-20 23:05 | Port libosmos GQA-16 WMMA flash-attention (`attn_core_mg16.h` + `attn_g16_common.h` + `x16side.h` into `fq4/kernels/`, F32-KV row format added, `KAttnWmma` wrapper, 96 MB-capped scratch pool in Runtime::Init, KAttn dispatch n≥32) | `AttnKernelMH` scalar shuffle-walk is the long-context prefill bottleneck (354→233 tok/s 1K→16K); WMMA f16 QK/PV with split chunks should flatten the depth curve | prefill(3.2K) 298→**381.1** (+27.9%); 1K 354→384, 3.2K 299→375, 8K 268→**382** (+42%), 16K 233→**370** (+59%); TTFT@16K 69.0→43.3 s; prod-sampling 25.2→31.2 (+24%); decode/effort cells unchanged within noise; correctness: 3/4 greedy probes SHA-identical, 1 late semantic-equivalent drift (char 406/680) — same class as the accepted MH rewrite; +96 MB scratch | **KEPT** |
| E3 | 2026-12-20 23:18 | `kPrefillChunk` 512→1024 (runtime.hpp) | olishoc ubatch 1024>512; prior 2048 rejection was state admission (+122 MB ring), 1024 adds only +41 MB KV ring (+68 MB tap_feat) | prefill(3.2K) 381.1→**394.5** (+3.5%); depth 1K +3.4%, 3.2K +3.5%, 8K +4.6%, 16K +5.1%; TTFT@16K 43.3→41.2 s; decode/effort/prod flat; greedy SHAs bit-identical to E2 run (chunking is output-neutral); server admission passes | **KEPT** |
| — | 2026-12-20 23:30 | measurement: draft-off server (`muse_serve_nodraft.ps1`, no code change) | quantify the remaining drafter tax after E2/E3 | prefill 408.0 vs draft-on 394.5 → tax only **3.3%** (old build was 21%: 169 vs 212) → drafter-catchup prefill lever dead; nodraft decode-greedy 10.5, effort-low/xhigh 12.0/12.0, prod 12.1 → drafted cells are +34–160% net wins; nodraft floor = plain GEMV path (~95 ms/token, 154 GB/s effective) | measurement |
| E1 | 2026-12-21 00:20 | microbench only (no repo change): Windows-built `tile_bench` (production flags, `%TEMP%\opencode\tile_bench\`) timing 6 wave64 tile candidates for the Q4_K prefill GEMM at the four Muse shapes (batch=1024) + Q8_0 ceiling check | prefill GEMM ≈75% of chunk time at ~45% of the 55.07 TOPS i8 ceiling; a better tile config could give +10%+ | all alternatives lose or tie: best (2×2-wave `<128,128,2,2,2>`) +0.4–1.9% ≈ noise; BN=256 −4…+1.8%, BM=256 −24…−30%, BK=4 −2.5%, 2×2+BN256 −38…−42%; production `<128,128,2,4,1,w64>` is best-in-class; **all variants bit-identical to the wave32 control** (tile config is numerically neutral for Q4_K). Q8_0 same-kernel ceiling only +12–20% → load-time Q4_K→Q8_0 pre-dequant worth ≈+9–15% e2e for +13 GB, requant error and 2× weight bandwidth → deferred as future opportunity. Side finding: Q8_0 update order is NOT pinned across wave sizes (wave32↔wave64 differ in millions of elements; production stays self-consistent via its own reference) | **REJECTED (no change)** |
| E4a | 2026-12-21 00:50 | serve-flag A/B: Q8_0 DFlash drafter (2.96 GB) instead of INT4 (1.88 GB), trunk unchanged, 2 rounds | higher-precision drafter → higher acceptance → faster decode | medians vs INT4 pair: decode-greedy 13.1 vs 14.1, **effort-xhigh 20.4 vs 23.3 (−12%)**, prod-sampling 28.3 vs 31.5 (−10%), effort-low 27.7 vs 27.9 flat, prefill 400.9 vs 394.5 (noise); the bigger drafter's slower draft steps dominate on reasoning cells — confirms the community INT4-pair conclusion | **REVERTED (flag only)** |
| E5 | 2026-12-21 01:30 | Enable the continuation cache for Muse: runner capabilities snapshot/fork/prefix_reuse=true; State token-history; `StateSnapshot` (KV blob + drafter rings + frontier logits + chat state); `Runtime::SaveState/LoadState/StatePayloadBytes/RestoreLogits` (valid-region copies, ring wrap split into ≤2 contiguous blocks); `DFlash::SaveRing/LoadRing` (raw 21 MB rings); `RestoreOrFork` = exact-restore fast path else deterministic replay | every Muse request logged `cache=miss (no_checkpoint)`; multi-turn should reuse the committed prefix (community: turn-2 1.9 s vs 55.6 s fresh) | multi-turn: turn-2 live hit prefills 26/249 tokens (−89%); snapshot restore == fresh full-prompt prefill **bit-identical** (sha verified); greedy probes bit-identical; interleaved A/B vs E3 same-machine: prefill 397.7 vs 400.0, decode 13.8 vs 13.9, low 27.7 vs 27.6, xhigh 20.0 vs 19.9, prod 29.0 vs 32.4 (sampling noise; E5 3-round best 35.8) — no regression; depth sweep flat (16K TTFT 41.5 vs 41.2 s — 615 MB capture overhead negligible); one bug found+fixed (hipMemcpy2DAsync pitch misuse — ring rows are contiguous, now 1-D block copies); host-RAM snapshots budget-managed (~1.2 GB RSS observed, 16.5 GB budget) | **KEPT** |
| E6 | 2026-12-21 02:10 | Dispatch: K-quant WMMA GEMM at batch 9-32 && m≥1024 → 32-token tile `<128,32,4,4,2>` (was the 64-token mid tile); found via temporary decode-round profiling (verify = 193 ms/round = 88% of round time) + Windows tile_bench sweep at batch 8-32 | the mid tile wastes lanes at verify batch 17; the 32-token tile streams the same weight bytes with fewer idle lanes | verify 193→158 ms/round (−17%), draft 27→22 ms/round; decode-greedy 14.1→**16.8** (+19%), effort-low 27.7→**35.5** (+28%), xhigh 19.9→**25.2** (+27%), prod 29.9→**37.4** (+25%, best 45.5), gen512 22.7→**28.7** (+26%); prefill/TTFT unchanged (wave64 path untouched); greedy SHAs bit-identical; multi-turn SHAs unchanged; every tile variant bit-identical to the wave32 control (tile choice is numerically neutral). Shared kernel: qwen4-35b-a3b verify shapes (batch≤17) benefit identically (bit-exact). Bench-bug found en route: a hardcoded grid.x=1 in the sweep tool silently invalidated batch>32 numbers — the change is scoped to batch≤32 where grid.x=1 is correct | **KEPT** |
| E7 | 2026-12-21 03:10 | Extend the WMMA attention dispatch from n≥32 (prefill only) down to n≥2 (verify sizes too): `KAttn` in `muse_glimmer/kernels.hip` now routes the 16-heads/KV-head tile path for verify batches 2-17; single-token decode (n==1) stays scalar | E6 cut the verify GEMM cost but the verify attention is still the scalar shuffle-walk kernel; at 17 rows × 32 heads the WMMA path's tensor-core scores should beat it; the kernel is the same one validated bit-identical at prefill sizes | decode-greedy 16.8→**20.2** (+20%), xhigh 25.2→**30.7** (+22%), prod 37.4→38.1 (flat, noise), low 35.5→35.1 (flat); long-ctx decode p8k 12.6→15.5 (+23%); prefill/TTFT unchanged (n≥32 path untouched); multi-turn identity OK; greedy probes: 3/4 bit-identical, prose-1 late drift at char 512/666 ("passage consists of many short observational sentences" → "repeated anecdotes about craftspeople") — the known E2-class f16-vs-f32 rounding drift appearing at a new site, semantically equivalent, same accepted class as E2's char-406 drift | **KEPT (with known drift-class caveat)** |

| E8 | 2026-12-21 04:00 | `kPrefillChunk` 1024→2048 (one-line, runtime.hpp) | fewer weight-streaming passes for multi-chunk prompts (3.2K prompt: 4→2 chunk passes); E3 showed 512→1024 was +3.5%, so 1024→2048 might add ~+2% | load-time rejection, no bench run: the request-state admission gate fails — "1 sessions x 1402291460 B/session need 1402291460 B but only 1201301504 B is free after weights" (per-session state grows with the chunk-sized host buffers; host_available was 24.2 GB, capacity-after-weights 1.20 GB). This reproduces the E3 note that 2048 was rejected on state admission. Not worth forcing: the gate protects host RAM, the bench config (ctx 32768) is fixed, and the expected prefill gain (~2%) is marginal | **REVERTED (no change)** |

| E9 | 2026-12-21 03:20 | SMALL-tile warp layout `<128,32,4,4,2>` → `<128,32,4,8,1>` in both BN=32 branches of the K-quant dispatch (batch≤8 && m≥3k, and batch 9-32); found by sweeping the SMALL family (WM/WN swap, BK=2, BM=64) at the verify shape with tile_bench | the 4x2 layout holds 32x16 warp tiles; the 8x1 layout's 16x32 warp tiles stream the same weight bytes with better per-wave utilization at small batch | tile_bench at b=4/17/32 on all four Muse shapes (19968x6656, 6656x19968, 4096x6656, 202048x6656): 8x1 wins everywhere, −3.8…−8% vs 4x2, all bit-identical (mismatches=0); e2e: decode-greedy 20.0→**20.7** (best 22.2→23.5), effort-low 35.0→**36.5** (+4.3%), xhigh 30.7→**32.0** (+4.2%), gen128 19.2→20.0, gen512 31.3→**32.5**, long-ctx p8k 15.9/p16k 16.3; prefill flat (path untouched at these sizes); greedy SHAs bit-identical; multi-turn identity OK; qwen4 smoke bit-identical (same TokenTrace sha). Shared kernel: qwen4 benefits identically (bit-exact) | **KEPT** |

| E10 | 2026-12-21 04:15 | Dispatch: K-quant GEMM batches 129-192 route to the 64-token mid tile instead of wave64 (one condition); found by benching the prompt-tail batch range (96/128/162/256) — a 3.2K prompt's last chunk is 162 rows | wave64 pads 162→256 columns across two x-blocks (up to 50% idle lanes); mid pads →192 across three | tile_bench b=162: mid −12…−16% on both representative shapes (19968x6656 2.38 vs 2.85 ms, 202048x6656 25.7 vs 29.0 ms), bit-identical (mismatches=0); b=96/128/256 wave64 wins (window is exactly (128,192]); e2e: prefill 3.2K 391.5→396.0 A/B (+1.1%) and 381.0→385.4 depth (+1.2%) — smaller than the kernel-level delta because the tail chunk is not GEMM-only; decode/effort cells flat (temp-0), prod-sampling within noise; greedy SHAs bit-identical; multi-turn identity OK | **KEPT** |

Machine-state note (2026-12-21): effort-xhigh reads 23.3-23.4 in the 2026-12-20 23:20 session but 19.9-20.0 in the 2026-12-21 01:00 session **on the identical binary** (interleaved E3-vs-E5 runs both give 19.9/20.0; direct fresh-vs-restore tests identical on both binaries, same sha + draft acceptance 397/1453). The cross-session xhigh drop is environmental (clock/thermal state after hours of benchmarking), not a regression — cross-time comparisons after long sessions are unreliable; interleave A/B runs when in doubt. Also: the harness reaps detached server process trees when the launching foreground command exits non-zero — always end server-launching commands successfully.

Cumulative performance table (medians, INT4 pair, serve config above):

| cell | baseline m0-base | after E2 | after E3 | after E5 | after E6 | after E10 (final) | Δ vs base |
|---|---:|---:|---:|---:|---:|---:|---:|
| prefill 3.2K tok/s | 298.0 | 381.1 | 394.5 | 390.0 | 393.5 | 396.0¶ | +32.9% |
| prefill 8K tok/s | 268.0 | 381.6 | 399.1 | 394.5 | 394.8 | 394.5 | +47.2% |
| prefill 16K tok/s | 232.7 | 370.5 | 389.5 | 387.2 | 386.2 | 386.6¶ | +66.1% |
| TTFT 16K s | 69.01 | 43.34 | 41.23 | 41.48 | 41.58 | 41.53 | −39.8% |
| decode-greedy t/s | 14.5 | 14.1 | 14.1 | 14.1 | 16.8 | 20.9 (best 22.9) | +44.1% |
| effort-low t/s | 27.4 | 28.0 | 27.9 | 27.7 | 35.5 | 36.5 | +33.2% |
| effort-xhigh t/s | 23.4 | 23.2 | 23.3 | 19.9 | 25.2 | 32.0 | +36.8%† |
| prod-sampling t/s | 25.2 | 31.2 | 31.5 | 29.9 | 37.4 | 33.4 (range 31.4-46.1 across runs) | +32.5%‡ |
| gen512 t/s (1K prompt) | 13.9§ | — | 22.8 | 22.7 | 28.7 | 32.3 | +16% vs E7 (§baseline noisy) |
| long-ctx decode p8k t/s | — | — | — | — | 12.6 | 17.5 | +39% (E7+E9+E10) |
| multi-turn turn-2 prefill | full prompt | full prompt | full prompt | 26/249 tok (−89%) | unchanged | unchanged (identity OK) | new (E5) |
| peak device mem | baseline | +96 MB (attn scratch cap) | +~110 MB (ring+tap) | +0 (snapshots are host RAM, budget-managed) | unchanged | unchanged | — |

¶ Prefill-path changes after E6 are tail-window only (E10: +1% at 3.2K);
the remaining deltas vs E6 are 2-round noise.

† See the machine-state note above: the E5-binary xhigh number is not comparable to the
2026-12-20 baseline session; interleaved same-machine runs show E3 and E5 identical.
E6's xhigh gain is corroborated by every other decode cell (+19…+28%) and by the direct
round-time measurement (verify 193→158 ms), so it is not a machine-state artifact.

## Final state (2026-12-21 04:25)

Commit stack on `main` (all path-hook clean, none pushed):

- `7c136b250` Stage 2 checkpoint (prior-session WIP: DFlash-2 drafter, adaptive width, MH attention, FQ4 closure, INT4 pairing)
- `1e40e7c61` E2 — WMMA GQA-16 prefill attention port (+28% prefill 3.2K, +59% @16K)
- `817fc8e1f` E3 — prefill chunk 512→1024 (+3.5% prefill, output-neutral)
- `a3f1638ed` docs — E1 tile microbench + draft-off measurement rows
- `a7c2dd15a` E5 — continuation cache (snapshot/restore, multi-turn turn-2 prefill −89%)
- `e78ef6c61` E6 — 32-token WMMA tile at batch 9-32 (+19-28% decode)
- `de6c5bab3` launcher — Muse family pairing (DFlash2 @15, feature gating)
- `221dbf95a` docs — BENCHMARKS + QUALITY records
- `e2c669a45` E7 — WMMA attention dispatch to verify sizes n≥2 (+20-22% decode)
- `2b64ac4b4` docs — E8 rejection row (chunk 2048 vs state-admission gate)
- `3d9638e8e` docs — mission report
- `e9da6a763` E9 — 8x1 warp layout small-batch K-quant tiles (+4% decode)
- `8c3c87f89` docs — E9 records
- `37a90bc47` E10 — 129-192-row tails to the mid tile (+1% prefill 3.2K)

Final-binary validation (all on `37a90bc47`, exclusive runs):
greedy gate 4/4 SHA-stable across four separate builds/runs (3 bit-identical
to the pre-mission baseline + prose-1 late drift at char 512/666 — the known
E2-class f16-vs-f32 rounding drift, semantically equivalent); A/B 3 rounds
and depth sweep 2 rounds as tabled above; multi-turn identity (restore ==
fresh, bit-identical, IDENTITY: OK); long-context decode p8k 17.5 / p16k
15.6 t/s; quality samples coherent at low effort, xhigh repetition
pre-existing (reasoning probe SHA identical); qwen4-35b-a3b smoke
bit-identical (same TokenTrace SHA as the pre-E9 build).

Not staged (deliberately): the user's dirty files (docs/models/qwen4-35b-a3b/*,
fetch-qwen4-35b.ps1, gufo-desk/*, tools/serving/ttft-probe/probe-turn.ps1) and
untracked gufo-desk assets — untouched all mission.