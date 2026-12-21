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

Cumulative performance table (medians, INT4 pair, serve config above):

| cell | baseline m0-base | after E2 | after E3 | Δ vs base |
|---|---:|---:|---:|---:|
| prefill 3.2K tok/s | 298.0 | 381.1 | 394.5 | +32.4% |
| prefill 8K tok/s | 268.0 | 381.6 | 399.1 | +48.9% |
| prefill 16K tok/s | 232.7 | 370.5 | 389.5 | +67.4% |
| TTFT 16K s | 69.01 | 43.34 | 41.23 | −40.3% |
| decode-greedy t/s | 14.5 | 14.1 | 14.1 | −2.8% (noise; best 16.3→16.5) |
| effort-low t/s | 27.4 | 28.0 | 27.9 | +1.8% |
| effort-xhigh t/s | 23.4 | 23.2 | 23.3 | −0.4% |
| prod-sampling t/s | 25.2 | 31.2 | 31.5 | +25.0% |
| peak device mem | baseline | +96 MB (attn scratch cap) | +~110 MB (ring+tap) | — |