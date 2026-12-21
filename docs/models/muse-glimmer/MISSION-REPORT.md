# Muse-Glimmer-1.5-30B optimization mission — final report

Window: 2026-12-20 22:17 → 2026-12-21 (10 h budget). Machine: Strix Halo
`gfx1151`, 128 GB unified (~96 GB dedicated carve), Windows 11, TheRock
clang++/HIP. Engine: this repo, `build/release/gufo.exe`.

Bench config (fixed for the whole mission): INT4 trunk
(`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, 14.61 GiB) + INT4 DFlash-2 drafter
(1.88 GiB, 15 draft tokens), `--sessions 1 --context 32768 --think on
--speculative dflash2 --draft-tokens 15`.

## 1. Performance: original vs final

Medians of exclusive runs (3 A/B rounds / 2 depth rounds); details and
per-experiment evidence in [EXPERIMENTS.md](EXPERIMENTS.md), retained numbers
in [BENCHMARKS.md](BENCHMARKS.md), correctness evidence in
[QUALITY.md](QUALITY.md).

| Metric | Original `7c136b250` | Final `37a90bc47` | Δ |
| --- | ---: | ---: | ---: |
| Prefill 3.2K (tok/s) | 298.0 | 396.0 | +33% |
| Prefill 8K (tok/s) | 268.0 | 394.5 | +47% |
| Prefill 16K (tok/s) | 232.7 | 386.6 | +66% |
| TTFT 16K (s) | 69.01 | 41.53 | −40% |
| TTFT 3.2K (s) | 10.9 | 8.4 | −23% |
| Decode-greedy (tok/s) | 14.5 | 20.9 (best 22.9) | +44% |
| ITL decode-greedy (ms/tok) | 69 | 48 | −30% |
| Effort-low 512 (tok/s) | 27.4 | 36.5 | +33% |
| Effort-xhigh 512 (tok/s) | 23.4 | 32.0 | +37%† |
| Prod-sampling (tok/s) | 25.2 | 33.4 (31.4-46.1 across runs) | +33%‡ |
| gen512 @1K (tok/s) | 13.9§ (noisy) | 32.3 | +16% vs E7 |
| Long-ctx decode p8k (tok/s) | 12.6 (E6 era) | 17.5 | +39% |
| Multi-turn turn-2 prefill | full prompt | 26/249 tok (−89%) | new |
| Peak device mem | baseline | +~206 MiB | +206 MiB |
| Load time | ~24 s | ~24 s | — |

† Cross-session machine-state drift affects this cell; the decision-grade
same-machine comparison is E7 vs E6 (30.7 vs 25.2, +22%).
‡ Sampling cell: ±20% run-to-run variance.
§ The original baseline's gen512 run was noisy (2-round, single sample); the
first clean number is 22.8 (E3 era), so the honest gain is vs that era.

Device memory breakdown: +96 MiB WMMA attention scratch (capped pool),
+~110 MiB ring/tap slack from prefill chunk 1024. Continuation-cache
snapshots live in host RAM, budget-managed (~1.2 GiB RSS observed with
several 3.2K-token conversations retained; 16.5 GiB budget). No device
regression; no quality regression (gate below).

## 2. Kept vs reverted

| ID | Change | Decision | Evidence |
| --- | --- | --- | --- |
| E1 | GEMM tile microbench (6 wave64 candidates + Q8_0 ceiling) | REJECTED (no change) | production tile best-in-class at all four Muse shapes; all variants bit-identical |
| E2 | libosmos GQA-16 WMMA flash-attention for prefill (n≥32) | **KEPT** `1e40e7c61` | +28% prefill 3.2K, +59% @16K, TTFT@16K −40%; depth curve flattened |
| E3 | prefill chunk 512→1024 | **KEPT** `817fc8e1f` | +3.5% prefill, output-neutral (probe SHAs identical) |
| E4a | Q8_0 drafter A/B | REVERTED (flag only) | reasoning cells −10…−12%; INT4 pair confirmed faster |
| E5 | continuation cache (KV/drafter-ring snapshot/restore) | **KEPT** `a7c2dd15a` | turn-2 prefill −89%; restore == fresh bit-identical; no A/B regression |
| E6 | 32-token WMMA tile for K-quant GEMM at batch 9-32 | **KEPT** `e78ef6c61` | verify 193→158 ms/round; decode +19…+28% |
| E7 | WMMA attention dispatch extended to verify sizes (n≥2) | **KEPT** `e2c669a45` | decode-greedy +20%, xhigh +22%, long-ctx +23…29%; one known drift-class late-token site (see QUALITY.md) |
| E8 | prefill chunk 1024→2048 | REVERTED | load-time state-admission gate (1.40 GB/session > 1.20 GB capacity); reproduces the E3-era rejection; not forced |
| E9 | small-batch K-quant tile warp layout 4x2→8x1 (`<128,32,4,8,1>`) | **KEPT** `e9da6a763` | tile_bench −3.8…−8% at b=4/17/32 on all four Muse shapes, bit-identical; e2e decode +4% (greedy 20.7, best 23.5; low +4.3%, xhigh +4.2%); qwen4 smoke bit-identical |
| E10 | 129-192-row prompt tails routed to the mid tile | **KEPT** `37a90bc47` | tile_bench b=162: −12…−16% kernel-level, bit-identical; e2e prefill 3.2K +1.1% (A/B) / +1.2% (depth); window (128,192] bounded by measured b=96/128/256 |

Tree verification (olishoc design) was investigated and deliberately
skipped: it requires fork-specific deep kernel surgery (per-row-depth RoPE,
BuildTreeTail, CompactKv) — risk not justified by the remaining budget.

## 3. Methodology

- **Rig**: HTTP serving on 127.0.0.1:8901, Python clients (`muse_ab.py`
  3-round A/B, `muse_depth.py` 2-round depth/length sweep, `muse_greedy_fix.py`
  4-probe greedy gate, `muse_multiturn.py` identity, `muse_longctx.py`
  long-context decode + quality samples). All in `%TEMP%\opencode\`.
- **Exclusivity**: one engine process at a time (weights do not fit twice in
  unified memory); one bench client at a time.
- **Quality gate**: 4 greedy probes (3 varied-prose 3.2K completions + 1
  reasoning chat), 128 tokens, temperature 0, SHA-256 of full text vs the
  pre-mission baseline. Every kept change passes (E7: 3/4 identical + 1
  late semantically-equivalent drift of the already-accepted f16-vs-f32
  class; documented in QUALITY.md).
- **Decision rule**: only measured wins are kept; failures reverted
  completely; A/B arms interleaved when machine-state drift is suspected
  (the effort-xhigh cell drifted 23.4→19.9 on an identical binary across
  sessions — cross-time comparisons are unreliable).
- **Profiling**: no rocprofv3/nix on this host; wall-clock + temporary
  chrono instrumentation around Draft()/Forward() (removed before commit).
  Decode round anatomy: draft 22 ms + verify ~120-158 ms per round; verify is
  417 Q4_K GEMMs at batch ≤17 + attention + head; GEMM floor ~115 ms
  (weights read once per verify ≈ 15.4 GB ≈ 134 GB/s effective).

## 4. Final code state

`main` @ `37a90bc47` + this report's docs commit (path-hook clean, not
pushed — mission did not request push). Commit stack:

- `7c136b250` Stage 2 checkpoint (prior-session WIP baseline)
- `1e40e7c61` E2 — WMMA GQA-16 prefill attention
- `817fc8e1f` E3 — prefill chunk 1024
- `a3f1638ed` docs — E1 microbench rows
- `a7c2dd15a` E5 — continuation cache
- `e78ef6c61` E6 — 32-token WMMA tile batch 9-32
- `de6c5bab3` launcher — Muse family pairing
- `221dbf95a` docs — BENCHMARKS + QUALITY
- `e2c669a45` E7 — WMMA attention at verify sizes
- `2b64ac4b4` docs — E8 rejection row
- `3d9638e8e` docs — this report (first revision)
- `e9da6a763` E9 — 8x1 warp layout small-batch K-quant tiles
- `8c3c87f89` docs — E9 records
- `37a90bc47` E10 — 129-192-row prompt tails to the mid tile

Validation on the final binary (`37a90bc47`): greedy gate 4/4 SHA-stable
across four separate builds/runs (3 bit-identical to baseline + 1
documented drift-class site, identical site every run); A/B 3 rounds and
depth 2 rounds as tabled; multi-turn identity OK (restore == fresh,
bit-identical); edge cases pass (1-token prompt, 400 on over-context,
request queueing, no crashes across ~140 served requests). Shared-kernel
check: qwen4-35b-a3b smoke on the E9 binary — prompt decode 72.2 tok/s,
MTP 5/11 accepted, TokenTrace SHA identical to the pre-E9 build (E10 is the
same kind of bit-exact dispatch change, validated by the gate);
`gufo bench -p 2048 -n 32` pp2048 3032 tok/s, tg32 62.8 tok/s — no
regression from the shared dispatch changes.

User-dirty files (qwen4 docs, fetch script, gufo-desk, ttft-probe) were
never staged or touched.

## 5. Future opportunities

1. **Tree verification** (olishoc): parallel draft-tree verification could
   raise accepted tokens/round; needs per-row-depth RoPE + compact-Kv kernel
   work — the largest remaining decode lever, also the riskiest.
2. **Q4_K→Q8_0 load-time pre-dequant**: +12-20% GEMM kernel ceiling measured
   in E1; est. +9-15% e2e for +13 GB resident and requant error — needs a
   quality study before considering.
3. **Chunk 2048 with a larger admission budget**: E8 showed the only blocker
   is the state-capacity gate (needs ~200 MB more headroom); a host-RAM-aware
   budget or a smaller per-session state could unlock ~+2% prefill.
4. **GEMV efficiency at n==1**: the no-drafter decode path still uses the
   block GEMV; irrelevant to the dflash2 bench config but user-visible when
   speculation is off.
5. **Launch-overhead recovery**: ~417 kernel launches per verify round;
   stream capture/graphs could recover a few ms (est. 2-3%) if shapes were
   fixed per round.
6. **qwen3.8-flash-next re-validation** on the shared kernels (its
   BENCHMARKS.md TODO already lists it).

## 6. Reproduction

```sh
# serve (from repo root, final binary)
build\release\gufo.exe serve --host 127.0.0.1 --port 8901 --sessions 1 llm `
  --model %USERPROFILE%\models\muse-glimmer-1.5-30b\Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf `
  --mtp-model %USERPROFILE%\models\muse-glimmer-1.5-30b\MTP\dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf `
  --served-model-name unsloth/Muse-Glimmer-1.5-30B --context 32768 --think on `
  --speculative dflash2 --draft-tokens 15
```

Bench clients and the greedy gate live in `%TEMP%\opencode\`
(`muse_ab.py`, `muse_depth.py`, `muse_greedy_fix.py`, `muse_greedy_diff.py`,
`muse_multiturn.py`, `muse_longctx.py`, `muse_serve.ps1`). Baseline SHAs for
the gate are recorded in `muse_greedy_run.json` next to the scripts.