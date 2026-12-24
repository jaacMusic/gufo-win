# DFlash2 for Qwen4-35B-A3B — progress and handoff

Date: 2026-12-23 (continuation iteration). This is the mission handoff document
for the autonomous DFlash2 effort (research → implementation → optimization →
validation). Implementation review and the original benchmark table:
[DFLASH2.md](DFLASH2.md). Shared-engine retained numbers:
[BENCHMARKS.md](BENCHMARKS.md). Decisions log: [EXPERIMENTS.md](EXPERIMENTS.md).

## Current state

**Works, verified:**

- DFlash2 speculative decoding for Qwen4-35B-A3B on the HIP engine
  (`build/gpu-test/gufo.exe`, branch `dflash2-qwen4-35b-a3b`, implementation
  commit `14afd0e05`, 28 files).
- **Correctness gate PASSED (2026-12-23):** 9/9 greedy AR-vs-DFlash2 exact
  output matches — chat, code, math, list, technical, translate,
  code-complete, ~1400-token long-context, and think-on reasoning (256 tok) —
  plus 3/3 sampled sanity runs coherent
  (`tools/models/qwen4_35b_a3b/dflash2_check.py`, exit 0). This matches the
  upstream losslessness claim (greedy == target) on this host.
- Unit tests `qwen38_flash_next.dflash2_metadata`,
  `qwen38_flash_next.dflash2_policy` and `qwen38_flash_next.dflash2_ops`
  pass; `tools/ci/check-format.py` passes (657 files).
- CLI surface: `prompt`, `bench`, `serve` accept
  `--speculative dflash2 --dflash-model PATH` with `--draft-policy
  fixed|adaptive` (default adaptive), `--draft-tokens N` (default 7, block is
  8 = anchor + 7), `--min-draft-tokens N` (adaptive floor). `bench` rejects
  concurrency > 1 for this family; use the serving benchmark for concurrency.
- **serve + DFlash2 verified (2026-12-23):** the Flash-Next `load()` used to
  reject kDFlash outright (MTP-worded error); wired through
  `QwenFlashNextTextRunner` in `src/cli/serve/inference_backend.cpp` this
  session. Server loads with `speculative=dflash2 draft_limit=7`; a greedy
  chat completion ran with live draft verification (77.4% acceptance,
  107.1 vs 63.7 tok/s AR on a 64-token request). A 512-token greedy request
  then produced byte-identical reasoning/content on the DFlash2 and AR arms
  (serve-path greedy equivalence confirmed).
- Throughput (single session, reps=1, 2026-12-23; final binary = joint-planning
  port + refreshed policy table): DFlash2 83.2 tok/s greedy at d0 (+32% vs AR),
  164.0 at d4096 (+182%); **sampled** (T=1.0/top-p 0.95/top-k 20) 85.5 at d0
  and 161.7 at d4096 — the table refresh lifted sampled d4096 from 97.8 to
  161.7 (+65%), nearly matching greedy (the stale priors had over-trimmed
  sampled widths). MTP re-run (corrected sidecar path): 90.3 @ d0, 150.9 @
  d4096 — MTP still leads greedy at d0, DFlash2 at d4096. Under serve:
  DFlash2 +70% output tok/s vs AR at sessions=1/concurrency=1 (89.4 vs 52.5)
  and +14–19% at sessions=4/concurrency=4 (104.3/100.4 vs 87.8, within the
  arm's ~4% run variance) with ITL p95 down 19% (32 ms vs 40). Full tables
  below.

**Does not work / not done:**

- ~~Q8_0 and BF16 drafter GGUFs fail to load~~ **Q8_0 resolved this
  iteration:** `Dflash2::Open` now accepts the Q8_0 matrix recipe (see
  outstanding-work item 2); the hosted Q8_0 file (431 MB) loads, passes the
  9/9 greedy gate and is the fastest drafter on this host (+16.7% tg vs
  Q4_K_M at d0). BF16 (801 MB) still does not load — no BF16 GEMV path
  exists for drafter matrices — but Q8_0 covers the download story; the
  conversion script (`convert_dflash2.py`) and fetch script referenced in
  earlier notes remain **not in this checkout**.
- Subset/constrained table proposal paths exist in `dflash2` but are dormant
  in the engine: `Target::prefix` is 0 and `rq.subset`/`rq.constrained` are
  never set.
- ~~Joint batch row planning (`ChooseDflash2BatchWidths`)~~ resolved this
  iteration: ported from upstream main (see Implementation changes); batched
  cohorts plan their verification rows jointly, identical requests stay in
  lockstep, and seeded sampled sessions keep their solo width. Performance
  re-measurement: see the concurrency section.
- Policy priors in `dflash2_policy.hpp` were the stale upstream copy until
  this iteration refreshed them to upstream's 2026-12-22/23 re-measurement
  (gfx1151, UD-Q4_K_XL target, RadixArk Q4_K_M drafter — this host class,
  target and drafter); the post-refresh spot check validated them on this
  fork (greedy neutral, sampled +15–65%). Remaining: host-specific
  fine-tuning only if a future A/B shows weak widths.
- No dedicated regression test exercises the executor wide/narrow
  feature-slot selection (validated by build + real-model runs only).

## Environment

| Item | Value |
| --- | --- |
| Date | 2026-12-23 |
| OS | Windows 11 |
| GPU | AMD Strix Halo `gfx1151` (Radeon 8060S), 1 device |
| Memory | ~113 GiB unified (WDDM-reported 4 GiB carve is a 32-bit artifact) |
| Accelerator stack | HIP only — **no NVIDIA/CUDA/PyTorch/Triton on this host**; the mission's CUDA/Triton items map to the HIP kernels under `src/models/qwen38_flash_next/kernels/rocm/` |
| Toolchain | `C:\dev\TheRock\build` (clang++/HIP, gfx1151), `C:\dev\vcpkg` (placeholders per WINDOWS-DEV.md) |
| Build | `build/gpu-test` — RelWithDebInfo, assertions, `ENGINE_ENABLE_HIP=ON`, `GUFO_ENABLE_NPU=ON`, `BUILD_TESTING=ON`, `GUFO_BUILD_TOOLS=ON`; binary rebuilt 2026-12-23 |
| Target model | `%USERPROFILE%\models\qwen4-35b-a3b\UD-Q4_K_XL\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` (24.7 GB + 11.5 GB shards) |
| DFlash2 drafter | `%USERPROFILE%\models\qwen4-35b-a3b-dflash2\Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` (240,356,608 B) — only working recipe |
| MTP sidecar | `%USERPROFILE%\models\qwen4-35b-a3b\MTP\mtp-Qwen4-35B-A3B-Q5_K.gguf` (1.69 GB) |
| Runtime | one engine process at a time; PATH needs `build\gpu-test`, HIP and vcpkg bin dirs (see WINDOWS-DEV.md) |
| Drafter metadata | `hc_mixed` features, causal, rope theta `1e7`, target layers `20,24,28,32,36`, width 2048, block 8 (anchor+7), mask id 248077 |

## Research findings

Confidence: **high** = primary source or verified locally; **medium** =
secondary source, consistent across references; **low** = single unverified
claim.

1. **Official DFlash2 draft for this target exists.**
   `RadixArk/Qwen4-35B-A3B-Dflash2` (HF): BF16 safetensors (790 MB),
   `DFlash2DraftModel`, 5 causal GQA layers, hidden 2048, 16 query / 2 KV
   heads, sliding window 2048, verification width 8 (anchor + 7 proposals),
   selector rank 256 / top-k 16, auxiliary target layers `[19,23,27,31,35]`
   (0-based), draft KV 5120 B/token (BF16), max positions 1,048,576. The
   reference target is `RadixArk/Qwen4-35B-A3B-NVFP4`. Local drafter metadata
   matches this card (layers 20/24/28/32/36 1-based == 19/23/27/31/35 0-based,
   block 8, width 2048). **Confidence: high.**
2. **Reference acceptance lengths (different hardware — directional only).**
   RadixArk card, GB300, TP1, concurrency 64, 40,960-token context, block
   verification: pooled AL 4.354 (T=1.0, top-p 0.95, top-k 20) / 4.664
   (greedy) over 2,430 calls; per-benchmark GSM8K 5.535/5.800, MATH-500
   5.017/5.385, AIME26 3.982/4.329, HumanEval 4.519/4.933, MBPP 4.521/4.817,
   MT-Bench 2.785/3.008; SPEED-Bench coding AL 3.91 (5-run range 3.88–3.94).
   Useful as an acceptance-rate sanity target, not as a throughput baseline.
   **Confidence: high** (primary card), hardware differs.
3. **Losslessness claim.** `incoai/Qwen4-35B-A3B-DFlash2` (long-context
   fine-tune of RadixArk's, Apache-2.0): block-diffusion drafter — predicts
   the whole block in one pass, keeps top candidates per position, a
   lightweight selector traces one coherent path, two-tap dynamic convs.
   Claims greedy == target exactly and sampling preserves the target
   distribution. **Our 9/9 greedy equivalence gate confirms the greedy half
   on this host** (2026-12-23). Sampling-distribution equivalence is claimed
   but not independently verified here (sampled sanity only checks
   coherence). **Confidence: high** for the claim's existence; **medium** for
   its truth on our quantized target/drafter.
4. **SGLang support exists and documents the cache constraint.**
   `--speculative-algorithm DFLASH --speculative-dflash-block-size 8
   --speculative-use-block-verification --speculative-draft-kv-cache-dtype
   bf16`; FP4 draft KV breaks draft CUDA-graph capture. Qwen4 DFlash taps
   require `radixark/sglang-day0-qwen4` @ `e5465283`. Confirms block size 8
   and bf16 draft KV — our drafter KV is BF16-consistent. **Confidence:
   high.**
5. **Ecosystem implementations (all merged Dec 2026).**
   SpecForge#1347 (draft preset, 2026-12-18), FreeToken#997 (2026-12-05),
   ik_llama.cpp#3103 (+88/−30, 2026-12-07), gufo-org/gufo#1660 (+2877/−635,
   51 files — upstream gufo Qwen4 DFlash2; our tree is the Windows port of
   this work). Qwen4-35B-A3B weights released 2026-12-03, `qwen4exp` arch
   shared with Qwen3.8-Flash-Next (incoai/splash#950) — which is why the
   engine code lives under `src/models/qwen38_flash_next/`; that shared code
   **is** the Qwen4 path (profile table in `Config::FromGguf`).
   **Confidence: high.**
6. **Drafter quantization is a real compatibility gap.** The hosted GGUFs
   (BF16, Q8_0) do not load; only a locally converted Q4_K_M works. A Q8_0
   loader path would both fix the download story and allow an
   acceptance-vs-quantization A/B (Q8_0 ≈ 1.06 B/weight vs Q4_K ≈ 0.57
   B/weight; higher draft fidelity may raise AL, at ~190 MB extra draft
   weight traffic per step). **Confidence: high** (verified by load failure).
   **Resolved this iteration:** the Q8_0 recipe loads; the A/B (outstanding
   item 2) shows Q8_0 +1–17% tg over Q4_K_M at identical greedy output —
   higher draft fidelity wins at every depth. BF16 remains unsupported.

## Implementation changes (this iteration)

- Checkpoint commit `14afd0e05` on branch `dflash2-qwen4-35b-a3b` (off
  `main` @ `9e7198773`): all previous-iteration DFlash2 work (28 files —
  sources, HIP kernels, tests, GGUF builder fixture, docs, CLI wiring,
  rope sincos divergence fix).
- Fixed: `src/cli/serve/inference_backend.cpp` — Flash-Next runner DFlash2
  wiring (backend validation, kSpeculative sessions, multi-token +
  batched-decode capabilities, draft fingerprint + `qfn-dflash2-v1` cache
  identity; MTP identity bytes unchanged). Verified by the serve smoke and
  the 512-token greedy equivalence above.
- New: `tools/models/qwen4_35b_a3b/dflash2_check.py` — greedy AR-vs-DFlash2
  equivalence gate (9 cases, exact text match, `gufo prompt` based) + 3
  sampled sanity cases; exit 0 only if all greedy pairs match. Flags:
  `--binary --model --dflash-model --draft-tokens --draft-policy --seed
  --skip-sampled`. Note: its tok/s column includes the ~10 s model load per
  run, so it is a correctness gate, not a throughput measurement.
- Extended: `tools/serving/sessions-sweep.py` — `--dflash-model PATH` (adds
  `--speculative dflash2 --dflash-model`, takes precedence over MTP) and
  `--no-mtp` (pure AR arm) for concurrency sweeps.
- Battery script: `tools/models/qwen4_35b_a3b/dflash2_battery.ps1` — 15
  single-session bench runs (greedy/sampled, d0/d4096/d16384, AR/MTP/DFlash2,
  policy and draft-depth tuning); run from the repo root, one engine at a
  time.
- Ported: `ChooseDflash2BatchWidths` joint batch width planning from upstream
  `gufo-org/gufo` main into `dflash2_policy.hpp` (+ `GroupDflash2Copies`,
  `SameDflash2Drafts`) and wired into `Session::D2ProposeBatch`
  (`engine.cpp`): the batched cycle now assigns rows one at a time to the
  session whose next draft is most likely to survive, instead of every
  session taking the width it takes alone. Fork adaptations: one shared
  drafter pass kept (the subset path is dormant here — `Target::prefix = 0`),
  seeded-sampled sessions keep their solo width (distribution-exactness
  rule), identical greedy requests draft in lockstep (copy classes), no
  grammar-constrained appends (absent in this fork). New
  `tests/models/qwen38_flash_next/dflash2_policy_test.cpp` (upstream port
  minus the grammar sections) covers costs, calibration, chain priors,
  width rules, batch widths, copy classes and the sampled stopping rule.
- Refreshed: `kDflash2Policy` cost/prior table replaced with upstream's
  2026-12-22/23 re-measurement (gfx1151, UD-Q4_K_XL target, RadixArk Q4_K_M
  drafter; 2,500 one-session + 5,400 multi-session served cycles, 20-prompt
  prior fit). Key deltas vs the stale local table: 4-session batch slope
  2.495 → 1.6 ms/row, new `step` term (2.5 ms at 8-row launch boundaries),
  draft pass 1.80 → 1.6 ms, sampled top-bin prior 0.91 → 0.995. The stale
  table overpriced batch marginal rows and under-priced sampled survival,
  which made the joint planner over-trim drafts (−7% on the batched arm
  until the refresh; see the concurrency table).

## Benchmark results

### Correctness (2026-12-23)

`dflash2_check.py` against the real target + Q4_K_M drafter: **ALL 9 GREEDY
PAIRS MATCHED** (chat-short, code, math, list, technical, translate,
code-complete, long-ctx, reasoning-think-on); 3/3 sampled sanity runs
coherent. Unit tests 3/3 pass (metadata, policy, ops). This is the gate that
makes the throughput numbers below meaningful. After the joint-planning port
the greedy-exactness claim was re-verified by the serve batch smoke (serial
greedy == batched greedy text exactly; identical concurrent requests agree),
and the full gate was re-run on the final committed binary (port + refreshed
table included): 9/9 matched again, sampled runs coherent.

### Throughput, single session (greedy, reps=1, pp/tg tok/s)

Previous-iteration table (same binary semantics, see DFLASH2.md):

| Workload | AR tg | DFlash2 tg | MTP tg |
| --- | ---: | ---: | ---: |
| 128/32 @ d0 | 64.7 | 67.7 | 88.9 |
| 128/64 @ d0 | 63.2 | 83.1 | 92.3 |
| 128/64 @ d4096 | 59.6 | 177.2 | 159.2 |
| 512/128 @ d0 | — | 88.9 | 92.3 |
| 512/128 @ d4096 | — | 196.6 | 180.8 |

This iteration's battery (2026-12-23, same binary, reps=1, 128 prompt / 64
gen; sampled = T 1.0 / top-p 0.95 / top-k 20 / seed 42; tg = decode tok/s):

| Run | Config | tg tok/s | vs AR |
| --- | --- | ---: | ---: |
| B01 | AR greedy @ d0 | 63.3 | — |
| B02 | DFlash2 greedy @ d0 | 81.8 | +29% |
| B03 | AR greedy @ d4096 | 58.2 | — |
| B04 | DFlash2 greedy @ d4096 (adaptive, 7 draft) | 163.5 | +181% |
| B05r | MTP greedy @ d0 (re-run, corrected sidecar path) | 90.3 | +43% |
| B06r | MTP greedy @ d4096 (re-run, corrected sidecar path) | 150.9 | +159% |
| B07 | AR sampled @ d0 | 62.1 | — |
| B08 | DFlash2 sampled @ d0 | 74.2 | +20% |
| B09 | AR sampled @ d4096 | 59.6 | — |
| B10 | DFlash2 sampled @ d4096 | 97.8 | +64% |
| B11 | AR greedy @ d16384 | 56.4 | — |
| B12 | DFlash2 greedy @ d16384 | 174.1 | +209% |
| B13 | DFlash2 fixed-policy @ d4096 | 160.0 | +175% |
| B14 | DFlash2 adaptive, draft-tokens=3 @ d4096 | 132.8 | +128% |
| B15 | DFlash2 adaptive, draft-tokens=5 @ d4096 | 150.0 | +158% |

Post-port spot check (final binary: joint-planning port + refreshed policy
table; seeded text identical to the battery rows, so the deltas are
code-only; 2026-12-23):

| Run | Config | tg tok/s | Battery | Δ |
| --- | --- | ---: | ---: | ---: |
| S1 | DFlash2 greedy @ d0 (= B02) | 83.2 | 81.8 | +1.7% |
| S2 | DFlash2 greedy @ d4096 (= B04) | 164.0 | 163.5 | +0.3% |
| S3 | DFlash2 sampled @ d0 (= B08) | 85.5 | 74.2 | **+15.2%** |
| S4 | DFlash2 sampled @ d4096 (= B10) | 161.7 | 97.8 | **+65.3%** |

The refreshed sampled priors are the single biggest lever on the
serving-realistic (sampled) arms: the stale table under-priced sampled
survival (top bin 0.91 vs 0.995), so the width rule over-trimmed sampled
drafts. With it corrected, sampled d4096 nearly matches greedy (161.7 vs
164.0; previously −40%), and the serve sweep's 4/1 arm gains +12–15%,
matching S3. Greedy widths were already near-optimal, hence the neutral
greedy deltas. The joint-planning port itself does not touch the
single-session path (size-1 decode never enters `D2ProposeBatch`).

Observations:

- DFlash2 wins everywhere single-session: +19-29% at d0, +64-181% at d4096,
  +209% at d16384 (3.1x AR). The advantage grows with context depth, matching
  the previous iteration (177.2 @ d4096 then, 163.5 now — reps=1 variance).
- Sampled decode gains are smaller than greedy (97.8 vs 163.5 @ d4096):
  sampling flattens the target distribution, so fewer draft tokens are
  accepted — expected on the stale table, and largely superseded by the
  refresh (S4 below closes the gap: 161.7 vs 164.0).
- Draft depth is monotonically better at d4096: 3 → 132.8, 5 → 150.0,
  7 → 163.5. Keep the default 7 (block max).
- Fixed vs adaptive policy is a wash at d4096 (160.0 vs 163.5, within
  reps=1 noise); adaptive remains the default since it should win where
  acceptance varies (sampled, shallow depth).
- pp tok/s is slightly lower for DFlash2 at depth (e.g. 1221 vs 1353 @
  d4096) — the drafter feature/injection work overlaps the prompt pass; at
  d0 the two are equal (1048 vs 1067).
- MTP arms (B05/B06) first failed on a wrong sidecar path in the battery
  script; the re-run with the corrected path (`%USERPROFILE%\models\
  qwen4-35b-a3b\MTP\`) gives 90.3 @ d0 and 150.9 @ d4096, consistent with
  the previous iteration (92.3 / 159.2). MTP leads at d0, DFlash2 at d4096.

### Concurrency / multi-session

sessions-sweep, `--sessions 1,4 --concurrency 1,4 --context 32768
--repetitions 2 --warmup 1 --max-tokens 128`, serving sampling
(T=1/top-p 0.95/top-k 20, think on, xhigh). AR arm (2026-12-23):

| sess | C | out/s | dec/s | ITL p50/p95 (ms) | TTFT p50 (ms) | req p50/p95 (ms) | plan |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1 | 52.5 | 62.4 | 16.3/16.4 | 336 | 2440/2455 | serial-c1 |
| 1 | 4 | 52.0 | 61.9 | 16.4/16.8 | 4010 | 6117/9856 | serial-c1 (queued) |
| 4 | 1 | 52.9 | 62.5 | 16.3/16.4 | 322 | 2420/2438 | serial-fallback |
| 4 | 4 | 87.8 | 30.5 | 37.0/39.8 | 1044 | 5775/5868 | batched-w2,w3,w4 |

AR batching only materializes at sessions=4 + concurrency=4 (1.67x the
single-session out/s); at sessions=1 extra concurrency just queues (TTFT
4010 ms at C=4).

DFlash2 arm, pre-port (same sweep, 2026-12-23; artifacts
`sessions-sweep/20261223-090847`):

| sess | C | out/s | dec/s | ITL p50/p95 (ms) | TTFT p50 (ms) | req p50/p95 (ms) | plan |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1 | 89.4 | 120.9 | 8.5/8.7 | 322 | 1432/1448 | serial-c1 |
| 1 | 4 | 80.6 | 105.6 | 9.7/10.7 | 2721 | 3923/6436 | serial-c1 (queued) |
| 4 | 1 | 75.3 | 96.9 | 10.6/10.6 | 335 | 1699/1710 | serial-fallback |
| 4 | 4 | 106.4 | 39.8 | 27.3/32.7 | 1000 | 4609/4870 | batched-w4 |

After the joint-planning port and the policy-table refresh (4-session arm,
two independent sweep runs; artifacts `sessions-sweep/20261223-094106` and
`-094612`; the two samples per cell are separated by " / "):

| sess | C | out/s | dec/s | ITL p50/p95 (ms) | TTFT p50 (ms) | plan |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4 | 1 | 84.2 / 86.5 | 111.5 / 115.2 | 9.2/9.3, 9.0/9.0 | 328 / 325 | serial-fallback |
| 4 | 4 | 104.3 / 100.4 | 38.7 / 37.9 | 28.0/32.1, 30.2/32.5 | 1025 / 1020 | batched-w4 |

An intermediate build (joint planning ported, stale cost table) measured
99.3/99.4 at 4/4: the stale table overpriced batch marginal rows (slope
2.495 vs 1.6 ms/row at 4 sessions) and under-priced sampled survival (top
bin 0.91 vs 0.995), so the joint planner over-trimmed drafts (−7%). The
table refresh recovered the regression: 4/4 now sits within run-to-run
variance of the pre-port 106.4 (this arm's own spread across samples is
~4%), with ITL p95 down 39.8 → ~32 ms (−19%). The 4/1 arm never enters the
batched path (size-1 cohorts delegate to single-session decode), so its
75.3 → 84–87 movement is text-difficulty variance (the sweep runs
unseeded), not the port.

DFlash2 vs AR per configuration (pre-port table): out/s **+70%** (1/1),
**+55%** (1/4), **+42%** (4/1), **+21%** (4/4); post-port, 4/4 measures
+14–19% (104.3/100.4 vs 87.8). ITL p50 8.5 vs 16.3 ms at 1/1; TTFT at 1/4
drops 4010 → 2721 ms (the queue drains faster). The serving gain at 1/1 is
larger than the 64-token greedy bench gain (+29% at d0) because end-to-end
out/s over 128-token think-on generations compounds the per-token advantage
and amortizes the fixed prefill. The concurrent gain is smaller because AR's
batched plan (w2–w4) already amortizes the target. Note sess4/C1 (75.3
pre-port; 84–87 post-port) sits below sess1/C1 (89.4): four speculative
sessions carry draft state even when idle — an allocation-level overhead
(not width planning), worth profiling.

History: both morning attempts failed with `Flash-Next MTP requires a model
loaded with its draft sidecar` — root cause was NOT memory: serve's
Flash-Next `load()` rejected every speculative backend except MTP
(`src/cli/serve/inference_backend.cpp`), even though the creation layer and
engine fully support DFlash2 (as prompt/bench prove). Fixed this session by
wiring kDFlash through the Flash-Next runner (validation, kSpeculative
session mode, multi-token and batched-decode capabilities, disk-cache draft
fingerprint + `qfn-dflash2-v1` compatibility identity).

## Outstanding work (prioritized)

1. ~~Finish this iteration's measurements~~ **DONE (2026-12-23):** battery
   (B01–B15 + MTP re-run) and the concurrency sweep (AR + DFlash2 arms) are
   recorded above; tooling, docs and the serve fix are committed on the
   branch.
2. ~~**Q8_0 drafter loader support**~~ **DONE (2026-12-23):** `Dflash2::Open`
   accepts `GgmlType::kQ8_0` matrices (`dflash2.cpp`); `d2::GemvK` gained a
   Q8_0 branch — `k_gemv_q8k` (mirror of the Q6_K kernel: one 32-value block
   per wave unit, chained signed-int8 WMMA pair into one exact int32
   accumulator, one F16 scale per block, `#pragma clang fp reassociate(off)`
   for row invariance) with the same narrow/groups (row-invariant, up to
   `kMaxGemvRows`) dispatch as Q6_K; `DequantRows256` accepts Q8_0 codebooks.
   *Test:* `qwen38_flash_next_dflash2_ops_test` passes with type 8 added to
   every loop (GEMV rel err ~5e-3 = the activation-quant noise floor,
   dequant exact, per-pass row invariance incl. the 512-row groups variant);
   `dflash2_check.py` with the hosted Q8_0 file stays **9/9 greedy exact +
   3/3 sampled coherent**. *Measure (tg64 greedy, reps=1, this HEAD):* d0 —
   AR 62.5, Q4_K_M 74.8, **Q8_0 87.3** (+16.7% vs Q4_K_M, +39.7% vs AR);
   d4096 — AR 59.1, Q4_K_M 165.3, **Q8_0 173.4** (+4.9%); d16384 — Q4_K_M
   174.3, **Q8_0 175.7** (+0.8%, verify-bound). Q8_0's higher draft fidelity
   (and its single-scale-per-32-block GEMV) wins at every depth; the gap
   narrows as verification dominates. Load time unchanged (~10 s; +190 MB
   draft weight).
3. ~~Calibrate `dflash2_policy.hpp` priors on this host~~ **DONE (2026-12-23,
   table refresh):** the stale local copy was replaced with upstream's
   2026-12-22/23 re-measurement (gfx1151, UD-Q4_K_XL target, RadixArk Q4_K_M
   drafter — same host class, target and drafter; 2,500 one-session + 5,400
   multi-session served cycles; 20-prompt prior fit). Validated on this fork
   by the S1–S4 spot check: greedy neutral (+0.3–1.7%), sampled +15.2% /
   +65.3% at d0/d4096 — the stale sampled priors had been over-trimming
   widths. Remaining (optional): host-specific fine-tuning from serving logs
   if a future A/B shows weak widths.
4. ~~Port `ChooseDflash2BatchWidths` joint row planning~~ **DONE (2026-12-23,
   this iteration):** ported from upstream gufo-org/gufo main
   (`src/families/qwen/qwen4exp_engine/`): `ChooseDflash2BatchWidths` (with
   the #2170/#2229 identical-request `copies` lockstep),
   `GroupDflash2Copies`, `SameDflash2Drafts`, the cost table's `step` field
   and `Verify`'s `stepped` parameter in `dflash2_policy.hpp`;
   `Session::D2ProposeBatch` now splits seeded-sampled sessions (solo width,
   fixed rows) from the jointly planned rest, groups identical greedy
   requests into copy classes, and plans rows one at a time by survival.
   Fork adaptations: no LoRA (copies predicate drops `LoraIdentity`), no
   grammar path (`ConstrainDflash2Drafts` absent; subset requests dormant,
   `Target::prefix` = 0, so one whole-head drafter pass serves all), no
   `D2Calibration()` accessor (direct members). New test
   `tests/models/qwen38_flash_next/dflash2_policy_test.cpp` (upstream's,
   minus the `FitDflash2Block` sections) passes; `ctest -R dflash2` 3/3.
   Correctness under batching verified by the serve batch smoke: identical
   concurrent greedy requests agree (lockstep) and serial == batched greedy
   text exactly. Performance re-measurement done (sweep re-runs + S1–S4
   spot check): the first batched-sampled arm regressed −7% on the stale
   table (over-trimmed drafts); the table refresh recovered it (4/4:
   104.3/100.4 vs pre-port 106.4, within the arm's ~4% variance; ITL p95
   −19%) and the single-session sampled arms gained +15%/+65%. Decision:
   keep.
5. **Activate or delete the dormant subset/constrained table paths**
   (`Target::prefix`, `rq.subset`/`rq.constrained`). *Why:* dead code paths
   are a maintenance liability; if constrained decoding is a product need,
   wire and test them; otherwise remove. *Files:* `engine.cpp` (D2 request
   construction), `dflash2.cpp`. *Test:* a constrained-decoding test if
   wired.
6. **Regression test for executor wide/narrow feature-slot selection**
   (`LastDflashFeatures`/`D2Commit`). *Why:* the review fixes in commit
   `14afd0e05` were validated only by real-model runs; a unit test would
   catch regressions in the feature-pass tracking. *Files:*
   `tests/models/qwen38_flash_next/`. *Measure:* test coverage, not perf.
7. **Sampled-distribution verification (optional, deeper).** The upstream
   losslessness claim covers sampling; we verified greedy equivalence and
   sampled coherence. A KL-divergence or acceptance-distribution comparison
   (AR vs DFlash2 over many sampled tokens) would close the loop. *Why:*
   quantized target+drafter could drift the distribution even if greedy
   matches. *Files:* extend `dflash2_check.py` or a new script using
   `tools/gufo/serving_bench.py` outputs.

### Known issues / blockers

- Full `cmake --build build/gpu-test` fails on two **pre-existing** HEAD-broken
  test targets unrelated to DFlash2 (`hc_route_ops_test.cpp:262` — 5-arg call
  to 7-arg `HcDownF16Gemm`, Dec-18 revert/re-land regression;
  `tests/models/qwen/hip/ssm_ops_test.cpp` — 13 errors, stale vs
  `QwenRecurrentStateIo`). Workaround: targeted builds
  (`--target gufo qwen38_flash_next_dflash2_metadata_test
  qwen38_flash_next_dflash2_policy_test qwen38_flash_next_dflash2_ops_test`).
  Do not attribute these to DFlash2.
- `bench` refuses concurrency > 1 for this model family by design; concurrency
  must go through `serve` + `tools/serving/gufo-serving-bench.py` or
  `sessions-sweep.py`.
- Model load is ~10–11 s per process start; short benchmark runs are
  load-dominated (the equivalence gate's tok/s column reflects this).
- **Windows sees only ~32 GB of the 128 GB unified memory** (the rest is a
  dedicated GPU carve, see BENCHMARKS.md); model weights run out of the
  carve, so `host_available_mib≈23000` in a load-failure log is normal and
  not evidence of memory pressure. (An earlier revision of this doc blamed
  the 2026-12-23 DFlash2 sweep failures on carve-teardown overlap; that was
  wrong — see the next bullet.)
- **serve + DFlash2 was unwired until this iteration** (fixed on branch
  `dflash2-qwen4-35b-a3b`): the Flash-Next `load()` in
  `src/cli/serve/inference_backend.cpp` rejected `--speculative dflash2`
  with an MTP-worded error, so the DFlash2 sweep arm could never start.
  prompt/bench were unaffected (engine-internal path). The fix routes
  kDFlash through `QwenFlashNextTextRunner` (kSpeculative sessions,
  multi-token + batched-decode capabilities, draft fingerprinting and
  `qfn-dflash2-v1` cache identity). Re-run the serve equivalence smoke and
  `dflash2_check.py` after any engine change.

## Next-iteration instructions

1. Measurements are complete (battery + both sweep arms, tables above). To
   reproduce: battery `powershell -File
   tools/models/qwen4_35b_a3b/dflash2_battery.ps1` (sequential `gufo bench`
   loop, one engine at a time); concurrency `python tools/serving/sessions-sweep.py
   --model qwen4 --sessions 1,4 --concurrency 1,4 --context 32768
   --repetitions 2 --warmup 1 --max-tokens 128 --gufo build/gpu-test/gufo.exe`,
   once with `--no-mtp` (AR arm) and once with
   `--dflash-model %USERPROFILE%\models\qwen4-35b-a3b-dflash2\Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf`.
2. Then work the outstanding list: items 5–7 are cleanup and deeper
   verification (the dormant subset/constrained paths, the executor
   feature-slot regression test, the sampled-distribution check). Items
   1–4 are done this iteration.
3. Re-run `dflash2_check.py` after **any** kernel or executor change — it is
   the correctness gate and takes ~7 minutes.
4. Keep one engine process at a time; check `tasklist /fi "imagename eq
   gufo.exe"` before any run.
5. Commit style: Conventional Commits, single line; never commit personal
   paths (hook `tools/ci/check-local-paths.py`); do not push without being
   asked.