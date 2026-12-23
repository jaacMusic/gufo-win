# Concurrent serving investigation — 2026-12-22

Mission: maximize concurrent request throughput on this Windows + AMD Strix Halo
machine for the two production Qwen models **without regressing single-request
prefill/decode, TTFT, ITL, memory, or stability**. This report records the
architecture investigation, the measured A/B results, the online research, the
alternatives evaluated, and the recommendations. All numbers below were measured
on this machine on 2026-12-22 with the production engine build
(`build/release/gufo.exe`, HEAD `2a81e2451`, built 12/22 09:27, fresh vs source).

**Headline findings**

1. The engine's production default (`--sessions 1`) never engages the batched
   decode path: every concurrency level runs `serial-c1` plans and aggregate
   throughput is flat while latency grows linearly. This is the #1 bottleneck.
2. **Qwen4-35B-A3B**: `--sessions 4` at the production context (524288) lifts
   aggregate output throughput **+15% (C=2) to +22% (C=8)** and improves p95
   request latency at C≥4, with **zero effect on C=1** (serial plan) and
   **bit-identical greedy outputs** (8/8 SHA-256 parity). 4 sessions is the
   hard capacity cap at 524288 context. (An 8-session probe at 131072 context
   fits and runs one width-8 wave: +8% aggregate at C=8 but ~2× ITL — §9.1.)
3. **Qwen3.8-Flash-Next**: `--sessions 2` is a **net loss** (−8% end-to-end,
   ITL 2.3×) and does not even fit at the production context (262144). Keep
   `--sessions 1` — the production default is already correct.
4. Running both models simultaneously is infeasible on this machine (memory
   carve) and would not add throughput anyway (shared memory bandwidth).
5. No engine code change was made or justified by these measurements; the win
   is configuration-level. A reproducible sweep harness was added:
   `tools/serving/sessions-sweep.py`.

---

## 1. Environment

| | |
|---|---|
| OS | Windows 11 x64 |
| CPU/GPU | Ryzen AI MAX+ 395 / Radeon 8060S (gfx1151), 128 GiB unified memory, 96 GB dedicated VRAM carve |
| Backend | TheRock ROCm 10.0 (HIP), hipBLASLt/rocBLAS kernel DLLs beside the engine |
| Model A | Qwen4-35B-A3B UD-Q4_K_XL (2 shards, ~33.7 GB) + MTP Q5_K sidecar + mmproj; arch `qwen4exp` |
| Model B | Qwen3.8-Flash-Next UD-Q4_K_XL (4 shards, ~105 GB checkpoint, ~77 GiB resident + streamed n-gram table) + shared MTP Q8_0 + mmproj; arch `qwen4exp` |
| Both served by | `src/models/qwen38_flash_next` executor; `QwenFlashNextTextRunner` (`src/cli/serve/inference_backend.cpp`) |

Both models share one runner class and one executor package; they differ in
trunk width (2048 vs 2560), layer mix, and sidecar. Per-session request state
(independent KV/recurrent/graph/activation/logit state per leased session) is
charged against the GPU carve at load time.

## 2. Serving architecture — what serializes today

Request path: HTTP worker per connection (`src/cli/serve/http_server.cpp`) →
admission queue (grouped **by peer IP**) → single scheduler thread
(`TextGenerationScheduler`, `src/cli/serve/text_generation_scheduler.cpp`) →
bounded runner pool (`TextRunnerPool`, `--sessions N` states) → one executor.

Key mechanics (verified in code):

- **One scheduler thread** owns admission, leases, prefill/decode work units,
  cancellation, reclamation. Model execution is serialized by design; the unit
  of parallelism is the *plan*, not the thread.
- **Execution plans**: `kSerial` (width 1) or `kBatched` (widths 2..8 for
  `qwen4exp`). `SelectDecodePlan` (`text_model_runner.cpp:1683`): one ready
  request → serial; otherwise the smallest batched plan covering the ready
  count. Batched plans are only reachable when `sessions > 1`, because a batch
  step advances one token per *leased session*.
- **Decode-first scheduling** with prefill yield slices: a running batch is
  never starved by new prefills; long prompts are chunked within a request
  (`--prefill-batch`, Flash-Next default 8192) so decoders keep stepping.
  Prefill itself is **per-request** — it is *not* batched across sessions
  (concurrent prefills queue; see §5, E11 prior art).
- **MTP speculative decoding** (draft + verify) runs inside the decode step and
  participates in batched plans; acceptance 83–89% in all measurements below.
- **Capacity gate at load**: `state_count × SessionBytes(mode, ctx)` must fit
  the free carve, else the engine refuses to start with an actionable message
  (`text_model_runner.cpp:240`). No auto-clamp.
- **Cancellation**: polled at the top of each model layer (~8 ms mid-decode,
  ~137 ms mid-prefill); socket close cancels; `DecodeBatch` itself has **no
  timeout** (see §4, item 5).
- Admission caps: `--max-pending` (default 16), `--max-pending-per-client`
  (default 4). Client identity is the **peer IP only** — every localhost client
  shares one per-client queue. Caps are runtime-adjustable via
  `POST /admin/config` (no restart).

## 3. Bottlenecks, ranked by measured impact

1. **Single-session deployment default** (impact: large, config-only). With
   `--sessions 1`, `executionPlans` is `serial-c1` at every concurrency:
   aggregate output throughput is flat (Qwen4 ~76–81 tok/s, Flash-Next
   ~53–55 tok/s) while request latency grows ~linearly with C (head-of-line
   blocking). The batched machinery exists and works — it is simply unreachable
   at the default. Qwen4 with 4 sessions: +15–22% aggregate (§4).
2. **Per-IP pending cap** (impact: correctness of load tests / multi-client
   deployments). Default `max-pending-per-client=4` means a single bench host
   gets 429s at C=8 even though the server has capacity. Correct backpressure,
   but a deployment gotcha: raise the cap (`--max-pending-per-client` or
   `POST /admin/config`) when several clients share a host.
3. **Prefill is not batched across sessions** (impact: bounded by design).
   Concurrent prefills queue and process at ~single-stream aggregate rate
   (prior art E11: 4 concurrent 4K-prompt prefills ≈ 2.8–3.0K tok/s total,
   TTFTs 1.4/3.8/3.9/5.4 s). The historical "1.98×" Flash-Next number
   (docs/SERVER.md) is end-to-end wall time from batched *decode*
   interleaving, not batched prefill. Cross-session prefill batching would be
   a scheduler change; not attempted (see §8).
4. **Flash-Next batched-decode inefficiency** (impact: model-specific,
   negative). Width-2 batched steps cost *more than two* serial steps:
   per-stream decode drops 77 → 33 tok/s, so two batched streams (~66 tok/s
   aggregate) lose to one serial stream (~76 tok/s). Draft acceptance stays
   85–89%, so it is not MTP rejection; the batch step itself is inefficient.
   Hypotheses (unproven): grouped GDN recurrent-state path, QSA indexer batch
   scaling (`IndexerCapacity ∝ max_batch`), or batched MTP verification
   serializing within the step. Upstream #2018 reported a Flash-Next 2-session
   *win* (50.0 → 55.5) on a different config — divergence unexplained.
   Qwen4 does not share this problem (+15–34% decode rate when batched).
5. **No `DecodeBatch` timeout** (impact: latent stability). One historical
   cold-start hang (MISSION-20261221 E6: first traffic C=4 on a fresh -j2
   engine, cold n-gram cache, 13k concurrent disk reads) blocked the single
   scheduler thread indefinitely → starvation → 429 storm → engine stopped
   listening. Non-reproduced in 3 later attempts; root cause unproven. A
   stuck batch member would block *all* requests. Documented as future
   hardening; not changed this pass (one-off, root cause unproven).
6. **Batched snapshot draft-carry differs across batch shapes** (impact:
   benign). The MTP hidden carry stored in snapshots is computed from
   1-row (serial) vs grouped (batched) tails — Q8-route reassociation. It
   affects only the draft residual region, never trunk logits: greedy
   generation is bit-exact (verified, §6). It can slightly change *draft
   quality* when restoring a snapshot written under a different batch shape.
7. **Warm-turn prefill split into two passes** (impact: multi-turn TTFT —
   fixed during this investigation). A warm turn whose stable chat-template
   boundary falls within 128 tokens of the restore frontier was clipped there,
   splitting prefill into a main pass plus a ~5-token tail pass — each paying
   the full MoE expert sweep (~114-129 ms fixed) and serializing the snapshot
   capture into TTFT. Restored the `kMinBoundaryStep = 128` single-pass guard
   in the `Request::Impl` ctor (commit 349e43625); the guard had been dropped
   by the spec-mode commit 69c4af858 while folding boundary floors into
   `shared_prefix_reuse`, which is not equivalent. Measured on Qwen4
   (probe-turn, ctx 32768, greedy): warm TTFT -32% (304.9 -> 207.4 ms) and
   -45% (211.9 -> 117.3 ms), `prefill_chunks` 2 -> 1; cold/rotated turns
   unchanged; generation bit-identical (parity 8/8 SHA-256, pre==post hashes).

## 4. Methodology

- **Engine**: production build, one engine process at a time (platform rule;
  a second copy OOMs the carve).
- **Workload**: `tools/serving/gufo-serving-bench.py`, default prompt
  (DEFAULT_PROMPT × 8 repeats), `--max-tokens 128`, `--temperature` at the
  family default (1 / 1.0) for throughput arms, `0` for parity arms;
  `--warmup 1 --repetitions 3`; concurrency matrix 1,2,4,8.
- **Metrics** (artifact fields): `aggregate.output_tokens_per_second`
  (= effective end-to-end output tokens per round wall time, including
  prefill/queueing), `stage.decode_tokens_per_second` (decode-phase),
  `latency.server_inter_token_ms` (ITL), `latency.server_ttft_ms` (TTFT),
  `latency.request_ms` (p50/p95), `executionPlans` (mechanism proof),
  draft acceptance. p95 reported wherever sample size permits; run-to-run
  variance measured at ±5% (Qwen4 C=1, 5 reps).
- **Server flags**: production-equivalent per family (sampling, MTP policy,
  prompt lookup, mmproj) — the sweep harness reproduces them exactly (§9).
  Pending caps raised to 16/16 after each load so one bench host is not
  throttled at C=8.
- **Arms**: identical context within each A/B (Flash-Next at 131072 for both
  arms, since 2 sessions do not fit at 262144; Qwen4 at the production
  524288).
- Hygiene rules learned the hard way: exactly one bench process at a time
  (two concurrent benches once corrupted an artifact); unique output files;
  server logs to per-arm files.

## 5. Results — Qwen4-35B-A3B (ctx 524288, production flags)

### sessions=1 (baseline) vs sessions=4

| C | arm | req p50/p95 (ms) | ITL p50/p95 (ms) | prefill tok/s | decode tok/s | **agg out tok/s (med)** | plan |
|---|---|---|---|---|---|---|---|
| 1 | s1 | 1597 / 1609 | 9.80 / 9.93 | 1538 | 104.6 | **80.2** | serial-c1 |
| 1 | s4 | 1390 / 1693 | 8.17 / 10.58 | 1534 | 126.0 | **92.1** (82.2 on 5-rep check) | serial-c1 |
| 2 | s1 | 2355 / 3421 | 10.31 / 10.72 | 1392 | 99.9 | **76.2** | serial-c1 |
| 2 | s4 | 2859 / 2969 | 17.05 / 17.90 | 1384 | 60.2 | **87.4** | batched-w2 |
| 4 | s1 | 3913 / 6470 | 9.30 / 11.78 | 1392 | 110.6 | **80.9** | serial-c1 |
| 4 | s4 | 5075 / 5316 | 31.56 / 35.12 | 1366 | 35.1 | **97.2** (97.5 overall) | batched-w4 |
| 8 | s1 | 7214 / 12783 | 10.07 / 11.68 | 1383 | 101.6 | **79.9** | serial-c1 |
| 8 | s4 | 8355 / 10521 | 33.98 / 41.69 | 1354 | 35.6 | **97.2** (97.3 overall) | batched-w4 (2 waves) |

- **Aggregate: +15% (C=2), +20% (C=4), +22% (C=8).** C=1 unchanged within
  noise (serial plan either way; 5-rep check: 82.2 vs 80.2).
- **Tails improve at C≥4**: p95 request latency 6470 → 5316 ms (C=4),
  12783 → 10521 ms (C=8); p95 ITL rises (11.8 → 35.1 / 41.7 ms) — the classic
  throughput/latency trade, and why the scheduler keeps the serial plan at C=1.
- Decode-rate math: batched-w4 delivers 4 × 35.1 = 140 tok/s aggregate vs 104.6
  serial (+34%); end-to-end gain is smaller because prefill and queueing do not
  batch. Gains are sub-linear on MoE: at high concurrency nearly all 256
  experts are touched per step, so the batch reads close to the full expert set
  (see §7 research).
- **Capacity cap**: per-session state at 524288 = **16.83 GB**; 4 sessions
  (67.3 GB) fit the 84.8 GB free carve; **8 sessions (134.7 GB) fail at load**
  (`request-state claim exceeds state capacity`). At 512K context, 4 sessions
  is the hard cap. There is no KV-quantization flag in this build (upstream
  int8-KV #893 not ported); the only levers are context vs sessions.

### Prior-art cross-check (MISSION-20261221 E6, -c 32768, 800-tok prompts)

Yesterday's independent table (sessions 1/2/4 × C 1/2/4/8) found aggregate flat
~100–113 tok/s across *all* (sessions, C) cells at 32K context — decode
bandwidth-bound — with -j4 best at C≤4 (112.9). Their recommendation (-j4 for
C≤4, -j1 single-stream) agrees with ours; our production-context sweep adds
the C=8 cell and the capacity ceiling.

## 6. Results — Qwen3.8-Flash-Next (sessions A/B at ctx 131072)

2 sessions **do not fit at the production context 262144**: per-session state
= 10.40 GB, 2 × 10.40 = 20.80 GB vs 20.05 GB free (short 746 MB, 3.6%; the
vision state alone is ~2.7 GB/session at that context). The A/B therefore ran
both arms at 131072 (the SERVER.md known-good -j2 regime). Context 262144 vs
131072 makes no measurable difference to s1 (output 54.65 vs 54.48; decode
77.9 both) — Flash-Next decode is effectively context-independent here.

| C | arm | req p50/p95 (ms) | ITL p50/p95 (ms) | prefill tok/s | decode tok/s | **agg out tok/s (med)** | plan |
|---|---|---|---|---|---|---|---|
| 1 | s1 | 2356 / 2589 | 13.34 / 14.95 | 828 | 77.9 | **54.5** | serial-c1 |
| 1 | s2 | 2331 / 2406 | 13.42 / 13.58 | 826 | 77.2 | **54.5** | serial-c1 |
| 2 | s1 | 3584 / 4893 | 13.81 / 14.52 | 764 | 75.6 | **53.0** | serial-c1 |
| 2 | s2 | 5270 / 5282 | 31.19 / 31.31 | 723 | 33.0 | **48.5** | batched-w2 |
| 4 | s1 | 6027 / 9678 | 13.75 / 14.17 | 723 | 76.2 | **53.1** | serial-c1 |
| 4 | s2 | 7979 / 10559 | 31.31 / 35.45 | 743 | 33.0 | **49.1** | batched-w2 |
| 8 | s1 | 10586 / 19393 | 13.97 / 15.40 | 725 | 76.0 | **53.2** | serial-c1 |
| 8 | s2 | 13157 / 21432 | 34.04 / 37.48 | 728 | 32.7 | **48.6** | batched-w2 |

- **s2 is 7.4–8.5% worse end-to-end at every C≥2**, with ITL 2.3× and worse
  p50 at every level. Per-stream decode halves (77 → 33) while stream count
  only doubles: the width-2 step costs more than two serial steps.
- The s1@262144 baseline (measured first) agrees: 53.1/53.0/53.6 vs s2's
  48.5/49.1/48.6.
- **Verdict: keep `--sessions 1` for Flash-Next.** The production default is
  already correct; `-j2` is documented as not recommended (and unbootable at
  262144 anyway).
- Why (open, §8): the batch step itself is the loss — draft acceptance stays
  85–89%, prefill is similar, and the model is far larger (77 GiB resident vs
  34 GB), so the grouped recurrent/indexer paths behave differently from
  Qwen4's. Kernel-level research, out of scope for a config pass.

## 7. Correctness and stability verification

### Output parity (mission hard requirement)

Suite of 8 prompts (short/medium/long, `--temperature 0`), Qwen4 s4@524288,
C=1 (serial) vs C=4 (batched-w4): **8/8 SHA-256 exact matches**. Batched
decode is bit-identical to serial in this build at greedy decoding. (The
handoff note's "batch/serial numeric mismatch" refers to the *proposed*
batched-decode-window optimization and the benign E9 snapshot-carry difference,
not to current generation.)

### Sustained soak (Qwen4 s4@524288)

`tools/serving/serve-soak.py soak --secs 600`: 22 requests (17 chat, 3
near-limit, 2 over-limit), random 2–8 stream concurrency, mid-stream cancels:
**0 unexpected outcomes, 0 stuck streams (>90 s no token), engine healthy**.
Note: `serve-soak.py`'s system sampler is POSIX-only and silently no-ops on
Windows; resident memory was sampled externally (5 s cadence).

### Memory stability

gufo working set during soak: 3.6 → 10.8 GB (host prompt/snapshot cache
accumulation, bounded by the snapshot budget), then **plateaued** (peak 10852
MiB, final 10754 MiB) — no leak signature. Host free memory stayed ≥13.3 GB.
GPU carve: weights + 4 × 16.8 GB session state fit with ~17 GB headroom at
524288 context.

## 8. Online research (2026-12-22)

Strix Halo–specific (same or similar hardware):

- **Zakaria Bouazza, "Slots, context and agents" (blog.zakaria.lu, 2026-12-07)**:
  on Strix Halo, `-np 1` concurrency = queue (4 simultaneous requests: 49 t/s
  total, finishes at 5/10/16/21 s); `-np 2` → 67 t/s; `-np 4` → 84 t/s. Single
  requests do not get faster with more slots. Decode is bandwidth-bound, so
  reading weights once for several sequences is close to free. → Matches our
  serialization finding and the sub-linear batching gains.
- **strix-halo-guide multi-user table** (Qwen3.6-class on llama.cpp): -np
  1/2/4/8/16 → 59.2/92.2/130.8/162.0/166.0 tok/s aggregate; ITL 16 → 93 ms.
  -np 8 = practical sweet spot; -np 16 adds nothing.
- **botAGI/strix-halo-multislot** (Ryzen AI Max+ 395, 128 GB): Qwen3.6-35B-A3B
  Q4_0 -np 32 → 178 tok/s aggregate; single-user MTP ~90 tok/s/stream (matches
  our Qwen4 MTP numbers); 30-min sustained @78 °C, no throttling. A reproducible
  **8→10 concurrency cliff** in all their configs (cause unknown) — we did not
  observe a cliff at C≤8, but it argues against chasing C>8.
- **ihanesman/strix-halo-windows-llm-bench** (Windows + ROCm): -np 2 fixes
  agent prompt-cache thrash when sessions alternate (27B wall −34%, TTFT −70%;
  Flash-Next +32% tokens generated) at the cost of ~halved per-session decode
  when both slots are active. → Our scheduler's prefix-reuse/snapshot machinery
  addresses the same thrash differently; worth a continuation-specific check
  (future work) rather than a config change.
- **CLN.io Strix Halo vs M4 Pro**: 1/2/4 requests → 33.6/58.0/90.7 combined
  tok/s (2.7× at 4); explicitly: a second copy of the model adds no throughput
  (shared bandwidth). → Answers the both-models question (§9).
- **pondhouse-data ROCm tuning**: -np 4 = +128% aggregate; flash attention +
  KV compaction + `--kv-unified` help. (llama.cpp-specific flags; the
  direction confirms sessions>1.)

General engine techniques:

- **Continuous batching** (vLLM anatomy): re-form the batch every step; B→1
  lowers ITL, B↑ raises throughput until bandwidth/compute-bound. Our
  scheduler already re-forms the ready set each decode step within plan-width
  limits.
- **MoE batching is sub-linear** (thethinkinglayer.com): experts touched rise
  50% @35 tokens → 90% @117 → 99% @233; at high concurrency a batch reads
  nearly all experts, so the weight-amortization benefit shrinks. → Explains
  +20% (not +4×) on Qwen4 and the Flash-Next loss.
- **Speculation at high concurrency** (GB300 NVFP4 recipe): 3 drafts/stream is
  great solo (307 vs 130 tok/s) but speculation turns a **loss at ≥128
  concurrent** when the batch becomes compute-bound. → At our C≤8 with 83–89%
  acceptance there is no evidence of loss; a C≫8 re-test is future work.
- **"Mind the Memory Gap"** (BSC/UPC/IBM, vLLM on H100): capping max batch at
  96 gave up 17% throughput but cut ITL 73.8 → 13.8 ms. → Batch width is an
  ITL/throughput dial; our `SelectDecodePlan` (smallest plan covering ready
  count) is the same idea, applied per-step.
- **Sarathi-Serve (OSDI'24)**: chunked prefill exists because a long prompt
  entering a batch stalls all decoders; `max_num_batched_tokens` trades TTFT
  vs ITL. → Our yield-sliced prefill + `decode_active_tokens=512` implements
  the same protection; cross-session *batched* prefill remains unimplemented.
- **vLLM `--performance-mode`** (balanced/interactivity/throughput): a
  productized version of the adaptive-path idea the mission suggested; our
  serial-at-C=1 / batched-at-C≥2 plan selection is the built-in analogue.

## 9. Alternatives evaluated

| Option | Verdict | Why |
|---|---|---|
| **Qwen4 `--sessions 4`** | **ADOPT (config)** | +15–22% aggregate at C≥2, tails improve at C≥4, C=1 unaffected, parity bit-exact, soak clean, fits at production context. |
| Flash-Next `--sessions 2` | REJECT | −8% end-to-end, ITL 2.3×, and unbootable at 262144. |
| Flash-Next `SupportedPlans` → serial-only | REJECT | Production default is already -j1; changing runner plans is product policy with no measured user-facing gain; documented instead. |
| Sessions auto-clamp on capacity overflow | REJECT | The load-time error is already actionable ("reduce --parallel or --context"); silent clamping would change behavior without a measurement behind it. |
| `DecodeBatch` watchdog/timeout | DEFER | One-off historical hang, non-reproduced ×3, root cause unproven; documented as hardening (§3.5). |
| Cross-session batched prefill | DEFER (future) | Scheduler-level rewrite; E11 shows prefills queue at ~single-stream rate; the 1.98× precedent is decode interleaving, not prefill batching. |
| Two engine instances (both models) | REJECT | Infeasible: FN alone leaves ~20 GB free after 77 GiB weights (Qwen4 needs ~35 GiB); and per CLN.io, a second copy adds no throughput on shared bandwidth. |
| MTP off at high C | NOT TESTED | Research says speculation can go negative only at C≥128 (compute-bound); at C≤8 acceptance is 83–89% and decode is healthy. Re-test if concurrency ever goes ≫8. |
| Qwen4 s8 @ ctx 131072 (8 × ~4.2 GB fits) | REJECT (default) | Boots and runs, but gains are marginal and the ITL cost is real (below). |
| int8 KV cache | UNAVAILABLE | Upstream #893 not ported; would be the lever for >4 sessions at 524288. |

### 9.1 s8 probe detail (Qwen4, ctx 131072, same flags/caps)

| C | executed plan | aggregate out tok/s (p95) | ITL med/p95 ms | req p50/p95 ms |
|---|---|---|---|---|
| 4 | batched-w4 | 100.1 (104.0) | 31.0 / 33.5 | 4820 / 5216 |
| 8 | batched-w8 | 104.9 (105.7) | 61.8 / 70.5 | 9605 / 9831 |

Against the s4@524288 arm (C=4: 97.2, ITL 31.6/35.1, req 5075/5316; C=8:
97.3, ITL 34.0/41.7, req 8355/10521):

- At C=4 the scheduler picks `batched-w4` even with 8 sessions
  (`SelectDecodePlan` takes the smallest plan covering the ready count), so
  s8 adds nothing there — 100.1 vs 97.2 is noise.
- At C=8 one `batched-w8` wave beats 2 × `batched-w4` waves by +8%
  aggregate (104.9 vs 97.3) with a better p95 request time (9831 vs
  10521 ms), but per-stream ITL nearly doubles (61.8 vs 34.0 ms) and the
  median request is worse (9605 vs 8355 ms). Decode is context-independent
  (F6/F7), so the smaller context does not explain the delta.
- Verdict: not worth changing the default. `-j4 @ 524288` remains the
  recommendation; consider `-j8 @ ≤131072` only if C≥8 becomes routine and
  ~62 ms ITL is acceptable.

## 10. Recommendations

1. **Qwen4-35B-A3B production**: launch with `--sessions 4` at context
   524288 (the hard cap; do not raise further at this context). Expected:
   +15–22% aggregate output throughput at C≥2, better p95 tails at C≥4, no
   single-stream change. If C>4 becomes routine, trade context down (state is
   ~linear in context) or wait for int8 KV.
2. **Flash-Next production**: keep `--sessions 1` (current default). `-j2` is
   a measured net loss and does not fit at 262144.
3. **Deployment**: when multiple clients come from one host, raise
   `--max-pending-per-client` (CLI or `POST /admin/config`, no restart); 429s
   are correct backpressure, not errors. Keep one engine process at a time.
4. **Verify before trusting a config**: run the parity suite at temperature 0
   (SHA-256 cross-concurrency) and `serve-soak.py` before promotion, per
   docs/PERFORMANCE.md gates. Watch `usage.gufo` executed plans and
   `/metrics` in production.
5. **Future work** (ranked): Flash-Next batched-decode kernel investigation
   (§3.4); cross-session prefill batching; int8 KV (#893) for more sessions at
   512K context; `DecodeBatch` watchdog; MTP re-test at C≫8;
   continuation/prefix-reuse check vs the -np2 cache-thrash win.

## 11. Trade-offs and remaining bottlenecks

- **Throughput vs ITL**: batched plans trade per-request ITL (10 → 17–34 ms on
  Qwen4 at C≥2) for aggregate (+15–22%) and p95 request latency (better at
  C≥4). The scheduler already adapts: C=1 keeps the serial plan. If a
  deployment needs low ITL *and* high C, the dial is plan width / batch cap
  (cf. "Mind the Memory Gap"), not sessions.
- **Flash-Next remains serialization-bound by choice**: its aggregate is flat
  ~53 tok/s at any C. Fixing that requires the §3.4 kernel work, not config.
- **Prefill queueing** persists at any session count (per-request prefill);
  long mixed prompt sizes will show TTFT growth at C≥4 even with batching.
- **Memory**: 4 × 16.8 GB session state + 34 GB weights fits the carve with
  headroom; snapshot cache growth plateaus (~7 GB host during soak). No
  fragmentation issue observed.

## 12. Reproducing

Harness (added this pass): `tools/serving/sessions-sweep.py` — discovers the
models under the usual roots (HF cache, `./models`, `../models`, `~/models`,
LM Studio, llama.cpp cache), then per arm: kills any engine, serves with
production-equivalent flags at the given `--sessions`/`--context`, waits for
readiness, raises pending caps, runs the bench matrix, and prints the
comparison table. Artifacts (bench JSON, engine logs, summary.json) land in
`artifacts/sessions-sweep/<timestamp>/` (git-ignored).

```sh
# Qwen4-35B: the headline A/B (ctx 524288 default; C=1,2,4,8)
python tools/serving/sessions-sweep.py --model qwen4 --sessions 1,4

# Flash-Next: sessions A/B must run at 131072 (2 sessions do not fit 262144)
python tools/serving/sessions-sweep.py --model flash-next --sessions 1,2 --context 131072

# Higher-concurrency probe: does one w8 wave beat 2x w4? (only fits at 131072)
python tools/serving/sessions-sweep.py --model qwen4 --sessions 8 --context 131072 --concurrency 4,8

# Preview commands without running:
python tools/serving/sessions-sweep.py --model qwen4 --sessions 1,4 --dry-run

# Extra bench args pass through after `--` (e.g. parity suite at temp 0):
python tools/serving/sessions-sweep.py --model qwen4 --sessions 1,4 -- --temperature 0 --suite my-suite.json
```

Manual equivalents (what the harness runs per arm):

```sh
# 1. serve (Qwen4 example; Flash-Next flags: tools/windows/run-flash-next.ps1)
build/release/gufo.exe serve --host 127.0.0.1 --port 8888 --sessions 4 \
  --max-request-bytes 134217728 llm \
  --model <snap>/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --served-model-name unsloth/Qwen4-35B-A3B --context 524288 \
  --max-output-bytes 8388608 --think on --temperature 1 --top-p 0.95 \
  --top-k 20 --min-p 0 --reasoning-effort xhigh \
  --speculative mtp --mtp-model <snap>/MTP/mtp-Qwen4-35B-A3B-Q5_K.gguf \
  --draft-tokens 6 --mtp-policy survival --mtp-draft-vocab latin \
  --prompt-lookup --mmproj <snap>/mmproj-BF16.gguf

# 2. raise pending caps (one bench host shares one per-IP queue)
curl -X POST http://127.0.0.1:8888/admin/config \
  -d '{"max-pending":16,"max-pending-per-client":16}'

# 3. bench
python tools/serving/gufo-serving-bench.py --base-url http://127.0.0.1:8888 \
  --gufo build/release/gufo.exe --concurrency 1,2,4,8 --warmup 1 \
  --repetitions 3 --max-tokens 128 --output artifacts/bench.json

# 4. parity (bit-exactness of batched vs serial at greedy)
python tools/serving/gufo-serving-bench.py ... --temperature 0 \
  --suite suite.json --concurrency 1,4 --warmup 0 --repetitions 1
# suite.json: {"prompts":[{"id":"...","category":"...","text":"..."}]}

# 5. sustained load
python tools/serving/serve-soak.py http://127.0.0.1:8888 soak --secs 600 --out soak.jsonl
```

Notes: `--gufo` must point at the Windows engine (the bench default is the Nix
path); the bench treats HTTP 429 as fatal, so raise the caps before C>4 from a
single host; use a fresh server when qualifying draft acceptance (prompt-cache
hits inflate it); one bench process at a time.

## 13. Change log

- **Engine code**: the concurrency win itself was configuration-level (no
  engine change for sessions; every code option considered is recorded in §9
  with its rejection reason). One engine fix landed alongside this
  investigation: `fix(serve): restore single-pass warm-turn prefill within one
  boundary step` (commit 349e43625) — re-adds the `kMinBoundaryStep = 128`
  guard dropped by 69c4af858, cutting Qwen4 warm-turn TTFT 32-45%
  (bottleneck 7, §3) with bit-identical generation.
- **Added**: `tools/serving/sessions-sweep.py` (reproducible sweep harness;
  dry-run mode for command preview; crash-safe engine cleanup).
- **Added**: this report.
- **Measured artifacts** (this machine, git-ignored): bench JSONs, engine logs,
  soak JSONL, and the memory CSV under the temp workspace; parity suite
  (8 prompts, temp 0).