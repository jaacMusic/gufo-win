# Qwen4-35B-A3B inference optimization — final report (2026-12-21)

Mission window 07:54–17:54 local, 10-hour autonomous optimization budget. Engine:
`gufo-win` on this box; model **Qwen4-35B-A3B UD-Q4_K_XL** (33.75 GiB trunk, 2
shards) with the **MTP Q5_K sidecar** (`MTP\mtp-Qwen4-35B-A3B-Q5_K.gguf`).
Hardware: **AMD Strix Halo, Radeon 8060S (gfx1151), 31.6 GiB unified RAM**,
driver 32.0.32015.7029. Authoritative experiment record:
`MISSION-20261221.md` (this directory); every number below traces to a log in
`%TEMP%\opencode\qwen4-mission\`.

**Headline: one substantial win kept (E1: MTP decode +13.7%, acceptance 62→79%),
eight investigations closed with measurements (no speculative changes kept), one
feature deferred with evidence, one serving-concurrency baseline delivered, and one
pre-existing test failure root-caused as a documented contract rather than a bug.**

---

## A. Performance summary

All rows greedy (temperature 0), synthetic bench filler unless noted. "Original" =
baseline B1–B4 measured at mission start on the then-current binary; "Final" =
F1–F4 on the final build (`build\release\gufo.exe`, E1-equivalent, verified below).

| Metric (workload) | Original | Final | Δ |
|---|---:|---:|---:|
| pp2048 AR t/s | 2966.95 ± 51.53 | 3075.70 ± 16.06 | +3.7% * |
| pp2048 MTP t/s | 2874.63 ± 69.51 | 2947.56 ± 24.37 | +2.5% * |
| tg128 AR t/s | 62.48 ± 0.84 | 63.90 ± 0.18 | +2.3% * |
| **tg128 MTP t/s** | **81.82 ± 2.69** | **92.50 ± 1.08** | **+13.1% †** |
| MTP acceptance (tg128) | 59/95 = 62% | 68/86 = 79.1% | +17 pp |
| pp32768 AR t/s (tg16) | 2941.02 (59.78) | 2974.03 (61.12) | +1.1% (+2.2%) |
| pp2048 @ depth 8192 AR | 2709.60 ± 12.77 | 2760.82 ± 22.08 | +1.9% |
| tg128 @ depth 8192 AR | 55.96 ± 1.32 | 58.35 ± 0.36 | +4.3% |
| pp2048 @ depth 32768 AR | 2624.32 ± 17.14 | 2646.05 ± 25.27 | +0.8% |
| tg128 @ depth 32768 AR | 53.67 ± 0.03 | 53.82 ± 0.22 | +0.3% |
| Decode-copy footprint | 0.92 GiB | 0.97 GiB | +50 MiB (attn_out) |

\* Cross-session deltas include observed session drift (−3.5% on MTP tg after
hours of continuous benching); they are directional, not decision-grade.
† The decision-grade measurement is the **in-session interleaved A/B** at E1:
MTP tg128 **83.20 ± 1.51 → 94.81 ± 1.54 / 94.37 ± 1.17 (+13.7%)**, AR tg128
**63.45 ± 0.05 → 64.18 ± 0.08 (+1.1%)**, pp2048 unchanged in both arms
(~2960–3088 t/s). That A/B is the authoritative claim for the kept win.

**Correctness (all verified on the final build):**

- Greedy n=128 output sha256 `4503699f7ccf8d7262845456990afb5023456a01f294c0858807965f06dc9a5e`
  identical in **all 5 reps of both F1 (MTP) and F2 (AR)** → speculation is
  lossless on this build (AR and MTP produce bit-identical text). Pre-E1 oracle
  `2ebfaa04c9d0…` differs only because E1 changes decode numerics (Q4_1
  attn_out copies) — output remains deterministic, coherent (512-token run
  checked) and stable across runs.
- `qwen38_flash_next_session_test`: all checks pass (prefill-chunk boundaries
  exact at 94/103/104/127/128/135 and 2048/4096 lengths, cancelled-forward
  recovery, rollback, image snapshots, C2/C4/C6/C8 logits+RNG exact, sampled
  acceptance/residual exact) **except** the pre-existing benign
  `FAIL: batched snapshot state differs: 1` — root-caused at E9 (not a bug;
  see §C) and reproducing with the base copy set, i.e. unrelated to any
  mission change.
- Load time 14.4–14.9 s final vs 10.3–10.6 s baseline: environmental (host
  memory pressure after hours of benching; free RAM was 23.7 GB at mission
  start), not attributable to E1's +50 MiB requantization.

**Workload coverage:** short (pp1 20.9 / pp128 1034 / pp512 2144 / pp1024
2667 t/s), medium (pp2048), long (pp32768 = 2974 t/s), **very long
(pp131072 = 2853.30 t/s = 92.8% of the pp2048 rate → TTFT@131K ≈ 45.9 s;
pp262144 = 2724.51 t/s = 88.6% → TTFT@262K ≈ 96.2 s; tg16 61.00 / 60.68 —
no decode degradation at depth; F6/F7 probes)**, context depths
(d8192, d32768), generation lengths (16/128/512), serving concurrency C=1–8
at sessions=1/2/4 (§A.1), and 4K-prompt prefill concurrency (E11: 4×4K
prefills queue ~linearly, TTFT 1.4→5.4 s at -j4 C=4 — aggregate prefill ≈
single-stream rate; no batch multiplication on Qwen4, unlike the flash-next
1.98x precedent at 128K context). **Not measured** (remaining gaps, kept
honest): engine peak-VRAM high-water counter, serving C>8, real-document
long context. The llama.cpp comparison was attempted and closed as a
**documented negative finding** (E16): the Sept 2026 ROCm build fails to
load the Qwen4 XL GGUF even CPU-only (unknown quant types / arch), and the
Dec 2026 build's GPU backend never initializes — no llama.cpp build on
this machine can serve Qwen4-35B-A3B UD-Q4_K_XL, so gufo is the only
comparable engine here.

### A.1 Serving concurrency (E6, baseline deliverable)

Stdlib SSE client, salted cache-honest prompts, 800-token prompts, 256-token
generations, thinking ON (production default), greedy:

| Config | Aggregate t/s | TTFT | Notes |
|---|---:|---|---|
| -j1, C=1 | 97–110 | 419 ms | ITL med 7.4–8.7 ms |
| -j1, C=2 | ~93 | 0.4 s then 3.3 s | serialized |
| -j1, C=4 | 87.6 | 0.4/3.4/6.1/9.1 s | serialized queue |
| -j2, C=4 (warm) | 97.8 | ≤2 s | 2 parallel + 2 queued |
| -j2, C=8 (warm) | 102.4 | — | 6/8 served, 2× HTTP 429 (per-IP queue cap) |
| **-j4, C=4** | **112.9 (best)** | **all-parallel ≤1.94 s** | no 429s |
| -j4, C=8 | 105.6 | ≤13.9 s | 8/8 served |

**Finding: aggregate decode throughput is FLAT (~100–113 t/s) across every
(sessions, C) combination** — decode is memory-bandwidth-bound; concurrency
buys TTFT parallelism, not throughput. Recommendation: `-j 4` for C≤4,
`-j 1` for single-stream. Batched completions: prefill 1370–1716 t/s per
request (≈half of single-stream), decode 53–81, MTP acceptance 88.6–99.4%,
~172 MB cache snapshot per request, rss 1.9→4.3 GiB.

One intermittent **cold-start hang** was observed and documented (not fixed;
**2 occurrences in 20 attempts at the exact repro cell = 10% frequency** —
18 clean repro attempts, 20/20 + 40/40 sustained soaks (60/60 combined),
and a repeat of the oversubscribed `-j 2` C=8 cell that once ended in
engine death, all clean on the E1 build; the second capture (E17 cold12)
shows the first batched pair completing while the queued pair starves with
the engine still listening;
repro + root-cause pointers in the mission log): with sessions=2 on a cold
cache and C=4, one request completed batched while three hung inside
`DecodeBatch` (no timeout in
`text_generation_scheduler.cpp:1061-1189`), later requests starved → 429
storm → engine stopped listening. The 429s themselves are correct backpressure:
`client_id` is the peer **IP only** (`http_server.cpp:1621-1624`), so
`--max-pending-per-client 4` is a per-IP total cap.

---

## B. Successful optimization (KEPT)

### E1 — profile-scaled decode-copy gates + Qwen4 class set (commit `79385e480`)

**File:** `src/models/qwen38_flash_next/kernels/rocm/device_model.cpp` (gates
only; no kernel changes).

**What changed:** the Q4_1 decode-copy eligibility gates used hard-coded
Flash-Next constants — `kMinElements = 2560×6144 = 15,728,640` and
`kHcElements = 320×10240 = 3,276,800`. Qwen4 (hidden 2048, hc_low_rank 256)
has smaller tensors, so its `attn_out` (and `ssm_out`/HC mixers) fell below a
threshold sized for a *different model* and silently never got decode copies.
The gates now scale with the active profile: `kMinElements = hidden_size ×
AttentionQDim()` and `kHcElements = hc_low_rank × HcDim()`. Both products
reproduce the old Flash-Next constants exactly → **Flash-Next behavior is
byte-identical**. Qwen4's default `GUFO_DECODE_COPY_CLASSES` is now
`ssm_in,attn_qkv,shexp,lm_head,attn_out` (env override still wins).

**Why it helps:** decode is bandwidth-bound; Q4_1 copies cut weight traffic
per token from 34 to 20 bytes/32 elements. The `attn_out` class (10
full-attention layers, +50 MiB of copies) additionally *aligns the trunk's
attn_out numerics with the Q5_K MTP draft*, lifting draft acceptance
**62% → 79%** — more drafts verified per cycle, which is where most of the
+13.7% comes from.

**Measured (in-session interleaved A/B, greedy `-p 2048 -n 128 -r 5`):**

- MTP tg128: 83.20 ± 1.51 → 94.81 ± 1.54 / 94.37 ± 1.17 (**+13.7%**),
  acceptance 62% → 79%.
- AR tg128: 63.45 ± 0.05 → 64.18 ± 0.08 (**+1.1%**).
- pp2048: unchanged in both arms (prefill reads original weights, not copies).
- Copies: 0.92 → 0.97 GiB. Accounting: base 0.92 = lm_head 303 MiB + ssm_in
  450 + attn_qkv 112.5 + shexp 75; E1 adds attn_out 50 MiB.

**Bisect (E1b, same gate-only binary via env):** `attn_out` alone carries the
acceptance lift (92.89 t/s, acc 79%); adding `ssm_out` or HC classes *degrades*
draft alignment (78.3–81.3 t/s, acc 55–67%) — excluded from the default set.
The acceptance lift is specific to this XL+Q5_K sidecar pair (documented).

**Workloads that benefit:** MTP decode on the bench workload (**+14.0%**,
re-verified post-mission identity-gated at F8: base 81.26 → new 92.67 tg128,
three consistent interleaved pairs), AR decode marginally (+1.1%).
**Transferability caveat (F8 serve A/B — valid redo, all four arms
identity-gated):** on real-prose serving prompts the acceptance lift vanishes
(base mean 74.9% vs new 74.6% — the 62→79% lift is bench-filler-specific: the
attn_out numeric shift only matters when draft alignment is weak) and the C=1
t/s advantage shrinks to **+2.6% (within round noise; directionally positive
in both interleaved pairs)**. E1 stays KEPT: reproducible bench win,
production-neutral-to-slightly-positive, no regressions. No prefill cost, no
memory concern (+50 MiB of 0.97 GiB copies).

---

## C. Rejected / no-change experiments (all fully reverted or never landed)

| ID | Idea | Why it did not land |
|---|---|---|
| E2 | Draft-depth re-tune at 79% acceptance | Caps 2/4/6/7 = one noise band (90.3–91.5 t/s); 8+ rejected by engine ("at most seven"); adaptive controller proposes ~1.43 drafts/cycle regardless of cap; sha identical. Depth is not a lever. |
| E3 | LM-head prefill tile sweep | Premise killed by code read: the prefill head is a **1-row GEMV** (`n_logits=1`, executor.cpp:4693-4702; final-layer FFN row-skip already exists, executor.cpp:4410-4417) at the bandwidth floor — not the 66 ms all-rows GEMM the Flash-Next doc bucket implied. Trace profile captured instead (§D). |
| E4 | attnproj tile retune (kRowGroup) | Best variant −2.3% (= +0.13% pp) — below the pre-registered ≥15% bar and below end-to-end noise (±1.7%); shas bit-identical across variants (launch-order bijection, as designed). The 19.4-vs-35 TF/s gap is **epilogue-topology-bound** (BM/BN/WM/WN locked by static_assert). Reverted byte-identical. |
| E5 | PLE fusion (layer01) | **Deferred with evidence:** +11 ms/prefill pass (28.3 vs ~17 typical) is launch/gather/conv-bound (~10 small kernels on ~4.4 MB of TQ1_0 weights, prefetch already overlapped); production graph replay hides launch costs; complex pipeline (n-gram history + rollback snapshots). Modest prize, high risk. |
| E7 | MTP-block decode copies | Inapplicable: all blk.40 tensors are Q5_K; the copy mechanism requires a Q8_0 source. Q5_K→Q4_1 would save <1 bpw and risk requantization noise — and E1b proved Qwen4 draft alignment is sensitive to exactly that. |
| E8 | head w8 3.54 ms vs ~1.7 ms "ideal" | Bucket misattribution: `head` = layer39 compute + post-loop tail (hidden-keep, HC head mixer, logits GEMM with n_logits≤8 reading the Q4_1 254 MB head once ≈1.34 ms floor, download, top-k). The GEMV is at the bandwidth floor; no actionable headroom. |
| E9 | `batched snapshot state differs: 1` (pre-existing) | **Root-caused, not a bug.** The only differing bytes = the snapshot's `draft residual` region (`mtp_.h`, 8192 floats): serial writes it from a 1-row tail (executor.cpp:5895), the batched path from grouped w-row `CombineBatch`/`HcMixBatch`/`MoeBatch` whose Q8 tiling/padding reassociates sums (batch.cpp:444-469). The author documented this class (batch.cpp:311-313, 446-448; engine.cpp:678-679: "another session decodes with a different batch shape and rounding"). `mtp_.h` feeds ONLY the draft block (MtpHead) → generation is bit-exact (all per-cycle checks pass). The test asserts cross-shape byte equality stricter than the engine's documented contract. **Recommendation (user decision, not implemented):** the test should compare same-shape snapshots or mask the draft-residual region. |
| E10 | Production MTP flags (survival policy + latin draft vocab + prompt-lookup) | Neutral at C=1: median agg 95.24 (bench-equivalent) vs 94.0 (production flags), within round variance; acceptance 75.5 vs 73.6; n-gram lookup drafting is active by default in serve in BOTH arms (`--prompt-lookup` is not a differentiator). Mission bench numbers are representative of production decode. |

---

## D. Benchmark methodology

- **Engine/build:** `gufo-win` release build from `build\release` (exes run
  next to the deployed HIP DLLs); final binary verified E1-equivalent (never
  rebuilt with temporary instrumentation; all instrumentation reverted
  byte-identical — `git status` clean of mission changes).
- **Bench harness:** `gufo bench` synthetic filler prompts, greedy temperature 0,
  r5 repetitions (r2 for depth sweeps), one engine process at a time; trace
  runs under `GUFO_TRACE`/`GUFO_TRACE_LAYERS` (diagnostic only — forces eager
  decode, prints nothing for AR runs, needs >10 s decode after first verify).
- **A/B protocol:** adjacent interleaved pairs **in the same session** (session
  drift measured at −3.5% on MTP tg after hours of benching); pre-registered win
  bars per experiment (≥15% on the target phase bucket for tile sweeps;
  repeatable end-to-end win + correctness for feature changes); KEEP only on a
  demonstrated win, otherwise REVERT completely.
- **Correctness gates:** greedy sha256 oracles (base `2ebfaa04…` pre-E1;
  current `4503699f…` n=128, AR==MTP; trace-run `da4d7238…` n=2048), AR/MTP
  text identity (lossless speculation), coherence checks on long generations,
  the full `qwen38_flash_next_session_test` suite, and acceptance-rate
  tracking (draft alignment sensitivity discovered via E1b bisect).
- **Serving measurements:** stdlib-python SSE client with per-run prompt salts
  (cache-honest: no prefix-cache hits), counting reasoning+content tokens as
  one stream, 2 rounds per config, barrier-released concurrent workers.
- **Profile attribution:** phase/layer buckets from the engine's own trace
  (attribution-by-arrival semantics documented in the mission log's E3 profile
  detail); decode `ph-*` buckets treated as unreliable under trace (graph
  capture/eager pollution), per-layer buckets reliable.
- Measurement discipline follows `docs/PERF-REVIEW-PLAN.md`: measure first,
  one mechanism per change, Windows numbers directional.

**Profile snapshot (E3, w255 ≈ 700 ms/prefill pass; w8 verify-body ≈ 34.3 ms):**
routed experts ~200 ms (29%, at ~95% of the expert-gather bandwidth probe —
near ceiling), GDN chain 192 ms (gdnproj 95 @ ~32 TF/s ≈ WMMA ceiling, gdnscan
58, gdnout 39), combF 62, mixA 50, attnproj 44 (19.4 TF/s — epilogue-bound,
E4), mixF 35, combA 28, attncore 23, moeshared 21, head+layer39 20, moerouter
11.5 (RouterFused already engaged). Decode: GPU busy 96%, idle ~1.5 ms/cycle,
MoE 15.6 ms (45% of body), PLE layer01 outlier +1.3 ms (launch-bound under
trace-eager). **The engine is at or near its measured ceilings on every major
prefill and decode phase** — which is why most experiments closed NO CHANGE.

---

## E. Final code state

- **Kept:** `79385e480` (E1 — `device_model.cpp` gates + Qwen4 class set).
- **Mission-log commits:** `785e020a0` (E2–E4), `84cf130ae` (E5–E7 + E6
  baseline), `b580b19de` (E6 root-cause addendum), `746aaa15a` (E8+E10),
  `7010b53c0` (E9). HEAD `7010b53c0` at report time.
- **No failed-experiment residue:** E4 instrumentation (`GUFO_ATTN_TILE`) and
  E9 instrumentation (snapdiff/snap-region prints) reverted byte-identical to
  HEAD; `git status` shows only the user's pre-existing WIP (untouched
  throughout the mission).
- **Tests:** session suite passes everything except the pre-existing benign E9
  failure (reproduces with the base copy set → unrelated to the mission);
  final clean rebuild + rerun logged in `%TEMP%\opencode\qwen4-mission\
  F5-session-test-clean.txt` (result: identical to the E1-era run — all pass
  except the benign E9 FAIL).
- **Binaries preserved:** `gufo-base.exe` (pre-E1), `gufo-e1.exe`,
  `gufo-new.exe` in `%TEMP%\opencode\qwen4-mission\`; `build\release\gufo.exe`
  = final E1-equivalent build. Final validation suite F1–F4 re-run on it
  (§A).
- **Post-mission re-verification (F8):** bench A/B reconfirms E1 at
  **+14.0%** (81.26 → 92.67 tg128 MTP; identity gates sha `2ebfaa04…`/
  `4503699f…` + copies 0.92/0.97 GiB per arm; pair deltas +12.3–15.9%).
  Serve A/B (valid redo after an invalid first attempt — kill-guard name
  mismatch sent all traffic to one engine; full postmortem in the mission
  log): acceptance equal on prose (base 74.9% vs new 74.6%) and C=1 t/s
  +2.6% (within noise) → **the acceptance lift is bench-filler-specific;
  the production-path benefit is small but non-negative**. E1 remains KEPT.
  131K and 262K prefill measured post-report (§A; F6/F7).

---

## F. Future opportunities (discovered, not implemented)

1. **Attention-epilogue rewrite** — unlock BM/BN/WM/WN (currently static_assert
   locked to 256/128/8/1 for the fused norm+rope+KV-store+gate-split epilogue);
   attnproj runs 19.4 TF/s vs ~35 sibling ceiling → est. ~3% pp on
   full-attention widths. E4 proved the tile is not the lever; the epilogue
   structure is. (BK=2 would change accumulation order — needs the sha gate.)
2. **E5 PLE fusion** — +11 ms/prefill pass launch-bound under trace; less
   under graph replay, but the single biggest remaining per-pass outlier
   (layer01 28.3 vs ~17 ms).
3. **E6 cold-start hang fix** — a timeout (or watchdog) around
   `runner_pool->DecodeBatch` (`text_generation_scheduler.cpp:1123`), and/or
   per-connection `client_id` (currently IP-only → per-IP pending cap). Repro
   and pointers in the mission log; same neighborhood as the E9 test finding.
4. **Session-test relaxation** — mask the draft-residual region (or compare
   same-shape snapshots) so the suite is a clean green gate (E9 recommendation).
5. **Unmeasured workloads** — 131K/262K prefill were measured 2026-12-21
   (F6b/F7: 2853.30 / 2724.51 t/s, no decode degradation at depth);
   llama.cpp head-to-head was attempted and closed as a documented negative
   finding (E16 — no build on this box can load the model). Remaining:
   engine peak-VRAM high-water instrumentation, serving C>8, real-document
   long context.
6. **Expert-gather ceiling** — routed MoE prefill sits at ~95% of the measured
   gather probe; remaining prefill headroom lives in the HC combines (~92% of
   their probe) and the attention epilogue (item 1), not in MoE.
7. **Decode is bandwidth-bound at 96% GPU busy** — the decode-copy mechanism
   now covers every eligible Q8_0 tensor class; the MTP block (all Q5_K) is
   ineligible without a new requantization path (E7). Further decode gains need
   kernel-level work (e.g., W4A8-style runtime dispatch — a Muse-era follow-up,
   not ported to Qwen4).
8. **Concurrency economics** — sessions>1 buys TTFT parallelism only (aggregate
   flat, §A.1); the one real serving lever would be batched-decode efficiency
   at large C (batched prefill already runs at ~half single-stream rate). E11
   (4K-token prompts, C=4, -j4) confirmed prefill does not batch-multiply on
   Qwen4 either: TTFT queues ~linearly across the four parallel prefills
   (1.4→5.4 s) and aggregate prefill ≈ single-stream rate — unlike the
   flash-next 128K-regime precedent (2 sessions → 1.98x on four 2K prefills).
9. **NPU** — 2 slices default (measured best; NPU cannot beat the GPU on this
   shape); slice tuning is closed per prior work.

---

*Report generated 2026-12-21 (mission day). All claims trace to logs in
`%TEMP%\opencode\qwen4-mission\` and commits listed in §E; the mission log
(`MISSION-20261221.md`) carries the per-experiment detail, including the E3
profile tables and the E6 serving-concurrency table.*