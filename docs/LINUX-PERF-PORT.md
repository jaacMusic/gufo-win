# Linux → Windows performance port plan

Status of upstream performance work that can be ported to this Windows engine.
Read this first when resuming the task; update the checkboxes as items land.

When the user says "review to see if there are new items we can port", it means:
fetch <https://github.com/gufo-org/gufo> main, diff against the last sweep point
below, and triage only fixes and performance work applicable to this fork.
Boundaries for every tracked repo live in [REVIEW-SOURCES.md](REVIEW-SOURCES.md);
read the **Closed — do not re-review** table in
[REVIEW-20261210c.md](REVIEW-20261210c.md) first so no verdict is derived twice.

Open ports from the 2026-12-10 (c) sweep, highest first: #1876 (take with
#1814), #1894, #1872 (Qwen4 non-English draft groups), #1855 (new runner
capability, not a port). Already taken: prefill shortest-remaining-first with
aging (#1861, ported 2026-12-17 - short-request TTFT ~3x, aggregate +4.6%);
hipBLASLt plan/enqueue races (#1865 + #1899) - see the port entries at the end
of this file.

No plan-mode restrictions apply now. Measure every kernel change with the same
TheRock ROCm 10.0.0 / clang 23 toolchain used for the Windows build.

## Port strategy

The main goal when porting ideas from other repos is improving prefill,
decode, and TTFT speed, and fixes (user directive, 2026-12-10). Rank every
candidate by its measured or argued effect on those three; features, docs,
CI, and other-hardware work are out of scope unless they unblock one of
them.

This engine is a fork that cherry-picks changes instead of tracking upstream
(or any other repo) commit-for-commit. Only changes that give this engine a
concrete benefit are ported: a measured performance win, or a fix for a bug
we actually hit. Features with no local use, hardware support for other
GPUs, and speculative cleanup are skipped. Anything ported must pass the
usual gates (targeted test, bit-identity vs the pre-change binary where
feasible, A/B bench for perf claims) and is recorded in a dated section
below. The fork deliberately lags upstream main; a port whose diff depends
on upstream infrastructure we do not have is rejected as too costly until
that trade-off is revisited explicitly.

## Sources

- Upstream: <https://github.com/gufo-org/gufo>
- Review clone: `%TEMP%\opencode\gufo-upstream` (bare clone works; fetch +
  `git show <sha>`). Last swept upstream `f6346864` (2026-11-18) on 2026-11-18:
  no new upstream commits since `8c332a02`; open-PR triage in the 2026-11-18
  section below (893 rejected: 960-commit infrastructure gap),
  see "Upstream sweep 2026-10-30"
- Local base: upstream `fee9d2a` (PR #314 fix)
- Local Windows HEAD at review: `c85aada`
- Local fork already has Windows-specific work in
  [WINDOWS.md](WINDOWS.md): copy kernels, recorded rollback, flag waits,
  fast sampling, fused HC down, hot-first upload, and 128 n-gram readers.
- Every reviewed or compared repository, with its URL and review record:
  [REVIEW-SOURCES.md](REVIEW-SOURCES.md).

If the review clone is gone:

```powershell
git clone https://github.com/gufo-org/gufo %TEMP%\opencode\gufo-linux
```

Inspect a commit with:

```powershell
git -C %TEMP%\opencode\gufo-linux show <sha> -- <path>
```

Do **not** cherry-pick large upstream commits blindly. The fork has diverged in
`qwen38_flash_next/kernels/rocm/{kernels.hip.cpp,executor.cpp}` and
`qwen38_flash_next/engine.cpp`; adapt the changes and keep local behavior.

## Goal and published target

The user's target is the upstream Flash-Next table in
`docs/models/qwen3.8-flash-next/BENCHMARKS.md` (upstream `fec4759d`,
October 18 2026), measured on the same gfx1151 host with the same
`UD-Q4_K_XL` target and shared-Q8_0 MTP sidecar. Current local numbers
(fork `c85aada` + Tier 1, `gufo bench`, one to two repetitions):

| metric | upstream | local | local/upstream |
| --- | ---: | ---: | ---: |
| pp2048, depth 0, AR | 1801.01 tok/s | 1669.74 (2026-10-31, HEAD `1aa23815` build) | 93% |
| pp2048, depth 32K, AR | 1672.60 | 1457.91 (2026-10-31, same build) | 87% |
| tg128, depth 0, AR | 28.29 | 35.54 (2026-10-31, same build) | 126% |
| tg128, depth 32K, AR | 28.18 | 32.28 (2026-10-31, same build) | 115% |
| tg128, depth 0, MTP mixed text | 35.79 | 37.10 | 104% |
| tg128, depth 0, MTP repetitive text | 116.93 | 94.4 (93.1/95.6, 2 runs, 2026-10-31) | 81% (not a gap: stock v0.24.0 = 61-63.5 on the same prompt) |
| load to ready, MTP, 262144 ctx | 16.42 s | 34.8-36.7 s (131072 ctx) | ~45% |

All AR cells remeasured 2026-10-31 on one binary (`gufo bench --n-prompt 2048
--n-gen 128 --n-depth 0,32768 --repetitions 2 --temperature 0`, engine idle,
39.3 s model load). Decode now exceeds the upstream AR numbers; the MTP
mixed-text cell still dates from `c85aada` + Tier 1.

Two clarifications that keep the comparison honest:

- The published 116.93 tok/s is the *repetitive* prompt column, where MTP
  drafts are almost always accepted. The comparable mixed-text column is
  35.79 tok/s, and the local MTP decode already matches it. The repetitive
  cell was measured 2026-10-31 with a counting prompt (`gufo prompt`, greedy,
  128 tokens, 91% draft acceptance, 93.1/95.6 tok/s over two runs) — a local
  substitute, since upstream's corpus is an external suite not in this repo
  and `gufo bench` has no mixed/repetitive switch (its own corpus
  over-accepts: MTP tg128 measures 67.2 tok/s there). Like-for-like A/B
  (2026-10-31, engine idle, identical counting prompt and weights): the stock
  upstream v0.24.0 Windows binary generates the same 128 tokens at
  61.0-63.5 tok/s (three runs, one 25.4 outlier discarded; 103-105 of ~120
  drafts accepted) against this fork's 93.1-95.6, so the published 116.93 is
  a corpus/host artifact, not a code gap — the fork decodes this prompt ~1.5x
  faster than the stock binary on this machine. Cell closed as not a gap.
- Upstream loading is Linux page-cache friendly and measured with MTP at
  context 262144; local loading includes Windows file-system behavior. The
  weight loader source is otherwise identical, so loading is an I/O-path
  investigation, not a kernel port. Measured 2026-10-31: the model NVMe
  sustains 1.57 GiB/s single-stream, and the 34.8 s warm load moves ~104 GiB
  at ~3.0 GiB/s aggregate across the 16 parallel readers, i.e. the loader
  already outruns single-stream disk and the gap to upstream's 16.42 s is the
  host's storage, not the read path. Upstream #708 (device-resident weights)
  does not apply either: the Flash-Next loader hipMallocs every tensor.

So the real code gap is **prefill (7% at depth 0, 13% at 32K depth, per the
2026-10-31 remeasure above)**; decode exceeds upstream and loading
is an I/O question. That ordering drives the work below.

The smaller-quant prefill lever is rejected (measured 2026-10-31, engine
idle, same bench protocol): `UD-IQ4_XS` prefill runs 1001.57 ± 20 tok/s at
depth 0 and 924.69 ± 0.5 at depth 32K — about 40% *below* `UD-Q4_K_XL`
(1669.74 / 1457.91) on the same binary, because the IQ4 expert dequant path
misses the Q4 WMMA rates (also unqualified on Windows per README). Prefill
is weight-traffic-bound at the probe ceiling, so no local lever closes the
7-13% gap; it would need upstream IQ4 kernel work.

## Status key

- `[ ]` not started
- `[~]` in progress
- `[x]` landed and measured
- `[-]` rejected; do not port

---

## Patch acceptance criteria

Every port must be judged on all five, not just throughput:

- **Prefill**: pp16/pp64/pp2048 and long-context pp must not regress.
- **Decoding**: tg at depth 0 and 32K, single session and 4 sessions.
- **Loading**: model load time must not get worse; a win here counts.
- **RAM**: peak host/VRAM must not grow without a stated reason; this host has
  one 96 GB carve, so memory is a first-class constraint.
- **Quality**: outputs/logits bit-identical, or bit-identical up to the
  documented FP reassociation where upstream did the same. No sampling,
  draft-vocabulary or precision change that could make the model dumber,
  unless the user explicitly asks for it.

If a change improves one and regresses another, record both numbers and decide
explicitly; do not claim the win alone.

## Tier 1 — same compiler, low risk, do first

### [x] #459 — keep prefill GEMMs spill-free on clang 23

Upstream: `f17e37b`. Upstream Linux measurements: Qwen27B Q8 pp2048
**291 → 464 tok/s**, pp64 **112 → 308**, Q4 pp64 **230 → 335** without the
fix. This is likely the largest Qwen27B prefill win on Windows because the
Windows build also uses clang 23.

Changes:

- `src/models/qwen/hip/kernels/prefill_quant_gemm.hip` around line 561:
  replace `#pragma unroll` with `#pragma unroll(BK <= 2 ? BK : 1)` and add
  `__builtin_amdgcn_sched_barrier(0);` after each K block.
- `src/models/qwen/hip/kernels/prefill_quant_gemm.hpp` around line 388:
  same unroll pragma.
- `src/models/qwen/CMakeLists.txt`: add `-fno-slp-vectorize` to
  `prefill_quant_gemm.hip` and `prefill_quant_wave64.hip`.
- `src/models/qwen38_flash_next/kernels/rocm/kernels.hip.cpp` around line 3887:
  replace the runtime-index `code_cache` select in `RoutedF16GEMMKernel` with
  the four masked blends from upstream. Also check the Q8_0 path.

Windows fit: pure HIP/CMake. `__builtin_amdgcn_sched_barrier` and
`-fno-slp-vectorize` are supported by TheRock clang 23. No OS APIs.

Acceptance: outputs/logits bit-identical; Qwen27B pp16/pp64/pp2048 improve.

Windows result: landed (`prefill_quant_gemm.{hip,hpp}`, `qwen/CMakeLists.txt`,
`kernels.hip.cpp`). Flash-Next pp16/pp64/pp2048 unchanged within noise
(134.80/347.31/1438.95 vs 135.41/351.15/1419.66 tok/s, one run each, A/B
binaries `gufo-tier1.exe`/`gufo-baseline.exe`). Greedy generation byte-identical
(seed 42, 32 tokens) and `--validate-prefill 64` identical
(rmse 0.37, cosine 0.99). No Qwen27B GGUF on this host, so the headline
291→464 tok/s case is unmeasured. `#pragma unroll(BK <= 2 ? BK : 1)` raises a
harmless `-Wcuda-compat` warning on clang 23, matching upstream.

### [x] #481 — unroll Qwen-Image fused-attention value halves

Upstream: `b2438a4`. clang 23 `FusedAttention<false>` is **12.3% slower**
without it; denoise is **4% slower**.

Change: `src/models/qwen_image_21/hip/attention.hip` around line 149, add
`#pragma unroll` before `for (int half = 0; half < 2; half++)`.

Windows fit: pragma only. Acceptance: denoise output identical, faster.

Windows result: landed. Not measured: no Qwen-Image denoise A/B was run; the
change is a single pragma on an existing loop, and Qwen-Image weights are
present if a follow-up measurement is wanted.

### [x] #482 — keep DeepSeek 8-row IQ2 tiles out of scratch

Upstream: `e9b0f0b`. Tile kernel **9–10% faster**; pp8–pp24 **1.7–2.0%**
faster.

Changes:

- `src/models/deepseek_v4_flash/kernels/rocm/detail/ds4_rocm_iq2_gate.hip.hpp`
  around lines 163 and 178: unroll the 8-pair loops with constant indices.
- `src/models/deepseek_v4_flash/kernels/rocm/detail/ds4_rocm_norm.hip.hpp`
  line 15: add `__launch_bounds__(256)` to
  `rms_norm_plain_regs_kernel`.
- `ds4_rocm_moe.hip.hpp`: apply the matching 8-row tile-loop change.

Windows fit: pure HIP. Acceptance: bit-identical logits, faster pp8–pp24.

Windows result: landed in all three detail headers (unrolled 8-pair gate loops
with fused FMA, `__launch_bounds__(256)` norm, three MoE tile kernels). Compiled
clean for gfx1151 (only the pre-existing `ds4_rocm_indexer_topk` pass-failed
warning). **Not measured**: no DeepSeek V4 Flash weights on this host, so the
9–10% tile win and 1.7–2.0% pp8–pp24 win are unverified locally.

### [x] #633 fragment — prepare hipBLASLt indexer plans before readiness

Upstream: `1f97092`. Removes roughly **100 ms** from the first Flash-Next
prompt.

Changes:

- `src/models/qwen38_flash_next/kernels/rocm/blaslt.cpp`: add `Prepare()`,
  reusing the exact-shape `FindPlan`/`MakePlan` path and the `OwnF16` shortcut.
- `blaslt.hpp`: declare it.
- `executor.cpp` in `Executor::Create`: prepare the indexer K/Q plans before
  returning, before readiness.

Windows fit: pure HIP/host. No component cache needed. Do not take the rest of
#633; it depends on Linux page pinning.

Acceptance: first-prompt latency drops; plans still exact-shape.

---

## Tier 2 — decode wins

### [x] #613 — copy repeated context into MTP drafts (prompt lookup)

Implemented in the fork before upstream (`5936051`): `prompt_lookup.hpp`
(greedy/sampled gates, resume-after-edit, snapshot state), engine/CLI/serve
wiring, tests. Upstream `8497711` is the follow-up of this work. Remaining
delta: upstream defaults it on for single-session MTP; the fork now does too
(`engine.hpp`, `prompt.hpp`, both `serve` parsers), so `--prompt-lookup` is an
off switch only. Upstream Linux measurements:

- rewrite/copy agent requests: **+40–46% decode** (e.g. 69.8 → 99.6 tok/s)
- 25k follow-up aggregate case: **+27%**
- prose: ~0%
- some sampled extraction cases: **−5%**

Local state: older `prompt_lookup.hpp` using `std::unordered_map`, now
`ModelOptions::prompt_lookup = true` in `engine.hpp`. Upstream replaces the
header with a 315-line flat open-addressing implementation and resume-after-edit
logic.

Measured after the default flip (2026-10-25, `gufo bench`, MTP with the
shared-Q8_0 draft, synthetic repetition prompt): tg128 d32768 80.24 → 99.29
tok/s (stock 0.24.0: 98.43), d0 58.81 → 60.49 (stock 35.51), d16384 56.13 →
56.93 (stock 78.40; that row's greedy trajectory differs from stock's, so its
lookup matches are rarer).

Changes:

- Replace `src/models/qwen38_flash_next/prompt_lookup.hpp`.
- Port the engine wiring in `engine.cpp` / `engine.hpp`: default for
  single-session MTP, state saved in snapshots, accepted-copy accounting in the
  MTP length controller.
- Bump `Session::kSnapshotPayloadVersion` (local is 14) and invalidate old
  snapshots/continuation caches.
- Optional: expose the lookup counters in `/metrics`.

Windows fit: pure host code. Good fit.

Acceptance: greedy output byte-identical; copy-heavy requests faster; prose not
slower; sampled extraction not regressed.

Upstream: `cc5f405` + `41d9346`. Drops the plain-greedy gate:
`MtpDraftSubsetAllowed` becomes `sampled || sessions == 1 || occupancy == 1
|| planned_batch`. Greedy requests with penalties/constraints, and greedy
requests decoding alone in a multi-session server, now draft through the
small head instead of the full projection. Signature swaps the `plain_greedy`
bool for an `occupancy` count.

### [x] #603 — score MTP drafts over the request vocabulary

Upstream: `51a8b00`. Upstream Linux measurements: **+13% coding-agent replay**,
**+16% everyday prompts**, **+5% across ten languages**, greedy bit-identical.

Ported via `git cherry-pick -n 51a8b00` + hand merge. Dropped as N/A in the
fork: grammar `constraint` term in the `unmodified` check (fork sampler has no
constraints), `continuation_hooks.hpp`/`ContinuationHooks` member and include
(fork deleted the adapter; upstream commit itself only moved the lines), the
`src/core/hip/managed_alloc.hpp` include in batch.cpp (no such file in fork;
unused there), and upstream's duplicate `PenalizedArgmax` (fork already has it).
Kept: `draft_vocab.hpp`, `SetDraftVocab`/`AppendDraftRows`/`ClearDraftRows`,
`MaskDraftLogits`/`GatherDraftLogits`/`RemapDraftIds` kernels, `MtpOutput`
`kv_only`/`draft_subset`, `kMtpDraftExtraRows` device draft table,
`small_head_cycles` stat, `kSnapshotPayloadVersion` 15→17, adaptive draft
length. Test files (`session_test.cpp`, `CMakeLists.txt`, new
`draft_vocab_test.cpp`) taken from upstream — Linux CI is their executor.
Caution: a botched conflict splice had flattened `kernels.hip.cpp` to one line;
restored from HEAD and re-inserted the three kernels by hand.

Gates (UD-Q4_K_XL, 4-shard, interleaved A/B vs stash-rebuilt baseline):
- `--validate-prefill 64`: rmse 0.31 / cosine 0.99 / max 1.57 — unchanged from
  baseline.
- Greedy haiku (40 tok) and sampled prompt (80 tok, `-t 0.8 -s 7`):
  byte-identical.
- Perf: d0 pp2048 1632/1636, tg256 29.25/29.11; d32768 tg256 26.72/26.57 —
  neutral, as predicted at line 945 (fork's Latin vocab split already captured
  the bulk of the win). The port's value here is parity with upstream
  (#660 wave64 verification builds on it) and the non-Latin fallback path.

### [x] #518 — faster Flash-Next decode kernels

Upstream: `7e4621c`. **+6–7% single-session decode**, **+4% with 2–4
sessions**, prefill unchanged, bit-identical. Fifteen small changes: fused Q8_1
producers, DPP `row_xmask` / `v_permlanex16` instead of `__shfl_xor`, MoE
grouping, batched attention loads, vector loads.

Local state: `kernels.hip.cpp` has diverged (141/47 lines vs base) and the fork
already has some decode work. Port selectively, change by change; do not
cherry-pick the whole commit.

Windows fit: pure HIP. No new switches.

Acceptance: bit-identical outputs; measure tg at d0/32K, single and 4 sessions.

Windows port log (complete; the batched attention loads and
`RmsNormCachedKernel` were dropped after measurement, see below):

- [x] Stage 1, all eight `mmq/*` files (`3db41ed`): a three-way merge against
  `7e4621c^` (base) and `7e4621c` (theirs) is clean for every file once the
  blobs' LF is matched to the working tree's CRLF; the result is byte-equal to
  upstream's post-state for those files. Brings `q4_K_scale_pair` (both Q4_K
  block-scale packings formed before the select, so the third word's load is
  no longer sunk behind a divergent branch), the Q8_1-by-expert producer,
  `mul_mat_vec_moe_dispatch` `dst_slots`, `mmvq_moe_group_ints`,
  `qfn_mmq_moe_gated_vec_preq` and the IQ3_S/IQ4_XS/IQ4_NL MoE types. The
  producer and `preq` entry points stay unused until stage 3 wires the
  executor; the reachable part is the Q4_K scale read plus the common/MMVQ
  helpers. Bit-identical: haiku, 1,951-token greedy prompt and
  `--validate-prefill 64` (rmse 0.39, cosine 0.99, max 1.88) all match
  `gufo-622-lists`. Interleaved `-p 2048 -n 16 -d 0,32768 -r 2`: tg16 d0
  28.19/28.20 -> 28.22/28.30, tg16 d32K 25.89/26.03 -> 26.15/26.18 (+0.8%),
  pp2048 d0 1745.67/1733.04 -> 1735.43/1729.14 (noise). Kept.
- [x] Stage 2a (`d3bd5d0`): the top-of-file decode helpers plus every
  `__shfl_xor` in `kernels.hip.cpp` (22 sites: `WaveSum`, `BlockSum`,
  `BlockMax`, the quantize kernels' `max_abs` scans, `GdnKernel`,
  `GdnEpilogueKernel`, `SelectMarkKernel`, `RouterTopKKernel`, the argmax
  reduction) switched to the DPP `XorLane` transport, and the now-needed
  pieces of the same hunk added for stage 3: `Q8_1Block`, `Materialize`,
  `QuantizeQ8_1Lane` and the `unsigned`/`float` `XorLane` overloads. Only a
  register move replaces the LDS crossbar round trip; the lane pattern is
  unchanged, so every reduction is bitwise. Bit-identical: haiku,
  1,951-token greedy prompt (only the `[Model Load]` line differs) and
  `--validate-prefill 64` (rmse 0.39, cosine 0.99, max 1.88) all match
  `gufo-622-lists`. Interleaved `-p 2048 -n 16 -d 0,32768 -r 2` against the
  stage 1 binary: tg16 d0 28.48/28.47 -> 28.56/28.52 (+0.2%), tg16 d32K
  26.15/26.08 -> 26.54/26.51 (+1.4%), pp2048 d0 1742.19/1716.73 ->
  1726.39/1724.55 (noise), pp2048 d32K 1572.79/1565.14 -> 1576.84/1570.90
  (+0.3%). Kept.
- [x] Stage 2b (`45f9194`): `HcMixEpilogueKernel` is now templated on
  `kStreams` with the model's four-stream shape launched as `<4>` (every
  stream read issued up front, the inject weights cached before the `mixed`
  store, the sums still running stream by stream in order) and gains the
  optional `mixed_q8` output that stage 3 will fill; `SmallGemmKernel` loads
  a lane's steps `kSteps` at a time (4 at `tokens <= 2`, else 2) and takes an
  unchecked `float4` row path (`kWhole`) for F32 rows whose length is a whole
  number of passes, still adding a fresh four-product `dot` to `acc` per step
  — the first cut folded `acc` into one `fma` chain, which groups the sum
  differently from the checked path and was rewritten before the slice
  passed. Bit-identical: haiku, 1,951-token greedy prompt (only the
  `[Model Load]` line differs) and `--validate-prefill 64` (rmse 0.39,
  cosine 0.99, max 1.88). Interleaved `-p 2048 -n 16 -d 0,32768 -r 2`
  against the stage 2a binary: tg16 d0 28.57/28.56 -> 29.08/29.13 (+1.9%),
  tg16 d32K 26.40/26.54 -> 27.02/27.04 (+2.1%), pp2048 d0 1739.34/1724.79 ->
  1732.28/1729.55, pp2048 d32K 1578.20/1571.42 -> 1579.38/1570.15 (both
  noise). Kept.
- Stage 2b dropped two pieces after measurement:
  `RmsNormCachedKernel<10>/<40>` (every element and gamma lane loaded into
  registers before the sum) was bit-identical but moved nothing: tg16 d0
  29.14/29.13 and d32K 27.05/27.00 with it off versus 29.08/29.13 and
  27.02/27.04 with it on, while pp2048 d0 read 1742.60/1722.30 with it off
  and 1731.87/1717.17 with it on (about 0.4-0.7% lower in both rounds); the
  kernel and its dispatch were deleted. The batched attention loads
  (`load_batch` over `kBatch = 8` keys, clamping empty lanes instead of
  skipping their row) failed bit-identity: `--validate-prefill 64` gave rmse
  0.36 against the expected 0.39 and both text gates diverged. Reverting only
  the attention hunks restored all three gates, so the batch itself is the
  cause; the arithmetic it feeds (`acc[g][x] += w[g] * vv[x]` over an
  unrolled eight-key loop) is the only place whose reassociation exposure
  changes, and pinning it would need a per-element barrier. Reverted; the
  hunk stays unported. The remaining vector-load hunks were part of that
  batch.
- [x] Stage 3 (`5b67756`): the executor fused Q8_1 producers. `HcCombineQ8_1`
  writes the norm's unpadded Q8_1 rows out of the combine; the plain
  `HcMixEpilogue` writes `mixed`'s rows (the `mixed_q8` output stage 2b
  reserved); `GdnEpilogueKernel` writes the F32 ssm rows' rows (new trailing
  `out_q8_1`, used only when neither `out_q8` nor `out_half` takes the row);
  and `SigmoidMulQ8_1` writes the gated attention output's rows. The executor
  keeps those rows in `xn_q8_ready_` / `mixed_q8_ready_` (`ReadyRows`: source
  pointer, rows, width, dropped at every `Forward`/`MtpForward` entry and
  wherever the producer's source buffer is rewritten) and `Quantize` returns
  them instead of launching; `GatedExperts` feeds them to the stage 1
  `qfn_mmq_moe_gated_vec_preq`, and `ssm_out`/`attn_out` read them through the
  `Dense(Q8Input)` overload. Each producer writes exactly what
  `qfn_mmq_quantize_q8_1` would for one 32-lane block per wave, so the rows are
  byte-identical. Bit-identical: haiku, 1,951-token greedy prompt (only the
  `[Model Load]` line differs) and `--validate-prefill 64` (rmse 0.39,
  cosine 0.99, max 1.88). Interleaved `-p 2048 -n 16 -d 0,32768 -r 2` against
  the stage 2b binary: tg16 d0 29.08/29.10 -> 29.20/29.21 (+0.4%), tg16 d32K
  26.89/26.99 -> 27.17/27.12 (+0.8%), pp2048 d0 1750.41/1733.41 ->
  1734.32/1719.41 and pp2048 d32K 1581.38/1572.44 -> 1575.87/1565.95 (both
  noise, and prefill takes none of these paths); `-d 131072`: tg16
  24.50/24.49 -> 24.67/24.61 (+0.7%), pp2048 1458.57/1448.29 ->
  1462.63/1459.53. That is the whole win: the saved work is four quantize
  launches per layer (xn, mixed, ssm output, attention output) plus the MoE
  reuse, a few microseconds a step, not upstream's +6-7%, which covers all
  fifteen changes including the batched attention loads and `RmsNormCached`
  this fork could not keep. Kept.
- Stage 3 dropped `SiluScaleQ8_1` and the `lo` rows after measurement. The
  decode-size `fused_hc_down` GEMV already writes the SiluScale'd `lo`, so
  taking the Q8_1 route there means replacing that fused launch with an
  unfused down GEMV plus `SiluScaleQ8_1`: the same three launches as before
  (down, quantize, up) with the quantize merely moved into the silu pass. With
  the producer, tg16 read 29.23 d0 / 27.11 d32K; without it (fused launch
  kept, as this tree already had it) 29.19 / 27.07, inside the run spread, so
  the smaller change stayed and the kernel, its wrapper, the declaration and
  the `lo_q8_1` scratch allocation were removed.
- `git merge-file` against base `fee9d2a` (fork HEAD `c85aada`, upstream `7e4621c`)
  over the commit's 13 `src/` files: `batch.cpp`, `kernels.hpp`, all of
  `mmq/*` merge clean; `kernels.hip.cpp` has 1 comment-only conflict;
  `executor.{cpp,hpp}` have 15 conflicts.
- Do **not** take that commit wholesale. It drags in upstream's
  snapshot/checkpoint stack (`PrefillCheckpoint`, `SnapshotAllocator`,
  `SnapshotTransfer`, deferred/borrowed restores, `madvise` page population,
  `next`-chunk n-gram prefetch) that this fork does not have and that
  "Do not port" already excludes. Port the decode kernel and Q8 producer
  hunks only; leave the snapshot and prefetch hunks out.
- Merge scratch (ours/base/theirs/merged, LF blobs) is kept at
  `%TEMP%\opencode\merge518` for reference.

### [x] #660 — wave64 verification attention (rows > 1)

Upstream: `d1830de` (parent `270b533`, so the direct diff is exactly this PR).
Qwen27B MTP verification attention: multi-row decode now runs as wave64 with
shared per-head steps instead of wave32 split-K. Files:
`src/models/qwen/hip/kernels/attention_decode.hip` (+122, split-K single-row
path kept wave32), new `attention_decode_split_k.hpp`,
`attention_decode_verify_wave64.hip/.hpp`, CMake +2, test updates, bench
build.sh. Applied as `git diff 270b533 d1830de` → 3way, all clean; builds OK.

Not measured on this host: no Qwen27B GGUF locally (DavidAU cache entry is
metadata-only). User chose code-only port; gate on Linux CI or when weights
land. Shortcut: unmeasured perf claim, verify before citing numbers.

### [x] #655 — small MTP draft head for sampled multi-session

Upstream: `b6a671c` (parent `8775189`). When concurrent sampled sessions
would force the MTP head back to full vocabulary, keep the small per-request
draft table (#603) instead and score the small head directly: engine-side
gating in `PrepareDecode`/draft-head selection (`engine.cpp`), draft-vocab
capacity handling (`draft_vocab.hpp`), tests. Applied as `git diff` →
3way; clean on `draft_vocab.hpp`, `engine.cpp`, `draft_vocab_test.cpp`;
`session_test.cpp` hand-merged (kept upstream's reload-with-
decode-concurrency lambda, dropped a `CheckLookupBatch` call that belongs to
upstream's later #613 follow-up `8497711`, not in this fork). Also removed
the stale `continuation_adapter`/`continuation_probe` targets from
`tests/models/qwen38_flash_next/CMakeLists.txt` (sources were deleted by the
#603 port but the CMake refs survived — Linux test configure would fail).

Windows gates: single-session greedy haiku and sampled (t 0.8, seed 7)
byte-identical vs `eb2a6a4` base. Earlier multi-session bench attempts
produced no rows: root cause `serving_bench.py --quick` without `--suite`
selects zero cases; also pass `--gufo .\gufo.exe` on Windows (the
`./result/bin/gufo` fingerprint default does not exist here).

Multi-session sampled A/B (2× interleaved, `serve llm -j 4` + serving_bench,
concurrency 2, t 0.8, 128 out tokens, warmup): aggregate output 33.7 → 39.8
tok/s (+18%), draft acceptance 0.73 → 0.80; per-request decode 25.2/24.5 vs
26.4/19.9 — base is bimodal (one request starves at 19.9 tok/s when the full
head forces it out of the small-head path), #655 removes the slow mode. Same
acceptance band (0.78-0.82) as base's fast mode, i.e. no quality cost.

### [x] #668 — stop batched greedy DSpark frontier before accepted EOS

Upstream 1b0a5a8 (fix). Batched greedy DSpark decoding ran the frontier past a
token the batch had already accepted as EOS, corrupting subsequent generation.
Ported to `src/models/deepseek_v4_flash` (native_internal.h, rocm_graph.cpp).
No DSpark weights on this host, so behavior is CI-gated; Windows build clean.

### [x] #669 — report model/build/context/vision in `/props`

Upstream 4862410. `/props` now returns model, model_alias, model_path,
build_info, default_generation_settings (n_ctx + sampling params) and
modalities (vision/video/audio). Dropped upstream's `session_states()`/total
slots (depend on #389, not in this fork); `device_lost()` returns false (no
device-loss tracking in fork). Verified live: UD-Q4_K_XL serve returns
model_path, build_info=development, n_ctx=262144, vision=false; `/slots`
still 200.

### [x] #650 — fork recurrent state instead of copying it

Upstream: `95ba1ea`. Qwen27B 4-request aggregate **64.4 → 68.0 tok/s
(+4–6%)**, single request **+2.5%**, copy time **861 → 24 ms**, outputs
identical.

Ported whole (`git apply --3way`, per-conflict keep-theirs on the 7 conflicted
src files after `git checkout -m`). This replaces the fork's Windows "lazy
recurrent save" workaround entirely: `SavedStateAliasesLive`/`Spare*`/
`CommitOutOfPlaceState`/`MaterializeSavedState`, `conv_src`/`recurrent_src`
out-of-place kernel args and the `kLazyRecurrentSave` branches are gone;
`RestoreState` is the upstream live/saved buffer swap. The separate Windows
SDMA `LaunchDeviceCopy27` workaround is kept (snapshot copies, unrelated).

Gates: Qwen3.8-27B Q4_K_S greedy haiku byte-identical vs `bbf7d28`; Flash-Next
UD-Q4_K_XL + MTP speculative greedy identical (shared speculative_verifier
paths). Plain bench neutral (pp2048 ~428, tg128 ~12.4 both exes) — the copy
elimination only shows under speculative/served 27B decode, and there is no
27B MTP draft model on this host to measure it; shortcut: perf claim rests on
upstream's dflash2 measurement, re-measure when a 27B draft ships.

---

## Tier 3 — long-context prefill and larger kernel work

### [x] #421 - faster prefill projections, attention and indexer

Upstream `653a318`, 4 files, +221/-47. Changes: `SyncLds()` convergent
barrier for LDS-only waves, `WmmaCausalAttentionKernel` rewrite around it,
`DenseF16GEMMKernel` tile/accumulation rework, `DenseBf16Gemm` own kernel and
`SelectBlocks` bounds. **Ported whole**: a three-way merge against
`653a318^` had zero conflicts in `executor.cpp`, `kernels.hpp` and
`kernels.hip.cpp`; only `blaslt.cpp`/`.hpp` conflicted, because Tier 1's
`FindPlan`/`Prepare` sit in the same region. Resolution keeps both: upstream's
`FindPlan`/`Run`/`UsesOwnKernel`/`LibraryGemm` split plus the local `OwnF16`
and `Prepare` path.

Cost of the port: one `git merge-file` per file plus two hand resolutions.
Measured effect is small here (below), but it is the base `#463`/`#485` build
on, so it stays.

### [x] #463 - reduce prefill work at long context

Upstream `33d1b20`, 4 code files, +91/-40 in `executor.cpp` plus its header and
the kernels. Three changes, all in the same direction as the acceptance
criteria:

- **Bounded selector score scratch.** The score buffer is sized from
  `kVecBatch` and a 5 Mi floats cap instead of `select_chunk_ x max_blocks`,
  and a wide prefill compacts its score rows to the populated context. Graph
  replay keeps the maximum stride. Saves memory and cache traffic at depth.
- **Final-layer AR prefill pruning.** With one requested logit and MTP off, the
  last layer runs attention over only the final query tile (K/V/indexer rows
  are all still written) and runs the FFN, mixers and residual for the aligned
  tail only (at least 96 rows, keeping the wide arithmetic).
- **Fused MoE combine without a norm.** `HcCombineMoeF16Kernel` is templated on
  `kNormalize`; with a null `gamma` it updates the residual and returns before
  the norm/Q8 stage, so the last layer no longer normalizes the whole batch
  for a head that reads one row. `kernels.hpp` documents the new contract.

Ported by hand (the fork's `ForwardBody` has no checkpoint stack, and its
`Attention` takes three trailing flags, not four). The three way merge would
not have applied: the local `executor.cpp` already carries the MTP catch-up
tail scratch this reuses.

Measured, same session, `gufo bench -p 2048 -n 16 -d 0,32768 -r 3`:

| binary | pp2048 d0 | pp2048 d32K | tg16 d0 | tg16 d32K |
| --- | --- | --- | --- | --- |
| before (HEAD) | 1596.91 | 1445.21 | 28.26 | 26.01 |
| after #463 | **1627.12** | **1487.96** | 28.32 | 25.82 |

+1.9% / +3.0% prefill, decode neutral. `--validate-prefill 64` is unchanged
(rmse 0.37, cosine 0.99, max error 2.08) and the greedy haiku is byte-identical
to the pre-patch binary. Upstream reports the same direction and size (+1.2%
d0, +1.8% at 128K).

### [x] #485 — accelerate prefill and MTP catch-up

Upstream: `fd747a5`. Upstream matched HTTP increments: pp2048 d0 MTP
**1581.01 → 1623.99 tok/s**, d32K **1490.59 → 1524.10**, d128K AR
**1381.32 → 1400.23**, TG within 0.5%, completions and draft counts identical.
Eight independent slices; the fork has no `GdnCheckpoint`/`PrefillCheckpoint`
stack, so checkpoint code is dropped from every slice.

- [x] **GDN row reuse** in `GdnRowSplitKernel`: two rows per lane, four waves,
  128 threads per block, shared `q`/`k` loads reused across the row pair.
- [ ] ~~Padded SSM F16 rows (`half_stride`, `DenseF16Gemm` `kStrided`).~~
  **Rejected locally (2026-10-19).** Ported `GdnEpilogueKernel`
  `out_half_stride`, `GatedDeltaNet`/`DenseF16Gemm` plumbing and the
  `kStrided` `b_ptr` stride (skipping upstream's partial-tile restructure;
  chunks are 2048 = full tiles). Gates passed (rmse 0.39 / cosine 0.99 /
  max 1.88; haiku + 1,951-token greedy identical), but interleaved A/B vs
  baseline showed no win: tg16 d0 28.98/29.09 vs 29.12/29.53, d32K
  26.91/27.18 vs 27.18/26.78, d128K 24.91/25.05 vs 24.82/24.88 — all within
  noise with no consistent direction; pp2048 1740/1728 vs 1746/1740, d32K
  1585/1578 vs 1590/1580, d128K 1443/1463 vs 1456/1452 — equal-to-slightly-
  behind. Reverted.
- [ ] ~~Full selector scratch (`select_chunk` without `bit_floor`,
  `first_query = n_tokens - 16` for `last_only`), packed `SelectScore` half2
  loads and `sched_barrier`.~~ **Rejected locally (2026-10-19).** Gates passed
  (rmse 0.39 / cosine 0.99 / max 1.88; haiku + 1,951-token greedy identical),
  but interleaved A/B vs baseline (`-p 2048 -n 16 -d 0,32768,131072 -r 2`)
  showed a large prefill-at-depth regression: pp d128K 1364.27/1365.12 vs
  1485.81/1459.54 (−8%), pp d32K 1553.94/1543.18 vs 1584.66/1577.96, while
  tg16 stayed within noise (d0 28.68/28.71 vs 28.77/28.64; d128K
  24.62/24.84 vs 24.73/25.13). No token-generation win justifies the prefill
  loss; reverted. Suspect the un-rounded `select_chunk` (larger launches at
  depth) rather than the packed loads.
- [x] `RoutedPadBounds` clears padding in-kernel, dropping two
  `hipMemsetAsync` calls. Landed `9609052`. Gates: `--validate-prefill 64`
  rmse 0.39 / cosine 0.99 / max 1.88, haiku and 1,951-token greedy identical.
  Measured same session, `gufo bench -p 2048 -n 16 -d 0,32768,131072 -r 2`,
  interleaved vs `gufo-518-q8b.exe`: tg16 d32K 26.99/27.22 vs 26.90/26.95,
  tg16 d128K 24.92 vs 24.85, tg16 d0 29.02/29.31 vs ~27/29.27, pp
  equal-or-ahead (1746/1740 vs 1729 baseline). Decode consistently ahead;
  kept on token-generation grounds.
- [x] `HcMix` `half_only`, skipping the F32 and Q8 copies when both stacked
  SSM projections read the F16 input the wide mixer already wrote. Needs the
  `y != nullptr` guard in the `kHcMix` epilogue and the relaxed
  `HcMixF16Gemm` argument check: measured +0.5% pp2048 d0, +0.1% d32K, tg
  neutral, greedy haiku and `--validate-prefill 64` (rmse 0.42) byte-identical
  to the GDN build.
- [x] PLE direct mapped n-gram input (`hipHostMallocMapped | Coherent`,
  `hipHostGetDevicePointer` into `s.ple_emb`, no F32 allocation or uploads).
- [ ] ~~`DenseBatch` 32-row chunk split for 64+ rows.~~ Fork already splits at
  `kDecodeRows=8`; no port needed.
- [x] MTP catch-up sparse-boundary fix (`hidden_source` +
  `control_host_->hidden_row`, `Attention` `last`/`dense_rows` flags), plus
  `PinnedInputGuard` syncing `stream_` on failed passes after
  `EnsureRollback`.

Remainder landed 2026-10-20 (PLE mapped buffer, selector
`select_chunk = min(512, ...)` without `bit_floor`, `first_query =
n_tokens - 16` for `last_only` — packed half2 loads and `sched_barrier`
deliberately not ported, they caused the earlier −8% pp d128K rejection).
Gates: `--validate-prefill 64` rmse 0.31 / cosine 0.99 / max 1.57; greedy
haiku byte-identical. Interleaved A/B vs baseline (`-p 2048 -n 16 -d
0,32768,131072 -r 2`): perf-neutral — pp2048 d0 1628/1628, d32K
1401/1398, d128K 1323/1326, tg16 all within noise. Kept for the dropped
PLE upload copy and the failure-path pinned-buffer race fix.

GDN slice measured, same session, `gufo bench -p 2048 -n 16 -d 0,32768 -r 3`:

| cell | baseline `c85aada`+tier1+#421+#463 | GDN slice | delta |
| --- | ---: | ---: | ---: |
| pp2048 d0 | 1629.89 (1637.50 / 1622.28) | **1658.43** | +1.75% |
| pp2048 d32K | 1491.94 (1497.31 / 1486.57) | **1516.97** | +1.7% |
| tg16 d0 | 28.46 | 28.42 | neutral |
| tg16 d32K | 26.17 | 26.32 | neutral |

`--validate-prefill 64` **improves**: rmse 0.30 vs 0.37, cosine 1.00 vs 0.99,
max error 1.74 vs 2.08.

Not bit-identical, accepted deliberately. The kernel's arithmetic source is
the single-row kernel's, unchanged (`u += a + b + c + d`), but two rows per
lane changes register pressure, so clang 23 fast-math reassociates that sum
differently. Greedy seed 42 diverges at token ~40 of the copper-wire haiku:
both binaries print the same first two lines, the baseline ends
`Time wears down the shine.` and the port ends `Time writes in the wet.`
Rewriting the sum as an explicit `fmaf` chain does not restore identity.
This is the documented FP reassociation the acceptance criteria allow;
prefill validation and decode rates are unaffected, and no sampling,
draft-vocabulary or precision change is involved.

### [x] #626 — cut prefill and decode attention cost at depth

Upstream: `5a1669a`. Upstream measured pp128K 1511 → 1539 tok/s, sparse
attention 107.1 → ~96 ms per pp2048 at 30K, tg64 d128K 27.5 → 27.85. All
changes byte-exact. The upstream executor-side MTP-scratch reuse already
exists here as `keep_rollback_rows`; kernels only.

- [x] **Selection mark/compact**: `SelectMarkKernel` templated on `kBlock`
  with 1,024-thread narrow-batch launch for `n_tokens <= 4`, vectorized
  `uint4` score loads (`for_each_score`, 4×16 B per thread), batched
  tie-chunk mask writes, `FindHistogramThreshold` gains `kBins, kBlock`
  template params. (No `CompactSelectionKernel` here: this fork compacts
  inside `AttentionKernel`, a known local/upstream difference.)
- [x] Decode attention head groups (`AttentionKernel<kGroup>` 2/4 query
  heads per block sharing K/V loads). Adapted to the fork's in-kernel
  compaction: the compaction pass and `tile_step` K/V loads are shared by the
  whole group; per-group `m`/`l`/`acc` and a per-group epilogue with
  `__syncthreads()` between heads (shared `red` reused). Launcher:
  `(heads/kv_heads)%4==0`, `n_tokens<=2` → `<2>` grid `(heads/2, t, z)`,
  else `<4>` grid `(heads/4, t, z)`.
  Measured `gufo-626-groups.exe`: pp d0 1668.01 / d32K 1526.25 / d128K
  1403.28±11.50 (all neutral vs the selection slice), **tg16 d128K 23.57±0.32
  vs 23.77±0.36 (+0.8%)**, tg d0/d32K neutral. Greedy haiku identical
  ('Time writes in the wet.'); `--validate-prefill 64` rmse 0.38 cosine 0.99
  max 1.96. Rollback: revert e50f3e5.
- [x] Dense prefill attention per-tile overhead + sparse softmax masking +
      pinned PV WMMAs (WmmaCausalAttentionKernel slice). First port (while the
      kernel still had a single `kv_lds`) measured neutral and was reverted.
      Re-ported after #571 landed the split `k_lds`/`v_lds` two-buffer phase
      pipeline this slice was tuned for (kScoreStride 20 + float4 softmax
      reads, parity-grouped row_scale, memcpy-packed p_lds rows, dense fast
      paths in gather_tile/tile_key, per-lane block_selected, dpp/perm V word
      staging, sched_barrier in the S loop, PV pin asm). Gates: greedy haiku
      byte-identical, `--validate-prefill 64` rmse 0.31 cosine 0.99 max 1.57.
      Interleaved A/B (2×, alternating order): pp2048 d0 +0.5% (1641.86 vs
      1633.34), pp2048 d32K **+1.5%** (1417.02 vs 1396.54), pp24576 d0 +0.9%
      (1545.97 vs 1532.19), pp24576 d32K **+1.1%** (1497.63 vs 1480.66 and
      reversed-order pass 1494.69/1492.05 vs 1478.14/1472.58), tg16 neutral
      at all depths. Kept.

Measured (commit `df47707`, bench `-p 2048 -n 16 -r 3` / `-r 2` at d128K):
pp2048 d0 1667.06±6.79 (neutral), d32K 1522.05±4.81 (neutral), d128K
**1414.03±24.54 vs 1391.00** (+1.7%), tg16 neutral at all depths. Greedy
haiku identical ("Time writes in the wet."). Rollback: revert `df47707`.

### [x] #470 - 4096-token prefill chunks + overlapped n-gram gather



Upstream: `47b6391`. **6–11% faster for 24K–102K prompts**, prompts under 8K
not slower, decode unchanged, +1.3 GiB at 262K.

Local state: `engine.cpp:31` uses `kPrefillChunkTokens = 2048`; the comment says
an earlier gfx1151 sweep at depths 0/4096 favored 2048. Upstream’s newer
measurement favors 4096 on served 24K+ prompts because the next chunk’s n-gram
gather overlaps the current pass.

Changes:

- Raise the chunk to 4096.
- Thread a `next` span through `Feed`/`Sync`/`SyncImpl`.
- Pass it to `Executor::Forward` and prefetch the next chunk’s n-gram rows.
- Wake one n-gram reader per read instead of the whole pool.
- Keep the local `kWindowsWorkers = 128` and `O_CONCURRENT_RANDOM` path.

Windows fit: good; no io_uring. **Benchmark 2048 vs 4096 on Windows at
d0/32K/128K before committing**; keep 2048 if the Windows sweep disagrees.

Windows result for the chunk size alone (constant flipped, no prefetch
plumbing), `-p 2048 -n 16 -d 0,32768,131072 -r 2`, one session:

| chunk | pp2048 d0 | d32K | d128K |
| --- | ---: | ---: | ---: |
| 2048 | 1661.80 ± 13.46 | 1518.89 ± 2.23 | 1391.00 ± 2.90 |
| 4096 | 1650.92 ± 14.91 | 1502.94 ± 11.49 | 1380.29 ± 9.17 |

4096 is neutral to worse at every depth without the next-chunk gather
overlap, so the constant stays at 2048. The rest of #470 only pays with the
`Feed`/`Sync` `next`-span prefetch, which is not ported yet.

Acceptance: logits independent of chunk size; long prompts faster; short
prompts and decode not slower.

Ported (upstream `47b6391`, diffed against parent `7701ba7`): chunk raised to
4096, `next` span threaded through `Feed`/`Sync`/`Executor::Forward`
(prefetches the next chunk's PLE n-gram rows during the current pass),
`FinishPrefetch` claim path in `WaitPle`, per-read `notify_one` in
`ngram.cpp` (Linux worker count 32; kept `kWindowsWorkers = 128`),
scheduler short-prefill heuristics via new `Request::prefill_position()`
(getter over the existing `prefill_offset`). Dropped as not in the fork:
`PrefillThroughCapacity`/`kPrefillTailTokens` (no 128-token tail; both
branches of its use collapse to `PrefillCapacity`), `PrefillCheckpoint`/
`SyncThrough` capture stack, checkpoint plumbing in `Feed`.
`Feed`'s loop now uses upstream's fits-through capacity pattern so a final
chunk is not split.

Windows gates (UD-Q4_K_XL): `--validate-prefill 64` rmse 0.31 / cosine 0.99 /
max 1.57 (baseline unchanged); greedy haiku byte-identical (only model-load
timing digits differ); pp4096 1544→1663 (+5–7% across 2 interleaved rounds),
pp24576 1429→1528 (+6.4%), pp65536 1395→1490 (+6.6%); tg64 @ d32768
26.45→26.58 (noise). Matches upstream's claimed 6–11% for 24K+ prompts.

### [x] #571 - faster wide prefill kernels

Upstream: `a33e989`. pp2048 **1826 → 1853 tok/s**; HTTP AR pp d0
**1708 → 1774**, d32K **1536 → 1649**; pp2051 **1795 → 1815**; byte-identical
logits.

Changes: gate/up fused rows, shared K16 fragments, register-resident Q8_0 SSM
fragments, deferred residual in MoE combine, 128×128 router/GDN tiles,
128-token gate/up and 64-token down tiles, tail kernel for up to 16 tokens past
a tile, software-pipelined attention, GDN q/k in registers.

- [x] **128×128 router/GDN tiles** (`3bce376`): `UnquantizedF16Gemm` gains a
  `batch >= 1024` branch launching `DenseF16GEMMKernel<128,128,...>`; the
  64×64 path is unchanged for narrow batches. Exact: greedy haiku and
  `--validate-prefill 64` (rmse 0.42, cosine 0.99, max 2.10) both identical
  to `62ad082`. Measured: pp2048 d0 1667.03±6.03 (neutral), d32K
  1523.20±5.28 (+0.3% over 1518.53), tg neutral.
- [x] **deferred residual + inject partials in the combines**: `HcCombineF16`
  gains `defer_w`/`inject_out`/`inject_w`, `HcCombineMoeF16` gains
  `prior_out`/`prior_w`/`inject_out`/`inject_w` (both kernels get `kDefer`/
  `kPrior`/`kInject` stages, `HcInjectPart`, and `HcApplyDeferred`); the executor
  defers the attention-side residual across a fused-MoE FFN combine and the
  combine writes the next mixer's inject partials from its F16 norm, so `HcMix`
  skips its inject pass. Exact: `--validate-prefill 64` rmse 0.39 / cosine 0.99
  / max 1.88, greedy haiku unchanged, and a 1,951-token teacher-forced prompt
  produced the same 32 greedy tokens as `gufo-626-groups`. Measured (interleaved,
  same sitting): pp2048 d0 1691.13 -> 1714.27 and 1667.41 -> 1718.48
  (+1.4%, +3.1%); d32K 1528.73 -> 1555.96 and 1517.44 -> 1556.64
  (+1.8%, +2.6%); d128K 1421.80 -> 1429.57 (+0.6%); tg neutral
  (28.46/28.35/26.21/26.05 unchanged within noise).
- [~] gate/up fused rows + shared K16 fragments: the paired-wave rewrite of
      `RoutedF16GEMMKernel<..., kPair=true>` (register-resident codes and affine
      words, `XorLane` peer exchange for the second K16 fragment, fixed code
      cache group per stage, F16-staged SwiGLU epilogue) was ported whole. Exact:
      greedy 1,951-token prompt (32 tokens) and the greedy haiku unchanged.
      Measured, interleaved: pp2048 d0 1731.65 -> 1739.75, 1739.95 -> 1708.66,
      1713.39 vs 1744.75, 1718.35 vs 1737.18 (mean 1720 vs 1738, ~1% slower);
      d32K 1559.60 -> 1576.13, 1571.71 -> 1546.91, 1552.93 vs 1571.20,
      1559.77 vs 1576.35 (mean 1559 vs 1570, ~0.7% slower). No win on this GPU;
      reverted.
- [x] **register-resident Q8_0 SSM fragments + 4-channel boundary
  convolution** (`6ea4621`): `DenseF16GEMMKernel` gains `kRegisterWeights`
  (`kSsmConv`): the SSM wave keeps its decoded F16 K16 fragments in registers
  (`own_a_lo/hi`) and takes the peer half from `XorLane(..., 16)` instead of
  reading them back from LDS, which also drops the SSM weight plane from the
  stage; `SsmConvBoundaryKernel` now produces four channels per thread and all
  three boundary rows of a tile per launch (grid z removed). Exact:
  `--validate-prefill 64` rmse 0.39 / cosine 0.99 / max 1.88, greedy haiku
  ("Time writes in the wet.") and the 1,951-token greedy prompt unchanged.
  Measured interleaved: pp2048 d0 1730.31/1715.11 vs 1727.47/1727.99 (+0.3%),
  1715.85/1720.50 vs 1714.82/1727.41 (neutral); d32K 1560.29/1556.72 vs
  1568.01/1563.19 (+0.5%), 1549.19/1547.74 vs 1558.37/1559.70 (+0.7%).
  Kept: exact and consistently ahead at depth, neutral at d0.
- [~] 128-token gate/up and 64-token down tiles + tail kernel: the
      `W8A8TailKernel` slice (limits `kW8A8TailMax*`, `Materialize` helper,
      tail split in `HcDownF16Gemm`/`W8A8Gemm`, explicit-FMA rewrite of the
      tiled accumulator) was ported and built as `gufo-571-tail.exe`. Exact:
      `--validate-prefill 64` rmse 0.38 / cosine 0.99 / max 1.96 and greedy
      haiku ("Time writes in the wet.") both unchanged. Interleaved A/B vs
      `gufo-626-groups.exe` at the only shape this pipeline can feed it
      (`-p 2179`: last chunk 131 rows -> 128 tiled + 3 tail): pp 1500.19 ->
      1489.98 and 1497.06 -> 1492.32, tg neutral. No win: upstream's +1.1%
      needs whole-prompt batches a few tokens past a 128 multiple, while our
      2048-token chunking rarely lands the final chunk in 129-144. Reverted.
- [x] **software-pipelined attention, GDN q/k in registers** (`a33e989`, the
  last open #571 sub-item): the WMMA causal-attention kernel stages the next
  K/V tiles into separate `k_lds`/`v_lds` shared buffers while the current
  tile's PV accumulate runs (the `kLateV` deep-window special case and the
  unified `kv_lds` buffer are gone; the deep-window branch at `start_pos >=
  65536` now uses the same pipelined kernel), softmax/accumulate became
  lambdas over a `Tile` struct, and the running-sum update uses `__fmaf_rn`
  so fast-math cannot reassociate the rescale. The GDN mixer's windowed q/k
  loads moved from a `float4 qk[kQkPerThread]` array (private memory,
  reloaded every window) to two named registers. Exact: greedy haiku
  byte-identical, `--validate-prefill 64` unchanged (rmse 0.31, cosine 0.99,
  max 1.57). Measured, interleaved, two rounds per side: pp2048 1615.6 →
  1629.8 (+0.9%), pp24576 1523.3 → 1535.5 (+0.8%), pp24576 @d32768 1466.0 →
  1475.7 (+0.7%), tg neutral.

Windows fit: pure HIP, but large kernel rewrite against a diverged fork. Do
last; port one kernel family at a time.

### [x] #622 — compact sparse attention selections once per row

Upstream: `baf5a1b`. **+3.3% at 160K**, server deep decode **+1.4–2.4%**,
bitwise identical.

Local state: `AttentionKernel` compacted the row's selected blocks inside the
kernel, rebuilding the same list in every (head, split) block. A new
`CompactSelectionKernel` compacts each row once into `attn_lists`/`attn_counts`
(`executor.hpp`/`executor.cpp` scratch, `kVecBatch * indexer_top_k /
compress_ratio` entries) and the kernel reads that list window-by-window with a
uniform cursor, so it cuts the same tiles in the same order as the mask walk and
stays bitwise identical: haiku, the 1,951-token greedy prompt and
`--validate-prefill 64` (rmse 0.39 / cosine 0.99 / max 1.88) all unchanged.

The list path only runs for the ratio-4 sparse mask on narrow (`split`)
batches; prefill and wide batches keep the mask walk, and the mandate to
`SelectMarkKernel`'s budget keeps a row's list within `capacity`.

Measured, interleaved (`-p 2048 -n 16 -r 2`), two rounds per side:

| metric | before | after |
| --- | --- | --- |
| pp2048 d0 | 1731.95 / 1713.97 | 1726.01 / 1721.93 |
| tg16 d32K | 26.07 / 26.17 | 26.03 / 26.03 |
| pp2048 d128K | 1444.84 / 1428.24 | 1449.91 / 1449.80 |
| tg16 d128K | 23.53 / 23.49 | 23.40 / 23.41 |

Decode at depth improves +0.4–0.5% in 4 of 4 paired rounds; prefill is inside
its run-to-run noise. Kept.

Windows fit: pure HIP.

### [x] #645 — reuse historical image preprocessing

Upstream: `f948ddd`, ported as of October 2026. Image queue medians:

- 1 image **45.01 → 9.65 ms**
- 2 images **82.40 → 13.25 ms**
- 4 images **161.49 → 20.63 ms**
- fresh encode: **+0.42 ms** worst

Local state: vision prompts carry an identity and avoid decoding/resizing the
same image twice within a prompt, but there is no backend LRU across requests.

Changes: add `src/models/qwen/vision/image_cache.cpp/.hpp` (128 MiB LRU keyed
by exact image bytes), hook it in `src/cli/serve/inference_backend.cpp`, and
add the prompt-side reuse path.

Windows fit: pure host code. Only matters for multimodal workloads.

Port notes: dropped upstream `control_tokens.hpp` include (not in fork),
replaced `Logger::LogFormatted` debug stats with a one-line `Logger::Info`
(fork has no formatted logger), and dropped `CountPromptTokens` overrides
(upstream #510 virtual, absent in fork; cache works without it). Verified:
serve llm + mmproj BF16, two identical image requests — second logs
`event=image_cache hits=1 misses=1`, identical responses.

---

## Cheap optional ports

### [x] #667 — store d*sum(q) as the q8_1 block sum

Upstream: `86730bd` (post-review). `quantize_mmq_q8_1` stored the sum of the
*pre-quantization* floats in the q8_1 block sum; consumers expecting the
ggml contract (`d*sum(q)`) read a wrong second scale. Ported in the fork
(`mmq/quantize.hip.cpp` `sumq` shuffle reduce, `kernels.hip.cpp`
`XorLane` variant) with +179 lines of `routed_wmma_ops_test.cpp` checking
expert dots against the q8_1 activations contract. Gates run with this in
the #485-remainder binary (2026-10-20): `--validate-prefill 64` rmse
0.31 / cosine 0.99 / max 1.57, greedy haiku byte-identical, A/B perf
neutral. Kept as a correctness fix.

### [x] #415 — skip vocabulary blocks that cannot change the sampled token

Upstream: `b945d0a`. Sampler microbench: top-k 20 **8.4×**, top-k + presence
**15×**; end-to-end **+1.2–3.6%** on sampled requests. Local
`src/core/sampling.cpp` still scans every entry and binary-searches penalties.

Windows fit: pure C++. Low risk. Greedy on GPU is unaffected.

Ported 2026-10-20: block skip (kSkipBlock=64, BlockMaximum), lockstep penalty
walk (`adjusted_at`/`for_each_adjusted`) in select_best/select_all/top-p.
Verified: `logit_sampler_test` (compiled standalone with the release clang++
against `src/core/sampling.cpp` — cpu-test preset still blocked by FindICU on
this host) passes including the new `TestBlockSkippedTopKAgainstFullSort`;
sampled A/B (t 0.8, top-k 64, top-p 0.95, seed 42, 120 tokens) byte-identical
to baseline.

### [x] #332 — GPU greedy penalties

Upstream: `7e450e8`. Avoids the GPU→CPU fallback when greedy MTP uses
presence/repetition penalties. Adds a penalty kernel and executor changes.
Only worth it if penalties are actually used.

Ported (fork delta: no grammar/constraint system, so `CanSelectArgmax` is
penalty-only and `WithoutConstraint` was dropped; `GreedyMtpPredictions`
copies the sampler state to apply tentative penalty rows). Gates: greedy
haiku, greedy with `--repeat-penalty 1.15 --presence-penalty 0.3`, and
sampled (t 0.8, seed 42) all byte-identical to the pre-port baseline;
penalized greedy now stays on the GPU argmax path. Perf not re-benched
(upstream win applies to penalty-configured greedy serving).

### [x] #348 — skip disk checkpoints that barely advance a prefix

Upstream: `93af45d`, ported 2026-10-20. Fewer disk writes/fsyncs on
multi-turn chats. No decode/prefill gain. Trade-off: disk-only restore
re-prefills up to 2,048 tokens. Do it only if the disk cache is a measured
bottleneck.

Ported anyway (cheap, pure win for chat serving): `min_checkpoint_step_tokens`
(default 2048) in `ContinuationDiskStoreOptions`, `WithinCheckpointStep`
preflight skips the device-state copy when the store would discard the result,
`reason=min_step` logged at Info. Dropped the shared-prefix/persistence
`SaveAsync` overload (upstream API not in fork). Verified: 3-turn chat with
`--cache-disk` — turn 1 stores (write_ms=4316), turns 2–3 skip with
`action=skipped reason=min_step`.

### [x] #664 - price greedy MTP drafts at the decoding occupancy

Upstream: `2caf2a8`, ported 2026-10-20. Draft length now adapts to session
concurrency via `draft_length_.Choose(cap, tokens, policy_concurrency)` with
`policy_concurrency` from `model_->DecodeConcurrency()` (also persisted in the
snapshot header, bump-checked). Fork merge note: kept the fork-only `survival`
branch ahead of `Choose`; `batch_drafts` short-circuit unchanged.

Gates: greedy MTP haiku byte-identical vs `414d481` base; single-session
speculative bench neutral (tg128 38.2 vs 38.3, d32K 78.6 vs 78.7); 4-session
greedy serve A/B 2x2 interleaved neutral within run-to-run drift (aggregate
~50.0 vs ~50.5 tok/s, ±3 noise). No regression; kept for upstream parity —
the occupancy pricing matters at higher concurrency than this host benches.

### [x] #676 - report no content for whitespace between parallel tool calls

Upstream: `9a9717c`, ported 2026-10-20. Fork's `ParseGeneration` has no
upstream `ContentBefore` (different, older tool-call parser); the equivalent
point is where `parsed.text = text_before_tools`. Ported as: when tool calls
were parsed and `Trim(text_before_tools)` is empty, emit `""` instead of the
whitespace separator. Added `TestParallelCallSeparatorIsNotContent` to
tests/cli/openai_chat_test.cpp using the fork's FakeBackend harness
(upstream's 80-line test targets APIs the fork lacks). Verified live:
parallel `get_weather` Rome+Milan with `tool_choice=required` returns two
`tool_calls` and `content: null`.

### [x] #681 — vector-load small projection path for F16/BF16 weights

Upstream: `ae9ec69`, ported 2026-10-20. `SmallGemmKernel` whole-pass rows now
use 8-byte `ushort4` loads for F16/BF16 (widened like `RowElement`) instead of
scalar reads; `LaunchSmallGemm` routes all non-Q8_0 types through the fast
path. Applies cleanly to `kernels.hip.cpp`. Verified: greedy haiku
byte-identical; interleaved A/B (`pp2048,24576 -n 128 -d 0,32768 -r 2` ×2
each): tg128@d32768 +3% (27.33/27.05 vs 26.35/26.31 both orders), prefill
within noise.

### [x] #699 - reduce Flash-Next sampled decoding overhead

Upstream: `e060aee`, ported 2026-10-22. Only the slices the fork did not
already have.

- Vision RoPE at session creation: already present as `c2e114b`.
- Compact sampled verification (`DistributionFromCandidates`, candidate-union
  kernel, `SampledMtpCandidates`): not ported. The fork already reads GPU
  top-64 candidate lists for sampled verification (`fast_sampling`,
  `SamplerState::DistributionFromTop`/`SampleFromTop`,
  `Executor::VerifyCandidates`/`DownloadVerification`, default on for Windows),
  exact whenever no penalties are active. Upstream's remaining part is the
  penalty union for penalty-configured sampling; that path keeps the exact
  full-row scan here.
- Ported: prompt lookup skips the neural proposal after an established sampled
  copy (`Find(..., require_resume)`), and `kv_only` catch-up now actually skips
  queries, attention, the output projection and FFN, for the single and the
  batched predictor (the flag previously only changed a graph key). Prefill
  catch-up sets it too, so prompt positions write only predictor KV and pooled
  indexer keys. Supporting change: a host `RowBytes(GgmlType, cols)` helper,
  and `PrepareAttention` accepts `heads == 0` for the K/V-only packed slice.
- Verified: `--validate-prefill 64` identical (rmse 0.28, cosine 1.00, max
  1.30); `--logit-eval` 865 tokens, 2 schedules, byte-identical dumps
  (perplexity 13.480379 / 13.501446); greedy, sampled, sampled with penalties,
  greedy `--prompt-lookup` and sampled `--prompt-lookup` texts identical.
- A/B (2 interleaved rounds, mtp, `-p 2048,8192 -d 0 -n 64 -r 3`): pp2048
  1618.28/1609.78 -> 1625.61/1622.84, pp8192 1555.70/1556.91 -> 1568.14/1564.88,
  tg64 37.59/37.64 -> 37.62/37.47. Prefill +0.6%, decode neutral.

### [x] #683 - prefetch n-gram rows across cache checkpoints

Upstream: `62c840e`, ported 2026-10-20. `NgramTable::StartRead` gained a flat
open-addressed dedup table (`first_rows_`, at most half full) plus per-sequence
`NgramCounters` (`rows == dedup_rows + cache_hits + disk_reads`); `Request::Prefill`
publishes a `prefill_lookahead` span (next chunk or snapshot boundary) so the
engine gathers n-gram rows for the *next* chunk while the current one runs, and
the QwenFlashNext runner passes that span as `Sync`'s next-chunk hint. The serve
layer was hand-ported (3 files diverged); dropped upstream's `OwnsSnapshot`
(fork has no `SnapshotState`). Verified: `--validate-prefill 64` rmse 0.28 /
cosine 1.00 / max 1.30; greedy haiku byte-identical vs `772061d` base;
interleaved A/B neutral (the win is disk-cache overlap under `--cache-disk`
serving, not plain bench). Metrics appear as `ngram_rows=`/`ngram_dedup_rows=`/
`ngram_cache_hits=`/`ngram_disk_reads=` in generation details.

### [x] #686 — answer `Expect: 100-continue` before reading the body

Upstream: `f020bd3`, ported 2026-10-20. `HttpServer::handle_connection` now
sends `HTTP/1.1 100 Continue` when an HTTP/1.1 request carries
`Expect: 100-continue` and the body is still unread, instead of leaving the
client to stall until its timeout (curl sends it for bodies over 1 MiB). Also
adds upstream's `TestExpectContinue` to `tests/cli/http_server_test.cpp`.
Verified live on the served Qwen3.8-Flash-Next endpoint with a raw socket
POST: fixed build returns the interim `100 Continue` before any body byte;
the previous binary sends nothing until the body arrives (client read times
out). The added test could not be built here (`cpu-test` configure needs ICU,
Linux/Nix only).

### [x] #690 — wide prefill routes for every prefill pass

Upstream: `53f73b5`, ported 2026-10-21. The routed 64-row expert tiles and the
fused prefill projections were previously only taken near the chunk width; now
every prefill pass uses them. `RouteHints` builds its maps whenever
`routed_64_tiles_ != 0` (upstream: `n >= 1024 && routed_tile_rows_ == 48`),
the fused SSM and attention projection gates plus `half_only` /
`last_attention` test `WidePrefill(n)` (prefill and `n > kVecBatch`) instead of
`n >= 1024`, and `AttentionF16Gemm` / `DenseF16SsmGemm` accept any non-zero
batch (`n_tokens == 0` guard, was `< 1024`). Fork adaptations: `routed_pair_rows_`
negotiation and the base-map-first tile layout are kept, and the extra
`!speculative` on `half_only` and the `n_logits == 1` `last_attention` shape
stay fork-local. Tests gained the 9/33/470 batches (`batch > 8` path
expectations, 16- and 48-row pair check). The stale test targets whose sources
no longer exist were dropped from `tests/models/qwen38_flash_next/CMakeLists.txt`
so the suite configures.

Measured on UD-Q4_K_XL, interleaved A/B with alternating order (base first,
port first) in one session, `gufo bench -p 9,33,128,470,1023,2048 -n 16 -d 0
-r 3`:

| test | baseline | #690 | delta |
| --- | ---: | ---: | ---: |
| pp9 | 94.25 / 93.56 | 92.09 / 92.34 | see below; not a regression |
| pp33 | 228.40 / 228.18 | 226.99 / 228.72 | neutral |
| pp128 | 551.68 / 551.46 | 561.87 / 562.88 | +1.9% |
| pp470 | 1039.85 / 1036.73 | 1146.02 / 1140.12 | +10.2% |
| pp1023 | 1231.23 / 1229.53 | 1405.19 / 1403.98 | +14.2% |
| pp2048 | 1537.18 / 1526.12 | 1543.32 / 1543.54 | +0.8% |
| tg16 | 29.07 / 28.97 | 28.98 / 29.07 | neutral |

The pp9 pair looked like a 2% loss until it was re-measured on its own with
three alternating pairs (`-p 9,33,128 -n 0 -r 4`, order B,A,B,A,A,B): pp9
92.15 / 92.35 / 93.06 baseline versus 92.94 / 92.76 / 93.57 ported, and
neutral at pp33, so the first session's pp9 pair was machine drift. The same sweep
gives pp128 549.57 / 549.44 / 551.83 versus 561.62 / 565.20 / 566.37 (+2.6%)
and pp33 unchanged.

At depth, `gufo bench -p 1023,2048 -n 16 -d 0,32768 -r 2` (order B,A,A,B):

| cell | baseline | #690 | delta |
| --- | ---: | ---: | ---: |
| pp1023 d0 | 1283.02 / 1273.35 | 1452.34 / 1438.67 | +13.4% |
| pp1023 d32K | 1104.08 / 1101.89 | 1254.10 / 1254.95 | +13.6% |
| pp2048 d0 | 1614.09 / 1598.23 | 1620.98 / 1613.13 | +0.7% |
| pp2048 d32K | 1408.99 / 1409.80 | 1419.76 / 1416.56 | +0.6% |
| tg16 d0 | 29.04 / 28.82 | 28.93 / 28.94 | neutral |
| tg16 d32K | 27.27 / 27.19 | 27.31 / 27.23 | neutral |

Quality: `--validate-prefill 64` identical on both binaries (rmse 0.28,
cosine 1.00, max error 1.30); greedy 48 tokens after a ~500-token prompt
byte-identical; with `--speculative mtp` (shared-Q8_0 sidecar) also
byte-identical. Model load was 47–82 s across these runs with no relation to
the binary. Both ops tests pass with the new mid-size batches; on this host
`qwen38_flash_next.projection_ops` aborts in `CheckSmallProjection` ("small
projection changes with batch width") at HEAD too, so that block was skipped
temporarily while the new 9/33/470 checks ran. The host's clang-format (23.1.3,
pip) reports violations in untouched files, so it cannot gate this port; the
added lines are clean under it and reduce `executor.cpp` from 6 to 5.

### [-] #680 — avoid repeated resets and full checkpoint lookups

Upstream: `887c38a`, not ported. It optimizes upstream's tiered cache
(`src/cache/prefix_index.*` ~325 KB plus `component_text_cache.cpp` ~73 KB),
which this fork does not have: the fork's cache is a single 41 KB
`src/cli/serve/continuation_cache.cpp` with a different restore/lease model.
There is no `HasCheckpoint`/`Acquire` structure to patch and the change does
not translate into fork-local code, so it is a cache-architecture port rather
than a patch — same disposition as #652.

### [x] #609 — load DeepSeek V4 Flash when weights exceed the device pool

Upstream: `a7ca5f0`, ported 2026-10-20. Weights now go through
`gufo::hip::WeightAllocator` (new header-only `src/core/hip/heap_placement.hpp`
+ `src/core/hip/managed_alloc.hpp`, verbatim from upstream): placement is
decided once from the registered weight size vs. the device heap with a
4 GiB dispatch reserve; oversized weights go wholly to coarse-grain managed
memory so per-session device scratch keeps the heap. Code-only port — no
DSpark weights on this host to behavior-gate; CI-gated like #668.

### [x] #499 — stage Qwen-Image weight uploads through pinned buffers

Upstream: `eb91daa`. Local `qwen_image_21/weights.cpp` uses `mmap`; staging
through `hipHostMalloc` avoids the host page-pinning stall. This is a
load/stall fix, not a decode speedup. Ported 2026-10-20: `UploadMapped`
(double-buffered 64 MB pinned staging, event-guarded reuse) replaces the
direct `hipMemcpyAsync` from the file mapping in `Runtime::Weight`.
Verified end-to-end: `serve image` + one 832×832 generation through the
staging path (28.5 GB resident weights, no stall, valid PNG).

---

## Sweep 2026-10-25 (upstream `d4eaaad`..`aae1ac4`, 0.23.0)

Nothing to port. Next sweep starts from `aae1ac4`.

The range is dominated by upstream porting its own POSIX code to Windows:
#752 (`407cda2`), #757 (`2d1fb4d`) and #775 (`aae1ac4`) add
`src/core/platform/{fs,mapped_file,pages,pages_*,net,os_info,publish,page_pin}`
plus a Windows HIP runtime and disk-cache build. That layer replaces what this
fork already does in `compat/win32`, and it lives on subsystems the fork does
not have (`src/cache`, checkpoint stack). The one part that could have paid,
the loader (`weight_upload.cpp`, `mapped_file`), is closed as I/O capacity here
(see "Windows loading path" below).

- `[-]` **#750** (`9c01c2f`) stop counting a connection once its response is
  sent. The fork's `handle_connection` returns right after the response and
  `reap_workers()` drops the worker, so a sent response cannot hold a slot
  until the next accept. Revisit only if a measured overload produces 503s.
- `[-]` **#732** (`68bfe92`) accept neutral llama.cpp sampler fields. Already
  implemented independently in `sampling_request.hpp` (`disabled()`), with the
  same neutral values. Sole divergence: DRY with a nonzero multiplier and a
  zero window is inert upstream and rejected here; harmless, left alone.
- N/A: #770/#751 (EmbeddingGemma attention/GEMM — model absent), #759 (image
  embeddings — model absent), #736 (repeated `--served-model-name` — feature,
  fork has one alias), #767 (portable test facilities — fork tests already
  have Windows/in-process paths), #766/#769/#776 (CI and functional suites),
  #755 (Nix rocm10), #754/#785 (docs).

## Sweep 2026-10-24 (upstream `5c8bb39`..`d4eaaad`)

Next sweep starts from `d4eaaad`. `#741`/`#743`/`#747` are Nix/Cachix
build-side, not applicable to the Windows toolchain. `#738` (weights through
the mapped_file leaf) is loader-wide across H3/ASR/TTS/image and the fork
lacks `core/platform/mapped_file.hpp`; watch item, same family as the Windows
loading-path gap at the bottom of this file. `#700` (EmbeddingGemma) is a
feature, not perf. `#733`/`#739` landed in `4bae9f4`.

### [x] #742 - reduce selector spills and improve sampled drafting

Upstream `d4eaaad`, ported 2026-10-24. Three parts:

- `SelectScoreKernel` head loop: `#pragma unroll 1` under
  `__clang_major__ >= 23` (LLVM 23 hoists all four heads and spills to
  private memory; the Windows build is exactly clang 23).
- `kMtpSampledSubsetMilliseconds` cost curve in `mtp_costs.hpp`, threaded
  through `MtpCycleCosts`/`MtpLengthController::Choose/Observe` as
  `sampled_subset`; first cycle stays conservative until acceptance is
  observed.
- Engine: `PendingDecode::sampled_subset_cost` + width re-pricing after
  vocabulary fallback, `FinishDecode` observes with the subset flag, snapshot
  restore keeps scratch for either head, and `inference_backend.cpp` passes
  the full request budget to `DecodeStep` so the policy can see a short tail.

Fork divergence: upstream gates the cost on
`gpu_verification = gpu_greedy || CanCompactMtpVerification(sampler)`; the
fork has no `CanCompactMtpVerification`, so the gate is the fork's equivalent
`fast_sampling` candidate-list conditions (`top_k > 0`, no penalties) that
`FinishDecode` itself uses. Fork merge note: `Choose` keeps the fork-only
`survival` branch upstream of the re-pricing, and the re-priced width only
runs for non-batch (sampled cohorts are never jointly planned).

Gates: greedy haiku byte-identical vs base (seed 42, 32 tok); sampled output
identical (seed 42 t1, seed 7 t1 top-k 64 n128 — the compact candidate path
determinism holds across the width change); bench neutral (tg128 29.72 vs
29.42, d32K 27.06 vs 26.90, within noise; bench is greedy, so the subset-cost
path cannot fire there, same as #664's occupancy pricing). New
`CheckSampledSubsetCosts` in `mtp_sampling_test.cpp` passes. Not measured:
served multi-session sampled A/B; the pricing matters under concurrency this
host benches only via the HTTP stack. `projection_ops_test` fails at HEAD
before this change (exit 0xc0000135, missing DLL in the bench environment) —
pre-existing, unrelated.

## Sweep 2026-10-23 (upstream `53ebb51`..`5c8bb39`, v0.21.0 + v0.22.0)

Next sweep starts from `5c8bb39`. Triage of everything new since the 0.20.0
sweep; fixes first, then perf. All four portables below were ported on
2026-10-23; the changes are in the working tree (uncommitted at documentation
time). Verification status per item; the shared GPU gates are listed under
"Sweep 2026-10-23 verification" below.

### [x] #707 - per-HIP-stream qfn_mmq scratch arena (fix)

Upstream `68ff41a`, ported 2026-10-23. The fork's executor alternates
`primary_stream_`/`alt_stream_` (executor.cpp:1778) and mmq scratch was pinned
to one arena, so alt-stream work serialized on the primary's arena. Port:
`qfn_pool_for_stream(device, stream)` in `qfn_ggml_stubs.hip.cpp` (mutex +
`std::map<std::pair<int,hipStream_t>, unique_ptr<ggml_hip_pool>>`), all six
`ctx->pool()` sites in `qfn_mmq.hip.cpp` now call it, and the executor
destructor calls `qfn_mmq_release_stream(alt/primary_stream_)` before each
`hipStreamDestroy` (release syncs first; on failure the arena leaks with a
stderr warning rather than risking a use-after-free). Declarations added to
`common.hpp`, `qfn_mmq.h`, `<map>` include in `qfn_mmq_prelude.h`. Upstream's
60-line multi-stream `projection_ops_test` was NOT ported (would need a new
test binary; the executor-level behavior is exercised by the model suite).
Remaining gate: greedy byte-identical + interleaved MTP bench on GPU.

### [x] #714 - BF16 indexer projections summed in K order for every token (fix)

Upstream `6c8b2ff`, ported 2026-10-23. Dropped the batch-position-dependent K
rotation from `DenseF16GEMMKernel` (`bf16_class`/`k_rotation`/`rotate` gone;
`token_of = t_block + local`; plain `kb` loads), `DenseBf16Gemm` grid is now
`dim3((batch+127)/128, (m+63)/64)`. `blaslt.cpp` gained static
`OwnBf16(type,m,k)` (HIP_R_16BF, k==2560, m in {512,256,128,64}) replacing the
MT32x32x64 kernel-name detection; `Prepare` warms it; `UsesOwnKernel` is now
static `(type, m, k)` = `OwnF16||OwnBf16`. `blaslt_ops_test.cpp` adapted to
upstream's shape: type-tuple loop adds BF16 m=64/128/256/512 rows, a third
`(total=3487, boundary=777)` chunk-split case, and a message naming type/m;
the CPU numeric-reference loop stays F16-only (it reads halves). Gate
`qwen38_flash_next.blaslt_ops` on GPU: PASS (PATH prefix
`C:\TheRock\build\bin`), see verification note.

### [x] #703 - price unseeded sampled MTP drafts at the decoding occupancy (perf)

Upstream `1167a94`, ported 2026-10-23. New constexpr `MtpPolicyConcurrency(
sampled, seeded, planned_batch, occupancy)` in `mtp_policy.hpp` returning
`(sampled && seeded) || planned_batch ? 0 : occupancy`; engine.cpp now calls it
with `sampler.config().seed >= 0` as `seeded` (fork has `seed{-1}` = random in
`core/sampling.hpp`). Comment updates in `mtp_costs.hpp`. Test
`CheckPolicyConcurrency` added to `mtp_sampling_test.cpp` (upstream's exact
assertions). PASSED on GPU build: `qwen38_flash_next_mtp_sampling_test` green.
Note: fork's `survival` branch still short-circuits ahead of `Choose` for
sampled single-session, so the pricing change only reaches non-survival
sampled cohorts; behavior difference vs upstream is limited to that path.

### [x] #722 - accept `low`/`high` image detail as automatic (fix)

Upstream `9fa3645`, ported 2026-10-23. `openai_chat.cpp` now accepts detail
`auto`/`low`/`high`/`original` (all behave as auto); test updated to use
`"high"` on the 200 path and `"thumbnail"` (still invalid) on the 400 path.
PASSED: `openai_chat_test` green on cpu-test build.

### [-] #702 - stop the benchmark server when startup is interrupted (fix)

Upstream `53ebb51`. Not ported: fork's `cli bench` does not start a server the
way upstream's benchmark harness does (fork uses `gufo bench` in-process), so
there is nothing to stop. Revisit only if the fork grows a serving benchmark.

### Sweep 2026-10-23 verification

- `tools/ci/check-format.py` PASS (after --fix) on all 512 files.
- cpu-test: `openai_chat_test` PASS.
- gpu-test build: `qwen38_flash_next_mtp_sampling_test` PASS.
- ~~Blocked: `qwen38_flash_next.blaslt_ops`~~ RESOLVED: the runtime DLLs live in
  `C:\TheRock\build\bin` (`libhipblaslt.dll`, `rocblas.dll`); prefixing PATH
  with it makes the test pass (0.93 s, gfx1151).
- Not yet run (need GPU host): greedy byte-identical check for #707/#714,
  `--validate-prefill` for #714, interleaved MTP bench, sampled bench at
  concurrency >1 for #703.

### Not applicable this sweep

- `b0eb5d4` / `e4a219e` — qwen27b DFlash2; model not in the fork.
- `8a79230` (#677) — checkpoint stack the fork does not have (same
  disposition as #445/#615/#633).
- `3aa068b` / `7c81965` / `79c2dcc` / `ddc31dc` — platform leaves
  (os_info, net, shutdown_signal, publish/prefault); Linux-first scaffolding.
  Revisit `ddc31dc` prefault if the Windows loading gap stays open.
- `2947624` (#350 YaRN) — feature, outside the fixes/perf scope.
- `7b1bf04` / `7110c79` — release chores.

### Watch: `5c8bb39` (#734) map GGUF shards through `mapped_file`

655 new lines (`core/platform/mapped_file.{hpp,cpp}` + gguf_reader rewrite).
Directly targets the Windows loading gap (NTFS serializing unbuffered reads of
the mapped shard, see "Windows loading path"), but it is a platform-layer port
of its own — evaluate separately, not a drop-in.

---

## Do not port

- **#445 / #615 / #633 cache and checkpoint stack** — local Flash-Next has no
  prompt-checkpoint/component-cache subsystem. #445 depends on it; #615/#633
  use io_uring, `mmap`/`MADV_POPULATE_WRITE`, and a ROCr queue-save patch.
  Only the hipBLASLt `Prepare` fragment is worth taking now.
- **#653 Linux page pinning / ROCr patch** — Nix/io_uring Linux-only. The
  portable cold-function bits are small.
- **#248d902 managed-alloc fallback** — no demonstrated perf win; Windows HIP
  managed-memory behavior is uncertain.

### Sweep 2026-10-23 verification (all gates PASS)

- `tools/ci/check-format.py`: PASS (512 files).
- cpu-test `openai_chat_test` PASS; gpu-test `qwen38_flash_next.mtp_sampling`
  PASS; gpu-test `qwen38_flash_next.blaslt_ops` PASS (needs
  `C:\TheRock\build\bin` on PATH for hipblaslt/rocblas DLLs).
- #714 `--validate-prefill 64` (`bench -p 2048 -n 16 -d 0 -r 1`): rmse 0.28,
  cosine 1.00, max_error 1.30; pp2048 1650.90, tg16 26.89.
- Greedy MTP byte-identical vs pre-port base (`prompt --speculative mtp -t 0
  -n 96`, tides prompt): output text identical; only the model-load header
  differs (48.33 vs 58.87 s).
- Interleaved A/B non-MTP (`bench -p 2048 -n 128 -d 0 -r 1` ×2 each):
  pp2048 base 1619/1632 vs new 1645/1636; tg128 base 30.1/30.5 vs new
  30.5/30.4 — neutral.
- Interleaved A/B MTP (`bench --speculative mtp -p 2048 -n 128 -d 0,32768
  -r 1`): tg128 d0 base 34.76 → new **38.95 (+12%)**; tg128 d32768 base
  75.62 → new **79.27 (+4.8%)**; pp2048 neutral (1588.89/1388.53 vs
  1598.69/1397.87). This is the #707 win.
- #703 gate, sampled serving at concurrency 2, temp 1.0
  (`gufo-serving-bench.py --prompt-repeat 32 --max-tokens 128 -c 2`): new
  36.48 output tok/s vs base 34.53 (+5.6%), draft acceptance 63% on both
  (291/460 vs 175/279) — the gain is the longer drafts at occupancy 2, not
  sampling noise.

**Fork-specific fix on top of #707:** the first port hit
`hipErrorStreamCaptureUnsupported` during decode-graph capture (`bench -n
128`): the eager warm-up pass grew only the stream it ran on, and `WaitFlag`
later flips `stream_`, so capture could hit the other stream's cold arena and
`reserve`'s `hipMalloc` is illegal inside capture. Fix:
`qfn_mmq_equalize_stream_pools(device, warm, other)` in
`qfn_ggml_stubs.hip.cpp` (grows the second arena to the first's capacity via
a scoped `ggml_hip_pool_alloc`), called from the executor's warm-up branch
after `session.warmed_.insert(key)`. Upstream has no graph capture, so this
fix is fork-only.

---

## Recommended order

Working order, as of October 21 2026 (decode is already at upstream parity,
so prefill and loading lead). **Every item below has landed and been measured;
this block is history, not a backlog.** The rest of upstream up to 0.20.0
(`0c03748`) is either already in the fork or belongs to the tiered cache stack
the fork does not have.

1. ~~`#459` + `#481` + `#482` + `#633 Prepare`~~ done, see Tier 1.
2. ~~`#421` + `#463`~~ done. `#485` in progress — GDN row reuse
   landed (+1.75% pp2048 d0, +1.7% d32K); the remaining seven slices are
   listed in its section.
3. ~~`#470` — 2048 vs 4096 chunk sweep on Windows~~ done: 4096 alone was
   neutral to worse at every depth, so the constant stayed at 2048, and the
   full port (next-chunk n-gram gather) then measured pp4096 +5–7%,
   pp24576 +6.4%, pp65536 +6.6%. See its section.
4. ~~Loading-time investigation~~ done: the gap is Windows NTFS serializing
   unbuffered reads of the mapped shard, and the cached alternative thrashes
   the page cache; see "Windows loading path" under known differences.
5. `#571` / `#626` / `#622` — wide and long-context prefill kernels.
6. `#518` + `#650` — decode kernels, only after prefill lands and with a
   bit-identical check (decode is at parity today).
7. `#613` + `#603` — agent/rewrite decode; benchmark English vs multilingual
   and sampled extraction (watch the −5% case).
8. `#645` + `#415` — multimodal and sampled-request polish.
9. ~~Upstream sweep to 0.20.0~~ done: `#692` is a functional test only and
   `#540` needs the tiered cache (same disposition as `#680`); `#690` landed
   as the wide prefill routes, +10% pp470 and +13–14% pp1023 at d0 and d32K.

## Measurement log

Host: TheRock clang 23 / ROCm 7.15, gfx1151. Model
`unsloth/Qwen3.8-Flash-Next-GGUF` UD-Q4_K_XL, plus
`MTP\mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` where a row says MTP.
Baseline binary = fork HEAD `c85aada`; "tier 1" = `#459`/`#481`/`#482`/`#633
Prepare` applied. Both binaries keep identical compiler and dependencies.

### Tier 1, `gufo bench -p 16,64,2048 -n 16 -r 1 --validate-prefill 64`

| test | baseline | tier 1 | delta |
| --- | --- | --- | --- |
| pp16 | 135.41 tok/s | 134.80 | -0.5% |
| pp64 | 351.15 | 347.31 | -1.1% |
| pp2048 | 1419.66 | 1438.95 | +1.4% |
| tg16 | 27.23 | 27.34 | +0.4% |
| prefill validation | rmse 0.37, cos 0.99, max err 2.08 | identical | — |
| greedy text (seed 42, 32 tok) | reference | byte-identical | — |

One repetition each, so the throughput deltas are noise. Tier 1 is a Qwen27B
and Qwen-Image and DeepSeek change; this model only received the
`RoutedF16GEMMKernel` masked-blend edit, and it is neutral here. `#482` and the
Qwen27B half of `#459` are unmeasured on this host (no weights).

### MTP draft-depth sweep, `gufo bench -p 2048 -n 128 -d 0,32768 -r 2`

Tier 1 binary, no `--mtp-policy`/`--mtp-draft-vocab` (bench has no such
flags). Depth 32K rows decode a repetitive continuation, so their acceptance
is higher than depth 0 by construction; compare rows at the same depth only.

| config | pp2048 d0 | tg128 d0 | pp2048 d32K | tg128 d32K |
| --- | ---: | ---: | ---: | ---: |
| AR | 1478.20 | 27.22 | 1289.17 | 25.60 |
| MTP draft 3 | 1474.83 | 37.10 | 1271.41 | 54.14 |
| MTP draft 5 | 1465.03 | 36.98 | 1270.06 | 61.83 |
| MTP draft 7 | 1444.26 | 36.23 | 1261.83 | 65.72 |

Mixed-text decode peaks at draft 3; deeper drafts only win on repetitive
text, exactly as the upstream mixed/repetitive columns predict. Draft depth
also costs a little prefill (1-2%). Local production config uses
`--mtp-draft-vocab latin --mtp-policy survival`; these rows are the plain
MTP baseline and stay the reference for kernel A/Bs.

### #421 A/B, `gufo bench -p 2048 -n 16 -d 0 -r 5`

| test | baseline | #421 | delta |
| --- | ---: | ---: | ---: |
| pp2048 | 1436.33 ± 40.56 | 1460.77 ± 40.22 | +1.7% (inside noise) |
| tg128 | 27.22 | 27.60 | +1.4% (inside noise) |
| prefill validation | rmse 0.37, cos 0.99, max err 2.08 | identical | — |

Loading in the same run: 34.82 s versus 36.74 s before, which is run-to-run
variance, not a change. Kept because `#463`/`#485` build on its kernel shapes,
not because of this delta. These absolute numbers come from a slower machine
state than the `#463` rows below; compare deltas within a section, not across.

### #463 A/B, `gufo bench -p 2048 -n 16 -d 0,32768 -r 3`

Alternating in one session, no rebuild between the two binaries:

| cell | before (HEAD) | after #463 | delta |
| --- | ---: | ---: | ---: |
| pp2048 d0 | 1596.91 ± 8.55 | 1627.12 ± 5.10 | +1.9% |
| pp2048 d32K | 1445.21 ± 3.28 | 1487.96 ± 7.13 | +3.0% |
| tg16 d0 | 28.26 ± 0.41 | 28.32 ± 0.30 | neutral |
| tg16 d32K | 26.01 ± 0.22 | 25.82 ± 0.12 | −0.7% (noise) |

Loading was 36.08 s on the patched run versus 34.96–35.0 s before: no change.

**Machine-state drift.** An earlier baseline on the same day measured 1436.33
pp2048 and an early `#463` run 1649.78. The re-measured baseline in the same
session as the patch was 1596.91, so >10% of that apparent gain was the
machine, not the code. Rule: never compare across sessions on this host; keep
the baseline binary and run both in one sitting.

### Local method notes

- A/B binaries: `build/release/gufo-baseline.exe` (fork HEAD) and
  `gufo-tier1.exe` (Tier 1) are kept for alternation. Rebuild overwrites
  `gufo.exe`, so copy it aside after each accepted step and rename the new one.
- Output equivalence: `gufo bench` does not print a greedy hash on this path.
  Use `gufo prompt -m <target> -p "<fixed prompt>" -n 32 -t 0 -s 42 --think
  off --no-display-prompt` and compare text; the captured log's
  `[Model Load]` line differs even when generation is identical.
- Patch merge method: `git -C <upstream clone> show <commit>^:<path>` as base,
  `<commit>:<path>` as theirs, the local worktree as ours, one
  `git merge-file -p --diff3` per file, then resolve only real conflicts.
  Worktree is CRLF; export blobs to LF first or every line conflicts.
- Upstream clone: `%TEMP%\opencode\gufo-linux`
  (HEAD `270b533`). The fork's `origin` is the Windows fork; `fee9d2a` is a
  content-equivalence base, not an ancestor.



- Use the same TheRock ROCm 10.0.0 / clang 23 build for A/B.
- Require bit-identical logits or output hashes for every kernel port.
- Measure with alternating A/B runs after the GPU is cool; `gufo bench` for
  native pp/tg, plus the HTTP path for served numbers.
- For sampled requests, also compare distributions; a faster sampler must not
  change the result.
- After each item, record the local before/after numbers here rather than only
  in the commit message.

## Known local/upstream differences

- The fork already has Windows tuning switches documented in
  [WINDOWS.md](WINDOWS.md).
- The fork already has a Latin-only draft vocabulary; #603 is incremental.
- The fork already compacts sparse selections inside `AttentionKernel`;
  #622 is incremental.
- The fork already uses 128 n-gram readers; #551 is not needed.
- The fork’s prefill chunk is 2048 for a measured reason; #470 must beat it on
  Windows, not just on Linux.
- `docs/WINDOWS.md` is the source for Windows-specific runtime behavior and
  environment switches.

### Windows loading path (investigated, not changed)

Local load stays at 34.7 s warm and 45–59 s cold against the upstream 16.42 s.
`WeightUpload` is the only loader that reopens the shard with `O_DIRECT`;
`compat/win32/posix.cpp` documents why that costs here: NTFS serializes
unbuffered reads of a file that is also mapped, and the GGUF is mapped. A
single-thread buffered read of one shard measures 2.35 GiB/s, so the measured
3.0 GiB/s aggregate is consistent with one serialized stream rather than
sixteen.

Reopening with `O_CONCURRENT_RANDOM` (cached overlapped) removes the
serialization but cannot be kept: the 103.69 GiB device allocation plus a
103.69 GiB file that becomes page-cache resident exceeds the host's 128 GiB, so
repeated loads measured 29.15 s and 53.54 s — faster at best, unstable in
practice. The experiment was reverted; `O_DIRECT` stays until the shard is no
longer mapped while it is read.

Measured 2026-10-24, the cheap version of #738: `WeightUpload` read tensor
ranges with `memcpy` from the shard's existing mapping (`GgufMappedRegion::data`,
no `pread`, no `O_DIRECT`, no page-cache duplication) instead of reopening the
shard. Interleaved `bench -p 16 -n 8 -r 1` pairs on UD-Q4_K_XL:
load 51.56 / 47.90 s (O_DIRECT) vs 50.62 / 55.69 s (mapped). No win, reverted.

The reason is the drive, not the read path: the loader moves 103.69 GiB in
48-52 s, i.e. 2.0-2.2 GiB/s, and a plain multi-threaded buffered read of the
same shard on this host measures 0.5 GiB/s (one thread) to 1.3 GiB/s (sixteen).
The loader is already at the disk ceiling, so the 16.42 s Linux figure is
page-cache residency (100+ GiB of it) rather than a reader implementation gap.
Loading is closed as an I/O-capacity item: no kernel or platform port changes
it on this host.

## External repos survey 2026-10-25

Surveyed for portable performance work: `kaelow/qwenllama.cpp`,
`oRKLLM/llama.cpp-rockchip`, `ikawrakow/ik_llama.cpp`, `gufo-org/gufo`,
`niko1221/strata`, `jesdga95/basalt`, `wallawalla47/infernix`,
`haloforge-labs/bubo`. Survey clones under `%TEMP%\portscan` (throwaway;
re-clone from those URLs). Local fork base at survey: `561c532e`.

Upstream gufo second pass `aae1ac4..5eedd09` (10 commits): nothing to port.
`2765d65` (#794) fills device-resident weights from the shard file on Linux —
the Windows `UploadDeviceRegions` already does exactly this. `5eedd09` (#802)
bundles the LLVM OpenMP runtime; `tools/windows/package.ps1` already ships
`libomp140.x86_64.dll`. `43deb1e` (#778) is EmbeddingGemma, not in the fork.
The rest is CI and functional tests. Next gufo sweep starts from `5eedd09`.

### [-] Strata V2K grouped decode experts (from bubo `296c8ef8`) — rejected, removed

`haloforge-labs/bubo` ships the MIT Strata Q4_K grouped-expert decode kernels
already adapted to HIP/gfx1151 (wave32 x 8 waves, 4 rows per wave, Q8_1
activations, 82 KiB scratch). Ported and A/B'd 2026-10-26 (`bench -p 1 -n 128
-d 32768 -r 2`, MTP Q8_0): tg128@d32768 96.54 ± 3.51 off vs 98.23 ± 3.70 on,
+1.8% inside run-to-run noise, AR unchanged. It cost 678 lines plus a vendored
MIT kernel for a default-off branch, and the only gate was byte-identical
output with the switch off, so it was reverted. Bubo also defaults it off.

### [-] Strata hipBLASLt tuning tables for gfx1151 — closed 2026-10-26

`niko1221/strata` bakes per-shape hipBLASLt solution IDs
(`src/prefill/hipblaslt_tuning.hpp`, `STRATA_HIPBLASLT_TUNING_V1`) and ships a
measured gfx1151 table for Qwen3.8-Flash-Next under
`bench/results/2026-10-05-community-gfx1151/gfx1151-*-tuningTables.json`.
This fork's `qwen38_flash_next/kernels/rocm/blaslt.cpp` takes heuristic
candidate 0 of 16. Port = pin known solution IDs when the arch family and
hipBLASLt version match, validate with `matmulIsAlgoSupported`, fall back to
the heuristic otherwise. Do not port their kernels directly; they are CUDA
`.cu` (the V2K port above is the already-adapted path).

Checked 2026-10-26, deprioritized to near-zero:

- Version mismatch confirmed: their table targets hipBLASLt **1.5.0** / HIP
  runtime `7.17.26392` (`prefill-ab.md`); this build links
  `build/release/libhipblaslt.dll` **1.4.1** (ROCm 7.15.26333). Their header
  gate rejects a mismatched table, and solution IDs are not transferable
  across hipBLASLt versions. Porting the table as-is is impossible; the real
  port would be their tuner (`tools/hip/tune_hipblaslt.cpp`) to regenerate a
  table on our 1.4.1.
- Their headline is not our gap: the tuning table took *their* engine from 251
  to 529 pp tok/s because its default was plain hipBLAS. This fork already
  does pp1023 ≈ 1400 / pp2048 ≈ 1543 tok/s, and routes its largest GEMMs to
  own kernels (`OwnF16`/`OwnBf16`), so the pool of shapes a tuned hipBLASLt
  could fix is small. Their dense MMQ (+0.2%) and shared-expert stream
  (±0.1%) arms were measured neutral too.
- Our plans require `workspace == 0` for determinism; the fast hipBLASLt
  solutions generally want tens of MB of workspace, which changes K-reduction
  order and breaks the bit-identical acceptance rule.

### [x] Bubo NPU prefill offload (big-ticket) - DONE 2026-10-27, made a gain 2026-10-28

`bubo src/npu/` (~30 files, adapted from the MIT fork `mikealanni/gufo`):
offloads eligible Q8_0 projections in complete 4096-token prefill groups to
XDNA2 through a persistent XRT context (BFP codec, pinned xclbin artifacts,
`GUFO_NPU_*` environment). Synced to bubo tip `51d14955` in one pass (commit
`83dd5da3`): module, L-REL-2 GPU chunk retry, fault/guard stack, tests and
docs — see `docs/npu.md` and `docs/WINDOWS-DEV.md`. The port itself has no
drift from bubo; the two defects below are bubo's defaults meeting this host.

Calibrated 2026-10-27 on the 32 GB BOSGAME host (`-p 8192 -n 1 -r 1
--temperature 0 --speculative off`, AR, one process at a time): GPU-only
1608.09 tok/s, NPU guard-on 1563.61 (Default pmode) and 1558.65
(`xrt-smi configure --pmode performance`), NPU guard-off 1527.68, and the
installed bubo 0.1.0 package 1520.89 on the same file and arguments. That
reading — a net loss in every configuration — was a configuration artifact,
not the lane: 7 % of it was the shared-expert lane and about 3 % the chunk cap.

Both fixed 2026-10-28 (`pp8192`, `-n 128 -r 2`, guard off, 8192-token chunks):

| configuration                          | tok/s   |
| -------------------------------------- | ------- |
| GPU only                               | 1655.49 |
| NPU, current defaults                  | 1689.96 |
| NPU, shared-expert lane on (`SHEXP=1`) | 1566.54 |
| NPU, slices 12                         | 1426.85 |
| NPU, guard on                          | 1658.92 |

- `SHEXP` now defaults off (`staging.cpp`, `staging.hpp`). The lane's gate/up
  GEMMs are at most 1024 rows; one dispatch costs more than the GPU work it
  removes and the stream waits on it 47 times per chunk (`stall_ms[shared]`
  249-325 ms per 8192-token chunk).
- `engine.cpp` no longer caps a chunk at 4096 tokens when the NPU is on. A lane
  takes every whole 4096-token group in the chunk (`QualifiedChunk` and
  `HipLinearZTransfer` already held up to four), so the GPU keeps its 8192-token
  batching. `prefill_plan.hpp`, which encoded the old cap and had no caller
  outside its own test, is gone.
- `GUFO_NPU_GUARD` now defaults to `log` instead of `on`. The sampler reads
  whole-chip RAPL, which this host exceeds with the NPU idle
  (`chunk_means_w=[112.0, 85.9, 83.6] > 82.0`), so a hold can only switch off a
  lane that now wins: 1658.92 held against 1689.96 un-held.

Slice count is a flat plateau at 5-6 and a cliff at 12, where the NPU is the
critical path (`stall_ms[linear]` 616-851 ms per chunk). Default slices 5 and 6
measure 1691.64 and 1689.96, so 6 stays (the upstream value). The remaining
ceiling is arithmetic: 4.64 TFLOP per 4096-token chunk in about 2.4 s is about
1.9 TFLOP/s effective against roughly 100 TFLOP/s for the GPU's prefill here,
and the lane issues 216 XRT runs of 1-3 ms dispatch each per chunk. A wider `n`
in the kernel would cut that; it needs the AIE sources, which are not in this
tree. PMODE still makes no difference.

### Already covered or not applicable

- bubo `00c45dde` (fewer host round trips per MTP cycle): the fork has it
  (`EnsureFrontier` in `qwen38_flash_next/engine.cpp`).
- bubo sampling-perf commits (`fcc9d940`, `62d1ebe5`, `17eb747b`, `1d0d90cf`,
  `53a419c5`, `66af5b89`): they optimize EOG/counterfactual paths in
  `src/core/sampling.cpp` that only exist after bubo's behaviour port; this
  fork has no EOG/counterfactual machinery, so they do not apply.
- `kaelow/qwenllama.cpp`: tracks upstream llama.cpp (Metal/OpenCL/Snapdragon
  churn), no AMD/gfx1151 custom work.
- `oRKLLM/llama.cpp-rockchip`: RK3588 NPU llama.cpp backend; wrong hardware
  and ggml architecture.
- `ikawrakow/ik_llama.cpp`: CPU/TBLAS focus; our bottleneck is GPU decode.
- `jesdga95/basalt`: NVIDIA Blackwell (sm_120) NVFP4 plus peer-GPU expert
  tiering; unified memory makes that design moot here.
- `wallawalla47/infernix`: RTX 5090 only (pinned-RAM experts over PCIe, NVMe
  n-gram reads); same reasoning.

## Host CPU review 2026-10-26 (qwen38_flash_next)

Static review of the model's host-side code (engine, ngram, prompt lookup, MTP
policy/sampling, cpu_ops, reference). The hot decode path is already tight:
no per-token allocations, string building or map lookups; the vendored mmq
kernels are excluded (upstream-tracked, see `mmq/VENDOR.md`). One real defect:

- `[x]` **RoPE recomputed its transcendental tables per head** in
  `cpu_ops.cpp::Rope` and in the mrope lambda of `reference.cpp`.
  `pow/cos/sin` depend only on the pair index (and its mrope axis), never on
  the head, yet were called `heads x rotary/2` times per token. Hoisted to
  `rotary/2` per call; results are bit-identical (same operands, same order).
  These paths run per token in the CPU reference oracle and the reference
  probe, so the fix is exactness-preserving where output is compared against
  the GPU.

Rejected as not worth changing: `MtpAcceptEstimate`'s linear bin scan and
`MtpLengthState::Observe`'s per-token loop (8 and ~30 elements, negligible);
`LatinTextVocabulary` (one-shot load-time vocab filter); `PlatformTuning()`
per-step calls (Meyers singleton, a load + branch, no measurable gain).

## External repos survey 2026-10-26

Re-fetched all eight repos under `%TEMP%\opencode\portscan`. Nothing new is
portable; details per repo:

- **gufo-org/gufo** `5eedd09..16e8ed47` (10 commits): nothing to port.
  `f465f15f` (#805, "preserve concurrent cached PLE reads") is the only
  Windows item: upstream's `ReadAt` issued overlapped `ReadFile` without an
  `hEvent`, so a cached read that went `ERROR_IO_PENDING` could not be waited
  on safely. This fork's `compat/win32/posix.cpp` `pread` path already sets a
  thread-local manual-reset event, resets it before each call, and waits with
  `GetOverlappedResult`; ngram already opens `O_CONCURRENT_RANDOM`. Covered.
  `1b8ad798` (#773, stable prompt-cache boundary after system prompts) was
  **reverted the same day** by `24796139` — do not chase. The rest is the
  `/embeddings` endpoint (#813), image `detail` bounding (#774), embedding
  truncation (#765), gcc16 include fix (#782), and CI. Next sweep from
  `16e8ed47` (v0.25.0).
- **niko1221/strata**: swept 2026-10-27 from `4b9e05a` to post-0.2.7 (~360
  commits). Ported: 8192-token prefill chunk (`kPrefillChunkTokens`). Not
  applicable: scheduling asymmetry (`63b8a8d3`), head 8-column pass
  (`e4328457`, already satisfied), long-context select (`b434a8aa`, ceiling
  <1% of a step), KVA, the DS4-only drafter bits. Details in
  [STRATA-SPEC-REVIEW.md](STRATA-SPEC-REVIEW.md).
- **haloforge-labs/bubo**: no new commits since 2026-10-13; V2K stays rejected,
  NPU offload sync landed 2026-10-27 (see the DONE entry above).
- **jesdga95/basalt**: 18 new commits, all CUDA sm_120: multi-card expert
  tiering, peer-GPU KV lending, per-card prefill pipelines. Their "one copy of
  window tokens/steps/positions" H2D batching targets PCIe latency; on unified
  Strix Halo memory there is no such copy. Not applicable.
- **wallawalla47/infernix**: 24 new commits, all CUDA (sm_100/120). Only
  conceptually interesting item is `0f5707c`/`070b91f` "gdn tree closed form"
  (analytic parallel scan over MTP draft trees for the recurrent state,
  dropping per-draft sequential updates): +35% tg on their 35B, but −6% to −31%
  on several others (their own numbers), warp-intrinsic CUDA, and needs a
  correct associative delta-rule composition — a research kernel, not a port.
  Watch list only.
- **kaelow/qwenllama.cpp**: unchanged verdict; last commit 2026-08-31, tracks
  upstream llama.cpp (BeeLlama merge), no AMD/gfx1151 work.
- **oRKLLM/llama.cpp-rockchip**: corrected 2026-10-26 after re-checking the
  tree — this is not NPU-only. `origin/master` carries a second lineage: the
  **TurboQuant+** llama.cpp fork (`TheTom/llama-cpp-turboquant`) with lossy
  KV/weight codecs `TQ3_1S`/`TQ4_1S` (Walsh-Hadamard rotated polar quant,
  claimed ~4.6x KV compression at ~1% PPL). Verified `TQ4_1S` kernels exist
  only for CUDA (`mmvq-tq.cu`), Vulkan (`mul_mat_vec_tq4_1s.comp`) and SYCL —
  no HIP path to adapt, and gufo is not llama.cpp regardless. A lossy KV codec
  is a capacity feature that changes KV values, so it fails the
  bit-identical acceptance rule by construction; out of scope as a performance
  port. The `ggml-ork` part (tip `2d6caf8`) stays wrong hardware (RK3588 NPU).
- **ikawrakow/ik_llama.cpp**: unchanged verdict; CPU/TBLAS focus.

Net: zero ports today; the Bubo NPU prefill offload was synced on 2026-10-27
(and still needs real-hardware calibration).

## Upstream sweep 2026-10-27 (`16e8ed47..9974cb4c`, 14 commits)

One performance item to port, and it targets the one metric that is behind:

- `[x]` **`538e2fd7` #758 "faster Flash-Next prefill with chunked DeltaNet and
  stream overlap"**. Upstream gains pp512 +4.9%, pp2048 +4.1% (1,741 →
  1,811.71), pp4096 +4.3%, d16K pp2048 +4.0%; GDN call at pp512 −30%.
  Quality gate: overall NLL +0.0021 (noise), chat +0.0145 (small real rise,
  from the fused gated norm); all 512/2048-token outputs preserved; the two
  W8A8 tile swaps are bit-identical. Four retained parts, portable in
  ascending risk:
  1. Row-first W8A8 tile (32 rows, `v_msk=false`) for mixer down at ≤1024
     tokens; falls back at >1024. Bit-identical; touches the w8a8 section of
     `kernels.hip.cpp`.
  2. Chunked WMMA DeltaNet for row-split prefill ≥256 rows (32-token chunks,
     F32 state kept in the WMMA accumulator; gated norm fused inside the
     scan). New kernels `GdnChunk{NormWmma,PrepareKernel,ScanKernel}` plus
     `GdnChunkedScanAvailable()`; gated on `__clang_major__ >= 23`, which the
     TheRock clang 23 build passes, but the no-spill claim (237 VGPR) was
     measured on clang 24 — verify `GdnChunkScanKernel` spill-free on our
     toolchain before trusting the gain (clang 22 spilled and was slower
     than the row split). `convolved` fast path only; checkpoints snap to
     chunk boundaries; keeps the row-split fallback.
  3. Side-stream overlaps through event edges (`Executor::side_stream_`,
     `Moe()` starts the shared expert beside routing; `LinearAttention`
     moves the Z rows' tiles to `z_stream`): shared expert −65 ms/48-layer
     pass at pp2048. Needs `DenseF16SsmGemm`/`GatedDeltaNet` signature
     changes and our graph-capture interplay checked — upstream's earlier
     multi-stream decode experiments regressed decode −11% before #735
     narrowed the waits; do not land the copy before measuring decode too.
  Also ports the lossless `gdn_ops_test`/`f32_reference` fixtures for the
  chunked scan. Do not blind-cherry-pick: the fork diverged in all four
  touched files; adapt into `src/models/qwen38_flash_next/kernels/rocm/`.
  Landed 2026-10-27 (items 1 and 2 only, details in
  [PORT-758.md](PORT-758.md)): Windows release, one run per binary, pp512
  1,176.89 → 1,203.29 (+2.2%), pp2048 1,645.26 → 1,718.11 (+4.4%), pp4096
  1,642.46 → 1,705.69 (+3.9%), tg128 within noise. `GdnChunkScanKernel` is 234
  VGPR with no spills on TheRock clang 23, so the clang gate is accurate here.
  Item 3 was skipped: both overlaps interleave with `#ifdef GUFO_NPU` code
  upstream does not have (shared-expert scratch shared with
  `npu::BeginProjection`, NPU Z-prefix row split already inside
  `DenseF16SsmGemm`), and the measured prefill gain already matches upstream
  without it.
- Not applicable: `9974cb4c`/`f86cd0d9`/`b2fdc6ac`-era CI and nix (Linux
  toolchain, ROCm 10.1-only), `4a4a47c1` (patched-ROCr RPATH loading, Linux),
  `c0e0be58` (quality fixes for the ROCm 10.1 compiler; we build TheRock
  10.0 on Windows), and the embedding/serve features (`1c62f0a9`, `e472f833`,
  `ec4aacba`, `5efd8b77`, `c811b451`).

Next sweep from `9974cb4c`.

## Upstream fix 2026-10-27 (`c92b19c5` #850, 1 commit)

A quality fix, not a performance one, and it takes back item 2 of #758:

- `[x]` **`c92b19c5` "remove lossy chunked DeltaNet prefill"** — landed here in
  upstream's shape: `GdnChunkPrepKernel`, `GdnChunkScanKernel`, the fused gated
  norm, `kGdnChunk*`, `GdnChunkedScanAvailable()` and the chunked branch of
  `GatedDeltaNet` are deleted (`kernels.hip.cpp` −571 lines, one inserted);
  `kernels.hpp` loses the declaration and the chunked wording of the `z_ready`
  doc; `gdn_ops_test` drops `RunChunkedCase` and its three widths. The row
  split, the W8A8 tiles, the `z_ready` wait and the epilogue stay.
  Upstream's reason: the scan's F16 Q/K/T/P operands put the layer error 500×
  above the F32 recurrence (2.6e-4 vs 5.1e-7 relative RMS), chat-prompt NLL
  +0.0145, and a 299-token tool prompt raised the `<` vs `Hello` gap to 1.4
  nats, so a `literal_protocol_raw_xml` case answered "Hello! I'm here to
  help…" at temperature 0 where llama.cpp b11382 echoes the literal. About 4%
  of prefill does not buy that.
  Local cost (Windows release, UD-Q4_K_XL + shared MTP, `-p 512,2048 -n 64
  -r 3 --speculative mtp`, two alternated rounds): pp512 1,181/1,195 →
  1,179/1,174 (−0.9%), pp2048 1,596/1,596 → 1,576/1,546 (−2.2%), tg64
  52.7/53.4 → 53.3/53.3 (noise). `--validate-prefill` at 512/1024/2048 does
  not move (rmse 1.1985/0.3378/0.3781 → 1.2065/0.3506/0.3487, cosine 0.962/
  0.993/0.993 → 0.955/0.992/0.994): the batched-vs-sequential gap at that
  length is the attention batching difference, not the recurrence, so it is a
  regression gate only. Greedy (`--speculative mtp`, `-n 48 -t 0`) is scoped as
  expected: a 70-token and a 115-token prompt are byte-identical across the two
  exes, a ~1.1K-token doc-continuation prompt diverges in its first reasoning
  tokens, and a ~1.1K-token tool prompt happens to agree. So the fork does not
  reproduce upstream's `literal_protocol_raw_xml` flip on this quant/template,
  but its prefill arithmetic does change for long prompts.
- Consequence: item 3 of #758 (side streams) is the remaining lossless prefill
  candidate; upstream measured it at 1,331/1,855/1,916 against 1,286/1,858/1,909
  with the scan gone (+3.3% pp512, neutral pp2048, +0.4% pp4096).

## Upstream fixes 2026-10-29 (`c92b19c5..1fc829ea` #849, #858, #788)

Three correctness fixes, hand-ported hunk by hunk (the fork shares no history
with upstream, so no patch applies):

- `[x]` **`81ff13c3` #849 "bound draft-ID remapping and block selection by
  their buffers"** — the device supplies positions while the host sizes the
  rows, so after a ring wrap `complete`, `n_kv / ratio` and the sparse walk ran
  past the mask and score rows. `SelectScoreKernel` guards `b >= max_blocks`,
  `SelectMarkKernel` clamps `complete` to `max_blocks`,
  `CompactSelectionKernel` and `AttentionKernel` clamp to `mask_words * 32`,
  and `RemapDraftIds` takes `table_rows` (`kMtpDraftExtraRows` at all four call
  sites) and maps a row past the table to `UINT32_MAX`, the empty-slot value.
  Tests: `CheckPositionPastRows` (select_ops), `CheckPositionPastMask`
  (attention_ops, walk and compact list), `CheckRemapDraftIds` (mtp_ops).
- `[x]` **`abbc5cb8` #858 "retry any failed unbuffered weight read through the
  buffered file"** — `weight_upload.cpp` no longer fails the load when an
  `O_DIRECT` read errors; the buffered `ReadFully` retries the whole slice and
  reports its own `errno`. The test interposes `pread`/`pread64` and fails
  every `O_DIRECT` read, then checks the bytes and the fallback count.
- `[x]` **`7b94a6a3` #788 "run Q8_0 inject and alpha/beta weights on their F32
  kernels"** — artifacts that store `hc_*_inject` and `ssm_alpha`/`ssm_beta` as
  Q8_0 now upload them untouched and expand them to F32 once the disk pipeline
  drains (`ExpandQ8_0Kernel`), so the hyper-connection inject uses its fused
  F32 epilogue and alpha/beta take the F32 stack's F16 route, the way the
  official F32 GGUF runs. `ExpandedQ8_0Tensors()` counts them for a one-line
  `q8_0_expanded` loader warning. Test: `CheckExpandQ8_0` (projection_ops).
- Not ported: #854 (YaRN — no `yarn` identifier in this tree), #840
  (deepseek), #857 (nix). Still open: #740 growable arena, #708
  device-resident weights, #779 masked 16-row prefill GEMM, #810 Windows
  model-bench, #758 item 3 (side-stream overlap).

## Upstream sweep 2026-10-30

Swept `1fc829ea..4ab04ab8` (11 commits). No immediate-performance port landed.

- `[x]` **`72dc1a0` #874 "tune Qwen3.8-27B verification GEMM geometries at
  2-8 rows"** — new `verify_gemm_27b.hip` (tuned tile geometries for the 27B
  dflash verification GEMM at 2–8 rows) plus a sweep tool; hooks into
  `batched_decode.cpp` and `dflash/executor.cpp`, both present in the fork.
  Was deferred for lack of a Qwen27B GGUF; the kernel, CMake entry and all
  three call sites landed independently in `ac25adc5`/`2fc5d69f`/`57161f0e`/
  `0236a1b3` with fork-native Windows tuning that goes beyond upstream's
  geometries. The remaining upstream delta is only
  `tools/qwen27b/verify_sweep/` (sweep harness + README), ported 2026-11-08
  so geometries can be re-swept now that a 27B GGUF is available.
  Swept 2026-11-09 on the Qwen3.8-27B TurboFCFusion IQ4_XS GGUF (DavidAU
  merge): added IQ4_XS entries for attn_gate 6144x5120, ffn_down 5120x17408
  (rows 2, 4-8), ssm_alpha 48x5120, ssm_out 5120x6144, packed ffn_gate+up
  34816x5120, attn_k 1024x5120, attn_q 12288x5120 (+13-48% over generic), and
  Q5_K attn_v 1024x5120 rows 2-7 plus ssm_qkv rows 5 (+6-53%). Re-sweep
  confirmed production hits every new shape (residuals ±2%); each candidate
  was verified bit-exact against the generic dispatch on real weights. The
  merge GGUF itself is not servable here (chat template SHA not pinned).
- Not ported: `538f6e4` #866 (WMMA prefill past 262,144 visible tokens — at
  262,144 ctx the live extent is exactly 2,048 words, inside the old cap, so
  no gain here; port only if contexts > 262,144 are planned; manual merge
  into the diverged sparse-window mask build), `34ebb5f` #872 (/Ob2 — the
  fork's `CMAKE_HIP_FLAGS_RELWITHDEBINFO` is plain clang `-O2` with no /Ob1,
  so the noinline-on-device issue does not apply), `19968dc` #830
  (qwen-image streams weights instead of reading the mapping — the fork fixes
  the same pinned-page-cache stall its own way: `UploadMapped` in
  `qwen_image_21/hip/kernels.hip` copies through pinned staging rings),
  `6feba90` #856 (MiniMax H3 on Windows — the fork muxes H3 video through the
  ffmpeg subprocess pipe in `media.cpp` and has no `media_windows.cpp`; port
  the native path only if an H3 run on this host fails without external
  ffmpeg), #860, #870, #869, #811 (features/CI), `e011849` #868 (fork has no
  `windows-build.yml` release packaging). Still open upstream: #740
  growable arena, #708 device-resident weights, #779 masked 16-row prefill
  GEMM, #810 Windows model-bench, #758 item 3 (side-stream overlap).

Next sweep from `4ab04ab8`.

## Port 2026-10-30: confidence-gated MTP chains (`5d66de8c` #882)

Ported upstream `5d66de8c` "perf(qwen38-flash-next): end MTP chains at the
first unconfident draft" (committed 2026-10-30 14:17 +0100, after the sweep
above). Upstream measured +0.5 greedy / +1.8 repetitive tok/s on a 5-prompt
decode bench; it directly targets the fork's #1 limiter (MTP acceptance,
see AGENT-SESSION.md Bubo comparison).

Mechanics: greedy chains stop at the first draft below
`kMtpGateProbability` (0.85, the head's softmax confidence read back per
draft token by the new `ArgmaxConfidence` kernel); sampled chains stop at
`kMtpSampledGateProbability` (0.95, host-side q). Jointly planned greedy
batches also drop a stopped peer's last draft below
`kMtpBatchDropProbability` (0.6) so the anchor decodes as an ordinary step.

Fork divergences kept: `gpu_verification = gpu_greedy` (no
`CanCompactMtpVerification` port), the `fast_sampling` compact-sampled
pricing, the `sampled_subset_cost` re-pricing (width is non-const for it),
the `mtp_survival` width branch plus the new `max_draft_tokens` clamp, and
prompt-lookup gating. The batch loop's GateStops block drops upstream's
`stop_at_eos`/`AppendLookup` lines (the fork handles both in
`PrepareDecode`).

Validated without the engine (it hosts this session): full cpu-test build,
109/109 ctest pass, `gufo_qwen38_flash_next` compiles in the gpu-test HIP
preset, changed regions clang-format clean (the repo-wide check-format
failure predates this port: 319 violations in engine.cpp at HEAD).

Engine validation 2026-10-30 (idle engine, alternating A/B, baseline =
worktree `gufo-base-5ffd` at `5ffd6c84` built with the documented HIP
flags; model UD-Q4_K_XL + shared-Q8_0 MTP sidecar, snapshot `38bb39ee`):

- Greedy byte-identical: PASS. `gufo prompt -n 64` haiku, MTP+prompt-lookup,
  t=0: outputs identical (only model-load wall time differed).
- Decode bench, 3 alternating rounds `-p 2048 -n 128 -d 0 -r 1` greedy:
  tg median 62.75 (base) vs 62.60 (cand) tok/s — parity, delta inside
  round-to-round spread. pp2048 median 1597 vs 1621 (+1.5%, base's own
  spread is 1597–1615; treat as neutral-to-slightly-positive). Greedy
  acceptance identical (88/127, 40 cycles) both binaries — expected: greedy
  bench anchor chains stay above the 0.85 gate.
- Sampled smoke `-t 0.8 -s 7`, 80 tok: clean, coherent.
- agent-session.py replay (serve t=1.0 top-p 0.95, 10 turns): median decode
  **43.6 → 44.5 tok/s (+2.1%)**; warm-turn behavior identical (re-read
  12.6% both, ttft ~0.47 s); gains concentrate in late turns (7–10:
  38.1→43.5, 31.8→35.6, 36.2→41.7 tok/s) where sampled drafts dip below
  the 0.95 gate — consistent with the mechanism, not noise pattern.
- No batch-drop anomaly: per-request acceptance in bench trace unchanged.

Next sweep from `5d66de8c`.

## Upstream sweep 2026-10-30 (second): 192b75a (#875) ported

One commit since `5d66de8c`: `192b75a` "fix(qwen38-flash-next): keep
prefill rows independent of the pass route" — numerics pinning, not a
speed change: pinned `__fmul_rn`/`__fmaf_rn` dot chains and `__fadd_rn`
column sums in the HC mix epilogue, inject and both combines,
`SsmConv4Value` moved above and shared with `SsmConv4Kernel`, a
`kPinnedOrder` template flag on the A8 WMMA GEMM in
`prefill_quant_gemm.hpp` (enabled for the wave64 W8A8 instantiation),
and `blaslt.cpp` `OwnF16` keyed on `(type, k)` so every F16 `k == 2560`
projection runs on `UnquantizedF16Gemm` at any token count.

Fork divergences at merge time: the fork's `RoutedGatedF16Gemm` takes an
explicit `tile_rows` (the new test helper passes 128); the fork dropped
`PrepareW8A8GemmWave64` and `CheckW8A8Tail` and kept its own
`AssignError`/`Prepare` in `blaslt.cpp` (updated there for the new
two-argument `OwnF16`); two `std::size_t{t}` list inits in the upstream
test needed explicit casts for this clang.

Validated: gpu-test build and, on gfx1151, `hc_route_ops` (new),
`blaslt_ops`, `gdn_ops`, `hc_mix_ops`, `projection_ops` and
`routed_wmma_ops` all pass — bit-identical rows across pass widths
("0 of 10,361,600 values differ", "pass widths … exact"). They are
bit-comparison tests with no timing content, so they ran with the
serving engine up; the no-op-for-speed claim itself is upstream's and
gets checked in the next idle-engine pp/tg run.

Next sweep from `192b75a`.
## Upstream check 2026-10-31: nothing new to port

Fetched `gufo-org/gufo` `origin/main`; the tip is still `192b75a`, the #875
commit already ported. No open upstream item was closed since the 2026-10-30
sweep, and the open list is unchanged (#740 growable arena, #708
device-resident weights, #779 masked 16-row prefill GEMM, #810 Windows
model-bench, #758 item 3).

The pending speed check on #875 was settled on an idle engine: pp2048 at d0 is
1635-1668 tok/s on the current HEAD (traced and plain, one binary), inside the
1613-1631 band the step-2 pass recorded before the port, so the commit stayed
a numerics-only change as upstream claimed. The prefill trace work of the same
day is in `docs/PERF-REVIEW-PLAN.md`; it closes the "needs a fresh per-kernel
trace" item with a Windows-only measurement.

## Port 2026-11-01: fused GDN prefill kernel (`a6c53a6` upstream #895)

Ported from `gufo-org/gufo` main by hand (no shared history):
`GdnEpilogueRow` and `GdnPrefillKernel<GdnOutput>` (8 waves/block, one value
head per block, 3-window-ahead LDS staging, `s_waitcnt lgkmcnt` barriers) into
`kernels.hip.cpp`, and the `GatedDeltaNet` host rewrite that routes the
`row_split && d == kGdnDim && !snapshots` prefill branch through one fused
launch (z waited before it) and leaves `qn`/`kn`/`raw` untouched. Fork
adaptation: no `GdnCheckpoint` and no `out_half_stride` (upstream gained both
in commits this fork never took); `out_half` keeps the plain `row * d` offset.
The separate `GdnKernel` route, batch path and `GdnEpilogueKernel` are
unchanged; `GdnPrepKq`/`GdnPrepAb`/`GdnRowSplit` kernels are now unused and
left in place.

Gates (Windows, release build, idle engine):
`qwen38_flash_next_gdn_ops_test` passes (fused route ≤ 5.9e-6 vs F64
reference, split passes of 99 rows exact); greedy 64-token haiku output
byte-identical to the pre-port binary; `--validate-prefill 512` improved
against the sequential reference (rmse 1.207 → 0.784, cosine 0.955 → 0.977);
pp2048 1650 ± 11 → 1671 ± 9 tok/s at d0 (+1.3%), 1468 → 1482 at d16384
(+1.0%), tg128 unchanged. Upstream's -18% is GDN-kernel-only; GDN is one
slice of end-to-end prefill.

Next: `9fbe751` #890 (register-resident routed prefill experts).

## Upstream sweep 2026-11-02: `a6c53a6..9b3b1f4` (plus `192b75a..a6c53a6` misses)

Fetched upstream `origin/main` = `9b3b1f4`. Triage of everything since the
#895 (fused GDN) port, plus the commits that landed beside `a6c53a6` and were
never triaged:

### Port candidates, ranked

1. `[x]` **`9fbe751` #890 register-resident routed prefill experts** (already
   the standing "next"). Upstream (measured on a production fork at 4,096 /
   26,541 rows): routed down Q5_1 21.1→23.8 / 25.1→30.6 TFLOPS, Q8_0
   17.8→20.4 / 23.6→29.0; gate/up Q4_K 26.7→28.3 / 32.6→33.1. End to end
   `gufo bench` pp16384 1,590→1,626 (+2.3%). Fork state checked:
   Ported 2026-11-06 in `41784aa8` (was: `executor.cpp` still runs the pre-#890 design (16/48-row
   `RoutedF16Gemm`/`RoutedGatedF16Gemm`, per-launch pinned tile map), so the
   whole kernel rewrite (`RoutedDownF16Kernel`, `RoutedPairF16Kernel`, shared
   128-token map) is a hand merge, ~1,000 lines into a diverged
   `kernels.hip.cpp`. Gates exist: `routed_wmma_ops` bit-identity
   (`CheckPassRoutes` to add) + greedy haiku. Largest remaining prefill item.
2. `[x]` **`eb1d52e` #894 one-launch decode HC mixer** — `HcMixQ8Fused` runs a
   decode batch's combine + Q8_0 down/up + SiLU + epilogue in one launch
   (1–8 rows): mixer T1 47.8→44.5 µs, AR decode 28.8→29.7 (+3%), C4 MTP wall
   76→80 (+5%). New kernel + executor route in the fork's HC decode path; the
   fork's HC stack diverged (MoE-fused F16 combine, fused HC down #485), so
   port the launch-site selection by hand. Byte-identity gates in
   `hc_mix_ops` replay.

   Ported 2026-11-02: kernel block + HcFusedMix copied from upstream (added InjectParts, SiluScaleQ8_1 the fork lacked); PendingCombine handshake - Combine(..., next) defers the Q8_1 combine when the next layer mixer fits FusedMixer (hc_count 4, hidden 2560, rank 320, Q8_0 down/up), HcMix consumes it in HcMixQ8Fused and falls back to HcCombineQ8_1 on mismatch; hc_fused_state_ counters + s.lo_q8_1 allocated in Create. hc_mix_ops byte-identity passes on gfx1151; hc_mix_bench target added (EXCLUDE_FROM_ALL). Fork A/B (release, UD-Q4_K_XL, 2 reps): tg128 35.33 to 35.59 @d0 and 32.66 to 32.88 @d16384 (+0.7 pct both), pp2048 neutral. Gain smaller than upstream +3 pct because the fork already fuses SiLU into the HC down GEMM (#485), so only the combine/up/epilogue launches collapse.
3. `[x]` **`2e6aa96` #876 dense sweep in budget-crossing chains** —
   correctness fix, small. Upstream bug: with a sparse mask present,
   `AttentionKernel` takes the sparse route as soon as `start_pos + t >=
   budget`, so rows *below* the budget mask off blocks before row 0's full
   sweep and diverge ~1 token/chain from a dense pass (run-to-run mismatch at
   ~2,041–2,048 visible tokens in long MTP decodes). Fork had the identical
   shape: `AttentionKernel` picked its route on `mask != nullptr` only.

   Ported 2026-11-02: `dense_extent` (tokens = `indexer_top_k`) threaded
   through `rocm::Attention` (trailing arg, default 0) into `AttentionKernel`,
   which nulls the mask row when `n_kv <= dense_extent`, and the executor
   passes `c.indexer_top_k`. Fork adaptation: no CPU `DenseReference` in the
   test, so the bit-exact target is the mask-free GPU launch itself — one row
   at a time versus a budget-crossing 4-row batch; the check also asserts the
   old route is observable (2 rows differ without the fix), so it cannot rot.
   Verified: `attention_ops_test` passes on gfx1151 with the serving engine up
   (exit 0; "budget-crossing batches from 2045 to 2047: rows bitwise-equal to
   decoding alone (2 rows differ on the mask walk)"), repo clang-format clean.
   A/B bench (engine idle, UD-Q4_K_XL, pp2048/tg128 at depths 0 and 16384,
   2 reps, temp 0): neutral elsewhere; tg128 @ d16384 31.71 +/- 1.75 ->
   32.85 +/- 0.01 tok/s (+3.6%, variance collapsed), matching the skipped
   compaction walk on budget-crossing decode batches.

### Not applicable (verified against the fork)

- `0bc453f` #933 (16,384-row lone-prompt passes + `GroupedRasterTile`) —
  upstream itself reverted the pass size in `abb6aca` #954: 16K-row plans
  pinned 4.1 GiB of scratch (issue #952). Fork prefill chunking is
  option-driven and has no `kPrefillChunkTokens`; skip both halves until
  upstream settles.
- `abb6aca` #954 headroom fix body — keyed on
  `ReservePrefillCheckpoint`/`cache::Slot`/`continuation_adapter.cpp`, none of
  which exist in the fork (continuation store is the fork's own).
- `eb31391` #914 Windows same-name HIP device-code race — checked
  `build/release/CMakeFiles/rules.ninja`: the fork's HIP compile rule already
  ends in `-o $out -x hip -c $in` (no `/Fo`), so the race cannot happen here.
- `8ab834a` #903, `31c3b3a` #881 — tiered-cache RAM-segment/idle-spill fixes;
  the fork has no tiered cache (`src/cache` absent).
- `9b3b1f4` #968, `b911c15` #964 — serve fixes for upstream
  embeddings/audio/ASR/video routes and upstream session-snapshot capacity
  accounting; the fork's `/v1/embeddings` is `NotImplemented` and the image
  route does not refuse unknown fields.
- `b20b5bd` #930 (IQ2_XS/IQ2_S/IQ3_XXS/IQ1_S/IQ1_M tensors) and the
  extensions/API-revision framework commits (`6bbb6bb`, `276dd18`, `13f6456`,
  `385d9a7`, `9d1e7c8`, `f25f474`, `05f0a9a` Qwen-Image Turbo, `eddcfea`) —
  features, not fixes or perf; no fork gate.

### Conditional (port only if that workload matters on this host)

- `[x]` **`2a9dd9c` #884 read Q8_0 PLE n-gram tables** — ported 2026-11-06 for
  the Dynamic v3.1 `engram/` tables and the Q8_0 table bundled by UD-Q5_K_XL
  and UD-Q6_K_XL. `ngram.cpp` takes `kQ8_0` (32-value/34-byte blocks) and
  decodes it through `quant::DequantizeQ8_0`; the `weights.cpp` binding
  whitelists it. Gate: `qwen38_flash_next_ngram_test` passes with a synthetic
  Q8_0 table; the end-to-end run needs a staged UD-Q5_K_XL/UD-Q6_K_XL.
- DS4: `bdf800d` #897 decode perf + top-p + unaligned resumed prefill (large,
  deferred as with #874: no DS4 GGUF on this host, byte-identity gate cannot
  run); `b6336a3` #946 default served ctx to GGUF native length (small fix);
  `6246d77` #691 keep caller text out of DeepSeek control tokens (small fix).
- `6ab4569` #915 `usage.completion_tokens_details.reasoning_tokens` — small
  serve feature if chat clients need it.

## Upstream sweep 2026-11-03: `9b3b1f4..56ed8f4d` (8 commits)

- `[x]` **`67dd6354` #950 widen BF16 HC inject rows to F32 + keep the mixer's
  F32 rows beside a separate inject projection** — ported 2026-11-03. The
  fork's `CopyF32` was upstream's pre-fix shape, so a GGUF storing
  `hc_*_inject` as BF16 was uploaded as 16-bit rows the fused F32 inject
  kernel read as floats, and on the wide HC route a separate 16-bit inject
  projection shared the half staging buffer with the mixed row while
  `no_f32` dropped its F32 copy. Port: `HcInjectUploadFor`/`WidenBF16` in
  `device_model.hpp`, `CopyF32` switch + `UploadWidened` (host-side
  `bits << 16`, exact, `CopyQ6KAsQ8_0`-style hipMalloc/hipMemcpy bookkeeping)
  in `device_model.cpp`, and the `separate_inject`/`no_f32` hunk in
  `Executor::HcMix`. Test: `hc_route_ops` now runs a BF16-inject chain
  (`InjectRows`, `CheckInjectLogits` double reference). Gates:
  `qwen38_flash_next_hc_route_ops_test` passes on gfx1151 — F32 routes 1619/
  1549 unchanged, BF16 1619 exact, 0 logits beyond the 2^-10 bound; no
  end-to-end A/B run: the served UD-Q4_K_XL's inject rows are F32, so both
  changed branches are dead code for it (the executor hunk is inert while
  `fused_inject` holds).
- `[x]` **`96c9a0f5` #961 verify long prompt-lookup copies in one wide pass**
  — ported 2026-11-06 in `585cba12` (wide-row verification + routed GEMM
  rework). Historical: Upstream measured downstream (a fork
  like this one): 2,222-token Python rename greedy 124.1 → 187.9 tok/s with
  verifications 280 → 53; docstrings 122 → 187, return hints 124 → 194,
  1,675-token C++ header 124 → 186; SEARCH/REPLACE 106 → 120; prose and
  8-way concurrent unchanged; every greedy output byte-identical. ~390
  production lines (`Executor::ForwardWide`, `WideSegment` rollback rows,
  `KeepHiddenRow`, `batch.cpp` segment walk, `engine.cpp` copy-streak width
  rule, `runner.cpp` memory-narrowing loop) + a 457-line
  `wide_verification_test`. Fork plan is greedy-only (the fork never ported
  `CanCompactMtpVerification`/`SampledMtpCandidates`; sampled requests keep
  today's width), and `Tuning::recorded_rollback` must be bypassed or keyed
  per segment for wide rollbacks because the captured graph's source
  pointers differ per segment at the same `keep`. Costs ~270 MiB per segment
  past the first (1.9 GiB at 64 rows), lazily allocated and counted in
  `DeferredScratchBytes`. Port on a clean executor tree (the working tree
  currently reverts #890).
- Not applicable: `56ed8f4d` #990 (IQ4 small-batch stepping — the Qwen 27B
  path; the fork has `src/models/qwen/hip/kernels/small_batch_wave64.hip` to
  map it onto, but no 27B GGUF on this host), `49eeada6` #988 (Qwen27B
  DFlash2 draft head, same gate problem as #874), `159f2b84` #984 and
  `6b583876` #983 (TTS features/fixes), `108ade27` #981 (nix CI),
  `9bd24d26` #957 (serve: drops API-key auth — the fork's auth is opt-in;
  `GET /` health and model aliases in every modality are 10-line
  conveniences if clients ever need them).

Next sweep from `0fb50ce4`.

## Upstream sweep 2026-11-07 (`56ed8f4d..0fb50ce4`, v0.29–0.31)

- Ported (perf): `538e2fd7` #758 item 3 + `80786f73` #1048 side streams
  (`side_stream_/side_start_/side_done_/side_pending_`, fork/join around
  `RunMoE`, Z-row GDN projection tiles, `capturing_` guard for graph-record
  membership). Ported 2026-11-07 (`7d021471`). Upstream measured +3.3% pp512,
  neutral pp2048, +0.4% pp4096.
  Fork A/B on gfx1151 (UD-Q4_K_XL, no MTP, `-r 3`): pp512/pp2048/pp4096
  1157/1570/1624 → 1157/1549/1615 tok/s (neutral, run noise ±3%), but decode
  tg128 35.68 → 28.99 and MTP 48.46 → 39.89 tok/s (**−18%**).
  Isolating the shared-expert fork: 35.76 tok/s decode and 1529.9 vs 1529.8
  pp2048 with it disabled (identical), so the whole loss was forking a
  latency-bound single-row shared expert 48× per token. Upstream's
  `n_tokens <= kVecBatch` extension is therefore gated on `ExpertMatrixRows`
  here: decode is back to 35.56 / 48.75 and prefill is unchanged
  (1534.97/1532.12/1524.78/1527.40 over A/B/A/B at `-r 10`). The port is
  neutral on this fork; kept for the shared machinery the Z-row overlap uses.
- Port candidate (fix, trivial): `805c9421` #993 counts the draft block's
  hidden row in `SessionBytes` (`max(max_speculative, max_copy_rows) + 1`
  rows × HcDim). Pure accounting arithmetic, perf-neutral; port alongside the
  next executor change. Ported 2026-11-07 (`f2b23479`).
- Verify-then-port (fix): `186a507d` #1016 ends capacity-limited prefill steps
  on a selection block (`StepTokens` clamps `count -= (offset+count) % ratio`).
  The fork's step sizing in `engine.cpp` (Prefill loop, ~line 841) has no
  alignment clamp; confirm the misaligned-frontier bug exists in the fork's
  executor/batch walk before porting. Host arithmetic only, perf-neutral.
  Ported 2026-11-07 as `Model::ClampPrefillStep` (engine.cpp Prefill loop +
  inference_backend.cpp serving Prefill); SessionBytes fix (#993) rode along.
  Gate: session_test --prefill-only rebuilt on the restored pre-sync test
  (`f35539c6`); all chunk/boundary logits exact (frontier itself was already
  correct — clamp is defense for internal multi-pass spans).
- Maybe (fix): `118b7c63` #1021 GGUF tensorless split shards (10 lines in
  `gguf_reader.cpp`, open path only) — port only if multi-shard GGUFs are
  served here. `b7cf081d` #1041 probe expert-format gate rides the extension
  framework the fork lacks; equivalent weight-load check in `weights.cpp`
  only if unsupported expert formats are a real risk.
- Not applicable: `f07fd2fe` (grammar), `de29d6a7`/`0f251d4a`/`da04ba52`/
  `1175eebe` (no strict JSON-schema validator in fork), `0d12f7b7` (component
  cache), `ce617610` (no vision sidecar), `e28fef40` (YaRN, rejected with
  #854), `0e2cab6c`/`800eb68d`/`211dba49`/`61c0de89`/`794972d6` (ds4, no
  weights), `1c75887b` (K-quant Qwen27B, no GGUF — same gate as #990),
  `c2292921` (Rust PNG dep), `5d2bf02f` (upstream test-only), extension
  framework / cache migration / release-CI commits (architecture the fork
  does not share).

## Ports 2026-11-08: growable MMQ arena (#740) and prompt-state admission budget (#1083)

Both ported by hand from upstream onto `66d07011`; this closes #740 from the
open-items list. Benchmarks now use the Dynamic v3.1 XL re-pin
(`%USERPROFILE%\models\qwen38-flash-next-v31`, revision `d9620119`) — that is
the bench model from now on.

- `[x]` **`1a6655fc` #740 growable qfn_mmq arena** — `qfn_stack_pool` in
  `qfn_ggml_stubs.hip.cpp` is now block-based (16 MiB first block, doubling;
  LIFO free across blocks; blocks are never freed, so captured graph pointers
  stay valid). Previously each (device,stream) pool pinned one arena sized
  for the worst shape (~240 MiB/stream saved). Fork adaptations kept:
  `live_bytes`/`high_water` tracking, `hipMalloc`+`hipDeviceSynchronize` in
  `add_block`, and `qfn_mmq_equalize_stream_pools` reworked to grow the cold
  stream's pool to the warm stream's `high_water` (the old `capacity` member
  is gone). `mmq.hpp` tmp_fixup scratch now allocates via
  `qfn_pool_for_stream(id, stream)` instead of `ctx.pool(id)`. Tests:
  upstream's `CheckArenaGrowth` + `CheckArenaGraphReplay` ported into
  `projection_ops_test`; the graph replay test uses a plain `hipStreamCreate`
  stream and `hipStreamCaptureModeThreadLocal` (Windows ROCm drops kernels
  from instantiated graphs off NonBlocking capture streams).
- `[x]` **#1083 prompt-state admission budget (open PR)** — prompts are now
  charged against a host budget before queuing; over-budget requests get a
  503 `insufficient_memory` refusal with `required_bytes`/`remaining_bytes`
  instead of failing later. `PromptKvBytesPerToken` in qwen38 config
  (24,576 B/token, +2,048 with MTP), `PromptBudget` CAS reservation in
  `text_generation_scheduler.cpp`, `gufo_prompt_state_budget_bytes` /
  `gufo_prompt_state_reserved_bytes` / `gufo_prompt_state_available_bytes`
  gauges in `/metrics`, error payload mirrors in `openai_chat.cpp`. Budget =
  `HostSnapshotBudgetBytes()`. Tests: `TestPromptStateAdmissionBudget`
  (scheduler) and `CheckPromptKvBytesPerToken` (config).

A/B on v3.1 XL (release build, pp2048/tg128, depths 0 and 16384,
`-r 2 --temperature 0`, idle engine): pp 1619.2 / tg 35.6 at d0; pp 1439.1 /
tg 33.1 at d16384 — all within single-run noise of the documented v3.1
baseline (1609.5/35.5, 1441.7/33.0). Both ports are perf-neutral as
expected; #740 only changes allocation.

## Upstream sweep 2026-11-08 (`0fb50ce4..17d6fa25`)

12 commits. Triage against the fork (engine HEAD `ba73f4c9`):

- `[x]` **#1039 + #1042 layered prefill — the item of this window, ported
  below.** Upstream
  `1e74ffa4` (runner/scheduler: `TextSchedulingProfile`, `state.YieldPrefill`)
  and `3888e22e` (qwen38 executor: `SetLayerHook`, `RunLayerHook`, PLE
  prefetch deferral). A prompt beside decoders keeps the full-size pass
  (~4,096 rows, ~2.1 s) and yields at up to 8 layer boundaries, where all
  decoders step in a batched pass (width <= 8) instead of one in turn. The
  executor parks the ~8 scratch rows a decode shares (res, inject, xn/xn_q8t,
  block_out/hc_defer_w) around each yield and restores them after. Today the
  fork interleaves only by shrinking the prefill chunk beside decoders
  (`prefill_policy.decode_active_tokens` in `StepPrefill`), which pays the
  small-pass arithmetic tax: layered groups keep every pass full-rate AND cut
  decoder stall from ~2.1 s to ~0.26 s. Upstream then deprecates
  `--prefill-chunk` (`12f8d8ab` #1095). Port cost: the executor hook
  (~200 lines, delicate park/unpark) ports to the fork executor as usual, but
  the scheduler half rides on `src/sched` + the extension scheduling-profile
  API the fork does not have — wire `YieldPrefill` into the fork
  `text_generation_scheduler` by hand. Only affects multi-session serve;
  single-session pp/tg must be re-gated for hook overhead (groups=1 restores
  unsplit). qwen27b `90b9745f` and ds4 `cf68c63f` carry the same feature per
  model; skip unless those run here.
- `[x]` **`6d793814` #1082 `/tokenize`** — llama-server-compatible endpoint,
  +141 lines in `http_server.cpp`/`inference_backend`. Pure API parity, no
  perf. Cheap; take it only if a client needs it.
  Ported 2026-11-08: `TextGenerationBackend::tokenize` (default nullopt →
  `NotImplemented`), `InferenceBackend` override via
  `runner().Tokenize`, `LlamaTokenize` handler + route, FakeBackend
  `TestTokenize` in http_server_test (cpu-test, passes). Unsupported
  `add_special`/`with_pieces` and non-string `content` get 400.
- `[ ]` **`7e8f75a8` #1089** — 3-line functional test tweak (replay a
  recorded disk-spacing request after restart); the fork has the #348
  spacing logic, so the test is optional.
- Skip: `17d6fa25` #1099 (model_bench, not in the fork), `cf86cb27` #1090,
  `f4c62743` #1091, `8d720250` #1093, `53cc9a51` #1094 (docs/CI).

## Layer-split prefill (2026-11-08, ported)

`1e74ffa4` #1039 and `3888e22e` #1042 are one feature: a prompt beside
decoders keeps a full-size prefill pass and yields at up to 8 layer
boundaries, where the decoders step instead of waiting for the whole pass.

Fork adaptation:

- `executor.{hpp,cpp}`: `LayerHookBoundaries`, `SetLayerHook`, `RunLayerHook`
  and the PLE prefetch deferral are byte-identical to upstream (no `UseYarn`,
  no `PrefillCheckpoint` plumbing to carry). Rows `[0, kHookParkedRows)` of
  `res`/`inject`/`xn`(`_half`)/`xn_q8t`/`block_out`/`hc_defer_w` are parked
  device-to-device around each yield.
- `engine`: `Model::SetPrefillYield(groups, callback)`.
- `TextRunnerState::SetPrefillYield` / `YieldPrefill`; `Request::Prefill` grew
  `yield_slice_tokens` and `yield`; the qwen38 runner arms
  `min(8, ceil(pass_tokens / slice))` groups and clears them on every path.
- scheduler: `StepPrefill` takes a yield callback and skips its
  `decode_active_tokens` shrink when one is armed; `RunYieldRound` steps up to
  `kMaxYieldDecodeWidth` (8) decoders per boundary. No `src/sched`, no
  `TextSchedulingProfile`, no `PrefillCheckpoint`: the fork has none.

Gates (release, v3.1 XL + MTP, alternating A/B of the two binaries):

| gate | base | ported |
| --- | --- | --- |
| pp2048, idle engine | 1559.3 / 1575.4 | 1578.4 / 1565.2 |
| pp2048 @ d16384 | 1397.0 / 1399.3 | 1404.2 / 1395.1 |
| tg128 | 47.6 / 48.5 | 48.1 / 48.4 |

Single-session prefill and decode stay within run-to-run noise; the split is
only armed when a decoder is runnable.

Multi-session (two sessions, 17,829-token prompt plus a 64-token decoder
started 1.2 s later, 10 rounds each):

| | base | ported |
| --- | --- | --- |
| prompt wall time | 15.71-15.92 s | 12.96-13.19 s (-17%) |
| decoder wall time, 64 tokens | 14.73-15.01 s | 12.14-12.40 s (-18%) |
| decoder output | `fc74852d38ffcf59` | identical |

The prompt is faster because each pass keeps its 8,192-token width instead of
being cut into 512-token chunks between decode rounds, and the decoder keeps
stepping inside the pass rather than only between chunks. Greedy output is
byte-identical across all 18 rounds.

`--prefill-chunk` bounded the non-split path (a step with no runnable
decoder); it is now deprecated and ignored, as upstream `12f8d8ab` (#1095)
did — the fixed 512-token budget (`kDefaultDecodeActivePrefillTokens`) and
yield slice cover it. Cap sweep (2026-11-08, 17.8k prompt beside a 64-token
decode, 10 rounds per value, identical greedy output): layer-group cap
4 → 12.87 s / 12.03 s, 8 → 12.86 s / 12.01 s, 16 → 13.24 s / 12.25 s,
40 → 13.19 s / 12.23 s (prefill / decoder totals); the hardcoded cap of 8
groups stays.

Note: one 3-round run of an earlier revision that also resumed pending
snapshot captures inside a yield failed both streams with
`generation_failed`. That window is gone (a capture can allocate ~1.2 GB
while a pass is suspended) and 22 rounds since are clean.

A second, fork-only hazard surfaced under longer soaks: `stream_` flips
between `primary_stream_` and `alt_stream_` at every completed wait, so a
prefill pass spans both streams, while upstream #1042 assumes one. The
ported hook synced and unparked on a single stream, letting the other
stream's prefill kernels race the park copies: intermittent
`routed F16 gate/up GEMM failed` then `control upload: unspecified launch
failure`, roughly once per 30-round soak. `RunLayerHook` now drains both
streams before parking and again before unparking, and pins the resumed
pass to the primary stream; the hook also restores all parked state if the
yield callback throws. 150 soak rounds since are clean (zero stream
errors, output hash unchanged, prompt 13.3 s / decoder 12.55 s: the extra
syncs cost about 2% of the port's win).

## Reference build 2026-11-08 (0b3d6f54)

0b3d6f54 (layer-split prefill + race fix + --prefill-chunk deprecation)
is the new reference binary and baseline for future gates on this machine.
Single-session bench (release, v3.1 XL UD-Q4_K_XL 4-shard + MTP shared
Q8_0, -p 2048 -n 128 -d 0,16384 -r 2 --temperature 0, idle engine):

| cell | value |
| --- | --- |
| pp2048 | 1631.04 +/- 9.46 |
| tg128 | 47.92 +/- 0.66 |
| pp2048 @ d16384 | 1441.33 +/- 0.95 |
| tg128 @ d16384 | 61.27 +/- 1.22 |

Machine drift between idle sessions is a few percent (the same build
measured pp 1547-1631 across the day); future A/B gates must use the
interleaved stash-rebuild method, not these absolute numbers. Multi-session
reference beside a 17.8k prompt: prompt ~13.3 s, 64-token decoder ~12.6 s,
greedy decoder hash c74852d38ffcf59.
## Upstream sweep 2026-11-08 (`17d6fa25..718a388d`)

Three commits. `- [x]` `72442dce` #1102 (tool-call parser: a value starting
with `</parameter>` right after the frame newline is data, as llama.cpp
reads it) ported into `ParseQwenCalls`: the closer search starts after the
frame newline and skips a `</parameter>` at the value start, so one call
is not split into several. The fork parser keeps its bare-tag closer
(upstream requires `\n</parameter>`), so the port skips the leading tag
instead of changing the delimiter; compact closers and CRLF framing are
unchanged. Two new cases in `openai_chat_test` (literal closer with text,
bare `</parameter>` value); suite passes. `- [ ]` `718a388d` #1103
(functional-suite runner) N/A, no `tests/functional` in the fork.
`c40862ff` release 0.32.0 chore, N/A.

## Upstream open PRs triage (2026-11-08)

Fetched the 26 open PRs (`gh api repos/gufo-org/gufo/pulls?state=open`); main
has nothing new since `718a388d`. None are merged, so nothing enters the
cherry-pick flow yet. Triage of the ones touching this fork's scope:

- [ ] **gufo-org/gufo#893** — 8-bit K/V (int8 + F16 scale/16, 576 vs 1,024
  B/row) + VMM-grown K/V rows with `--kv-cache-bytes` for qwen38-flash-next.
  The one real performance target in the list (multi-session 262K context on
  Strix Halo). Open, +2,023/-422, changes the production KV format. Do not
  hand-port while open; revisit when it lands on main or the session-count
  limit becomes a paid requirement. Needs the full byte-identity + A/B gate.
  Rebase cost measured against `6246d77a` (PR parent): fork attention/executor
  diverge at rewrite scale (~1.7k/~2.3k lines; no `continuation_layout.cpp`
  in fork), so the port is a ~1-day re-implementation, not a transferable
  diff. Decision 2026-11-08: wait for merge.
- Skip **gufo-org/gufo#910** (DXGI state-capacity admission): the fork already
  reads the DXGI budget by LUID in `src/core/platform/device_memory.{hpp,cpp}`
  and feeds serve admission; the PR's remainder is `event=state_capacity`
  diagnostics on top of that.
- Skip **gufo-org/gufo#945** (Clang 23 value-style WMMA signatures): both mmq
  hunks are already `short` in the fork; the remaining `unsigned short`
  fragments compile on this toolchain. Adopt only if a toolchain bump breaks
  the build.
- N/A **gufo-org/gufo#1076** (Windows `ReleaseMappedPages` via
  `VirtualUnlock`), **#1104** (retention record-turnover eviction),
  **#934** (disk-only metadata admission): the fork has none of the hosts —
  no `ReleaseMappedPages`/`#829` host-page release series, no
  `src/cache/retention.cpp`, no `component_text_cache`. Porting these means
  porting upstream's architecture first, not the fixes.
- Skip **gufo-org/gufo#912** (stale MTP backoff recovery) and **#958**/**#969**
  (HC-pair fusion, batched HC-ready Q8): the fork measured and reverted
  equivalent work on 2026-11-08 (`66d07011`).
- Rest are features/docs/other models: #1036 (runtime residual projection),
  #1105/#1106 (DS4, no weights on this host), #904 (27B verify table, wants
  the #874 harness run for a model this fork does not serve), #568 (NPU),
  #682 (gfx1150), #861/#862 (qwen-image), #885/#1050/#1086/#943/#998 (H3,
  docs, tests, MTP-keep).

## Upstream fix 2026-11-08 (`718a388d..8c332a02` #1105)

Revisited `8c332a02` #1105 "keep DSpark greedy output equal to plain decoding"
(listed above as "no weights on this host") and landed it as a code-only DS4
correctness fix, the way #668 landed: it changes only DS4 code the fork already
maintains and is gated on the DS4 GPU CI. The DSpark compressor/indexer
projections in `rocm_graph_encode_layer_attention_batch` ran the multi-token f16
pair GEMM path (`hip_matmul_f16_f16_input_tensor`, `n_tok >= 128`), whose
rounding differs from single-token decode, so greedy DSpark drifted from plain
AR. Three hunks, hand-applied (no shared history):

- `kernels/rocm/detail/ds4_rocm_matmul.hip.hpp`: add
  `hip_matmul_f16_pair_each_row_as_decode` (loops rows, calling
  `ds4_gpu_matmul_f16_pair_tensor(..., 1u)`) and route
  `1 < n_tok <= ds4_rocm_dense_small_batch_rows()` through it; drop the
  `n_tok >= 128` f16 GEMM branch. `n_tok == 1` and the large-batch two-call
  fallback are unchanged.
- `runtime/rocm_graph.cpp`: the attn and indexer compressor+gate projections now
  call `ds4_gpu_matmul_f16_pair_tensor` once instead of two
  `ds4_gpu_matmul_f16_tensor`.
- New `tests/models/deepseek_v4_flash/dspark_verify_test.cpp` (`ds4.verify`),
  linked to `gufo_deepseek_v4_flash`: loads target+draft, forces DSpark to draft
  every step, and checks each greedy emitted token equals an autoregressive
  snapshot at the same position over six `generate`→`evaluate` turns; skips (77)
  without `GUFO_TEST_MODEL`/`GUFO_DS4_DSPARK_MODEL`. `tools/ds4/check.py` `model`
  suite now matches `^ds4\.(target|dspark|verify|serving|chat)$` and lists
  `ds4_dspark_verify_test`.

Not run on this host (no DS4 weights, no HIP build here); `check-format.py`
passes (592 files) and the engine/`ds4_gpu_tensor` signatures the test uses were
checked against the fork. Not ported: the upstream `docs/internal/.../QUALITY.md`
note (different doc path) and #1106. Next sweep from `8c332a02`.

## Sweep 2026-11-08 (evening): upstream unchanged, community scan, nothing portable

- Upstream: fetched `origin/main` — still `8c332a02`, the morning sweep point.
  All 24 open PRs verified still open via the API, so the "wait" decisions from
  `f1ba423c`/`fda5854a` hold; nothing merged to port.
- Community scan (last covered 2026-10-26/27) via the GitHub API plus a fresh
  Strata clone (`%TEMP%\opencode\re\strata1108`, head `146df3c4`):
  bubo, qwenllama.cpp and llama.cpp-rockchip have no commits since 2026-10-26.
  basalt (`..f19f69e6`) and infernix (`..cc1ca419`) activity is entirely
  CUDA/NVFP4/Blackwell/CPU-AVX/SSD-tier work — no HIP/gfx1151 changes.
  Strata prefill commits 2026-11-05..09, triaged:
  - `63f06385` "Q5_0 down layers take the fused F16 matrix-core kernel on
    gfx1151 under Windows" — not portable as a patch and not needed here. It
    extends Strata's fused IQ4 prompt kernel (`moe_fused_iq.cu`), a subsystem
    this fork does not have: its IQ experts take `qfn_mmq_*` / gather +
    dequant, the UD-IQ4_XS lever was measured 40% below Q4_K_XL and
    deprioritized (2026-10-31), and the default UD-Q4_K_XL v3.1 artifact has
    no Q5_0 down anywhere (Q4_K × Q8_0 on every MoE layer). A port would be a
    new fused IQ4×F16 WMMA prefill kernel for a quant this engine does not
    run. Skip.
  - `386f9959` "exact two-pass QSA prompt selection" — TF32/3xTF32 based; the
    commit itself says it reports "cannot run (HIP, Metal, SYCL)". N/A.
  - `7bf5ec4e` IQ4 W4A8 int8 experts and `e77bd43b` Q5_0 int8 down: sm_120 /
    gfx12 targets. N/A on gfx1151.
  - `0a0e4463` file-tier LRU recheck and `e4b3e632` RSS gate: offload-stager
    internals (their stager design), only relevant ≥200K contexts; the fork's
    known stager stall stays open for the same reason. N/A.
  - `f1386539` DFlash2 tuned pack (their own speculative method) and the
    Mac-only follow-ups (`af1ffd91`..`146df3c4`): n/a.
- Consequence: no code change this sweep. Prefill stands as measured on the
  reference build `0b3d6f54` (pp512 1357.44 / pp2048 1631.27 / pp4096
  1679.18, 2026-11-08); HEAD adds only serve/DS4 fixes after it. Re-bench on
  this host is gated by the one-engine rule: the image-engine `gufo.exe` holds
  unified memory while it runs.

Next sweep from `8c332a02`.

## Sweep 2026-11-09: upstream 10 commits, one conditional port (#1112), community unchanged

- Upstream: fetched `origin/main` -> `8c332a02..9d957936`, ten merges. All 24
  open PRs still open, so every "wait" decision above still holds. Triage:
  - `365cc5a5` #1112/#1107 "measure the decode shared-expert overlap before
    using it": the only candidate. It replaces the fixed rule with a ~120 ms
    one-time calibration in `Create` (`CalibrateDecodeOverlap`, 4 rounds x 2
    layouts on one synthetic row, best-of) and keeps serial when the fork/join
    is not cheaper than running the shared expert serially. Upstream measured
    +1.5% decode on Linux ROCm 10.1 and ~50 us of join per layer (> the whole
    shared expert) on Windows/TheRock 10.0. The fork already hard-codes the
    outcome for this host (overlap only when `ExpertMatrixRows`, "-18% decode"
    comment at the `Moe` gate), so a port is behavior-neutral here and only
    removes the assumption (plus `SavedDispatch()`/`DispatchState()` hoist of
    the dispatch tuple, and a rewrite of
    `tests/models/qwen38_flash_next/wide_verification_test.cpp`). Port when the
    production Linux target becomes the measured host; verify with the
    interleaved A/B and the usual prefill/decode/quality gates, and expect the
    calibration to land on the same gate on Windows.
  - `3016d652` #1117 and `fe2694bc` #1104: upstream `src/cache` and
    `src/core/hip/snapshot_copy.hip`. The fork's continuation cache
    (`src/cli/serve/continuation_cache.cpp`, `fef0d347`/`cbbd999a`/`f34b4473`)
    is a different design with no host registration, so both stay N/A.
  - `9d957936` #1119 `ReleaseMappedPages`: fork has no `prefault.hpp` or
    mapped file views. N/A.
  - `3a89a056` #910 DXGI state capacity: the fork already reads the DXGI
    budget by LUID in `src/core/platform/device_memory.cpp`; the commit only
    wires upstream's admission abstraction. Skip.
  - `5f9612c3` #1106 DS4 HC decode kernels: no DS4 weights on this host, so
    unverifiable; keep the code-only DS4 fixes as the pattern. Skip.
  - `768a482f` #1110 (audio/WAV), `00d7ccb0` #1050 and `2fd9e460` #1108 (ext
    framework), `2dac5eeb` README: absent subsystems. N/A.
- Community: Strata `146df3c4..504b1433` (220 commits) is Qwen4 compiled
  geometry, release/feed/UI, SYCL/Metal/CUDA and their own DFlash2 defaults.
  Windows-relevant items are their launcher reserve floor (`d362bc5f` #G16,
  `e1da007f --vram-reserve-mib 700`) and a Linux expert-arena file-cache
  credit (`3289d828` #5327): the fork has no reserve floor and no Linux stager,
  so N/A. bubo, qwenllama.cpp and llama.cpp-rockchip have no new commits.
- Consequence: #1112 ported the same day (see below); reference numbers
  stand (`0b3d6f54`).

### Port of #1112 (2026-11-09)

- `fix(qwen38-flash-next): measure the decode shared-expert overlap before
  using it`. `Executor::Create` now calls `CalibrateDecodeOverlap` once
  (~120 ms): one synthetic decode row through every layer's `Moe`, 4 rounds x
  2 layouts, best-of from round 1, eager (not captured; an early capture was
  slower upstream). The dispatch state (`std::tie` of the 19 producer fields)
  is saved and restored around it, and the `Moe` overlap gate became
  `ExpertMatrixRows(n_tokens) || (decode_overlap_ && n_tokens <= kVecBatch)`.
  Adapted, not copied: this fork has no `ExecutorTestAccess` and its `Run`
  has no capture-then-execute path, so `DispatchState`/`SavedDispatch` helpers
  became a local save/restore inside the calibration; the NPU build passes
  `npu_prefill=false` and the layer index.
- Verification on the Windows host (Dynamic v3.1 UD-Q4_K_XL + Q8_0 MTP):
  `session_test --prefill-only` passes (snapshot-during-capture, execution
  modes, 4096-token prefill chunks exact), and the trace reports
  `decode overlap off (9.59/13.41 ms)` — overlap measured ~40% slower per
  layer pass, so the calibrated gate equals the old hard-coded serial gate
  and steady-state decode is unchanged by construction. No interleaved A/B:
  both builds select the serial layout; the only runtime delta is the
  one-time calibration inside `Create` (loading axis, ~0.1 s).
- The trace line (`GUFO_TRACE=1`) records both layouts' times, so a future
  host or runtime flip is visible without re-instrumenting.

## Sweep 2026-11-09 (evening)

Upstream `9d957936..017e9249`: 5 commits.

- `77dff828` release 0.33.0 — N/A.
- `017e9249` #1083 refuse prompts that exceed the host prompt-state budget —
  the fork already carries the claim side (`prompt_state_bytes_per_token` +
  `prompt_admission_budget_bytes`, `TryReserve` refusal in
  `text_generation_scheduler.cpp`, `/metrics` gauges). The only new upstream
  piece is the `prompt_admission_available_bytes` live-headroom callable
  (admission takes min(live host headroom, fixed budget)). Useful for
  multi-tenant servers; the fork is single-user with the fixed budget already
  measured — skip unless host-memory contention shows up.
- `12e8b99f` #934 remove disk-only metadata admission limits — upstream
  `component_text_cache.cpp` absent (fork continuation cache is a different
  design) — N/A.
- `b97f3b5c` #1121 disk publication validation sized by candidate —
  `src/cache/disk.cpp` absent — N/A.
- `b1899cfa` #1122 Windows table for the Qwen3.8-27B verification GEMM —
  fork's `src/models/qwen/hip/kernels/verify_gemm_27b.hip` is already tuned
  on this Windows host (kb27_sweep benches, exact/alternating rounds);
  merging upstream's table risks regressing the fork's measured shapes —
  skip.

Open PRs: previously-wait items unchanged. #943 (fix qwen38 migrated GPU
fixture deps) targets upstream's `_hip` library split the fork doesn't have;
investigating the fork's never-building `wide_verification_test` target showed
its source file was a stale local draft that never compiled (references APIs
that never existed in the fork: `Executor::Builder`,
`DeviceModelTestAccess::Build`). Deleted the file and its CMake target;
`session_test`'s `EvaluateBatch` checks cover wide verification against the
real model. Resolved below.

Community: Strata unchanged since `504b1433`; bubo/others unchanged.

Next sweep from `017e9249`.

## Sweep 2026-11-09 (late)

Upstream `017e9249..ca6955c4`: 3 commits.

- `ca6955c4` #1127 AVX-512 block maxima, IQ4_NL codebook dequant, bf16 row
  decode and division-free n-gram hashing — ported. Upstream's
  `__GNUC__ && __x86_64__` guard is false on the Windows clang-cl target
  (`__clang__`/`__x86_64__` only), which would have compiled every scalar
  fallback; both guards now accept clang. `BlockMaximum` moved to
  `src/core/sampling_logit_row.hpp` (upstream layout) so the tail/NaN test
  can call it; `ngram_remainder.hpp` carries `HeadRemainder`. Upstream
  isolated gains 1.17–25x; end-to-end neutral by its own bench, so this is
  CPU margin, not tok/s. Tests: `logit_sampler_test`, `ggml_dequant_test`,
  `qwen38_flash_next_ngram_test` extended (exact IQ4_NL, all bf16 bits,
  remainder edge cases, every block tail).
- `f4bc1adb` #1124 deprecate `--draft-tokens`, `--min-draft-tokens`,
  `--draft-policy` — N/A. Those are the fork's documented production knobs
  (`--mtp-policy survival`, DFlash2 validation), so removing them is a
  behavior change, not a fix or perf port.
- `6a021263` #1125 routed GEMM prefill bounds — test/docs only, N/A.

Community: Strata `504b1433` and qwenllama/rockchip unchanged. bubo v0.1.2
adds serve logprob fixes for its own engine; basalt remains DeepSeek/NVFP4
CUDA; infernix added CUDA flash-next work (copy-ahead guess, last-layer MoE
over read columns, compensated chunked GDN prefill) — only the GDN
compensation is conceptually interesting, but it needs a HIP rewrite and a
quality pass before it is a candidate.

## Upstream sweep 2026-11-10 (2026-11-09 evening → 2026-11-10)

Upstream `ca6955c4..3edc2eff`: three commits.

- `bd6b0fdd` #1128 nested-object tool grammar defaults — N/A: the fork has no
  `src/core/json_constraint.cpp` (no grammar-constraint system).
- `b62b1674` #1129 remove the unused `cache_shared_bytes` metric — N/A; the
  fork still reports the field and nothing breaks.
- `3edc2eff` #1143 nix HRX packaging — N/A.

Open PR worth queueing: **`gufo-org/gufo#1146` "return tool call numbers as the
model wrote them"** (open, CI green, 2026-11-10). The fork carries the exact
path: `openai_chat.cpp` `ParseArguments` replays assistant tool-call numbers
through `json::parse` → double → `dump()`, and `src/core/json.hpp` `dump_to`
uses `std::to_chars`, so replayed `1.0` becomes `1` (and `1e5` becomes
`100000`) in the rendered prompt — template drift, miss on checkpoint reuse,
tool re-runs. Fix keeps the raw number token in `json::Value` for round-trip
(+50/−4, core/json parser + callers). Ported in this sweep as
`json::Value::Numbers::kAsParsed`, with tests for XML and JSON tool calls plus
replayed history; the fork's dump was the same shortest-round-trip shape.

Fork fixes made while checking the port: Windows clang does not link
`__cpu_model`, so the AVX-512 detection added by `570aeb6d` now lives in
`src/core/cpu_features.hpp` (CPUID + XCR0 on Windows); and the scheduler test
fake now honours `prefill_yield_slice()` like the real runner, which restores
`TestDecodeActivePrefillIsBounded` after the split-pass change (`def7deb9`).

Community:

- bubo: nothing since v0.1.2. Strata: ~60 commits, all packaging, desktop app,
  Intel SYCL (fp32 router, graph capture) and CUDA — nothing Strix-HIP
  portable. basalt: serve-console fixes and DeepSeek 4.1 CUDA/NVFP4 — N/A as
  before. qwenllama.cpp, rockchip: unchanged.
- infernix (CUDA-only as always) added one hardware-neutral idea:
  `9b7ba230` "issue longest rows first in BF16 prompt attention" — reverse the
  query-tile→block map so causal rows with more KV start first; −6.4 to −21.6%
  on the attention op for 2.3K–16K chunks, bit-identical. If the fork's
  chunked-prefill attention tiles rows in ascending KV length, the same flip
  is a one-line experiment worth a pp bench (no quality gate needed since the
  per-row math is untouched). The rest (staging-ring producer/consumer GEMM
  `75080af0`, W4A4 row-pair kernel `5f3a0c2e`, CSF expert RAM `b472b4b4`) is
  NVFP4/wgmma/CUDA-specific rewrites, not ports.

Next sweep from `3edc2eff`.

## Sweep 2026-11-10 (late)

Upstream `3edc2eff..0e2de43e`: two commits, no new port.

- `4e95aecb` #1146 merged upstream as landed — the fork already carries it
  (`c926d4e1`, ported from the open PR the same morning). Verified
  semantically identical: same `json::Value::Numbers` dump mode, same parser
  token capture, all three `openai_chat.cpp` call sites. Upstream's extra
  `tojson()` kCanonical default guards a grammar-constraint path the fork
  does not have; nothing to take.
- `0e2de43e` #1147 nix HRX stream queues + Loom tools — N/A, packaging.

Open PRs unchanged since the 2026-11-08 triage: #893 still wait-for-merge,
#969/#958/#912 stay reverted (measured `66d07011`), #682 gfx1150, #1118
breaking audio refactor still iterating upstream, rest features/docs/other
models.

Community (heads as of 2026-11-10):

- strata `504b1433..87dfca0e`: all test hermeticity, packaging, desktop-app
  CI and Intel SYCL — nothing Strix-HIP portable, verdict unchanged.
- bubo: nothing since v0.1.2. basalt: DeepSeek V4.1 CUDA/NVFP4 and
  serve-console fixes, N/A as before. qwenllama.cpp (BeeLlama/llama.cpp
  tracking) and llama.cpp-rockchip (RK3588): unchanged verdicts.
- infernix: one later commit was untriaged at that point: `09c8d4d9`
  "proportional split shares for BF16 KV from three rows" gives long rows
  more key splits than short rows, which needs mixed-context decode
  batches. The fork's decode batch is MTP draft rows over one session
  prefix, so rows are homogeneous and `SplitKDecodePartition` is already
  per-row even. N/A. The rest of the batch (`9b7ba230`, `75080af0`,
  `5f3a0c2e`, `b472b4b4`) is as triaged below or CUDA-only.
  `9b7ba230` "issue longest rows first in BF16 prompt attention" — tried on this fork's `WmmaCausalAttentionKernel`
  (reverse the query-group dispatch so causal rows with the most KV start
  first; each CTA keeps its work). Measured Q4_K_XL, r=3, iGPU-only: pp2048
  d0 1666.23 → 1671.43, pp8192 1681.21 → 1686.23, pp16384 1658.00 →
  1660.26, pp2048 d32768 1448.57 → 1451.69. Landed as `630cd08e` and
  reverted the same day: +0.1..+0.3 % prefill does not clear run-to-run
  spread at r=3 here, and the permuted head/group index math is not worth
  that much. Dispatch is back to the plain launch order that keeps nearby
  queries' KV heads adjacent; outputs are bit-identical either way.

Fork-side, dropped the same day: shrinking the effective snapshot capacity
whenever free host RAM dips below a 2 GiB headroom (on top of the
per-allocation pinned budget of `bb4c74d3`) was landed as `e3932aa1` and
reverted right after. The pinned pool is already bounded by live host
availability at startup (`HostSnapshotBudgetBytes`), and on a
unified-memory part a transient free-RAM reading mostly reflects GPU
pressure the budget already prices in, so the extra shrink only evicts
snapshots that restore fine from the pinned pool.

Next sweep from `0e2de43e`.

## Sweep 2026-11-11 (upstream `0e2de43e..4b030049`, 17 commits)

- `be3a81af` #1164 do not charge prompt state for preallocated session runners -
  **ported**, fix, unmeasured. The claim already charges
  `per_request_state_bytes = SessionBytes(mode, max_context)` per request, so
  `Config::PromptKvBytesPerToken` billed the same K/V rows twice and could
  refuse prompts that fit. Dropped the helper, its `config_test` case and the
  two claim fields; the scheduler's optional prompt budget now stays unset,
  which is how upstream left it.
- `850b5271` #1154/#1158 continue the live frontier after a re-tokenized
  answer - upstream edits `component_text_cache.cpp` (+220 lines, +147 test),
  which this fork does not have; its analogue is
  `src/cli/serve/continuation_cache.cpp`, so it is a re-implementation, not a
  transferable diff. Not started.
- `53193819` #1168 cap JSON numbers at llama.cpp's 16 digits - N/A: the cap
  lives in `json_constraint.cpp`, absent here.
- `f01a4570`/`5f12c753`/`49b5df18` (#969/#958/#912) re-land upstream what this
  fork measured and reverted on 2026-11-08 (`66d07011`). Stay skipped.
- `4b030049` #1159 httparse request heads, `b50ef159` #1149, `77b6ccf6` #1118
  Rust audio/WebSocket refactors, HRX pins, extensions, H3 - N/A (packaging or
  breaking refactors).

Open PRs unchanged in scope: #893 (8-bit K/V rows, +2023/-422) is still the
only large performance item and still needs the re-implementation, #944
(retain live frontiers when RAM snapshots are disabled) open. Next sweep from
`4b030049`.

### llama.cpp `#31838` ROCm fixed hipBLAS workspace - measured, reverted

`43243363` gives each hipBLAS handle a fixed 32 MiB workspace on ROCm 7+
instead of letting rocBLAS allocate one per call. Implemented as
`hip::SetBlasWorkspace` and wired into the Flash-Next executor, then A/B'd on
one binary pair, 2026-11-11, Qwen3.8-Flash-Next UD-Q4_K_XL, AR
(`gufo bench -p 2048 -n 64 -d 0,16384 -r 2 --speculative off`):

| cell | workspace | none | delta |
| --- | --- | --- | --- |
| pp2048 | 1665.66 +- 6.90 | 1664.94 +- 10.46 | noise |
| pp2048 @ d16384 | 1476.17 +- 0.12 | 1470.62 +- 1.93 | +0.4% |
| tg64 | 33.58 +- 3.69 | 36.09 +- 0.12 | worse |
| tg64 @ d16384 | 32.90 +- 0.10 | 33.27 +- 0.02 | -1.1% |

No cell gains outside noise, decode loses ~1% and it costs 32 MiB device per
handle, so the change is gone rather than kept as a guess. The wide
projections that reach hipBLAS already pick hipBLASLt (its own workspace), and
decode's 1-token GEMMs take the `SmallGemm` path, which is why a per-call
rocBLAS workspace never showed up in the profile. Re-measure only if a future
kernel routes real traffic through plain hipBLAS.

### Removed: the libosmos port track

`PORT_FROM_LIBOSMOS.md`, `PERFORMANCE_RANKING.md`, `COMPLETED_SUMMARY.md`,
`src/core/hip/{lane,quant,rope}.h` and `kernels/ops.h` claimed a libosmos port
worth 15-40%. None of it was real: nothing included those headers, they were
unbuildable (`lane_exp` returned `hypotf`, `lane.hpp:81` has an unmatched
paren, `rope.h`'s YaRN base is not YaRN) and they duplicated the existing
`lane.hpp`/`quant_dev.hpp`/`rope.hpp`. Deleted; the only port status this
repo has is this file.

## Sweep 2026-11-13 (upstream `4b030049..192f9ac5`, 24 commits)

Port candidates:

- `a33323f2` #1209 draft MTP proposals with a Q4_K copy of the head prefix -
  **the perf item.** Upstream measured +2.6% sampled / +3.2..5.7% greedy
  decode (C1), acceptance 0.628 -> 0.633, neutral load, output distribution
  unchanged (draft-side only; byte-identical greedy replies). Lands a new
  `draft_head.hip.cpp` (device q4_K quantizer + shared-Q8_0->Q4_K prefix
  copy, 222 lines) wired through `batch.cpp`/`device_model`/`executor`
  plus a 247-line `mtp_ops_test`. Fork`s `kernels/rocm` has diverged, so
  this is an adapt, not a cherry-pick; the quantizer must reproduce
  `quantize_row_q4_K_ref` byte-exact and builds without fast math.
- `6858788b` #1207 `--max-pending 0` rejects with 429 instead of being
  refused at startup - fix, small (serve.cpp validation + scheduler + docs);
  matches our concurrent-load stall repro as a fail-fast escape hatch for
  routers. Not ported yet.
- `77621b27` #1181 resume captured prefills before repeating peer work -
  fix, 14 lines, `text_generation_scheduler.cpp` pattern exists here
  (`last_prefill_request_id`). Multi-session fairness; port only if the
  concurrent-serve stall work needs it.

Rejected / N/A:

- `bc35aa81` #1184 prefill-split guard - no-op here: every fork runner sets
  `.prefix_reuse = true` (`inference_backend.cpp` 894/1652/2394).
- `48aeeee9` #1183, `70bd0fda` #1205 - disk-checkpoint paths; the fork has
  no `src/cache/` at all.
- `4f2ecf12` #1191 exclusive listener bind - already carried
  (`http_server.cpp:1220` `SO_EXCLUSIVEADDRUSE`).
- `e74e16b5` #1190 ssm_post_norm shared-kernel move - kernel absent here.
- `fc26f52c` #945 Clang 23 WMMA signatures - our tree builds unchanged on
  the pinned toolchain; nothing broke.
- `192f9ac5` #1215 GCC math/vectorizer flags through clang-cl - our fork's
  clang-cl flag set is its own; recheck only if a build-flag sweep happens.
- `eabda7ac` #1186, `b3a0240f` #1189, `e671f85e` #1191 curl pin / XRT SDK
  / XDNA NPU - upstream NPU+packaging track; fork keeps its own NPU staging.
- `58ec0797` #1214 A1111 sdapi, `cae8759a` #1212 qwen-image CFG/i2i,
  `ec2420d8` #861 LoRA, `dec06b83` #1203 + `7b277d6a` #1163 extensions,
  `5f622e8e` #1161 diagnose, `580d053b` #1182 rust, `0d238d4f` #1175
  sched profile, `2845939b` 0.34.0 - features, docs or refactors, not perf
  fixes. `5ace393c` #1176 multipart RFC parsing is a server-correctness fix;
  port if the fork's `serve` grows multipart users (vision upload paths).

Community (2026-11-13):

- strata `87dfca0e..13eedf55` (97 commits): app, packaging, test hermeticity,
  DGX Spark reader, and three MMQ row-id-margin commits (`d7f7d967` et al.)
  that fix *their* CUDA ggml kernels reading past the row-id table; our HIP
  path has no such overread. Nothing Strix-HIP portable; verdict unchanged.
- bubo: nothing since v0.1.2. basalt: CUDA sm_120 NVFP4, DeepSeek 4.1, plus
  Windows host-VMM/overlapped-IO platform work for its CUDA expert-RAM tier -
  no RAM tier on a unified-memory part, N/A. qwenllama.cpp, rockchip:
  unchanged. infernix: all CUDA; the neutral idea remains the empty-reasoning
  chat-template merge bug (flash-next discussion #86) - our template comes
  from the GGUF, untriaged.

Next sweep from `192f9ac5`.

Port attempt 2026-11-13: a33323f2 #1209 (Q4_K draft head) was fully ported,
tested (mtp_ops host-reference byte-compare passed) and A/B benched greedy MTP:
outputs byte-identical, but tg128 d0 within noise (49.9 vs 49.6) and tg128
d16384 -3% (59.5+-0.8 vs 61.4+-0.9, acceptance trajectory 90/38 vs 92/36
cycles). Upstream's +2.6-5.7% did not reproduce on the fork bench prompt;
reverted without committing. Revisit only with a multi-prompt acceptance eval.

## Port 2026-11-14: compacted MTP inject rows out of the norm buffer (`800ce328` #1230)

Swept `192f9ac5..upstream/main` (13 commits): only `800ce328` #1230 applies.
The fork carried the same `tail.inject = base.mtp_h` alias in `batch.cpp`
(`mtp_h` aliases `s_.xn`, which the FFN combine writes while its blocks
still read the inject partials) and no in-place skip in the compact-tail copy;
both parts ported. N/A: #1194/#1195/#1196 (no `src/cache/`), #1222 (no
`RunQwenBenchmarkImpl`), #1210 (no `src/ext/`), #1216/#1225/#1226/#1227/#1229
(NPU/XRT track), #1217/#1218 (upstream CI/test). Open-PR watch list: #1224
(qwen27b checkpoint capture), #893 (8-bit K/V rows), #1116 (DSpine drafter).
Also repaired bit-rot in `gpu_probe`/`mtp_audit` so the audit builds:
`Forward` gained `verify_candidates` and `PreparedImage::pixels` became a
`shared_ptr`. Compile and `clang-format` pass; runtime check
(`qwen38_flash_next_gpu_probe --model MODEL --mtp-model MTP --batch 2048 --mtp-audit`)
awaits a window with the GPU free of the serve engine.

## Known limitation: batch and single-row decode are not bit-identical

Both retained GPU suites assert exact equality between the batched
(`ForwardBatch`) and single-row (`Forward`) pipelines and fail on this host
with deterministic numbers. Neither failure comes from a port: a clean HEAD
worktree reproduces them, and reverting `batch.cpp` to its pre-#1230 state
changes nothing.

- `qwen38_flash_next_session_test --batch-only`: `invalid peer changed target
  logits (max |diff|=1.379499 at 22365: 1.317944 vs -0.061555)`. Same state in
  one 2-row batch equals itself exactly (`row0-vs-row1 maxdiff=0`), snapshot
  restore is exact, and each row matches its own session, so this is not a
  row-key or contamination bug. Per-layer traces of the same session state
  show both paths agreeing to ~1e-8 through layers 0-1, then a relative
  divergence of 1e-4 by layer 3, 1e-3 by layer 8 and 5e-3..1e-2 from layer 24
  on, i.e. the final logits sit 0.1% of norm apart with `corr=1.00`. Layer 2-3
  is where the first quantized value crosses a rounding boundary; the two
  pipelines then amplify it like any 48-layer quantized network. Disabling the
  batched GatedDeltaNet kernel, the merged `HcCombineQ8_1` combine and the
  `pending_combine_`/`HcMixQ8Fused` deferral all leave the numbers
  byte-identical, so no single kernel swap restores parity. Bit-exactness is
  only reachable by making the batch path call the serial kernels per row,
  which removes the reason the batch path exists.
- `qwen38_flash_next_gpu_probe --mtp-audit`: `recursive-carry rel_rms=0.0019
  max_abs=0.037` against a `5e-5` limit, while `full-hidden-norm` is exactly
  `0.0000000`. Same class: an over-tight bound on a carried hidden state, not
  a defect in the carry.

Treat exact cross-pipeline logit equality as unreachable until the batch path
shares the serial kernels; same-pipeline comparisons (`mixed_batch_exact`)
remain meaningful.

## Port 2026-11-17

Swept `800ce328..842295e4` (upstream v0.35.0, 9 commits). One port, rest N/A.

### [x] #1236 - fuse the vision encoder attention into one WMMA kernel

Upstream: `6bd1051f` (touches only `src/families/qwen/vision/encoder.hip`).
Replaces the Softmax kernel + two hipblasGemmStridedBatchedEx passes +
AttentionRows with one `FusedAttention` kernel: BF16 WMMA QK
(`__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32`), online softmax over 32-key
tiles, FP32 PV accumulation, one block per 128 queries x head, head dim 72
zero-padded to 80. Drops the scores/probabilities scratch allocations.

Port notes: applied verbatim into `src/models/qwen/vision/encoder.hip`; the
regions it rewrites were byte-identical to upstream's parent (fork divergence
is confined to the weight-upload path). Verified against the pre-port build
with `qwen_vision_serving_test` (flash model, MTP, generated gradient images
in `%TEMP%`): AR generations identical on all requests, append/snapshot
oracles exact, image_cache behavior unchanged. The MTP concurrency tail of
that suite is flaky on this host for both builds (greedy controller picks a
different depth under batch-cost timing; the test comments acknowledge it),
so it is not the gate - the AR/oracle comparisons are.

Windows fit: pure HIP, no new dependencies.

### N/A this window

- `842295e4` #1251 demand-mapped session state + RAM-cache lending: needs
  `src/cache/`, `state_page_pool`, `component_text_cache` - absent in fork.
- `6ecfa504` #1249 host buffers vs compaction: `host_allocations.{cpp,hpp}`
  absent; Windows always falls back to hipHostMalloc anyway.
- `9a198f46` #1237 NPU Q8Gemm one-job + tiled host attention: upstream NPU
  track absent; fork keeps its own XFlash-Next staging.
- `a59df291` #1224 prompt checkpoints in prefill (watch item from 11-14):
  checkpoint stack absent -> closed as N/A.
- `3844dafd` #1253 cache tests, `0260e116` #1252 release 0.35.0,
  `38039464` #1239 CI drafts, `2cf36518` #1238 CI XRT lib order: no fork
  surface.

Community (pushed_at + commit scan since 11-13): strata/basalt/infernix active
but no gfx1151/HIP content (basalt grepped: nothing); bubo, qwenllama.cpp
unchanged. Watch list unchanged: #893 (8-bit K/V rows), #1116 (DSpine).

## Sweep 2026-11-17 (upstream `842295e4..f6346864`, 3 commits)

One port, rest out of scope.

### [x] #1256 - return 400 `invalid_audio_input` for undecodable audio

Upstream: `d409c268`. `Transcribe` used to report a `DecodeWav` failure as
the same opaque error as a model failure, so a client uploading a non-WAV got
500. The request now carries a flag from the decode throw to the caller.

Fork mapping: upstream's `src/ext/asr.hpp` struct is this fork's
`src/models/qwen3_asr/transcription.hpp::TranscriptionResult`, so the port is
`bool invalid_audio{false}` there, set before the `throw` in
`hip/transcription_runtime.cpp` and copied back after `*result = {}` in the
catch. `audio_asr_api.cpp` uses it in the streaming `log->error_code` ternary
and for a 400 `invalid_audio_input` before the 500 `transcription_failed`.
`asr_websocket.cpp` and the `transcribe` CLI need no change (the flag is inert
where HTTP status does not exist).

Verified with `qwen3_asr_audio_api_test` in `build/cpu-test`, extended with
`TestFailures` (400 body code for non-stream, `invalid_audio_input` on the
stream log and SSE event, and 500 `transcription_failed` unchanged when the
flag is clear): PASS.

### N/A this window

- `f6346864` #1258 share session state across more sessions: touches
  `component_text_cache`, `src/mem/account.*`, `state_region`, `state_page_pool`
  (the cache subsystem this fork does not have; same disposition as #1104,
  #1224, #1251).
- `10c578aa` #1259 ASR FLAC/MP3/Ogg uploads: new feature (decoders in
  `audio.hpp`, new `qwen3_asr_decode_test`), outside a fixes/perf sweep. Worth
  a look only if the fork wants those formats.

Community: no new scan this window (the 11-17 scan in the entry above found
nothing gfx1151-portable). Watch list unchanged: #893 (8-bit K/V rows), #1116
(DSpine). Next sweep from `f6346864`.

## Prefill re-baseline vs stock v0.35.0 (2026-11-17, Windows)

The 2026-10-31 gap table (7% d0 / 13% d32K prefill deficit vs stock v0.24.0)
was stale: ~8 prefill ports landed since, but so did upstream releases.
Downloaded the stock v0.35.0 Windows binary (`0260e116`) and ran one
interleaved A/B sitting (3 pairs, `bench -p 512,2048,4096 -n 64 -d 0,16384
-r 2 --temperature 0`, fork = `build/release/gufo.exe` at `99f1d8b8`,
engine otherwise idle):

| cell | fork | stock v0.35.0 | delta |
| --- | --- | --- | --- |
| pp512 | 1188 | 1225 | −3.0% |
| pp2048 | 1685 | 1767 | −4.6% |
| pp4096 | 1661 | 1729 | −3.9% |
| pp512 @d16384 | 1031 | 1056 | −2.4% |
| pp2048 @d16384 | 1474 | 1538 | −4.2% |
| pp4096 @d16384 | 1584 | 1645 | −3.7% |

(Per-rep numbers consistent; deltas exceed run spread everywhere except
pp512 @d16384.) Decode stays ahead of stock as before. The old gap is mostly
closed but a stable ~3-5% prefill deficit vs current stock remains.

Triage: the 2026-11-08 reverted triple (#969/#958/#912) does not explain it —
the deleted notes put the HC fusion at ≤+0.3% on batched *decode*, #958 at
noise, #912 is a correctness fix. `GUFO_TRACE=1 GUFO_TRACE_LAYERS=1` does
split a prefill pass (the earlier "one `verify` phase" note was wrong): a
repeated pp2048 pass is 1,529 ms of `verify-body`, of which MoE 610 ms (40 %,
router + shared + routed experts), DeltaNet 434 ms (28 %; `ph-gdnproj` 233,
`ph-gdnscan` 112, `ph-gdnout` 89), combines and mixers 277 ms (18 %) and
attention about 110 ms. This host has no `rocprofv3`, and stock v0.35.0
prints no trace at all, so the split is fork-side only. The BLAS-runtime
hypothesis
was checked and killed on 2026-11-17: the fork's `rocblas.dll`/
`libhipblaslt.dll`/`amdhip64_7.dll` (build/release, TheRock) are SHA-256
**identical** to the ones stock v0.35.0 ships, so both binaries run the same
GEMM runtime. Bench CLI defaults also match on the prefill path (help diff).
The flag angle was killed too — this fork compiles with GNU-style `clang++`
(WINDOWS-DEV "HIP build"), not clang-cl, so its `-ffast-math`/
`-ffp-contract` options were always live and upstream #1215 (the `/clang:`
prefix fix) is N/A. Two more environment hypotheses were measured and killed
the same day: `GUFO_PLATFORM_TUNING=none` (all nine Windows-default switches
off) matches `all` on pp2048/pp4096 within spread, and `GUFO_DECODE_COPY=off`
(1.58 GiB of Q4_1 decode copies skipped) matches `balanced` likewise.

The leading suspect was upstream, not local: #779 "masked 16-row prefill
GEMM" merged 2026-10-28 (`1fc829ea`) but every fork sweep after that kept
listing it "still open" and it was never ported. It was ported and measured
(see the next section): bit-exact, no bench-cell movement — the deficit cause
remains open.

## Port of upstream #933 grouped GEMM raster + 16384-token prefill chunks (2026-11-18, Windows)

Ported `0bc453f2` ("grouped GEMM rasters", PR #933) from upstream by
hand-resolved cherry-pick (conflicts in engine.cpp/engine.hpp,
kernels.hip.cpp DenseF16GEMMKernel vs our `row_tile_offset`, EXPERIMENTS.md).
Changes: `GroupedRasterTile` block mapping in `DenseF16GEMMKernel` and
`W8A8BlockedWmmaGEMMKernel` (kRasterTokens=4096), `kDefaultPrefillChunkTokens`
8192 → 16384 (experts amortize over ~320 rows; grouped raster keeps
activations cached; ~4 GiB more scratch), `kPrefillTailTokens=128`.

Gates:
- Unit: `qwen38_flash_next_projection_ops_test` (gpu-test) PASSED, including
  the 9001-row chunk-straddle cases ported with the PR.
- Bit-identity: skipped deliberately — #933 touches only prefill chunking
  and GEMM tile raster order; per-element GEMM math is raster-invariant and
  row-independent under chunking, the decode path is untouched, and the
  straddle test covers the boundary directly.
- A/B vs stock v0.35.0 (3 interleaved sittings, `-n 8 -r 2`): fork now
  **ahead at ≥8192 rows** — pp16384 1718-1726 vs 1687-1691 (+2%), pp16384
  @d16384 1673-1675 vs 1639-1641 (+2%), pp8192 1712-1719 vs 1709-1711
  (par). pp4096 ran noisy this sitting (±50 both sides, both elevated);
  earlier sittings put the fork 3-4% behind there, unchanged by this port
  (4096 < 8192 = old chunk size, so single-pass either way).

Conclusion: long-prefill deficit closed and reversed; the residual deficit
is confined to sub-8192 passes (pp512-4096), where #933 by construction
cannot help. EXPERIMENTS.md gained the upstream "Long prefill passes"
section; the dropped "Routed prefill experts" section documents kernels our
585cba12 rework removed (see the 2026-11-18 triage section above).

## Port of upstream #779 masked 16-row prefill GEMM (2026-11-18, Windows)

Ported `1fc829ea` ("masked 16-row prefill GEMM", PR #779) from upstream. The
patch applies clean with `git apply --exclude='docs/*'` (copy kept at
`%TEMP%\opencode\779.patch`). It touches
`src/models/qwen/hip/kernels/prefill_quant_gemm.hip`, the
`small_batch_*.{hpp,hip}` family, `ops/gemm.hpp`, and
`tests/models/qwen/hip/quant/q4kxl_quant_ops_test.cpp` (fork test needed a
local `const FormatCase q4{Type::kQ4_K, "Q4_K"}` addition; one duplicated
`(q5,11)` case dropped, one dropped `(q4,9)` case restored).

What it does: K-quant small-batch prefill GEMM previously split 9-15-row
calls (e.g. 8+1) into two launches reading the weights twice; the port adds
a `valid_rows` mask so one 16-row pass serves the tail, weights read once.

Gates:
- Unit: `qwen_q4kxl_quant_ops_test` (gpu-test) PASSED, masked-16 exactness
  mismatches = 0.
- Bit-identity: baseline (pre-patch) vs patched exes, `bench --logit-eval`
  decode/verify width-1 dumps SHA-256 identical (2 schedules, 0 files
  differ). Prefill dumps >1 row are impossible in this bench (executor caps
  `n_logits` at 8 without speculative MTP; pre-existing limitation, same on
  baseline), so the 9-15-row path rests on the unit test's op-level
  exactness.
- A/B vs stock v0.35.0 (3 interleaved sittings, `-n 8 -r 2`): pp512/2048/
  4096 @d0 and @d16384 all within noise of the pre-port numbers — fork still
  ~3-5% behind stock. Expected: the bench prefill cells are multiples of 16
  rows, so the dispatcher never takes the masked 9-15-row tail; those widths
  arise in multi-request verify batches / adaptive widths, which `bench`
  cannot isolate.

Conclusion: keep the port (strict win for 9-15-row tails, bit-exact, no
regression on any cell), but it was **not** the cause of the residual
prefill deficit. The re-baseline triage above stands with #779 eliminated;
remaining candidates are inside the 16-row-group path itself or scheduling,
and need a real GPU profile (Linux host) to split further. Watch list for
future ports unchanged: #893 (8-bit K/V rows), #1116 (DSpine).

## Prefill down-projection tile map on the v3.1 weights (2026-11-18, Windows)

The sub-8192 deficit reproduces on the shipped Dynamic v3.1 weights, at the
same magnitudes as the older snapshot, so it is not a weight-file effect
(`bench -n 16 -d 0 -r 3`, one engine at a time):

| cell | stock v0.35.0 | fork | delta |
| --- | ---: | ---: | ---: |
| pp512 | 1,190.5 ± 8.0 | 1,155.6 ± 12.6 | −2.9 % |
| pp1024 | 1,242.5 ± 46.6 | 1,165.2 ± 38.9 | −6.2 % |
| pp2048 | 1,332.0 ± 1.8 | 1,263.6 ± 2.1 | −5.1 % |
| pp4096 | 1,388.8 ± 1.0 | 1,332.8 ± 0.7 | −4.0 % |

Stock v0.35.0 runs the same prefill route as this fork — WMMA paired gate/up,
shared expert on a side stream, MMQ `_moe_pair_unique` only off the prefill
path — with one structural difference: it serves the down projection from
the same 128-token tile map as gate/up, where the fork builds a separate
64-token map for down. Porting `case 128` into `RoutedF16Gemm` and pointing
down at the pair map reproduced the recorded `--validate-prefill 512`
signature exactly (rmse 0.784478, cosine 0.977355, max 4.63813) and moved
nothing: pp512/1024/2048/4096 1,155.6/1,165.2/1,263.6/1,332.8 →
1,143.1/1,155.8/1,264.4/1,342.7 tok/s, within spread apart from a
possibly-real +0.7 % at 4,096 and −1 % at 512. Reverted; the 64-token down
map stays.

What is left is attribution: the fork-only phase split puts MoE at 40 % and
DeltaNet at 28 % of a pass, but with no stock-side trace and no `rocprofv3`
on Windows nothing inside those phases can be compared across the two
binaries. The next real step is `rocprofv3` on the Linux host. The same-day
llama.cpp forward rescan found nothing gfx1151-portable
(`docs/LLAMA-CPP-PORT-202610.md`).

## Basalt decode-speed review 2026-11-19

`jesdga95/basalt` at `4596d63`, full source review rather than a commit sweep.
Basalt is the closest sibling engine (same model family, CUDA sm_120, experts
in system RAM) and its decode design is written up in
`docs/precision/qwen38-flash-next.md` there. This fork already has most of its
headline mechanisms in some form: native nextn MTP with adaptive width and
confidence cuts, prompt lookup, Q8_1 activations into MMQ, W8A8 wave64 GEMMs,
hipGraph decode capture, fused Q8 producers and the HC mixer, fast-sampling
top-64, PLE disk streaming. Listed below is what it has and we do not, ranked
by gain ÷ effort on one gfx1151 APU. Everything is exact unless marked LOSSY.

Basalt's exactness gate is worth copying with any of these: 275 greedy prompts
and a per-row logit hash, identical between `--spec 0` and the speculative
path; lossy knobs are off by default, warn once at startup, and are printed as
LOSSY by the bench.

### [-] int8 KV rows for the 12 full-attention layers

Basalt stores K/V as int8 with one fp16 scale per 64 values and dequantizes at
gather, so the attention kernels are untouched
(`include/basalt/models/qwen4exp/kernels/kv_q8.hpp`). The fork's Flash-Next KV
is F16 only (24,576 B/token), and upstream #893 was rejected in triage for its
960-commit infrastructure gap, so the format has to be written here either
way. Halving the per-token KV read is the largest decode lever left on a
bandwidth-starved APU, and it grows with depth (tg128 is 51.6 at d8K and 27.4
at d256K). Acceptance: identical greedy tokens on the haiku and 1,951-token
prompts plus the logit hash, and a tg128 sweep at d0/8K/32K/131K.

Implemented and measured 2026-11-25 (UD-Q4_K_XL + shared MTP, MTP bench,
`-p 2048 -n 128 -r 2`, one engine at a time, before = HEAD `4cd67d3c`):

| depth | F16 KV | int8 KV | delta |
| --- | ---: | ---: | ---: |
| 0 | 58.78 ± 1.04 | 55.40 ± 0.46 | −5.8 % |
| 8,192 | 64.85 ± 0.93 | 56.66 ± 0.82 | −12.6 %* |
| 32,768 | 99.20 ± 2.12 | 99.14 ± 1.95 | flat |
| 131,072 | 94.93 ± 1.83 | 94.58 ± 1.73 | flat |

*Both d8K runs ended their turn early (48 vs 28 of 128 tokens), so the two
cells are not the same workload.

Quality (teacher-forced `--logit-eval`, 1,360 positions, schedules `1:p8`):
perplexity 12.4351 → 12.4193 on the decode schedule and 11.8957 → 11.8101 on
p8; mean |Δ target log-prob| 0.111 / 0.092 nats, max 1.35 / 1.24; top-1 moved
on 73 / 58 positions. Neutral in aggregate but not bit-identical, and the
per-bucket error is flat (0.26 nats at 0-50, ~0.10 beyond), which is per-token
quantization noise rather than a positional bug.

Verdict: reverted. The halved KV read is not on the critical path at any
measured depth — decode is already limited by the weight stream and the
attention split/merge latency, so the extra unpack (uint2 plus a scale per 8
values) only adds instructions, which is why d0 loses 6 %. Recorded so the
format is not written a third time without a new reason.

### [ ] Shape-fixed sum order, then batched decode windows

The fork records that batched and single-row decode cannot be bit-identical
(2026-11-16 entry). Basalt's rule is that each output column's summation order
is fixed by `(n_in, n_out)` alone, so a T-row window reproduces plain decode
bit for bit (`window_gemm.hpp`, `dense_tc.hpp`, `gdn_window.hpp`). With that
rule, several sessions' rows become segments of one verify window
(`BatchTable` in `dense/internal.hpp`, segmented GDN commit), and the weights
are read once for all of them. That is the batched-decode win this fork gave
up on, and it compounds with spec windows. Cost: an audit of every decode
kernel's reduction order, plus per-segment GDN destinations. Acceptance:
batched logits equal single-row logits on the same prompts, then the 4- and
8-session tg aggregate.

### [ ] Two-stage output head with an interval bound

Basalt scores the head's high int8 plane first, keeps every row whose upper
bound (±1.5·Σ|y| from the unknown low bits) can still beat the 64th best, and
rescored only those exactly (`q80_vhead.hpp/.cu`). That is provably the same
top-K at a fraction of the 248k-row head traffic. This replaces the heuristic
skip-vocab-block sampler as an exact option and supersedes the Q4_K draft head
(#1209, no win, no caller). Acceptance: bit-identical greedy output with the
two-stage path forced, then tg128 at d0.

### [ ] Relaxed drafting (LOSSY, opt-in)

Under sampling, keep a mismatched draft when the target gives it probability
≥ P; greedy, logit_bias, JSON and tool calls stay exact
(`qfn_decode.cpp` `accept_drafts`, `sample_tokens_probe`). Measured there at
+10.3 % (+5 % at temperature 0.6) for P = 0.5 and +20 % for P = 0.2. Thirty
lines of host logic on a probability probe, behind a flag that warns like
`tail_skip` does.

### [ ] Exact speculative sampling for sampled requests

Basalt draws the draft from the drafter's own distribution and accepts with
`min(1, p/q)`, then draws the residual, so the output distribution is exactly
the model's (`src/dense/session.cpp`). Quality-neutral, and a drafter that
spreads guesses like the model accepts more of them. Needs only the sampler
chain's p and q.

### [ ] Calibrated cumulative draft-length rule

The fork cuts the chain at a fixed 0.85 (greedy) / 0.95 (sampled). Basalt
calibrates the MTP's stated confidence into measured acceptance per
probability bin and stops when the running product falls below a threshold
(`include/basalt/core/draft_cum.hpp`, `src/spec/draft_policy.cpp`), with the
same rule evaluated on host and device so both agree. Host-only change feeding
`mtp_policy.hpp`.

### [ ] Suffix drafter upgrade

Basalt's prompt lookup hashes trigrams and 8-grams to the 4 most recent
positions and counts acceptance per match-length bucket, which then feeds the
window policy (`src/spec/suffix_drafter.cpp`). Drop-in for
`prompt_lookup.hpp` (currently a 12-token match) and pairs with the item
above.

### [ ] Verify-window exactness odds and ends

Per-row penalty histories (`sampler.hpp`), so repeat penalties cannot depend on
drafting; Philox keyed on `(seed, position)` (`philox.cuh`), so a seeded
sampled reply is reproducible across window widths. Both are small host/device
math with no perf claim.

### [-] Not porting

- int8 tensor-core GEMMs (`dense_tc.cu`, `dp4a.hpp`): RDNA3.5 has no int8
  matrix cores; the DP4A + WMMA MMQ path already covers the bandwidth trick.
- Persistent global-counter kernels, whole-request captured graphs, PDL
  (`mid_chain.hpp`, `graph.hpp`): launch overhead is a dGPU problem; hipGraphs
  and 16 CUs make this a wash.
- Expert tiers, residency maps, doorbell rings, route-prior
  (`expert_tier.hpp`, `dec_moe.cuh`): a PCIe problem; unified memory already
  keeps every expert resident, as the 2026-10-25 survey concluded.
- FP8/NVFP4 kernels, DFly2/DSpark drafters, cluster-greedy sampler, `run_pair`
  window pipelining: Blackwell formats, trained drafter weights we do not
  ship, or overlap that one die does not expose.
- Hadamard-rotated q4_0 KV (`kv_q4.hpp`): revisit only after the int8 rows
  land and the KLD gate has a baseline.

## Basalt/strata follow-up 2026-11-20

`jesdga95/basalt` at `8ba264c` (74 commits after the pass above) and
`niko1221/strata` at `3142b66b9` (448 after `v0.2.8`). Basalt is CUDA sm_120
only and strata has no HIP backend (`engine/` is SYCL, Metal, spark), so both
stay idea sources. Most of strata's work since October is multi-GPU, PCIe link
tuning, expert file tiers and Windows packaging: none of it applies to one die
on unified memory. Basalt's work since 11-19 is mostly console statistics and
its own MTP stack; three items are new to us.

### [x] 2-bit proxy screen on the draft head (`a718471`, `51a299b`, `1e08dcd`)

A draft step scores `kMtpDraftVocab` = 98,304 head rows plus
`kMtpDraftExtraRows` = 1,024 gathered rows (`MtpHead`/`DraftLogits`,
`kernels/rocm/executor.cpp:1043`, `:3153`). At Q8_0 that is roughly one
byte-and-scale per weight over ~99k rows — outside the routed experts, the
largest read in the decode loop, once per chain position.

Basalt keeps a second copy of the head at 2.5 bits per weight (one byte per
32-row × 64-column tile plus an fp16 scale, `kernels/head_proxy.cuh`): a DP4A
pass scores four rows per byte quad, every row within `kRescoreDelta` = 5.0 of
the best is kept up to `kRescoreCap` = 64, and those are rescored exactly
against the real head rows with the fused Q8_1 activation the norm already
produces. Only the top-1 draft token can move, the verify path is untouched,
so replies stay target-model quality. Their numbers are 264 µs cold → 87–118 µs
for the head pass, and a 1.37 → 1.18 ms draft window on prose (sm_120, not
reproduced here).

Why this is not `#1209` again: `#1209` quantized the rows the draft reads, so
the logits themselves moved (A/B'd 11-13: tg128 noise, −3 % at d16384). Here
the scored rows stay Q8_0 and the screen only picks which ones to read; the
error mode is a missed top-1 that costs acceptance, never a wrong reply. It
also composes with `draft_vocab.hpp` rather than competing with it.

Gate before writing it: `tools/prof/prof.py` has no head stage, so the pass
shows up inside `gemm: gemv` / `gemm: tiled q8`. Add a label (or read `--top`
on the timed decode pass) and confirm the head read is on the critical path. If
it is already hidden behind other work the win is zero, as `#1209` found. Their
layout is CUDA-specific (planar quads for DP4A); the portable path in the same
file is the `kAll`/any loop, which is the form gfx1151 would take. The proxy is
a second resident buffer (~80 MB at our row count): fine in unified memory, but
it has to be rebuilt for `Options::draft_vocab` subsets or the subset head stays
unscreened. The device quantizer left over from `#1209`
(`kernels/rocm/draft_head.hip.cpp`) was the same idea in its worse form and is
now deleted (see below).

Landed 2026-11-22. `Executor::ScreenHead` (`kernels/rocm/executor.cpp:1081`)
quantizes the draft rows once at `Executor::Create` into a Q2_K proxy
(`rows × 840 B`), scores the proxy through the routed-expert GEMV
(`Executor::Dense` → `qfn_mmq_moe_vec`, one expert), takes the top 64, and
rescores exactly those rows through the Q8_0 head (`GatherRows` → `Dense` →
`ScatterLogits`). Runs only for the token pass (`draft == nullptr`) with
`Options::head_proxy`; the verify path and every scored value stay exact.
`--mtp-head-proxy` exposes it in `gufo serve` (default on).

What the measurements settled (all on the 8888 served command, sampled, latin
draft vocab; `tools/serving/agent-session.py`, 4 turns × 64 tokens, median
decode tok/s):

| change | result |
|---|---|
| proxy fit: one-off min/max kernel → canonical `RequantQ8_0ToQ2_K` (least-squares group refit, same byte layout) | **+6 %** (49.5/50.1 → 52.3/53.5), weakest turn +14 %; kept |
| `ScreenCap`/`CapLogits`: cap unscreened proxy logits one below the worst exact rescore before the scatter | correctness fix (argmax and the candidate pass could pick a proxy-valued row), 0 cost; kept |
| rescore the proxy top 128 instead of 64 | flat (52.8/52.0 vs 51.0/53.3); not kept — the refit already puts the true best rows inside 64 |
| survival gate `kMtpSurvivalFloor` 0.40 → 0.25 | flat (52.1/53.5/52.3); not kept |
| `--mtp-relaxed 0.1` | noise (52.1/53.6); not kept |
| cost-table recanonicalization post-proxy | already recorded as a loss at 366-396 of the model benchmarks (deeper chains, 66 % → 63 % marginal acceptance); not retried |
| depth check, greedy `-p 1 -n 128 -d 16384 -r 2` | 95.75 ± 3.36 (canonical fit) vs 96.89 ± 2.25 (one-off) — no depth regression |

Engineering notes for the next change here:

- `MtpCandidateLogits` packs the 64 scores immediately after the 64 ids, so the
  selection result is one contiguous copy from `s_.mtp_ids`. Any rescore set
  wider than `kMtpCandidates` needs its own id/scratch buffers or the scores
  overwrite the ids; the 128-row attempt did that and still measured flat.
- Never shrink the rescore set below the proxy top 64: a missed top-1 costs more
  acceptance than the rescore pass costs time (basalt measured 4.2 → 1.4).
- `GUFO_TRACE=1` has no head phase: head work sits inside the `draft` and
  `verify` phases, so the head-vs-rest split cannot be read from the trace. The
  evidence that the head is on the critical path is the latin draft-vocab A/B
  (+4.9 % for roughly halving the head read), not the trace.
- The proxy GEMV is bandwidth-bound at the 273 GB/s ceiling; the served cycle is
  93.9 % GPU-busy, so the remaining slack is host submission, not kernels.
  `prefix-end->body` idles 1.04 ms of GPU per cycle behind 1.54 ms of host work
  (1000+-node `hipGraphLaunch` plus the n-gram `StartRead` on Windows), and a
  submission thread is the only fix: ≤2.5 % ceiling, threading risk across the
  whole submit path, not taken.
- Do not trust `hipStreamSynchronize` timings for many-node graphs on Windows;
  it returns up to ~0.7 ms late after the launch (comment at
  `executor.cpp:2271`), which is why the flag-wait mechanism exists.

Paper check (2026-11-20, no run): the draft head is 2560 wide
(`config.hpp:24`), 98,304 prefix + 1,024 gathered rows, Q8_0 ≈ 1.0625 B/weight
→ ~270 MB per draft position, ~1.0 ms at the 273 GB/s ceiling, bandwidth-bound.
At the recorded 1-2 drafts per ~23 ms cycle that is 4-9% of the cycle, and a
2-bit copy cuts the floor to ~0.25 ms (~3-6% decode). The `latin` draft-vocab
A/B (`--mtp-draft-vocab latin`, +4.9% decode for roughly halving the head
read) already shows the head on the critical path, so the profiling gate above
is confirmation, not a prerequisite.

### [ ] Routing shortcuts: the only MoE traffic cut left (`55a7ef3`, `1bf8fd1`, `d2a93cf`)

Basalt made `--route-tail-skip` (keep the top-k router sum, drop the last m
experts) and `--route-prior` (score from an int8 EWMA of past scores, take the
top m; per layer, one read per row) shared opt-in warn-once flags. The 11-19
note filed route-prior under "not porting" as a PCIe trick; on unified memory it
is a traffic cut rather than a residency trick, and routed experts are ~40 % of
a pass at ~95 % of their own bandwidth ceiling, so reading fewer experts is the
only way left to read fewer bytes. It is LOSSY and the tree has no KL gate
(`--validate-prefill` rmse/cosine is all there is), so this is an experiment
behind a quality gate first, not a port.

### [ ] Counters before the rocprofv3 trace

Basalt's new console statistics publish per-position draft acceptance, tokens
per window per slot, and a sampled expert-lookup histogram over 640 experts.
The ~676 ms non-routed tier is still waiting on a Linux `rocprofv3` run; a few
host counters where those numbers come from (acceptance per chain position in
`engine.cpp`, experts touched per layer) price most of it from an ordinary run
on this box.

### [-] Bounded window on the draft attention (implemented 2026-11-23, no win)

strata's `docs/STRIX_HALO.md` lists `--mtp-window`: cap the drafter's own
attention to recent KV rows, target attention untouched, so output stays exact.
Implemented as the opt-in `--mtp-window N` (default 0 = full draft context) in
`qwen38_flash_next`: `AttentionKernel` keeps blocks with `b * ratio >= kv_start`
where `kv_start = n_kv - window`; the mask-walk compacts only qualifying blocks.
A/B on this host (UD-Q4_K_XL + shared MTP, tg128, temp 0, 2 reps):
  depth 0: 59.92 (window 2048) vs 55.00 (baseline) — baseline variance ±6.09,
  not a reliable win; depth 16384: 96.13 vs 97.12 (flat, within noise).
Attention is not the bottleneck at 16 K (the Q2_K head proxy already covers the
dominant read), so the flag stays opt-in and the default remains full context.

### [-] Already ours, or not porting

- Basalt's per-step confidence cut (`023fc98`): we end the chain at the first
  proposal below `kMtpGateProbability` (`engine.cpp:1294-1299`).
- Q8_0 output head (`caa7c7a`); quantizing a normed row once for several
  projections (`a365240`) — we have the fused `FusedRMSNormQuantize` producers.
- strata's `HC_Q8`: our HC down projection is already Q8_0
  (`kernels/rocm/executor.cpp:1834`).
- The speculative-stack items from 11-19 (calibrated cumulative length rule,
  suffix-drafter upgrade, exact speculative sampling, relaxed drafting).
  `MtpAcceptTable`/`MtpDraftLength`/`MtpBatchController` is ahead of basalt's
  fixed cumulative-product rule, and `prompt_lookup.hpp` already does 3-gram
  hashing, 12-token matches, 16 recency candidates and resume gating. Their
  versions are a downgrade, and the lossy ones want a gate we do not have.
- strata's multi-GPU, PCIe, expert-tier and packaging work, and basalt's expert
  victim eviction (`aa73394`): unified memory, one die.

### Process note from strata

Their Strix Halo document pins a per-shape hipBLASLt solution table per
architecture *and* library version, and records that `SH_STREAM` tuning flips
sign between hosts: +1.8/+6.7 % on Linux iGPU, −6.9 % on Windows. We are porting
Linux wins on a Windows host, so every stream/BLAS setting needs its own A/B
here instead of being copied.

### Open list, re-ranked

1. int8 KV rows for the 12 full-attention layers. Basalt now refuses batch
   slots with any other `--kv` (`d32e310`), which suggests the format is stable
   enough to write once here.
2. The 2-bit proxy screen above, gated on the head-pass measurement.
3. Shape-fixed sum order, then batched decode windows.
4. The draft-KV window.

Superseded by the open port ledger at the end of this file (2026-11-27).

## Sweep of upstream, strata and basalt (2026-11-21, Windows)

Upstream `f6346864..origin/main` (36 commits), strata `3142b66b9..6e38f588`
(224), basalt through the 11-21 push.

- `2e50748f` (#1265, wide passes on a transient second scratch set) and its
  serve companion `425e3513` (#1274): N/A on speed. The fork already runs
  resident 16,384-row prefill passes (`#933` port above; `PrefillCapacity()` is
  `--prefill-chunk`, default 16,384), so the wide-pass win is ours and these
  commits only hand the ~4.1 GiB back to decode. Their transient form needs
  demand-backed pages (`PagePool::prop/access`, `hipMemAddressReserve`), and
  there is no demand mapping anywhere in `src/`. Revisit only if resident
  scratch starts costing sessions; the cheap probe first is a
  `--prefill-chunk 8192` A/B on decode gaps.
- `d6fc5495` (-O3 through clang-cl): N/A — the fork builds with the GCC-driver
  `clang++.exe`, and the release presets already carry `-O3`.
- `8327275c` (IQ2/IQ3 sign apply via `__vcmpne4`/`__vsub4`): already ours in
  `deepseek_v4_flash/kernels/rocm/mmq/ds4_mmq.hip.cpp`.
- The GGUF-header Rust/descriptor commits and all cache/serve commits: N/A
  (own loader, no `src/cache`, no `src/ext`). `afaca7d2` (#1267) is Linux
  diagnose-only. A "free load arena between phases" item carried in notes
  (#1296) does not exist upstream; dropped as a bad number.
- Watch: #893 (8-bit K/V rows) and #1116 (DSpine drafter) are both still open;
  the wait verdict holds.
- strata's 11-21 batch is Hy4-Flash (Tencent) enablement — runners, codecs,
  vision, DFly2 drafter for that family. Nothing portable to flash-next.
- basalt's new work is Inkling 2 Mini and CUDA micro-opts, plus a cluster that
  implements open item 2 from several sides: `a718471` (2-bit proxy head screen
  from a resident Q2_K copy in decode), `51a299b` (exact row rescoring of the
  screened proxy picks), `1e1461c9` (screen draft logits with a 2-bit copy),
  `81acb504` (2-bit fold + screened top-k), `bf33f45e` (two-stage output head:
  candidate screen + narrow rescore). Reference implementations for the
  head screen; the port to our head stays ours to write.

Open list unchanged.

Open list 2026-11-25: int8 KV rows are a measured no-win (above), the head
proxy landed 2026-11-22 and the draft-KV window is a measured no-win
(2026-11-23), so shape-fixed sum order and batched decode windows are the only
open port.

## Sweep 2026-11-26 (upstream `f6346864..cead7b61`, 60+ commits)

The 11-21 sweep stopped before this window, so it had never been triaged.
`origin/main` is `cead7b61`; the review clone fetched to it.

### [x] `3a6897bb` #1369 - advance a deferred token before a multi-token step

`StepDecode` enters `StepMultiTokenDecode` without checking `advance_pending`,
and `TextRunnerPool::Request::DecodeStep` rejects a pending selection. A
batched plain advance (a decode batch whose plan exceeds the multi-token
width, or `batched_multi_token_decode` off) can defer a published token for a
snapshot capture and leave the request pending; when it later decodes alone
the request fails with `text runner cannot decode a step with a pending
token`. Ported as `AdvancePending` plus a guard at the top of
`StepMultiTokenDecode` (one choke point, so the batch entry points are covered
too), 18 lines in `text_generation_scheduler.cpp`, with
`TestDeferredAdvanceResumesMultiTokenDecode` in the scheduler test: it fails
without the guard with that exact message and passes with it.

Latent here rather than live: `MaximumDecodeBatchWidth()` is derived from the
context (`clamp(max_context / rows_per_session, 1, 8)`), so with MTP on and any
real context both capability flags are set and the combination the test builds
cannot occur. Kept because the scheduler accepts it by API and the failure is a
hard request error.

### [x] `0ec80e5a` #1321 part 1 - wave32 MoE: measured regression, reverted

Porting `moe_wave32.hip.cpp` into this tree (its `moe_wave64.hip.cpp` parent
was byte-identical to ours) plus the split group list took an A/B on identical
prompts, same binary path, `bench -p 1024,2048,8192 -n 0 -r 2 --temperature 0`:

| Prefill | wave64 (baseline) | wave32 | Delta |
| ------- | ----------------- | ------ | ----- |
| pp1024  | 1,454.28 tok/s    | 1,424.50 tok/s | -2.0 % |
| pp2048  | 1,626.91 tok/s    | 1,596.25 tok/s | -1.9 % |
| pp8192  | 1,674.72 tok/s    | 1,667.22 tok/s | -0.4 % |

Halving the wave halves the rows one weight-row read covers, so on gfx1151 the
single-request gate/up pass issues twice as many blocks for the same work. It
only pays upstream alongside the rest of #1321 (packed-K16 WMMA, batched HIP
graphs), so the file, the split group list and the CMake swap are reverted here.

### [ ] `0ec80e5a` #1321 parts 2-4 - Q8 WMMA, batched Q8 reuse, GPU grammar bitmasks

What is left of the commit, none of it measured upstream: packed-K16 Q8 WMMA in
`mmvq.hip.cpp`, batched activation-Q8 reuse (`q8t_src_`, `SiluScaleQ8_1`,
`HcCombineQ8_1`, `moe_gated_vec_preq` in `batch.cpp`) and the GPU grammar
bitmask in `VerificationCandidates`. The Q8 reuse only pays with more than
`kDecodeRows` = 8 batched rows, i.e. several concurrent sessions; single-session
serving never enters it. The grammar bitmask needs a GPU grammar path, which
this tree does not have (constraints are applied on the host).

### Not applicable (verified against this tree)

- `b8c1f090` #1397 one-row dense Q4_K draft head rounding: there is no
  `qfn_mmq_q4_K_dense_vec_preq` here (the draft head is Q8_0 with the Q2_K
  proxy), so the kernel it fixes does not exist.
- `9c585ace` #1368 split snapshot copies at KV mapping boundaries: only a
  demand-mapped-state fault mode, and this tree has no demand mapping
  (2026-11-21 entry above); snapshots here restore 176 MB in ~7 ms.
- `46500f82` #1299, `c3018d64` #1308, `7314f1d2` #1333, `9cde650f` #1311:
  built on `src/sched/` and demand-mapped session pages, neither present here.
- `48d28b08` #1332 client-visible HTTP/SSE latency: a 933-line rewrite of
  `http_server.cpp`; not a small port and nothing to measure first.
- The Rust migration (serve, HTTP, JSON, tokenizer, PNG/JPEG, manifests),
  extension/Loom headers, Inkling 2 and the DeepSeek kernel deletion: other
  architecture or other models.
- `b96df972` #1399 reports non-finite router logits instead of a GEMM failure;
  error text only, no behavior to port.

Open list 2026-11-26: nothing kernel-side is left that this box can measure in
single-session serving (wave32 MoE measured slower, above, and the other #1321
parts need multi-session batches or a GPU grammar path), so shape-fixed sum
order and batched decode windows from 11-19 are the only open ports. See the
open port ledger below (2026-11-27), which corrects this line.

## Open port ledger (2026-11-27)

Re-checked against the tree rather than the sweep notes, because several items
the notes still call open had landed. Already in: batched activation-Q8 reuse
(`ReadyQ8`/`xn_q8_ready_`, `executor.cpp:1413`, consumed by
`qfn_mmq_moe_gated_vec_preq` at 1841), route tail skip (`tail_skip`,
`tuning.hpp:60`), relaxed drafting (`mtp_sampling.hpp:103`), exact speculative
sampling (`SampleMtpProposal`/`SampleResidual`), the calibrated cumulative
draft-length rule (`MtpLengthController`, `MtpAcceptTable`), K-order sums in the
HC/GDN kernels (`kernels.hpp:317`) and the skip-vocab-block sampler
(`kSkipBlock`). The 2-bit draft-head screen landed 2026-11-22, the draft-KV
window and int8 KV rows are measured no-wins, and this fork has no grammar path,
so #1321 part 4 is N/A.

Still open, ranked by what it buys:

1. Shape-fixed sum order, then batched decode windows (11-19). Blocked on the
   batch/serial mismatch (`qwen38_flash_next_session_test --batch-only`, 1e-2 by
   layer 24), not on a missing path: `batch.cpp` already runs the batched
   pipeline. Fix each output column's reduction order by `(n_in, n_out)` alone,
   and add the per-row penalty history and Philox keyed on `(seed, position)`
   that the sampler lacks. Acceptance: batched logits equal single-row logits,
   then the 4- and 8-session tg aggregate.
2. Bubo leader/follower prefix sharing and in-pass boundary capture
   ([AGENT-SESSION.md](AGENT-SESSION.md) items 6 and 7). The remaining
   agent-session gap is prompt reuse, not kernels.
3. Two-stage target head with an interval bound: the ~248k-row head GEMV still
   reads every row per token. `DistributionFromTop` trims the host row only and
   `ScreenHead` covers the draft head only.
4. Host counters: no per-chain-position acceptance counter and no
   experts-touched-per-layer counter exist, and `prof.py` has no head stage, so
   the ~676 ms non-routed tier cannot be priced without a Linux `rocprofv3` run.
5. llama.cpp `#31188`: fuse GLU into the wide pair path. `GatedExperts` writes
   raw gate/up from `qfn_mmq_q4_K_moe_pair_unique` and a separate `Swiglu` reads
   it back (`executor.cpp:1870-1884`); prefill-only, low single digit,
   unmeasured.

Conditional, unchanged: `#1207` `--max-pending 0` fail-fast, `#1181` resume
captured prefills, `#1176` multipart request heads, and the open-PR watch
(`#893` int8 KV rows, `#1116` DSpine, `#944` live frontiers).

## Port 2026-12-10: hipBLASLt plan/enqueue locks (#1865 + #1899)

Two races inside one `HipblasLtGemm` instance, both aborting the process rather
than returning an error:

- `GetPlan` mutated `std::vector<std::unique_ptr<HipblasLtPlan>>` with no lock
  while another thread resolved the same shape - a reallocating `push_back`
  under a live reader.
- `hipblasLtMatmul` enqueued through the shared per-handle scratch/plans state
  with no guard; concurrent cold shapes produced
  `free(): unaligned chunk detected in tcache 2` and
  `exit_status=75 device_lost_shutdown`.

Touched `src/models/qwen/hip/kernels/hipblaslt_gemm.hip` and
`.../hipblas_gemm.hip` only:

1. Process-wide `g_resolve_mutex` (Tensile solution selection) then
   `g_plans_mutex` (plan vector); a per-instance `matmul_mutex` sits inside
   both. Order is resolve -> plans -> matmul, never inverted.
2. Plans are `std::shared_ptr`, the vector holds `shared_ptr`, and a lookup
   keeps its own reference so a concurrent insert cannot free a plan mid-use.
3. `GetPlan` scans under `g_plans_mutex`, resolves **outside** it, then
   re-scans and drops the loser of a resolve race.
4. `RunBf16` refuses (returns false) on a null operand, a null workspace, or a
   workspace the plan cannot fit, instead of enqueueing garbage; only the
   `hipblasLtMatmul` call itself is inside `matmul_mutex`.
5. `TuneBf16` holds `g_resolve_mutex` for the whole tune, wraps each timed and
   warm-up enqueue in `matmul_mutex`, synchronizes outside the lock, and
   installs the tuned plan under `g_plans_mutex` (replacing, not appending, when
   the shape already exists).
6. `SavePlans` snapshots the vector under `g_plans_mutex`;
   `LaunchHipblasGEMMBF16` throws on a null operand (the non-BF16 launch keeps
   its old behaviour).

Deliberately not ported: upstream's `g_plan_resolutions`/`g_plan_cache_hits`
counters, the `HipblasGemmRefusal` enum + refusal logging, `options.instance`,
`ResetHipblasLtPlanCounters`, and its three new test files. None of it affects
crash safety; it is telemetry with header churn.

Verification: `cmake --build --preset release` links clean;
`tests/kernels/hipblaslt_runtime_cache_test.cpp` gained a concurrency block
(one shared instance, 8 threads, each with its own cold `m = 32*(t+1)`, k=64,
batch 32, 12 rounds, zeroed operands, output must stay zero) and
`ninja -C build\gpu-test hipblaslt_runtime_cache_test` runs it to
`PASS: hipBLASLt persisted runtime plan`. No negative control was run locally
(the pre-fix tree was not rebuilt); upstream measured 13/16 aborted runs with
this repro shape. No perf or numerics change: the lock is held only around the
enqueue, the tuner only during its own measurements.

## Port 2026-12-16: router projection + top-k fusion (mikealanni 3a23ee62)

`RouterFused` runs a decode pass's router projection and top-k selection (1–8
token rows) as one launch instead of two, saving one launch per layer. It
reuses the fork's `SmallGemm` and `RouterTopK` bodies, so logits, ids and
weights stay bit-identical; tests cover F32/F16/BF16, aligned and scalar
paths, guards, replay and uncovered-shape rejection. Local Qwen4 UD-Q4_K_XL
`-p 2048 -n 128 -r 5`: AR tg128 62.89→63.18 tok/s (+0.46%), MTP tg128
78.52→78.99 (+0.60%); prefill unchanged, depth 8192/32768 within noise.

Rejected the same sweep's cooperative 4 KB LDS `SmallGemm` (#1937 `bfcd8e8c`):
the fork's tokens-specialized `kWhole` vector path was faster at every runtime
shape and full-model AR/MTP regressed about 2%; the route was deleted.

**Reverted 2026-12-17** (`b5dcdd5c4`, the pre-baseline kernel rollback below):
`RouterFused` and its qualification tests are out of the tree; the decode
numbers above are historical.

**Re-landed 2026-12-17** (`6ae985455`): the fusion and its qualification tests
are back in the tree; the decode numbers above are current again.

## Fix 2026-12-16: WMMA wide-prefill attention causal-extent gate (`650126d1`)

The fork's wide-prefill attention gate compared the model-wide mask row stride against the WMMA union's 2048-word capacity. Qwen4-35B-A3B's GGUF declares `context_length = 1048576`, so the stride is 8192 words and `WmmaCausalAttention` (`src/models/qwen38_flash_next/kernels/rocm/kernels.hip.cpp`) refused every masked wide prefill — the fork fell back to per-token attention at 32K-131K tokens while upstream's fused kernel ran. The kernel's actual mask reads are bounded by the launch's causal extent; `mask_words` is only the row stride. The gate now checks the extent (`ceil(ceil((start_pos + n_tokens)/ratio)/32) <= kWmmaMaxMaskWords`) after the geometry check; sessions beyond 262144 tokens are still refused, and an old-gate pass always implies a new-gate pass.

Measured on this host (UD-Q4_K_XL, `-n 16 -r 2`): pp32768 2143.9 -> 3021.0 (+40.9%), pp131072 1661.3 -> 2882.6 (+73.5%), pp2048@d32768 1846.9 -> 2688.9 (+45.6%); pp2048@d0 and tg128 noise. Upstream `5bf9661e` built on the same host: 2999.3 / 2800.1 / 2775.7 — the masked cells land within ~4%. Keep: trace shows `ph-attncore` on all 20 QSA layers (was zero); `--validate-prefill` passes at 512/2048/4096 — the 4096 cell flips from failing the repo gate to passing (max_error 5.03 -> 4.82); the 16-head attention-ops unit tests cover dense/sparse-at-4096/masked (worst 3.3e-4); greedy output is semantically identical. Full record was [REVIEW-20261216b.md], deleted with this rollback; the open validate-prefill depth-divergence finding is carried in [EXPERIMENTS.md](models/qwen4-35b-a3b/EXPERIMENTS.md)'s quality caveat.

**Reverted 2026-12-17** (`b5dcdd5c4`, the pre-baseline kernel rollback below): the gate is back to the mask-stride comparison, so wide masked prefills again fall back to per-token attention; the measurements above are historical.

**Re-landed 2026-12-17** (`265c816c0`): the causal-extent gate is back; the measurements above are current again.

## Port 2026-12-17: prefill shortest-remaining-first with aging (#1861 `b20096f40`)

Upstream `b20096f40` reorders waiting prefills by remaining tokens instead of
arrival, with an aging escape so a long prompt cannot starve. The fork has no
`src/runtime/sched`, so the 2-file mapping applies:
`src/cli/serve/text_generation_scheduler.cpp` gains `kPrefillAging = 2`, a
`prefill_mark` admission stamp, `Remaining()`, and `NextPrefill()` ranking —
(0) remaining <= `decode_active_tokens` shortest-first (the unit finishes),
(1) aged (`waited >= 2 * remaining`) earliest-arrival-first, (2)
shortest-remaining — with ties to the earlier id; a `prefilled_tokens` counter
replaces `last_prefill_request_id` and the insert-before-last-served admission.
Upstream's 5-file diff maps 1:1 (the two `runtime/sched/policy` files have no
fork counterpart).

Gates: `text_generation_scheduler_test` passes (`TestEqualLongPrefillsGoInArrivalOrder`
renamed, new `TestLongPrefillAgesPastShorterArrivals`, updated
`TestShortArrivalBehindWaitingPrefill` — a short newcomer now prefills first).
Pure scheduling — no numerics, no kernel change.

A/B (this host, UD-Q4_K_XL, `serve llm -j 4 -c 32768`, serving_bench distinct
cohort C=4 — two ~9-23K-token doc prompts plus two ~100-token prompts, `-t 0`,
`--max-tokens 32 --no-cache-prompt`, warmup + 3 measured rounds, 2x
interleaved baseline/candidate in one sitting; server-observed TTFT):

| case | baseline TTFT | candidate TTFT | queue base -> cand |
|---|---|---|---|
| short-a (104 tok) | 972-5257 ms | 354-430 ms | 0.5-4131 -> 0.9-158 ms |
| short-b (100 tok) | 1344-5197 ms | 354-369 ms | 0.9-4131 -> 0.9-139 ms |
| long-b (11.7K tok) | 4827-13892 ms | 4850-10813 ms | ~130 -> 130-158 ms |
| long-a (22.9K tok) | 13663-14047 ms | 13525-13587 ms | 136-4131 -> 20-108 ms |

Aggregate output 2350-2365 -> 2411-2425 tok/s (+4.6%); request wall p50
14186/14300 -> 14065/13921 ms, p95 14942/14984 -> 14505/14436 ms. Server ITL
p50 233-287 -> 360-364 ms is the expected trade: short requests now decode
during the long prompts' prefill. Long-a TTFT is the total-prefill-work cohort
floor in both binaries since it schedules last. Upstream's shape (3x64K, mean
TTFT 67.0 -> 48.2 s) accepted a +4.5-5.1% last-completer regression; this
cohort's request wall improved instead. Keep.

Notes: client-observed TTFT/ITL were null in every sample (the harness records
no "useful" SSE events from the fork server — observability gap worth a
follow-up; the server-observed metric is the scheduler-relevant one anyway).
All completions were empty strings (the 32-token cap was consumed by thinking
deltas on raw-doc prompts), so the completion-hash comparison is vacuous;
quality evidence is the unit tests plus the pure-scheduling nature.

## Rejected 2026-12-17: GDN/Z overlap for wide prefill (#1928(a) subset of `4ec24c67`)

Upstream `4ec24c679` splits the GatedDeltaNet wide-prefill kernel so the serial
recurrence runs beside the side-stream Z projection: `GdnOutput::kRaw` writes
unnormalized rows to the `raw` scratch, a new `GdnRawEpilogueKernel` applies the
RMSNorm/sigmoid gate once the Z rows arrive, and the `GatedDeltaNet` row-split
branch takes this path for `n_tokens >= 2048` (`kGdnRawMinTokens`). Ported
locally (kernels.hip.cpp, +87/-4; the fork already had the Z side stream, the
`z_ready` event and the `raw` scratch) with the upstream `checkpoint` and
`out_half_stride` args dropped to match the fork kernel signatures.

Correctness fully passed: `--validate-prefill` 512 unchanged (fused path, below
threshold) and 2048/4096 bit-identical to the pre-port baseline (rmse
0.671107/0.941133, cosine 0.989889/0.981521, max 3.73873/4.82237), greedy haiku
byte-identical. The split path is numerically neutral, as upstream claims.

Rejected on performance. Interleaved A/B on this host (UD-Q4_K_XL, pp8192 -n 16,
3 base/cand reps, median): baseline 3095.52 tok/s (3095.52/3068.37/3113.94),
candidate 3011.74 (3011.74/2985.92/3015.60), **-83.78 tok/s (-2.71%)**,
consistent across all three reps with non-overlapping spreads. The split adds a
global-memory round-trip (unnormalized rows written to `raw`, re-read by the
epilogue) plus a second launch; for single-shot prefill the side-stream Z
projection has already completed by the time GDN runs, so there is no latency to
hide and the overhead dominates. The overlap only pays under multi-request
side-stream contention, which the single-shot benchmark does not exercise — this
matches upstream's own note that the split path is slower below its threshold.
With no measured win on any benchmarked cell the route was reverted rather than
kept as unmeasured code (cf. the #1937 SmallGemm rejection above). Revisit only
if a multi-request serving benchmark shows the overlap winning.

## Revert 2026-12-17: Splice, WMMA wide-prefill and the Dec-16 kernel adds (`b5dcdd5c4`)

The WIP parked in `stash@{0}` ("revert WMMA wide-prefill + Splice", saved
before the 2026-12-17 perf baseline) was committed as a revert of the tree's
recent kernel adds, restoring the pre-2026-12-16 state:

- The Splice structured copy in `prompt_lookup.hpp` (`kSplice*` fields,
  `Splice()`), with its tests.
- The WMMA wide-prefill block scorer with the #1928 exact-selection repair
  (`10e3a167`/`095ece239`; pp32768 +0.5%, pp131072 +2.0% over the scalar
  base): the scalar FP32 scorer is the current state.
- The WMMA wide-prefill attention causal-extent gate fix (`650126d1`; masked
  prefill cells +41-74%): wide masked prefills run per-token attention again.
- `RouterFused` (mikealanni `3a23ee62` port; AR tg128 +0.46%, MTP tg128
  +0.60%).
- Native Q6_K routed-down decode (`6a60361a`; pp2048 +4%, MTP tg128 +8%,
  load 22 s -> 11 s): `Experts()` re-encodes Q6_K -> Q8_0 again.
- The #1631 BF16/Q5_K/Q6_K mixer re-encode (`WidenBF16Row` path).

33 files, +380/-1678. The same WIP deleted `REVIEW-20261206c.md`,
`REVIEW-20261216.md` and `REVIEW-20261216b.md` (records of the rolled-back
work); they survive in git history.

The UD-Q4_K_XL load fix is NOT part of the rollback: `DenseCopy`,
`HcInjectUpload::kDequantQ5_K` and the IQ4_NL embedding re-encode survive
(re-verified: the Swift Q4_K_XL trunk + Q5_K MTP sidecar load and generate),
and `8e00dae92`'s #1861 aging (`src/cli/serve`) was untouched. The WIP also
carried the NPU Qwen4 slice work, committed with the revert (see `npu.md`).

Verification on the committed tree: `cpu-test` qwen38_flash_next 8/8, full
`gpu-test` `gufo.exe` build clean, smoke `bench -p 64 -n 8` (pp64 645.68,
tg8 59.02 tok/s) and a sampled `--think on` prompt run. The open
validate-prefill depth-divergence lead (rmse 0.54/0.67/0.94 at
512/2048/4096 vs upstream's 0.55/0.51/0.40) is carried in
[EXPERIMENTS.md](models/qwen4-35b-a3b/EXPERIMENTS.md)'s quality caveat. The
four items with recorded wins were re-landed on 2026-12-17 (five commits —
the scorer and its exact-selection repair land separately; entry below);
Splice and the #1631 mixer re-encode stay out, and the current tree loads and
runs without them (the load fix's `DenseCopy`/`kDequantQ5_K` paths cover the
mixer formats the XL artifact needs).

## Port 2026-12-17: index closed reasoning blocks for sampled prompt lookup (upstream `f21082a9` #1814, `75517e279`)

Upstream `f21082a92`: on thinking models, a sampled request's own
`<think>...</think>` block, once closed, is immutable and often contains
verbatim code/JSON that the final answer re-emits. Sampled requests normally
index only their starting prompt for prompt lookup; after the close token
commits, also index the closed reasoning span (strictly before `</think>`,
the live answer still excluded) so the answer's wide speculative steps can
copy those spans under the exact target distribution. Upstream measured TTFT
-39.2% and decode +12.5% (sampled, len 512, their host/models).

Fork mapping: the qwen4exp engine is `src/models/qwen38_flash_next/`
(engine.hpp + engine.cpp + the prompt-lookup test, +138/-1). `Model` caches
`</think>` (`ThinkEndToken`) at load; `Session::SampledLookupSourceEnd()`
scans for the close from the request start and resets on Reset/Sync/
RestorePayload; `PrepareDecode`'s sampled branch extends the index with
`tokens_.first(source_end)` once a closed block exists, instead of the
prompt-only default. Greedy keeps indexing the full history and autoregressive
requests do not draft, so neither path changes; the verifier is untouched, so
the target distribution stays exact. Adaptations: the fork's `PromptLookup`
is non-template (`PromptLookup::kNoState`), and `AppendLookup` differs from
upstream's (untouched). The upstream deepseek41flash half is N/A — the fork's
`deepseek_v4_flash` has no prompt lookup. The triage's Splice blocker
(REVIEW-20261210b:81-86) was resolved by the revert above: the port landed
on the post-Splice tree.

Tests: `CheckClosedReasoningSources` (adapted from upstream) in
`qwen38_flash_next_prompt_lookup_test`; cpu-test qwen38_flash_next 8/8; full
gpu-test build.

A/B (this host, Swift Q4_K_XL trunk + Q5_K MTP sidecar, `gufo prompt
--speculative mtp --think on -t 0.7 -n 2048`, seeds 42/43; prompt: derive
`fib_sum(n)`, then re-emit the reasoning's function code + JSON verbatim in
the answer; baseline = the `b5dcdd5c4` build, candidate = `75517e279` build,
candidate arm first then baseline after a rebuild, one session):

| seed | arm | tokens | tok/s | cycles | draft acc | lookup proposed/accepted | tok/cycle |
|---|---|---|---|---|---|---|---|
| 42 | baseline | 1914 | 68.80 | 713 | 74.4% | 24/20 | 2.684 |
| 42 | candidate | 1961 | 69.74 | 701 | 75.3% | 181/148 | 2.797 |
| 43 | baseline | 1781 | 68.01 | 637 | 73.7% | 22/18 | 2.796 |
| 43 | candidate | 1739 | 68.66 | 598 | 74.9% | 152/133 | 2.908 |

Decode +1.0-1.4% and tokens/cycle +4.0-4.2%, consistent across both seeds;
the closed-reasoning index proposes 7-8x more lookup spans (181/152 vs 24/22)
at similar acceptance (82-88%). Whole-run tok/s is diluted by the reasoning
phase (about two thirds of the tokens), where both arms index identically;
the gain sits in the answer phase. Upstream's larger percentages come from
workloads with a higher re-emit ratio. Keep.

## Re-land 2026-12-17: the Dec-16 kernel wins return (`6ae985455`, `1ba1416cc`, `08a91a061`, `3945e4808`, `265c816c0`)

The rollback above restored the pre-2026-12-16 state, but its items carried
measured wins recorded above and in
[BENCHMARKS.md](models/qwen4-35b-a3b/BENCHMARKS.md). They were re-landed as
the original commits — the cherry-picks applied cleanly to the reverted tree,
with the doc conflicts resolved to the post-surgery records:

- `6ae985455` — RouterFused (re-land of `b9fce66d8`): AR tg128 +0.46%,
  MTP tg128 +0.60%.
- `1ba1416cc` — native Q6_K routed-down experts (re-land of `6a60361a`):
  pp2048 +4.2%, MTP tg128 +7.6%, load 22 s -> 11 s.
- `08a91a061` + `3945e4808` — the F16 WMMA wide-prefill block scorer and the
  #1928 exact-selection repair (re-lands of `10e3a167`/`095ece239`):
  pp32768 +0.5%, pp131072 +2.0%, selection bit-exact.
- `265c816c0` — the causal-extent gate (re-land of `650126d1`): masked
  wide-prefill cells +41-74%.

Splice and the #1631 mixer re-encode stay out (deliberate removals; the load
fix's `DenseCopy`/`kDequantQ5_K` paths cover the mixer formats the XL
artifact needs).

Verification: each feature's test passed at its step
(`qwen38_flash_next_moe_ids_ops_test`,
`qwen38_flash_next_routed_wmma_ops_test`,
`qwen38_flash_next_select_ops_test`) and the full gpu-test build is clean.
`--validate-prefill 512` on the recorded UD-Q4_K_XL artifact reproduces the
Dec-16 values bit for bit (rmse 0.538586, cosine 0.990891, max 3.01749). On
the Swift Q4_K_XL artifact the same check reads rmse 0.696582 / cosine
0.983115 / max 4.40975 — inside the repo gate (rank 1, rmse <= 1.12, cosine
>= 0.979, max <= 5.0) but not comparable across artifacts: the Swift revision
stores the embedding as IQ4_NL and its weight layout differs. Smoke bench on
Swift Q4_K_XL after the native Q6_K re-land: load 27.6 s -> 16.15 s, tg8
59.02 -> 63.61 tok/s; pp2048 3103.77 ± 7.36 (inside the historical
3083-3116 range), pp64 611.41 ± 0.68 versus a single-rep 645.68 before (an
unrecorded cell; small-prefill tradeoff or noise). Re-checked post-re-land
with `bench -p 64 -n 8 -r 3`: 616.75 ± 5.59 (tg8 63.67 ± 0.59) — stable at
this level; the dip versus the single-rep 645.68 pre-re-land smoke is not
established (confounded baselines), so no action was taken.

## Backlog state 2026-12-17 (post-#1861, post-#1928 rejection, post-revert, post-#1814, post-re-land)

Quick wins are exhausted on this host. The session landed the UD-Q4_K_XL load
fix (IQ4_NL embeddings + Q5_K MTP sidecar — the benchmark artifact was
unloadable at HEAD) and #1861 prefill aging (short-request TTFT ~3x, aggregate
+4.6%; port entry above); #1928(a) GDN/Z overlap was rejected (entry above).
The same day's kernel rollback (`b5dcdd5c4`) and the #1814 closed-reasoning
prompt-lookup port (`75517e279`, decode +1.0-1.4% / tokens-per-cycle +4.0-4.2%
on the recorded A/B) are recorded above. The rollback's four measured-win
items were re-landed the same day (entry above); the tree now carries every
Dec-16 kernel optimization except Splice and the #1631 mixer re-encode.

The remaining open levers are all substantial, not quick ports:

- ~~#1814~~ — **ported 2026-12-17** (`75517e279`; entry above). The Splice
  keep-vs-revert question was resolved by the rollback: the port landed on
  the post-Splice tree.
- **Qwen4 generic layers** — Dec-8's "~20% of prefill, 16 layers blocked on
  Q6_K-down/IQ4_XS" (REVIEW-20261208) was measured on UD-Q4_K_M. Resolved
  2026-12-17: the native-Q6_K re-land (`1ba1416cc`) added `kQ6_K` to the
  `WmmaExperts` down whitelist (executor.cpp:3499), and counting the Swift
  Q4_K_XL GGUF per-layer types (both shards) gives **WMMA=41 / generic=0** —
  no IQ4_XS anywhere, hidden=2048, expert_ff=512 (the `expert_ff%256==0` Q6_K
  guard passes). Force-generic on Swift (`return false` at the top of
  `WmmaExperts`, `-p 2048 -n 128 -r 2`) costs pp2048 3109.52 → 2315.52 =
  **25.5%**, decode unchanged — but that is the *total* WMMA-path value across
  all 41 layers, **not** an unlockable-layer lever (Swift has none). The lever
  is **UD-Q4_K_M-specific** (its blk.0-7 are IQ4_XS gate/up, ~8 residual
  generic layers post-re-land); unlocking them needs an IQ4_XS fetch/decode
  rewrite (hard, LDS-heavy) or requantise to Q4_K/Q5_K (quality/VRAM trade-off).
  On the Swift benchmark artifact there is nothing to unlock — further prefill
  gain needs faster WMMA kernels.
- ~~#1829~~ paired HC combine — **measured 2026-12-17** (isolated with
  `git revert -n 9765b2d6`, A/B on Swift Q4_K_XL `-p 2048 -n 64 -r 2`):
  with-port pp2048 3021.51 ± 50.19 / tg64 63.76, without-port 3046.47 ± 10.19
  / 63.76. Prefill inside noise (the gamma/inject cache sharing is swamped by
  the attention/FFN matmuls), decode identical (n_tokens=1, the idle half is a
  no-op). Re-measured under MTP speculative decode (`--speculative mtp`,
  `-p 2048 -n 64 -r 2`): tg64 172.55 ± 3.76 with-port vs 172.85 ± 3.73 without
  — identical, so the pair does not help the n_tokens>1 verification path
  either. **Port kept** — neutral across plain and MTP, no regression signal
  to justify removing it.
- #1894 (memory-pressure only), #1872 (non-English quality, 22 files), #1855
  (25-file feature build) — low value or not ports.
