# Port candidates ledger (November 2026)

Continuation document for porting work on Qwen3.8-Flash-Next (`gfx1151`,
UD-Q4_K_XL). Every item below was checked against this tree; "status" says
whether the upstream change is already here, absent, or does not apply.
Item numbers are stable: continue a port by naming its item.

Reviewed from fork base `67c31ca0`; upstream `gufo-org/gufo` at
`cead7b61..main` (84 commits since 2026-11-24) plus libosmos/basalt/strata
activity recorded in `docs/REVIEW-SOURCES.md`. The open port ledger in
`docs/LINUX-PERF-PORT.md` (heading `## Open port ledger (2026-11-27)`) still
holds for the items it lists; this file is the newer, narrower list.

Second sweep, 2026-11-30, from fork base `aea665bc`: upstream PR #1459
(`524c5bd0`, single-user Flash-Next decode) plus the rest of `cead7b61..main`
through Nov 30. Those items continue the numbering as **P10-P19**.

Third sweep, 2026-12-03, from fork base `7bd9134f`: upstream
`f816a9bf..a23fa635` (24 commits). Two fixes were ported as **P22** and
**P23**; the rest of the window is recorded in the 2026-12-03 sweep section.

## How to fetch upstream diffs in this repo

The review clones under `%LOCALAPPDATA%\Temp\opencode` (`gufo-linux`,
`gufo-upstream`, `strata2`, `basalt`, `hotrod`) are **not usable as git
repositories** — `git -C <dir>` silently escalates to a stray repo at
`%USERPROFILE%`. Read upstream diffs from the GitHub API instead:

- `gh api repos/gufo-org/gufo/commits/<sha>` (authenticated, 5000/hr)
- `https://api.github.com/repos/<owner>/<repo>/commits/<sha>` (`files[].patch`)

Put multi-step PowerShell in a file and run it; long one-liners here get
backgrounded and `gh api --jq` expressions with embedded double quotes get
mangled by the shell.

## Port this

### P1 — Decode weight prefetch into MALL (upstream `f0733481`, PR #1433)

Status: **ported** (commit `6469fa44` host + `6a0b4dbb` kernels). Measured on
this host (MTP bench, 2 rounds × 2 reps): tg128 60.65/61.41 → 61.56/61.52
(+0.7 %), tg128@d16K 101.45 → 101.82 (+0.4 %), pp flat — smaller than
upstream's +2.3 % but consistent across rounds. P2b also landed (neutral,
kept as simplification).

Pre-change state here (reference): our executor had only PLE prefetch
(`PrefetchPle`, `FinishPrefetch`) and register-level `kPrefetch`; nothing warmed
the last-level cache with the weights a later kernel reads.

Upstream adds a read-only side stream that reads the head of the next weights
the pass will need:

- `PrefetchRanges {const void* data[4]; size_t bytes[4]; int count}` and
  `PrefetchRangesKernelLaunch(ranges, blocks, stream)` — a 256-thread kernel,
  `blocks` grid, strided `uint4` loads whose values are XOR-folded into a
  never-written sink (`kernels.hip.cpp`, `kernels.hpp`).
- `Executor::Prefetch(n_tokens, a, a_bytes, b, b_bytes)`: returns early unless
  `decode_prefetch_ && !prefill_phase && n_tokens <= kVecBatch`; records
  `prefetch_fork_` on `stream_`, waits on it in `prefetch_stream_`, launches.
  `Executor::JoinPrefetch()` orders `stream_` after `prefetch_done_`.
- Call sites: after the recurrence / attention, before the output projection
  (`Prefetch(n_tokens, &l.hc_ffn.down, kPrefetchMixerBytes, &l.attn_out,
  kPrefetchOutputBytes)`), and after the MoE epilogue for the next layer's
  attention mixer.
- `Executor::Run` wraps the pass body so every pass and capture ends joined.
- `WeightBytes(w)` = `rows*cols*experts` scaled by type (Q8_0 `n/32*34`,
  F16/BF16 ×2, F32 ×4, else 0).
- Constants as shipped: `kPrefetchOutputBytes = 12 MiB`,
  `kPrefetchMixerBytes = 4 MiB`, `kPrefetchBlocks = 16` (`f0733481` shipped 40;
  `286ddd48` lowered it to 16 — see P2b).
- Gate: `decode_prefetch_ = decode_overlap_` at the end of `Create`, because
  both add cross-stream dependencies of the same kind.

Our anchors: `executor.cpp:112` (`kVecBatch = 8`), `executor.cpp:822-903`
(`CalibrateDecodeOverlap`, sets `decode_overlap_`), `executor.cpp:2432`
(`LinearAttention(…, bool projections_ready, bool project_output)`),
`executor.cpp:2643` (`Attention(…, bool sparse, …, bool project_output, …)`),
`executor.cpp:3224` (`MtpHead`), `executor.cpp:3288` (`Run`),
`executor.cpp:3872` (per-layer `Moe(l, s_.mixed, s_.block_out, rows, …)` in
`ForwardBody`), `executor.hpp:646` (`decode_overlap_`).

Upstream measurement (ROCm 10.1, UD-Q4_K_XL, AR, `-p 2048 -n 64 -d 0,16384`):
tg128 30.5 → 31.2 tok/s. Exact: a prefetch only warms cache.

### P2b — Skip the prefetch during sparse attention (upstream `286ddd48`, PR #1453)

Status: **ported (2026-11-29), measured neutral, kept as a simplification**
(commit `f1c35d31`). Gate the attention prefetch with
`project_output && !sparse`: a sparse pass writes no attention output, so
prefetching its weights was wasted reads. A/B on this host: r1 +0.1-0.2 %,
r2 −0.1 % — flat. Upstream's `kPrefetchBlocks` 40 → 16 and the 12/16/24/40
re-sweep were **skipped**: the whole prefetch effect measures ~noise here
(P1 total was +0.7 %), so a 4-variant sweep buys nothing measurable; revisit
only if a profile shows the prefetch stream queuing behind sparse passes
(upstream measured `tg64 @ d16384` 29.32 → 29.67 for gate+16, and warned 12
blocks regressed `tg64 @ d0` −3.3 %).

### P3 — `kListRows` 2 → 40 in `launch_moe_grouped` (part of `f0733481`)

Status: **rejected on this host (2026-11-29, do not retry)**. Clean 2-round A/B
(MTP bench): tg128 identical, tg128@d16K +0.4 % (noise), pp flat. Reverted.
`src/models/qwen38_flash_next/kernels/rocm/mmq/mmvq.hip.cpp:623`
(`constexpr int kListRows = 2;`, grid y = `split ? min(kListRows, anchors) :
anchors`). Upstream: block rows now walk each launch's anchor list, forty
instead of two (with two, ~20 anchors each): **8-row verification gate/up
468 → 443 µs**. Exact arithmetic, so greedy output must stay bit-identical.
One-line change; measure at verify widths 2/4/8 and at decode.

### P4 — Batched GDN rollback (second half of `f0733481`)

Status: **ported** (same commits as P1). Landed together with P1; the partial
wide-segment path (`rows != nullptr`, ~9 ms inline per rollback here) now
restores through the batched kernel. Not separately measured — bundled with
P1's +0.7 % tg128.

Pre-change state here (reference): `Executor::Rollback`
(`kernels/rocm/executor.cpp:4002`) looped layer by layer:
`RestoreGdnState(l.state, state_rows, local, …)` (`:4071`) plus a
`CopyFloats` of the convolution history per layer.

Upstream merges them into one launch: `GdnRestoreLayers {state[kMax=40],
rows[kMax], conv[kMax], conv_src[kMax], count}`, grid `(items/256, layers)`,
`RestoreGdnState4` doing four floats per thread (16-byte loads/stores), the
conv history copy riding along; falls back to the per-layer loop when an
address is not 16-byte aligned, `conv_elems % 4 != 0`, or there are more than
40 layers. Batched only when `start == nullptr`.

**Expect a small win, not a large one:** our fork already replays the rollback
as one captured graph per kept length (`Tune().recorded_rollback`, see the
comment at `executor.cpp:4090`), so the CPU launch cost upstream removes is
already gone; only per-kernel dispatch inside the graph remains. Measure
before keeping; drop it if flat.

### P5 — Non-finite router logits fail fast (upstream `b96df972`, PR #1399)

Status: **ported** (commit `6469fa44`). Error-message-only change; no bench.

Status: **absent here**; our `Executor::RouteHints` is at
`kernels/rocm/executor.cpp:1703` and `counts_host_` at `:1729`/`:676`.
Port: add `mutable std::uint32_t counts_tokens_{0}` to `Executor`, set it
where `ExpertCounts(s_.ids, s_.expert_counts, n_tokens, …)` runs in `Moe`, and
in `RouteHints` sum `counts_host_[e]` into `routed`; when
`counts_tokens_ == n_tokens && routed != n_tokens * num_experts_used`, fail
with "router selected no expert for N of M token slots: non-finite router
logits". Also append `" (MTP layer)"` / `" (layer N)"` to the error in
`MoeExperts` when `RouteHints` fails. Value: a NaN router vector currently
drops tokens silently or fails as an opaque GEMM error.

### P6 — Batch-width-invariant draft-head rounding (upstream `b8c1f090`, PR #1397)

Status: **closed by measurement here (2026-11-30); the port is not needed**. Our
tree has no `mul_mat_vec_q4k_dense` (our
draft head runs as one routed expert, `executor.cpp:1598`), but the fragile
pattern is ours too: `kernels/rocm/mmq/mmvq.hip.cpp:505-506`
`sum[t][0] += w0.Dot(x, kqs); sum[t][1] += w1.Dot(x, kqs);` inside the Q4_K
`split` path, with `Q4MoeFragment` at `mmq/vecdotq.hpp:1288` and its `Dot` at
`:1305` — the pre-fix shape.

Upstream split `Dot` into `Load(x, iqs, u, d8)` + `Dot` + a new `Accumulate`
that writes the fast-math contraction out explicitly
(`sum + d*sumf_d`, then `- dmin*sumf_m`, as two `__builtin_fmaf`s), because
`sum += Dot` contracts differently depending on surrounding code — so one row's
logits changed with batch width and a seeded sampled draft depended on how many
sessions decoded at the time.

The width-invariance test this item asked for already exists, byte-exact and in
the right place: `CheckVectorGrouping` in
`tests/models/qwen38_flash_next/routed_wmma_ops_test.cpp` projects every token by
itself (`qfn_mmq_moe_vec(..., tokens = 1, ...)`) and again at widths
2,3,4,7,8,9,16,31,32,33,64, then `memcmp`s the whole output. Its ids make each
expert shared by two tokens, which is exactly what routes work into the `split`
path's `Q4MoeFragment::Dot`. Measured on this host: that test ran on the current
tree (the `gpu-test` build, assertions on) with P10 and P11 in it and exited 0 —
every vector and routed case within its stated tolerance, so the batch width of a
decode pass does not move our draft-head logits and nothing lands for P6. The
fix stays on the shelf in case a future change to `mmvq.hip.cpp:505-506` or
`vecdotq.hpp:1305` breaks the invariant: add `Load`/`Accumulate` to our
`Q4MoeFragment` and switch both `+=` sites (the `split && !single_request`
branch and the `else` branch below `:505`) to `Accumulate`, spelling the product
and the FMA as two `__builtin_fmaf`s.

### P7 — Qwen3 (non-3.5) pre-tokenizer split (upstream `a6a3d1be`, PR #1442)

Status: **N/A as shipped, derived item open**. Upstream's patch edits a
`tokenizer.json` loader (`CreateFromTokenizerJson`,
`UnsupportedTokenizerJsonPipeline`) that **our fork does not have** — we load
from GGUF metadata only (`CreateFromGguf`, `src/models/qwen/tokenizer.cpp:330`).

What does apply: our split is selected solely by
`tokenizer.ggml.pre == "qwen35"` (`tokenizer.cpp:377-380`), so a Qwen3 GGUF
(words are `\p{L}+`, no marks in words) falls to `PreTokenizer::kNone` and
encodes combining-mark text wrong. Derived port:

- `Qwen35PieceEnd(text, offset, bool marks_in_words = true)`
  (`src/models/qwen/tokenizer.cpp:232`) — pick `IsUnicodeLetter` vs
  `IsUnicodeLetterOrMark` through one local `word` lambda at each of the five
  branch sites, as upstream does.
- `enum PreTokenizer { kNone, kQwen35, kQwen3 }` (`tokenizer.hpp:144`); select
  `kQwen3` when `tokenizer.ggml.pre` is the Qwen3 marker; call site
  `tokenizer.cpp:628` becomes `== kNone`, and `:651` passes
  `pre_tokenizer_ == PreTokenizer::kQwen35` as `marks_in_words`.
- Port their goldens fixture
  (`tests/fixtures/tokenization/qwen3_split_goldens.json`, 25 cases, ids from
  HF tokenizers 0.23.3) plus the `TestQwen3SplitGoldens`-style test, gated on an
  env var pointing at a real 11 MB `tokenizer.json` (skip is not a pass).
  Needs a Qwen3 GGUF on this box to be worth landing — check first.

### P8 — Kept-row LM head gather (libosmos `4987034c`) → open item 3

Status: **open** (this is `docs/LINUX-PERF-PORT.md` open item 3, two-stage
target head; our `ScreenHead` at `executor.cpp:1082` covers the draft head and
`DistributionFromTop` (`engine.cpp:1167`) only trims the host row).
The libosmos pattern to imitate, from `src/q4x/hip_q4x_step.c::head`:
collect the runs' kept row spans, merge adjacent ones, and if they are scattered
gather them into scratch (`b->x`), run the head GEMM once over `total` rows,
scatter back (`b->ga` → `logits + (row0 + t)*V`) — so the head weights are read
once instead of once per span. Only worth it where a batched pass carries rows
that need no logits. Read `96fe5096`, `84f561ea`, `b5fc1b36` in the same repo
only if a profile shows those stages hot (our `tools/prof/prof.py` still prices
no head stage — open item 4).

### P9 — Short follow-up turns (upstream `45486593`, PR #1458) — design reference

Status: **open, no code to copy verbatim** (their model is `inkling2`). Two
ideas worth trying against our prefill: a `dead`-wave skip inside the GEMM
product loop (a wave whose token tiles all lie past the item's end keeps
loading and dequantising weights but skips the products, as a second
straight-line body — their check-inside-the-loop variant was 7-8 % slower, the
separate body 1-2 % faster), and a `--tails N,...` bench mode that times
follow-up turns of N tokens at each depth, with a logits hash. Relates to open
item 2 (prompt reuse), which is still the real gap for agent workloads.

## Sweep 2026-11-30: upstream PR #1459 (`524c5bd0`) — single-user decode

Same model, same quant (`UD-Q4_K_XL`), same host class: upstream's fourteen
retained changes moved their autoregressive decode 30.45 → ~31.9 tok/s and MTP
69.70 → 73.4 (`bench -p 128 -n 256 -r 1`) with greedy token hashes identical.

**Toolchain first.** Upstream moved the Windows build to TheRock **10.1.0**
(`c14cef2d`, #1410) and every number in this section is ROCm 10.1 Linux; this
tree builds TheRock 10.0 / clang 23. Either bump here first — a codegen change,
so every exact-sum kernel needs its re-gate and P6's contraction hazard gets a
new compiler to re-test against — or expect each delta below to arrive smaller.
Decide before porting, not after.

Per-file diffs of `524c5bd0` re-fetch with
`%LOCALAPPDATA%\Temp\opencode\pr1459-files.ps1` (one patch per upstream file
under `%LOCALAPPDATA%\Temp\opencode\pr1459\`).

### P10 — Lone-request greedy MTP gate 0.75 (part of `524c5bd0`)

Status: **closed — rejected on measurement here (2026-11-30), the port is out.**
Best ratio in the PR: **+3.1 % MTP, d4096 +2.4 %, concurrent unchanged**. A request
decoding alone (no planned batch, `occupancy <= 1`) gates greedy drafts at 0.75
instead of 0.85; a batched or shared pass keeps 0.85. Output cannot change: the
target model still verifies every token, so only chain length moves (their greedy
hashes stayed byte-identical).

Ported as `kMtpAloneGateProbability = 0.75F` (`mtp_policy.hpp:21-24`), a `gate`
field on `Session::PendingDecode` (`engine.cpp:1261-1262`), `GateStops` comparing
`pending.gate` (`engine.cpp:1314`), and the choice in `PrepareDecode` right after
`pending->gated = true` (`engine.cpp:1521-1523`); the sampled path
(`mtp_survival`, `kMtpSampledGateProbability` 0.95) untouched. Measured on this
host, `bench -p 128 -n 256 -r 1 --speculative mtp`, three interleaved rounds with
the candidate first (the order that favours it — the same order flatters P11 by
nothing, see below): **62.75 / 62.81 / 62.86 t/s against the baseline binary's
63.03 / 63.00 / 62.99, −0.32 %**, every round separated by more than the spread
within a side. The gate is not a free prune here: our draft head already runs
behind the screened proxy (`a61250d0`), so pruned drafts were drafts that would
have been accepted. A lower gate trades accepted tokens for fewer wasted
verifications, and on this model that trade does not pay at 0.75. No variant was
tried — it is a tuning knob, not a port, and the headline shape is already
negative. Re-open only if the draft head's cost per proposal grows enough to
change that trade, and then sweep 0.80/0.85/0.90 rather than jumping to 0.75.

### P11 — Non-temporal stores of GDN state, rollback snapshot, restored state

Status: **closed — rejected on measurement here (2026-11-30), the port is out.**
Upstream wrote the three GDN write-back sites with `__builtin_nontemporal_store`
(state store and restored state 94.3/63.5 → 87.7/61.8 µs, AR 30.97 → 31.10). We
applied it at our three equivalents — the per-token snapshot row and the state
store in `GdnKernel` (`kernels/rocm/kernels.hip.cpp:1866-1868`, `:1885-1888`) and
`RestoreGdnState4` (`:1915-1918`) — and it lost 1.7 % of AR on this part.

Quality was never the question: `qwen38_flash_next_gdn_ops_test` exited 0 on the
patched tree (conv versus CPU worst relative error 9.6e-06 at n=1 to 1.9e-05 at
n=99, row-split state 8.3e-06 to 1.7e-05, "GDN prefill splits of 99 rows:
exact"), and greedy output stayed byte-identical — `bench` printed the same
`output_sha256` (`e865c6e9…` AR, `4b18d78f…` MTP) from the patched and the
baseline exe over three rounds. Stores only, so that had to be true.

Throughput, `bench -p 128 -n 256 -r 1 -v`, tg256, patched and baseline
interleaved in both orders (patched-first and baseline-first, three rounds each,
so process order cannot explain it): baseline 38.34/38.37/38.37 and
38.27/38.39/38.39, patched 37.67/37.72/37.74 and 37.50/37.77/37.75 — **−1.6 to
−1.7 % AR**, and MTP −1.3 % (baseline 62.97-63.05, patched 62.15-62.20).

The obvious mechanism was instruction count: a lane owns `slice = 32` floats
(`kGdnDim` 128, `kGdnLanes` 4), and the plain unrolled `S[i] = row[i]` vectorises
to 4-wide stores while `__builtin_nontemporal_store(row[i], S + i)` on a scalar
`float` emits one dword store per element. Vectorising it — `StoreGdnRow()`
writing `float __attribute__((ext_vector_type(4)))` in 16-byte NT stores, the
same shape upstream uses in `RestoreGdnState4` — changed nothing: 37.67/37.72/
37.74. So the loss is the non-temporal hint itself, not its codegen, and it is
consistent with the traffic: each layer's 3.1 MB state row is written and then
read back by the next token's pass, so writing it through instead of leaving it
in cache costs more than it saves. Their −6.6 µs does not transfer to gfx1151.
Ported again only if a host's store-buffer pressure is high enough that the
state stream visibly evicts something else — measure the AR A/B first, in both
orders.

### P12 — `NgramTable::KeepWarm` (part of `524c5bd0`)

Status: **closed — no win available on this drive; the port was applied and
taken back out.** Upstream added one thread per direct-IO table that reads one
aligned page every 10 ms while decode-sized gathers keep arriving and stops
250 ms after the last: an idle NVMe leaves its active power state — on their WD
SN7100 a 4 KiB direct read cost 0.15 ms within 24 ms of the previous read,
0.95 ms from 33 ms on. Net 32.77 → 32.35 ms per step (≈0.4 ms/token).

The cliff that feeds that gain is not this host's drive. Timing single 4 KiB
reads of distinct pages of a model shard against the idle gap since the previous
read (synchronous `FileStream` with `WriteThrough`, 40 reads per spacing, two
passes that agreed): 5 ms → 0.054 ms, 10 ms → 0.062, 25 ms → 0.124, 40 ms →
0.131, 80 ms → 0.167, 150 ms → 0.154-0.178; a page read over and over costs
0.007 ms, so the numbers above are drive reads, not cache. That is a ~3× ramp to
a 0.17 ms floor, saturated by ~40 ms, not a 6× jump to 0.95 ms. Our decode step
is ≈16 ms — shorter than the saturation point — so each gather read pays ≈0.1 ms
where a warmed read would cost ≈0.05 ms: a ticker recovers ≈0.05 ms out of
16 ms, ≈0.3 %, below what our bench can resolve. A paired gather test (eight
rounds of eight-burst eight-page reads, warmer off then on, interleaved so drift
cancels, every page cold) saw burst medians swing 1.0-14 ms on identical work
and the sign of the delta flip between runs: no measurable effect either way.

Two structural reasons not to want it even at that size: the gather is
asynchronous (`StartRead` → `ngram_counters_`), so its service time is largely
hidden behind the rest of the step; and a ticker is a competing request on the
device at the moment the gather wants the device. This is a different question
from `docs/models/qwen3.8-flash-next/TTFT-WARM-PATH.md` pass 3 (turn-1's cold
gather, a page-fault service limit insensitive to reader count): same table,
steady decode instead of the first pass.

Probes: the method above is the whole probe (single-read gap sweep, then paired
cold-page gathers with a ticker thread); both touch only model-shard pages and no
engine, so they are cheap to redo on any host. Re-open only if a host measures a
real idle cliff — a single 4 KiB read ≥0.5 ms after ≥30 ms idle. The port shape
if it ever comes back: `warm_` condvar + `warm_armed_`/`warm_until_` + a
`warmer_` thread + `KeepWarm()` reading one page aligned from `base_offset_ &
~(kPage - 1)`, armed at `StartRead` when `rows.size() < kBatchJobs`, skipping a
tick while `active_ && pending_ != 0`, notified and joined in `~NgramTable`
(anchors `ngram.cpp:24-38`, `Worker()` at `:284`, members `ngram.hpp:134-155`).

### P13 — Chained recurrent state `GdnChainWords` (part of `524c5bd0`)

Status: **in the tree (2026-11-30), measured +2.8 % AR here, output bit-identical.**
Upstream keeps a 24-slot ring of update rows instead of storing 112 MB of
recurrent state per pass, flushes past 16 rows, and routes every other state
reader through `ApplyGdnChains`: AR +1.4 % (→31.76-31.98), MTP +1.6 %
(→72.96-73.45), d4096 MTP +1.9 %; their fused GDN launch costs 23.4 µs empty
plus 0.8 µs per chained row.

Priced before implementing, here: removing **only** the final `S[i] = row[i]`
state store in `GdnKernel` (inexact — the state never advances, so the output
diverges — but it prices the traffic) gave +3.1 % AR (39.44/39.54/39.54 against
38.36/38.31/38.25), where upstream's same bound was +2.2 %: the store costs more
on this part, so the port was worth its risk.

Our shape is simpler than theirs, and that is what made it small. The state
buffer itself is the chain base — it is never overwritten until a flush — so the
ring needs no state row at all, only the per-token update tuple the rollback
snapshot already carried: keys `[kh*d + k]`, decay, beta, error, i.e.
`k_heads*d + 2*v_heads + v_heads*d` = 8,288 floats (33 KB); `kGdnChainSlots` = 16
slots ≈ 530 KB per layer ≈ 19 MB per session across the 36 linear layers. Replay
is therefore not new arithmetic: it is `RestoreGdnStateKernel`'s
`GdnLastUpdate`/two-rounding-FMA form, moved into `GdnApplyChainRows` and shared
by `GdnKernel` and a new `GdnChainReplay`.

The chain words ride the existing `Session::Control` block (`gdn_chain_rows`,
`gdn_chain_flush`), uploaded by the `CopyPinned` that already runs before every
pass, so a captured graph replays at any position. `gdn_chain_flush` is
three-valued: `0` chain and append, `1` append, replay and store this pass, `2`
no chain at all (ignore the ring, store immediately) — so `LinearAttention` can
always hand the kernel the ring and the words pointer. `Forward` decides: a pass
with `n == 1`, not speculative, not `MatrixRows(n)` chains, otherwise it
materializes first. `Run` executes exactly one pass per `Forward` in every branch
(reuse, capture + `hipGraphLaunch`, eager), so the host counter stays right
inside captured graphs.

Every other reader of the state materializes first: the non-decode `Forward`
branch (`MaterializeGdn` replays the rows into each layer's state and zeroes the
count), the batch item loop in `batch.cpp` (which covers both `GatedDeltaNetBatch`
and its single-item fallback), and both `WalkSnapshot` capture paths; the restore
walk zeroes the count because it rewrites the state the chain sat on.

What gates it here: `qwen38_flash_next_gdn_ops_test` grew `CheckChainedPasses` —
40 single-token passes run unchained, then chained with 16 and with 32 slots
(flushing when the ring would wrap), asserting state, conv state and every
pass's output are **bit-identical**, which also shows the answer does not depend
on the ring size (a rollback can be a shorter chain). And greedy `output_sha256`
is unchanged against a pre-change build: AR
`e865c6e9e4c630b8b82faf544be3bb969655ad13693d388a8af4a480804fb636`, MTP
`4b18d78fbefa73cc9a6bcd502e802903c25c7434f174069e842024c531e4dda0`. A
teacher-forced `--logit-eval` dump was not obtained: twice the run passed its
30-minute window during first-load page-in of the 103 GiB model, so the greedy
identity plus the chained-vs-unchained case are the evidence, not a distribution
dump.

Measured on `bench -p 128 -n 256 -r 1 -v`, three rounds per side, both orders
(`%LOCALAPPDATA%\Temp\opencode\p10p11-ab\bench-p13ar.txt`, `bench-p13ar2.txt`,
`bench-p13mtp.txt`):

| order | AR chained | AR baseline | delta |
|---|---|---|---|
| chained first, r1 (cold) | 38.22 | 38.27 | 0.0 % |
| chained first, r2/r3 | 39.30 / 39.30 | 38.10 / 38.36 | +3.1 / +2.4 % |
| baseline first, r1 | 39.07 | 38.37 | +1.8 % |
| baseline first, r2/r3 | 39.33 / 39.30 | 38.10 / 38.37 | +3.2 / +2.4 % |

MTP is neutral within noise (63.20/63.17 chained against 63.04/63.07 baseline,
+0.2 %): a speculative pass verifies `n` tokens and materializes, so only the
decode pass between steps chains.

Re-measured at depth `-d 32768` with the same harness
(`%LOCALAPPDATA%\Temp\opencode\depth-ab\bench-p13d32k-ar.txt` and
`bench-p13d32k-mtp.txt`, two rounds, chained first): AR 34.75/34.80 chained
against 34.12/34.07 baseline, **+1.9/+2.1 %** — the gain survives where
attention dominates the per-token cost, diluted from +2.8 % as expected. MTP
100.76/101.38 against 101.19/101.66, i.e. −0.4/+0.2 % across rounds: no
regression but no gain, matching upstream's result that wide verifications keep
their snapshots. d4096 is still unmeasured; nothing here suggests it differs in
kind from either endpoint. **P14 is not subsumed by this port**: our rollback still rebuilds
state from the snapshot rows (as one captured graph per kept length), because the
chain covers plain decode passes only.

### P14 — Deferred rollback `GdnPending` (part of `524c5bd0`)

Status: **open, test redundancy first**. `Rollback` leaves only the kept-row
count in a control block; the next fused GDN launch rebuilds state and conv
history from the rollback rows, with a per-session device address table and
`Executor::MaterializeGdn` applying it first for prefill/batch/snapshot
(+0.85 % MTP, d4096 +0.9 %). Same caveat as P4: this fork already replays
rollback as one captured graph per kept length (`Tune().recorded_rollback`), so
part of the upstream saving may already be ours. Price the rollback first.

### P15 — Fused decode launches (part of `524c5bd0`)

Status: **open, expect shrinkage**. `GdnDecodeFusedKernel` (conv + q/k norms +
recurrence + epilogue for 1-8 rows in one grid, −108 launches/token, +0.6 %),
`RouterFusedKernel` with alpha/beta folded inside it (802 → 718 launches/token,
AR +0.2 %, MTP +0.3 %), `IndexerDecodeFusedKernel` (six launches → one past 2048
tokens, +0.3 %). Upstream was launch-bound; our decode replays recorded graphs,
which already removes most host launch cost (see P4's outcome). Port only what
survives a measurement here.

### P16 — Read-ahead dense GEMV and one-row HC down tiles (part of `524c5bd0`)

Status: **closed, nothing to port**. Their half that is gone: `mul_mat_vec_q8_ahead`, a
one-row dense GEMV reading 5 iterations ahead at K2560 / 4 at K6144 (head 2.98 →
2.90 ms, AR +0.3 %), exists here as `mul_mat_vec_q8_ahead<20>`
(`src/models/qwen38_flash_next/kernels/rocm/mmq/mmvq.hip.cpp:96`, dispatched at
`:656`) — a deeper read-ahead than upstream asked for, so that half needs no
port. The remainder, a one-row `HcMix` down tile with four iterations in flight
(their AR +0.4 %), is **measured and closed here; nothing to port**. Ours is
already the deeper version (`qfn_q8_hc_down_kernel`,
`kernels/rocm/mmq/qfn_mmq.hip.cpp:631-736`): prefetch 8 iterations at two
tokens, 5 at four, 4 at eight, all behind `Tuning::fused_hc_down` (on by
default on Windows, `src/core/platform/tuning.hpp:84`), which also fuses the
mixer's SiluScale into the write. Only one token is held at 2, deliberately:
raising it to their 4 changed greedy `output_sha256` (`e865c6e9…` →
`7101b733…`, two rounds each,
`%LOCALAPPDATA%\Temp\opencode\depth-ab\bench-p16d0-ar.txt`) and was a wash on
speed (38.86/39.29 against 39.00/39.36, inside the 1.1 % the same binary moves
when re-run against itself) — fast math still contracts the one-token chain once
the unroll deepens, exactly the hazard the upstream note describes. That is P6's class of bug: P6's width-invariance check is
`routed_wmma_ops_test`'s `CheckVectorGrouping`, which already runs in this tree.

### P17 — MoE epilogue as the next layer's mixer phase (part of `524c5bd0`)

Status: **open**. Their MoE epilogue becomes the first phase of the next layer's
fused mixer (`HcFusedMix::moe_out`, AR +0.5 %); the GDN recurrence publishes raw
rows before its state stores so the epilogue runs while state drains (+0.2 %);
idle fused-mixer blocks prefetch the first 1 MiB of the next projection (AR
31.20 → 31.39). Sequencing work in `executor.cpp` — do it after P13/P15 settle,
or not at all.

### P18 — Two-bit sketch draft head (part of `524c5bd0`)

Status: **open, do not stack on our proxy head**. `SketchQ4K` +
`mul_mat_vec_sketch2` + `mul_mat_vec_q4k_rescore` — 71.2 MB, four levels per
weight plus an 8-bit log scale per 32, rescoring only rows within 10 of the max
sketch logit, sampled drafts keeping the dense head (602 → 361 µs, MTP +1.3 %).
Our tree already screens the draft head (`--mtp-head-proxy`, screened-logit seal
and canonical proxy requant, `a61250d0`), so their +1.3 % is measured against
*no* sketch at all. A/B theirs against ours and keep one.

A second, independent implementation landed six hours later on their other
model (`f79f98a0`, #1500, inkling2 DSpark), which is why this item stays open
rather than being written off as one engine's quirk: a 42.7 MB sketch replaces a
160 MB dense head read per drafter step, four levels per 32-weight group with an
8-bit log step taken under the row's largest value, and every row within 10 of
the largest sketched logit is handed the dense head's logit bit for bit
(`RescoreArgmax` repeats the GEMV's FMA chains and the argmax sum). Measured
there: the dense argmax sat at most 4.9 below the sketch's largest (mean sketch
error 1.2 logits), about 200 rows were rescored per step, and proposals and
acceptance were identical to the dense head. Sampled proposals keep the dense
head, as here. Their check is a model-free GPU test
(`inkling2_dspark_head_test`: every rescored row equals the dense logit bit for
bit, the others keep their sketched logits, an infinite margin reproduces the
dense token and confidence) — a good template if this item is ever taken here,
where the head GEMV reads every row of a ≈248k-row matrix per token
(`docs/LINUX-PERF-PORT.md` open item 3).

### P19 — Split snapshot copies at KV mapping boundaries (upstream `9c585ace`, #1368)

Status: **open, small**. Their qwen `arena.cpp` (+70/−20) splits a snapshot copy
at KV mapping boundaries instead of copying the whole span. Price it against our
SDMA path (`LaunchDeviceCopy27`) with the ttft-probe harness. Relates to
`docs/LINUX-PERF-PORT.md` open item 2 (prompt reuse) — still the real gap for
agent work.

### Measured rejections inside #1459 — do not try these

Upstream tried and reverted all of these on the same model and host class:
fused-GDN reschedules (five variants); the attention chain in fewer launches
(weight prefetch already fills the gaps — only +0.3 % without it); shared expert
serial (32.0 → 31.51); routed-down prefetch on the prefetch stream;
block-barrier expert gate/up + quant + down fusion (158 vs 153 µs); four rows
per wave in the gated Q4_K expert kernel; dependent launches on two streams with
in-kernel counters; mixer down tiles reading 40/24/10/8/5/4 ahead; the 2-8 row
read-ahead Q8 GEMV `mul_mat_vec_q8_rows_ahead` (not exact); router projection
and top-k as mixer phases; `quantize_q8_1_by_expert` as down-launch blocks; raw
AQL packets without acquire (≤0.3 µs); a draft-vocab prefix of 65536 or 49152
(lost acceptance); entropy coding of Q8 weights (≤8 %); length-controller cost
rescaling; native AIO for the decode gather; pricing lone greedy MTP with the
small-head curve.

Their measured ceilings for planning: a routed expert read runs 222-224 GB/s on
random 0.92 MB blocks; a token reads ≈6.55 GB (27.2 ms at 241 GB/s) plus 112 MB
of recurrent state per pass; a GDN fused launch is 23.4 µs empty plus 0.8 µs per
chained row; at 121 VGPRs only 98-120 of 156 blocks are resident.

Rejected here as well, not only upstream: non-temporal GDN state stores (P11)
cost -1.6 % AR on this host in both run orders. A layer's state row is written by
one token's pass and read back by the next, so write-through loses to staying in
cache. Do not retry the hint, scalar or 16-byte vectorised. Superseded from the
same session: the lone-request 0.75 MTP gate (P10) is -0.32 % MTP here — our
draft head is already cheap, so the drafts that gate prunes are drafts that would
have been accepted.

## Sweep 2026-11-30b: upstream after #1459 (`524c5bd0..db13f9a7`)

19 commits, Nov 29 15:11 → Nov 30 14:17. One touches a technique this fork
shares: `f79f98a0` #1500 (inkling2 DSpark drafter), recorded under P18 as a
second confirmation of the sketch head. Its two other techniques were checked
rather than assumed, and both are already our shape:

- *Per-KV-head drafter attention* (their kept kernel: one block per KV head and
  split, each 32-key tile of K and V loaded to LDS once for the group's 24 query
  rows; 356 µs at a 16,384-token context and 657 µs at 32,000, against 747 and
  1,415 when every query head read its KV head). Ours already groups the query
  heads of one KV head per block: `AttentionKernel<kGroup>`
  (`kernels/rocm/kernels.hip.cpp:3206`) derives `kvh = h0 / (heads / kv_heads)`
  (`:3227`) and dispatches `<2>` for one or two rows, `<4>` for wider
  verification batches (`:8429-8444`: "Query heads sharing a KV head share each
  block's K/V loads"). What was recorded here as **P20 — attention width** is now
  measured and **closed; nothing to port**. *Split count:* `kAttnSplits = 16`
  (`kernels/rocm/executor.cpp:171-172`) already sits on the plateau — one row
  against a 32,768-token cache, 40 launches per point, timed by
  `CheckSplitSweep` in `tests/models/qwen38_flash_next/attention_ops_test.cpp`:
  splits 4 → 848.8 µs, 8 → 519.6, 16 → 515.9, 32 → 519.2, 64 → 508.6. Their
  32 → 64/128 step (+13 %/+36 %) paid on a kernel that did not yet share one KV
  head's keys across all of its query heads; ours does, so 8 splits already
  saturate and 16 is within 1.4 % of the best point, i.e. noise. *Group width:*
  the model is 24 query heads over 2 KV heads (`config.cpp:251-252`), so the
  legal groups are 2, 3, 4, 6 and 12 — the "8 variant" this item originally
  asked for cannot exist (12 % 8 ≠ 0) — and each thread keeps
  `qv[kGroup][8]`, `acc[kGroup][8]`, `m/l[kGroup]` in registers
  (`kernels.hip.cpp:3304-3313`), so 12 triples that pressure against 4 while
  halving the blocks per row to 2. Two for decode and four for verification
  batches stay as they are.
  Their other variants from the same batch were flat, so nobody re-tries them
  here: per-query-head with
  keys across lanes 725-849 µs against 718; one KV head plus its three query
  heads reading through L0 instead of LDS 887-1,095 against 812; drafter Q8_0
  rows repacked at load into 16-row tiles of aligned 32-byte quants with the
  scales apart — equal (gate/up 204 against 206 GB/s, qkv 163 against 194);
  value sums in F16 WMMA 375 against 354-364 at 16K; and target decode attention
  issuing the next tile's K after the score WMMA and its V after the value sums —
  slower everywhere (20.20/23.09/25.51 → 20.79/24.14/26.60 ms per token).
- *Producer-side Q8 quantization* (the kernels producing a Q8_0 product's input
  also quantize it in the product's scratch layout, so the product launches
  alone). Ours already: the projection epilogue writes the exact Q8_1 rows that a
  decode-sized projection consumes (`kernels/rocm/batch.cpp:158-167`,
  `mixed_q8_ready_`; the no-padding rule they rely on is at
  `kernels/rocm/executor.cpp:164-168`).

## Sweep 2026-12-01: upstream after the 11-30b sweep (`db13f9a7..f816a9bf`)

27 commits, Nov 30 14:17 → Dec 2. Only two touch code this fork has, and one of
them ports without a subsystem this fork lacks:

- **Ported** — `bc0cbbc8` #1465, isolate batched decode completion failures.
  The successful batched-advance loop in `StepDecodeBatch` now wraps its
  bookkeeping (`src/cli/serve/text_generation_scheduler.cpp:1014-1021`) and
  `RunDecodeUnit` wraps `StepDecodeBatch` (`:1212-1220`) so a throw that escapes
  the batch completes every member through `CompleteFailure`. Without it a throw
  from the post-`AdvanceBatch` bookkeeping left the popped requests in neither
  queue and `RunYieldRound`'s catch (`:1254`) silently dropped them. Both
  sibling paths (`:950-960`, `:994-1003`) already had this guard; these were the
  two holes. Behaviour without an exception is unchanged.
- **Blocked** — `bfd38b9f` #1486, restore decode priority after a deferred
  capture. It needs upstream's `ResumeCaptured` capture-resume queue and its
  `last_decode_unit`/`attempted` timing: our `RunDecodeUnit` (`:1197`) has no
  such bookkeeping, and our capture loop drains an exited capture straight into
  `decoding` (`:1307-1312`) without restoring `decode_due`. Both shapes were
  tried (upstream's route-to-`capturing`, and a fork-local due+`push_front`) and
  both fail `TestCapturesAtCapacityAllowQueuedProgress` — *every resident
  reaches snapshot capture* — which **already fails at `fc177aa2`** in both the
  `cpu-test` and `gpu-test` builds at its 5 s timeout. That pre-existing
  capture-slot stall is the actual blocker for this item and for open item 2, so
  leave them open until it is fixed; do not re-port this commit on its own.
  The stall is fixed (see the next paragraph), so #1486 can be reconsidered, but
  it still needs its own verification rather than a blind re-port.
  Scoped 2026-12-02: our `RunDecodeUnit` has no `last_decode_unit`/`attempted`
  timing, so the half of the patch that protects the decode pacing estimate has
  nothing to attach to; what is left is marking a capture-exit decoder due, a
  one-line change with no measurable gate on this host. Left open, not ported.
- **Fixed here** — the capture-slot stall itself. `5e938b7f` made the capture
  drain (`src/cli/serve/text_generation_scheduler.cpp:1293`) call
  `WaitSnapshotReady()` inline, which blocks the loop thread — and therefore
  admission — until the capture's mutable regions land. With captures gated (the
  test's callback, or a large real snapshot) a queued arrival is never admitted,
  so `TestCapturesAtCapacityAllowQueuedProgress` timed out with only the first
  resident captured. The drain now re-parks the request and re-checks it on the
  next pass; the existing `wait_for(1 ms)` idle path keeps the poll bounded, at
  a worst-case 1 ms resume latency that only applies while no work is runnable.
  `Request::WaitSnapshotReady()` had no other caller and is removed.
- Everything else is out of reach or not ours: Rust crate/FFI restructure
  (`54e35d60`, `1fefd8ff`, `f816a9bf`), CI (`d9eeae9e`, `3e9aeb08`, `b831be21`,
  `74e1c5cf`), header/file moves (`a33a0d00`, `d3fa51cf`, `b2eb1789`,
  `88cd8b1c`, `25e92270`), docs (`e3899f49`), other models (`073270cb` inkling2
  DFlash2 drafter, `3154fdf6` Qwen3-Reranker-0.6B), subsystems this fork does not
  have (`4c2716da` demand-mapped state pages, `db0e5e13` `json_constraint`,
  `bc775cf4` perf-cache disk maintenance), Linux sysfs (`2582a8de`), Rust
  HTTP/eval (`fdfe6e79`, `9ed257a7`), their bench harness (`38029d0a`), build
  extension headers (`b81fada0`), and GPUStack serve telemetry (`f86f7161`).

## Sweep 2026-12-02: open PRs (`f816a9bf...main` is empty; #1550)

Upstream main has no new commits since the 12-01 sweep (`ahead_by=0`), so the
sweep is of open PRs. Only one touches this fork: `97070338` **#1550, incoai's
DFlash2 drafter**. The drafter itself is scoped out below; three other parts
apply independently:

- **Ported — P21, block verification** (`VerifyMtpBlock`,
  `src/models/qwen38_flash_next/mtp_sampling.hpp`; wired in
  `FinishDecode`/`engine.cpp`; `CheckBlockFrequencies` in `mtp_sampling_test`).
  Sun et al., *Block Verification Accelerates Speculative Decoding*, ICLR 2025,
  Algorithm 2: the kept prefix of a sampled draft chain is decided jointly,
  output still follows the target distribution exactly (the 200k-decode test
  checks the 3-token joint within 0.004 and kept ≥ token-wise). The path runs
  only for `sampled && relaxed <= 0`; the relaxed opt-in is lossy and stays
  token-wise, greedy is untouched. Interleaved A/B, same sitting, sampled MTP
  `-p 2048 -n 128 -d 0 --temperature 0.8 --seed 42`: **34.97 → 37.98 t/s** and
  **36.80 → 38.20 t/s** (accepted/drafted 66/98 → 75/103). Greedy
  `--temperature 0` is 55.52 vs 56.80 t/s, i.e. within the sitting's noise and
  the untouched path. This sitting ran cold (86 s model load, pp2048 1387
  against the 1631 reference), so only the interleaved deltas count. Batch
  concurrency is unmeasured: Flash-Next bench is C1-only, it needs the serving
  harness. Follow-up from the same PR, still open: **batched decode keeps
  per-session recurrent state as update rows** (this is P13 widened to batches,
  and the most direct lead on open item 1's batch/serial mismatch), and
  **"sampled width chosen before each draw" is already ours** — `MtpLengthController`
  scores widths before the draw, verify only if the diff claims otherwise.
- **Scoped out — the DFlash2 drafter itself** (`dflash2.{cpp,hpp}`,
  `dflash2_policy.hpp`, `kernels/rocm/dflash2.{hip,hpp}`): 5.3k added lines
  against `runner.cpp`, `drivers.cpp`, `extension.{json,cmake}`,
  `continuation_layout.*`, `continuation_adapter.cpp` — none of which exist in
  this fork — and the 2k-line kernel would have to be merged by hand into the
  monolithic `kernels.hip.cpp` instead of the per-op file the PR assumes. This
  is a re-implementation, not a cherry-pick. The upside is also smaller here
  than advertised: our MTP already accepts 75/103 drafted tokens (0.73) where
  the PR's baseline sat at 0.63-0.66, and libosmos measured their MTP head
  faster at every floor. Revisit only if a profile shows the target verify pass
  is no longer the bottleneck.
- **Skip** — the rest of #1550 (DFlash2 files, continuation layout, kernels) and
  all other open PRs (#1573 #1572 #1562-1559 #1544 #1538-1534 #1497 #1363 #1233
  #1036 #1027 #682): other models or subsystems this fork lacks. DFlash2
  weights are only 345 MiB (Q4_K_M), so RAM is not the gate; the A/B is.

## Batch width invariance (2026-12-02): a batch must decode the serial bits

`qwen38_flash_next_session_test --batch-only` compared C2/C4/C6/C8 batches with
the same requests run alone and found seven independent divergences: draft
chain sizing (the prompt lookup, the stop-token cut and the survival floor were
applied only to unbatched planning), `DraftCatchUpBatch` re-proposing a token
instead of proposing `pending[i].speculative`, verify scoring more than 8 rows
through the tiled route, per-request MTP fc projections folded into one call,
the MTP trunk `CombineBatch` folding the injection into the residual, shared
multi-row MTP head staging, and three kernels whose summation order followed
the token count. All seven now return the serial bits —
`AR_MTP_logits_RNG_exact=1`, `history_and_residual_exact=1`,
`independent_state_exact=1`, sampled `accepted=10 rejected_cycles=16` — with
graph capture and replay enabled. The series also fixes the snapshot:
`SaveSnapshot` drained the GDN stream for every session, so freezing a peer
while another thread's graph held `stream_` invalidated the capture; only a
session with `gdn_chain_rows_ != 0` owes that drain.

The rule the fix follows is one canonical per-row arithmetic at every width:

- `HcMixBatch` and `CombineBatch` delegate to the serial mixer and deferred
  combine at or below `Executor::kDecodeRows` (8), and verify runs in waves of
  at most that many rows, so no request inside a batch is ever scored by the
  tiled (>8-row) route that reassociates.
- The batched MTP head scores each request through its own head shape
  (`DraftLogits` for request-table items, `ScreenHead` when the 2-bit proxy is
  on, else `Dense`) instead of the shared multi-row staging.
- The kernel order changes are the three invariance needs: the Q4_1/Q8_1
  mat-vec drops the scatter reduction and the `tokens == 1` FMA split,
  `qfn_q8_hc_down` keeps one FMA chain, and `vec_dot_q4_1_q8_1` uses explicit
  `__fmaf_rn`. Greedy text therefore moves on the lone-session path too (at
  seed 42 the AR turn ends at 4 tokens where it ended at 17); the gate is
  batch == serial in this build, not token identity with the previous one.

Release build, one engine at a time, interleaved A/B in one sitting (A = the
pre-change binary, B = after; t/s, `-p 2048 -n 128 -d 0 -r 2`, model load
35.5 s on both):

| shape | A | B |
| --- | --- | --- |
| C1 greedy MTP | 60.04, 60.18 | 60.56, 61.67 |
| C1 AR, no draft | 38.63 | 38.98 |
| prefill pp1024 / pp2048 / pp8192 | 1429.96 / 1598.37 / 1668.63 | 1436.93 / 1590.72 / 1667.89 |
| serving C1 decode / aggregate | 49.83 / 185.28 | 48.73 / 182.08 |
| serving C4 aggregate, `-d 7` | 211.34 | 203.76 |
| serving C4 aggregate, `-d 1` | 219.17 | 212.28 |
| serving C4 accepted/drafted | 2012/2766 = 0.727 | 2258/2938 = 0.769 |

The single real cost is C4: about 3 % aggregate on four sessions, the same at
`-d 1`, where each session's two-row chain already fits one 8-row wave — so it
is the per-row serial mixer/combine/head delegation, not the verify waves, that
pays. Recovering it needs a batched mixer and head that reproduce the serial
per-row order in one launch. Until then C1 is +1.7 % greedy and flat sampled,
prefill is flat, and the C4 loss is the price of the batch returning the serial
bits. Single-session sampled MTP is not a usable A/B at this shape: four runs
per binary spanned 43.9-53.6 t/s with the accepted-draft ratio (0.68-0.82), far
outside any kernel delta, which is why the greedy and no-draft rows above carry
the comparison.

A follow-up built exactly that head and was rejected on measurement. `MtpHeads`
now has a batched branch (`ScreenRows` splits `ScreenHead` so one shared
full-vocab proxy projection can serve every request in a draft round): the
session suite stayed bit-exact at C2/C4/C6/C8, so sharing the projection is
width-invariant — but three interleaved C4 serving rounds measured 206.95 →
202.13 aggregate t/s, the same ~2 % deficit as without it. The reason is
visible in the bench itself: the two binaries accept at 0.70 vs 0.77, so
sessions drift apart across draft rounds and few rounds actually carry four
head rows; the residual cost is the per-row mixer/combine delegation in the
trunk, which no head batching can remove. The branch was reverted; reopen only
with a batched mixer that reproduces the serial per-row order.

## Decode byte budget (2026-11-30): the AR step is already at the memory ceiling

Summed every tensor a single decode token must read from the GGUF, scaled by
what is actually touched (routed experts × 10/512, embeddings × 1 row, PLE × 24
rows), from the shard tensor tables (`%LOCALAPPDATA%\Temp\opencode\tensor-budget.py`,
`byte-budget.py` → `tensors.tsv`):

| group | MB/token | share |
|---|---|---|
| dense attention + GDN projections (`attn_*`, `ssm_*`) | 2882.4 | 45.5 % |
| HC mixers (`hc_*`) | 688.1 | 10.9 % |
| LM head (`output.weight` 248,320 × 2560 Q8_0) | 682.4 | 10.8 % |
| routed `ffn_down_exps` (10 of 512) | 615.4 | 9.7 % |
| routed `ffn_gate_exps` / `ffn_up_exps` | 444.4 each | 7.0 % each |
| router (GGUF F32) | 251.7 | 4.0 % |
| shared expert | 251.2 | 4.0 % |
| indexer | 39.3 | 0.6 % |
| PLE | 35.1 | 0.6 % |
| **total** | **6334** | |

One correction to the table (2026-12-02): the router row is the GGUF-file
number. What the decode step actually reads is the F16 that `Stack()`
narrows it to (`device_model.cpp`): 48 layers × 514 × 2560 at 2 B ≈ 125.9
MB/token, and `executor.cpp` already asserts `router.type == kF16` at the
consuming kernel. The real step is therefore ~6.2 GB, and Q8_0-ing the
router in memory saves ~59 MB/token — under 1 %, not the 4 % the file
number suggests.

One AR token at depth 0 takes 25.5 ms (39.3 t/s), so the step sustains
**248.4 GB/s** against the measured gfx1151 ceiling of ~250 GB/s
(`tools/bench/gfx1151_peak.hip`): **99 % of peak**. The whole non-bandwidth
part of a token — every launch, every wait, every sampler — is bounded by
25.34 ms vs 25.5 ms measured, i.e. **0.16 ms, 0.6 %**.

Consequence for the rest of this ledger: P14, P15 and P17 are launch and
sequencing savings worth +0.5-0.9 % on upstream's build; here they cannot find
0.6 % of headroom, which is why P16's timing came out a wash. Further porting
of kernel micro-optimizations is not worth doing. What is left is bytes and
speculation: fewer bytes per token (a smaller head, a cheaper router, more
aggressive expert quantisation) or more accepted tokens per weight read, since
an MTP step reads the same 6.3 GB for ~1.6 tokens. The drafter-side items (P18
sketch head, P8 kept-row head gather) reduce drafter work, not the target's
6.3 GB, so this bound does not apply to them.

The draft budget is not a lever either, and the arithmetic says why without a
bench run. The chain stops at the first rejection, so a step accepts
`sum(a^i for i in 1..L)` drafts for acceptance `a`. `--draft-tokens` is 7 and
the measured acceptance on free text is `a ≈ 0.63-0.66` (server soak,
`draft_accepted` 51/77, 62/99, 66/116), giving 1.60 accepted = 2.60 tokens per
step. The asymptote at the same `a` is 1/(1-a) - 1 = 1.94, so *infinite* drafts
would add 0.34 tokens. A step already costs 41 ms against 25.4 ms for one row
(63.2 t/s MTP at 2.60 tokens/step), i.e. ~2 ms per extra verify row, so those
8 extra rows would cost ~16 ms to save 0.34 × 15.8 ≈ 5.4 ms. The optimum is
near L ≈ 5 (`a^L` where the marginal acceptance is worth one row); 7 is
already past it. Raising acceptance itself needs a draft tree or a wider draft
model (`AGENT-SESSION.md`: "no flag moved it"), which is model work, not a
port.

## Sweep 2026-12-03: upstream `f816a9bf..a23fa635`

24 commits, 2026-12-02 to 2026-12-03. Two are real fixes in code this fork
shares; neither is a kernel micro-optimisation, so the 99 %-of-bandwidth
conclusion above still applies. The other 22 either touch a subsystem this
fork does not have, another model, or the Rust/CLI serving stack.

### P22 — Clean up executor state after a failed forward (upstream `524dc482`, PR #1596)

Status: **ported 2026-12-03** in
`src/models/qwen38_flash_next/kernels/rocm/executor.cpp` (the
`PinnedInputGuard` inside `Executor::Forward`, around line 3844). No throughput
claim; this is a correctness fix for the next request.

Pre-change the guard only called `hipStreamSynchronize(stream_)` when the
forward did not complete. That drained readers of the pinned input buffers but
left three kinds of state from the failed pass alive:

- the n-gram/PLE reader could still be writing pinned rows (`ple_pending_`), so
  the next pass could overwrite or consume a half-written buffer;
- deferred residual/MoE work (`defer_residual_`, `res_deferred_`,
  `moe_pending_`) could be picked up by the next pass;
- the ready Q8 staging and a pending combine could still describe the failed
  pass (`DropReadyQ8()`).

The guard now holds `this`; on failure it waits for `WaitPle(nullptr)` when
needed, synchronizes the execution stream, clears all three deferred flags, and
drops the ready Q8 rows plus the pending combine. Successful forwards are
unchanged: they already synchronize below and set `completed`.

Verification: release and gpu-test builds pass, and the 16
`qwen38_flash_next.*` tests pass. The failure path itself was not fault-injected;
the change is small enough to review directly, but a future test that forces a
mid-forward failure would close that gap.

### P23 — Continue a greedy prompt-lookup copy past committed history (upstream `15f8dcf5`, PR #1601)

Status: **ported 2026-12-03** in
`src/models/qwen38_flash_next/engine.cpp`, `Session::AppendLookup` (around line
1346). Functional acceptance fix, no A/B timing yet.

The old copy was capped by both the request's chain room and
`lookup_.IndexedTokens() - match.start`, and read every proposal from
`tokens_[match.start + count]`. For a greedy request the index reaches the
committed history, so a repeated token or a short cycle can only copy one period
per cycle: the match is one period back, the available window ends at the
history boundary, and the copy never reaches the copy-first or wide-copy widths.
Padding, separators, and repeated JSON/list content are exactly that shape.

The new code distinguishes the indexed source from the committed history:

```cpp
const std::size_t history = tokens_.size();
const std::size_t indexed = lookup_.IndexedTokens();
const std::size_t room = cap - pending.chain.size();
const std::size_t available = pending.sampled || indexed < history
                                  ? std::min(room, indexed - match.start)
                                  : room;
...
const std::size_t at = match.start + count;
const std::int32_t token =
    at < history ? tokens_[at] : pending.chain[at - history];
```

A sampled request still indexes only its prompt, so its copy stays inside that
source; only greedy requests continue past the history into the chain they are
already proposing to verify. This is the upstream #1601 shape, with this fork's
existing `long_match` handling in `Find()` preserved.

Functional smoke test, one server, `--speculative mtp --prompt-lookup`,
`temperature 0`, `ignore_eos`:

| Prompt | Generated | Draft accepted | Lookup accepted |
| --- | ---: | ---: | ---: |
| `0, ` repeated 400× | 128 | 109/109 | 102/102 |
| `1, 2, ` repeated 300× | 96 | 81/81 | 74/74 |

Both outputs continued the requested cycle and never fell back to prose. This
proves the copy now reaches the wide path; it does not measure a general decode
gain, because non-repetitive text still stops at the first mismatch. There is no
unit test for this path: `prompt_lookup_test.cpp` is not registered in CMake and
only exercises `PromptLookup`, not `Session::AppendLookup`.

### Rest of the 2026-12-03 window

| Upstream | Finding |
| --- | --- |
| `11fcfbf2` #1607 | Cache captures off the execution stream while a peer records a decode graph. Needs DFlash2/continuation capture state; absent here. |
| `dbda78d7` #1550 | incoai's DFlash2 drafter. Same 5.3k-line subsystem already scoped out in the 2026-12-02 open-PR section; not a cherry-pick. |
| `a23fa635` #1605 | Cache keeps a resumed conversation's newest disk checkpoint. Upstream cache/runtime path; the local continuation cache has a different shape. |
| `e4b3dd8f` #1562 | State page pool shared across threads. Demand-mapped/state-page subsystem absent here. |
| `dccecaa7` #1593, `e610a778` #1576 | DiskStore claim index/refcounts and eviction rescans. Upstream cache store absent here. |
| `7afd6609` #1544 | Remap barrier for reused given-back addresses. Upstream memory/remap path absent here. |
| `9b41ed0c` #1587, `4e48fd90` #1583, `e172a00f` #1585, `f81a286a` #1590, `352f84c8` #1582, `6c1be212` #1580 | Rust/CLI serving split. This fork's CLI and HTTP layer are not that code. |
| `2ea1987c` #1592 | CPU sampler numeric core moved to Rust. No local Rust sampler core. |
| `223dd019` #1589, `f7bd605e` #1573 | inkling2 prefill and DSpark removal. Other model. |
| `78c3a465` #1588 | Loom SDK 0.3.0. Other subsystem. |
| `3beb9e71` #1581, `fddf55f6` #1572, `37a2d122` #1575, `fa9ae3f7` #1574 | Devlab timing, functional tests, test mirroring, and `src/core` split. Infrastructure/layout only. |
| `ca42c176` | Release 0.39.0. No code finding. |

### Open PRs at `a23fa635`

- **#1608, I4R128 rotated 4-bit experts (Halogen):** the only open PR that
  targets Flash-Next weights. It is a new quant format plus loader/kernel path
  (about 1.9k added lines) for a Halogen-format checkpoint, not a drop-in change
  for the current UD-Q4_K_XL file. It reports lower memory (96.6 GB vs 111.3 GB
  file, 72.2 GB vs 85.9 GB GPU) with mixed decode results. Revisit only if the
  user wants that checkpoint; do not port it as a generic speed fix.
- **#1610, live cache frontier across image turns:** needs the extension
  `TextPromptContext`/runner split that this fork does not have.
- **#1584, provisional call-markup span in the Rust parser:** our parser and
  streaming filter are `src/cli/serve/openai_chat.cpp`, not the Rust
  `generation_parse` crate.
- **#1559 MixerHeads:** parameterises local mixer head counts; no measured win
  and no local need for the extra surface.
- **#1561 Stages lifecycle hooks, #1538/#1535-1537 LoRA, #1036 runtime residual
  projection, #1027 chat-template extensions:** upstream extension/runtime or
  per-request adapter surfaces absent here.
- **#1603/#1604 Q8_0 KV:** inkling2 and Qwen3.8 27B, not Flash-Next.
- **#1606 loom logits, #1598 Rust video jobs, #1612 Linux CI, #1363 state page
  reclaim, #1497 prefill fit, #1560 cache observer, #682 gfx1150:** other
  model/subsystem or a non-production target (`gfx1150`).

Local hygiene: `check-format.py --fix` with clang-format 21.1.8 also realigns
the comment columns in `src/models/qwen38_flash_next/mtp_costs.hpp`; the cost
values are unchanged. That file was already unformatted at `7bd9134f`, so the
alignment is carried only to keep the repository-wide check green.

No new libosmos/basalt/strata sweep was done in this pass. The existing
"Do not port" table below still applies; the upstream window contained no
transferable kernel or serving change beyond P22/P23.

## What is left, if anything is

1. **Bytes, at a quality cost — closed at ~1 %.** The ledger's "F32 router,
   251.7 MB/token" is the GGUF-file number; the step reads the F16 that
   `Stack()` narrows it to (~125.9 MB/token, `device_model.cpp`), so a Q8_0
   router in memory saves ~59 MB/token — under 1 % of the 6.2 GB step, below
   the bar for a change that also moves expert selection and needs the quality
   harness. Making it Q8_0 would additionally make it eligible for a Q4_1
   decode copy (~87 MB/token saved, 1.4 %, `GUFO_DECODE_COPY` only accepts
   Q8_0 sources), still not worth the routing-quality risk.
2. **Acceptance, at a model cost.** A draft tree or a wider draft head is the
   only multiplicative win; both are new model work rather than a port.
3. **Memory, not speed.** `per_layer_token_embd` is 26.8 GiB of the 103.69 GiB
   and is read 24 rows at a time, so it costs almost no bandwidth but is 26 % of
   the residency budget — the reason the model barely fits and a second engine
   instance cannot start.

## Do not port (decided, with reason)

| Upstream | Change | Why not |
| --- | --- | --- |
| `859f1934` #1457 | finer acceptance calibration bins above 0.9 | already ours: `MtpAcceptTable` (`src/models/qwen38_flash_next/mtp_policy.hpp:345`), 8 bins × 2 depth classes, seeded by `kMtpTopBins = {0.30,0.50,0.70,0.80,0.90,0.95,0.99,2.0}` (`engine.cpp:63-68`), online `Observe` at `engine.cpp:1653`. Their own note: bins to 0.99999 were neutral; own-table-for-first-proposal rejected. |
| `96fe5096` libosmos | early-stop draft sampling | already ours: a chain ends at its first below-gate proposal (`kMtpGateProbability` 0.85, `kMtpSampledGateProbability` 0.95, `mtp_policy.hpp`) |
| `d3a7bab1` #1372 | Flash-Next stages/WeightSource extension surface, `Config::Validated`, `NgramTable::OpenEncoded` | depends on `runner.cpp`, `stages.hpp`, `weight_source.hpp`, `continuation_identity.cpp` — none exist in this fork; API surface, no performance |
| `db6ad4ff` #1396 | small-GTT warning, GPU memory on load failure | Linux sysfs based; this fork is Windows |
| `47328daa` #1431 | inkling2 MALL expert weights + fused gate/up and down | different model's kernel; keep only as a design reference for the still-open GLU fusion item (`GatedExperts` writes raw gate/up, a separate `Swiglu` re-reads them) |
| `a9d44e10` basalt | decode windows between dense prompt chunks | design reference for open item 1; still blocked on the batch/serial sum-order mismatch (`session_test --batch-only`, 1e-2 by layer 24) |
| `45486593` #1458 kernel list | their measured rejections (32-token tiles, 64-token items, ahead-of-time K/V touches) | recorded so nobody re-tries them: all neutral or 2-30 % slower there |
| cache fixes #1444 #1448 #1449 #1471 #1474 #1476 #1478 #1479 #1480, `273c35a8` #1429, `c18c6cf4` #1455, `#1393` Rust safetensors, `46ff7d78` #1427, realtime/WebUI/metrics | continuation cache, demand-mapped pages, Rust core | this fork has `continuation_disk_store.cpp`/`continuation_cache.cpp` and no demand mapping; those subsystems do not exist here |
| niko1221/strata (738 new commits) | — | no `src/models/qwen38_flash_next` path in strata; their stream/BLAS tuning flips sign Linux vs Windows, so nothing transfers without its own A/B here. No targeted sweep done. |
| sangharshadhyeta/Strata-HotRod | learned expert profile | still no local trigger (no SSD-streaming regime here) |
| HazyResearch/ncm | — | docs and citations only |
| `5347f9c2` #1466 | base64 without zero-fill | we have no shared base64 encoder hot path (ad hoc encode sites in `src/cli/serve/*`, `src/core/image.cpp`) |
| `9c585ace` #1368 | split KV snapshot copies at state-page boundaries | the qwen arena's head-major KV layout (`src/models/qwen/hip/arena.cpp`); Flash-Next never includes that arena, it snapshots through its own executor ops |
| `be799822` #1493 | tool-argument matcher storage reuse | edits `src/core/json_schema_lexeme.cpp`, which does not exist in this fork |
| `b893671b` #1450 | HTTP head terminator | Rust server path; this fork's HTTP layer is not that code |
| `3a6897bb` #1369 | — | already ours (`0060c411`) |
| `18376314` #1494, `80cee6f9` #1485 | bench timing fixes | their bench harness; ours measures differently. Revisit only if our bench numbers drift |
| `db13f9a7` #1496 | skip clearing context fit scratch arrays | edits `src/sched/prefill_rate.hpp`; this fork has no `src/sched/` |
| `c17b9e77` #1501 | Base64 decode loop without string fill | same reason as `5347f9c2` above: no `src/core/base64.*` here |
| `87c68079` #1487 | bound the wait for a partial keep-alive request head | their Rust `http_server/src/connection.rs`; our HTTP layer is `src/cli/serve/http_server.cpp`. Re-open only if a stalled keep-alive connection is actually observed here |
| `7a5fc512` #1440 | ban the tool-call marker under `tool_choice: none` | their fix sits in the constraint automaton (`src/core/json_constraint.{cpp,hpp}`) and `src/core/sampling.cpp`, neither of which exists here, and our parse path is already gated: `ParseQwenCalls`/`ParseDsmlCalls` run only when `choice != ToolChoice::kNone` (`src/cli/serve/openai_chat.cpp:1304-1310`) |
| inkling2 perf/fixes, Rust refactors (#1393 #1398 #1400 #1411 #1514-1526), cache fixes #1444 #1448 #1449 #1471 #1474 #1476 #1478 #1479 #1480 #1482 #1490, rerank #1443, Prometheus #1416 #1456, realtime #1422 #1426 | — | other model, other core, or subsystems absent here (same reason as the cache rows above) |

## Rules that apply to every port above

- Fork policy: take measured wins or real bug fixes only. One item per commit,
  Conventional Commits single line, push as `jaacMusic` to `origin`.
- One engine process at a time: check `tasklist /fi "imagename eq gufo.exe"` —
  a second copy fails to load (weights do not fit twice in unified memory).
- Gate split (learned 2026-11-30): the `qwen38_flash_next_*_ops_test` binaries
  take no model argument and are already built under `build/gpu-test`, so a
  numerical gate (P6's width invariance, P11's GDN state round-trip) runs while
  the serving engine still serves this session — build only the test target,
  never `gufo`, whose executable is locked while it runs. Only throughput A/B and
  the logit-eval hash need the engine stopped.
- Upstream's numbers are not comparable to ours line for line: their bench is
  `bench -p 128 -n 256 -r 1` on ROCm 10.1 Linux, ours is the shapes below on
  TheRock 10.0. Before believing any expected %, run their shape on the current
  binary and take the difference from there.
- Quality gate: teacher-forced `--logit-eval` with per-row logit hash, greedy
  token identity vs the pre-change binary. Every P1-P6 item above is either
  exact (prefetch, `kListRows`) or a fail-fast/message change, so greedy output
  must not move. A missing-model skip is not a quality pass.
- Bench shapes used in the ledger: `gufo bench -p 2048 -n 128 -d 0,8192,32768,131072 -r 2`
  (MTP decode) and `gufo bench -p 1024,2048,8192 -n 0 -r 2 --temperature 0`
  (prefill). Keep ROCm/compiler versions identical between A and B.
- Before committing C++: `nix shell --inputs-from . nixpkgs#clang-tools -c
  python3 tools/ci/check-format.py` (add `--fix`, then rerun).
- Smallest check for the touched code, e.g.
  `nix develop -c ctest --preset gpu-full -R '^qwen38_flash_next_mtp_ops_test$' --output-on-failure`.
- Working tree as of 2026-11-30, after the #1459 gate: **clean.** P10 and P11 were
  applied, built and benched separately against the pre-change binary; both
  measured negative here (−0.32 % MTP and −1.6 % AR / −1.3 % MTP) and both were
  reverted, with the numbers recorded in their sections. Nothing from that sweep
  lands on this host.
