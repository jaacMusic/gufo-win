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

Status: **absent here**. Our executor has only PLE prefetch (`PrefetchPle`,
`FinishPrefetch`) and register-level `kPrefetch`; nothing warms the last-level
cache with the weights a later kernel reads.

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

Status: **absent here**. Our `Executor::Rollback`
(`kernels/rocm/executor.cpp:4002`) still loops layer by layer:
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

Status: **partly applicable**. Our tree has no `mul_mat_vec_q4k_dense` (our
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

Port in this order:
1. Add a width-invariance check to `tests/models/qwen38_flash_next/mtp_ops_test.cpp`
   (ours has none): same input rows, widths 1..8, byte-compare against the
   single-row projection. Run it on the current binary first — if it passes,
   only the test lands.
2. Otherwise add `Load`/`Accumulate` to our `Q4MoeFragment` and switch the
   `+=` sites (both the `split && !single_request` branch and the `else`
   branch below `:505`) to `Accumulate`.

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

## Rules that apply to every port above

- Fork policy: take measured wins or real bug fixes only. One item per commit,
  Conventional Commits single line, push as `jaacMusic` to `origin`.
- One engine process at a time: check `tasklist /fi "imagename eq gufo.exe"` —
  a second copy fails to load (weights do not fit twice in unified memory).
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
