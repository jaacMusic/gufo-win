# Super Roc review (2026-12-23)

Review of `github.com/kingjones30/superroc` @ `a382cd80` (2026-12-21, v0.26.9,
MIT) for anything portable to this engine on the three actively developed text
models: **Qwen3.8-Flash-Next**, **Qwen4-35B-A3B** and **Muse Glimmer 1.5**.
Qwen3.8-27B shares the `qwen` runtime and is covered where Super Roc's work
touches it. Same target box as us (Ryzen AI MAX+ 395, gfx1151, 128 GB unified).

## Lineage: same family tree, clean diff

Super Roc **began as a fork of Gufo v0.19.0** (NOTICE) — the same upstream this
engine is a port of, at an older point. Its own code, per NOTICE: ROCmFP4
serving + kernels, the `superroc-quant` quantizer, DSpark/MTP drafting work,
glimmer/qwen35moe/lfm2moe/flint/ling3 model support, and serving hardening.
Its "Flash-Next GDN row reuse and SSM stride optimization" was adapted from
`mikealanni/gufo f450218743bc`, a fork we already track (REVIEW-20261214/15/19).

Consequence for porting: their `src/models/qwen38_flash_next/engine.cpp`
(200 KB vs our 108 KB) is old-upstream base **plus** their additions. Cherry-pick
additions only; never merge files wholesale.

## Headline numbers, same hardware, different files

| Model | Super Roc (prompt / gen tok/s) | Gufo-win (ours) |
| --- | --- | --- |
| Qwen4-35B-A3B | 4,169 / 157.7 (ROCmFP4 STRIX_LEAN + MTP + DFlash2, 72% acceptance, tuned draft length); stock Q4_K_M gen 88.5–100.9 | 2,743 prefill / 71.9–108.9 (UD-Q4_K_XL + Q5_K/Q8_0 MTP sidecar) |
| Qwen3.8-Flash-Next | 2,171 @8K / 86.5 (FP4 + MTP; tuned tier gen 72–80.8) | 1,695 prefill / 51.6 MTP @8K (Nov 8 build; realistic 28–35 at depth) |
| Muse Glimmer 1.5 | 719 / 42.9 code (FP4 + Meta DFlash2 depth 4); 0.26.9 SWA build: 599/547 prompt, 35.6/23.5 gen | ~396 prefill / 20.4–20.9 AR, 33.4–36.1 sampled with adaptive DFlash2 |

Caveats before reading anything into the gap: they run custom ROCmFP4 quants
(we run stock UD-Q4_K_XL / Q4_K), ROCm 7.13 (we run TheRock), and a different
draft stack. Notably, **on stock Q4_K_M files their Qwen4 generation
(88.5–100.9) is in our band (71.9–108.9)** — the format is not the whole
story; the draft stack, policies and prompt-pass machinery are the differentiators.

## Ranked borrowables

### Tier 1 — clear wins, bounded work (Qwen4-35B-A3B, Flash-Next)

1. **Measured drafter routing (`timed_router.hpp`).** Standalone, CPU-testable
   policy header: the engine times real single-user greedy decode cycles with
   `steady_clock`, runs interleaved trial cycles of both drafters (no shadow
   decoding), and chooses by aggregate elapsed time per accepted draft, with
   hysteresis on ties; sampled/copy/stopped/partial/zero-committed cycles are
   invalid samples. We pick MTP vs DFlash2 by prompt length or manual
   `-DraftSel`; theirs adapts to measured machine reality per request. Port the
   policy plus a small cycle-timing tap.
2. **Compact MTP head (rank-r projection).** The MTP sidecar carries
   `nextn_compact_proj.weight` (r×hidden) + a type-101 compact head; each draft
   step ranks prefix rows with the compact copy and scores only the best K
   (default 1024) rows exactly, the rest −∞. The target verifies every token, so
   **replies cannot change** — only acceptance cost. They ship a
   `head-compact512.gguf` (1.76 GB) on HF. Cheaper draft steps on both qwen4exp
   models; needs loader + kernel path.
3. **Copy-width price model + adaptive copy-verify rows.** Measured round-cost
   table for prompt-lookup copy widths (7→127 tokens: 56→238 ms, single-session
   Flash-Next on gfx1151, interpolated between knots); `COPY_VERIFY_ROWS=128`
   checks up to 128 copied tokens in one verify pass instead of 8 — copy-heavy
   edits (re-emitting a code file with small changes) 122→393 tok/s, output
   identical; `COPY_VERIFY_ADAPT` starts at 8 rows and widens only after a long
   accepted copy run. We have the env-gated wide copy-span routing for solo
   greedy verify (`05f9bc71e`); theirs adds the price model and adaptive
   widening. Small.
4. **In-prompt checkpoint grid (`CACHE_INPASS_GRID`, default on for Qwen4).**
   The MTP drafter captures prompt-cache checkpoints *inside* one prompt pass
   without ending it: a 13,400-token prompt runs as one pass instead of five,
   with the same checkpoints and reply; turn 2 reuses 99.1% from cache. Our
   continuation cache does snapshot/restore (Muse turn-2 prefill −89%) but no
   in-pass grid found. Medium; attacks the long-prompt prefill gap.
5. **Stock K-quant matrix-core kernels (`FN_KQ_EXPERTS` + `FN_KQ_DENSE`,
   `FN_HC_Q8`).** Routed experts and dense projections on F16 matrix-core
   K-quant kernels for stock K-quant files, hyper-connection mixer projections
   converted to Q8_0 at load; exact on checked layouts. This is the lever for
   **our actual stock UD-Q4_K_XL files** without adopting FP4. Medium-large
   (kernel port).

### Tier 2 — Muse Glimmer (our decode GEMM runs 134 GB/s vs ~240 ceiling)

6. **fp16 copy of the K/V cache for decode.** +7% decode at 16K, +13% at 32K
   (8K prose +15%, code −3.5%), perplexity unchanged; opt-out switch. Small–
   medium; our SWA rings already exist (their 0.26.9 SWA KV work matches what
   `muse_glimmer` already does — no action).
7. **Split-K decode attention; register-weight prompt GEMM with SwiGLU +
   post-norm fused.** Their Glimmer family profile: prompt ~20% faster
   (2K 585→707, 8K 553→661). Their register-weight path is FP4-specific; the
   fusion and register-resident-weight ideas map onto our FQ4 W4A8 GEMM (we
   already share one act read across multi-output). Their `glimmer/hip`
   kernels (prefill 151 KB) are the reference. Medium-large.
8. **Cross-session batched decode (opt-in).** Concurrent requests share one
   verify pass with per-group-size draft depth: 2/4/8 users total 45.4/49.5/50.3
   tok/s vs 33.8/34.3/33.2; single user unchanged; greedy replies and
   probabilities identical. We serve Muse single-session; our concurrency report
   (2026-12-22) already recommends `--sessions 4` for Qwen4 and sessions-1 for
   Flash-Next. Only worth it if multi-user Muse becomes a goal. Medium-large.

### Tier 3 — policy, serving, CI (small)

9. **Draft-length cost controller (`SPEC_CTRL`).** Sets each round's draft
   length from *measured verify and draft costs* (priors per expert count),
   complementing our acceptance-history width policy. On Qwen4 their controller
   leaves draft length unchanged — the value is Flash-Next (tuned tier gen
   72–80.8 vs family 65.6–67.8). Evaluate, don't assume.
10. **PLE/n-gram host residency rule.** Keep the n-gram table host-resident when
    free memory minus one session's context minus the table clears a 24 GiB
    floor (+~15 s load); otherwise read rows from file per prompt. We have
    `ngram.cpp` without a residency policy. Small.
11. **`ROUND_OVERLAP`.** Start n-gram/prompt-lookup host reads *during*
    drafting instead of after it. Small–medium latency win; check whether our
    lookup path is serial with draft.
12. **Disk-cache build-version guard.** They refuse disk cache entries written
    by a different build (logged `other_build`) after finding cross-build
    restore can change greedy replies; plus a `CANONICAL_CACHE` switch. Our
    `continuation_disk_store` has no build fingerprint. Small safety win.
13. **Kernel-resource CI check.** `tools/ci/check-kernel-resources.py` reads
    code objects (no GPU needed), fails a kernel that exceeds a scratch/
    occupancy baseline JSON, and `--compare old new` lists regressions. Our
    `tools/ci` has format/docs/deps/local-paths but no kernel-resource gate.
    Worth adding before any kernel port — it is what catches the ROCm 10.2
    scratch regression below.
14. **Serving hardening audit.** HTTP header/body read deadlines + size caps,
    constant-time API-key comparison, checked HIP kernel launches, GGUF
    reader/config/weight-binder validation. We have `--max-pending-per-client`
    and 429 backpressure; audit the rest against ours.
15. **Drafter warmup before the port opens** (first request no longer pays the
    drafted path) and **reasoning restore into replayed assistant turns** (Muse
    turn 2 reuses the cached prompt even when the client drops
    `reasoning_content`). Scoped 2026-12-24: NOT the small niceties this first
    draft assumed. Warmup is net-new (the engine's only warmup,
    `PrewarmSnapshotPool`, pre-allocates pinned snapshot memory, not the drafted
    decode path); reasoning restore needs conversation state our stateless
    serve does not keep. Both are focused-session items - see Implementation
    status.

### Tier 4 — big lifts, evaluate separately

16. **ROCmFP4 format + `superroc-quant`.** GGUF types 100/101, spill-free
    dense prefill+decode kernels, quantizer with protect rules, imatrix and
    recipes (STRIX, STRIX_LEAN, LEAN, COHERENT, FAST). They publish ready GGUFs
    on HF (Qwen4 34.5 GB, Flash-Next 3 shards, Glimmer 14.8 GB). Same-engine
    evidence: Qwen4 prompt 2,917–3,255 vs 2,545–2,797 stock, but generation
    93.7–100.4 vs 88.5–100.9 — the format mostly buys prefill. Cost: loader +
    kernel port + quantization pipeline + ROCm-version sensitivity (below).
    Defer; if ever, start with Glimmer (smallest file, worst relative gap) or
    Flash-Next.
17. **Recipe/layout system.** `layout_id` = hash of the tensor-role→type
    mapping; exact switches auto-apply only on *checked* layouts; recipe JSON
    ships beside the model; `GET /props` reports the family/tier;
    `superroc recipe model.gguf` inspects a file; `onboard_like.py` onboards a
    new file by proving exact switches return the same replies. Borrow the
    concept (measured per-model defaults, exact-vs-tuned gating, file-bound
    recipes); do not borrow the env-var sprawl — AGENTS.md wants one canonical
    long option per behavior.

### Not recommended / out of scope

Anthropic-compatible API, Lemonade integration, LOOM/JIT serving,
`/v1/subagents`, the model families we don't support (flint, ling3, nemochonk,
inkling2, lfm2, minicpm5, north, raon1, gemma4), and their v0.19.0 base code
(we track a newer upstream). The expert-count lever
(`ROUTED_EXPERTS=6/7`, GSM8K-200 0.815@7 vs 0.810@10) and the Q8_0 tensor
overlay change model behavior; they are user-facing quality/speed knobs, not
engine improvements — skip unless a product decision asks for them.

## Pitfalls they recorded (read before porting any kernel)

- **ROCm 10.2 regression:** dense FP4 prompt GEMM stage buffers in scratch
  memory ran ~22% slower than ROCm 7.2.4 (Glimmer prompt); fixed by keeping
  buffers in registers. qwen4exp prompt is ~8–9% lower on 10.2 ("use a ROCm
  7.13 build until fixed"). Check our TheRock ROCm version first.
- **MALL timing trap:** repeat-loop timing of one projection shape reports
  400–860 GB/s vs 124 GB/s in-model (32 MB MALL); size the working set like
  the model. `__builtin_nontemporal_load` bypasses MALL and cost more than
  half the achieved bandwidth on every streaming kernel they measured.
- **First pass over freshly uploaded weights ran up to 10x slower** — attribute
  kernels within the timed pass.
- **Drafters need per-depth measurement:** Flint without the tuned recipe was
  *slower* than plain after 32K prompts (30.4 vs 35.1–35.5 tok/s). Our
  acceptance-history policy already conditions on depth; keep the depth gates.
- **Cross-build cache restore can change greedy replies** — guard disk cache
  entries by build identity (item 12).

## Verification status

Doc-level evidence (model cards, CHANGELOG 0.26.0–0.26.9, PERFORMANCE.md,
recipes.md) plus source spot-checks (`timed_router.hpp`, `compact_head.hpp`,
`copy_width.hpp`, `src/cache` layout, `glimmer/hip` listing) and gap greps
against our tree (no compact head, no timed router, no copy-width table, no
in-pass grid, no K-quant matrix-core path, no disk-cache fingerprint, no
kernel-resource CI check). Not done: line-by-line kernel diffs, benchmark
reproduction, ROCm version check on our build box. Implementation status
below.

## Implementation status (2026-12-23)

Landed on `verify-row-invariance`:

- **Item 12** `266f089dc` - disk-cache entries bound to the writing build
  (`gufo-text-continuation-v3` + a `build=` line in the three compatibility
  identity builders; a different build is a deterministic cold miss).
- **Item 13** `3b3984713` - `tools/ci/check-kernel-resources.py` ported
  (scratch/spill/occupancy gate; the baseline JSON needs a Linux ELF build).
- **Item 3** `a04219d6f` - adaptive copy-width policy (`copy_width.hpp` +
  engine wiring + CPU test `qwen38_flash_next.copy_width`): `GUFO_WIDE_SPAN`
  becomes the adaptive ceiling; the span climbs {15, 31, 63} only while copy
  rounds commit their full proposed width and resets to 8 on a partial miss.
  The wide path stays opt-in; default behavior unchanged. Recorded in
  [WIDE-PATH-STAGE2-HANDOFF.md](models/qwen4-35b-a3b/WIDE-PATH-STAGE2-HANDOFF.md).
- **Item 1** `5dd0aaa80` (policy), `ca4e3cb20` (engine tap),
  `ba03447ec` (serve wiring) - `timed_router.hpp` ported standalone (Super
  Roc's SUPERROC_FN_DFLASH_TIMED: interleaved trial cycles, aggregate elapsed
  per accepted draft, measured hysteresis band, invalid-cycle classes that
  never fill the quota, abort keeps the caller's old policy) + CPU test
  `qwen38_flash_next.timed_router`. The engine tap keeps both drafters
  resident per session and routes each solo greedy cycle from
  `TimedRouter::NextRoute()`, timed with steady_clock and fed to `Observe()`
  at commit; `--speculative timed` (with `--mtp-model` and `--dflash-model`)
  exposes it. Default-off, so the shipping single-drafter path is untouched.
  GPU-validated 2026-12-24 on Qwen4-35B-A3B (two greedy generative prompts,
  %TEMP% serve log): cross-arm completions byte-identical to the MTP-only arm
  (row-invariance holds - the router picks the drafter, the target verifies)
  and the router engaged (`timed drafter routing decided: dflash_faster`).
  Throughput was even on the 512-token prompt (87 vs 88 tok/s) but lower on a
  153-token prompt (46 vs 79), where the router locked onto DFlash2 at 10%
  acceptance and the short generation left no room for the NeedsTrial re-trial
  - a cost-router limit on short workloads, not a correctness bug.

Evaluated, not implemented:

- **Item 10** (PLE/n-gram host residency): our n-gram path is file-backed with
  a measured fault-service limit (57K-128K rows/s, ngram.cpp); a fully resident
  table adds ~15 s load plus host-memory accounting on a host where Windows
  sees ~32 GB. Measure resident-vs-file gather latency before landing it.
- **Item 14** (serving hardening audit): complete 2026-12-24 - all four areas
  verified against the code and already satisfied: API key SHA-256-hashed and
  compared as digests (`IsAuthorized`, http_server.cpp:293; safe by preimage
  resistance, not constant-time but no real leak), HTTP size caps
  (`content_length`, `max_request_body_bytes_`) plus a 120 s `SO_RCVTIMEO` /
  `SO_SNDTIMEO` read deadline (`kSocketTimeout`), HIP launches checked through
  the `Check()` wrapper (hip_utils.hpp:28) plus `hipGetErrorString`, and a
  thorough `gguf_reader.cpp` validator (magic, version, descriptor/metadata
  limits, alignment, tensor shape, duplicates, full split-shard consistency).
  No critical gap versus Super Roc; no code change warranted - the optional
  constant-time key compare was declined as over-engineering for a safe,
  documented pattern.
- **Item 9** (SPEC_CTRL draft-length controller): evaluated 2026-12-24 - do
  not adopt; keep our acceptance-history `MtpLengthController`
  (`mtp_policy.hpp`/`mtp_costs.hpp`). Super Roc's `SUPERROC_SPEC_CTRL` is a
  wall-clock cost model (`SpecCostPrior` v1/per_row/c0/per_draft) needing a
  manually measured prior per routed-expert count and disabling itself when
  none exists, so it is inactive on Qwen4-35B-A3B (8 experts; the only default
  is the 7-expert seat numbers) and gated to single-request greedy MTP (no
  DFlash2, no batching). Ours is already cost-aware (models C8 cycles vs
  expected accepted-token return) but self-tunes from committed acceptance
  history, is deterministic, and is robust to the timing noise item 1's GPU
  validation just exposed in a cost/timing router. Not worth the prior burden.

Scoped, awaiting context or measurement windows (ranked order):

- **Item 15** drafter warmup + reasoning restore - scoped 2026-12-24, two real
  features, both deferred to a focused session: (a) warmup is net-new code -
  `PrewarmSnapshotPool` (engine.cpp:974) only pre-allocates pinned snapshot
  memory, there is no serve-path drafted-decode warmup (the bench warms the
  draft graph separately), so a startup dummy cycle must be added; (b) reasoning
  restore needs conversation state we do not keep - `reasoning_content` is parsed
  into `message->thought` only when the client sends it (openai_chat.cpp:288-297)
  and our serve is stateless per request (the continuation cache is a token-prefix
  KV cache, not conversation-aware), so matching Super Roc needs a server-side
  reasoning store or cache-integrated re-injection - a design decision.
- **Item 11** ROUND_OVERLAP: our lookup reads are synchronous in DecodeStep;
  overlap needs threading changes - measure first.
- **Item 4** in-prompt checkpoint grid: medium engine surgery (one-pass long
  prompts + turn-2 reuse); gates: continuation parity + soak.
- **Items 2, 5, 6, 7, 8**: kernel ports / new files. Item 2 needs their
  head-compact512.gguf (1.76 GB, HF kingjones777) plus a loader/kernel path;
  5/6/7/8 need GPU measurement windows and the ROCm-version check first
  (their 10.2 register-vs-scratch regressions).