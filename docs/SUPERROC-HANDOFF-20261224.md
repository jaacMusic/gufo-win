# Super Roc borrow-list — next-session handoff (2026-12-24)

Cold-start record for the Super Roc review-and-borrow work. The findings and
ranked rationale live in [SUPERROC-REVIEW.md](SUPERROC-REVIEW.md); this file is
the *what-to-do-next* playbook so a fresh session can continue without re-deriving
anything. Source repo: `kingjones30/superroc` @ `a382cd80` (2026-12-21, v0.26.9,
MIT), a fork of Gufo v0.19.0 — same lineage as this engine, so its unique parts
are diff-able. Clone for reference: `%TEMP%\opencode\superroc`.

## Where things stand

Work is on `main` (the old `verify-row-invariance` branch is merged and gone),
11 commits ahead of `origin/main`, **nothing pushed** (push/PR decision is
pending with the user — see Loose ends). Author `jaacMusic`.

### Landed (code complete, checked, committed)

| Item | Commit | What |
| --- | --- | --- |
| Review | `a6baf689f` | `docs/SUPERROC-REVIEW.md` (ranked findings) + `REVIEW-SOURCES.md` row |
| 12 disk-cache build guard | `266f089dc` | `inference_backend.cpp`: the three compatibility-identity builders bump schema to `gufo-text-continuation-v3` and append `build=<GUFO_VERSION>`, so a cache entry written by a different build is a deterministic cold miss (was: silently reused). Identity covers Flash-Next, Qwen4-35B-A3B and Qwen3.8-27B; Muse Glimmer has no disk identity (out of scope). |
| 13 kernel-resource CI gate | `3b3984713` | `tools/ci/check-kernel-resources.py` (ported from Super Roc; parses Linux ELF `.hip_fatbin`, gates scratch/VGPR/spill vs a committed baseline) + a `TESTING.md` note. **Baseline JSON not generated yet** — needs a Linux build (Loose ends). |
| 3 adaptive copy-width | `a04219d6f` | `qwen38_flash_next/copy_width.hpp` + engine wiring + CPU test: `GUFO_WIDE_SPAN` is now an adaptive ceiling; the wide copy-verify span climbs 8→15→31→63→ceiling only after fully-accepted copy runs and resets on a miss. |
| 1 timed drafter routing | `5dd0aaa80` + `ca4e3cb20` + `ba03447ec` (+ docs `30582fb2e`/`854fb295c`) | Ported `timed_router.hpp` (CPU-tested policy), wired an engine tap gated behind `ModelOptions::timed_routing` (default off), and exposed it as `--speculative timed` for Qwen4. Both drafters resident; solo greedy cycles are routed MTP↔DFlash2 by measured elapsed-per-accepted-draft. **GPU-validated 2026-12-24** — `61e79db28` PASS, recorded in SUPERROC-REVIEW.md and §1 below. |
| 15 scope correction | `949e01f21` | Corrected the review doc: item 15 is *not* small — warmup is net-new, reasoning restore needs conversation state. |

Items **10** (PLE/n-gram host residency) was evaluated and deliberately **not**
implemented (the tuned fault-limited gather path is already fast; residency adds
~15 s load for an unproven win — measure first).

## Pending steps, in priority order (items 1 and 4 are done records)

### 1. Item 1 — GPU validation: DONE (2026-12-24, re-confirmed 2026-12-25)

`61e79db28` validated it with `tools/models/qwen4_35b_a3b/timed_probe.py`
(**Qwen4-35B-A3B weights only, NEVER Flash-Next weights, ONE engine process at
a time**); PASS recorded in [SUPERROC-REVIEW.md](SUPERROC-REVIEW.md):
cross-arm completions byte-identical to the MTP-only arm — row-invariance
holds, the router picks the drafter and the target verifies — and the router
engaged (`timed drafter routing decided: dflash_faster`). Throughput was even
at 512 tokens (87 vs 88 tok/s) but lower on a 153-token prompt (46 vs 79):
the router locked onto DFlash2 at 10% acceptance and short generations leave
no room for the NeedsTrial re-trial — a cost-router limit on short workloads,
not a correctness bug.

2026-12-25 re-confirm (post-`d83ad8a3b` build): flag-off greedy determinism
holds (same raw request twice, byte-identical, ~60 tok/s). The 12/18
`release-baseline` binary now diverges from current builds because `7d132fcfd`
(#2237) changed reduction order — **cross-build bit-identity is not a valid
gate**; cross-arm identity within one build (what `timed_probe.py` checks) is.

Re-run shape — models `%USERPROFILE%\models\qwen4-35b-a3b` (UD-Q4_K_XL 2
shards + `MTP\mtp-Qwen4-35B-A3B-Q5_K.gguf`) and
`%USERPROFILE%\models\qwen4-35b-a3b\DFLASH\Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf`
(a `dflash2-Qwen4-35B-A3B-Q8_0.gguf` sibling sits beside it; the older
`models\qwen4-35b-a3b-dflash2\` path written here previously does not exist);
invocation `--speculative timed --mtp-model <mtp> --dflash-model <dflash2>
--min-draft-tokens 1` (serve.cpp validation requires all three).

### 2. Item 15 — drafter warmup + reasoning restore (scoped, focused session)
Two independent pieces, **not** small (see `949e01f21`):
- **Part A — warmup is net-new code.** The engine's only warmup is
  `PrewarmSnapshotPool()` (`engine.cpp:974`, called `:416`) which pre-allocates
  pinned host-memory blocks for the snapshot pool; it does **not** warm the drafted
  decode path (HIP graph capture / kernel compile). There is **no** serve-path
  warmup (grep `warmup`/`prewarm` in `src/cli/serve` = zero). The bench warms the
  draft graph separately (`mtp_costs.hpp` comment). To match Super Roc, add a dummy
  drafted-decode cycle at startup before the port opens so the first real request
  doesn't pay graph capture.
- **Part B — reasoning restore needs conversation state we don't have.**
  `reasoning_content` is parsed into `message->thought` only when the client sends
  it (`openai_chat.cpp:288-297`). Our serve is **stateless per request** (the client
  replays full history; the continuation cache is a token-prefix KV cache, not
  conversation-aware). Super Roc restores *its own* reasoning into replayed
  assistant turns because it keeps that state. Matching it needs a server-side store
  of generated reasoning keyed across turns (or cache-integrated re-injection) — a
  design decision, not an edit.
- Do Part A and Part B as separate decisions; Part A is the bounded one.

### 3. Item 14 — serving hardening audit (audit first, then fix gaps)
Compare our HTTP serving against Super Roc's hardening and fix what's missing.
Audit surface: HTTP header/body read **deadlines + size caps**, **constant-time**
API-key comparison, **checked HIP kernel launches** (return codes), and GGUF
reader / config / weight-binder **validation**. We already have
`--max-pending-per-client` + 429 backpressure. Produce findings, then port the gaps
as small commits. Reference: Super Roc `src/cli/serve/http_server.cpp` and the
hardening notes in the review doc.

### 4. Item 9 — SPEC_CTRL cost-based draft-length controller: DONE (keep ours)

Evaluated in `e38465edf` — **not adopted**. Super Roc's `SUPERROC_SPEC_CTRL=1`
sets each round's draft length from measured verify and draft costs (vs our
acceptance-history width policy in `qwen38_flash_next/mtp_policy.hpp` +
`mtp_costs.hpp`). On Qwen4 their controller leaves the draft length unchanged;
the measured value is on Flash-Next's tuned tier (72–80.8 vs family 65.6–67.8
tok/s). Our policy stays; do not port.

### 5. Items 2/5/6/7/8 — kernel ports (need a GPU window + ROCm-version check)
These are the highest-ceiling items but need dedicated GPU measurement windows.
**Before any kernel port:** check our TheRock ROCm version against Super Roc's
ROCm 10.2 register-vs-scratch regressions (their FP4 prompt GEMM was −22% on
10.2 until buffers moved back to registers; qwen4exp −8-9%). We have
`build/release-rock102` to test against. Pitfalls from their `PERFORMANCE.md`:
32 MB MALL timing trap (size working sets like the model, not one shape),
`__builtin_nontemporal_load` costs >half bandwidth on streaming kernels, first pass
over freshly uploaded weights runs up to 10× slow.
- **Item 2 — compact MTP head**: needs the HF file `head-compact512.gguf`
  (1.76 GB, `kingjones777`) downloaded first, then loader + a kernel path that
  ranks prefix rows and scores the best K exactly (target verifies, so replies are
  unchanged). `SUPERROC_FN_COMPACT_HEAD`/`COMPACT_K` (default 1024).
- **Item 5 — stock K-quant matrix-core kernels** (`KQ_EXPERTS`/`KQ_DENSE` + `HC_Q8`):
  F16 matrix-core kernels for routed experts + dense projections on **stock K-quant
  files** — this is our actual `UD-Q4_K_XL` case, so it's the most relevant port.
- **Items 6/7/8 — Glimmer**: fp16 KV copy for decode (+7-13% long-ctx), split-K
  decode attention + register-weight prompt GEMM fused with SwiGLU+post-norm
  (~+20% prompt), cross-session batched decode (only if multi-user Muse becomes a
  goal; we serve Muse single-session). Reference: Super Roc `src/models/glimmer/hip/`.

### 6. Deferred / not recommended
- **Item 10** (PLE/n-gram host residency): deferred — measure resident-vs-file
  gather latency before implementing.
- **Tier 4** (ROCmFP4 format + `superroc-quant` quantizer): **DEFERRED — needs a
  fresh go-ahead** before implementing. They publish ready GGUFs on HF, but loading
  type 100/101 + spill-free dense kernels is a big lift.
- **Not recommended**: expert-count/overlay levers (change model behaviour — a
  product decision), Anthropic API, Lemonade, subagents, unsupported model families.

## Loose ends (need a user decision)

1. **Push / PR**: `main` holds 11 unpushed commits (2026-12-25). Decide
   whether to push and/or open a PR. Do **not** push unless asked.
2. **Item 13 baseline**: `tools/ci/kernel-resources.json` must be generated on a
   **Linux ELF** build (`--write-baseline`); the script parses ELF, not Windows PE,
   so it cannot be produced on this host. Until then the kernel-resource CI gate is
   written but not live.

## House rules and environment (apply to every step above)

- **Builds**: targeted only — `cmake --build --preset gpu-test --target <t>`. A full
  `cmake --build` is blocked by a **pre-existing broken `ssm_ops_test.cpp`** (not our
  change). Expect only pre-existing warnings (`dspark_sampler.hpp:75` logit_bias,
  `prompt.cpp` tool_call_id, `bench.cpp` vision_model_path).
- **Tests**: `ctest --preset gpu-full -R <regex>`. Prepend `build\gpu-test` to
  `$env:PATH` before running test exes or you get `0xc0000135` (DLL not found).
- **Before committing C++**: `python tools/ci/check-format.py --fix` then re-run
  until PASS. **Before committing docs**: `check-docs.py`. The pre-commit hook runs
  `check-local-paths.py`.
- **Commits**: single-line Conventional Commits, author `jaacMusic`. **Never push
  unless asked.**
- **No personal paths or build logs in committed files** — use `%TEMP%` /
  `%USERPROFILE%` placeholders.
- **Preserve unrelated user work**; stage only task-owned paths.
- **ONE engine process at a time** (weights don't fit twice in the 96 GB carve).
  git writes progress to stderr; `NativeCommandError` noise is harmless.
- Model scope for any GPU work: **Qwen4-35B-A3B only, NEVER Flash-Next weights.**