# Agent handoff 2026-12-04: code review findings, fixes and the remaining levers

**Status: open.** A whole-tree review of performance and correctness. Nothing in
this document is implemented yet. Read it top to bottom in a fresh session before
touching code; items are ordered so that the cheap, provable fixes land before any
benchmark work.

Base commit: `a3f75f50` (`fix(tools): port upstream serving benchmark …`).

Working tree also contains the loop-adapter WIP (see "Uncommitted state" below).
That WIP is **not** part of this review's fixes — it belongs to whoever is driving
the looped-core work.

## Why the review found what it found

The GPU decode step already reads 6334 MB per AR token at 248.4 GB/s, i.e. **99% of
the measured gfx1151 ceiling (~250 GB/s, `tools/bench/gfx1151_peak.hip`)**, at
25.5 ms/token (39.3 t/s, depth 0). That arithmetic is recorded in the
"Decode byte budget" section of `docs/PORT-CANDIDATES-202611.md` and it means:
total headroom for non-bandwidth work in a token is 0.16 ms = **0.6%**. So this
review did not chase launch/sequencing micro-optimizations, and neither should the
next session. The only real levers are fewer bytes per token, more accepted tokens
per read, fewer serial steps per request, and host memory. Everything below is
ranked against that.

## Work items

### A1. Drain pinned inputs when a prefill MTP draft fails (bug, one line)

`Executor::Forward` sets `pinned_inputs.completed = true` at
`src/models/qwen38_flash_next/kernels/rocm/executor.cpp:4013`, then calls
`MtpForward` for the prefill draft at `:4030`. `MtpForward` (`:5359`) writes pinned
`tokens_host_` (`:5409`) and `control_host_` (`:5410`–`:5414`), launches work at
`:5447`, and returns false at `:5448`/`:5454` with **no guard of its own**. Because
`completed` is already true, the `PinnedInputGuard` at `:3846`–`:3862` skips its
drain, so the next request's `std::copy` into pinned rows at `:3869` can race the
failed draft's still-pending graph (reachable with `Tuning::flag_waits`, where a
draft step waits on a done flag instead of synchronizing the stream).

Fix: move `pinned_inputs.completed = true;` from `:4013` to after the MTP block,
i.e. immediately before `return true;` at `:4034`. Keep the logits copy and
`verify_candidates_ready_` where they are. This is the same class of bug the
ported P22 (#1596) fixed for the main forward — one call site short.

Test: `tests/models/qwen38_flash_next/session_test.cpp` is the natural place, but
it has no case that fails a draft. Do not invent one just for this; the fix is a
statement move and reviewable without a new test.

### A2. Register the three orphaned oracles (coverage)

`tests/models/qwen38_flash_next/prompt_lookup_test.cpp`,
`tests/models/qwen38_flash_next/iq_experts_ops_test.cpp` and
`tests/core/ggml_block_layout_parity_test.cpp` exist on disk with `main()` and
checks, and appear in **no** CMake file. `tests/pool_test.c` is in the same state
(and `src/core/pool.c` has no other coverage).

`docs/models/qwen3.8-flash-next/README.md:12` already advertises
`qwen38_flash_next_iq_experts_ops_test` as a check that CMake never creates.

Fix in `tests/models/qwen38_flash_next/CMakeLists.txt`:

```
add_qwen38_flash_next_test(prompt_lookup gufo_qwen38_flash_next "cpu")
```

and add `iq_experts_ops` to the `foreach(name IN ITEMS …)` list at lines 27–31 so
it inherits `hip;gpu;gfx1151`. `ggml_block_layout_parity_test.cpp` belongs to
`tests/core` — register it where the other `ggml_*` parity tests are registered.
Leave `pool_test.c` alone unless you are already changing `pool.c`.

Note: P23's own ledger entry says `prompt_lookup_test.cpp` was never registered,
which is why the ported #1601 prompt-lookup fix has never been exercised. That is
the strongest argument for this item.

Gate: configure `gpu-test`, build only the affected targets, run
`ctest --preset gpu-full -R '^qwen38_flash_next\.(prompt_lookup|iq_experts_ops)$' --output-on-failure`.
If a target has never compiled, expect real failures — that is the point.

### A3. Call the dead check in the PR contract (bug, one line)

`TestChatUsageReportsReasoningTokens()` at `tests/cli/openai_chat_test.cpp:1977` is
defined and never called; `main()` at `:1996` calls the other 20 `Test*` functions.
The file is in the hosted PR suite (`cmake/Checks.cmake:6`), so
`completion_tokens_details.reasoning_tokens` is asserted nowhere.

Fix: call it from `main()`, in the order it reads best.

### A4. Decide `ForwardWide` (dead code, needs a call)

Declared `executor.hpp:293`, defined `batch.cpp:831`, **zero callers** in `src/`
(the only other matches are comments at `executor.cpp:4568`). It is unreachable
today and has no loop path.

This is a judgement call, not a mechanical fix: either delete it (it is free to
delete — nothing calls it) or wire it into the wide-verify path. Do not leave it
in the "declared but unused" state another release. Ask before deleting.

### A5. Stop publishing scratch output (repo hygiene)

- `haiku_base.txt` is **tracked** and is a model-load bench log (`[Model Load]:
  69.05 s` + scratch text). It slipped in under the ignore rule
  `.gitignore:123 haiku_*.txt`. Delete it.
- These exist at the root, are untracked, are **not** ignored, and contain
  personal absolute paths: `bench_out.txt`, `bench_output.txt`, `bench_help.txt`,
  `chat.txt`, `env.txt`, `health.txt`, `new_haiku.txt`, `new_haiku_err.txt`,
  `output.txt`, `serve.log.txt`, `serve_err.txt`, `serve_out.txt`, `targets.txt`.
  `.gitignore:64,125-128` only covers `/build-log*.txt`, `/build_log.txt`,
  `/build_out.txt`, `/log.txt`, `/out.txt`.
- Consequence: one `git add -A` or a flake build (which includes tracked files)
  publishes them, and `tools/ci/check-local-paths.py` then rejects the push only
  after the content is already staged. Add the real scratch names to
  `.gitignore` with a leading `/` each.

Do not write any of those paths into a doc or commit message.

### A6. Format check currently fails

`nix shell --inputs-from . nixpkgs#clang-tools -c python3 tools/ci/check-format.py`
fails on `tests/cli/openai_chat_test.cpp:551-555` and `:569` (mis-wrapped string
concatenation in `Request(...)`). Run with `--fix`, then rerun the check. Note the
checker only covers `.cpp/.h/.hpp` under `src/` and `tests/` and skips three
directories by policy (`check-format.py:14-18,24`), so `.hip` and `.c` files are
unformatted by design.

Missing trailing newlines (`loop_adapter.cpp`, `loop_adapter.hpp`,
`loop_adapter_test.cpp`, `attn.hip`, `pool_test.c`, …) are cosmetic — skip unless
you are editing those files anyway.

## Performance: what is left, in payoff order

1. **Try `--draft-tokens 5` before writing any code.** Acceptance is a≈0.63–0.66,
   so the 7-draft default yields 1.60 accepted of 2.60 tokens/step while the
   asymptote is 1.94, at ~2 ms per extra draft row. The optimum is near L≈5; 7 is
   past it. This is a flag, not a code change, and it is the cheapest real win
   available. Measure with the standard MTP decode shape
   (`gufo bench -p 2048 -n 128 -d 0,8192,32768,131072 -r 2`), one engine at a time.
2. **Batched decode windows** (open item 1 in `docs/LINUX-PERF-PORT.md:3554`).
   Concurrent sessions run serial today and lose ~3% aggregate. Blocked on the
   batch/serial numeric mismatch (`session_test --batch-only`, 1e-2 by layer 24).
   Needs the reduction order fixed by `(n_in, n_out)` alone plus Philox keyed on
   `(seed, position)`. Largest payoff for the real workload, largest effort.
   Quality gate is the teacher-forced `--logit-eval` per-row logit hash, not a
   throughput number.
3. **Prompt-prefix sharing (bubo leader/follower capture, in-pass boundary
   capture)** — `docs/AGENT-SESSION.md` items 6 and 7. The agent-session gap is
   prompt reuse, not kernels.
4. **LM head bytes: 682 MB/token, 10.8% of the read.** Every token runs a
   ~248k-row GEMV over `output.weight`; `DistributionFromTop` trims rows on the
   host only and `ScreenHead` covers the draft head only. P8 (kept-row gather) or
   P18 (2-bit sketch head) is the only remaining *bytes* lever that does not spend
   model quality. See `docs/PORT-CANDIDATES-202611.md`.
5. **Expert-skip inside `MoeBatch`** — the documented shortcut at
   `executor.cpp:3220` ("MoeBatch's own router keeps every expert"). Only pays
   once item 2 lands; do not do it standalone.

Loop-adapter functional gap worth knowing before planning any serving work:
`ForwardBatch`/`ForwardBatchImpl` reject looped models ("batched decode does not
support the loop adapter"), and `ForwardWide` has no loop path. So every
concurrent looped session is serial by construction. Recorded in
`docs/LOOP-ADAPTER-REVIEW.md` as an open limit.

## Do not do (closed by measurement)

- Launch/sequencing micro-optimizations: P14/P15/P17 are bounded by the 0.6%
  non-bandwidth headroom.
- Fusing GLU into the wide pair path (llama.cpp #31188): prefill-only, single
  digits, unmeasured, inside the same closed budget.
- Router F32→Q8 (~1%, below the bar), padded SSM rows, non-temporal GDN stores
  (−1.6%), 0.75 lone gate (−0.32%), batched `ScreenRows` head (C4 206.95→202.13),
  full selector scratch (−8% pp d128K), W8A8 tail, gate/up paired-wave rewrite.
  All already measured and rejected — see `docs/PORT-CANDIDATES-202611.md`.
- Upstream sweep: the 2026-12-03 sweep (`f816a9bf..a23fa635`, 24 commits) yielded
  only the already-ported P22/P23. Do not re-run it without a new upstream range.
- `#1608` I4R128 rotated 4-bit experts: a new quant format, ~1.9k lines. Only
  worth it if the user moves to that checkpoint.
- Host `-O2`→`-O3` / fast-math for `qwen38_flash_next`: host code is under 1% of a
  decode step and fast-math risks the logit-eval gate.
- `per_layer_token_embd` (26.8 GiB of the 103.69 GiB) is read 24 rows at a time,
  so it costs memory residency, not bandwidth. Only relevant to the "second engine
  instance will not start" problem, not to speed.

## Uncommitted state at handoff

Do not fold these into the fixes above; they are another session's work.

- `loop_cat`/`loop_delta` now alias `gate_e`/`xn` in `Executor::Create`
  (`executor.cpp:~692`). **Verified safe**: every loop use ends by `:4426`, before
  `run_layer(16 + step)` at `:4430`; `xn` is an exact `T*hc_dim` fit; `loop_cat`
  also overlays `up_e`, `down_e`, `qkvz`, `hc_gate`, all dead at that point.
  Remaining task: reword the comment. It justifies the alias by arena size
  ("the stage … covers") when the real invariant is *no stage buffer is live
  across a layer boundary*. State the invariant, not the arithmetic.
- `PinnedInputGuard` drain on failure (`executor.cpp:3846`), P22 port.
- `Session::AppendLookup` indexed-history split in `engine.cpp:~1346`, P23 port.
- Loop-adapter sidecar tolerance (`loop_adapter.cpp`) and its test.
- `openai_chat.cpp` streaming tool-call provisional holdback (`InCodeSpan`,
  `Held(bool final)`) — `pending_` stays bounded by `erase(0, ready)`, so this is
  not a per-token rescan and needs no performance work.
- `mtp_costs.hpp` comment realignment only.

## Verification commands

```
tasklist /fi "imagename eq gufo.exe"          # must be empty before any bench
nix develop -c cmake --preset gpu-test
nix develop -c cmake --build --preset gpu-test --target <target>
nix develop -c ctest --preset gpu-full -R '^<test-name>$' --output-on-failure
nix shell --inputs-from . nixpkgs#clang-tools -c python3 tools/ci/check-format.py
```

Quality is the teacher-forced `--logit-eval` per-row logit hash plus greedy token
identity. A missing-model skip is not a pass. Run one engine at a time; a second
copy fails to allocate the expert weights in unified memory.
