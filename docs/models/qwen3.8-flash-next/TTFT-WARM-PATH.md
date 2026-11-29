# Warm-turn TTFT on qwen3.8-flash-next (gfx1151) — findings log

Status: investigation in progress (2026-11-29). One fix in flight, two open
questions. All numbers below are `usage.gufo` metrics from the probe harness
(`tools/serving/ttft-probe/`), greedy `temperature = 0`, one session, model
`qwen38-flash-next-v31/UD-Q4_K_XL`, binary built from this repo
(`build/release/gufo.exe`, RelWithDebInfo). Baseline binary = HEAD `43618f91`.

## TL;DR

A warm follow-up turn (26 new tokens on a 2064-token shared prefix) took
291–320 ms TTFT at baseline; with the in-flight fix it takes 152–157 ms
(−45–48 %). Cause: the stable-prefix snapshot boundary sat ~21 tokens from
the restored frontier, so the tiny suffix was split into two full-price
prefill passes and the second pass joined (waited on) the first pass's async
checkpoint capture inside TTFT.

## Anatomy of a warm turn (baseline, from `usage.gufo`)

turn2 (26-token delta, restore frontier at 2064 tokens): `ttft_ms 291–320`
decomposes into

| component            | ms    | notes                                            |
|----------------------|-------|--------------------------------------------------|
| queue_ms             | 7–10  | scheduler admission                              |
| cache_restore_ms     | 6.7–9.7 | 171 MB snapshot H2D (~25 GB/s effective)       |
| prefill_ms           | 221.8 | 26 tokens in **2 chunks** (21 + 5)               |
| first decode         | ~15   | first token                                      |

The 21+5 split comes from `Request::Impl`: the constructor seeds
`snapshot_tokens` with the first `cache_prefix_tokens` tokens — for the
flash-next backend `prompt->stable_prefix_tokens` (`PrepareQwenPrompt` in
`src/cli/serve/inference_backend.cpp`; DeepSeek computes the analogous value
near `PreparePrompt`). `Request::Prefill` clips every chunk at
`snapshot_position` and, on reaching it, starts a full-prompt checkpoint
capture; the *next* `Prefill` call begins with `CapturePromptSnapshot()`
(wait = true), so chunk 2 (5 tokens) pays the whole capture: `cache_snapshot_ms`
≈ 129 ms for a ~344 MB own-boundary capture (host + executor state, all KV
rows, both recurrent states).

turn1 (cold) instead pays: chunk(2064) + join(capture@2064 ≈ 99–135 ms) +
chunk(5) → TTFT 1637–1809 ms.

## Why the stable prefix is 2064 and not the full prompt

The chat prompt tail (`<|im_start|>assistant\n` marker, ≈ 5 tokens) is not
token-stable across turns: retokenizing the conversation with the assistant
reply *continuing* merges token boundaries, so turn1's full prompt (2069
tokens) is not a token prefix of turn2's prompt (common prefix 2068). The
stable prefix (2064) is. Consequences, measured:

- Baseline chain: T1 captures@2064 → T2 restores@2064, captures@2085 (own
  boundary) → T3 restores@2085 (57-token pass = one pass).
- With the fix, warm turns publish no mid-prompt capture (fallback capture is
  re-armed and published after the first token). T3 restores@2064 instead and
  pays one 81-token pass — still faster than baseline T3 (232–241 vs 350–385).
- Full-prompt checkpoints are unusable as the next turn's restore point for
  exactly the token-merge reason above.

## The fix (in flight, uncommitted)

`src/cli/serve/text_model_runner.cpp`, `Request::Impl` constructor, after
`count = cache_prefix_tokens == 0 ? prompt.size() : cache_prefix_tokens`:

```cpp
// A stable boundary one short pass from the live frontier checkpoints
// almost nothing here, yet splits the suffix into passes that each pay
// the full expert sweep and serializes the capture into TTFT. The next
turn falls back to the full-prompt snapshot published after first token.
if (count < prefill_offset + kMinBoundaryStep)
  count = prompt.size();
```

`kMinBoundaryStep` = 128, the same rationale the constructor already applies
to shared boundaries (`erase_if` keeping boundaries ≥ 128 from prompt edges).

Attempted broader variant (also skip a boundary within 128 of the *prompt
end*): **broke warm hits** — turn1 lost its capture@2064 and turn2 became a
full 2090-token re-prefill (`miss=prefix_changed`). Reverted. The frontier
condition alone is the whole fix.

### Probe results

| run              | turn1 cold TTFT | turn2 TTFT    | turn2 prefill        | turn3 TTFT |
|------------------|-----------------|---------------|----------------------|------------|
| baseline HEAD    | 1637–1809       | 291–320       | 221.8 (2 chunks)     | 350–385    |
| fix run 1        | 1715            | **152.1**     | 143.6 (1 chunk)      | **241.0**  |
| fix run 2        | 1772            | **157.4**     | 149.5 (1 chunk)      | **232.2**  |
| fix run 3        | 2845 (noise)    | 218.8         | 208.4                | 235.3      |

Replies remained sensible (greedy); cache hit stays true every turn.

**Open risk (long conversations):** with no mid-prompt captures, the restore
point is pinned at the last stable-prefix capture and the per-turn delta grows
by roughly reply size each turn. Not yet quantized beyond 3 turns. Candidate
mitigations (neither validated): capture at the stable prefix asynchronously
while the tail-chunk compute runs (the join-before-mutate rule in
`StartPromptSnapshot` exists because recurrent state updates in place), or
make the capture cheap enough that the join stops mattering (see below — the
transfer already is cheap).

## Fixed per-pass cost ≈ 114 ms

Marginal prefill cost ≈ 1.3 ms/token (26 tok → 143.6 ms, 81 tok → 222.6 ms ⇒
fixed ≈ 114 + 1.33/token). Every prefill pass pays this regardless of width —
consistent with earlier cold-prefill findings (~129 ms fixed per pass: width
below ~2 K tokens is dominated by a ~73 GB expert sweep; see BENCHMARKS.md and
PERF-REVIEW-PLAN.md). This is the next big lever: profile one small pass with
`tools/prof/prof.py`.

## Capture latency is NOT the D2H copy

Instrumented `src/core/hip/snapshot_transfer.hpp` directly: a 170 MB capture
copies in **8.6–11.0 ms total (~20 GB/s)**; enqueue 0.1 ms; per-Copy
`hipStreamSynchronize` sums to the same total (linear walk is fine). Yet
`cache_snapshot_ms` is 59–135 ms ⇒ **~115 ms is spent inside
`Session::SaveSnapshot` outside the transfer** — candidates: `EnsureFrontier()`,
pinned-block allocation/eviction, `std::async` start latency. Not yet
bisected. This is the second lever: if that gap goes away, a mid-prompt
capture join costs ~10 ms and the long-convo risk above becomes cheap to fix.

## How to test (same engine, same machine)

The interactive session engine runs as `build\release\gufo.exe` (its process
command line may show a directory alias of the repo root — match by file
identity). Only one engine process can run at a time (weights do not fit
twice in unified memory), and a running engine holds `gufo.exe` open, so a
relink fails with `lld-link: permission denied` until it is stopped. The A/B
flow is therefore:

1. `pwsh tools/serving/ttft-probe/switch-probe.ps1 -Root <repo-root>` —
   captures the running engine's full command line to `engine-before.json`,
   stops it, rebuilds `build\release` (`cmake --build --target gufo`), runs
   `probe-turn.ps1`, relaunches the engine from the saved command line. The
   interrupted interactive session recovers after the engine returns; expect
   a ~2 min silence window.
2. Read results: `probe-out.txt` (per-turn TTFT lines), `turn2-metrics.json`
   (full `usage.gufo` dump), `serve-turn.err` (contains `[ttft-dbg]` chunk
   traces while the instrumentation is in the tree:
   `grep '[ttft-dbg]' serve-turn.err` shows `prefill in:` per chunk —
   offset/budget/snapshot_position — which is how the 21+5 split was found).
3. The probe server binds port 8899 (session engine keeps 8888), loads the
   model fresh (~2–3 min startup), runs turn1 cold (~2064 tokens) / turn2
   (+26 tokens) / turn3 (short). HIP runtime directory must be on PATH (the
   script prepends it; see docs/WINDOWS-DEV.md for the toolchain root).

## Instrumentation currently in the tree (REMOVE before committing the fix)

1. `src/cli/serve/text_model_runner.cpp` — `#include <cstdio>` + 3 `fprintf`
   `[ttft-dbg]` in `Request::Prefill` (in / clip / out).
2. `src/cli/serve/inference_backend.cpp` — `#include <cstdio>` + 1 `fprintf`
   (`[ttft-dbg] qfn prefill`, post-`ClampPrefillStep`).
3. `src/core/hip/snapshot_transfer.hpp` — debug counters + timing print in the
   destructor (bytes, D2H/H2D, enqueue/sync/total ms per capture).

## Validation still required before commit

- `nix shell --inputs-from . nixpkgs#clang-tools -c python3 tools/ci/check-format.py`
- Focused serve/cache tests (`ctest --preset gpu-full -R` serve/continuation
  tests) — a missing-model skip is not a quality pass.
- Greedy-output A/B (same prompt history, baseline vs fixed) to prove token
  identity, not just sanity.
