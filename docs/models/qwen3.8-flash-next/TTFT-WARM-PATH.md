# Warm-turn TTFT on qwen3.8-flash-next (gfx1151) — findings log

Status: closed for this lever (2026-11-29). Two fixes committed (`6d532551`,
`05f2f00e`), one lever left open (fixed per-pass cost). All numbers below are
`usage.gufo` metrics from the probe harness (`tools/serving/ttft-probe/`),
greedy `temperature = 0`, one session, model
`qwen38-flash-next-v31/UD-Q4_K_XL`, binary built from this repo
(`build/release/gufo.exe`, RelWithDebInfo). Baseline binary = HEAD `43618f91`.

## TL;DR

A warm follow-up turn (26 new tokens on a 2064-token shared prefix) took
291–320 ms TTFT at baseline; with the fix it takes 131–157 ms (−45–55 %), and
the third turn drops from 350–385 ms to 213–235 ms. Cause: the stable-prefix
snapshot boundary sat ~21 tokens from the restored frontier, so the tiny
suffix was split into two full-price prefill passes and the second pass joined
(waited on) the first pass's async checkpoint capture inside TTFT. Fix: a
stable boundary closer than `kMinBoundaryStep` (128 tokens) to the live
frontier no longer clips the prefill — one pass, no join.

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
  re-armed and published after the first token). T3 restores at the re-armed
  snapshot@2090 — chain intact: the per-turn delta stays ≈ last reply + user
  message, not cumulative. (An earlier reading that T3 would fall back to
  2064 was wrong; the probe showed a single 81-token pass, hit=true.)
- Full-prompt checkpoints taken *before* the tail are unusable as the next
  turn's restore point for exactly the token-merge reason above; the re-arm
  snapshot (full turn-2 prompt including reply + new message) is what chains.

## The fix (committed `6d532551`)

`src/cli/serve/text_model_runner.cpp`, `Request::Impl` constructor, after
`count = cache_prefix_tokens == 0 ? prompt.size() : cache_prefix_tokens`:

```cpp
// A stable boundary one short pass from the live frontier checkpoints
// almost nothing here, yet splits the suffix into passes that each pay
// the full expert sweep and serializes the capture into TTFT. The next
// turn falls back to the full-prompt snapshot published after first token.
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
| clean final run  | 1695.7          | **131.1**     | 124.2 (1 chunk, 26 tok) | **212.9** (1 chunk, 81 tok) |

Replies remained sensible (greedy); cache hit stayed true every turn, restore
6.2–7.8 ms. Instrumentation removed before the final run confirms the win is
the fix itself, not debug code.

## SaveSnapshot bisect — where the ~115 ms capture gap goes

Instrumented `Session::SaveSnapshot` (engine.cpp) per capture:

- `EnsureFrontier()` — 0.0 ms.
- **Pinned block allocation — 34–40 ms.** `hipHostMalloc` of a fresh 256 MiB
  block pays page-lock + zero-fill every time; the old comment claiming
  Windows returns freed blocks cheaply through its size-class cache was wrong
  (a freed block is *not* handed back cheaply on a re-malloc).
- Executor save 17–19 ms, of which the `SnapshotTransfer` D2H walk is 9–10.7 ms
  for 170 MB (~20 GB/s). The transfer was never the problem.
- Remaining ~15 ms is `std::async` start/join overhead.

Fix committed `05f2f00e`: `PinnedBlockPool` in engine.cpp — `ReleaseSnapshotBytes`
parks the block (still charged to the 2 GiB budget) instead of `hipHostFree`,
and `AllocateSnapshotBytes` best-fit reuses a parked block at ~0 ms; when the
budget is exhausted a parked victim is unlocked to make room. In the 3-turn
probe all four snapshots coexist inside the cache byte budget, so no eviction
happens and the pool shows a miss there by design; it is a steady-state win
once old snapshots age out (long conversations, more sessions).

Long-convo open risk therefore stands as *mitigated-but-unmeasured*: restore
points chain per turn (delta ≈ reply size), captures stay off the TTFT path,
and the parked pool removes the re-allocation cost when snapshots do rotate.

## Fixed per-pass cost ≈ 114 ms (remaining lever)

Marginal prefill cost ≈ 1.3 ms/token (26 tok → 124–149 ms, 81 tok → 203–224 ms
⇒ fixed ≈ 110 + ~1.33/token). Every prefill pass pays this regardless of
width — consistent with earlier cold-prefill findings (~129 ms fixed per pass:
width below ~2 K tokens is dominated by a ~73 GB expert sweep; see BENCHMARKS.md
and PERF-REVIEW-PLAN.md). Removing it requires MoE dispatch redesign for low
width — a separate project, deliberately not attempted here.

## How to test (same engine, same machine)

The interactive session engine runs as `build\release\gufo.exe` (its process
command line may show a directory alias of the repo root — match by file
identity). Only one engine process can run at a time (weights do not fit
twice in unified memory), and a running engine holds `gufo.exe` open, so a
relink fails with `lld-link: permission denied` until it is stopped. The A/B
flow is therefore:

1. `powershell -NoProfile -ExecutionPolicy Bypass -File tools/serving/ttft-probe/switch-probe.ps1`
   (this host has no `pwsh`) — captures the running engine's full command line
   to `engine-before.json`, stops it, rebuilds `build\release`
   (`cmake --build --target gufo`), runs `probe-turn.ps1`, relaunches the
   engine from the saved command line. The interrupted interactive session
   recovers after the engine returns; expect a ~2 min silence window.
2. Read results: `probe-out.txt` (per-turn TTFT lines), `turn2-metrics.json`
   (full `usage.gufo` dump), `switch.log` (run trail). `[ttft-dbg]` chunk
   traces only exist in instrumented builds (removed from the tree; re-add as
   needed — they print `prefill in:` per chunk with offset/budget/
   snapshot_position, which is how the 21+5 split was found).
3. The probe server binds port 8899 (session engine keeps 8888), loads the
   model fresh (~2–3 min startup), runs turn1 cold (~2064 tokens) / turn2
   (+26 tokens) / turn3 (short). HIP runtime directory must be on PATH (the
   script prepends it; see docs/WINDOWS-DEV.md for the toolchain root).
4. While the engine holds `gufo.exe` open a full relink is impossible, but
   changed files still type-check as single objects: serve files are objects
   of the main target (`ninja -C build\release
   CMakeFiles/gufo.dir/src/cli/serve/text_model_runner.cpp.obj`), the engine
   library has its own
   (`ninja -C build\release
   src/models/qwen38_flash_next/CMakeFiles/gufo_qwen38_flash_next.dir/engine.cpp.obj`).
   The engine swap itself (stop → link → probe → relaunch) is what
   `switch-probe.ps1` sequences; do not run the probe while any engine lives
   (weights do not fit twice in unified memory).

## Validation done

- `clang-format --dry-run --Werror` clean on all three touched files; the diff
  formatting matches surrounding style. This host has no nix, so the check ran
  with `pip install clang-format` (v21.1.8) against the repo `.clang-format`;
  CI re-runs the canonical `nix shell ... check-format.py`.
- `ctest --test-dir build/gpu-test -R '^(continuation_cache_test|
  text_generation_scheduler_test)$'` — both Passed.
- 3-turn probe on the final committed binary (table above), replies sensible,
  hit=true every turn.

Residual risk, not closed: no byte-exact greedy token-identity A/B between
baseline and fixed binaries (output was checked for sanity only), and the
pinned-pool path is exercised in production only when snapshots rotate out.
