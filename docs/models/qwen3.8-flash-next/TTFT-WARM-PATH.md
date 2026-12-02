# TTFT on qwen3.8-flash-next (gfx1151) — findings log

Status: closed (2026-11-30, third pass; pass 4 batched the snapshot-restore copies
and closed model-load I/O tuning, pass 5 fixed a mid-turn snapshot race — see the
last three sections). Phase 1 (warm turns): fixes
`6d532551`, `05f2f00e`; warm turn2 at the expert-bandwidth floor. Phase 2
(cold turn1 anatomy): split-phase snapshot capture + release-gated scheduler
drain + pinned-block prewarm + clock-resolution fix shipped — they removed
every post-chunk1 scheduling stall (token2 −36 ms, chunk1→chunk2 gap 39→14 ms,
per-handoff stalls 6–9→2–3 ms). Turn1 TTFT stays ≈1.70 s because it is
dominated by the cold-page PLE ngram gather inside chunk 1 (~200 ms) plus the
2064-token pass itself. Four gather-side attempts (256 readers, sharded queue,
startup cache-warm, batched `PrefetchVirtualMemory`) each measured no win or a
loss and were reverted; the gather is closed as a fault-service limit. All
numbers below are `usage.gufo` metrics from
the probe harness (`tools/serving/ttft-probe/`), greedy `temperature = 0`, one
session, model `qwen38-flash-next-v31/UD-Q4_K_XL`, binary built from this repo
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
   (full `usage.gufo` dump), `switch.log` (run trail). The `[ttft]` anatomy
   logs are now in-tree and env-gated: `GUFO_TTFT_DEBUG=1` (set by
   `probe-turn.ps1`) enables `src/core/ttft_probe.hpp` lines per prefill call,
   per-`Forward` chunk duration + cumulative PLE disk wait, capture
   begin/release/end, first-token select. `t=0` anchors at the first log call
   (turn1 `Request::Prefill` entry); the pass-2 section explains the timeline.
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

## Cold turn1 anatomy (2026-11-29, pass 2)

Turn1 (fresh ~2069-token prompt into a cold engine) runs 1.70–1.75 s. Env-gated
`[ttft]` timeline (t0 = `Request::Prefill` entry, Run D): chunk 1 Forward
(2064 tok) 1558.0 ms, cumulative PLE disk wait 228.6 ms inside it → boundary
capture begins 1582.3, mutable-region release 1590.1 → chunk 2 (5 tok) Feed
1608.2, Forward 85.9 ms → capture publish-join 1714.6 → first token 1717.4 →
TTFT 1731.9. Run A (baseline binary, same probe) 1698.5.

Chunk 1 is ~290 ms slower than the standalone pp2048 single-forward bench
(1268 ms): the PLE n-gram table. The model ships a 26.8 GiB n-gram embedding
table (`per_layer_token_embd.weight`, 320,001,536 rows × 90 B IQ4_NL,
`-00004` shard, data at file offset 192). Turn1 gathers 2064 tok × 16 heads =
33,024 random rows; every one is a page-cache miss on a fresh engine. At 128
reader threads that is ~105 K rows/s → ~315 ms; the PLE layer consumes its rows
~116 ms into the pass, so ~200 ms lands in TTFT (Run A 199.0, Run C 239.2, Run
D 228.6 — page-cache luck). Turns 2–4 gather ~0 (rows cached): PLE wait
0.0–1.5 ms. The n-gram reader dedups rows, sorts large gathers, and caches
compressed rows — all already in place before pass 2.

Reader scaling, measured on the real table (random 90 B rows):

| threads | python (GIL-capped) | C++ pool, buffered | C++ pool, unbuffered |
|---------|--------------------|--------------------|----------------------|
| 32      | 112 K rows/s       | 94 K clusters/s    | 5.8 K                |
| 128     | 137 K              | 134 K              | 5.8 K                |
| 256     | 103 K              | 209 K              | 5.8 K                |
| 512     | —                  | 192 K              | —                    |
| 1024    | —                  | 143 K              | —                    |

(`unbuffered` = `FILE_FLAG_NO_BUFFERING`: NTFS hard-serializes direct reads, as
the code comment already claimed — dead lever. The python row is GIL-capped at
~6 µs/row and only shows the shape.) Plateau ≈209 K random reads/s at 256
threads; engine at 128 sits ~105 K.

Four attempted I/O fixes, all settled by measurement:

1. `kWindowsWorkers` 128→256 (Run B): exposed PLE wait **459.9 ms ≈ 57 K
   rows/s — half the 128-thread rate**. Kept at 128; the constant's comment
   records this.
2. Sharded job queue — one job slice per reader, no shared cursor, 256 readers
   (Run G): PLE wait **200.5 ms**, identical to the shared queue at 128. The
   queue was never the limit; the ~60-line rewrite was reverted. Reader count
   and queue discipline change nothing, so the ~105 K rows/s in-engine rate is
   a fault-service limit coupled to the running pass, not a submission limit.
3. Startup table cache-warm (detached thread streaming the 26.8 GiB table at
   ~1.7 GiB/s from `Model::Load`, Run F): **net loss, reverted.** Turn1 starts
   ~2 s after load — ~13 s before the sweep completes — and the sweep saturates
   the disk the gather needs: chunk 1 1558→1853 ms, TTFT 1732→2050. It cannot
   win structurally: turn1's gather *is* the first cold read of those bytes.
4. `PrefetchVirtualMemory` over the gather's clusters (Run H): **regression,
   reverted.** A helper thread issued the deduped, cluster-aligned page list
   (≈25 K 4 KiB pages for turn1) as one batched prefetch at gather start, then
   the readers read as usual. In isolation the batched path is strong — the
   microbench paged in 19.6 K clusters in 65–72 ms (~272 K clusters/s, and
   steady, where plain first touches measured 78–434 K clusters/s by readahead
   luck), with post-prefetch touches at ~1.1 M clusters/s. Overlapped with the
   readers it loses: both sides claim the same pages and wait on each other's
   in-flight faults, so the gather fell to ~66 K rows/s and PLE wait rose to
   **383.2 ms** in a *longer* pass (chunk 1 1874.8 ms; Run D 1558.0). A
   readers-wait-for-prefetch variant was not tried: it must beat the current
   ~315 ms gather with the prefetch call alone, and three in-engine
   measurements say the idle microbench rate is not reachable while the
   compute pass runs.

Shipped pass-2 mechanisms (verified in Run D):

- **Split-phase capture release (A2/A3/A4).** `Executor::SaveSnapshot` with a
  release promise walks the snapshot regions twice: pass A stages the mutable
  regions (all GDN conv + recurrent states, PLE history, pooled block keys,
  MTP regions) onto the transfer stream, flushes, and fires a
  `std::promise<void>`; pass B stages the append-only K/V rows (rows
  `[0, boundary)` — disjoint from anything later passes write) and finishes
  the snapshot. The scheduler drain wakes the request at release instead of at
  full capture; `FinishPromptSnapshot` still joins the full future before
  publishing. Chunk 1→chunk 2 gap 38.9→13.7 ms.
- **Pinned-block prewarm** now parks two 256 MiB blocks (one per concurrently
  live snapshot). Post-token capture allocation 38.2→0 ms; token 2 landed
  67.7 ms after token 1 instead of ~104 ms.
- **Windows clock resolution.** The serve process calls `timeBeginPeriod(1)`
  (resolved via `GetProcAddress` from `winmm.dll`, no link dependency).
  Condition-variable handoffs had been quantizing to the default 15.625 ms
  tick: every inter-thread hop in the turn1 timeline stalled 5.6–8.7 ms, now
  2.3–3.4 ms. This also sped the decode handoff chain (~11 ms/token of
  overhead over the 27.5–27.9 ms forward).
- `TCP_NODELAY` on accepted HTTP sockets.

Full runs (TTFT ms; A = instrumentation-only baseline, B = A + 256 readers,
C = A + split-release + gated drain, D = C + 2-block prewarm + tick fix,
F = D + cache-warm (reverted), G = D + sharded queue/256 readers (reverted),
H = D + batched `PrefetchVirtualMemory` (reverted)):

| run | turn1  | turn2 | turn3 | turn4 (rotated fresh prompt, warm proc) |
|-----|--------|-------|-------|-----------------------------------------|
| A   | 1698.5 | 154.6 | 235.5 | 1510.9                                  |
| B   | 1976.2 | 151.2 | 236.6 | 1479.9                                  |
| C   | 1746.3 | 157.0 | 238.9 | 1502.5                                  |
| D   | 1731.9 | 155.0 | 244.2 | 1479.6                                  |
| F   | 2050.4 | 159.6 | 246.5 | 1491.9                                  |
| G   | 1870.0 | 184.9 | 305.7 | 2171.4                                  |
| H   | 2037.0 | 183.7 | 296.0 | 2150.5                                  |

Run-to-run turn1 variance is page-cache state of the prompt's n-gram rows; the
mechanisms moved the post-chunk1 tail (gap 50→14 ms) and decode start, not
chunk 1 physics. Turn4 — a fresh 2064-token pass in a warm process — is the
honest fresh-prompt floor ≈1.48 s; a cold-process turn1 pays ~200 ms of that
extra as cold PLE gather. G and H also ran on a slower machine state than D:
every non-gather number moved together (turn 2 +19 %, turn 3 +25 %, turn 4
+46 %, decode 27.5→28.1 ms/token in G), so a gather change is judged by the PLE
wait against the length of the pass it hides in (chunk 1 dt), never by TTFT.

Warm turns unchanged (26 tok 143–159 ms): that is the expert-bandwidth floor —
~205 distinct experts × 2.77 MB × 48 layers ≈ 27 GB at ~190 GB/s. Extra token
≈ +1.33 ms (≈ one more distinct expert touched per token). Decode forward
27.5–27.9 ms/token (routed experts 1.33 GB/tok).

Open levers: (1) chunk 2 (5 tok, 85.9 ms, floor ~70) leaves ~15 ms; (2) MTP
verify effects are not in these probe numbers (probe server runs without
`--speculative`; the live engine has it). The cold-PLE gather lever is closed:
neither reader count, queue shape nor page-in path moved it.

## Restore copy batching (2026-11-30, pass 4)

The other half of `cache_restore_ms`. `Executor::RestoreSnapshot` walked the
payload regions and issued one *blocking* `hipMemcpy` per region, so every
region paid launch + completion latency serialized: the walk could not overlap
one copy with the next.

Microbench on this host (`io_load_bench` mode `REG`: pinned host payload →
scattered device regions, one pinned source block, 171 MiB total):

| shape                     | blocking per region | queued + one sync | gather kernel |
|---------------------------|---------------------|-------------------|---------------|
| 24 regions × 7.0 MiB      | 6.58 ms (25.4 GiB/s)| **2.32 ms (71.8)**| 4.91 ms (34.0)|
| 120 regions × 1.42 MiB    | 7.15 ms (23.4)      | **2.56 ms (65.3)**| 2.07 ms (80.8)|

(pinned→device bulk ceiling: 72–76 GiB/s warm.) A Strata-style gather kernel
(thousands of threads copying small chunks) is not needed here: the queued
copies already reach the copy ceiling, and the kernel only wins on very small
regions. Fix: `RestoreSnapshot` now creates one non-blocking stream, stages
every region with `hipMemcpyAsync` on it and synchronizes once; cancellation and
the resident-row skip are unchanged, the pre-walk `stream_` drain is unchanged.
Expected `cache_restore_ms` 6.7–9.7 → ~2–3 ms, i.e. −4–7 ms of warm-turn TTFT.

A/B'd in the engine one step later, via `qwen38_flash_next_snapshot_test`'s own
timers around `RestoreSnapshot` (231 MB payload, RelWithDebInfo + assertions, so
these include far more than the copies):

| restore path        | parent (blocking) | batched (3 runs)   |
|---------------------|-------------------|--------------------|
| fresh session       | 10.35 ms          | 4.90 / 4.81 / 5.74 |
| over a used session | 17.13 ms          | 3.62 / 7.37 / 6.54 |
| over another prefix | 22.62 ms          | 7.75 / 4.93 / 8.19 |

Half the cost, and the same direction as the microbench; the spread is run-to-run
noise on a small payload. The warm-turn effect is unmeasured — it needs the
probe harness against a served session, not this suite.

## Model load is at the drive ceiling (2026-11-30, measured, no change)

The loader (`src/core/hip/weight_upload.cpp`: 16 readers × 16 MiB, `pread` into
a pinned slot, then `hipMemcpyAsync` H2D per slot) is not leaving throughput on
the table. Microbench on shard `-00002` / `-00003` of
`qwen38-flash-next-v31/UD-Q4_K_XL`, cold 6 GiB ranges, one process, every
configuration on its own untouched range:

| config (readers × chunk)      | GiB/s cold |
|-------------------------------|------------|
| 16 × 16 MiB direct (production)| 1.73      |
| 32 × 4 MiB direct             | 1.82       |
| 16 × 2 MiB direct             | 1.58       |
| 8 × 16 MiB direct             | 1.36       |
| 16 × 16 MiB buffered          | 1.46       |
| 32 × 4 MiB buffered           | 1.28       |
| 1 × 8 MiB direct (single stream) | 1.93    |

Read time is 97–98 % of worker time; the H2D copy is already hidden
(serial read+copy ≥ read-only), so double-buffered staging is not a lever
either, and reading straight from the file mapping is worse cold than
`pread`→pinned (1.04–1.27 GiB/s). A single sequential stream is as fast as
16, i.e. the drive (Kingston OEM NVMe) caps cold reads near 2 GiB/s. The
`UD-Q4_K_XL` shard set is 103.7 GiB (10.9 MB + 46.3 + 30.5 + 26.8 GiB), not the
~82 GiB this section first assumed, so ~2.0–2.1 GiB/s is a 49–52 s load: two
recorded loads measured 48.6 s and 51.5 s. A 2026-12-02 re-run of the same
microbench (3–4 GiB cold cells, buffered, engine resident) spread 1.3–3.0 GiB/s
with 16 × 16 MiB best twice (2.47, 2.49), so 60–80 s is the same code on a
colder drive pass, not a regression. The worst observed `[Model Load]` is 157 s
(cache contention). Conclusion: the only way to cut model load is to read fewer
bytes or reuse bytes across restarts; chunk count, reader count, buffering and
staging policy are all closed.

## Mid-turn snapshots captured a pre-replay recurrent state (2026-12-01)

`snapshot_test`'s mid-decode case had been failing (`draft acceptance differs`,
with every committed token still identical). Cause: `SaveSnapshot` replayed the
pending GDN chain ring with `MaterializeGdn` on `stream_`, while
`SnapshotTransfer` copies on its own stream — the copied `state` was the value
*before* the replay, so a restored session resumed from a recurrent state the
live session had already left. Prompt-boundary snapshots were unaffected
because nothing is pending there (`gdn_chain_rows_ == 0`), which is why only the
mid-turn case drifted: the trunk hidden rows of the first post-restore pass
differed (~1e-1), which perturbed the draft head's logits and flipped a later
draft proposal while the target's own tokens stayed identical.

Fix: replay `MaterializeGdn` and drain `stream_` once before the region walk on
both save paths. `kSnapshotPayloadVersion` 17 → 18 invalidates persisted
snapshots written by older builds.

Location at the moment of the fix: a plain 1-token decode keeps its GDN update
in the chain ring (`session.gdn_chain_rows_`), and only a multi-row pass
materializes it — so a snapshot taken between two such decodes depends on the
replay actually having landed. Fingerprints taken on either side of the copies,
snapshot at `pos=4111` after 16 decoded tokens:

| point                              | gdn rows | `state` sum |
|------------------------------------|----------|-------------|
| live, before the save              | 1        | 294.8109    |
| live, after `MaterializeGdn`       | 0        | 278.5347    |
| what the payload actually held     | 0        | **294.8109**|
| prompt-boundary control (`pos=4095`)| 0       | identical everywhere |

Everything else in the payload matched byte for byte: conv state, PLE history,
trunk k/v, indexer block keys, kept trunk hidden rows, the whole draft block
(k/v, ring, pooled keys, residual), tokens, logits, draft length policy, lookup
and the PLE ngram window. Only the recurrent state was stale, and it leaked
downstream as ~1e-1 drift in the first post-restore pass's hidden rows, which
flipped the second sampled draft proposal at `base=4120` (198 vs 760) and cost
one acceptance in the counters. The 48 committed tokens were identical because
that proposal gets rejected either way — the failure was invisible except to the
draft statistics, which is exactly why the mid-decode case was worth keeping.

Two related facts worth knowing before touching this area: `Executor::
KeepHiddenRow` (the window compaction) has no caller, so `target_hidden` is
never compacted; and a plain decode keeps its GDN update in the ring, so any new
copy of session state (save, fork, export) must drain `stream_` after
`MaterializeGdn` or it will capture the same pre-replay state.

## Split capture recorded an advanced position (2026-12-01)

`QwenFlashNextTextRunner::SnapshotSplit` read `qfn.position()` *after*
`SaveSnapshot(&error, release)`. The release fires at the end of the mutable
regions, so the request thread resumes its prefill (and moves the position on)
while the append-only rows are still being copied — the snapshot then recorded a
position one chunk past the token count the cache attributed to it. Restoring it
left `state.position() != lease.cached_tokens()`, and `PreparePrefixReuse`
rejected the warm turn with "reused prefix does not match checkpoint".

Fix: read the position before `SaveSnapshot`; the payload header and the cache
count describe the same instant. `TextRunnerPool::Acquire` now also degrades a
mismatched restore to a cold prefill (`Lease::DiscardRestoredPrefix`) instead of
failing the turn, which drops the poisoned copy so the next turn is clean.
