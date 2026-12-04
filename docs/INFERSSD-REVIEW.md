# InferSSD review — what to take, what to leave, and the >128 GiB streaming plan

Foreign engine reviewed: <https://github.com/wici-ai/inferssd> (Apache-2.0) at
commit `c4dcdb2` (2026-12-01). It is a llama.cpp fork pinned at snapshot
`8884f83` (upstream `f42e29fdf1`), porting upstream changes individually
(`git log --grep=<upstream commit>` in its history — a usable curated feed for
changes touching the PLE/Engram and Qwen paths). InferSSD runs models larger
than host RAM by streaming MoE experts from SSD: router → OS read ring → host
expert cache → device ring → CPU/GPU compute lanes. It runs our models:
Qwen3.8-Flash-Next (177B/A3B) and DeepSeek-V4.1-Flash-1017.

Nothing below was benchmarked here; claims quote their published numbers
(`docs/machine-profile.md` §Measured accuracy, bench machine RTX 5090) or our
own ledgers. No code was ported yet.

## Verdict for today's resident models: nothing on the hot path

Our decode is at the memory ceiling (PORT-CANDIDATES-202611 "Decode byte
budget": 6334 MB/token, 248.4 GB/s sustained ≈ 99% of peak). Their Qwen3.8
decode measures 28–32 tok/s on an RTX 5090 (Q2_0 32.26, IQ2_XS 31.30,
IQ3_XXS 27.52, IQ3_S 28.78) — below our ~39 tok/s on Strix Halo. Their whole
streaming stack optimizes a regime we are not in. The ledger's remaining
levers stand unchanged: router F32→Q8 (−189 MB/token ≈ −3%), a quality-gated
requant trial of the dense attn+GDN stack (2882 MB/token = 45.5%), and MTP
tree/width work.

## Small harvest for the resident path

1. **Engram/PLE parity test cases** (`engine/tests/ssd/test-dsv41-engram`).
   Edge-case classes worth mirroring in our `reference.cpp`/n-gram tests:
   hash-shift chains stop at sequence start and at token-map `-1` entries (a
   stopped shift hashes the pad); gate = `sigmoid(copysign(sqrt(max(|dot|,
   1e-6)), dot))` so dot 0 gates 0.50025, not 0.5; an embedding batch with no
   token IDs skips the Engram; a shared table must cover the last bucket and
   larger tables are used as given. They hash-match their transcription
   against upstream llama.cpp's `engram_hash` at rev `9581154a` — a second
   oracle for our `ngram.cpp` on qwen38 and deepseek_v4_flash.
2. **Table-swap validation rules** (their `--ple`): the table file carries the
   skipped shard's split numbering and no architecture; exactly one numbered
   shard may be skipped; backbone tensors + table must equal shard 1's
   declared tensor count; duplicate tensors refused except the replaced table;
   the table may live on another drive. Adopt whichever of these our engram
   table swap does not already check.
3. **Calibration sample hygiene** (`place/runtime-policy.h`): EMA 0.9/0.1 on
   learned rates; only layers that actually measured a line push samples into
   a fit window (dilution caused a 101 µs-vs-0.94 misprediction there); rate
   lines use the newest with-reads sample only (28% → ≤4% error in replay);
   track `cpu_moved = cpu_shared_us / cpu_alone_us`. Apply to
   `CalibrateDecodeOverlap` (one-shot ~120 ms at `Create`) and
   `mtp_policy::Observe` if either proves fragile; their rule that a
   measurement taken outside a decode token is kept regardless of epoch is the
   pattern.
4. **State checkpoint format discipline** (`src/inferssd/state-dsv4.cpp`,
   `state-iswa.cpp`, `state-range.cpp`): versioned state files with FULL vs
   PARTIAL capture modes, row-range state export, sliding-window layers
   contributing only window-sized state. Compare against our prompt-checkpoint
   format before the next format change.

## The streaming regime: when a model will not fit in ~115 GiB

Hierarchy on an APU: **SSD → DRAM expert cache → compute**. Two tiers only —
their `host/arbiter` ledger, pinned-copy tiers and "backup entries" exist to
manage discrete GPU+RAM machines and do not port. The drive reads ~1.7–2 GiB/s
cold (TTFT-WARM-PATH), so throughput is decided by one number: **missed routed
bytes per token** (qwen38-shaped A3B ≈ 1.5 GB/token at Q4 if cache covers
nothing).

Routing is far from uniform and cache policy captures it — their measured
evidence (`docs/machine-profile.md`): uniform-routing estimate charged 20.85%
of routes to disk, the engine observed 6.14% miss; estimated 86–97% of Qwen3.8
routes cache-resident, observed 97–99%. Our HotRod note agrees (learned
predictor 89/81/74% hit — only possible because traffic concentrates on a hot
expert set). Consequence table:

| Overshoot vs usable RAM | Bound | Realistic decode |
|---|---|---|
| ≤ ~115 GiB | resident (today) | ~39 tok/s (qwen38 today) |
| ~1.3–2× (qwen38 at Q5/Q6) | drive, mostly hidden by hits | single-digit to ~10 tok/s; MTP still ×1.6 per step |
| 3–5× (DeepSeek-V4 class) | drive | ~1 tok/s interactive; fine for batch/agent work |
| 816B-A42B class | ~20 GB missed/token vs ~2 GiB/s | batch-only; not an interactive target |

Two multipliers before any software: (1) the qwen38 pack is already 4 shards —
sharding across 2–4 NVMe (USB4 enclosures) scales miss bandwidth ~linearly
since each read ring owns its fd; (2) prefill amortizes every fetch across the
tokens of a chunk — streaming is a decode problem, batch is the friendly
workload.

**Free measurement first**: the PLE table is a 26.8 GiB lookup already streamed
from disk under the same locality bet. Its counters already flow to the
per-request completion log as `ngram_rows= ngram_dedup_rows=
ngram_cache_hits= ngram_disk_reads=`
(`src/cli/serve/generation_metrics.hpp:56-60`). Read a long decode's
hits/disk ratio before building S1 below; it is direct evidence of hot-set
coverage on this machine.

### Phases (each earns its keep alone; stable IDs S0–S4)

- **S0 — ExpertLayout + packs.** Port the shape of
  `ggml-ssd/store/expert-layout.h`: one struct describing every routed expert
  as (fd, offset, bytes) per role, 4 KiB-aligned whole-read units, derived
  from GGUF metadata only. Build v1 expert packs (gate+up+down of one expert
  contiguous). Stacked GGUF tensors already store experts contiguously
  (`TensorRef::Expert(e)`), so today a streamed expert is 3 scattered reads →
  packs make it 1 extent per (layer, expert). At drive rates, extent
  count ≈ fault bookkeeping, which our n-gram notes already prove is a real
  cost. Decide shard→drive mapping in this phase.
- **S1 — decode-lifetime read ring + cache arena.** Generalize
  `core/hip/weight_upload.cpp` (already a 16-reader pread ring) per
  `io/ring-common.h`: one owner thread per shard, staged→submit→collect, every
  started read yields exactly one completion, fixed registered buffers.
  Upgrade submission to raw io_uring (Linux) / IoRing (Windows) as their
  `io/` does. The earlier "native AIO" rejection in PORT-CANDIDATES (PLE
  gather) does not bind here: that workload was fault-service-limited; this
  one is drive-limited — re-measure rather than inherit. Cache slots land in
  the dormant `src/core/pool.c` (it already models a residency unit as
  gate+up+down read ranges with a wanted clock; `pool.c:29` "reserved for
  future use"). Wire per-layer frequency maps learned from `RouterTopK` ids;
  start from their production policy shape (count decay2 + uniform retention
  + partial reclaim), tune here later.
- **S2 — router-hinted prefetch + value math.** Feed layer L's top-k as a
  prefetch hint for layer L+1 (`ssd_cpu_sink_prefetch_hint` pattern: next
  layer best-first before the prior layer's run finishes). Port the value
  math: `p = (selected+1)/(novel+2)` (rule of succession); a read's worth =
  `p·(1−r) − (1−p)(1−no_demand)·r` over observed idle windows (`r` = leftover
  fraction when a window ends mid-read; issued-not-started r=1; not-yet-issued
  is droppable); `best_read_run` = max-prefix-sum over per-read worths picks
  how many speculative reads stay queued. Without this every miss is a full
  ~10 ms stall.
- **S3 — compute integration.** Do not port the cpu-sink monolith. We are
  miss-bound, not compute-bound, so per-layer host coordination is cheap at
  1–10 tok/s: segment the captured per-shape graph into per-layer recorded
  segments (the `recorded_rollback` machinery shows this exists) gated on read
  completion via a pinned-host doorbell counter that a short device-side spin
  gate waits on; one launch chain per token stays intact. Compute for a
  landed expert reuses the existing grouped vec GEMVs — on a unified APU a
  DRAM cache slot is device-readable, so their device ring and graph lane
  collapse into what we already have.
- **S4 — learned policy.** Port `runtime-policy.h` EMA + sample hygiene onto
  cache quota and prefetch depth; `plan_locks` (try pinning a few hottest
  experts, replan, keep if predicted µs improves) is small on top of S1's
  frequency maps and converts misses to hits where miss cost is highest.

## Decided, with reason — do not re-litigate

- HotRod three-tier verdict stands **while every expert is resident**:
  "their constraint is memory; ours is not". S0–S4 activate the day a model
  is not resident; they replace that verdict rather than contradict it.
- Not ported, with reason: cpu-sink (300 KB CPU executor — we are drive-
  bound, compute is idle); host arbiter/ledger (manages two memory tiers —
  an APU has one); `stream/runtime` pinned-copy tier and pageable-vs-pinned
  accounting (no PCIe hop); bit-reversed dense homes (discrete-GPU trick);
  their HC fusion (we have `Tuning::fused_hc_down`, and recorded graphs cap
  our non-bandwidth budget at 0.6%); expert-cache policy code as-is (we wire
  `pool.c` to the policy shape instead).
- Their published speedups are vs llama.cpp in their regime on discrete GPUs,
  not vs us. Absolute decode on the shared model is lower than ours.
