# UNCONVENTIONAL IDEAS — research log (2026-12-21 mission)

Format per idea: problem / why current approach is insufficient / mechanism /
expected impact / risks / prototype status / experiments / lessons / next.

## Candidate ideas (pre-experiment, to validate or kill with measurements)

1. **Low-width prefill expert-sweep amortization.** Problem: every prefill pass
   pays ~110 ms streaming routed experts regardless of width. Current sweep is
   already at ~95–100% of the gather bandwidth ceiling, so the lever is bytes,
   not kernels: e.g. serving-side batching of small prefills (two conversations'
   deltas in one pass share the expert sweep), or a resident "hot expert" cache
   for conversational reuse. Verify with trace first: how many distinct experts
   does a 26-token pass touch, and what is their cross-turn reuse rate?
2. **Expert-pool residency plan for this 32 GB-host board.** The routed pool is
   ~66–68 GiB vs ~111 GiB device memory; dense+shared+copies+KV fit with room.
   Question: is any part of the pool currently evicted/paged on this board, and
   would a static hot-set placement (or per-layer prefetch double-buffering
   tuned to the 240 GB/s ceiling) beat the current uniform placement? Measure
   page-fault/bandwidth behavior first.
3. **MTP catch-up overlap.** `--spec-mode target` showed KV-only catch-up costs
   ~1.5% vs pure AR. Can the draft catch-up (KV rows + recurrence) overlap the
   target's verification GEMMs instead of serializing? Needs trace evidence of
   the serialization first.
4. **PLE layer fusion (qwen4 E5 carry-over).** +11 ms/prefill pass launch-bound
   outlier (28.3 vs ~17 ms typical); deferred there, still open here. Fusion of
   the ~10 small kernels; complex pipeline (n-gram history + rollback).
5. **Attention-epilogue rewrite (qwen4 future-opportunity #1).** attnproj at
   19.4 TF/s vs ~35 sibling ceiling; BM/BN/WM/WN static_assert-locked by the
   fused norm+rope+KV-store+gate-split epilogue. ~3% pp potential at
   full-attention widths; BK change needs the sha gate.
6. **Cross-request expert batching at the scheduler.** Serving C>1: decode is
   bandwidth-flat; but prefill of multiple queued requests could share one
   expert sweep (idea 1's serving form). Flash-next precedent: 1.98x aggregate
   on 4 parallel 2K prefills at 128K context (sessions=2) — re-verify the
   mechanism and whether it still holds post-Dec-18.

## Online research findings (2026-12-21 evening, mission no-busywork window)

7. **HIP graph-replay dispatch overhead — ROCm/rocm-systems#10834** (lhl,
   hipEngine). Reported graph replay dispatch ~10x higher on ROCm than Vulkan
   command buffers. Problem: MTP cycle idle 2.4–2.7 ms/cycle (6%), host/launch
   items ~1.5–1.8 ms of it. Mechanism: fewer/merged graphs per cycle, or eager
   for tiny phases. Expected: up to ~2–4% MTP tg if launch-bound. Risks:
   capture-boundary changes; eager loses graph benefits. Status: UNTESTED.
   Next: count graph launches per cycle (graph-pool instrumentation), attribute
   the idle fraction to replay dispatch.
8. **gfx1151 stream concurrency is broken — ROCm/rocm-systems#10836.**
   Independent streams ~21x slower than Vulkan queues on this chip. Matches our
   measured decode-overlap loss (9.71 ms serial vs 13.78 overlapped).
   CONSTRAINT (durable): future overlap work (draft/verify, PLE prefetch,
   decode overlap) must be single-stream — host-thread async or kernel fusion
   only. Kills multi-stream variants of ideas 1/3 and PLE-prefetch overlap.
9. **HIP vs RADV/Vulkan gap — ROCm/ROCm#6409.** Vulkan sometimes much faster
   than the HIP/LLVM path on gfx1100/gfx1151. Toolchain-level; note only —
   production stays on the HIP path (CMake/Nix own flags).
10. **Strix Halo native engine lab (willitrunai.com).** Independent gfx1151
    engine: REJECTED hipGraph capture of the decode cycle (D-029), token trees,
    Q8 drafts; ADOPTED adaptive verify window {2,4,8} with an online cost model
    — same design space as gufo's controller (survival/length policies +
    adaptive width). Exact spec-decode 15→51.9 tok/s. Cross-validation:
    gufo's graph usage succeeds where theirs failed (divergence noted — their
    capture was likely flawed); gufo's adaptive width design is validated.
11. **vLLM ecosystem (InferenceOps 2026-04).** NGram GPU speculative decoding
    (v0.18), Zero-Bubble async scheduling + spec decode (v0.19), MTP with full
    CUDA graphs, P-EAGLE parallel spec decode. Applicability: gufo already has
    PLE (n-gram infra) + prompt-lookup speculation; measured this session:
    ~4200 PLE disk reads/request under prose decode (T9) → a GPU-resident or
    fully RAM-resident hot PLE table could remove that I/O; zero-bubble-style
    async targets the same idle gaps as idea 7.
12. **FLA/GDN kernel techniques (flash-linear-attention; InferenceX glossary).**
    Slice Q/K in the decode loop to cut register spills; state BF16 in HBM +
    FP32 compute; fuse Conv1D+GDN into one kernel. Applicability: gdnproj is at
    the WMMA ceiling (EXP-2), so the lever is the scan kernel
    (gdnscan 2.46 ms/layer prefill = 7.2% of pass) — spills/fusion via
    tools/prof/isa_mix.py inspection. Medium priority.
13. **PyTorch#171687 (gfx1151).** That stack's decode is 82–90%
    hipMemcpyWithStream (2.61 tok/s, 39% efficiency). Not actionable;
    corroborates gufo's 232 GB/s (97% of ceiling) as near-best-class here.
14. **yasp/Gaia + MLxcel/AMD notes.** "Next gains from moving fewer bytes:
    lower-precision formats + speculative decoding" — corroborates this
    mission's conclusions. Capping in-flight GPU work cut peak memory 3.4x
    with no decode-speed change — memory hygiene relevant if PLE residency
    grows (idea 2 extension below).

### Idea 2 extension (from T9 measurements, 2026-12-21)

The PLE hash table (shard 4, 26.82 GiB IQ4_NL) is NOT fully device-resident:
serve shows gpu_device_used 98.7 GiB vs ~109+ GiB needed for full residency,
and T9 serve counters show ~4200 PLE disk reads + ~3900 cache hits per 112-token
prose request (~50% unique-row miss rate on diverse text). Full residency is
infeasible at long context (KV needs headroom); viable form = hot-set
residency (RAM or device) sized to the conversational working set, or GPU-side
n-gram speculation (idea 11). Measured critical-path cost under bench filler is
only 0.77–0.95 ms/cycle (~2% of MTP cycle) and mostly overhead, not I/O —
so this is a serving/TTFT lever for diverse-text workloads, not a bench-tg
lever. See OPTIMIZATION_LOG EXP-3.

(no prototypes yet; idea 8 is a measured constraint, not an idea)