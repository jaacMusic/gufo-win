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

(no prototypes yet)