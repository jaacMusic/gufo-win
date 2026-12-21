# OPTIMIZATION KNOWLEDGE — durable findings (2026-12-21 mission)

Durable technical knowledge for this model/engine/hardware. Update as
experiments complete; do not duplicate EXPERIMENTS.md rows (link them).

## Verified architecture (2026-12-21, code + checkpoint)

See CURRENT_STATE.md "Model" section. Key derived numbers:

- Expert weight size per expert (Q4_K-class, 3 × 2560×640 matrices ≈ 4.92 M
  params): ~2.6–2.8 MB. Routed pool ≈ 512 × 48 × 2.7 MB ≈ 66–68 GiB.
- Per decoded token, routed expert traffic ≈ 10 × 48 × 2.7 MB ≈ 1.3 GB before
  reuse; a 26-token prefill pass touches ~200 distinct experts/layer ≈ 27 GB
  ≈ 113 ms at the measured ~240 GB/s ceiling — matches the documented ~114 ms
  fixed per-pass cost. Low-width prefill is pure expert weight streaming.
- KV: only the 12 full-attention layers keep KV (2 KV heads × 256 × FP16 × K+V
  ≈ 2 KB/token/layer → ~25 MB per 12K tokens... recompute exactly if needed);
  GDN state is fixed-size per session.

## Hardware ceilings (measured, from repo history)

- Large-buffer memory ceiling ≈ 240 GB/s (tools/bench/gfx1151_peak.hip).
- 32 MiB MALL: small reused matrices can look unrealistically fast; rotate
  beyond capacity when microbenchmarking.
- Decode is bandwidth-bound; GPU busy ~96% in decode (qwen4 mission, same
  executor family).

## Engine facts

- Decode-copy mechanism: hot Q8_0 tensor classes are re-encoded to Q4_1 at load
  (GEMV-only copies); for this model the eligible set is
  `ssm_in,attn_qkv,shexp,lm_head,attn_out` (gates: hidden×QDim, low_rank×HcDim;
  commit `79385e480` generalized them without changing this model's behavior).
- Speculative MTP is adaptive by default; `--draft-tokens` caps 1–7; acceptance
  controller + AR backoff; target verifies with the full vocabulary (exact).
- Prefill pass floor: fixed ~110–129 ms/pass regardless of width (expert
  sweep), marginal ~1.3 ms/token (TTFT-WARM-PATH.md, Nov 29).
- Snapshot/restore: PinnedBlockPool reuses parked host blocks; restore ~170 MB
  ≈ 7 ms H2D.

## Failed approaches (do not repeat without new evidence)

- From BENCHMARKS.md/EXPERIMENTS.md: V Q8 KV cache (dead end), screen rescore
  64→128 (no keep), --mtp-relaxed 0.1 (no keep), survival gate 0.40→0.25 (no
  keep), chunked DeltaNet (removed Oct 27), broader warm-boundary skip (broke
  warm hits, reverted), Splice structured copy (removed/reverted Dec).
- From the qwen4-35b-a3b mission (shared executor, same box): attnproj tile
  retune (epilogue-topology-bound, not tiles), LM-head prefill tile sweep
  (1-row GEMV at bandwidth floor), MTP draft-depth retune (controller picks
  width regardless of cap), MTP-block decode copies (Q5_K source ineligible).