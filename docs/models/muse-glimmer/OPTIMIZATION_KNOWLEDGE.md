# OPTIMIZATION KNOWLEDGE — Muse Glimmer (2026-12-21 mission)

Durable technical knowledge for this model/engine/hardware. Update as
experiments complete; do not duplicate EXPERIMENTS.md rows (link them).

## Verified architecture (checkpoint tensor dump + source)

- Dense transformer, 52 layers, hidden 6656, intermediate 19968, vocab 202048.
- GQA: 32 Q heads (attn_q [6656,4096]), 2 KV heads (attn_k/v [6656,256]),
  head_dim 128. Gated attention (attn_gate [6656,4096]), QK-norm
  (attn_q_norm/attn_k_norm [128]), 4 norms per block + output norm (313 F32).
- All projections Q4_K. token_embd + output [6656,202048] Q4_K both present.
- NOT MoE: no expert/router tensors anywhere in the 731-tensor dump.
- Drafter DFlash-2: 5 layers, block 16, target_layers [2,14,26,38,50],
  sliding window 2048. INT4 drafter beat Q8_0 drafter end-to-end (prior E4a).

## Hardware / runtime facts

- Strix Halo gfx1151, LPDDR5X-8000/8532 256-bit ≈ 256–273 GB/s theoretical;
  measured large-buffer ceiling ≈ 240 GB/s (optimize-kernel skill record).
- 32 MiB MALL cache can flatter repeated small-matrix reads — rotate or
  reproduce full-model traffic (skill guidance).
- UMA: mapped vs hipMalloc weight placement changes GEMV results (skill).
- One engine process at a time; weights do not fit twice in unified memory.

## Bottleneck discoveries (prior mission, re-verified scope)

- Decode verify: 417 Q4_K GEMMs/round at batch ≤17; ~15.4 GB weights/round at
  ≈134 GB/s effective — half the hardware ceiling. Small-batch quantized GEMV
  is latency/occupancy-bound, not bandwidth-saturated. E1 tile sweep found the
  production tile best-in-class, so tile geometry is NOT the lever.
- **Decode is weight-bandwidth-bound: ~15.4 GB read per Forward pass regardless of
  rows.** Plain AR pays it per token (~10.5 t/s observed pre-E6); drafted verify
  pays it once per round and amortizes over accepted tokens. So the two real decode
  levers are (a) raise accepted tokens/round (tree verification, T2) and (b) raise
  the effective GB/s of the verify GEMM (134 → ceiling).
- **Verify row count is NOT free at low acceptance (EXP-1, this session).** Forcing
  full draft width (16 verify rows) on prose REGRESSED decode-greedy 20.4 → 19.6
  median (-3.9%); the adaptive shrink-to-4 policy is still correct. More draft rows
  cost more GEMM/attention work than the extra accepted tokens justify when
  acceptance is 12-15%. This bounds "more rows/round" ideas: a tree only pays if
  accepted tokens/round rise enough to overcome the larger verify, so tree-verify
  value concentrates on high-acceptance workloads (reasoning/code), not prose.
- **The 134 GB/s gap is closable: snailbrainx/muse-glimmer-1.5-strix-halo (same
  APU, Linux) sustains 220–239 GB/s end-to-end and 22.5 TMAC/s (~82% of gfx1151's
  ~27.5 TMAC/s WMMA ceiling) using a blocked wave64 W4A8 GEMM with a per-256-group
  `sum_256` sidecar that handles Q4_K's 8 independent sub-blocks.** gufo's in-tree
  FQ4 repack CANNOT do this: `fq4_check_q4k` finds 0/416 trunk matrices uniform
  (FQ4 needs one uniform scale across all 8 sub-blocks), so every matrix falls back
  to Q8_1 and W4A8 prefill is inert here. Porting snailbrainx's `w4a8_blocked`
  kernel (wave64 packed-LDS, 512 B activation tiles, small-M 64×128 BK=4 dispatch)
  is the universal decode+prefill GEMM lever — but it is a large kernel port.
- Draft acceptance is the decode ceiling: reasoning 27–35%, prose 12–15%.
  More accepted tokens/round (tree verification) is the largest remaining lever.
- **Drafter selector ranking is NOT exported under greedy (blocks faithful
  best-first tree; found in-source, dflash_kernels.hip FinalizeSelector 530-672).**
  `LaunchDFlashSelectorBatch` computes per-position top-k and selects
  `best_index = argmax path_scores`, `path_scores[c] = top_scores[c] + transition[c]`
  (transition = low-rank pred_·projected_hidden·succ_ codebook dot). But it exports
  only `candidate_ids` (ordered by PRE-transition top_scores) and, under greedy,
  `candidate_probabilities` = one-hot. The true ranking signal `path_scores` is
  computed but discarded. So a best-first tree cannot be ranked faithfully from the
  current outputs; T2 must export `path_scores` (additive kernel change, selector is
  SHARED with qwen36_a3b → parity gate) or approximate with candidate_ids order.
  Lattice *token* extraction itself is cheap (pass non-null candidate buffers).
- Prefill: chunk 1024 + WMMA attention to n≥2 + tail routing captured most of
  the easy win; chunk 2048 blocked by per-session state admission budget.

## AMD runtime notes

- TheRock clang++ HIP at C:\TheRock\build; DLL roots C:\TheRock\build\bin and
  C:\vcpkg\installed\x64-windows\bin must be on PATH (0xC0000135 otherwise).
- No rocprofv3/nix on this host; profiling = wall-clock + temporary chrono
  instrumentation (prior mission practice).

## Failed approaches (do not repeat without new justification)

- Q8_0 drafter instead of INT4 (prior E4a): slower end-to-end.
- Prefill chunk 2048 at current admission budget (prior E8): state gate fails.
- Q4_K tile geometry retuning (prior E1): production tile best-in-class.
- Always-full draft width (EXP-1, this session): regresses prose decode-greedy
  −3.9%; adaptive shrink-to-4 policy confirmed still beneficial.