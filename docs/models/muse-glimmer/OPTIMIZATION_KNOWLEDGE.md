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

- **Dispatch map (verified from source 2026-12-28 — closes the "unadopted small-batch
  tile" question):** `hip::LaunchBatchedQuantGEMMPreQuantized`
  (src/models/qwen/hip/kernels/prefill_quant_gemm.hip:1532) → for Q4_K →
  `LaunchKQuantWmmaGEMMTyped` (:1440). batch≤8: BN=32 `<128,32,4,8,1>` (BN=16
  `<128,16,4,8,1>` if m<3k). 9≤batch≤32 && m≥1024: BN=32 `<128,32,4,8,1>` = SMALL_8x1
  ← the verify path (opt-e6 `e78ef6c61` +19-28% decode; warp layout 4x2→8x1 via E9
  `e9da6a763` +4%). batch≥96 && (≤128 || >192): 128×128 `<128,128,2,4,2>` (E10
  `37a90bc47`, the 129–192 prompt tails). else: mid 128×64 `<128,64,4,8,1>`.
  `TryLaunchQuantPrefillWave64` (prefill_quant_wave64.hip:6) needs batch≥96 → does NOT
  intercept small batches. **Verify batches (5–17) ALREADY run SMALL_8x1; the small-batch
  tile lever is exhausted.** The 12-21 `results_b17.txt` "SMALL_4x2 −34% vs PROD"
  compared against a pre-opt-e6 PROD; the current verify-GEMM floor ≈115–120 ms is
  consistent with the documented 115 ms figure.

### Continuation-cache restore REPLAYED instead of LoadState (discovered + FIXED 2026-12-28, commit ef10eebff)

- Pre-fix behavior: the snapshot-restore path took the SLOW `RestoreOrFork` branch
  (text_runner.cpp ~:553, "state diverged") on every repeated prompt: it replayed ALL
  snapshot tokens through `Runtime::Forward` = full prefill recompute. The FAST branch
  (~:529; bulk `LoadState` + `LoadRing` + `RestoreLogits`, <1 s for ~344 MB KV) required
  `rows_valid = (s.tokens == snap->tokens)`, but the pooled state's token history had
  advanced past the prefill-checkpoint snapshot, so it was never true. `SaveState`/
  `LoadState` (runtime.cpp ~:778/~:826) are plain bulk `hipMemcpyAsync` over the KV valid
  region (SWA ring-wrap split ≤2 blocks).
- Evidence: `cache_restore_ms` ≈ full prefill for repeated prompts (3232-tok: hit-restore
  8130–8180 ms ≈ miss 7729–8194 ms; 201-tok chat: hit 650 ms ≈ miss 642 ms; slope ~2.47
  ms/token = prefill rate both). Server reports `cache=memory`/`cached_tokens=N` while
  recomputing. E5 verified only live-hit multi-turn reuse (turn-2 prefills 26/249) and never
  measured this path, so the replay cost went unseen since 12-21.
- Impact (pre-fix): ~10–100× TTFT overhead on repeated/conversational prompts; NO effect on
  decode tok/s or cold prefill. muse_ab tps excludes TTFT, so headline metrics are
  unaffected.
- **Fix — IMPLEMENTED + verified (Option B, commit `ef10eebff`, pushed).** `RestoreOrFork`
  now restores UNCONDITIONALLY: `LoadState(snap->state, snap->tokens.size())` + `LoadRing` +
  `RestoreLogits`, then `s.tokens = snap->tokens` and a new
  `State::set_position(snap->tokens.size())`. The dead `rows_valid`-gated fast path AND the
  full re-prefill replay path are both
  DELETED. Measured: `cache_restore_ms` 18.7/26.7 ms (0.11–0.15 ms/token bulk copy) vs the
  old ~2.47 ms/token replay; `prefill_tokens=0`; cached TTFT 28/39 ms vs cold 397 ms ≈ 14×;
  cold greedy SHA 4/4; restored output byte-identical; draft acceptance preserved
  (15.4%/21.3% vs 14.6%/21.3%), so the stale-taps risk did NOT materialize. Headline tok/s
  unchanged (prefill 389.7 / decode-greedy 20.3) — a restore/TTFT fix, not a kernel change.
- Durable lesson: a cache that reports a hit while recomputing is worse than no cache —
  validate a cache-restore fix by measuring `cache_restore_ms` against a **bulk-copy floor**
  AND `prefill_tokens == 0`, not just output identity: a replay path returns identical bytes
  while costing a full prefill, so identity alone cannot see it. Root cause to remember — a
  guard that compares the pooled state's token history against the checkpoint prefix is never
  true once the state has served a turn; restore must OVERWRITE from the snapshot, not
  conditionally reuse whatever the state happens to already hold. See NEXT_RUN_BACKLOG **T0**
  (DONE).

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