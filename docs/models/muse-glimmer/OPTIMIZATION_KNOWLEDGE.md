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

- **Decode verify measured directly (EXP-3, 2026-12-28, temporary hipEvent
  instrumentation, reverted):** 417 Q4_K GEMMs/round. Full width (rows=16):
  verify GPU 152.4 ms = GEMM 143.0 ms (14.911 GB → **104 GB/s**) + non-GEMM 9.4 ms
  (softcap 1.22, attn 1.19, kv 1.95, addn 2.49, norm+quant 0.62, swiglu 0.70,
  rope 0.33, embed+d2h 0.34) + launch gap ~0.3 ms. Shrunk prose width (rows=5):
  verify 127.7 ms (GEMM 118.9 → 125 GB/s). Rows=1 plain GEMV: verify 89.1 ms
  (GEMM 79.8 → 187 GB/s). Round = draft ~21 ms + verify + accept ~0.5 ms.
  Per-bucket at rows=16: proj 44 GB/s (worst — k/v are m=256 → 2 CTAs), aout 105,
  ffn_gu 135, ffn_down 115, head 137. The old "134 GB/s" estimate was never
  measured; it matched the rows=5 / ffn_gu numbers.
- **Post-EXP-4 state (multi-matrix small-M merge, kept):** verify q/k/v/gate are one
  merged `<128,16,4,8,1>` launch (68 CTAs: q/gate 64 tiles + k/v 2 each) instead of
  four serialized launches (`LaunchBatchedQuantGEMMPreQuantizedMulti`,
  prefill_quant_gemm.hip). Clean `muse_ab.py 3 mproj2`: decode-greedy 24.0 (+18.2%
  vs s1base), effort-low 45.5 (+21.7%), effort-xhigh 38.4 (+22.3%); ≈11 ms saved per
  full-width round → verify GEMM ≈110 ms (~135 GB/s effective). Cold prefill
  unchanged (~400–412). The remaining rate gap is the WMMA kernel itself
  (135–147 GB/s on big-m buckets vs GEMV 187–213, hw ~240) — T4 territory.
- **Drafter profile (EXP-4, temporary `GUFO_DPROF` hipEvent instrumentation in
  `DFlash::Draft`, reverted; 47 rounds b=5, 84 b=16):** draft = 22.8 ms GPU at
  b=16 / 18.7 ms at b=5. Medians b=16 (ms): head (sel_hidden + trunk lm_head
  0.756 GB Q4_K) 5.51, ffn gate+up 5.83, ffn down 2.73, qkv 1.91, bidirectional
  attention 3.34, o proj 0.61, conv proj + norms 1.38, selector 1.34, embed+norm
  0.14; b=5: head 5.37, ffn gu 5.73, down 2.69, qkv 1.89, att 1.17, o 0.60,
  conv/norm 1.40, sel 0.35, embed+norm 0.12. Drafter weight GEMMs ≈2.04 GB run at
  the same 128–137 GB/s WMMA ceiling; the trunk lm_head re-run is 24% of draft;
  attention + selector scale with width (+3.2 ms at b=16 vs b=5); drafter q/k/v
  were 45 GB/s before EXP-4 merged them. Prefill is GEMM-compute-bound (~21 TFLOPS
  effective on the WMMA kernel; weight-read floor ~0.25 s vs ~8.3 s actual), same
  T4 lever, no separate per-kernel leak found.
- **The gap is kernel throughput, not launch gaps or attention:** the same
  matrices stream at 187–213 GB/s through the rows=1 GEMV kernel
  (`Q8KBlockGEMVKernel_2Rows`, 128 threads, launch_bounds(…,4), no smem) vs
  ≤147 GB/s through the batched Q4_K WMMA kernel (`__launch_bounds__(256,1)`,
  ~40 KB smem staging, Q4_K dequant + int8 WMMA) — vs ~240 GB/s hw large-buffer
  ceiling. Occupancy/smem-bound WMMA kernel; tile geometry is not the lever.
  (There WAS a dispatch bug for batch 9–16 — see Dispatch map — fixed by EXP-3.)
- **Decode is weight-bandwidth-bound: ~15.4 GB read per Forward pass regardless of
  rows.** Plain AR pays it per token (~10.5 t/s observed pre-E6); drafted verify
  pays it once per round and amortizes over accepted tokens. So the two real decode
  levers are (a) raise accepted tokens/round (tree verification, T2) and (b) raise
  the effective GB/s of the verify GEMM (104–141 measured → 220+ reference).
- **Verify row count is NOT free at low acceptance (EXP-1, this session).** Forcing
  full draft width (16 verify rows) on prose REGRESSED decode-greedy 20.4 → 19.6
  median (-3.9%); the adaptive shrink-to-4 policy is still correct. More draft rows
  cost more GEMM/attention work than the extra accepted tokens justify when
  acceptance is 12-15%. This bounds "more rows/round" ideas: a tree only pays if
  accepted tokens/round rise enough to overcome the larger verify, so tree-verify
  value concentrates on high-acceptance workloads (reasoning/code), not prose.
- **The kernel-rate gap is closable: snailbrainx/muse-glimmer-1.5-strix-halo (same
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

- **Dispatch map (verified from source 2026-12-28; batch 9–16 fixed by EXP-3,
  multi-matrix merge added by EXP-4):**
  `hip::LaunchBatchedQuantGEMMPreQuantized`
  (src/models/qwen/hip/kernels/prefill_quant_gemm.hip:1532) → for Q4_K →
  `LaunchKQuantWmmaGEMMTyped` (:1440). **batch≤16: BN=16 `<128,16,4,8,1>` if m<3k
  (else BN=32 `<128,32,4,8,1>`)** — EXP-3 fix: was batch≤8 only, so batches 9–16 ran
  BN=32 with an empty second 16-token half; measured 1.3–1.5× slower per weight byte
  on proj/aout/ffn_down (44/105/115 GB/s vs 67/143/147 at rows=5), fixed → muse
  effort-low +11.8%, effort-xhigh +12.4%, decode-greedy +9.4% (SHA 4/4).
  17≤batch≤32 && m≥1024: BN=32 `<128,32,4,8,1>` = SMALL_8x1 (opt-e6 `e78ef6c61`
  +19-28% decode; warp layout 4x2→8x1 via E9 `e9da6a763` +4%). batch≥96 && (≤128 ||
  >192): 128×128 `<128,128,2,4,2>` (E10 `37a90bc47`, the 129–192 prompt tails).
  else: mid 128×64 `<128,64,4,8,1>`. `TryLaunchQuantPrefillWave64`
  (prefill_quant_wave64.hip:6) needs batch≥96 → does NOT intercept small batches.
  Verify batches (5–16) route via the first branch now; the remaining verify-GEMM
  rate (135–147 GB/s vs GEMV 187–213) is kernel throughput, NOT tile geometry.
  EXP-4 adds `LaunchBatchedQuantGEMMPreQuantizedMulti` (same file, before
  `LaunchBatchedDualQuantGEMMPreQuantized`): up to 4 Q4_K matrices sharing batch≤16
  and m<3k run as one grid with `WKQuantA8BlockedWmmaGEMMKernel<..., kMultiMat=true>`
  (`MultiMatRows` maps `blockIdx.y` across row-tile spans); used by Muse verify
  q/k/v/gate and DFlash q/k/v. Wave64/prefill paths untouched.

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