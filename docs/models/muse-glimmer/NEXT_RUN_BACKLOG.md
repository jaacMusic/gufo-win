# NEXT RUN BACKLOG — Muse Glimmer (2026-12-21 mission)

Statuses: IN PROGRESS / AWAITING VALIDATION / PROMISING-UNINVESTIGATED /
REJECTED. Every unfinished task must appear here with its exact next action.
Ranked by expected value from MISSION-REPORT.md §5 + this session's findings.

## T1 — Establish fresh session baseline — COMPLETE (2026-12-21)

- Current build (HEAD 53d491a76, Muse code == 37a90bc47) reproduces the recorded
  baseline within noise. Greedy SHA gate `muse_greedy_fix.py s0base` matches
  `muse_greedy_final.json` 4/4. `muse_ab.py 3 s0base` medians: prefill 390.7,
  decode-greedy 20.4, effort-low 36.1, effort-xhigh 31.7, prod-sampling 34.2.
  Recorded in BENCHMARK_RESULTS.md "Session baseline".

## T2 — EXACT tree verification (Form A) — PROMISING-UNINVESTIGATED (HIGHEST VALUE)

**Expected (REFINED 2026-12-22 by online research — supersedes the old +8-23%
note):** the real C1 gain is ~**6-14%** and **C1-ONLY** (Form A official challenge
1-user +6.0%, local wall -12.3% at 1 user; every 2+ request extension was killed —
tree16@2-4req gave acceptance +10.7% but throughput -5.5%). Decode is
WEIGHT-BOUND at 1 request (~15.4 GB/Forward regardless of rows) so extra verified
rows are ~free and accepted-length gain is profit; with more requests the extra
rows cost real work. Maps to gufo-win (dense 30B, C1 bench) — premise holds, but
the production win is SINGLE-USER. **Target reasoning/code (acceptance 27-61%,
adaptive already full width), NOT prose** (EXP-1: forcing width regressed -3.9%).
The old "+7.8-23.5% / helps prose most" framing was olishoc's different workload
mix — distrust it; the lxe Form A numbers are the closer reference.

**#1 RISK = bit-stability, NOT correctness (correction to "byte-identical → SHA-gate
safe").** A tree changes row positions, so a BF16 near-tie argmax can flip and the
output changes; byte-identity is NOT automatic and the 512-token SHA gate may miss
rare flips (Form A saw 163-175 differing verifies, all near-ties in both top-4).
Their fix list, adopted here: a **chain-shaped tree must match the linear path BIT
FOR BIT first** (before any branching); RoPE position = prefix+depth; the ancestor
mask must live INSIDE the fused verify-attention kernel (a flat-layout mask variant
FAILED parity). gufo-win: put the mask test in AttnKernel (the n≤17 verify path),
and prove chain-tree==linear bit-for-bit as the first kernel milestone. Also verify
the tree path actually ACTIVATES (worker transitions / acceptance histogram).

**Why not done:** needs trunk ancestor-mask attention + per-row-depth RoPE + KV
compaction across SWA-ring/global pools. No tree infra exists in gufo. ~8–15 h
kernel effort; do NOT sacrifice the linear path.

**EXP-1 caveat (this session):** verify row count is NOT free at low acceptance —
forcing full width (16 rows) on prose regressed decode-greedy -3.9%. The tree fits
the SAME 16-row budget as full-width linear, so it must beat the CURRENT ADAPTIVE
baseline (which shrinks prose to ~5 rows), not full-width linear. A/B the tree
against adaptive, and consider combining tree + adaptive width (tree at shrunk width
when acceptance is low). The olishoc +7.8-23.5% was measured on their fork; confirm
it transfers against gufo's adaptive policy before committing to the full surgery.

**Reference design — lxe/inference-optimization
`techniques/speculative/token-tree-verification.md` ("Form A", built for the Muse
Spark challenge, DFlash2):** 16-node best-first tree verified in ONE pass, used
only at C1. Five pieces (all in-graph, no host read):
1. `tree_build` — best-first over the drafter's per-position top-k lattice by
   cumulative path probability, stop at 16 nodes; node = `parent<<32 | token`.
2. `tree_meta` — per-node token id, position (`prefix_len+depth`), depth,
   ancestor bitmask.
3. verify attention — existing kernel + ONE test: for tree-node keys, a query row
   attends only to keys whose bit is set in its ancestor mask; a per-row depth
   array supplies the RoPE position and the SWA window start.
4. `tree_accept` — walk tree vs target argmax → accepted length + rows on path.
5. `tree_move_kv` — copy accepted path K/V into sequential slots in BOTH KV pools
   (full-attn + SWA) in one launch; gather drafter hidden rows by accepted node
   (index_select over the target taps) so the next draft starts right.

**gufo-win adaptation map (exact targets, all re-verified in-source this session):**
- **Lattice extraction — CHEAP, no kernel change.** dflash.cpp:419-423
  `LaunchDFlashSelectorBatch(... sc->tok, sc->conf, sc->ps, sc->pi, nullptr,
  nullptr, nullptr, {seq}, Vocab, sel_rank_, sel_topk_, s_)`. The three trailing
  `nullptr`s are uniforms, **candidate_ids(out), candidate_probabilities(out)**
  (contract: src/models/qwen/hip/kernels/dflash_kernels.hpp:64-91). Pass device
  buffers sized count×sel_topk (sel_topk_ ≤16, validated dflash.cpp:147) to get
  the 15×16 lattice + probs. Greedy probs are one-hot (dflash_kernels.hip:430-680).
- **RANKING signal under greedy — a real complication (resolved in-source this
  session, dflash_kernels.hip FinalizeSelector 530-672).** `candidate_ids[i] =
  top_ids[i]` is the per-position top-k tokens but ordered by the **pre-transition**
  score (`MergeSelectorLists` sorts by partial_scores). The token the drafter
  actually selects is `best_index = argmax path_scores`, where
  `path_scores[c] = top_scores[c] + transition[c]` and `transition` is the low-rank
  pred_·projected_hidden·succ_ codebook dot (530-624). Under **greedy** the exported
  `candidate_probabilities` is **one-hot** (662-667), and `path_scores` is computed
  but **NOT exported** — so the true confidence ranking is unavailable from the
  current outputs, and candidate_ids order can differ from best-first order (the
  transition re-ranks). For a faithful best-first tree T2 must EITHER (a) export
  `path_scores` (small additive change to FinalizeSelector; the selector is SHARED
  with qwen36_a3b → parity care + its own quality gate), OR (b) approximate with
  candidate_ids pre-transition order (cheaper, may lower tree quality). Decide (a)
  vs (b) before building tree_build.
- **Per-row depth/RoPE.** kernels.hip: QkNormRopeKernel (line 68; angle
  `(pos_base+i)*rope_inv[j]` line 107), AttnKernel (141) / AttnKernelMH (237;
  `gpos=pos_base+i`), KKvWrite (478). Replace scalar `i` with a per-row depth[];
  Runtime::Forward (runtime.cpp:502) must carry positions + ancestor mask.
- **Verify attention mask.** gufo KAttn = WMMA core n≥32, scalar below (verify is
  n≤17 → scalar). Add the ancestor-bitmask test for tree-node keys.
- **KV compaction (THE hard, gufo-specific part).** runtime.cpp:199-262: SWA
  layers use a ring (`ring_rows_ = sliding_window + kPrefillChunk + 16`), global
  layers a full `[limit][kv_dim]`; both F32. ~39 SWA + 13 global (read `geo_.swa`).
  Prefer scratch-KV-for-tree-nodes + copy-accepted-path→sequential slots (avoids
  in-place ring compaction); handle ring wraparound + both pools in one launch.
- **Verify-loop integration.** text_runner.cpp:262-367 DecodeStep. Keep the linear
  path as a clean fallback (tree only when C1 + lattice present). Note line 358:
  today rejected rows' KV/taps are "rewritten by the next committed pass" — a tree
  breaks that assumption, hence tree_move_kv.
- **Drafter hidden gather.** Next Draft() must resume from accepted-path context;
  Inject(s, keep) re-feeds the ring, tree needs per-node gather of the 5 taps.

**Validation:** greedy SHA gate (byte-identical) + muse_ab decode A/B +
multi-turn/continuation (KV compaction) + EOS/cancellation + seeded replay.
Preserve Q8_1 arithmetic (changing reduction order breaks byte-identity).

**Host prototype — COMPLETE (2026-12-22):** `docs/models/muse-glimmer/tree_verify_ref.py`
is a validated host-side reference for `tree_build`/`tree_meta`/`tree_accept`/
`tree_move_kv` (best-first over the per-position top-k lattice; ancestor-bitmask;
sequential gather of the accepted path). `validate()` passes (invariants: ≤16 nodes,
parent row < child row, depth=parent+1, masks reference only earlier rows) and
`demo_gain()` shows the mechanism (a trap-branch lattice: linear accepts 0, tree
accepts 3 via branching). It is a DESIGN reference, NOT a perf measurement — the
real gain needs the trunk to score branched tokens (kernel work). It resolves the
path_scores question for a first tree: build_tree ranks by lattice order
(candidate_ids PRE-transition proxy), which is byte-identical-safe because the trunk
re-verifies every row; exporting path_scores is an optional later fidelity
refinement. Kernel surgery (per-row depth RoPE + ancestor-mask attention + KV
staging/gather across SWA-ring AND global) remains 8-15h and is the next run's work.
Reference also: lxe/mgx (Rust, "15×16×16 bilinear Markov lattice" → 16-node tree
via Exponential-Race, exact ZE / monotone MZE +15-35%).

## T3 — Q4_K→Q8_0 load-time pre-dequant — PROMISING-UNINVESTIGATED

- Opportunity: +9–15% e2e est (E1 GEMM ceiling +12–20%).
- Files: runtime.cpp weight load path; quality study required.
- Obstacles: +~13 GiB resident; requant error; load time.
- Next action: confirm headroom in OS-visible/GPU carve; prototype dequant-on-load.

## T4 — W4A8 runtime dispatch — SUPERSEDED (fq4 dispatch inert; see idea #3)

- fq4 W4A8 dispatch is INERT on this checkpoint: `fq4_check_q4k` finds 0/416 trunk
  matrices uniform (FQ4 needs one uniform scale across Q4_K's 8 sub-blocks), so all
  fall back to Q8_1. Not a lever unless weights are re-quantized uniform.
- The real W4A8 lever is the blocked GEMM port (snailbrainx `w4a8_blocked`,
  22.5 TMAC/s ≈82% ceiling, per-256-group `sum_256` sidecar) — see
  UNCONVENTIONAL_IDEAS idea #3 / OPTIMIZATION_KNOWLEDGE. Large kernel port, needs a
  quality gate (W4A8 alters FP rounding).
- Next action: if pursued, scope the `w4a8_blocked` port for verify GEMM shapes;
  benchmark vs current Q8_1 batched GEMM at n≤17 before integrating.

## T5 — Chunk 2048 w/ host-RAM-aware admission — PROMISING-UNINVESTIGATED (low)

- Opportunity: ~+2% prefill; unblock prior E8 state gate.
- Next action: compute admission budget from free host RAM; re-run E8 gate.

## REJECTED (do not repeat without new justification)

- Q8_0 drafter (prior E4a): slower e2e.
- Q4_K tile geometry retuning (prior E1): production tile best-in-class.
- Always-full draft width (EXP-1, this session): regresses prose decode-greedy
  -3.9%; adaptive shrink-to-4 policy confirmed still beneficial. See OPTIMIZATION_LOG.