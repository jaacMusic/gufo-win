# UNCONVENTIONAL IDEAS — Muse Glimmer research log (2026-12-21 mission)

Format per idea: problem / why current approach is insufficient / mechanism /
expected impact / risks / prototype status / experiments / lessons / next.

## Candidate ideas (pre-experiment, to validate or kill with measurements)

1. **Exact draft-tree verification (Form A).** Problem: linear dflash2 accepts
   only one path; prose acceptance is 12–15%. Verify runs one candidate sequence
   per round, wasting idle batch capacity at n≤17. Mechanism: best-first tree
   over the drafter's per-position top-k lattice, verified in ONE pass inside the
   existing 16-row forward; accept the longest trunk-consistent root path.
   **Online research (2026-12-22) refined the estimate — see below.**
   - **Reference blueprint = lxe/inference-optimization `token-tree-verification.md`
     ("Form A", DDTree)**: 5 pieces, all in-graph, no host read — (1) tree_build
     best-first by cumulative path prob, stop 16 nodes, node=`parent<<32|token`;
     (2) tree_meta per-node token/position(prefix_len+depth)/depth/ancestor-bitmask;
     (3) verify attention = existing fused kernel + ONE test (tree-node keys: query
     attends only to keys whose bit is set in its ancestor mask; a per-row DEPTH
     array supplies RoPE position AND SWA-window start); (4) tree_accept walk vs
     target argmax → accepted length + rows; (5) tree_move_kv copy accepted path
     K/V into sequential slots in BOTH KV pools (full-attn + SWA) in one launch +
     gather drafter hidden rows by accepted node. Measured overhead ~26us/cycle
     (build+meta+accept 13.5us, move_kv 5.4us, gather 7.4us); kernels only ~7.2KB.
     This makes the kernel work MORE tractable than a from-scratch 8-15h guess.
   - **GAIN CORRECTION (critical):** earlier "+8-23%" was too optimistic. Form A's
     real C1 gain is ~**6-14%** (official challenge 1-user +6.0%; local wall
     -12.3% at 1 user) and is **C1-ONLY** — every 2+ request extension was killed
     (tree16@2-4req: acceptance +10.7% but throughput -5.5%). WHY: at 1 request
     decode is WEIGHT-BOUND (extra rows ~free), so accepted-length gain is profit;
     with more requests extra rows cost real work. Maps to gufo-win (dense 30B,
     ~15.4 GB/Forward regardless of rows, bench is C1) — premise holds, but the
     production win is SINGLE-USER only.
   - **#1 RISK = bit-stability, NOT correctness.** Tree changes row positions →
     BF16 near-tie argmax can flip → output changes; byte-identity is NOT
     automatic and the 512-token SHA gate may miss rare flips. Their fix list: a
     chain-shaped tree must match chain16 BIT FOR BIT first; RoPE position =
     prefix+depth; ancestor mask INSIDE the fused verify kernel (a flat-layout
     mask variant FAILED parity). gufo-win implication: put the mask test in
     AttnKernel (the verify path), and prove chain-tree==linear bit-for-bit BEFORE
     building the branching tree. Also verify the tree path actually ACTIVATES.
   - **Target reasoning/code (acceptance 27-61%, adaptive already full width →
     tree ≈ free), NOT prose** (EXP-1: forcing width regressed -3.9%).
   - Status: **host prototype BUILT + VALIDATED + COMMITTED**
     (`docs/models/muse-glimmer/tree_verify_ref.py`, commit 4643d5fd1):
     build_tree/tree_meta/accept_tree/move_kv + assert-tested validate() and a
     demo_gain() (linear 0 vs tree 3 on a trap branch). path_scores question
     RESOLVED for a first tree: lattice (candidate_ids) order is byte-identical-
     safe; exporting path_scores (qwen36_a3b-shared selector) is an optional later
     fidelity refinement. Kernel surgery remains ~8-15h — see NEXT_RUN_BACKLOG T2.

2. **Q4_K→Q8_0 load-time pre-dequant.** Problem: decode GEMM reads ~15.4 GB of
   Q4_K weights/round at only ~134 GB/s. Mechanism: dequantize to Q8_0 once at
   load so the hot GEMM runs a faster kernel (prior E1 microbench: +12–20% GEMM
   ceiling). Expected +9–15% e2e. Risks: +~13 GiB resident, requant error needs a
   quality study, load time. Status: candidate.

3. **Blocked W4A8 GEMM port (snailbrainx) — universal decode+prefill lever.**
   Problem: gufo verify GEMM runs ~134 GB/s vs ~240 ceiling. snailbrainx (same APU)
   hits 220–239 GB/s / 22.5 TMAC/s (~82% WMMA ceiling) with a blocked wave64 W4A8
   GEMM whose per-256-group `sum_256` sidecar handles Q4_K's 8 sub-blocks. gufo's
   in-tree FQ4 repack is INERT here (0/416 uniform matrices → all fall back Q8_1),
   so this is a NEW port (`w4a8_blocked.{hpp,hip}`), not a dispatch toggle. Expected:
   large (closes the 134→240 gap on every GEMM). Risks: big kernel port, numerical
   parity (W4A8 alters FP rounding, +0.00049 NLL on snailbrainx — needs quality gate).
   Status: candidate, high effort. (Supersedes the old "fq4 W4A8 dispatch" idea.)

3b. **fq4 W4A8 dispatch toggle — DEAD for normal Q4_K files.** `fq4_check_q4k`
   finds 0/416 trunk matrices uniform; FQ4 0-ULP repack needs one uniform scale
   across all 8 sub-blocks. Every matrix falls back to Q8_1 → prefill unchanged.
   Integration stays in-tree but is not a lever unless weights are re-quantized
   uniform (a quality/memory trade, not investigated).

4. **Chunk 2048 with host-RAM-aware admission budget.** Problem: prior E8 blocked
   by per-session state capacity gate (~200 MB short). Mechanism: size the
   admission budget from actual free host RAM. Expected ~+2% prefill. Status:
   candidate, low priority.

5. **Adaptive draft-width policy may be stale. — RESOLVED / REJECTED by EXP-1.**
   Problem was: the shrink-to-4 logic (text_runner.cpp:295-307) cites "6 t/s
   drafted vs 10.5 plain" measured PRE-E6–E10; verify is faster now, so maybe
   full width (15) is no longer a net loss on prose. **EXP-1 disproved this:**
   forcing `want = MaxDrafts()` (15) always REGRESSED decode-greedy (prose) from
   20.4 → 19.6 median (−3.9%), while reasoning cells were unchanged (adaptive
   already runs full width there). The shrink policy is still correct/beneficial.
   Lesson: verify row count is NOT free at low acceptance — more draft rows cost
   more than the extra accepted tokens justify. This bounds any "more rows/round"
   idea (incl. tree verify) on prose; trees only pay on high-acceptance
   workloads. Status: REJECTED (kept adaptive policy). See OPTIMIZATION_LOG EXP-1.

(none promoted/prototype yet this session; idea #5 tested and rejected)