# UNCONVENTIONAL IDEAS — Muse Glimmer research log (2026-12-21 mission)

Format per idea: problem / why current approach is insufficient / mechanism /
expected impact / risks / prototype status / experiments / lessons / next.

## Candidate ideas (pre-experiment, to validate or kill with measurements)

1. **Draft-tree verification.** Problem: linear dflash2 accepts only one path;
   prose acceptance is 12–15%. Current verify runs one candidate sequence per
   round. Mechanism: verify a small draft *tree* in one batched pass (shared
   prefix, branching tails) and accept the longest matching path, raising
   accepted tokens/round without more GEMM weight traffic. Why insufficient now:
   linear speculation wastes the idle batch capacity at n≤17. Expected: largest
   decode lever (acceptance-bound). Risks: per-row-depth RoPE, tree-tail KV
   compaction, cancellation/rollback correctness; riskiest change. Status:
   candidate — see NEXT_RUN_BACKLOG.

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