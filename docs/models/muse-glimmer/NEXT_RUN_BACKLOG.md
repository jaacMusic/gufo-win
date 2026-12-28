# NEXT RUN BACKLOG — Muse Glimmer (2026-12-21 mission)

Statuses: DONE / IN PROGRESS / AWAITING VALIDATION / PROMISING-UNINVESTIGATED /
REJECTED. Every unfinished task must appear here with its exact next action.
Ranked by expected value from MISSION-REPORT.md §5 + this session's findings.

## T0 — Continuation-cache snapshot restore REPLAYED instead of LoadState — DONE (2026-12-28, commit ef10eebff, pushed)

**Implemented (Option B) + verified + KEPT 2026-12-28. Measured: cached TTFT 28/39 ms vs
cold 397 ms ≈ 14× on repeated/conversational prompts; `cache_restore_ms` 18.7/26.7 ms =
pure `LoadState` bulk copy (~0.11–0.15 ms/token vs the old ~2.47 ms/token full-prefill
replay); `prefill_tokens=0`; cold greedy SHA 4/4; restored output byte-identical; draft
acceptance preserved. Does NOT change decode tok/s or cold-prefill tok/s** — a TTFT/UX
win, not a headline tok/s lever. **No longer a backlog item.** (Side effect: cached
prompts now make the `muse_ab.py` prefill cell a ~30 ms cache hit — see EXP-3.)
Decode-GEMM re-profile is DONE (EXP-3 below, batch 9–16 dispatch fix kept);
EXP-4 (multi-matrix small-M projection merge kept; drafter + prefill profile
done; always-full-width retest rejected again) is below too — verify GEMM ≈110 ms
at rows=16, decode-greedy 24.0 / effort-low 45.5 / effort-xhigh 38.4.
Next priorities: **T4 blocked-W4A8 kernel port** (the remaining verified gap:
135–147 GB/s GEMM vs 187–213 GEMV vs ~240 hw; also the prefill compute ceiling
~21 TFLOPS) or **T2 tree-verify** (highest accepted-tokens lever; 8–15 h kernel
surgery); T3 re-evaluate first.

**Fix shipped:** `RestoreOrFork` (text_runner.cpp) now restores UNCONDITIONALLY —
`LoadState(snap->state, snap->tokens.size())` + `LoadRing` + `RestoreLogits`, then
`s.tokens = snap->tokens` plus a new `State::set_position(snap->tokens.size())`. The dead
`rows_valid`-gated fast path AND the full re-prefill replay path are both DELETED (+19/−39
lines, text_runner.cpp only). Everything below is the pre-fix diagnosis, kept as historical
record.

**Symptom (server log `muse_serve_s1base.err.log`):** every repeated prompt pays
`cache_restore_ms` ≈ full prefill. 3232-token prompt: cache-MISS ttft 7729–8194 ms
(prefill_tps 397–420, prefill_tokens=3232) vs cache-HIT "restore" 8130–8180 ms
(prefill_tokens=0, cached_tokens=3232). 201-token chat turn: miss ttft 642 ms vs hit
restore 650 ms. Slope ≈ 2.47 ms/token both = prefill rate. `queue_ms` ≈
`cache_restore_ms` (intrinsic admission cost, not queueing). Server reports
`cache=memory`/`cached_tokens=N` while doing a full recompute.

**Root cause (src/models/muse_glimmer/text_runner.cpp `RestoreOrFork` ~:520):** two
paths — FAST (~:529) requires `rows_valid = (s.tokens == snap->tokens)` → `LoadState`
(bulk hipMemcpy H2D of the KV blob) + `LoadRing` + `RestoreLogits`; SLOW (~:553,
"state diverged") replays ALL snapshot tokens through `Runtime::Forward` in kPrefillChunk
chunks = full prefill recompute. The pooled state's token history has advanced past the
prefill-checkpoint snapshot, so `rows_valid` is never true → every repeated prompt
replays. `StateSnapshot` (~:130) DOES store the KV blob (`Runtime::SaveState`), drafter
ring, tokens, frontier logits — KV captured but unused. `SaveState`/`LoadState`
(runtime.cpp ~:778/~:826) are plain bulk `hipMemcpyAsync` D2H/H2D over the KV valid region
(per layer K+V, SWA ring-wrap split into ≤2 contiguous blocks) — fast (<1 s for ~344 MB).
So the fast path, if taken, restores in ~0.3 s, not 8.1 s.

**Not new since E5, but never measured:** E5 (EXPERIMENTS.md) added the cache and
verified "snapshot restore == fresh full-prompt prefill bit-identical", but E5's perf test
was a LIVE-HIT multi-turn (turn-2 prefills 26/249, −89%) — it never measured the
snapshot-restore path on a repeated identical prompt, so the replay cost went unseen.

**Fix options considered (historical — B was implemented):**
- (A) On release, rewind the pooled state to the prefill checkpoint (truncate tokens + KV
  ring) so the next identical prompt matches `rows_valid` → fast path. Moderate risk.
- (B) Relax the fast-path guard: if a valid snapshot exists for the request prefix, run
  `LoadState`+`LoadRing`+`RestoreLogits` (overwrite) regardless of `rows_valid`. LoadState
  fully overwrites the KV valid region so prior contents don't matter; same ops as the
  existing fast path. Simplest — but confirm the fast path was ever exercised.
- (C) Incremental: restore the checkpoint, then prefill only the suffix (request tokens −
  checkpoint tokens). Ideal for multi-turn; most work.

**Risks / open questions:** (1) taps — the 5-layer hidden-state buffers fed to the drafter
via hipMemcpy2D are NOT in the snapshot and NOT restored by the fast path; the existing
fast path already omits them (shipped, considered correct), so either taps recompute lazily
or it's latent. Stale taps would LOWER draft acceptance (verifier keeps output exact) →
watch muse_ab decode for a regression. (2) Scheduler must handle the empty/short suffix
after restore. (3) Confirm `LoadState` is safe into a diverged state (it overwrites the
valid region; rows beyond the restored position are invalid anyway). (4) **Resolved:** the
taps risk did NOT materialize — Gate 2 draft acceptance 15.4%/21.3% vs baseline
14.6%/21.3%; Gate 3 (`muse_ab.py`) was skipped as low-risk because the fix does not touch
decode.

**Validation (all run before keeping):**
1. Cold greedy SHA gate `muse_greedy_fix.py` — **PASS 4/4** vs muse_greedy_final.json
   (cold path byte-identical, no regression).
2. NEW repeated-prompt gate `muse_multiturn.py` — **PASS**: restored output byte-identical
   (IDENTITY OK); `cache_restore_ms` 18.7/26.7 ms (0.11–0.15 ms/token bulk copy) vs the old
   ~2.47 ms/token replay (8.1 s for a 3.2K prompt); `prefill_tokens=0`; cached TTFT
   28/39 ms vs cold 397 ms ≈ 14×.
3. `muse_ab.py` A/B — **NOT run** (low risk: the fix does not touch decode, and Gate 2 shows
   acceptance preserved, so the taps/acceptance risk did not materialize).

**Resolved:** `s.tokens` diverged because the pooled state carries the PRIOR TURN's advanced
prompt+generated tokens, never the checkpoint prefix — so neither a rewind-on-release (A) nor
a suffix-incremental (C) scheme was needed. Option B (unconditional restore) was the
smallest safe change; implemented, rebuilt and gated the same session.

**Code-level refinement (read 2026-12-28):** `RestoreOrFork` (text_runner.cpp:520-574) —
the FAST path (:529-551) only reloads KV (`LoadState`) + drafter ring (`LoadRing`) + logits
(`RestoreLogits`) and sets logits_row/chat/channel/header. It does NOT set `s.tokens`/
`s.position` and does NOT restore taps, because it ASSUMES `rows_valid` (the pooled state is
already at the checkpoint; only shared pool buffers were clobbered by other requests). ⇒
**Option A (rewind the pooled state to the checkpoint on release) is the least invasive:** it
makes `rows_valid` true and runs the existing fast path unchanged. Option B (relax the guard)
must ALSO set `s.tokens`/`s.position` AND resolve the taps gap (verify taps are recomputed on
the first post-restore decode Forward, or save/restore them). **Resolved:** B shipped, not A —
it sets `s.tokens` plus the new `set_position`, and the taps gap never bit (acceptance held).
No rewind point on the release path was needed.

**State-class constraint (read 2026-12-28, muse_glimmer/text_runner.cpp:79-112):** the Muse
`State` had NO `set_position` (the T0 fix added one) — only `AddPosition(n)` (increment) and
`Invalidate()` (reset).
`Invalidate()` sets `position_=0`, clears `tokens`, resets `chat_/channel_/header_/logits_row_`,
and — critically — calls `model->runtime->Reset()` (wipes the KV buffers) + `dflash->injected=0`.
So **Option B is NOT a simple guard-relaxation**: on a diverged state (`position_` > checkpoint)
`AddPosition` cannot rewind, so it needs either (i) a new `set_position` setter on `State` (small
interface add), or (ii) `Invalidate()` first (position_=0 → `AddPosition(len)` works) — but then
`LoadState` runs AFTER `runtime->Reset()`, and it must be confirmed Reset does not free the KV
allocations LoadState writes into (the current fast path calls LoadState into LIVE buffers, never
after Reset). Option A (rewind-on-release) sidesteps this entirely IF the release path can reset +
reload. **Resolved:** the state is NOT Reset before `RestoreOrFork` — it arrives diverged,
which is exactly why `rows_valid` never fired — so option (i) shipped: the new
`State::set_position` setter. `Invalidate()`/`runtime->Reset()` stay off the restore path;
`LoadState` still writes into live KV buffers.

## EXP-4 — Multi-matrix small-M projection merge + drafter/prefill profile — DONE (2026-12-28, kept)

**Three follow-ups to EXP-3; full tables in OPTIMIZATION_LOG / BENCHMARK_RESULTS EXP-4.**
- Always-full-width retest: REJECTED again. `muse_ab.py 3 full1` decode-greedy 22.1 /
  effort-low 42.0 / effort-xhigh 34.7 vs EXP-3 22.2 / 41.8 / 35.3; prose acceptance
  drops 21%→17% at 15 drafts. Reverted; adaptive shrink kept.
- **Multi-matrix projection launch (kept):** `MultiMatRows` + opt-in `kMultiMat`
  in `WKQuantA8BlockedWmmaGEMMKernel`; new `LaunchBatchedQuantGEMMPreQuantizedMulti`
  merges up to 4 Q4_K matrices (batch≤16, m<3k) into one `<128,16,4,8,1>` grid.
  Muse verify q/k/v/gate = one launch (68 CTAs; k/v each were 2 CTAs / 2 CTAs per
  40 CU wave); DFlash drafter q/k/v = one launch per layer. Greedy SHA 4/4.
  `muse_ab.py 3 mproj1/mproj2`: decode-greedy **23.9/24.0**, effort-low
  **45.4/45.5**, effort-xhigh **38.3/38.4**, prod 46.9/42.8. vs dfix1 +8.2/8.8/8.8%
  (≈11 ms/round; verify GEMM ≈121→110 ms ≈135 GB/s). vs s1base: +18.2/21.7/22.3%.
  Cold prefill unchanged (~400–412). Files: prefill_quant_gemm.{hpp,hip},
  prefill_quant_wave64.hip, ops/gemm.hpp, qwen38 w8a8_wave64.hip, muse runtime.cpp,
  muse dflash.cpp.
- **Drafter profile (reverted instrumentation):** draft = 22.8 ms GPU at b=16 /
  18.7 ms at b=5. Trunk lm_head re-run = 5.5 ms (24% of draft); ffn gu 5.8, down
  2.7, qkv 1.9, attn 3.34 (b=16) vs 1.17 (b=5), selector 1.34 vs 0.35. Drafter
  weight GEMMs ≈2.04 GB @ 128–137 GB/s (same WMMA ceiling).
- **Prefill:** not instrumented (arithmetic: 4 chunk-1024 forwards ≈171 TFLOP GEMM
  in ~8.3 s ≈21 TFLOPS; ~0.25 s weight-read floor) → compute-bound on the same
  WMMA kernel; T4 covers it, no separate leak found.
- **Done — no further action.** Next: T4 (kernel throughput) or T2 (tree verify).

## T0.5 / EXP-3 — Decode-GEMM re-profile + batch 9–16 tile fix — DONE (2026-12-28, kept)

**Direct profile (temporary hipEvent instrumentation, reverted) replaced the old
"134 GB/s" estimate.** Full width (rows=16): verify GPU 152.4 ms = GEMM 143.0 ms
(14.911 GB → **104 GB/s**) + non-GEMM 9.4 ms; shrunk rows=5: verify 127.7 ms
(GEMM 118.9 → 125 GB/s); rows=1 GEMV: 89.1 ms (GEMM 79.8 → 187 GB/s). GEMM is 94%
of verify; launch gap only ~0.3 ms; draft ~21 ms/round. Per-bucket rows=16: proj
44 GB/s (k/v m=256 = 2 CTAs — worst), aout 105, ffn_gu 135, ffn_down 115, head 137.
**Found + fixed:** `LaunchKQuantWmmaGEMMTyped` used BN=16 only for batch≤8; batches
9–16 ran BN=32 with an empty second tile half (1.3–1.5× slower per weight byte on
m<3k shapes). One-line fix: `batch <= 8` → `batch <= 16`. Greedy SHA 4/4. Clean
`muse_ab.py 3 dfix1` vs s1base: decode-greedy 20.3→22.2 (+9.4%), effort-low
37.4→41.8 (+11.8%), effort-xhigh 31.4→35.3 (+12.4%), prod 34.5→46.9 (acceptance-
confounded); cold prefill unchanged (~400). Full text: OPTIMIZATION_LOG EXP-3,
BENCHMARK_RESULTS EXP-3. **Done — no further action.** What remains is kernel
throughput: the batched Q4_K WMMA kernel streams at ~135–147 GB/s vs the rows=1
GEMV kernel's 187–213 and hw ~240 → T4/T2 below.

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

**EXP-3/EXP-4 measured input (2026-12-28):** full-width verify was 152 ms GPU (GEMM
143 ms, 104 GB/s); EXP-3 tile dispatch cut ≈22 ms and EXP-4 merged small-M projections
cut ≈11 ms → ≈119 ms verify GPU (GEMM ≈110 ms, ~135 GB/s) at rows=16; rows=5 shrunk
verify ≈128 ms pre-EXP-4 (proj merged too); draft ≈18–21 ms. Rows 1→16 cost only
~1.6× in GEMM time (weight-stream bound for a 16-row tile), so a tree that fits the
same 16 rows per verify pass pays ~the same verify as full-width linear and keeps
the extra accepted tokens — but the draft+verify round is ~140–145 ms, so the tree
must raise accepted tokens/round enough to beat that. The marginal cost of a row
below 16 is near zero only while m<3k tiles run the 16-token tile (EXP-3 dispatch);
≥17 rows step up to the 32-token tile. Drafter attention also scales with b=16 vs
b=5 (+2.2 ms in the drafter), another reason tree width should stay ≤16 rows.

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

- Opportunity: +9–15% e2e est (E1 GEMM ceiling +12–20%), **pre-EXP-3 estimate**.
- Files: runtime.cpp weight load path; quality study required.
- Obstacles: +~13 GiB resident; requant error; load time.
- **Re-check after EXP-3/EXP-4 (2026-12-28):** Q8_0 doubles weight bytes (14.9 → 29.8
  GB per verify round). Post-EXP-4 verify GEMM is ~110 ms at rows=16 and the current
  WMMA kernel only streamed 135–147 GB/s — a Q8_0 pre-dequant path must stream
  ≥ ~271 GB/s to break even on bytes (above the 240 GB/s hw ceiling) before any
  dequant-compute savings, plus +13 GiB resident and a quality gate. Do NOT start
  with this unless the Q8_0 batched GEMM is first micro-benched at ≥240 GB/s.
- Next action: micro-bench the existing Q8_0 batched WMMA/GEMM at rows=16 on the
  verify shapes; only then decide.

## T4 — W4A8 runtime dispatch — SUPERSEDED (fq4 dispatch inert; see idea #3)

- fq4 W4A8 dispatch is INERT on this checkpoint: `fq4_check_q4k` finds 0/416 trunk
  matrices uniform (FQ4 needs one uniform scale across Q4_K's 8 sub-blocks), so all
  fall back to Q8_1. Not a lever unless weights are re-quantized uniform.
- The real W4A8 lever is the blocked GEMM port (snailbrainx `w4a8_blocked`,
  22.5 TMAC/s ≈82% ceiling, per-256-group `sum_256` sidecar) — see
  UNCONVENTIONAL_IDEAS idea #3 / OPTIMIZATION_KNOWLEDGE. Large kernel port, needs a
  quality gate (W4A8 alters FP rounding).
- **Confirmed as the direct remaining lever by EXP-3/EXP-4 (2026-12-28):** the
  batched Q4_K WMMA kernel streams the big-M buckets at 135–147 GB/s even after
  EXP-4 fixed the small-M dispatch (proj q/k/v/gate merged; ffn_down/aout 115/105
  at 52 CTAs) and EXP-4's batch 9–16 tile fix; the rows=1 GEMV kernel hits 187–213
  GB/s on the same matrices and hw ceiling is ~240. Drafter weight GEMMs and
  prefill hit the same kernel ceiling (prefill ~21 TFLOPS effective, compute-bound).
  Kernel surgery (or a low-occupancy-cost Q4_K batch kernel) is the ~110 ms →
  ~65–80 ms verify-GEMM path at full width (~+20–30% decode; also lifts prefill
  and draft). GEMV's launch config is a known-good reference (128 threads,
  launch_bounds(…,4), no smem staging).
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
  Re-tested after the EXP-3/EXP-4 speedups (EXP-4 `full1`): decode-greedy 22.1 vs
  22.2, effort cells flat; prose acceptance 21%→17% at 15 drafts. Still rejected.