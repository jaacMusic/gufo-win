# NeuralSplice review (2026-12-27)

Review of `github.com/joshuaswarren/neuralsplice` @ `45d9f36` (2026-12-27,
Apache-2.0, 577 stars, 551 commits) for policy and method portable to this
engine. Not a kernel source: NeuralSplice is a *compositor* that sits above
unmodified engines (llama.cpp, Strata, vLLM, MLX, …) behind one OpenAI port,
so what transfers is draft-control policy, cost models, and measurement
discipline — not plumbing we would have to run. Models in focus:
**Qwen4-35B-A3B**, **Qwen3.8-Flash-Next**, **Muse Glimmer 1.5**.

## What it is, and how much to trust it

- Three tiers of control: a front-door router (fits per-engine prefill/decode
  cost curves, plans crossovers by prompt length), Tier-1 "Neural Reflex"
  (sub-5 µs CPU decisions: how many tokens to draft this round), and Tier-2
  "Neural Conductor" (an ANE/NPU advisory tile that never stalls decode).
  Plus `xkv-bridge` (cross-engine KV handoff), the OECP-1 engine protocol,
  and Lean 4 / TLA+ rollback proofs.
- The README is hype-heavy (it even asks coding agents to star the repo), but
  the engineering docs under it are fail-closed and honest: the Strata
  integration doc keeps every hardware number "fail-closed until a CUDA host
  runs them", and the verify-cost note calls itself "a planning model with a
  stated error, not a law" with its own causal story marked unknown. The code
  I read (`adaptive_k.zig`, `draft_budget.zig`, `hybrid_drafter.py`) is
  careful, cites its papers, and is lossless by construction — the target
  model still decides every emitted token.
- It commits its evidence: `receipts/` holds ~1,600 files of dated runs
  (receipt.json + meta.json + panel prompts + raw logs + rerun scripts), and
  doc numbers are re-fitted from those receipts by checked-in scripts
  (`tools/verify_cost_fit.py`). This receipts discipline is the single most
  transferable habit in the repo.
- Their hardware is NVIDIA / Apple / GB10 — no Strix Halo, no gfx1151. Every
  tok/s figure is a vendor claim until we reproduce it. They do benchmark
  Qwen4-35B-A3B (our model) on RTX 3090 / 5060 Ti / M1 Max with ngram-simple,
  DFlash2 and draft-MTP drafters, and their own cost model explains why
  managed decode tops out near 1.06–1.16x on those cards.
- Apache-2.0: anything we port follows our NOTICE /
  THIRD_PARTY_NOTICES.md convention.

## What we already have (so the ports are not oversold)

- Acceptance-EMA adaptive draft width with a hysteresis band exists: Glimmer
  DFlash2 shrinks to quarter width below EMA 0.15 and restores above 0.20
  (`muse_glimmer/text_runner.cpp`); qwen has `DFlashDraftPolicy::kAdaptive`;
  bench exposes `--draft-policy fixed|adaptive` plus `--min-draft-tokens`;
  DS4 runs DSpark model-owned adaptive width.
- The MTP policy layer is static probability gates (Flash-Next: 0.85 greedy /
  0.95 sampled / 0.6 batch-drop, depth ≤ 7, `qwen38_flash_next/mtp_policy.hpp`),
  and MTP-vs-DFlash2 selection is manual/config, not measured —
  SUPERROC-REVIEW Tier-1.1 already queued Super Roc's `timed_router.hpp` for
  exactly this gap.

## Ranked borrowables

### Tier 1 — draft-control policy

1. **Cost-aware depth selection + park/probe + persistence
   (`layer-splice/native/splice-core/src/adaptive_k.zig`, 881 lines; driven
   from `metacontroller.zig`).** Picks K per round by expected emitted tokens
   per *measured* wall-ms, not acceptance alone: an acceptance EMA decayed
   over ~5 rounds seeded from a per-box prior; a request parks at K=0 only
   when speculation loses even one standard error above its acceptance;
   parked requests re-probe with two full-depth rounds at exponentially
   longer intervals, so a load spike cannot park a request forever; switch
   and depth margins (0.06 / 0.03) hysteresis the VERIFY-shape change. State
   persists per box+model (`--mc-state`), so a restart starts calibrated.
   Port = the policy math plus a round-cost tap around the EMA we already
   have; it overlaps Super Roc's `timed_router` — read both, port one policy.
   Highest value because it upgrades existing acceptance-only width shrinking
   into measured-cost depth choice with recovery.

2. **MoE verify-cost model (`docs/moe-verify-cost-model.md` +
   `tools/verify_cost_fit.py`).** Fitted to Qwen4-35B-A3B receipts on
   consumer cards: `verify_ms / plain_step_ms ≈ 0.54 + 0.46 × rows_per_round`
   (3 receipts, max residual 8.5%); with a free drafter and 100% acceptance
   the speedup ceiling is 1.38x (K=1) → 1.69x (K=3) → 2.19x (K=∞), and "a
   better drafter alone does not buy multi-x on this model; fewer rows or a
   cheaper row would". Their CUPTI receipt shows quantized GEMV is 62–65% of
   GPU time (weight-traffic bound). **Action for us:** re-fit the same
   a+b×rows curve from our own gfx1151 receipts. On unified memory a batched
   verify row should cost far less than their 0.46 (weights stream once per
   pass, amortized over rows) — if our b is small the ceiling is higher and
   items 1/3/4 pay off more; if b matches theirs, drafter-quality work is the
   wrong lever. One script-day that frames every future draft decision.
   Cheapest high-value item in this review.

3. **Dual-drafter arbitration (`composer/src/hccomposer/hybrid_drafter.py`,
   the aurora-lily#140 pattern).** Two drafters with different
   cost/acceptance profiles — a cheap sliding-window one (DFlash2 analog) and
   an expensive full-context MTP head. The cheap one runs by default;
   acceptance decay past the window edge triggers a fixed probe of the
   expensive one; whichever measured faster locks, with a cooldown between
   decisions; the inactive drafter's caller keeps its cache warm so a handoff
   is free. Pure and deterministic — no clocks or sleeps, the caller supplies
   measurements — so it ports to C++ inside `speculative_verifier` nearly
   as-is. Directly answers the manual MTP-vs-DFlash2 choice on
   Qwen4/Glimmer.

4. **Draft-budget co-optimization (`draft_budget.zig`, FuseSpec
   arXiv:2612.37709 Eq. 9/21-24).** Solves jointly for the verify width r
   and how many next-round drafts to prepare (each continuing from a guessed
   prefix length), maximizing E[accepted] + Pr(draft ready) − γ·|K| −
   Σ row_cost(r), with caller-measured per-width row costs (their MoE note:
   a GB10 verifies 16 rows for about the price of one; a consumer card pays
   about half a plain step per row). O(rows×M) search, MAX_ROWS 16. Natural
   follow-on to 1 once item 2 gives us measured row costs.

### Tier 2 — measurement discipline

5. **Parity gates, bisect, and a promotion floor.** Spec/split modes serve
   only after an exact-parity gate against a single-engine reference; runs
   emit `bitexact.trace.v1` staged traces and `bisect` pins the first
   diverging stage between two runs. The front door also holds itself to a
   floor: the managed path keeps the port only if it beats the fastest native
   standalone server (identical text and token counts, lower median and total
   wall on a short trial, plus a separate 128-token identical-token-ID
   trial); on a tie or slowdown it drains and exits 75 so the supervisor
   switches. We have `tools/bench/speculative-corpus.py` (AR vs speculative
   traces); the bisect-to-first-divergence tool and the self-yielding
   promotion floor are the adds.

6. **Receipts for every headline number.** Dated `receipts/<date>-<topic>/`
   dirs with receipt.json, meta.json, panel prompts, raw logs and a rerun
   script; docs cite receipts and scripts re-fit them. Our repo root carries
   loose `bench-*.log` files; pointing BENCHMARKS.md at committed receipts
   (or an `artifacts/` convention) would make future reviews verifiable the
   same way. Low cost, and it matches how SUPERROC-REVIEW-style comparisons
   are argued.

7. **Profile the machine before any policy; unmeasured prices as
   unprofiled.** `splice tune` / `profile-host` measure sustained RAM
   bandwidth, storage sequential/random read and live power mode before the
   model loads; KV spill to SSD is admitted only when measurements allow and
   is deferred on battery. Quantities that cannot be measured are recorded as
   unmeasured and priced the same as unprofiled — nothing is estimated.
   Unified memory makes the spill policy moot for us, and we already own the
   ceilings (`tools/bench/gfx1151_peak.hip`); the fail-closed norm and
   power-mode-aware policy are what transfer.

### Tier 3 — read-only interest

8. **MTPLX note (`docs/mtplx-mtp-note.md`).** For hybrid GDN targets whose
   recurrent state cannot be trimmed: "don't trim — verify into private
   post-state and commit only the rows the accepted prefix needs" (rollback
   by reconstruction, not cache mutation). We already keep segment start
   state for recurrent rollback in the Flash-Next kernels, so this is
   confirmation plus edge-case framing, not a new mechanism; the vendored
   ArraysCache leak fix (a dead graph node + buffer per layer per token,
   patched via runtime capability probe) is worth a look if long runs ever
   show the same here.

9. **Expert-heat profiler (`expert_heat.zig`).** Online per-layer EMA over
   routed expert ids (zero offline calibration, converges in ~1/α steps,
   tracks drift) plus a *lossless* expert→tier permutation — index map only,
   weight content byte-identical, parity holds by construction. The fast/slow
   tier split is moot on unified memory where everything is resident, but the
   profiler alone could inform expert batch ordering or prefetch in our MoE
   kernels. Speculative for us; read, don't port yet.

10. **DSpark prefix scheduler (`prefix_scheduler.zig`,
    arXiv:2607.05147).** Per-request verify lengths maximizing τ*·SPS(B) from
    self-profiling step curves, with a calibrated positional acceptance prior
    when the drafter emits no confidence head. Only relevant if we go
    multi-slot/batched verify; the Super Roc lineage already carries DSpark.

## Skip

- **xkv-bridge / OECP-1 / cross-engine routing**: we are one engine on one
  box; no handoff or capability-negotiation need. Interesting only if gufo
  ever composes under an external door.
- **Neural Conductor (ANE policy tile)**: the advisory pattern (small policy
  tile on a non-GPU accelerator, seqlock shared-memory page with expiry,
  torn/stale advice ignored, never stalls a token) is elegant, but theirs is
  ANE-only and experimental, and our NPU work is prefill offload
  (NPU-BRIEF). Revisit only if NPU-side steering or drafting ever lands here.
- **Lean 4 / TLA+ proofs**: overkill at our scale; their rollback protocol is
  simpler than our executor's, and our existing bit-exact panels cover the
  practical risk.
- **Lane-boundary enforcement (`tools/boundaries.py`)**: a monorepo concern;
  our CMake tree already scopes models.

## Suggested order

2 (cost-model re-fit on our receipts — one script-day, frames everything) →
3 (arbitration pattern, small, pure logic) → 1 (adaptive-K policy; read
against Super Roc's `timed_router` first, port one) → 4 and 5 as follow-ons.
All of it is policy and method, not kernels: no GPU work is required to
start, and each item is verifiable against the parity panels we already run.