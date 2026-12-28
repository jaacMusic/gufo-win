# Qwen4-35B-A3B experiments

Short decisions behind the Qwen4 port. Dates are 2026-12-04 unless noted.

## 2026-12-28 session: timed routing made sample-aware

A console launch with `Draft = timed` ran near MTP's speed only because the
console's default sampled decoding (`--temperature 1 --top-p 0.95 --top-k 20`,
think on) invalidated the router's whole trial: `TimedRouter::Classify`
rejected every sampled cycle (`kSampled`), so all 32 trial observations were
invalid, the router logged `timed drafter routing gave up; keeping the locked
route` (`trial_exhausted`), and the engine kept the configured DFlash2. Live
server logs showed no `decided` line ever under sampled chat, and sampled
turn acceptance dropped to 20% where the MTP side would have won.

Fix: sample-awareness in `timed_router.hpp` / `engine.cpp` — drop the sampled
flag from `TimedSampleFlags`/`TimedInvalid` and let sampled cycles fill the
trial and post-decision watch windows like greedy cycles (the target verifies
every draft either way, so elapsed-per-accepted remains the real serving
cost). CPU tests updated; added a test that sampled-shaped cycles complete the
trial, fill the 12-cycle watch and trip `retrial_now` at the 24-cycle
cooldown.

Verified: greedy `timed_probe.py` parity still 2/2 token-identical, with
`dflash_faster` then `mtp_faster` decisions on `build\gpu-test\gufo.exe`.
Release binary sampled A/B (temperature 1, top-p 0.95, top-k 20, think off,
`--mtp-policy survival --prompt-lookup --mmproj`):

- short 2-prompt panel (512 tok): timed 89.3 / 68.6 tok/s wall vs MTP
  86.6 / 65.6 and DFlash2 90.9 / 45.4; summed wall time 7.76 s vs 8.29 / 9.04
  (best overall), router logged `re-measuring: locked side slipped` →
  `no_mtp_accept`;
- depth 4718-token prose prompt (512 tok, server decode tok/s): timed 84.8 vs
  DFlash2 80.7 (+5.1%) vs MTP 54.2 (+56%); router `dflash_faster` →
  re-measuring → `dflash_faster`. Receipts:
  `%TEMP%\opencode\timed-sampled-ab-20261228-005835` and
  `%TEMP%\opencode\timed-sampled-depth-ab-20261228-010009`.

**Verdict: ACCEPTED** — sampled requests now route on measured serving cost
instead of aborting to DFlash2; greedy parity unchanged and timed is fastest
on the sampled depth panel. Numbers in [BENCHMARKS](BENCHMARKS.md).

## 2026-12-28 session: timed routing in the console + arbitration watchdog (NeuralSplice item 3 delta)

Both halves of the C-then-B integration landed.

**C — console exposure.** The engine console's Draft dropdown now offers
`timed`; `server.py` accepts it only for a Qwen4-35B-A3B with both the MTP
sidecar and a DFlash2 drafter on disk and passes `-DraftSel timed`;
`tools/windows/launcher.ps1` discovers both companions and emits
`--speculative timed --mtp-model <MTP> --dflash-model <DFlash2>
--min-draft-tokens 1` (survival, vocab and prompt lookup ride as before;
`-MtpModel` and `-MtpInModel` are mutually exclusive with timed). Verified
with the launcher dry run and `server.py` `build_args` checks; a live release
launch on the generated command started in 12.2 s and served greedy requests.
Because LPTune v1 requires timed routing off (the engine refuses the combo),
the console greys out and drops `LptuneStrength` while `timed` is selected,
and `server.py` rejects the pair outright; `MtpSource`/`MtpModel` are
neutralized for timed since the launcher discovers both sidecars itself.

**B — arbitration watchdog over `TimedRouter`.** The NeuralSplice item-3
delta: after the initial 8+8-cycle trial locks a drafter, the router now
keeps observing the locked side over 12-valid-cycle windows and signals a
re-trial when the locked side's measured ns/accepted (or ns/token) slips
more than the measured band past the other drafter's trial aggregate, gated
by `cooldown_cycles = 24` (so a near-tie cannot thrash the router). `Reset()`
preserves the last locked choice (`LockedRoute()`), and the engine falls back
to it during a re-trial or after an abort (`Abort` previously left the caller
on its default, even when the other side held the lock). The old `NeedsTrial`
hook was dead code: `Observe` returned early once decided, so the watchdog
never ran; it also watched only DFlash wins and the MTP lock was permanent.
Five new CPU tests cover the watch window, cooldown arithmetic, invalid and
mismatched cycles, the symmetric MTP lock, and lock persistence; the suite
passes.

**Measured (gpu-test 2026-12-28, `timed_probe.py` on generative prose, 512
tokens greedy, parity gate).** Both completions token-identical to MTP (2/2,
row-invariance PASS), router decided on both prompts; the server log shows
the loop re-measuring after a slip and deciding `mtp_faster` on the second
prompt:

| Arm | Prompt 0 tok/s | Prompt 1 tok/s |
| --- | ---: | ---: |
| MTP only | 89.6 | 83.6 |
| DFlash2 only | 88.3 | 46.4 |
| timed (watchdog) | 87.2 | 57.9 |

The pre-delta router would have stayed locked on DFlash from prompt 0
(≈88.3 / ≈46.4); the watchdog recovers on the regime change (+27.6% on
prompt 1 by re-measuring, at the cost of the 8+8 trial during that request —
still below MTP-only, which is why the trigger is cooldown-gated). A repeat
over the same two prompts with the console/launcher feature set (`--mtp-policy
survival --prompt-lookup --mmproj`, release binary, 512 greedy tokens) put
timed at 99.3 / 89.6 vs MTP 100.5 / 92.3 and DFlash2 98.9 / 47.3 — within
1.2–2.9% of MTP and +89% over DFlash2 on the second prompt; the near-tie
prompt stays neutral within noise.

**Verdict: ACCEPTED** — console `timed` path works live; watchdog recovers
from a locked-side drift with no regression on a near-tie prompt and passes
lossless parity. Numbers in [BENCHMARKS](BENCHMARKS.md).

## 2026-12-27 session: verify-cost model re-fit (NeuralSplice item 2)

NeuralSplice review item 2 — "the cheapest high-value item" — closed. The
probe sweeps AR and MTP at K∈{1,2,4,7} under the survival policy and reads
the server usage counters (C/D/A) per cell; the fit is least squares of
per-arm mean step ratio against measured rows. Result: **0.880 + 0.215 ×
rows** (max residual 0.073) vs NeuralSplice's consumer-card 0.54 + 0.46 ×
rows — rows are ~2.1× cheaper here (unified memory amortizes the verify
pass), fixed overhead higher. Survival width saturates near 1.7 measured
and emitted near 2.0 tokens/step, so prose speedup is acceptance-bound near
1.42×: row cost is not the constraint, drafter acceptance is. Review verdict
band 0.2≤b<0.4 → judge each draft item against its measured acceptance;
items 1/3/4 have more headroom here than on their hardware, but the MTP
head's acceptance caps the ceiling. AR baseline intact (63.2/62.1/61.4 vs
recorded 63.1±0.3). No engine code changed — the increment cannot regress
serving.

**Verdict: ACCEPTED** — item 2 closed; next per the review order is the
item-3 delta (arbitration cooldown/persistence over TimedRouter), which this
fit frames: cheap rows make per-round policy wins cheaper to buy. Numbers in
[BENCHMARKS](BENCHMARKS.md).

## 2026-12-27 session: depth-adaptive drafter selection landed (bench timed arm)

The top backlog item from the baseline-reconfirmation session (depth-adaptive
drafter selection, +8.5% at d4096) is landed — but it was already ~90% built:
serve has supported `--speculative timed` (resident MTP + DFlash2, with the
Super Roc `TimedRouter` measuring solo greedy cycles) since it was wired in
(`ba03447ec`, `ca4e3cb20`); the gap was `gufo bench`, which rejected `timed`
and loaded the drafters exclusively. Four edits to `src/cli/bench/bench.cpp`
add the arm: accept `timed` in `parse_speculative_backend`, require both
`--mtp-model` and `--dflash-model` plus `--min-draft-tokens 1`, and set
`ModelOptions.timed_routing` with both drafter paths.

Measured (release, greedy, `UD-Q4_K_XL` target, DFlash2 `Q4_K_M`, MTP `Q5_K`):
at d4096 (`-p 512 -n 128 -d 4096 -r 1`) MTP tg128 174.2 / DFlash2 190.9 /
timed 186.3 — the router captures DFlash2's +9.6% depth advantage over MTP
(timed = 97.6% of DFlash2, +7.0% over MTP); at d0 (`-p 2048 -n 128 -r 2`)
96.7 / 96.1 / 96.5 — a tie, the router decided "dflash_faster". DFLASH2.md's
"MTP wins d0 +4-11%" does not reproduce at this bench protocol (MTP +0.6%,
within noise). At d4096 the repeated-filler depth protocol feeds enough invalid
cycles that the router's 8-valid-per-side trial quota is never met within 32
observations; it aborts (`trial_exhausted`) and keeps the configured drafter —
DFlash2, optimal at depth. That is the documented fail-safe (Abort leaves
Choice() empty so the caller never silently picks a side), not a misroute; a
live server on natural text completes the trial and decides. Greedy output is
identical by construction — both drafters are lossless and verified (the DFlash2
9/9 equivalence gate below; the router only chooses which proposes, the target
verifies).

**Verdict: ACCEPTED** — `gufo bench --speculative timed` now mirrors serve; the
depth-adaptive win is reproducible from the bench and closes the backlog item.
Numbers in [BENCHMARKS](BENCHMARKS.md).

## 2026-12-27 session: baseline re-confirmation and depth sweep (no engine change)

The release binary predated the 12-24/25 MTP frontier cluster and the 12-26
#2602 port, so it was rebuilt at `96c9ce4a2` (29/29, linked) and the retained
protocol re-measured (`-p 2048 -n 128 -r 2 --temperature 0`, greedy, Q5_K
sidecar). MTP pp2048 2969.6 ± 7.0 reproduces the retained 2971.3 ± 33.0; AR
3073.7 ± 5.2 / 63.1 ± 0.3 sit within the documented ~2% session spread. MTP
tg128 94.9 ± 0.5 is +19% over the retained 79.8 ± 4.1 — the delta is the
already-landed MTP cluster, consistent with the 12-23 gpu-test d0 rows
(88.9-92.3). Nothing new landed; the rebuild confirms binary matches commits.
Numbers in [BENCHMARKS](BENCHMARKS.md).

Depth sweep (`-p 512 -n 128 -d 4096 -r 1`, release binary): MTP 172.2,
DFlash2 186.9, AR 58.5 tg128. DFlash2 leads by 8.5% at depth, matching the
12-23 gpu-test gap (+9-11%); the ranking survived the MTP cluster, so
depth-adaptive drafter selection stays the top backlog item (larger engine
change — drafters are exclusive at load — not attempted in a 2 h window).
Repeated-filler depth inflates absolute acceptance; only the cross-arm
comparison is decision-grade.

Decisions on the standing candidates:

- **Wide-span cap unlock** (`kDecodeRows`/`max_speculative` + Crucible's
  +4-per-accept ramp): NO-GO this session. Measured +5-8% only on pure
  verbatim-copy workloads, neutral otherwise, and the Stage-2 handoff
  reserved it for an explicit user GO. Stays opt-in via `GUFO_WIDE_SPAN`.
- **Profiler-directed kernel work**: not possible — no rocprofv3 anywhere on
  this host (searched `C:\TheRock`). Shotgun kernel edits would violate the
  evidence-first rule; skipped.
- **Upstream ledger ports**: unchanged from the 2026-12-26 verdict
  (#2585/#2586/#2588 infeasible against this fork).

Tooling fix: the DFlash2 drafter weights moved from
`%USERPROFILE%\models\qwen4-35b-a3b-dflash2\` to
`%USERPROFILE%\models\qwen4-35b-a3b\DFLASH\` (a Q8_0 variant was added
alongside the Q4_K_M used here). The DFlash2 depth arm first failed on the
stale path; updated the three scripts that defaulted it (`spec_depth_probe.py`,
`dflash2_check.py` docstring, `dflash2_battery.ps1`).

## Crucible speculative-decoding transfer study

2026-12-23. Studied `jaedync/crucible-strix-halo` (Apache-2.0, native
C++20/HIP, same Strix Halo gfx1151 target) for techniques to make MTP or
DFlash2 faster, code-verified each against gufo and measured the headline
claim. Their ranked wins vs gufo:

1. **Full-window MTP warm-up (`--mtp-prefix 0`)** — their biggest item
   (+51% decode at 128K, accept 43.3→79.2%) fixes a *bounded* 4096-row MTP
   window. **Not transferable: gufo already warms the whole prompt.**
   `Feed()` runs `DraftCatchUp(chunk, kv_only)` per prefill chunk and
   `DraftReplay` tracks the trunk position, so the MTP sidecar sees full
   history. Measured acceptance ladder (greedy 64-tok completions, synthetic
   non-repeating filler, serve `--sessions 1 --context 262144`):
   MTP 66.7 / 73.5 / 72.3 / 70.0 / 81.8 % at 503 / 4,065 / 16,895 / 70,295 /
   142,792-token prompts — flat-to-up, **no cliff**; DFlash2 60.7 / 66.0 /
   59.7 / 54.9 / 48.6 % — a mild glide consistent with the drafter's 2048
   sliding window, no cliff either.
2. **KV-only / last-row MTP catch-up + verify overlap** — gufo has the
   `kv_only` MTP mode; crucible's own overlap number is ~0.4% at C=1.
   Marginal.
3. **Online per-request acceptance calibration (DraftValue)** — equivalent
   machinery exists: `MtpLengthController` (per-depth counts with decay,
   censored-observation handling, probe growth, AR backoff, cost-table
   `BestLength`) and `Dflash2Calibration` (decaying online bins). No
   meaningful gap.
4. **Adaptive wide copy spans (7→11→15, +19–25% copy workloads)** and
   **solo DFlash2 burst widening (B=8→16, +4–6%)** — both blocked by gufo's
   8-row verify cap (`Executor::kDecodeRows`), which is deliberate: above 8
   rows the tiled route reassociates and batch output would drift from
   serial. Crucible removed that limit with a row-invariance kernel program
   (exact-R decode dispatch, per-row reduction invariance, side-buffer state
   rings, a R=1..16 row-invariance test binary) plus solo-only 16-row spans.
   **This is the one substantial transferable program** — it unlocks #4,
   their burst widening, and wide packed passes (cap scales with C, +9–30%
   at high concurrency) together. Multi-day kernel work, not a tweak.
5. **DFlash2 body quantization (block-64 Q8, then hybrid Q4_64
   propose-only)** — gufo's drafter is already Q4_K_M GGUF (240 MB), more
   aggressive than crucible's Q8_64; their lessons (verify is lossless so
   body quantization is safe, keep KV at Q8, per-matrix cosine >0.999 gate)
   inform the open Q8_0-loader item rather than replacing anything.
6. Remaining items (GPU-resident chain / draft lead, lazy logit copy / GPU
   shortlist, drafter graph-cache device params, adaptive draft head,
   exactness gates) — gufo has equivalents or the measured gain is in the
   ~0.4% class (`flag_waits`/spin-wait, `gpu_verification`, `ProposeKey`
   cache, head2 Q2_K copy, the dflash2 equivalence gate).

Their **negative results** worth keeping: tree verification raises
acceptance but *lowers* tok/s on this hardware (do not port); k1=N / sync
draft-chain variants measured no gain; BF16 PLE n-gram table ~neutral.

**Verdict: NO-CODE.** Nothing cheap and high-value is missing from gufo's
speculative loops — their headline win is already present (measured above),
their policy machinery has equivalents, and the rest is either marginal or
gated behind the >8-row verify row-invariance project, recommended as the
next optimization effort if wide-copy / burst / high-concurrency gains are
wanted. Probe: `tools/models/qwen4_35b_a3b/spec_depth_probe.py` (serve +
synthetic-filler acceptance ladder, both arms; paths via `expanduser`).

## DFlash2 joint batch width planning

2026-12-23. Ported upstream's joint verification-row planning for batched
DFlash2 cohorts (`ChooseDflash2BatchWidths`, `GroupDflash2Copies`,
`SameDflash2Drafts`, the cost table's `step` field and `Verify`'s `stepped`
parameter) and rewired `Session::D2ProposeBatch`: seeded sampled sessions
keep their solo width (replay guarantee) and count as fixed rows; the rest
are planned jointly, rows going one at a time to the session whose next
draft is most likely to survive; identical greedy requests are grouped into
copy classes and stay in lockstep (upstream #2170/#2229). Fork adaptations:
no LoRA in the copies predicate, no grammar path (dormant here; subset
requests never taken since `Target::prefix` is 0), direct calibration
members. New `tests/models/qwen38_flash_next/dflash2_policy_test.cpp`
(upstream's minus the `FitDflash2Block` sections) passes; `ctest -R
dflash2` 3/3; serve batch smoke confirms identical concurrent greedy
requests agree and serial == batched greedy text exactly (joint widths
change speed, never greedy tokens).

**Verdict: ACCEPTED.** The first batched-sampled sweep arm regressed −7%
(99.3/99.4 vs pre-port 106.4 out/s at 4/4): the stale cost table over-priced
batch marginal rows (4-session slope 2.495 vs measured 1.6 ms/row) and
under-priced sampled survival (top-bin prior 0.91 vs 0.995), so the joint
planner over-trimmed drafts. Refreshed `kDflash2Policy` to upstream's
2026-12-22/23 re-measurement (gfx1151, UD-Q4_K_XL target, RadixArk Q4_K_M
drafter; 2,500 one-session + 5,400 multi-session served cycles, 20-prompt
prior fit). After the refresh: batched 4/4 recovers to 104.3/100.4 — within
the arm's ~4% run variance of the pre-port 106.4 — with ITL p95 down 19%
(≈32 vs 40 ms); single-session spot check (seeded text, code-only deltas):
greedy +0.3–1.7%, sampled +15.2% (d0) and +65.3% (d4096: 97.8 → 161.7 tok/s,
nearly matching greedy). The sampled-prior fix is the biggest
serving-realistic lever of the iteration. Decision: keep port + table.

## Serve wiring for DFlash2

2026-12-23. `gufo serve --speculative dflash2` was rejected by the
Flash-Next `load()` with an MTP-worded error even though the CLI mapping,
creation layer and engine all supported DFlash2 (`prompt`/`bench` ran it
fine). The Flash-Next runner was MTP-only by construction: validation
rejected kDFlash, sessions came up autoregressive, the multi-token and
batched-decode capabilities were gated on `use_mtp_`, and the disk-cache
compatibility identity had no DFlash2 branch. Wired kDFlash through
`QwenFlashNextTextRunner`: validation accepts it (with the `--min-draft-tokens 1`
rule the generic Qwen family already enforces), sessions are created in
kSpeculative mode, both decode capabilities gate on `use_mtp_ || use_dflash_`,
and the draft fingerprint enters the identity as `qfn-dflash2-v1` (MTP
identity bytes unchanged, so no MTP cache invalidation). Verified: server
loads with `speculative=dflash2 draft_limit=7` and a greedy chat completion
runs with live draft verification (77.4% acceptance, 107.1 vs 63.7 tok/s AR
on a 64-token request); a 512-token greedy request produced byte-identical
reasoning/content on the DFlash2 and AR arms; the 9/9 greedy equivalence gate
is unaffected.

**Verdict: ACCEPTED** — unblocked the concurrent DFlash2 serving sweep:
+70% output tok/s vs AR at sessions=1/concurrency=1 and +21% at 4/4
(2026-12-23); serving-side DFlash2 was previously unreachable.

## DFlash2 greedy equivalence gate

2026-12-23. Added `tools/models/qwen4_35b_a3b/dflash2_check.py`: nine greedy
prompts (chat, code, math, list, technical, translate, code-complete,
~1.4k-token long context, think-on reasoning) run through both the AR and the
DFlash2 arms via `gufo prompt` with exact text match, plus three sampled
sanity cases. All nine pairs matched; sampled runs coherent. This confirms
the upstream losslessness claim (greedy == target) on this host with the
Q4_K_M drafter before any DFlash2 throughput number is trusted.

**Verdict: ACCEPTED** — correctness gate passed. Throughput conclusions stay
directional until the sampled / long-context / concurrent battery (B01–B15 +
sessions sweep; results in
[DFLASH2_QWEN4_35B_A3B_PROGRESS.md](DFLASH2_QWEN4_35B_A3B_PROGRESS.md))
completes.

## End-of-Feed draft-head sync (serving TTFT)

2026-12-18. The MTP draft head (`mtp_position`) is never advanced by the trunk
`Forward`, and `Session::Feed` skips its start-of-loop `DraftCatchUp` while the
token buffer is empty — the first prefill chunk of a cold session. The boundary
snapshot captured after that chunk therefore stored a stale `mtp_position=0`,
and the next turn's `DraftCatchUp` replayed the whole restored context (~2064
tokens) to rebuild draft KV the trunk had already computed. Syncing the head to
the trunk frontier at the end of `Feed` (guarded on `MtpEnabled &&
!tokens_.empty() && !after.empty() && mp < size`) made that snapshot store a
consistent position: turn2's chunk-1 forward dropped 183.1→100.3 ms, ≈ the
MTP-off control's 84.1 ms, confirming the redundant replay was gone.

**Verdict: REJECTED** — no TTFT win. The replay was overlapped with the PLE
n-gram gather (~106 ms `ple-wait`), the binding cost, so removing the overlapped
work did not shorten turn2's wall time (316.7→326.2 ms, within noise). The
`[ttft]` "forward" mark spans `DraftCatchUp` + trunk `Forward` together, so a
shrinking forward mark is not a shrinking TTFT. Reverted — liability on the
draft/snapshot/decode path without reward. Full anatomy and the structural floor
behind the remaining warm-turn cost: [TTFT-ANATOMY.md](TTFT-ANATOMY.md).

## One engine, profile whitelist

**Tried:** a second executor for Qwen4. **Chosen:** add `qwen4_35b_a3b` next to
`qwen38_flash_next` in `Config::FromGguf` and share the executor.

The architecture, recurrent/QSA layout, hyper-connections, router, PLE and MTP
are the same code with different constants. A second engine would duplicate the
largest and least stable part of the model. The directory name
`qwen38_flash_next` is kept to avoid a wide mechanical rename; the profile table
is the supported-model list.

The tradeoff is that geometry checks are centralized and must be extended
deliberately. A model outside both profiles is rejected instead of silently
running with a guessed shape.

## Fused tensor views, not copies

**Tried:** materialize the fused HC/QKV/gate/beta/alpha tensors as separate
buffers. **Chosen:** `Binder::Rows` creates sub-ranges of the mapped tensor.

The converter concatenates whole output rows, so a row offset is exact for the
K-quant formats involved. Views avoid a copy, avoid extra load memory and keep
the old code's `TensorRef` interface. The risk is a wrong row order; it is
pinned by the llama.cpp converter's merge order and checked by the fact that
load and generation produce coherent text.

## Q5_K token embedding to Q8_0

**Tried:** teach the embedding path Q5_K. **Chosen:** re-encode to Q8_0 at load.

`SmallType` is the embedding kernel's compact format set (BF16/F16/Q8_0/F32).
Adding Q5_K there would touch every embedding consumer for one tensor. The
conversion costs about 0.2 GiB and a small amount of rounding. A native Q5_K
embedding path remains future work if the memory or accuracy becomes material.

## Q6_K routed-down experts to Q8_0

**Tried:** leave Q6_K for the generic routed kernel. **Chosen:** re-encode the
eight Q6_K `ffn_down_exps` tensors to Q8_0.

No production routed kernel reads Q6_K; the first smoke test failed at
`blk.32.ffn_down_exps.weight`. Conversion reuses the existing Q6_K row
dequantizer with expert-major addressing. Q8_0 is accepted by `WmmaExperts` and
the generic path. Cost is about 0.5 GiB plus rounding, deterministic per load.

## Qwen4 fast paths

**Tried:** keep the generic kernels for the first working port.
**Chosen:** once the port passed, extend the specialized paths to the Qwen4
geometry, following upstream's Qwen4 pass (gufo#1614).

| Change | Geometry | Effect |
| --- | --- | --- |
| `WmmaCausalAttention` packs 4 queries x 8 heads | 16 heads / 2 KV | most of the prefill gain |
| Fused attention, SSM+conv, HC down and HC mix prefill GEMMs | 2048 hidden, 256 rank, 12288 SSM rows | rest of the prefill gain |
| One-launch HC decode mixer | rank 256 | decode at depth 0 |
| Q5_K in the routed down kernel at 64-token tiles | expert_ff 512 | prefill at depth |
| Q5_K down view, four rows per wave in MMQ | layers 0-7 (IQ4_XS gate/up) | prefill at depth |

Registered bench (`-p 2048 -n 128 -r 2`, UD-Q4_K_M, AR): 1453 -> 2743 pp2048,
53.2 -> 61.6-63.0 tg128 at depth 0; 1650 -> 1982 pp, 57.4 -> 58.6 tg at 8192;
1496 -> 1809 pp, 52.9 -> 54.8 tg at 32768.

Decode now beats upstream's published Qwen4 numbers at depth 0 and 8192.
Prefill is still behind at depth because the sparse indexer path is the general
one; that is not a Qwen4-specific gap.

## Re-landed Dec-16/17 batch (2026-12-18)

**Tried:** reverting the batch (router fusion, WMMA wide-prefill scorer with
causal-extent gate, native Q6_K routed experts) to re-establish a clean
baseline after the Splice pull.
**Chosen:** re-land the batch on top of the revert; the Splice structured-copy
change (#1814) stays out — it is a quality feature, not a perf one, and is a
separate decision.

Measured on `UD-Q4_K_XL` (table in [benchmarks](BENCHMARKS.md)): load 22.4 s
-> 9.6 s from native Q6_K routed experts; pp32768 2150.0 -> 2989.6 (+39.1%)
from the causal-extent gate; MTP pp2048 2830.7 -> 2971.3 (+5.0%, non-overlapping
bars). AR pp2048 (+1.4-3.4%) and both decode rates are flat within the ~2%
session spread; the router-fusion decode gain is below this host's noise floor.
The batch's operator suites (`moe_ids_ops`, `routed_wmma_ops`, `select_ops`
with the strict FP32 exact-reduction check) pass on the re-landed tree.

## Reviewed and not taken

- **Fused GDN decode** (`46350c82`, upstream AR +0.6%): one
  `GdnDecodeFusedKernel` (conv + norms + recurrence + epilogue as four block
  ranges gated by `FusedDone`/`FusedWait`). Rejected on A/B — the last-exiter
  clear lacked the `threadIdx.x == 0` guard its sibling fused kernels carry, so
  the exit counter over-counted, `done[2]` cleared mid-storm, and lagging
  epilogue blocks spun forever: the tg128 bench deadlocked after pp2048
  finished. No measurable gain regardless (tg128 63.31 vs the re-landed 63.73,
  inside the ~2% session spread). The `*Body` refactor, fused kernel and
  `CheckFusedDecode` test were reverted.
- **gufo #1928(d) deferred `hipMemRelease` + per-width wide scratch sets**
  (upstream ~16ms TTFT on an 8.8k prompt): scoped N/A for this fork. The
  saving exists only because upstream's #952 demand-mapped arena maps and
  unmaps scratch pages per pass; this tree has no `hipMemMap`/`hipMemUnmap`
  anywhere — row scratch is allocated once, resident, in `Executor::Create`
  and fed in chunks, so there is no prefill-critical-path release to defer.
  Adopting it would mean building the whole #952 arena for zero TTFT benefit.
- **gufo #2002 lossless 12.25-bit (C12) projection copies** (upstream claims
  +8.1% @1.7K / +4.0% @7.2K Q4 prefill): scoped not-worth-it. The gain is
  stale (its rows predate five upstream commits and Q4 prefill was never
  re-measured); this fork has no BF16/F16 projections to compress — its Q4
  trunk is Q8_0 at 8.5 bits/weight, already denser than C12's 12.25 — and the
  shared-expert overlap it extends already exists here. The fork's pp2048
  (2996) is already faster than upstream-with-#2002 (2841-2880), so there is
  no headroom to recover.
- **Native Q6_K output head** (+3% upstream): the UD-Q4_K_M output head is
  Q8_0, so the path would never run.
- **F16 SSM output-projection route** (+0.6-0.9% upstream): needs an
  `input_stride` dense variant this executor never calls.
- **Built-in MTP from `blk.40`** (upstream: +8%, saves the 2 GiB sidecar): the
  built-in block is Q5_K and dense Q5_K has no decode kernel here; it needs
  upstream's load-time Q8_0 re-encode. The Q8_0 sidecar already gives the
  speedup, so the loader stays sidecar-only.
- **MTP draft vocabulary 65,536** and **unrolled Q6_K head GEMV**: rejected
  upstream; not repeated.
- **GDN/Z overlap** (upstream #1928 `4ec24c67`, `GdnOutput::kRaw` +
  `GdnRawEpilogueKernel`): ported byte-identically — the split and fused
  paths agree exactly at 2048 and 2047 rows — then rejected as neutral on
  the fork. The wide-prefill Z tiles are already queued on the side stream
  inside `DenseF16SsmGemm`, so the convolution hides the Z GEMM and the
  fused kernel's `z_ready` wait is nearly free; the split only adds a raw
  round-trip (~100 MiB per GDN layer) and one launch per layer. Adjacent
  interleaved pair: pp2048 2896.70±16.33 -> 2888.20±8.62 (-0.29%,
  overlapping bars); a third candidate run gave 2931.71±31.85 and the MTP
  control arm, which cannot reach the split path, swings -0.8%/+0.5% in
  both directions. Every GDN cost scales with rows, so no chunk size flips
  it. The port's route-selection test (sentinel raw buffer proves which
  path ran) is preserved in the session notes, not the tree.

## Tokenizer `qwen4`

**Tried:** treat `qwen4` like `qwen35`. **Chosen:** same splitting, plus an
exact-token check before BPE.

llama.cpp maps both pre-tokenizer names to QWEN35 but enables `ignore_merges`
only for `qwen4`. The test uses a word that is one whole token but would be
split by BPE: `qwen4` must emit the whole token, `qwen35` must not. The old
behavior is unchanged.

## Chat template deferred

**Tried:** recognize the Qwen4 template in the same change. **Chosen:** defer it
and document the fallback.

The template changes system-prompt text, reasoning framing, tool-call XML and
generation prompt. Recognizing the hash without implementing those semantics
would be worse than the current explicit legacy path. Load and HTTP generation
work now; template work is a separate, testable change.

## MTP sidecar

**Tried:** read the MTP block from `blk.40` in the target GGUF. **Chosen:** keep
the existing sidecar flow.

The target contains a nextn block, but the loader intentionally binds only the
trunk and `MtpWeights::Bind` expects a separate reader. The Q8_0 sidecar passes
the same profile and `MtpMatches`, so no new code path is needed. Loading MTP
from the target would be a separate feature, not a Qwen4 requirement.

## Qwen3.8 compatibility

No old profile value, tensor name fallback or Qwen35 tokenizer branch was
removed. The config test still covers the old profile. A full Qwen3.8 run is a
release check, not a reason to duplicate code paths during the port.

## NPU prefill: opt-in, two slices by default

**Tried:** offloading 6 and 8 tail slices of the fused SSM projection to the
NPU, then 4 and 2. **Chosen:** keep NPU opt-in and default the 2048-wide
profile to 2 slices when `GUFO_NPU_SLICES` is not set.

The lane already overlaps with the GPU prefix, but the pinned AIE kernel is
2560 wide and Qwen4 pads 2048, so per useful row it is slower than the GPU.
At 2 slices the GPU prefix always reaches the fence first (`stall_ms=0`) and
pp is neutral (2212 vs 2223-2235 on pp8192; 2177 vs 2175-2180 on pp16384).
At 6 slices the NPU is the critical path: the GPU waits ~209 ms per 8192
token request and pp drops ~7%; 8 slices lose ~12%. Using both engines does
not add throughput, because the projection is split, not duplicated, and the
NPU half is slower. An explicit `GUFO_NPU_SLICES` still overrides the
default for experiments.
