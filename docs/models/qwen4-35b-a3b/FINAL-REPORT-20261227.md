# Qwen4-35B-A3B optimization — session report (2026-12-27)

Mission window ~2 h autonomous budget. Engine: `gufo-win` on this box; model
**Qwen4-35B-A3B UD-Q4_K_XL** (2 shards) with the **MTP Q5_K sidecar**;
DFlash2 Q4_K_M drafter for the depth comparison. Hardware: **AMD Strix Halo,
Radeon 8060S (gfx1151), 128 GB unified** (Windows sees ~32 GB; ~96 GB GPU
carve), Ryzen AI MAX+ 395, driver 32.0.32015.7029, BIOS 3.10, Windows 11 Pro
build 26300, NVMe (Kingston OM8TAP42048K1-A00, 2 TB). No rocprofv3 on this
host, so no profiler-directed work was possible.

**Headline: no new engine change was landed this session. The release binary
was stale (pre-dating the 12-24/25 MTP cluster and the 12-26 #2602 port), so
it was rebuilt, re-qualified, and re-measured — confirming the retained
numbers and revealing that the already-landed MTP work is worth +19% decode
over the last recorded baseline. Two standing candidates were explicitly
decided against with evidence, one tooling regression was found and fixed,
and the depth ranking was re-confirmed on the current build.**

---

## A. What was measured (all greedy, `--temperature 0`)

Baseline protocol `-p 2048 -n 128 -r 2`, rebuilt release binary at
`96c9ce4a2` (logs `%TEMP%\opencode\baseline-{mtp,ar}-20261227.log`):

| Arm | pp2048 | tg128 | Load |
|---|---:|---:|---:|
| MTP | 2969.6 ± 7.0 | 94.9 ± 0.5 | 10.7 s |
| AR | 3073.7 ± 5.2 | 63.1 ± 0.3 | 10.5 s |

vs retained 12-18 baseline: MTP 2971.3 ± 33.0 / 79.8 ± 4.1; AR 2995.7 ± 52.5
/ 61.9 ± 1.3. pp reproduces within the documented ~2% session spread; **MTP
tg128 is +19% over the retained number** — attributable to the already-landed
12-24/25 MTP frontier cluster and #2602, consistent with the 12-23 gpu-test
d0 rows (88.9–92.3). This is a documentation-catch-up win, not new code.

Depth sweep `-p 512 -n 128 -d 4096 -r 1` (repeated-filler depth; acceptance
inflated by the filler — only cross-arm comparison is decision-grade):

| Arm | tg128 @ d4096 |
|---|---:|
| DFlash2 | **186.9** |
| MTP | 172.2 |
| AR | 58.5 |

DFlash2 leads MTP by **8.5%** at depth, matching the 12-23 gpu-test gap
(+9–11%): the ranking survived the MTP cluster. MTP's full-KV sidecar
attention cost grows with depth; DFlash2's 2048-token sliding window is flat.

## B. Quality gates on the shipped binary

- MTP losslessness spot-check (AR vs MTP `gufo prompt`, greedy, 3 gate
  prompts): 3/3 byte-identical.
- `dflash2_check.py` on the rebuilt release binary: **9/9 greedy pairs
  matched**, 3/3 sampled runs coherent (log
  `%TEMP%\opencode\dflash2-check-release-20261227.log`).
- Recorded in `QUALITY.md` §"Release-binary gates (2026-12-27)". These are
  equivalence gates, not independent quality evidence.

## C. Decisions on standing candidates (evidence-first)

1. **Wide-span cap unlock** (`kDecodeRows`/`max_speculative` + Crucible's
   +4-per-accept ramp): **NO-GO this session.** Measured +5–8% only on pure
   verbatim-copy workloads, neutral otherwise; the Stage-2 handoff reserved
   it for an explicit user GO. Stays opt-in via `GUFO_WIDE_SPAN`.
2. **Profiler-directed kernel work**: **blocked** — no rocprofv3 on this host
   (recursive search of `C:\TheRock` empty). Shotgun kernel edits without
   bottleneck evidence violate the mission's own rule; skipped rather than
   guessed.
3. **Upstream ledger ports**: unchanged from the 2026-12-26 verdict
   (#2585/#2586/#2588 infeasible against this fork's diverged tree).
4. **Depth-adaptive drafter selection**: re-confirmed as the top backlog item
   (+8.5% at depth, greedy-identical, speed-only). Not attempted: drafters
   are exclusive at load, so it is a larger engine change than a 2 h window
   safely allows.

## D. Tooling fix (committed)

The DFlash2 drafter weights had moved from
`%USERPROFILE%\models\qwen4-35b-a3b-dflash2\` to
`%USERPROFILE%\models\qwen4-35b-a3b\DFLASH\` (a Q8_0 variant was added
alongside the Q4_K_M used here). Three scripts defaulted the stale path and
failed on first use; updated to the new path: `spec_depth_probe.py`,
`dflash2_check.py` (docstring), `dflash2_battery.ps1`.

Earlier in the session: the LPTune paired A/B bench + restart driver
(untracked work found in the tree) was path-sanitized and committed as
`96c9ce4a2`.

## E. Git state

- `96c9ce4a2` test(qwen4): add LPTune paired A/B bench and strength restart
  driver — committed this session.
- Release rebuilt at HEAD (29/29 targets, `build/release/gufo.exe` current).
- Doc updates for this report pending commit; tree otherwise clean. No push
  performed (not requested).

## F. Next priorities (measured evidence, ranked)

1. **Depth-adaptive drafter selection** — +8.5% at d4096, re-confirmed on
   the current build; the largest measured, still-unlanded decode win for
   this model. Requires dual-drafter load or on-demand drafter switch.
2. **Wide-span cap unlock** — pending user GO; +5–8% on copy-heavy agentic
   workloads only.
3. **Profiler access** — obtain rocprofv3 (or a Linux profiling box) before
   any further kernel work; without it, kernel experiments are guesswork.
4. Ledger items #2290/#2366/#2277/#2274+#2275 remain open but unverified
   against this fork; treat as greenfield candidates only.

*Methodology note: every number above is a measured run on this host with
the stated protocol; the +19% MTP decode delta is a cross-session comparison
and carries the documented ~2% session spread. No estimated numbers are
presented as measured.*