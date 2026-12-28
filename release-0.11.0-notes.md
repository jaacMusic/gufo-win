**Qwen4-35B-A3B now routes its own drafters** — DFlash2 speculative decoding joins the MTP sidecar as a second resident drafter, and a timed router measures both on real traffic, locks the cheaper one per text and re-measures when the locked side slips. On the bench workload the router captures DFlash2's depth advantage (**+7.0% over MTP at depth 4096**) and recovers from a stale lock (**+27.6% on a regime change**); under the console's sampled serving it is the fastest arm on long prose (**+56% over MTP-only**). The same release lifts Muse-Glimmer decode-greedy **+18%** (20.3 → 24.0 tok/s) with a merged WMMA projection grid and a 16-token decode tile, and a continuation-cache fix makes a cached turn's TTFT **~14x faster** (397 ms → 28/39 ms). Qwen4 MTP decode gains **+19%** (79.8 → 94.9 tok/s) from the pinned-frontier cluster and the #2602 wave-sync fix.

**Qwen4-35B-A3B, timed drafter routing** (release binary, target `UD-Q4_K_XL` + `Q5_K` MTP sidecar + DFlash2 `Q4_K_M`, `--speculative timed --min-draft-tokens 1`):

| Protocol | MTP tg | DFlash2 tg | timed tg |
| --- | ---: | ---: | ---: |
| Greedy bench, depth 0 | 96.7 ± 0.5 | 96.1 ± 0.5 | 96.5 |
| Greedy bench, depth 4096 | 174.2 | 190.9 | **186.3** (+7.0% over MTP) |

At depth DFlash2 leads MTP by 8.5–9.6% and the router captures it (186.3 = 97.6% of DFlash2). The arbitration watchdog (12-cycle watch windows, 24-cycle cooldown) re-opens the trial when the locked side slips: on generative prose the pre-watchdog router stayed locked on DFlash and tracked 46.4 tok/s; the watchdog re-measures and recovers to **57.9 tok/s (+27.6%)**, with greedy output token-identical to MTP (2/2). Sampled serving cycles now count like greedy (the target verifies every draft), so timed routes on measured serving cost:

| Console serving panel (sampled, 512 tokens) | MTP only | DFlash2 only | timed |
| --- | ---: | ---: | ---: |
| 2-prompt short, tok/s | 86.6 / 65.6 | 90.9 / 45.4 | **89.3 / 68.6** |
| 4718-token prose, decode tok/s | 54.2 | 80.7 | **84.8** (+56% over MTP) |

**Muse-Glimmer-1.5-30B, decode round** (INT4 pair, `muse_ab.py` medians vs the Stage-1 baseline; greedy SHA 4/4):

| Cell | Baseline | Final | Δ |
| --- | ---: | ---: | ---: |
| decode-greedy 256 | 20.3 | **24.0** | +18.2% |
| effort-low 512 | 37.4 | **45.5** | +21.7% |
| effort-xhigh 512 | 31.4 | **38.4** | +22.3% |

Two kept kernel changes stack on top of each other: the 16-token WMMA decode tile for batch 9–16 (+9–12%) and the merged small-M verify/drafter projection grid (+8–9%, one launch instead of four). The T0 fix restores continuation-cache KV through `LoadState` instead of replaying the prefill: cached TTFT **28/39 ms vs 397 ms cold (~14x faster)**, cold-start SHA 4/4, output identity kept.

**What changed**

*Features*
- **Timed drafter routing** (policy ported from Super Roc): the engine times real decode cycles on both resident drafters and decides by aggregate cost per accepted draft. Wired into solo decode (gated, default off), `serve --speculative timed`, the prompt path and `gufo bench`; sample-aware since this release, with the arbitration watchdog, cooldown-gated re-trials and a lock that survives reset/abort.
- **DFlash2 speculative decoding for Qwen4-35B-A3B**: Q4_K_M and hosted Q8_0 drafters (Q8_0 passes the 9/9 greedy gate and is the fastest drafter on this host, **+16.7% tg vs Q4_K_M at d0**), joint batch-width planning, wide copy-span routing, row-invariance and equivalence gates.
- **Console and launcher**: the engine console's Draft dropdown offers `timed` (separate `engine_console` repo); `launcher.ps1 -DraftSel timed` keeps both drafters resident, counts both in the memory estimate and greys LPTune under timed (the engine refuses the combo).
- **LPTune adapter support**: loader, converter, one-shot state edit and launcher `-LptuneModel/-LptuneStrength`, working with MTP and DFlash2. Measured honest: null on the local coding and thinking proxies — the benefit regime is long agentic runs (reference eval).
- **Windows tooling**: rebuild-verify self-update loop (stop, rebuild, test, restart) and a serve-session restart helper.
- **Tools/CI**: verify-cost probe fitted from gfx1151 receipts, kernel-resource occupancy gate, disk-cache entries bound to the writing build, one-shot fetch for the `UD-Q4_K_XL` trunk.

*Performance*
- **Qwen4-35B-A3B MTP decode +19%** (79.8 → 94.9 ± 0.5 tok/s on the retained bench protocol) from the shared pinned-frontier verify, fused row-select + RMS norm, MTP backoff and prompt-conflict policy, register-held WMMA staging, and the #2602 wave-sync fix.
- **Qwen3.8-Flash-Next**: ported #2426 xn/expert row pitches and fetch-inactive permlanex16 (+2.7% pp2048).
- **Muse-Glimmer-1.5-30B**: the decode round table above; prefill unchanged (~400–412 cold).

*Fixes*
- **serve**: a poisoned snapshot restores cold instead of failing the turn; warm-turn single-pass prefill restored within one boundary step.
- **hip**: waves sync before the reduction max slot is overwritten (upstream #2602); `Check` is null-safe for unregistered error codes; reduction order preserved across ROCm SDKs.
- **windows**: `libtensilelite-host.dll` copied beside `gufo.exe` for hipBLASLt 1.5.
- **tools**: the fetch progress bar handles Int64 byte counts.

Timed routing is gated and default off; each decision costs an 8+8-cycle trial, and the repeated-filler depth protocol can starve the trial quota — the documented fail-safe keeps the configured drafter. Depth numbers on repeated filler inflate absolute speculative acceptance (the filler, not the model); only cross-arm comparisons are decision-grade. Muse-Glimmer's always-full-width retest was measured and rejected (flat, acceptance variance). TheRock stays pinned at 10.0.0 (engine-level A/B confirmed; 10.2 not adopted). Qwen4 remains a preview.

Unpack, run start.cmd, point it at the model downloads in README.txt. Requires a Strix Halo machine and a current AMD driver.