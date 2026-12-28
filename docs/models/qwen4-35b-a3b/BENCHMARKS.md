# Qwen4-35B-A3B benchmarks

Status: **first retained numbers** for the shared engine, one machine and one
artifact revision. They qualify the port and the Qwen4 fast paths; they are not
yet a release gate.

## Environment

| Item | Value |
| --- | --- |
| Date | 2026-12-04 |
| OS | Windows 11 |
| GPU | AMD Strix Halo `gfx1151` |
| Unified memory | 128 GB, 96 GB dedicated carve |
| Build | Release, `build/release/gufo.exe` |
| Target | `unsloth/Qwen4-35B-A3B-GGUF` `85a5118`, `UD-Q4_K_M`, two shards |
| MTP | `mtp-Qwen4-35B-A3B-Q8_0.gguf`, adaptive, 7 draft tokens |
| Sampling | Greedy (`temperature=0`) |

## Throughput

`gufo bench -p 2048 -n 128 -r 2`, same binary and artifact. `pp` is prompt
tokens/s, `tg` is decode tokens/s; depths are pre-filled context.

| Depth | AR pp | AR tg | MTP tg | Upstream AR pp | Upstream AR tg |
| --- | --- | --- | --- | --- | --- |
| 0 | 2743 ± 4 | 61.6 ± 0.7 | 71.9 ± 0.6 | 3306 | 58.4 |
| 8192 | 1982 ± 1 | 58.6 ± 0.0 | — | 3166 | 56.4 |
| 32768 | 1809 ± 1 | 54.8 ± 0.2 | — | 3010 | 56.2 |

Runs of the final binary measured pp2048 2743, 2724 and 2958 and tg128 61.6,
63.0 and 64.3 at depth 0, with d8192 pp 1982-2147 and d32768 pp 1809-1935; the
run-to-run spread is larger than the printed error bars. Decode at depth 0 is
~5-10% above upstream; prefill at depth is still below.

Upstream's numbers are from `docs/models/qwen4-35b-a3b.md` (2026-12-04, same
GPU, `-p 2048 -n 128 -r 2`) but on their `UD-Q4_K_XL` artifact, so the exact
percentages are not comparable; the direction is.

Load time is 13.6 s. MTP at depth is not listed: `gufo bench` fills depth by
repeating the prompt, greedy decoding copies the repetition, and almost every
draft is accepted (176-183 tok/s at 8K/32K). That measures the filler, not the
model.

## Post-revert baseline: UD-Q4_K_XL (2026-12-18)

The active artifact is the two-shard `UD-Q4_K_XL` set (README); the table above
is the older `UD-Q4_K_M` and the two are not comparable. `gufo bench -p 2048
-n 128 -r 5 --temperature 0`, greedy, `build/release/gufo.exe` at revert
commit `d41ff4123`, MTP arm on the `Q5_K` sidecar:

| Arm | pp2048 | tg128 | Load |
| --- | --- | --- | --- |
| AR | 2953.3 ± 20.9 / 2896.7 ± 16.3 | 62.4 ± 0.8 / 61.3 ± 0.3 | 22.4 / 23.0 s |
| MTP | 2830.7 ± 14.4 | 77.6 ± 0.8 | 20.8 s |

Session spread is ~2% at pp2048, larger than the printed bars; only the
adjacent interleaved pair (2896.7 vs 2888.2, used for the GDN/Z verdict below)
is decision-grade. Load includes the Q6_K -> Q8_0 expert re-encode (0.92 GiB
of copies) that the reverted Dec-16/17 batch had removed. Upstream's
`UD-Q4_K_XL` pp2048 rows are ~2841-2880, so the fork is level with upstream at
depth 0 on this artifact class. The GDN/Z overlap port (#1928a) was benched
against this baseline and rejected as neutral; see
[experiments](EXPERIMENTS.md).

## Re-landed batch: UD-Q4_K_XL (2026-12-18)

The Dec-16/17 batch (native Q6_K routed experts, WMMA wide-prefill scorer with
causal-extent gate, router fusion) was re-landed on top of the revert; the
Splice structured-copy change (#1814) stays out. Same commands as above plus a
long-prompt arm (`-p 32768 -n 16 -r 1`, greedy); the baseline column reuses the
sessions above:

| Arm | Metric | Baseline | Re-landed | Δ |
| --- | --- | --- | --- | --- |
| AR d0 | pp2048 | 2953.3 ± 20.9 / 2896.7 ± 16.3 | 2995.7 ± 52.5 | +1.4% / +3.4% |
| AR d0 | tg128 | 62.4 ± 0.8 / 61.3 ± 0.3 | 61.9 ± 1.3 | flat |
| AR d0 | load | 22.4 s | 9.6 s | -57% |
| MTP d0 | pp2048 | 2830.7 ± 14.4 | 2971.3 ± 33.0 | +5.0% |
| MTP d0 | tg128 | 77.6 ± 0.8 | 79.8 ± 4.1 | +2.9% |
| MTP d0 | load | 20.8 s | 16.7 s | -20% |
| AR 32K | pp32768 | 2150.0 | 2989.6 | +39.1% |
| AR 32K | tg16 | 59.6 | 60.4 | +1.3% |
| AR 32K | load | 20.5 s | 11.6 s | -43% |

The load drop is native Q6_K routed experts: the Q6_K -> Q8_0 expert re-encode
the baseline performed is gone. pp32768 reproduces the causal-extent-gate gain
recorded for the original batch (2143.9 -> 3021.0 there). The MTP pp2048 error
bars do not overlap the baseline; the originally recorded MTP tg128 84.8 was
not reproduced on this host (79.8 ± 4.1). AR pp2048 and both decode rates are
within the ~2% session spread noted above.

## NPU prefill

`gufo bench -p 8192,16384 -n 32 -r 2`, no speculation, `GUFO_NPU_GUARD=off`
(the production guard can hold the lane, which would hide it). Both arms use
`build/release/gufo.exe`; the NPU lane is active only for full 4096-token
chunks and leaves decode untouched.

| Arm | pp8192 | pp16384 |
| --- | --- | --- |
| GPU only | 2222.6 ± 0.3 | 2175.0 ± 1.9 |
| NPU, 2 slices (default) | 2211.7 ± 0.9 | 2177.0 ± 0.7 |
| NPU, 4 slices | 2198.1 ± 1.8 | 2151.3 ± 1.2 |
| NPU, 6 slices | 2062.2 ± 2.1 | 2015.0 ± 3.6 |
| NPU, 8 slices | 1958.5 ± 0.1 | 1911.5 ± 0.1 |

A second GPU-only run after the NPU runs measured 2234.9/2180.4, so the
GPU-only band is 2222-2235 and 2175-2180. Two slices are effectively free
(`stall_ms[linear]=0`; the GPU prefix always finishes the NPU tail); from four
slices the NPU becomes the critical path, the GPU waits at each layer, and
more slices lose monotonically. Qwen4 pads K=2048 to the pinned 2560 kernel, so
its NPU lane does 25% padding work; it cannot beat the GPU here. NPU stays
opt-in and the loader defaults the 2048-wide profile to two slices unless
`GUFO_NPU_SLICES` is explicit.

## Before and after the Qwen4 fast paths

Same binary before the port review and after it, AR only.

| Depth | pp before | pp after | tg before | tg after |
| --- | --- | --- | --- | --- |
| 0 | 1453 | 2743 | 53.2 | 61.6 |
| 8192 | 1650 | 1982 | 57.4 | 58.6 |
| 32768 | 1496 | 1809 | 52.9 | 54.8 |

See [experiments](EXPERIMENTS.md) for the individual changes.

## DFlash2 vs MTP (2026-12-23)

Greedy, `--repetitions 1`, `build/gpu-test/gufo.exe`, target
`Qwen4-35B-A3B-UD-Q4_K_XL`, DFlash2 `Qwen4-35B-A3B-DFlash2-Q4_K_M`, MTP
`mtp-Qwen4-35B-A3B-Q5_K`. See [DFlash2](DFLASH2.md) for artifacts, review fixes
and caveats (single repetitions and repeated-filler depth can inflate
speculative acceptance).

| Workload | Backend | pp tok/s | tg tok/s |
| --- | --- | ---: | ---: |
| 128 / 32 @ d0 | off / DFlash2 / MTP | 1079.7 / 1080.1 / 1040.9 | 64.7 / 67.7 / 88.9 |
| 128 / 64 @ d0 | off / DFlash2 / MTP | 1061.9 / 1073.3 / 1049.2 | 63.2 / 83.1 / 92.3 |
| 128 / 64 @ d4096 | off / DFlash2 / MTP | 1368.9 / 1014.2 / 1039.2 | 59.6 / 177.2 / 159.2 |
| 512 / 128 @ d0 | DFlash2 / MTP | 2136.1 / 2158.4 | 88.9 / 92.3 |
| 512 / 128 @ d4096 | DFlash2 / MTP | 2062.5 / 2107.3 | 196.6 / 180.8 |

At depth 0 MTP leads; at depth 4096 DFlash2 leads by about 9-11%.

## Baseline re-confirmation on the rebuilt release (2026-12-27)

`build/release/gufo.exe` rebuilt at `96c9ce4a2` (the previous binary predated
the 12-24/25 MTP cluster and the 12-26 #2602 port). Same protocol as the
retained baseline (`-p 2048 -n 128 -r 2 --temperature 0`, greedy, `Q5_K` MTP
sidecar, two-shard `UD-Q4_K_XL`):

| Arm | pp2048 | tg128 | Load |
| --- | --- | --- | --- |
| MTP | 2969.6 ± 7.0 | 94.9 ± 0.5 | 10.7 s |
| AR | 3073.7 ± 5.2 | 63.1 ± 0.3 | 10.5 s |

MTP pp2048 reproduces the 12-18 re-landed 2971.3 ± 33.0; the AR rows and both
tg rates are within the ~2% session spread of the retained numbers (2995.7 ±
52.5 / 61.9 ± 1.3). MTP tg128 94.9 is +19% over the retained 79.8 ± 4.1: the
delta is the already-landed 12-24/25 MTP frontier cluster plus #2602,
consistent with the 12-23 gpu-test d0 rows (88.9-92.3 at `-n 32/64`).

Depth sweep, `-p 512 -n 128 -d 4096 -r 1`, greedy, same binary:

| Arm | pp512 @ d4096 | tg128 @ d4096 | Load |
| --- | --- | --- | --- |
| MTP | 2326.6 | 172.2 | 16.2 s |
| DFlash2 | 2340.1 | 186.9 | 11.5 s |
| AR | 2445.5 | 58.5 | 10.9 s |

DFlash2 leads MTP by 8.5% at depth on the current build, matching the 12-23
gpu-test gap (+9-11%); the ranking survived the MTP cluster. Repeated-filler
depth inflates absolute acceptance (the filler, not the model — see the note
above); only the cross-arm comparison is decision-grade. The DFlash2 drafter
now lives at `%USERPROFILE%\models\qwen4-35b-a3b\DFLASH\` (moved from
`qwen4-35b-a3b-dflash2\`; a Q8_0 variant was added alongside the Q4_K_M used
here).

## Depth-adaptive drafter selection: timed router (2026-12-27)

`gufo bench --speculative timed` keeps MTP and DFlash2 resident and routes solo
greedy cycles between them by measured cost (the Super Roc `TimedRouter`; serve
has supported this since it was wired in — `ba03447ec`, `ca4e3cb20` — and bench
gained the arm 2026-12-27). Release binary, greedy, target `UD-Q4_K_XL`,
DFlash2 `Q4_K_M`, MTP `Q5_K`, `--min-draft-tokens 1`:

| Depth | Protocol | MTP tg | DFlash2 tg | timed tg |
| --- | --- | ---: | ---: | ---: |
| d0 | `-p 2048 -n 128 -r 2` | 96.7 ± 0.5 | 96.1 ± 0.5 | 96.5 |
| d4096 | `-p 512 -n 128 -d 4096 -r 1` | 174.2 | 190.9 | 186.3 |

At depth 0 the drafters tie and the router decides "dflash_faster"; at depth
4096 DFlash2 leads MTP by 9.6% and the timed router captures it (186.3 = 97.6%
of DFlash2, +7.0% over MTP). The d4096 numbers are ~2% above the baseline
re-confirmation table above (172.2 / 186.9) — same-session spread, ranking
unchanged. At d4096 the repeated-filler protocol feeds enough invalid cycles
that the router's 8-valid-per-side trial quota is never met within 32
observations; it aborts (`trial_exhausted`) and keeps the configured DFlash2 —
the documented fail-safe, optimal at depth. A live server on natural text
completes the trial and decides. See [experiments](EXPERIMENTS.md).

### Arbitration watchdog + console routing (2026-12-28)

The timed router now watches the locked side after its trial (12-valid-cycle
windows, `cooldown_cycles = 24`, lock preserved across `Reset()`/abort) and
is exposed as `timed` in the engine console's Draft dropdown for a
Qwen4-35B-A3B with both companions on disk (launcher emits `--speculative
timed --mtp-model … --dflash-model … --min-draft-tokens 1`; live launch
verified, 12.2 s load). LPTune v1 requires timed routing off, so the console
drops and greys `LptuneStrength` while `timed` is selected and `server.py`
rejects the combination (a timed launch previously failed engine load because
the console pinned LPTune 1). `timed_probe.py` (gpu-test, two generative prose
prompts, 512 greedy tokens, parity gate) token-identical to MTP on both
prompts:

| Arm | Prompt 0 | Prompt 1 |
| --- | ---: | ---: |
| MTP only | 89.6 tok/s | 83.6 tok/s |
| DFlash2 only | 88.3 tok/s | 46.4 tok/s |
| timed (watchdog) | 87.2 tok/s | 57.9 tok/s |

The pre-watchdog router stayed locked on DFlash after prompt 0 (`dflash_faster`)
and would track the DFlash2-only row on prompt 1; the re-trial recovers to
57.9 tok/s (+27.6% over the stale lock, and the log shows `re-measuring:
locked side slipped` → `decided: mtp_faster`). With the console feature set
(`--mtp-policy survival --prompt-lookup --mmproj`, release binary, 512 greedy
tokens):

| Arm | Prompt 0 | Prompt 1 |
| --- | ---: | ---: |
| MTP only | 100.5 | 92.3 |
| DFlash2 only | 98.9 | 47.3 |
| timed | 99.3 | 89.6 |

Timed is within 1.2–2.9% of MTP on both and +89% over DFlash2 on the second
prompt; the first prompt's near-tie is neutral within noise. See
[experiments](EXPERIMENTS.md).

### Sample-aware TimedRouter (2026-12-28)

The console's default sampled decode (`--temperature 1 --top-p 0.95 --top-k 20`)
previously starved the router: sampled cycles were rejected as
`kSampled`, the 32-observation trial exhausted and the engine kept DFlash2.
The router now counts sampled cycles like greedy (the target verifies every
draft), so timed routes on measured serving cost for both. Release binary,
sampled, `--mtp-policy survival --prompt-lookup --mmproj`, 512 tokens,
think off:

| Panel | MTP only | DFlash2 only | timed |
| --- | ---: | ---: | ---: |
| 2-prompt short, tok/s wall | 86.6 / 65.6 | 90.9 / 45.4 | **89.3 / 68.6** |
| 4718-token prose, decode tok/s | 54.2 | 80.7 | **84.8** (+5.1% vs DFlash2, +56% vs MTP) |

The short panel's summed wall time is 7.76 s for timed vs 8.29 s MTP and
9.04 s DFlash2; the router log shows `re-measuring: locked side slipped` and
`no_mtp_accept` on the short panel, and `dflash_faster` after re-measuring at
depth. Greedy `timed_probe.py` parity stays 2/2 token-identical. Receipts:
`%TEMP%\opencode\timed-sampled-ab-20261228-005835`,
`%TEMP%\opencode\timed-sampled-depth-ab-20261228-010009`. See
[experiments](EXPERIMENTS.md).

## Verify-cost curve re-fit (2026-12-27)

NeuralSplice review item 2
([NEURALSPLICE-REVIEW.md](../../NEURALSPLICE-REVIEW.md)): re-fit the
round-cost curve from our own gfx1151 receipts.
`tools/models/qwen4_35b_a3b/verify_cost_probe.py` sweeps AR and MTP at
K∈{1,2,4,7} under the survival policy (3 prompts × {TTFT, 512 tokens} per
arm, reading the server usage counters C/D/A); `verify_cost_fit.py` fits
least squares of per-arm mean step ratio against measured rows
(`--self-test` recovers a synthetic 0.5 + 0.3×rows fit). Receipts:
`%TEMP%\opencode\verify-cost-20261227-222350\` (receipts.json + server
logs).

| Arm | Rows | Ratio | Pred | Emit/step | Acc % | Speedup |
| --- | --- | --- | --- | --- | --- | --- |
| AR | — | 1.000 | — | 1.000 | — | 1.000 |
| mtp-k1 | 2.00 | 1.284 | 1.309 | 1.707 | 70.9 | 1.330 |
| mtp-k2 | 2.45 | 1.479 | 1.406 | 1.930 | 64.1 | 1.305 |
| mtp-k4 | 2.67 | 1.441 | 1.454 | 2.017 | 60.6 | 1.399 |
| mtp-k7 | 2.70 | 1.424 | 1.459 | 2.019 | 60.0 | 1.418 |

Fit: **ratio = 0.880 + 0.215 × rows**, max residual 0.073 (the k2 arm is
the noisiest; its 1.305 speedup below k1's 1.330 is within that residual);
plain step 15.65 ms. The AR baseline is intact (63.2/62.1/61.4 tok/s vs
recorded 63.1±0.3).

Versus NeuralSplice's consumer-card fit (0.54 + 0.46 × rows): our rows are
~2.1× cheaper — unified memory amortizes the verify pass as the review
predicted — while our fixed overhead is higher (0.88 vs 0.54). The
practical ceiling on natural prose is acceptance-bound, not row-cost-bound:
survival width saturates near 1.7 measured (k4 ≈ k7) and emitted near 2.02
tokens/step, acceptance decaying 70.9%→60.0% with width, which caps the
speedup near 1.42×. Items 1/3/4 (cost-aware depth, arbitration, draft
budget) have more headroom on this machine than on theirs, but no draft
policy lifts prose serving past the MTP head's acceptance. See
[experiments](EXPERIMENTS.md).

## Smoke run

| Path | Metric | Value |
| --- | --- | --- |
| Load | target load time | 13.6 s |
| `gufo prompt` | decode | 69.5 tok/s |
| `gufo prompt` | MTP | 5 cycles, 7 drafted, 4 accepted |
| `/v1/chat/completions` | prompt / completion tokens | 57 / 18 |
| `/v1/chat/completions` | decode | 72.1 tok/s |
| `/v1/chat/completions` | TTFT | 243.4 ms |
| `/v1/chat/completions` | MTP | 16 drafted, 8 accepted |

The prompt was `Say hello in one short sentence.` with `--think off`; the chat
request was `Reply with exactly: OK` with `max_tokens=32`.

## Not measured

- ~~Prefill at 131K and 262K, the validated context limit~~ — measured 2026-12-21: pp131072 2853.30 t/s, pp262144 2724.51 t/s (mission log F6b/F7).
- Decode at depth with MTP on a prompt that is not a repeated filler.
- ~~Batched/C>1 throughput~~ — measured 2026-12-21 via serve (mission log E6): aggregate flat ~100-113 t/s across sessions 1/2/4 × C=1-8; -j4 C=4 best 112.9; concurrency buys TTFT parallelism only (decode is bandwidth-bound).
- Memory high-water mark during load and at depth.
- llama.cpp baseline on the same GGUF.
- Qwen3.8-Flash-Next on this binary for a direct regression comparison.

## TODO

1. Run the bench with `--context 131072` and a real long document.
2. Record peak memory during load and at depth.
3. Compare against llama.cpp with identical sampling and context.
4. Re-run Qwen3.8-Flash-Next on the same binary to confirm the shared-engine
   changes did not regress its established numbers.
