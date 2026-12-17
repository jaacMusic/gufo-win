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

## Before and after the Qwen4 fast paths

Same binary before the port review and after it, AR only.

| Depth | pp before | pp after | tg before | tg after |
| --- | --- | --- | --- | --- |
| 0 | 1453 | 2743 | 53.2 | 61.6 |
| 8192 | 1650 | 1982 | 57.4 | 58.6 |
| 32768 | 1496 | 1809 | 52.9 | 54.8 |

See [experiments](EXPERIMENTS.md) for the individual changes.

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

- Prefill at 262K, the validated context limit; 131K has filler-prompt numbers
  below but no real long document yet.
- Decode at depth with MTP on a prompt that is not a repeated filler.
- Batched/C>1 throughput.
- Memory high-water mark during load and at depth.
- llama.cpp baseline on the same GGUF.
- Qwen3.8-Flash-Next on this binary for a direct regression comparison.

## TODO

1. Run the bench with `--context 131072` and a real long document.
2. Record peak memory during load and at depth.
3. Compare against llama.cpp with identical sampling and context.
4. Re-run Qwen3.8-Flash-Next on the same binary to confirm the shared-engine
   changes did not regress its established numbers.

## Router fusion (`RouterFused`)

Local Qwen4-35B-A3B UD-Q4_K_XL, `gufo bench -p 2048 -n 128 -r 5 --temperature 0`:

| Arm | pp2048 (AR) | tg128 (AR) | tg128 (MTP) |
| --- | --- | --- | --- |
| Before | 2951.3 ± 16.4 | 62.89 ± 0.25 | 78.52 ± 1.06 |
| After | 2935.4 ± 13.1 | 63.18 ± 0.18 | 78.99 ± 0.98 |

Decode improves +0.46% AR and +0.60% MTP; prefill is unchanged. A 3-repetition
depth sweep at 8192 and 32768 stayed within noise (tg 57.96→58.12 and
54.23→53.83 tok/s; pp neutral). The change fuses the router projection and
top-k launch for 1–8 token rows with bit-identical arithmetic.

## Native Q6_K routed-down experts

Local Qwen4-35B-A3B UD-Q4_K_XL, `gufo bench -p 2048 -n 128 -r 5
--temperature 0`. The eight Q6_K `ffn_down_exps` layers upload as stored and
the routed kernels decode Q6_K natively, replacing the load-time Q8_0
re-encode. Same-session A/B on one machine, one engine process at a time:

| Arm | pp2048 (AR) | tg128 (AR) | pp2048 (MTP) | tg128 (MTP) | Load |
| --- | --- | --- | --- | --- | --- |
| Q8_0 re-encode | 2989.1 ± 86.4 | 63.01 ± 0.16 | 2893.7 ± 90.4 | 78.78 ± 1.43 | 22.0 s |
| Native Q6_K | 3115.4 ± 15.0 | 63.38 ± 1.16 | 3007.0 ± 5.0 | 84.77 ± 0.71 | 11.0 s |

Prefill +4.2% AR / +3.9% MTP and MTP decode +7.6%; AR decode is within noise.
An earlier same-day baseline pair measured +6.2% on both prefills and +10.0%
MTP decode. Load halves because the host-side re-encode is gone, and Q6_K moves
210 B per 256 weights against Q8_0's 272 B, so the re-encode's ~0.5 GiB of
device memory is not spent. `--validate-prefill 512` matches the re-encode arm
(rmse 0.54 vs 0.52, cosine 0.991 both). A greedy prompt stayed coherent in
both arms; wording diverges at the token level, expected when the routed
weights change.

## Wide-prefill WMMA block scoring, with exact-selection repair

Local Qwen4-35B-A3B UD-Q4_K_XL, same-session A/B, AR, greedy; `-r 3` at
d0/d32768, `-r 2` for the long prefills. "Port" is upstream `858548287`'s F16
WMMA scorer (`10e3a167`); "Repaired" adds upstream #1928 (`4ec24c679`)'s
exact-selection rescore, which the ported branch predates:

| Cell | Base | Port | Repaired |
| --- | --- | --- | --- |
| pp2048 @ d0 | 3071.8 ± 0.4 | 3039.3 ± 25.1 | 3070.2 ± 5.9 |
| tg128 @ d0 | 63.57 ± 0.24 | 63.44 ± 0.26 | 63.56 ± 0.23 |
| pp2048 @ d32768 | 1833.6 ± 7.4 | 1850.7 ± 13.9 | 1846.9 ± 6.9 |
| tg128 @ d32768 | 54.18 ± 0.12 | 54.63 ± 0.08 | 54.12 ± 0.26 |
| pp32768 | 2133.8 ± 3.3 | 2161.0 ± 3.0 | 2143.9 ± 3.1 |
| tg16 @ p32768 | 60.13 ± 1.06 | 62.13 ± 2.21 | unchanged (scalar gate) |
| pp131072 | 1628.2 ± 10.3 | 1669.6 ± 1.5 | 1661.3 ± 1.1 |
| tg16 @ p131072 | 60.11 ± 0.06 | 62.03 ± 1.53 | unchanged (scalar gate) |

The WMMA scores are ~5e-3 (relative) from the scalar F32 sums, so the repair
bounds each score's error from the recorded per-dimension F16 magnitudes
(`key_max`) and rescores the threshold band exactly with the scalar routine:
the selection is bit-identical to the scalar scorer, and band overflow rescores
the whole span and re-runs the threshold search. It keeps every cell at or
above the scalar base and gives back ≤0.8% of the port's wide-prefill
numbers, recovering the port's −1.1% at d0. The gate is internal
(`n_tokens > 8`): decode and draft verification (8 rows at the default 7 draft
tokens) keep the scalar kernel, so decode output is bit-identical.
`--validate-prefill 512` matches the scalar arm exactly (rmse 0.538586, cosine
0.990891) and a greedy 64-token continuation after a ~380-token filler is
byte-identical to the pre-port binary. The select-ops test ranks every
fully-checked row against the F32 reference at widths up to 131K tokens,
including tie and band-overflow edges. The 131072-token prefill completes with
the bench filler prompt; a real long document is still TODO. Upstream's own A/B
measured pp32768 +1.9%, pp131072 +5.1%, pp2048@d32768 +2.3%, pp2048@d0 flat,
on a prefill base faster than this tree's.

## WMMA wide-prefill attention: causal-extent gate

Local Qwen4-35B-A3B UD-Q4_K_XL, 2026-12-16, one engine process at a time.
The block scorer selects the mask, but the WMMA *attention* kernel then
refused every masked launch: its gate compared the model-wide mask row stride
(8192 words, from the GGUF's 1048576-token `context_length`) against the
2048-word LDS union capacity, while the kernel's actual mask reads are bounded
by the launch's causal extent. Wide prefills therefore fell back to per-token
attention. The gate now checks the launch's causal extent (`650126d19`);
sessions beyond 262144 tokens are still refused. Same-session A/B (`-r 2` for
the long prefills, `-r 5` standard; "Before" is the fork at `095ece239`,
"Upstream" is an upstream-base `5bf9661e` binary on this host):

| Cell | Before | After | Upstream on host |
| --- | --- | --- | --- |
| pp32768 | 2143.9 ± 3.1 | 3021.0 ± 0.4 | 2999.3 |
| pp131072 | 1661.3 ± 1.1 | 2882.6 ± 2.4 | 2800.1 |
| pp2048 @ d32768 | 1846.9 ± 6.9 | 2688.9 ± 4.4 | 2775.7 |
| pp2048 @ d0 | 3070.2 ± 5.9 | 3087.5 ± 8.5 | 3253.2 |
| tg128 @ d0 | 63.56 ± 0.23 | 63.25 ± 1.0 | 56.25 |

Masked cells gain +41–74% and land within 4% of the upstream binary; unmasked
pp2048 and tg128 run different code paths and are unchanged. Traced runs show
`ph-attncore` on all 20 QSA layers, zero before. `--validate-prefill` stays
inside the repo gate at 512/2048/4096 tokens (rmse 0.54/0.67/0.94, cosine
0.991/0.990/0.982, max 3.02/3.74/4.82); the 4096 cell failed the max-error
gate (5.03) before the fix. The 512 cell is bit-identical to the pre-fix
binary (all rows dense). The fork's validate-prefill rmse grows with depth
where the upstream binary's shrinks — pre-existing, tracked in
[experiments](EXPERIMENTS.md).
