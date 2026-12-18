**Qwen4-35B-A3B now runs its `UD-Q4_K_XL` artifact** — the IQ4_NL token embedding and the Q5_K MTP sidecar tensors are decoded instead of dropped — and its routed experts stay in their stored Q6_K form instead of being re-encoded to Q8_0 at load: prefill **+4.2%**, MTP decode **+7.6%**, load **22.0 s → 11.0 s**, and about 0.5 GiB of re-encode traffic not spent. With a Q5_K MTP sidecar a chat turn runs at **108.9 tok/s** and **TTFT 166.8 ms** (16 drafted, 14 accepted). Qwen4 also gains **Loop4-HC v3.0**, a zero-LoRA recurrent-depth overlay — 16 core layers at three passes with stock weights — running at 21–43 tok/s on ~96–98K-token sessions while cold prefill stays at stock speed. On the server side, waiting prefills are now admitted shortest-first with aging, so a 100-token request that used to sit behind two 9–23K-token prompts starts in **354–430 ms** where v0.8.0 waited **972–5,257 ms**.

**Qwen4-35B-A3B `UD-Q4_K_XL`, native Q6_K routed-down experts** (same-session A/B, one engine process at a time, greedy; `gufo bench -p 2048 -n 128 -r 5 --temperature 0`):

| Arm | pp2048 (AR) | tg128 (AR) | pp2048 (MTP) | tg128 (MTP) | Load |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q8_0 re-encode | 2,989.1 ± 86.4 | 63.01 ± 0.16 | 2,893.7 ± 90.4 | 78.78 ± 1.43 | 22.0 s |
| Native Q6_K | **3,115.4 ± 15.0** | **63.38 ± 1.16** | **3,007.0 ± 5.0** | **84.77 ± 0.71** | **11.0 s** |

Prefill +4.2% AR / +3.9% MTP and MTP decode +7.6%; AR decode is within noise. `--validate-prefill 512` matches the re-encode arm (rmse 0.54 vs 0.52, cosine 0.991 both) and a greedy prompt stayed coherent in both arms. Q6_K moves 210 B per 256 weights against Q8_0's 272 B, so the re-encode's ~0.5 GiB of device memory is not spent. The same re-land on the Swift Q4_K_XL artifact reads load 27.6 s → 16.15 s and tg8 59.02 → 63.61 tok/s.

**Qwen4 `UD-Q4_K_XL`, wide-prefill scorer** (same-session A/Bs, AR greedy; each row's base is that sitting's baseline, `-r 3` at d0/d32768 and `-r 2` for the long prefills):

| Cell | Base | After |
| --- | ---: | ---: |
| pp2048 @ d0 | 3,071.8 ± 0.4 | 3,070.2 ± 5.9 |
| pp2048 @ d32768 | 1,833.6 ± 7.4 | 1,846.9 ± 6.9 |
| pp32768 | 2,133.8 ± 3.3 | 2,143.9 ± 3.1 |
| pp131072 | 1,628.2 ± 10.3 | **1,661.3 ± 1.1** |
| tg16 @ p32768 | 60.13 ± 1.06 | **62.13 ± 2.21** |

The F16 WMMA wide-prefill block scorer (upstream `858548287`) plus its exact-selection repair (#1928 `4ec24c679`) keep every cell at or above the scalar base: selection is bit-identical to the scalar scorer, the gate is internal (`n_tokens > 8`) so decode and draft verification keep the scalar kernel and decode output is unchanged, and `--validate-prefill 512` matches exactly (rmse 0.538586, cosine 0.990891). A greedy 64-token continuation after a ~380-token filler is byte-identical to the pre-port binary. The 131,072-token prefill completes with the bench filler; a real long document is still TODO.

**`serve`, prefill ordering** (#1861; UD-Q4_K_XL, `serve llm -j 4 -c 32768`, distinct cohort C=4 — two ~9–23K-token doc prompts plus two ~100-token prompts — server-observed TTFT, warmup + 3 measured rounds):

| Case | v0.8.0 | v0.9.0 |
| --- | ---: | ---: |
| short-a (104 tok) | 972–5,257 ms | **354–430 ms** |
| short-b (100 tok) | 1,344–5,197 ms | **354–369 ms** |
| long-a (22.9K tok) | 13,663–14,047 ms | 13,525–13,587 ms |
| long-b (11.7K tok) | 4,827–13,892 ms | 4,850–10,813 ms |

Short-request TTFT improves ~3x and the aggregate +4.6%; the aging escape keeps a long prompt from starving.

**What changed**

*Features*
- **Loop4-HC v3.0** (Qwen4-35B-A3B): a zero-LoRA recurrent-depth sidecar (`0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B`) — bridges only, 76 tensors / 66.4 MiB F32, every trunk weight stock. Layers 12..27 run `T` passes with a depth-attention workspace entry and four cross-pass mixers; `--loop-passes 0` is the checkpoint's T=3 and `--loop-prompt-split` keeps prefill stock, so cold prefill stays at stock speed (without it T=3 prefill drops to roughly a third). Live T=3 with split at ~96–98K tokens: cold prefill 1,814.9 / 1,779.7 tok/s, TTFT 52.9 / 55.3 s, decode 21–43 tok/s (median ~36), MTP acceptance 68.6–83.6%. `--loop-adapter` dispatches on the sidecar `version`, so the v3 gated-workspace adapters and Loop4-HC can sit in the same directory, and the loader is fatal on any mismatch — a clean boot proves the checkpoint loaded. Works in `prompt`, `serve llm` and `bench`; snapshots carry the per-pass state, so MTP works with the loop. See `docs/LOOP4-HC.md`.
- **Native Q6_K routed-down experts**: the eight Q6_K `ffn_down_exps` layers upload as stored and the routed kernels decode Q6_K natively, replacing the load-time Q8_0 re-encode.
- **`serve` prefill aging** (#1861): waiting prefills rank by remaining tokens — shortest first — with an aging escape (`waited >= 2 * remaining`) so a long prompt cannot starve. Pure scheduling, no numerics.
- **Closed-reasoning prompt-lookup index** (#1814): a sampled request's own closed `<think>` block joins the lookup source once the close token commits, so the answer's wide speculative steps can copy its code/JSON verbatim under the exact target distribution. Greedy and autoregressive paths are untouched.
- **BF16 PLE and draft projections on the own GEMM** (#1674): Qwen4's BF16 `ple_key`/`ple_value` and the MTP block's `indexer.q_proj`/`k_proj` stop going through hipblasLt, which also removed a token's dependence on its position inside a prefill chunk.
- **Tools**: the Windows launcher discovers Qwen4 MTP sidecars beside the trunk and can override draft tokens; `fetch-qwen4-35b.ps1` defaults to the Swift Q4_K_XL tree and fetches the unsloth MTP sidecar beside it; `fetch-qwen4-35b-dflash2.ps1` is a resumable DFlash2 drafter fetcher.

*Performance*
- **Qwen4 XL**: pp2048 2,989 → 3,115 (+4.2%), MTP tg128 78.78 → 84.77 (+7.6%), load 22.0 → 11.0 s.
- **Wide-prefill scorer**: pp32768 +0.5%, pp131072 +2.0%, tg16 @ p32768 +3.3%, and the causal-extent gate adds +41–74% on masked wide-prefill cells.
- **RouterFused**: AR tg128 +0.46%, MTP tg128 +0.60%, bit-identical arithmetic.
- **BF16 own-GEMM**: the MTP draft path; tg128 with MTP on the bench filler reads 73.8 → 196.9 tok/s — a filler-amplified number at near-total acceptance, not a chat-decode claim. Plain decode is untouched.
- **HcCombine registers/LDS** (#1688): pp2048 +0.4% on both models, bit-identical.
- **Prefill aging** (#1861): short-request TTFT ~3x, aggregate +4.6%.
- **Closed-reasoning lookup** (#1814): answer-phase decode +1.0–1.4% and tokens per cycle +4.0–4.2% (seed 42: 68.80 → 69.74 tok/s, lookup 24/20 → 181/148 proposed/accepted at similar acceptance).
- **Paired HC combine** (#1829) measured neutral and is kept for parity with upstream.

*Fixes*
- **Qwen4 `UD-Q4_K_XL` load**: the IQ4_NL token embedding and the Q5_K MTP sidecar tensors (dense/HC, HC inject dequantized to F32) now load instead of being dropped — the XL artifact could not load before this.
- **`ple_conv1d`**: F16 weights widen to F32 at load.
- **`hc_route_ops`**: the call is repaired to the 7-argument `HcDownF16Gemm`.
- **hipBLASLt**: plan resolution and matmul enqueue are serialized (#1865, #1899) — they raced under concurrent requests.
- **Kernel rollback** (`b5dcdd5c4`): the Splice structured copy and the Flash-Next-side WMMA wide-prefill attention were removed, and the four measured-win Qwen4 items were re-landed the same day. The tree now carries every Dec-16 kernel optimization except Splice and the #1631 mixer re-encode.

Qwen4 remains a preview: the chat template is not recognized, so serve falls back to legacy ChatML and does not emit the Qwen4 reasoning-effort system line or its exact `<tool_call>` XML; there is no long-context or 1M-token stress test, no independent logit comparison, perplexity or task suite, and tool calling, `preserve_thinking` and multi-turn reasoning were not exercised. On `UD-Q4_K_M` the IQ4_XS gate/up experts still use the generic routed path and the NPU lanes stay on the GPU for Qwen4. The retained v0.8.0 `UD-Q4_K_M` table (2,743 pp / 61.6 AR / 71.9 MTP at depth 0) was not re-run on this binary, and run-to-run spread exceeds the printed error bars; the XL numbers above are same-session A/Bs, not retained sweeps. Loop4-HC at T=3 runs 72 core-layer passes instead of 40, so its decode lands near half of stock — the inherent cost of the loop, not a misconfiguration.

Unpack, run start.cmd, point it at the model downloads in README.txt. Requires a Strix Halo machine and a current AMD driver.