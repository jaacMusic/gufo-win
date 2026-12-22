**Muse-Glimmer-1.5-30B is now served** — a new model family lands end to end: text runtime with Harmony chat and streaming split, DFlash-2 drafter with adaptive draft width, FQ4 W4A8 closure, INT4 pairing, and the inkling2/o200k tokenizer. Its optimization mission moved prefill 3.2K **+33%** and 16K **+66%**, TTFT@16K **69.0 s → 41.5 s (+40% faster)**, decode-greedy **14.5 → 20.9 tok/s (+44%)**, and a continuation cache turns a multi-turn second prompt into a **26-of-249-token** delta (**+89%** less prefill). On Qwen4-35B-A3B, profile-scaled decode-copy gates plus the Q4_1 `attn_out` default lift MTP decode **+13.7%** on the bench workload (acceptance 62% → 79%), the Dec-16/17 perf batch is re-landed (**32K prefill +39.1%**, load **22.4 s → 9.6 s**), and a ProposalSupport port adds **+3.1%** MTP decode. Two fixes: `serve`'s `-c/--context` help text, and Qwen's official 2026-11-07 chat template is accepted, so official-repo GGUFs load.

**Muse-Glimmer-1.5-30B optimization mission** (INT4 trunk 14.61 GiB + INT4 DFlash-2 drafter 1.88 GiB, `--sessions 1 --context 32768 --think on --speculative dflash2 --draft-tokens 15`; baseline `7c136b250` → final `37a90bc47`):

| Cell | Baseline | Final |
| --- | ---: | ---: |
| Prefill 3.2K | 298.0 | **396.0** (+33%) |
| Prefill 8K | 268.0 | **394.5** (+47%) |
| Prefill 16K | 232.7 | **386.6** (+66%) |
| TTFT 16K | 69.01 s | **41.53 s** (+40% faster) |
| Decode-greedy | 14.5 | **20.9** (+44%) |
| Effort-low 512 | 27.4 | **36.5** (+33%) |
| Prod-sampling | 25.2 | **33.4** (+33%) |
| Long-ctx decode p8k | 12.6 | **17.5** (+39%) |
| Turn-2 prefill (multi-turn) | full prompt | **26/249 tok** (+89% less) |

Load stays ~24 s and peak device memory grows ~206 MiB. Quality gate: 4/4 greedy probes SHA-stable (3 bit-identical, 1 documented drift site). Kept: WMMA GQA-16 prefill attention (+28%/+59% at 16K), prefill chunk 1024 (+3.5%), continuation cache (restore bit-identical to fresh), 32-token WMMA tile (+19–28% decode), WMMA attention at verify sizes (+20–22%), 8x1 warp layout (+4%), prompt-tail mid tile (+1%). Rejected: Q8_0 drafter (slower), prefill chunk 2048 (state-admission gate), tile microbench (no gain). Tree verification was investigated and deliberately skipped — see `docs/models/muse-glimmer/MISSION-REPORT.md`.

**Qwen4-35B-A3B, E1 decode-copy gates** (UD-Q4_K_XL + Q5_K MTP sidecar, in-session interleaved A/B, greedy `-p 2048 -n 128 -r 5`):

| Arm | pp2048 | tg128 (MTP) | tg128 (AR) | Acceptance |
| --- | ---: | ---: | ---: | ---: |
| Baseline | unchanged | 83.20 ± 1.51 | 63.45 ± 0.05 | 62% |
| E1 | unchanged | **94.81 ± 1.54** (+13.7%) | **64.18 ± 0.08** (+1.1%) | **79%** |

**Qwen4-35B-A3B, re-landed Dec-16/17 batch** (UD-Q4_K_XL, same commands as the v0.9.0 table plus a long-prompt arm; `docs/models/qwen4-35b-a3b/BENCHMARKS.md`):

| Arm | Metric | Baseline | Re-landed | Δ |
| --- | --- | ---: | ---: | ---: |
| AR d0 | load | 22.4 s | **9.6 s** | +57% faster |
| MTP d0 | pp2048 | 2830.7 ± 14.4 | **2971.3 ± 33.0** | +5.0% |
| MTP d0 | tg128 | 77.6 ± 0.8 | **79.8 ± 4.1** | +2.9% |
| AR 32K | pp32768 | 2150.0 | **2989.6** | +39.1% |
| AR 32K | load | 20.5 s | **11.6 s** | +43% faster |

The load drop is the native Q6_K routed experts: the Q6_K → Q8_0 re-encode the baseline performed is gone. Splice (#1814) stays out.

**What changed**

*Features*
- **Muse-Glimmer-1.5-30B served** (`GUFO_WITH_MUSE`, on by default): Stage 0 scaffold (arch dispatch, GGUF geometry bind, gufo-muse driver), Stage 1 text runtime with Harmony chat and streaming split, Stage 2 DFlash-2 drafter with adaptive draft width, FQ4 W4A8 closure and INT4 pairing, plus the inkling2/o200k tokenizer and a `--tokenize-file` driver (27/27 tokens vs b13525).
- **Muse-Glimmer tooling**: `fetch-muse-glimmer-30b-int4.ps1` resumable INT4-pair fetcher; `fetch-qwen4-35b.ps1` retargeted to `unsloth/Muse-Glimmer-1.5-30B-GGUF`; launcher family pairing (DFlash2 draft at 15, feature-gated); inventory recognition (served name `unsloth/Muse-Glimmer-1.5-30B`, 32K default context).
- **Qwen4 decode-copy gates** (E1): profile-scaled decode-copy gates with the `attn_out` Q4_1 default.
- **Serving tools**: probe-turn MTP sidecar flag and the TTFT anatomy report; gufo-desk GUI rebuild (Outfit-embedded, `/metrics` readout, single-instance guard, kill-on-close engine job) — repo tool, not in the release zip.

*Performance*
- **Muse-Glimmer**: prefill +33%/+47%/+66% at 3.2K/8K/16K, TTFT@16K +40% faster, decode-greedy +44%, long-ctx p8k +39%, continuation cache (turn-2 prefill +89% less), and the kept kernel work listed above.
- **Qwen4-35B-A3B**: E1 MTP tg128 +13.7% on the bench workload; re-landed batch (native Q6_K experts, WMMA wide-prefill scorer with causal-extent gate, router fusion) 32K prefill +39.1%, load +57% faster, MTP pp2048 +5.0%; ProposalSupport binary search + grid swaps (gufo #2140/#2088) +3.1% MTP decode, bit-identical.
- **Qwen4 long context**: pp131072 2,853 tok/s and pp262144 2,725 tok/s (TTFT ≈ 45.9 s / 96.2 s), tg16 no degradation — the v0.9.0 "no long-context stress test" gap is closed for prefill; real-document long context is still TODO.

*Fixes*
- **`serve`**: `-c/--context` help text corrected — 0 means the per-model default.
- **Qwen chat template**: Qwen's official 2026-11-07 template is accepted (port of gufo `96fe7e38`), so official-repo GGUFs load.

Muse-Glimmer is new in this release: measured on the INT4 pair at 32K context; the native 1M context is untested, tree verification was investigated and deliberately skipped, and one known drift-class late-token site is documented in `docs/models/muse-glimmer/QUALITY.md` (E7). Qwen4 remains a preview: E1's acceptance lift is bench-filler-specific — on real-prose serving prompts it reads +2.6% within round noise (directionally positive, kept: reproducible bench win, no regressions); the intermittent cold-start hang is characterized (2 occurrences in 20 attempts at the repro cell) but not fixed; the llama.cpp head-to-head is closed as a documented negative finding — no llama.cpp build on this machine can serve Qwen4 XL; the originally recorded MTP tg128 84.8 was not reproduced (79.8 ± 4.1). The re-landed batch keeps Splice out.

Unpack, run start.cmd, point it at the model downloads in README.txt. Requires a Strix Halo machine and a current AMD driver.
