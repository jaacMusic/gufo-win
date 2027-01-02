**Agnes-3.1-Flash joins the launcher** — a 48-layer hybrid recurrent/QSA mixture-of-experts text and image model on the shared qwen4exp executor, shipped as a single-file Q4_K_M checkpoint with an in-file MTP block (no sidecar; `--mtp-model` points at the trunk itself) and an optional BF16 vision projector. MTP lifts greedy decode **+39.6%** (58.20 → 81.25 tok/s) for about 1.9% prefill, with byte-identical greedy output against AR. The same release makes Muse-Glimmer's **warm load 5.4x faster** (16.75 → 3.09 s) with 8 pinned-staging loader workers, lands upstream's **prompt-view copy drafting** at **+45.8% / +49.2%** on copy workloads (acceptance 96.6% → 99.9%, greedy identity kept), and opts the CLI out of Windows background power throttling. The server gains template-aware **token-count endpoints** for Chat Completions, Responses and Messages, and Qwen4-35B-A3B gets its model-card chat template in `serve` instead of the legacy ChatML fallback.

### Agnes-3.1-Flash — new model

Measured with the release binary (`gufo bench -p 2048 -n 128 -r 3 --temperature 0`, Q4_K_M 36.1 GiB, greedy):

| Arm | pp2048 | tg128 | Load |
| --- | --- | --- | --- |
| AR | 2393.0 ± 6.0 | 58.20 ± 0.12 | 9.46 s |
| MTP, 6 drafts | 2346.9 ± 2.9 | **81.25 ± 0.42** | 9.60 s |

MTP lifts decode +39.6% and costs about 1.9% prefill; the 4- and 6-draft arms sit within the bars (a single-run sweep over 4/5/6/7 drafts measured 80.80/80.38/80.73/80.75 tok/s). Two greedy 64-token prompts came back byte-identical under AR and MTP, and `serve` answered a greedy chat request at 84.54 tok/s decode.

**New in this release:**
- 48-trunk-layer profile on the shared qwen4exp executor; single-file Q4_K_M with the in-file MTP block (`blk.48`, no sidecar) and Q4_0 PLE-table support (new `DequantizeQ4_0`; n-gram tables accept Q4_0 — the 10.7 GiB table streams from disk).
- Chat template defaults to `xhigh` reasoning effort and emits its fixed identity system block; optional BF16 vision projector.
- `serve` and the launcher detect the `agnes` family, pair the mmproj automatically and enable the in-file MTP; fetch scripts pinned to the verified revision.

### Qwen4-35B-A3B

**New in this release:**
- **Chat template**: `serve` no longer falls back to the legacy ChatML renderer for Qwen4 — the template is recognized from the official and Unsloth GGUF template hashes plus the tokenizer's `qwen4` pre-tokenizer, and renders the model-card format: the synthetic `Reasoning effort is set to <xhigh|high|low|off>` system line (default `high`; `enable_thinking=false` means `off`), compact thinking history, `<think>`-wrapped reasoning, the exact `<tool_call>` XML tool format and `continue_final_message`. Qwen4's padding token also stops generation as an extra EOS. Template output is unit-tested; live tool calling, `preserve_thinking` and multi-turn reasoning remain unexercised.
- **DFlash2 per-place causal context window** (libosmos C5): kept as a consistency fix after the 12-31 A/B — no measured gain at 8-13K contexts (acceptance deltas mixed signs = noise), but it removes the anchor-based deviation from the mask the drafter was trained with, costs nothing at runtime, and is bit-identical on short contexts by construction and measurement.
- **DFlash2 vocab-bounds guards** in `k_top16_of_list` and `k_dequant256` (mbufo 2fd79b6c3).
- **UD-Q4_K_XL fetch** pinned to the verified UD3.5 revision, so the shard can never silently move again.

### Muse-Glimmer-1.5-30B

Weight-load parallelism (8 pinned-staging workers, 32 MiB slots; bit-identity gate PASS — full readback memcmp of all 418 matrices / 17.60 GB, 7 runs):

| Cell | Baseline | Final | Δ |
| --- | ---: | ---: | ---: |
| Warm load (15.7 GB trunk) | 16.75 s | **3.09 s** | 5.4x faster |
| Cold load | 27.5 s | **13-17 s** | 1.6-2.1x faster (disk-bound) |
| DFlash draft weights (2.95 GB) | 1.32/1.20 s | **0.31 s** | ~4x faster |

The warm loader now runs at 5.31 GiB/s, near the reference band, and the cold loader at 78-106% of the box's raw read ceiling — the old code was below it. The drafter's codebook Q8_0→BF16 widen overlaps the DMA; resolve/alloc stay sequential so error ordering is preserved.

**New in this release:**
- **Parallelized weight loaders** (the table above), behind a full-readback bit-identity gate; a new manual `gufo-muse-load-test` driver covers it.
- **Decode numbers re-baselined cache-immune**: the 12-31 re-baseline supersedes the house `muse_ab.py` decode medians — the measuring call was hitting the continuation cache an earlier call populated (~1.8x inflated on the anchor cell), so v0.11.0's "decode-greedy 24.0" was a cache-hit value. Re-measured cache-immune it is **18.3 (18.2-28.2, drafter-acceptance variance; report the range)**, with the plain no-drafter anchor at **10.2 tok/s (~4K, ±0.2 across sessions and builds)** the tight reproducible cell.
- **FQ4 W4A8 decode extension reverted**: built, gated and then reverted — it is inert on every model this fork can load (0 of 416 trunk matrices repack on both local Muse GGUFs — Unsloth's per-sub-block scales fail the kernel's shared-scale check); libosmos's decode gain was measured on Meta's official QAT weights.

### Qwen3.8-Flash-Next and Qwen3.8-27B

Prompt-view copy drafting (upstream #2686+#2696; serve rig, 3.5K-token numbered-file echo prompts, `--speculative mtp --draft-tokens 7 --prompt-lookup`, unique nonces, `cached=0`):

| Round totals | Draft acceptance | Completion texts |
| --- | ---: | --- |
| 138.4 / 135.9 tok/s | 96.6% | 6/6 pairs byte-identical |
| **201.9 / 202.7 tok/s** | **99.9%** | byte-identical; greedy identity kept |

**+45.8% / +49.2%**, with greedy output byte-identical old vs new.

**New in this release:**
- **Prompt-view copy drafting**: views are built on the first speculative step; a seeded sampled output must replay, so a view copy must beat the context match. Wired into Qwen3.8-Flash-Next and the 27B dflash backend behind a greedy-only gate.
- **copy_cap clamp**: with `--draft-tokens < 7` + `--prompt-lookup`, the copy path could fill the chain past `max_speculative` and verify rejected it ("token batch is empty or exceeds the batch limit"); the clamp applies only below the decode-row floor, so wide-span opt-ins are unaffected.
- **DFlash2 draft-injection priming** (mbufo 78f10ca93, 27B backend): BF16 injections of 32+ rows route to hipBLASLt at the injection-capacity rows, with the context GEMMs prewarmed. Load-time measurement deferred — no 27B GGUF on this machine.
- **Carry-free SWAR bias subtraction** for Q6_K/Q3_K decode (upstream #2668): the 2-op forms are bit-identical to the old OR-based ones (proven upstream, gated here on the existing bit-exact coverage) — a free micro-opt on the flagship decode path.
- **HC-combine residual RMS** ordered across HIP compilers (upstream #2632): results are bit-stable across compiler versions (both HcCombine variants). The kernel lives in the shared qwen4exp executor, so this also covers Qwen4 and Agnes.

### Qwen-Image-2.1

**New in this release:**
- **GEMM prewarm** (upstream #2700): the GEMM libraries load at init and warm up before the first request — first requests up to 16% faster, sustained 4-6% (upstream measurement).

### Server, CLI and gufo-desk

**New in this release:**
- **Token-count endpoints**: `POST /v1/chat/completions/input_tokens`, `POST /v1/responses/input_tokens` and `POST /v1/messages/count_tokens` (previously 501) count the complete prompt — same body, template, tools, images and model selection as their generation endpoints, without scheduling inference or touching caches, metrics or generation state. Generation metrics got honest at the same time: TTFT and prefill speed now count to the first non-empty visible text, and prefill speed excludes queue and cache-restore time.
- **Windows power-throttling opt-out** (mbufo 739876688): Windows runs windowless processes at reduced clocks — mbufo measured speech 2x slower under it. A no-op for visible-console runs and insurance for headless/background servers.
- **gufo-desk GUI**: the dashboard grid stays responsive on narrower windows instead of compressing five cards into slivers (layout tests added).

Unpack, run start.cmd, point it at the model downloads in README.txt. Requires a Strix Halo machine and a current AMD driver.