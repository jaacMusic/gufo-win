# libosmos review (2026-11-19)

Review of `github.com/mrsirg97-rgb/libosmos` @ `main` (pushed 2026-11-18,
app 0.9.2, MIT) for anything portable to Gufo. Same target box as us
(Ryzen AI MAX+ 395, gfx1151, 128 GB unified), but Linux + ROCm 7.15 only:
it does not build on Windows, so nothing of its runtime stack is directly
reusable. It ships its own OpenAI-compatible server (`osmos-api`), an
installer, and three model families, one of which is ours
(Qwen3.8-Flash-Next, `qwen4exp`, fully GPU-resident). Its `DESIGN.md`
(~180 KB) records measured numbers per decision, including a "what does
not help" list, and it carries its own oracle tests.

## Standing on the same hardware

| | Gufo (UD-Q4_K_XL, 111 GB) | libosmos (UD-IQ3_XXS, 84 GB) |
| --- | --- | --- |
| prefill 8K | 1,695 tok/s | 952 tok/s |
| prefill 32K / 65K | 1,642 @32K | 865 @65K |
| decode | 6-kind median 64.58 (50.9–77.3) | 50.7 MTP-drafted; 83.5 / 63.2 / 75.4 per kind |

We are ahead on prefill while running a ~30% larger weight set. Their decode
edge, where it exists, is the smaller pack plus DFlash2, not kernel work. The
comparison is not apples-to-apples (their per-kind set uses longer outputs and
a 84 GB pack); it is close enough that no engine-side port is indicated.

## Ported

None. Every item below was checked against our tree and found already
implemented, not applicable, or measured slower here.

## Already ours

| Item | Evidence |
| --- | --- |
| Prompt logits for the last row only (their 0.6.3 win, ~3.6% of a prompt) | `engine.cpp:981,1001` passes `1` as the wanted-row count; `engine.hpp:196` documents the all-rows form as a numerical A/B only; `engine.cpp:1120` copies row n-1. |
| Narrow-batch indexer select (their 0.7.4) | `SelectMarkKernel` in `kernels/rocm/kernels.hip.cpp:2754-3050`, with a 1024-thread path for `n_tokens <= 4` (`kNarrowMarkThreads`, line 8188). |
| Snapshot before mutable assistant framing (their 0.7.5 prompt-reuse fix) | `TextPreparedPrompt::cache_prefix_tokens` in `text_model_runner.hpp:40-41`: "Snapshot before mutable assistant framing. Zero uses the complete prompt." |
| Cache identity that survives a re-quant (their 0.9.2 (c)) | Disk-store keys are built from a `compatibility_identity` that includes the model's SHA-256 artifact fingerprint (`inference_backend.cpp:174-247`, `continuation_disk_store.cpp:43-54`). Their bug was matching by file name and size; ours cannot collide that way. |
| `context_length_exceeded` on an over-long prompt (their (f)) | `http_server.cpp:715,765,844`. |
| Truncation reported as truncation (their (d)) | The Responses API emits `status: incomplete` + `incomplete_details.reason: max_output_tokens` (`openai_chat.cpp:1675-1693`). |
| NPU prompt share | Ours is `GUFO_NPU_PREFILL=1` with `npu_retry.hpp` / `xrt_runtime*`; measured +2.1% vs their +2.7%. Same ballpark, same conclusion. |

The chat-completions `FinishReason()` (`openai_chat.cpp:1333-1345`) tests
`has_tool_calls` before `kLength`, so a truncated answer that still parses a
complete call reports `tool_calls`. That is the residual half of their (d) and
a 3-line reorder if a client ever cares; in practice a truncated call usually
fails to parse and falls through to `length`.

## Evaluated and rejected

| Item | Reason |
| --- | --- |
| Q8_0 KV cache (their default; 13 KB/token/12 layers) | Ours is F16 (`kernels/rocm/executor.hpp:84`), 2 KB/token/layer × 12 attention layers = 24 KB/token, ~6.3 GB at 256K. Q8_0 saves ~2.9 GB and their +9% prefill was against F32; against F16 the gain is a few percent, at the cost of a dequant path inside attention. Skip. |
| Blocked 64×64 indexer prompt-step score kernel (44.2 → 15.9 ms per 256-token step at 511K) | Applies only to steps ≥32 tokens and only at depth. For us the indexer is ~2 ms of a ~40 ms token at 256K (~5%), so a 2–3× kernel gain is ~3% at the depth where few runs live. Revisit only if the depth measurement below shows the indexer dominating. |
| `fa_whole_kernel` (key chunk read once for a group of 10 tokens, +22% on 16K prompt) | They only use it for models *without* QSA picks; Qwen with picks keeps their per-token kernel, as do we. Our prefill is already 1.65–1.7× theirs. |
| Determinism contract / bit-exact int8 CPU lane (AVX-512 VNNI+VBMI) | No performance value; we have no CPU lane to keep in sync. |
| Their expert membrane (LRU cache, `O_DIRECT` into HIP-registered host pages, need-ordered priority queue) | Solves streaming experts that do not fit. Our DeepSeek-V4-Flash pack is 80.76 GiB and resident (`docs/models/deepseek-v4-flash/README.md:4`). Relevant only if we adopt a 140–250 GB UD pack. |
| Agent-harness loop signals (`osmos.loop`, `x-osmos-loop`, orphaned-call filler) | Cheap and model-independent, but no client of ours asks for it. Feature request, not a port. |
| `POST /v1/answer_now`, documents (PDF/docx/pptx/xlsx), session-affinity headers, `/props` | API surface parity. Nothing here reads the model better. |

## Corrections to earlier notes

`logprobs` is **not** a bug. The chat and text endpoints refuse
`logprobs: true` with 400 `unsupported_field` (`openai_chat.cpp:733-751`,
`http_server.cpp:537-562`); only the Responses-API streaming events carry an
empty `logprobs` array as wire shape (`openai_chat.cpp:1671,1727,1739`). Real
per-token log probabilities would mean plumbing sampler top-k through three
APIs; no caller has asked.

## Independent confirmation of our own rejections

Their DESIGN.md measures and rejects the same things we did, on the same GPU:

- second stream for inject / next matrices: 319 → 351-399 µs per layer;
- settling a prompt's hottest experts before decode: 15.6 → 14.9 tok/s;
- lane chunks made consecutive for wider loads: q_b 185 → 140 GB/s;
- touching the next slab early: experts 8.2 → 8.4 ms;
- HIP graphs for a decode step: replay no faster than launches;
- wave64: a wash;
- prompt-GEMM rewrites: bigger blocks -5..-15%, other grids -14..-45%, x in
  LDS -22%;
- codebook expert-kernel prefetch / LDS variants and token-split NPU tiling.

Their one exception is the shared expert on a second stream (+7.9% plain /
+8.7% MTP at IQ3_XXS), which we measured as −0.5..0.9% at Q4_K_XL
(`docs/EXPERIMENTS.md:330`). IQ3_XXS leaves bandwidth headroom that Q4_K_XL
does not. Our measurement stands.

Their ceiling numbers also agree with ours: decode is bandwidth-bound with the
dense matrices at ~181 GB/s against a 242 GB/s ceiling, the head at 93% of
ceiling, the remaining decode gap being K-partition chain length (sum order)
rather than launch overhead (1,743 kernels, 2.2 µs gaps), and the prompt GEMM
at 67% of the 53 TFLOP/s WMMA ceiling with a rewrite ceiling of ~+20%.

## Open ground

Our MTP cycle-cost table is measured only at 4,096 and 32,768 and extrapolates
from there to the native limit (`mtp_costs.hpp:60-79`), so draft policy past
32K is priced from a guess. libosmos measured 65K / 261K / 457K and found the
QSA indexer was ~36% of the depth cost. That was the only item in this review
that could still change a decision, so it was measured.

`gufo bench -p 2048 -n 128 -d 65536,131072,245760 --speculative mtp`
(UD-Q4_K_XL + shared-Q8_0 MTP, gfx1151, 103.69 GiB resident, 2026-11-19):

| depth | pp2048 | tg128 (MTP) |
| --- | --- | --- |
| 65,536 | 1,394.88 | 95.86 |
| 131,072 | 1,336.65 | 96.22 |
| 245,760 | 1,248.32 | 92.64 |

Decode is flat: 3.3% from 65K to 245K, and 131K is marginally *faster* than
65K. Prefill of a fresh 2K prompt against deep context costs 10.5% over the
same span, which is the sparse select reading 245K worth of blocks for every
row, not a cliff. libosmos lost 36% of decode over 65K → 457K and attributed
it to the indexer; our `SelectScoreKernel`/`SelectMarkKernel` split does not
show that, which is the useful comparison this measurement produced.

Caveats: the bench sequence is repetitive, so MTP accepted 112/112 drafts and
these tg numbers are an upper bound; acceptance on free text will be lower at
any depth. `gufo bench` also does not set `--mtp-policy survival` or the latin
draft vocabulary (serve-only flags), so bench is slightly pessimistic in
policy terms. Neither affects the depth trend.

**Verdict: no port indicated, and the depth trend is flat enough that the
extrapolated section of the MTP cost table can stay.** The blocked indexer
kernel above stays rejected; its ceiling at 245K is now known to be ~3%, not
the ~36% it buys libosmos on their stack.
