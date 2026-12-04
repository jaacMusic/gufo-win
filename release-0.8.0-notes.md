**Qwen4-35B-A3B** now runs on the same `qwen4exp` executor as Qwen3.8-Flash-Next: 35B total, 3B active, 40 trunk layers (30 GDN linear, 10 QSA full attention), 256 experts with 8 active, and a 262,144-token verified context, from a 35.2 GB UD-Q4_K_M download. On a Strix Halo it loads in **13.6 s**, prefills at **2,743 tok/s** and decodes at **61.6 tok/s** (**71.9** with MTP) at depth 0. Flash-Next also gets an optional recurrent-depth adapter — 19/20 on the 131K capability pilot at two passes against 18/20 stock — plus `--spec-mode target`, a 2-bit draft-head proxy, and a warm follow-up turn at **131-157 ms** where v0.7.0 took 291-320 ms.

**Qwen4-35B-A3B, first retained numbers** (same machine, one process at a time, greedy; Unsloth UD-Q4_K_M `85a5118` two shards + Q8_0 MTP, `gufo bench -p 2048 -n 128 -r 2`):

| Depth (tokens) | AR pp | AR tg | MTP tg |
| ---: | ---: | ---: | ---: |
| 0 | 2,743 ± 4 | 61.6 ± 0.7 | 71.9 ± 0.6 |
| 8,192 | 1,982 ± 1 | 58.6 ± 0.0 | — |
| 32,768 | 1,809 ± 1 | 54.8 ± 0.2 | — |

The same binary before the Qwen4 fast paths measured 1,453 / 53.2 at depth 0, 1,650 / 57.4 at 8K and 1,496 / 52.9 at 32K (pp / tg). Upstream's UD-Q4_K_XL numbers on this GPU are 3,306 / 58.4, 3,166 / 56.4 and 3,010 / 56.2: decode is 5-10% ahead at depth 0, prefill still behind at depth. MTP at depth is not listed because the repeated bench filler is accepted almost every draft. These are first retained numbers, not a release gate; quality is not qualified.

**Qwen3.8-Flash-Next in this release** (same machine, greedy, UD-Q4_K_XL + shared-Q8_0 MTP). Warm follow-up, 26 new tokens on a 2,064-token prefix:

| Turn | v0.7.0 | v0.8.0 |
| --- | ---: | ---: |
| second | 291-320 ms | **131-157 ms** |
| third | 350-385 ms | **213-235 ms** |

Speculation mode, `-p 256 -n 128`, three repetitions; all three emit the same `output_sha256`:

| Mode | Drafted / accepted | tg128 |
| --- | ---: | ---: |
| `--speculative off` | 0 / 0 | 39.21 ± 0.04 |
| `--speculative mtp` | 113 / 82 | **63.74 ± 0.43** |
| `--spec-mode target` | 0 / 0 | 38.65 ± 0.19 |

`target` keeps the MTP head resident without drafting and trails AR by ~1.5% because the MTP rows still receive the KV-only catch-up. Selected v0.8.0 A/Bs: chained GDN rows +2.8% AR and +2% at 32K, bit-identical; sampled MTP block verification 34.97 -> 37.98 and 36.80 -> 38.20 tok/s with 66/98 -> 75/103 accepted; MTP cost-table rescale 53.5 -> 54.5 at depth 0 and 43.4 -> 44.5 at 16K; `lm_head` Q4_1 decode copy 48.8 -> 53.6 MTP; attention decode splits 8 -> 16 37.2 -> 37.9 AR at depth 0; routed gated GEMV +10.3% at 16K; grouped GEMM raster + 16,384-token prefill chunks pp32768 1,666 -> 1,711/1,696 and HTTP 26.5K 1,551 -> 1,597/1,605. The last retained 8K-256K sweep is the v0.7.0 one (1,705.7 pp / 34.33 AR / 52.16 MTP at 8K through 1,510.6 / 27.54 / 90.37 at 256K); it has not been re-run on this binary.

**What changed**

*Features*
- **Qwen4-35B-A3B**: same `qwen4exp` executor with a `qwen4_35b_a3b` profile; UD-Q4_K_M two shards, optional Q8_0 MTP and `mmproj-BF16` (auto-loaded beside the model). Open the first shard. Load, greedy generation and an OpenAI chat request were verified on Windows/gfx1151 on 2026-12-04. The load path re-encodes the Q5_K token embedding and eight Q6_K routed-down expert tensors to Q8_0 (+~0.7 GiB, small rounding). Fast paths: WMMA causal attention at 4 queries x 8 heads, fused attention/SSM+conv/HC down/HC mix prefill GEMMs, a one-launch HC decode mixer, Q5_K routed down at 64-token tiles, and a Q5_K down view at 4 rows/wave. See `docs/models/qwen4-35b-a3b/`.
- **Qwen4 tokenizer**: `tokenizer.ggml.pre = qwen4` maps to the Qwen35 pre-tokenizer plus `ignore_merges` — an exact whole-word token wins before BPE.
- **Flash-Next loop adapter**: `--loop-adapter <ckpt_final.safetensors>` and `--loop-passes N` (0 is the verified 2-pass default; the merged adapter is trained at T=2). Works in `prompt`, `serve llm` and `bench`; per-pass QSA K/V, indexer and GDN state; snapshots carry the per-pass state; MTP works with the adapter. The 20-case 131K pilot (thinking on, xhigh, greedy, MTP Q8_0) scored stock 18/20 (90.0%, 52.9 tok/s), loop2 19/20 (95.0%, 39.2 tok/s) and loop3 18/20 (90.0%, 30.7 tok/s). T=2 gained AIME-02 and SuperGPQA 17, lost GPQA 1 to a repetition loop that hit the 16K cap after 413 s, and adds ~3.4 GiB at 131K. See `docs/LOOP-ADAPTER.md` and `docs/models/qwen3.8-flash-next/loop-eval/`.
- **`--spec-mode target`** (serve/prompt/bench; config key `specMode`): keeps the MTP head loaded and its state resident but drafts nothing; requires `--speculative mtp` / `--mtp-model`. Zero drafts, identical output.
- **`--mtp-head-proxy on|off`** (serve; default on): screens the draft head through a 2-bit/Q2_K proxy and rescoring the top 64 rows exactly. ~3x smaller head read (270 MB/position -> ~109 MB), +4.9% decode on five fixed greedy prompts with identical acceptance, head pass 264 us cold -> 87-118 us, 0/400 proxy-exact disagreements. The canonical `RequantQ8_0ToQ2_K` least-squares refit added +6% median / +14% weakest turn, and the ScreenCap/CapLogits seal keeps unscreened proxy rows out of the argmax and candidate list at no measurable cost.
- **`--mtp-relaxed P`** (serve; default 0 = exact): opt-in LOSSY sampled verification that keeps a draft the exact test rejects when the target probability is at least P; greedy, penalty and `logit_bias` requests stay exact. P=0.1 measured within noise, so there is no claimed gain.
- **Server images**: up to 64 images, 80 MiB decoded bytes and a 60 s deadline per request (was 16 / 20 MiB / 15 s); per image still 20 MiB encoded and 32 MP decoded, and only user messages may carry `image_url`. A long screenshot session can make later text-only requests fail until the images leave context; `--max-request-bytes` (8 MiB default) is the practical cap.
- **Tools**: `tools/serving/serve-soak.py` (sustained streaming soak, random traffic, mid-stream cancels, near-limit and over-long prompts, optional images, memory sampling, exits 1 on an unexpected outcome), `tools/serving/ttft-probe/probe-turn.ps1` and `switch-probe.ps1`, `tools/gufo/serving_bench.py` with `finish_reason` plus upstream benchmark ports (#1446 #1464 #1485 #1494), and `fetch-qwen4-35b.ps1` for resumable shard downloads.
- **serve** logs the Flash-Next weight-load phase.

*Performance*
- **Qwen4 fast paths**: pp2048 1,453 -> 2,743 at depth 0, 1,650 -> 1,982 at 8K, 1,496 -> 1,809 at 32K; tg128 53.2 -> 61.6, 57.4 -> 58.6, 52.9 -> 54.8.
- **Warm-turn TTFT**: a 26-token follow-up on a 2,064-token prefix falls from 291-320 to 131-157 ms, and the third turn from 350-385 to 213-235 ms. The stable boundary no longer splits a short delta into two full prefill passes, freed pinned snapshot blocks are parked and reused (34-40 ms each), and split-phase capture, a release-gated drain, two-block prewarm, a 1 ms timer and `TCP_NODELAY` cut post-chunk1 stalls from ~50 to ~14 ms.
- **Batched snapshot restore** copies on one stream: 231 MB payload fresh 10.35 -> 4.90/4.81/5.74 ms, a used session 17.13 -> 3.62/7.37/6.54 ms, another prefix 22.62 -> 7.75/4.93/8.19 ms.
- **Chained GDN update rows**: +2.8% AR, +1.9-2.1% at 32K, MTP neutral, output bit-identical.
- **Sampled MTP block verification** (`VerifyMtpBlock`): exact target distribution (200k-decode test checks the 3-token joint within 0.004), 34.97 -> 37.98 and 36.80 -> 38.20 tok/s, accepted 66/98 -> 75/103; greedy unchanged. Runs only for sampled requests with `--mtp-relaxed 0`.
- **MTP cost table** rescaled to 0.80 then 0.72: 53.5 -> 54.5 tok/s at depth 0 and 43.4 -> 44.5 at 16K. The raw fresh table (~0.74) was rejected: it over-drafts and drops acceptance from 66% to 63%.
- **Q4_1 decode copies for `lm_head`** are now the default (MTP 48.8 -> 53.6, AR 36.1 -> 37.5 tok/s); `attn_out` and `hc` also default to Q4_1.
- **Attention decode splits 8 -> 16**: AR 37.2 -> 37.9 at depth 0 and 34.0 -> 34.9 at 16K; MTP flat; 32 splits measured worse.
- **Routed gated decode GEMV** at 4 rows per block: +0.4% at depth 0, +10.3% at 16K; 8 rows gives the gain back.
- **Grouped GEMM raster + 16,384-token prefill chunks** (upstream #933): pp32768 1,666 -> 1,711/1,696, pp8192 1,758/1,734 -> 1,749/1,754, HTTP 26.5K 1,551 -> 1,597/1,605 and 7.3K 1,598 -> 1,626/1,624; peak GTT 68.5 -> 72.6 GiB. A lone long prefill now yields every 16K rows, so another request waits at most ~10 s.
- **Batched decode is bit-identical to a lone session up to 8 rows**: width-dependent routes defer to the one-row form, batched MTP heads use each request's head shape, verification runs in waves, and draft chains keep prompt lookup, the stop-token cut and the survival floor. `session_test` C2/C4/C6/C8 match logits, RNG, acceptance and snapshot bytes exactly.
- **Q2_K decode copies** are opt-in (`GUFO_DECODE_COPY=q2`; default classes `ssm_in,ssm_out,attn_qkv`): +12.1%/+8.8% AR, but they hurt MTP (~45.4 vs 46.8 tok/s), so the default stays balanced for MTP serving.

*Fixes*
- **ASR** answers 400 `invalid_audio_input` for undecodable audio instead of failing obscurely.
- **Streamed OpenAI tool calls**: code fences and code spans split across streamed pieces are tracked; a closing fence disproved by trailing text reopens the span, and provisional spans are held until the final piece so a call marker inside markup is not emitted early.
- **Scheduler**: deferred decode tokens advance before a multi-token step and stay near resume boundaries; a queued request is admitted while a capture is parked; a decode batch completes when bookkeeping throws (upstream #1465).
- **Snapshots**: the split-snapshot position is recorded before state is released, GDN replay is drained before capture, the drain is skipped for sessions without chained rows, and a mid-turn race that restored a stale recurrent state is closed.
- **Loop adapter**: per-pass recurrent/KV state, batching/`t_max`/coda gates, MTP enabled with the adapter, and snapshot per-pass state.
- **Hosted test suite** repaired; new coverage for the loop adapter, MTP sampling block frequencies, GDN/HC/MoE ops, config, tokenizer `ignore_merges`, the ASR audio API, scheduler deferred advance and the serving bench.

Qwen4 is a preview: the chat template is not recognized, so serve falls back to legacy ChatML and does not emit the Qwen4 reasoning-effort system line or its exact `<tool_call>` XML. Performance and quality are not qualified, and long context (131K-1M), tool calling, multi-turn reasoning and batched throughput were not exercised. The loop adapter is serial in batched decode, and its 20-case pilot shows direction, not a quality win; T=2 lost GPQA case 1 to a 16K repetition loop. `--mtp-relaxed` is lossy and off by default. Snapshotting a session that still owes chained GDN rows during another thread's capture remains unsafe. Qwen4 prefill is still below upstream at depth.

Unpack, run start.cmd, point it at the model downloads in README.txt. Requires a Strix Halo machine and a current AMD driver.
