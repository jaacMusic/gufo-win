# Shared `qwen4exp` engine

`qwen4exp` is the GGUF architecture used by Qwen3.8-Flash-Next,
Qwen4-35B-A3B and Agnes-3.1-Flash. The runtime lives in
[`src/models/qwen38_flash_next`](../../src/models/qwen38_flash_next); that
directory name is historical, not a model restriction. One executor handles
all three models, and the geometry is selected from GGUF metadata by a small
whitelist of profiles in `config.cpp`.

Two rules keep the model list maintainable:

- Model-specific values live in a profile in `Config::FromGguf`; shared
  structure and kernel assumptions live in `common_geometry()`.
- Tensor names and quantization formats are additive. New layouts get a
  binder branch with the old branch kept as the fallback.

## Profiles

| | `qwen38_flash_next` | `qwen4_35b_a3b` | `agnes_3_1_flash` |
| --- | --- | --- | --- |
| Model | Qwen3.8-Flash-Next | Qwen4-35B-A3B | Agnes-3.1-Flash |
| Trunk layers | 48 | 40 | 48 |
| Hidden size | 2560 | 2048 | 2048 |
| Hyper-connections | 4 streams | 4 streams | 4 streams |
| HC low rank | 320 | 256 | 256 |
| Attention heads / KV | 24 / 2 | 16 / 2 | 16 / 2 |
| SSM value heads | 48 | 32 | 32 |
| Experts / used | 512 / 10 | 256 / 8 | 256 / 8 |
| Expert FF / shared FF | 640 / 640 | 512 / 512 | 512 / 512 |
| PLE n-gram / heads / dim | 3 / 8 / 160 | 3 / 8 / 128 | 3 / 8 / 128 |
| PLE conv kernel | 4 | 4 | 4 |

The shared structural values are:

| Field | Value |
| --- | --- |
| `full_attention_interval` | 4 |
| Attention `head_dim` | 256 |
| Rotary dimension / sections | 64 / `{11, 11, 10, 0}` |
| QSA indexer heads / head dim | 4 / 128 |
| Indexer top-k / compress ratio | 2048 / 4 |
| SSM conv kernel / state / head dim | 4 / 128 / 128 |
| SSM key heads | 16 |
| MTP output layers | at most 1 |

Config rejects an unknown geometry instead of guessing. The structural checks
before the profile whitelist already cover the common constraints (`block_count
% full_attention_interval == 0`, PLE on a linear layer, `ssm_inner_size ==
SSM value dimension`, and so on).

## Code map

| Path | Responsibility |
| --- | --- |
| `config.cpp/.hpp` | Metadata parsing, shared checks, profile whitelist |
| `weights.cpp/.hpp` | Tensor names, shapes, fused-row views, formats |
| `engine.cpp/.hpp` | Load, session state, prefill/decode, MTP wiring |
| `reference.cpp` | CPU reference for operators and replay |
| `kernels/rocm/device_model.*` | Weight upload, format conversion, support checks |
| `kernels/rocm/executor.*` | Per-layer GPU execution and fast-path selection |
| `kernels/rocm/batch.*` | Batched MTP/GDN helpers |
| `kernels/rocm/kernels.hip.cpp` | Generic and specialized HIP kernels |
| `kernels/npu/*` | Optional NPU lanes; geometry-gated, Qwen4 pads K=2048 to 2560; 2 slices default, measured neutral to ~7% slower above it |

The loader reads every tensor header before allocating device buffers, so a
name, shape or format mismatch fails during load with the tensor name.

## Fused tensors

Newer converters concatenate matrices along the output (row) dimension. The
binder creates row-range views instead of copying: `Binder::Rows` advances the
payload pointer and file offset by `RowBytes(type, cols) * start` and shortens
`rows`. A view keeps the original type and shard.

| GGUF tensor | Fused row order | Split into |
| --- | --- | --- |
| `hc_attn_down_inject.weight` | down, then inject | `hc_attn_down` + `hc_attn_inject` |
| `hc_ffn_down_inject.weight` | down, then inject | `hc_ffn_down` + `hc_ffn_inject` |
| `attn_qkv_gate.weight` | QKV, then gate | `attn_qkv` + `attn_gate` (linear layers) |
| `ssm_beta_alpha.weight` | beta, then alpha | `ssm_beta` + `ssm_alpha` (linear layers) |
| `nextn.eh_proj.weight` | fc_embedding, then fc_hidden | MTP input projection |

Attention layers already store `attn_q.weight` as `[Q | gate]`; the binder
models it as `2 * AttentionQDim` rows. This is unchanged from Qwen3.8.

The old separate names (`*_down.weight` and `*_inject.weight`,
`attn_qkv.weight` and `attn_gate.weight`, `ssm_beta.weight` and
`ssm_alpha.weight`) remain the fallback whenever the fused tensor is absent.
That is what keeps the Qwen3.8 artifact working without a converter step.

Fusion order is taken from llama.cpp's `qwen4exp` converter
(`_SHARED_INPUT_MERGES`) and `src/models/qwen4exp.cpp` (`create_merged` and
`ggml_view_*`).

## Quantization

The binder accepts formats that the artifact actually uses; the HIP device
model may need to re-encode a format that no production kernel reads.

| Tensor class | Formats accepted by the binder | HIP load behavior |
| --- | --- | --- |
| Dense projections | Q8_0, Q4_K, Q5_K, Q6_K, BF16, F16, F32 (Q4_K only for `nextn.eh_proj`) | Q8_0/BF16/F16/F32 read directly; Q4_K/Q5_K re-encode to Q8_0 (Agnes Q4_K_M and Qwen4 UD-Q4_K_XL MTP blocks); dense Q6_K is not a production kernel format |
| Routed experts | Q4_K, Q5_K, Q6_K, Q5_1, Q8_0, IQ3_S, IQ4_XS, IQ4_NL | Read directly; the routed kernels decode Q6_K natively |
| Token embedding / output | Q8_0, Q5_K, Q6_K, IQ4_NL, BF16, F16, F32 | Q5_K/Q6_K/IQ4_NL re-encode to Q8_0 because the embedding path's `SmallType` is BF16/F16/Q8_0/F32 |
| HC mixers | Q8_0, Q5_K, BF16, F16, F32 | Q8_0/BF16/F16/F32 read directly; Q5_K down/up re-encode to Q8_0 and the inject dequantizes to F32 |
| PLE table | IQ4_NL, Q4_0, Q8_0, BF16 | read directly from the PLE shard |
| `ssm_conv1d` | F32 | read directly |
| `ple_conv1d` | F32, F16 | F16 widens to F32 at load (`PleConv` reads F32) |

Qwen4-35B-A3B exercises the new rows: UD-Q4_K_M has a Q5_K token embedding,
while UD-Q4_K_XL has an IQ4_NL token embedding and Q5_K MTP dense/HC tensors;
both have Q6_K routed down experts and F16 `ple_conv1d` (widened exactly to F32
on the host for both the HIP load and the CPU reference). The embedding
re-encoding adds about 0.2 GiB of device memory and introduces Q8_0 rounding;
it is not bit-identical to a hypothetical native Q5_K kernel. The Q6_K routed
down experts upload as stored and decode natively.

A future artifact with dense Q6_K would pass the binder but fail later unless a
production kernel is added or a re-encode is added to `device_model.cpp`. The
loader's support check is the place to make that explicit.

## Kernel fast paths

The model is correct on the generic paths. Several specializations still check
only the Qwen3.8 geometry and therefore do not run for Qwen4.

| Path | Requirement | Qwen4 behavior |
| --- | --- | --- |
| `WmmaCausalAttention` | heads 24 or 16, KV 2, head dim 256, ratio 4 | both profiles; 16 heads packs 4 queries x 8 heads into 16-row tiles |
| Fused attention projection | rows `(2*heads+4)*256`, cols hidden | both profiles (13312/2560 and 8192/2048) |
| `WmmaExperts` | gate/up Q4_K or Q5_K, down Q5_1, Q8_0 or Q5_K | Q5_K down runs in the 64-token tile; Q4_K still 48; IQ4_XS gate/up uses the generic routed path |
| HC / SSM tiled paths | hidden 2560/2048, rank 320/256, SSM rows 16384/12288 | both profiles |
| Routed expert fused gate/up | `hidden % 256 == 0`, `expert_ff % 64 == 0` | passes (2048 / 512) |
| Router top-k | up to 512 experts | passes (256) |
| NPU lanes | pinned K=2560 kernel, token block 4096 | both profiles; Qwen4's K=2048 rows are zero-padded, so z slices 4 plus optional qkv slices apply |

Do not extend a fast path before the generic path passes load and generation for
the new profile. The generic attention fallback is the correctness reference for
the WMMA path.

## PLE table

`per_layer_token_embd.weight` is the n-gram table. Its rows are the
concatenation of 16 hash heads, so `ple_rows` is the sum of the head vocabulary
sizes, not a power of two. Qwen4-35B-A3B has 160,003,584 rows of 128 values in
an IQ4_NL tensor (about 11.5 GB) in its own shard; Agnes-3.1-Flash carries the
same shape as a single-file Q4_0 tensor. The row count fits `uint32_t`; the
table is read from disk rather than expanded on the device.

## Tokenizer

`tokenizer.ggml.pre` selects the pre-tokenizer:

- `qwen35` keeps the Qwen3.8 behavior: Qwen35 splitting plus normal BPE.
- `qwen4` uses the same splitting and additionally sets `ignore_merges`.
  Each split piece is byte-encoded and looked up as one exact token before BPE;
  an exact whole-word match is emitted as one token even when BPE would split
  it. This mirrors llama.cpp's `QWEN35` pre-tokenizer with `ignore_merges=true`.

`qwen_tokenizer_test` covers both values. If a future tokenizer reports a new
`pre` string, add it explicitly; do not assume `kNone` is harmless.

## Chat template

Chat rendering is separate from the architecture. `chat_template.cpp` recognizes
the Qwen3.8 template hashes, the Qwen3.8 artifact name, and the Qwen4 template
hashes (`OfficialQwen4TemplateSha256()` and SHA-256
`50383841da44f207c2963a785171af043576cd160e905140878537cf72dd4e78` for the
Unsloth GGUF). The Qwen4 profile is selected from the tokenizer `qwen4`
pre-tokenizer; `DialectOf` also recognizes the template metadata hash.

The Qwen4 renderer emits:

- A synthetic system block `Reasoning effort is set to <xhigh|high|low|off>.`
  (default `high` for Qwen4, `xhigh` for Agnes; `enable_thinking=false` means
  `off`). Agnes keeps low/medium/high/xhigh distinct but prints `high` for
  medium, and appends its fixed identity system block after the effort block.
- Reasoning wrapped in `<think>...</think>`, not the Qwen3.8 framing.
- `preserve_thinking` defaults true and keeps reasoning from/after the last
  user turn.
- Tool calls as `<tool_call>` / `<function=...>` / `<parameter=...>` XML.
- Tool results as `<|im_start|>tool\n...\n<|im_end|>`.
- Generation prompt `<|im_start|>assistant\n<think>`, with an immediate
  `</think>` when effort is `off`.
- `continue_final_message` continues the final assistant message without its
  terminator or a generation prompt.

## MTP

The target GGUF has `nextn_predict_layers = 1` and a block at index
`num_layers` (block 40 for Qwen4, block 48 for Agnes). The trunk loader binds
only `0 .. num_layers - 1`; the draft block is bound from the file named by
`--mtp-model`, which may be a sidecar or the trunk file itself when it carries
the in-file block (Agnes-3.1-Flash Q4_K_M does).

`MtpWeights::Bind` parses the `--mtp-model` file with
`Config::FromGguf(reader, false)`, so it must pass the same profile whitelist,
and `MtpMatches` checks the trunk's inference constants. That file supplies the
draft block tensors; token embedding and the LM head are borrowed from the
trunk. `serve` enables MTP when `--mtp-model` is present; `prompt` and `bench`
require `--speculative mtp`.

## Adding a profile

1. Add the model row to [the model index](README.md) and a model folder with
   acquisition, launch and verification notes.
2. Add a profile to `Config::FromGguf` in `config.cpp`. Keep shared values in
   `common_geometry()`; add only the model-specific numbers to the profile.
3. Run the config test first. It covers the old profile and the new metadata, so
   a change that breaks Qwen3.8 is caught without loading weights.
4. Bind any new tensor names in `weights.cpp`. Prefer `Binder::Rows` over copies
   for fused output-dimension concatenations, and keep the old-name fallback.
5. Add the GGUF formats to the relevant binder list. If a HIP production path
   does not read one, either add a conversion in
   `kernels/rocm/device_model.cpp` or reject it explicitly at load.
6. Check `tokenizer.ggml.pre`; add a pre-tokenizer mapping and
   `ignore_merges` behavior with a tokenizer test.
7. Extract `chat_template` and its SHA-256. Add a profile hash or artifact
   detector plus renderer semantics; do not rely on the legacy fallback for a
   new format.
8. If the model has MTP, verify the sidecar's metadata passes the profile
   whitelist and `MtpMatches`, then test AR and speculative decode.
9. Verify with a short greedy prompt and an OpenAI-compatible
   `/v1/chat/completions` request. Check `/v1/models`, token counts, finish
   reason and that a second engine process is not already holding the weights.
10. Record only measured, dated numbers in `BENCHMARKS.md`; keep single smoke
    runs labeled as such.

## Related

- [Qwen3.8 Flash-Next](qwen3.8-flash-next/README.md)
- [Qwen4-35B-A3B](qwen4-35b-a3b/README.md)
- [Agnes-3.1-Flash](agnes-3.1-flash/README.md)
- [Model index](README.md)
