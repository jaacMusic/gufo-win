# Qwen4 35B-A3B

Hybrid recurrent/QSA mixture-of-experts text model on gfx1151.
Supported targets: `unsloth/Qwen4-35B-A3B-GGUF`, **UD-Q4_K_M** and
**UD-Q4_K_XL** (two shards), with the optional Q8_0 or Q5_K MTP sidecar.
`ukisai/Swift-Qwen4-35B-A3B-GGUF` **Q4_K_XL** is the same 911-tensor
`qwen4exp` layout and loads unchanged; use the unsloth MTP sidecar beside it.

Status: load, greedy generation and an OpenAI-compatible chat request were
verified on Windows/gfx1151 on 2026-12-04. Performance and quality are not
qualified; only short prompts were run. The Qwen4 chat template renders the
model-card system lead, effort defaults (thinking on, effort high), compact
thinking history, XML tool calls and `continue_final_message`; live tool calling
and multi-turn reasoning remain unexercised (see [Known gaps](#known-gaps)).

This model uses the same `qwen4exp` executor as Qwen3.8-Flash-Next. Shared
architecture, tensor fusion, quantization and kernel-fallback notes are in
[the engine guide](../qwen4exp-engine.md).

## Files

| File | Size | Purpose |
| --- | --- | --- |
| `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` | 23,664,328,800 B (22.0 GiB) | Metadata and 911 tensors; open this shard |
| `Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf` | 11,520,258,240 B (10.7 GiB) | PLE table (`per_layer_token_embd.weight`) |
| `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` | 24,719,106,144 B (23.0 GiB) | XL shard 1; same layout |
| `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` | 11,520,258,240 B (10.7 GiB) | XL PLE table |
| `mtp-Qwen4-35B-A3B-Q8_0.gguf` | 2,006,805,984 B (1.9 GiB) | Optional MTP draft block |
| `mtp-Qwen4-35B-A3B-Q5_K.gguf` | 1,685,523,936 B (1.6 GiB) | Optional MTP draft block, Q5_K |
| `mmproj-BF16.gguf` | 902,822,144 B (0.9 GiB) | Optional vision projector; place beside the model |
| `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` | 240,356,608 B (0.2 GiB) | Optional DFlash2 drafter (Q4_K/Q6_K recipe; see [DFlash2](DFLASH2.md)) |

Total target weights are about 35.2 GB (decimal), plus the MTP sidecar. The PLE
table is 160,003,584 rows by 128 values in IQ4_NL and accounts for about
11.5 GB.

## Download

```sh
hf download unsloth/Qwen4-35B-A3B-GGUF \
  --revision 85a51187d937d87d799be9a10fa30732ee31432c \
  --include "UD-Q4_K_M/*" "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf" "mmproj-BF16.gguf" \
  --local-dir models/qwen4-35b-a3b
```

For **UD-Q4_K_XL**, include `"UD-Q4_K_XL/*"` and
`"MTP/mtp-Qwen4-35B-A3B-Q5_K.gguf"` instead; the commands below work unchanged.

The `ukisai/Swift-Qwen4-35B-A3B-GGUF` mirror carries only the two Q4_K_XL
shards; `fetch-qwen4-35b.ps1` defaults to it. Its weights are identical to the
unsloth Q4_K_XL pair (same tensor names, shapes, types and data sizes), so the
commands below work after pointing `$MODEL` at its first shard. Download the
MTP sidecar from the unsloth repo separately; the text model needs no mmproj.

On Windows, use the resumable shard fetcher from
[WINDOWS-DEV.md](../../WINDOWS-DEV.md#model-downloads) if the Hugging Face CLI
cannot finish the pull.

## Load and run

Linux, after `nix build`:

```sh
MODEL=models/qwen4-35b-a3b/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
MTP=models/qwen4-35b-a3b/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf

./result/bin/gufo prompt --model "$MODEL" \
  --mtp-model "$MTP" --speculative mtp --draft-tokens 6 --prompt-lookup \
  -p "Say hello in one short sentence." -n 32 -t 0 --think off -v

./result/bin/gufo serve llm --model "$MODEL" --mtp-model "$MTP" \
  --served-model-name unsloth/Qwen4-35B-A3B \
  --sessions 1 --context 262144 --think on \
  --speculative mtp --draft-tokens 6 --mtp-policy survival \
  --mtp-draft-vocab latin --prompt-lookup
```

Windows, from the repository root:

```powershell
$MODEL = "$env:USERPROFILE\models\qwen4-35b-a3b\UD-Q4_K_M\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
$MTP = "$env:USERPROFILE\models\qwen4-35b-a3b\MTP\mtp-Qwen4-35B-A3B-Q8_0.gguf"

tasklist /fi "imagename eq gufo.exe"
build\release\gufo.exe serve --host 127.0.0.1 --port 8888 --sessions 1 llm `
  --model $MODEL --served-model-name unsloth/Qwen4-35B-A3B `
  --context 262144 --max-output-bytes 8388608 --think on `
  --temperature 1 --top-p 0.95 --top-k 20 --min-p 0 `
  --max-pending-per-client 4 `
  --speculative mtp --draft-tokens 6 --mtp-model $MTP `
  --mtp-policy survival --mtp-draft-vocab latin --prompt-lookup
```

`--sessions N` (1-8) is how many requests decode at once; a request that
arrives while all sessions are busy waits in the queue. Each session owns its
state, so keep N x context within the unified memory available. For example,
two concurrent chats at 131072 tokens each use the same state budget as one at
262144. Run one engine process at a time. A second copy fails during load
because the weights do not fit twice in unified memory. `serve` enables MTP
whenever `--mtp-model` is present; `prompt` and `bench` require the explicit
`--speculative mtp`.

DFlash2 uses `--speculative dflash2 --dflash-model <Q4_K_M or Q8_0 GGUF>`
instead of `--mtp-model`; under a single-drafter backend the two are exclusive,
but `--speculative timed` keeps both resident and routes solo greedy cycles
between them by measured cost (the TimedRouter; serve and bench). The loader
supports the Q4_K/Q6_K/Q8_0 DFlash2 recipes; BF16 is rejected. See
[DFlash2 review and benchmarks](DFLASH2.md).

The GGUF advertises a 1,048,576-token context. The verified launch used
262,144; longer contexts were not tested.

Looped recurrent depth is available with the
[`xupremix/Looped-Qwen4-35B-A3B`](https://huggingface.co/xupremix/Looped-Qwen4-35B-A3B)
adapter: add `--loop-adapter ckpt_final.safetensors --loop-passes 2`. It loops
trunk layers `12..27` and applies coda LoRAs to `28..35`; see
[LOOP-ADAPTER.md](../../LOOP-ADAPTER.md). The upstream model card reports weak
generation at T=2/T=4 (all reasoning tokens, no answer), so treat this as an
experimental path.

The zero-LoRA
[`0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B`](https://huggingface.co/0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B)
sidecar uses the same `--loop-adapter` flag (`gufo` dispatches on the JSON
`version`); all trunk weights stay stock and only a 66 MiB bridge overlay is
added. `--loop-passes 0` is its trained T=3, and `--loop-prompt-split` keeps
prefill on the stock single pass — prefill then measures stock-class while
decode runs the core three times (~2x slower than stock at depth). Measured
numbers, split semantics and verification: [LOOP4-HC.md](../../LOOP4-HC.md).

## Geometry

| Field | Value |
| --- | --- |
| Architecture | `qwen4exp` |
| Placed blocks | 41 (40 trunk + 1 MTP) |
| Trunk layers | 40 (30 GDN linear, 10 QSA full attention) |
| Hidden size | 2048 |
| Attention | 16 heads, 2 KV heads, head dim 256 |
| Hyper-connections | 4 streams, low rank 256 |
| Experts | 256 total, 8 active, FF 512, shared FF 512 |
| SSM | conv 4, state 128, 16 key / 32 value heads, inner 4096 |
| QSA indexer | 4 heads x 128, top-k 2048, ratio 4 |
| PLE | layer 1, n-gram 3, 8 heads per n-gram, head dim 128 |
| Vocabulary | 248,320, `tokenizer.ggml.pre = qwen4` |
| Rope | dim 64, sections `{11, 11, 10, 0}`, theta 1e7 |
| RMS epsilon | 1e-6 |

The tokenizer maps `qwen4` to Qwen35 splitting with `ignore_merges`: an exact
whole-word token wins before BPE. The MTP sidecar repeats the same profile and
passes `MtpMatches` against the trunk.

## Verification

Measured 2026-12-04 on Windows 11, AMD Strix Halo `gfx1151`, 128 GB unified
memory. These are single smoke runs, not retained benchmarks.

| Check | Result |
| --- | --- |
| Load | 13.41 s |
| Prompt, greedy | `Hello! It is nice to meet you.`; 9 tokens at 69.48 tok/s; MTP 5 cycles, 7 drafted, 4 accepted |
| `/v1/models` | id `unsloth/Qwen4-35B-A3B` |
| `/v1/chat/completions`, `temperature=0` | content `OK`; reasoning `The user wants me to reply with exactly "OK". No other text.`; finish `stop` |
| HTTP tokens | prompt 57, completion 18, 72.11 tok/s |
| HTTP timing | TTFT 243.37 ms; prefill 241.82 ms; decode 249.62 ms; 16 drafted, 8 accepted |
| UD-Q4_K_XL + Q5_K MTP, 2026-12-11 | `/v1/chat/completions` replied `wiring works`; TTFT 166.8 ms, decode 108.9 tok/s, 16 drafted, 14 accepted |
| Swift Q4_K_XL + Q5_K MTP, 2026-12-12 | Greedy `Hello! How can I help you today?`; 9 tokens at 89.67 tok/s; MTP 3 cycles, 10 drafted, 6 accepted |

The load path re-encodes the Q5_K token embedding and eight Q6_K routed-down
expert tensors to Q8_0, adding about 0.7 GiB and small rounding. UD-Q4_K_XL
additionally re-encodes its IQ4_NL token embedding to Q8_0 and the Q5_K MTP
dense/HC tensors to Q8_0 (the HC inject projection dequantizes to F32). Qwen3.8's
separate tensor names, profile and fast paths are unchanged; see
[quality notes](QUALITY.md).

## Known gaps

- **Chat template.** The Qwen4 renderer emits the synthetic
  `Reasoning effort is set to ...` system line, compact thinking history and
  the `<tool_call>` XML format from the model card, and stops on the Qwen4
  padding token as an extra EOS. Template output is unit-tested; live tool
  calling, `preserve_thinking` and multi-turn reasoning were not exercised.
  The template and its semantics are recorded in
  [the engine guide](../qwen4exp-engine.md#chat-template).
- **Fast paths.** The WMMA attention, fused attention/SSM/HC prefill GEMMs,
  one-launch HC decode mixer and Q5_K routed down now accept both profiles;
  see [experiments](EXPERIMENTS.md). IQ4_XS gate/up experts still use the
  generic routed path, and the NPU lanes are gated to the old geometry and stay
  on the GPU for Qwen4.
- **Context.** No long-context or 1M-token stress test.
- **Quality.** No independent logit comparison, perplexity or task suite.
- **Vision.** Text and images work with `mmproj-BF16.gguf` beside the model
  (auto-loaded); only one test image was checked.
- **Template/HTTP edge cases.** `continue_final_message` validation is
  unit-tested; tool calling, `preserve_thinking`, developer roles and
  multi-turn reasoning were not exercised against the live model.

See [quality](QUALITY.md), [benchmarks](BENCHMARKS.md) and
[experiments](EXPERIMENTS.md).
