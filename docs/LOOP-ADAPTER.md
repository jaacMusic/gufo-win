# Looped recurrent-depth adapter

Overlay checkpoint
[`alesha-pro/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next)
on a frozen Qwen3.8-Flash-Next trunk: the core layers run `T` passes with a
gated entry, per-step residual mixers and rank-16 LoRA corrections, so the
model gets extra effective depth without new trunk weights.

## Usage

```
gufo prompt  --model <trunk.gguf> --loop-adapter C:\dev\models\looped-qwen38-flash-next\ckpt_final.safetensors [--loop-passes N]
gufo serve llm --model <trunk.gguf> --loop-adapter <ckpt_final.safetensors> [--loop-passes N]
gufo bench    -m <trunk.gguf>      --loop-adapter <ckpt_final.safetensors> [--loop-passes N]
```

`ckpt_final.safetensors` (268 MB, FP32) plus its `ckpt_final.json` sidecar
come from the checkpoint repo. The merged
[`sliderforthewin/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-Flash-Next)
adapter uses the same 863-tensor layout and also loads; its sidecar just omits
`arch` and `fp32_lora_eval`, which fall back to the v3 defaults.
`--loop-passes 0` (default) runs 2 passes, the
verified T=2 (`VLLM_LOOPED_NUM_PASSES=2`); `--loop-passes 4` reproduces the
original alesha v3 checkpoint's trained `num_passes` (the merged adapter is
trained at T=2). Pass counts above the checkpoint's cap or any shape/version
mismatch abort `Model::Load` with an error.

## Semantics

- Trunk layer ids: prelude `0..15` stock, core `16..31` looped, coda LoRAs on
  `32..39`. Pass 0 always runs stock weights; `--loop-passes 1` (or omitting
  `--loop-adapter`) reproduces the unlooped forward exactly.
- Per pass `p >= 1`: the entry re-injects the state of the last pass into the
  anchor, `res = anchor + gs * (GroupedNorm(m_prev) rescaled to the anchor's
  per-stream RMS - anchor) + gm * delta(m_prev)`; before each core layer a
  rank-16 mixer applies `res = res * (1 + dk) + g * delta(m_prev)`.
- LoRA corrections: every core/coda projection gets `out += (x @ A) *
  (gate * alpha/rank) @ B` with `rank = 16`, `alpha = 32`. Each pass `p >= 1`
  owns its own QSA K/V cache, indexer rows/blocks and Gated-DeltaNet
  recurrence, matching the checkpoint's per-pass slots; pass 0 and the coda
  share the stock state.
- Loop mode forces the F32 GEMM routes on looped layers (fused F16/Q8
  projection and output epilogues are bypassed) and skips PLE injection for
  passes after the first. Prefix-cache snapshots and speculative rollback rows
  include the per-pass state, so MTP works with the adapter. The draft path is
  unchanged and reads the final post-loop residual.

Out of scope by design: the checkpoint's LoopCD branch (shipped `omega = 0`,
identity) and the `dflash_bridges` tensors (not consumed).

## Memory

The overlay itself is 268 MB FP32. The runtime cost beyond the stock model has
two parts:

- Per extra pass, QSA layers `19, 23, 27, 31` keep their own K/V cache; each
  layer costs `2 * context * 512 * 2` bytes. The same pass also owns 12 GDN
  recurrences and an indexer ring. Required by the checkpoint: the vLLM
  reference allocates a separate `Attention`/`QSAIndexer` per extra pass, so
  these caches cannot be shared with pass 0.
  At `--context` 32768 / 131072 / 262144 this is about 0.36 / 1.13 / 2.16 GiB
  per extra pass (T=2, the default), and three times that at `--loop-passes 4`.
- Prefill snapshots (`anchor`, `m_prev`, LoRA staging) scale with the
  `--prefill-batch` chunk, not with the prompt length: about 1.0 GiB at 8192
  rows, 2.0 GiB at the 16384-row default, plus the 268 MB overlay. The entry
  and mixer work buffers alias existing scratch and add no separate arrays.

So T=2 at the native 262144 context and default 16384-row prefill adds about
4.4 GiB; T=4 adds about 8.8 GiB. To fit a smaller budget, lower `--context`
first (linear in per-pass state), then `--prefill-batch` to 8192 or 4096
(smaller snapshots, a few percent slower prefill), and keep the default
two passes.

Review notes and the defect history are in
[LOOP-ADAPTER-REVIEW.md](LOOP-ADAPTER-REVIEW.md).

## Files

- `src/models/qwen38_flash_next/loop_adapter.{hpp,cpp}` — checkpoint loader
  (validates version 3 / core 16..32 / rank 16 / alpha 32 / mode
  `gated_workspace`, folds per-pass gates, builds the slot map).
- `src/models/qwen38_flash_next/reference.cpp` — F32 reference loop math
  (`LoopEntry`, `LoopMixer`, looped `run_layer`).
- `src/models/qwen38_flash_next/kernels/rocm/executor.cpp` — GPU loop driver
  (`ForwardBody` loop mode) and per-stage hooks; loop kernels live in
  `kernels.hip.cpp` (`LoopEntryNorm`, `LoopEntryOut`, `LoopMixerOut`,
  `LoopRankGate`, `LoopAddInto`, `LoopCopyRows`).
- `tests/models/qwen38_flash_next/loop_adapter_test.cpp` — CPU loader test.
