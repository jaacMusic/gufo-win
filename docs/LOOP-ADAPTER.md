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
come from the checkpoint repo. `--loop-passes 0` (default) runs 2 passes, the
checkpoint's verified T=2 (`VLLM_LOOPED_NUM_PASSES=2`); `--loop-passes 4`
reproduces the checkpoint's trained `num_passes`. Pass counts above the
checkpoint's cap or any shape/version mismatch abort `Model::Load` with an
error.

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
