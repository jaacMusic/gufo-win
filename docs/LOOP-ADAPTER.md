# Looped recurrent-depth adapter

Overlay checkpoint on a frozen Qwen3.8-Flash-Next or Qwen4-35B-A3B trunk: the
core layers run `T` passes with a gated entry, per-step residual mixers and
rank-16 LoRA corrections, so the model gets extra effective depth without new
trunk weights. Known checkpoints:
[`alesha-pro/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next)
and [`xupremix/Looped-Qwen4-35B-A3B`](https://huggingface.co/xupremix/Looped-Qwen4-35B-A3B).

## Usage

```
gufo prompt  --model <trunk.gguf> --loop-adapter C:\dev\models\looped-qwen38-flash-next\ckpt_final.safetensors [--loop-passes N]
gufo serve llm --model <trunk.gguf> --loop-adapter <ckpt_final.safetensors> [--loop-passes N]
gufo bench    -m <trunk.gguf>      --loop-adapter <ckpt_final.safetensors> [--loop-passes N]
```

The FP32 safetensors plus its JSON sidecar come from the checkpoint repo; the
sidecar shares the checkpoint's base name, falling back to `ckpt_final.json`.
The Qwen3.8 adapter is 268 MB / 863 tensors; the Qwen4
xupremix adapter is 219 MB / 854 tensors, and
[`sliderforthewin/Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B)
ships a 105 MB / 730-tensor v3 adapter with the same core but only the four
QSA-boundary mixers. The core range and coda placement come from the sidecar
(`core_start`, `core_end`, `coda_lora_layers`), so the same loader serves both
models: Qwen3.8 uses core `16..31` with coda at `32..39`, Qwen4 uses core
`12..27` with coda at `28..35`. The merged
[`sliderforthewin/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-Flash-Next)
adapter uses the same 863-tensor layout and also loads; its sidecar just omits
`arch` and `fp32_lora_eval`, which fall back to the v3 defaults.
`--loop-passes 0` (default) uses the checkpoint's trained
`num_passes` (T=3 on the slider Qwen4 adapter, whose scorecard peaks there;
T=2 is near-stock on it). Pass counts outside `1..8` or any shape/version mismatch abort
`Model::Load`; a count above the trained slots reuses the last gate row
(`max_trained_passes` when set, else `t_max`), as Strata does.

## Semantics

- Trunk layer ids come from the sidecar: prelude `0..core_start-1` stock, core
  `core_start..core_end-1` looped, coda LoRAs on
  `core_end..core_end+coda_lora_layers-1`. `core_end` must equal
  `core_start + 16` and the trunk must have at least that many coda layers.
  Pass 0 always runs stock weights; `--loop-passes 1` (or omitting
  `--loop-adapter`) reproduces the unlooped forward exactly.
- Per pass `p >= 1`: the entry re-injects the state of the last pass into the
  anchor, `res = anchor + gs * (s_hat - anchor) + gm * delta(m_prev)`, where
  `s_hat = GroupedNorm(m_prev) * scale` and `scale` is the anchor's per-stream
  RMS (`s_hat_mode: mul_ref_rms`) or that RMS divided by the normed state's
  per-stream RMS (`s_hat_mode: rms_match`). The delta GEMM reads the plain
  normed state, without any rescale. With `delta_rms_match: true` the delta is
  per-stream RMS-matched to the anchor and the `gm` gate is folded through
  `tanh`; before each core layer a rank-16 mixer applies
  `res = res * (1 + dk) + g * delta(m_prev)`, with the same optional per-stream
  RMS-match to `res` and `tanh` on `g`/`dk`. Mixers exist only on the steps
  listed in `mixer_layers` (defaults to every core step).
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

Out of scope by design: the checkpoint's LoopCD branch. Its `loop_cd_omega`
is accepted but not applied, matching the reference trainer's default forward
(`apply_loop_cd=False`). Qwen3.8 ships `0.0`; Qwen4 ships `0.15`. The
`dflash_bridges.*` tensors are draft-only and skipped.

## Memory

The overlay itself is 268 MB FP32 for Qwen3.8 and 219 MB for Qwen4. The
runtime cost beyond the stock model has two parts:

- Per extra pass, the QSA layers inside the core keep their own K/V cache
  (Qwen3.8: `19, 23, 27, 31`; Qwen4: `15, 19, 23, 27`); each layer costs
  `2 * context * 512 * 2` bytes. The same pass also owns 12 GDN recurrences
  and an indexer ring. Required by the checkpoint: the vLLM reference allocates
  a separate `Attention`/`QSAIndexer` per extra pass, so these caches cannot be
  shared with pass 0.
  At `--context` 32768 / 131072 / 262144 this is about 0.36 / 1.13 / 2.16 GiB
  per extra pass and scale linearly with `--loop-passes`.
- Prefill snapshots (`anchor`, `m_prev`, LoRA staging) scale with the
  `--prefill-batch` chunk, not with the prompt length: about 1.0 GiB at 8192
  rows, 2.0 GiB at the 16384-row default, plus the overlay. The entry
  and mixer work buffers alias existing scratch and add no separate arrays.

So T=2 at the native 262144 context and default 16384-row prefill adds about
4.4 GiB; T=4 adds about 8.8 GiB. To fit a smaller budget, lower `--context`
first (linear in per-pass state), then `--prefill-batch` to 8192 or 4096
(smaller snapshots, a few percent slower prefill), and keep the checkpoint's
default pass count.

Review notes and the defect history are in
[LOOP-ADAPTER-REVIEW.md](LOOP-ADAPTER-REVIEW.md).

## Files

- `src/models/qwen38_flash_next/loop_adapter.{hpp,cpp}` — checkpoint loader
  (validates version 3 / sidecar core range / rank 16 / alpha 32 / mode
  `gated_workspace`, folds per-pass gates, builds the slot map).
- `src/models/qwen38_flash_next/reference.cpp` — F32 reference loop math
  (`LoopEntry`, `LoopMixer`, looped `run_layer`).
- `src/models/qwen38_flash_next/kernels/rocm/executor.cpp` — GPU loop driver
  (`ForwardBody` loop mode) and per-stage hooks; loop kernels live in
  `kernels.hip.cpp` (`LoopEntryNorm`, `LoopEntryOut`, `LoopMixerOut`,
  `LoopRankGate`, `LoopAddInto`, `LoopCopyRows`).
- `tests/models/qwen38_flash_next/loop_adapter_test.cpp` — CPU loader test.
