# Loop adapter review: Looped Qwen3.8-Flash-Next

Review of the looped recurrent-depth adapter in `qwen38_flash_next`, checked
against the checkpoint and the upstream reference implementations.

- Checkpoint: `alesha-pro/Looped-Qwen3.8-Flash-Next`
  (`ckpt_final.safetensors` + `ckpt_final.json`).
- Adapter SHA-256: `021b46c882468bd623b81a887ebd3ed2dcbc4c3a00a53e1ebb3b7c1d21230602`.
- Runtime default: `--loop-passes 2` (T=2: pass 0 plus one extra pass, 64
  effective layers); `--loop-passes 0` selects it.
- Upstream references: Strata `feat/looped-qwen4exp`
  (`engine/src/kernels/cuda/loop_adapter.cu`,
  `engine/include/strata/kernels/loop_adapter.hpp`) and
  `vllm_looped_qwen38/modeling_looped_qwen4_exp.py`.

Layout note: this review covers the Qwen3.8 checkpoint (core `16..32`, coda
`32..39`). The loader now takes `core_start`/`core_end` from the sidecar and
places coda LoRAs at `core_end`; the Qwen4-35B-A3B checkpoint uses core
`12..28` and coda `28..35`. Prefix snapshots record `core_start` and the magic
is now `QFNSNAP6`.

## Verdict

The loader validation, fold math, layer placement and T=2 configuration match
the checkpoint and both upstream references. Four defects were found; all are
fixed:

| # | Defect | Fix commit |
|---|--------|-----------|
| F1 | One KV cache / indexer / GDN recurrence shared by every pass | `1e982e90` |
| F2 | `--loop-adapter` load sat inside `#ifdef GUFO_NPU`, breaking non-NPU builds | `1e982e90` |
| F3 | Prefix-cache snapshots omitted per-pass state | `989da556` |
| F4 | MTP rollback rewound only pass 0, so extra passes drifted | `980f2103` |

## Checkpoint and configuration

`ckpt_final.json` values and the gufo loader requirement:

| Field | Checkpoint | Gufo requires | Result |
|-------|-----------|---------------|--------|
| `version` | 3 | 3 | ok |
| `arch` | `qwen4_exp` | `qwen4_exp` | ok |
| `core_start` / `core_end` | 16 / 32 | sidecar; `core_end = core_start + 16` | ok |
| `num_passes` | 4 | `1..max_passes` | ok |
| `max_passes` | 8 | cap | ok |
| `mode` | `gated_workspace` | same | ok |
| `mixer_rank` / `entry_rank` | 128 / 128 | 128 / 128 | ok |
| `lora_rank` / `lora_alpha` | 16 / 32.0 | 16 / 32.0 | ok |
| `router_lora_rank` | 16 | 16 | ok |
| `coda_lora_rank` / `coda_lora_layers` | 16 / 8 | 16 / 8 | ok |
| `per_pass_conditioning` | true | true | ok |
| `fp32_lora_eval` | false | false | ok |
| `loop_cd_omega` | 0.0 | 0.0 | ok |
| `dflash_tap_layers` | `[5,15,25,35,45]` | unused | ok |
| `t_max` | null | ignored | see limits |

`--loop-passes 2` means pass 0 (stock) plus one extra pass. That is the HF
README's T=2 and matches `VLLM_LOOPED_NUM_PASSES=2`. `--loop-passes 1` is
stock; `0` uses the checkpoint's `num_passes` (4).

## Math verified against upstream

Both Strata and vLLM agree with gufo on every term:

- `p_idx = p - 1`, `rem_idx = T - 1 - p`.
- Entry gate: `gs = tanh(g_state_base + g_state_pass[p_idx] + g_state_rem[rem_idx])`;
  `gm` is the same sum without `tanh`.
- Entry combine:
  `res = anchor + gs * (GroupedNorm(m_prev) * rms(anchor) - anchor) + gm * delta`.
- Mixer gate: `g = gamma + gamma_pass[p_idx] + gamma_rem[rem_idx]`;
  `dk` from `delta_kappa` with the same fold.
- Mixer combine: `res = res * (1 + dk) + g * delta`.
- LoRA gate: `gate[r] = 1 + pass_delta[p_idx][r] + rem_delta[rem_idx][r]`;
  scale is `lora_alpha / rank = 2.0`. Coda uses `gate = 1` but keeps the scale.
- Pass order: prelude 0..15, anchor, core pass 0, then for each extra pass
  entry -> 16 mixers/layers -> save `m_prev`; coda 32..39 once.
- PLE is injected only on pass 0.
- LoopCD is accepted but not applied (Qwen3.8 ships `omega = 0`, where it is the
  identity; Qwen4 ships `0.15`, but the trainer's default forward leaves it off).
- `dflash_bridges` are draft-only and correctly skipped; MTP drafts from the
  final post-loop residual, matching `loop_tap_pass`.

## Findings

### F1: per-pass state was shared (fixed in `1e982e90`)

`Session` kept one `LinearState` and one `AttentionState` per layer, so every
pass wrote the same KV rows, indexer ring and GDN recurrence. The reference
gives each pass `p >= 1` its own QSA K/V, QSAIndexer cache and GDN state.

Symptoms at T=2: pass 1 attended over pass 0's keys, pass 0 later read pass 1's
overwritten history, and the GDN recurrence advanced twice per token. This
produced the degenerate repetition seen in OpenCode.

Fix: `Session::loop_linear_` / `loop_attention_` hold passes 1..T-1 for core
layers `[16,32)`. `run_layer` selects the pass state, `Session::Reset` zeroes
the extra recurrences, each pass pools its own block keys, and `SessionBytes`
counts the extra memory.

### F2: non-NPU build break (fixed in `1e982e90`)

The `LoopAdapter::Load` block sat inside `#ifdef GUFO_NPU`, but `loop` was used
unconditionally by `DeviceModel::Upload`. Builds with `GUFO_ENABLE_NPU=OFF`
(the default, and all Linux builds) failed with
`error: use of undeclared identifier 'loop'`. The block now sits after
`#endif`; verified by compiling `engine.cpp` with `-DGUFO_NPU` removed.

### F3: prefix cache omitted per-pass state (fixed in `989da556`)

`WalkSnapshot` serialized only `session.linear_` and `session.attention_`.
Restoring a cached prefix into a fresh session left passes 1..T-1 with zero
KV and zero recurrence, so a cache hit corrupted the continuation.

Fix: `SnapshotHeader` carries `loop_passes`; `WalkSnapshot` emits per-pass
conv/recurrent state, K/V, indexer rows and pooled blocks. The magic moved to
`QFNSNAP5`, invalidating old entries once.

### F4: MTP rollback rewound only pass 0 (fixed in `980f2103`)

`Rollback(keep)` restored only `session.linear_`. After a rejected draft,
passes 1..T-1 stayed ahead by the rejected rows, so the error compounded every
speculative step. This is why MTP was temporarily disabled with the adapter.

Fix: `EnsureRollback` allocates rows for the 12 extra core GDN layers, every
pass writes its own snapshots, and `Rollback` / `TrimRollback` / `SessionBytes`
handle the extra states. The serve gate that disabled MTP was removed and
`docs/LOOP-ADAPTER.md` updated. The adapter no longer disables MTP.

## Verified correct

- LoRA placement: QSA offsets `q=0`, `k=2*AttentionQDim`,
  `v=2*AttentionQDim+AttentionKvDim`; GDN qkv/z offsets; MoE router and shared
  expert dims.
- `ssm_alpha_beta` is `[alpha, beta]` in gufo's permuted GGUF; the `in_a`/`in_b`
  LoRA offsets follow the same order.
- Coda LoRAs are static: empty `gates` yields gate 1.0, scale 2.0.
- `t_max` is null in the checkpoint. For T=2 only slot 0 is used, so gufo's
  ignoring it is harmless.

## Known limits

- `ForwardBatch` / `ForwardBatchImpl` still runs stock layers and does not
  execute the loop core; it now rejects a looped model instead of silently
  running unlooped. Single-session `Forward` (decode, prefill, MTP verify)
  does. Concurrent looped sessions fail with "batched decode does not support
  the loop adapter".
- No GPU snapshot round-trip or rollback test exists for the loop. Prefill
  quality is covered by `qwen38_flash_next_gpu_probe --reference
  --loop-adapter <ckpt_final.safetensors> [--loop-passes N]`, which compares
  device logits against the F32 reference.
- `t_max` is ignored. For T >= 4, Strata clamps `p_idx`/`rem_idx` to
  `[0, min(n_slots-1, t_max-2)]`; gufo does not, so the loader rejects a pass
  count above a declared numeric `t_max`. The checkpoint's `t_max` is null, so
  the clamp never applies; T=2 and T=3 are unaffected.
- DFlash2 is not supported for `qwen4exp`: gufo's Flash-Next serve accepts only
  MTP, there is no DFlash2 draft artifact for this checkpoint, and DFlash2 is
  still speculative decoding, so it needs the same per-pass rollback.

## Files

- `src/models/qwen38_flash_next/loop_adapter.{hpp,cpp}`: loader and fold.
- `src/models/qwen38_flash_next/kernels/rocm/executor.cpp`: loop driver,
  per-pass state, snapshots and rollback.
- `src/models/qwen38_flash_next/kernels/rocm/executor.hpp`: `Session` state.
- `src/models/qwen38_flash_next/kernels/rocm/kernels.hip.cpp`: loop kernels.
- `src/cli/serve/serve.cpp`: speculative configuration.
- `docs/LOOP-ADAPTER.md`: user-facing behavior.

## Reproduction

```sh
cmake --build build/release --target gufo --parallel 4
cmake --build build/gpu-test --target qwen38_flash_next_loop_adapter_test --parallel 4
build/gpu-test/tests/models/qwen38_flash_next/qwen38_flash_next_loop_adapter_test.exe
cmake --build build/gpu-test --target qwen38_flash_next_gpu_probe --parallel 4
build/gpu-test/tests/models/qwen38_flash_next/qwen38_flash_next_gpu_probe.exe \
  --model <trunk.gguf> --prompt "The capital of France is" --reference \
  --loop-adapter <ckpt_final.safetensors> --loop-passes 2
```

On UD-Q4_K_XL with the 5-token prompt, T=1/2/4 all agree with the F32
reference on the argmax at every position, KL 0.009..0.064 and max|d| <= 1.51
logits (the T=1 stock run is the quantization noise floor). T=2 logits differ
from T=1 (mean 0.24, max 2.9), so the loop path is live.

## Token length

The checkpoint README reports -34% total tokens on paired 64k-budget evals
(LiveCodeBench v6, GPQA, AIME) with the official thinking sampling. Single
requests at `--sessions 1`, greedy or thinking, do not reproduce that regime:

| request | stock | T=2 |
| --- | --- | --- |
| greedy, reasoning off, 6-turn code session, cap 2048 | 697 stop | 653 stop (-6.3%) |
| greedy, reasoning off, short prompts, cap 1024 | 358 / 779 stop | 348 / 696 stop (-2.8% / -10.7%) |
| greedy, reasoning off, story + photosynthesis, cap 1024 | 1024 / 1024 cap | 854 / 722 stop |
| temp 1.0, top_p 0.95, top_k 20, seed 42, train-speed prompt | 249 (112 reasoning) | 395 (110) |
| same, longest-substring prompt | 448 (120) | 636 (113) |
| same, 6-turn code session, cap 4096 | 4096 all reasoning | 4096 all reasoning |

Greedy decode stops earlier with the loop; thinking short prompts run longer.
Confirming the README number needs its benchmark harness and token budget.
