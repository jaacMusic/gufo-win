# Qwen4-35B-A3B quality

Status: **unqualified**. This page records what was actually checked, not a
capability score. Measurements are from 2026-12-04 on Windows/gfx1151.

## Checks performed

| Check | Scope | Result |
| --- | --- | --- |
| `qwen38_flash_next_config_test` | Qwen3.8 profile and Qwen4 metadata profile | pass |
| `qwen_tokenizer_test` | Qwen35 and Qwen4 pre-tokenizer, `ignore_merges` | pass |
| Load | two-shard Q4_K_M + Q8_0 MTP sidecar | pass, 13.41 s |
| Greedy prompt | `Say hello in one short sentence.` | `Hello! It is nice to meet you.` |
| OpenAI chat | `temperature=0`, `max_tokens=32`, `Reply with exactly: OK` | content `OK`, finish `stop` |
| MTP draft | short prompt / short chat | 7 drafted, 4 accepted / 16 drafted, 8 accepted |
| Model list | `/v1/models` | `unsloth/Qwen4-35B-A3B` |

The model returned coherent text and the chat endpoint produced separate
reasoning and content fields. That is a smoke result, not evidence of broad
quality.

## Not checked

- Independent logits, perplexity, KL divergence or task accuracy.
- Comparison with llama.cpp or the original unquantized model.
- Long prompts, high context, rollback or session reuse.
- Tool calling, developer messages, `preserve_thinking`, or reasoning-effort
  variants. The renderer currently uses the legacy ChatML profile, so those
  Qwen4 semantics are absent from the prompt.
- Vision; this artifact has no projector and only text was tested.
- Multi-session or concurrent HTTP behavior.
- MTP acceptance stability across prompts, temperatures or seeds.

## Numerical notes

One load-time conversion remains because the production HIP paths do not read
the source format:

- Q5_K `token_embd.weight` becomes Q8_0 (the embedding path's `SmallType`
  supports BF16/F16/Q8_0/F32). It adds rounding and about 0.2 GiB of device
  memory, deterministic per load.

The eight Q6_K `ffn_down_exps.weight` tensors upload as stored: the routed
WMMA, MMQ and vector kernels decode Q6_K natively (2026-12-16), so those
layers keep the exact model weights instead of a lossy Q8_0 copy, and the
re-encode's ~0.5 GiB and rounding are gone. Fused tensor views (`Rows`) do not
copy or requantize data, so the HC, QKV/gate and beta/alpha splits are exact
sub-ranges.

The routed ops test covers the native path: the vector tier is pinned to F64
dots over q8_1-quantized activations (NMSE < 1e-7), and the 64-row and 48-row
WMMA tiles are bit-identical at the model shape (2048x512).

## Qwen3.8-Flash-Next compatibility

The Qwen4 work is additive:

- The `qwen38_flash_next` profile values are unchanged.
- The binder still selects the old separate names when fused tensors are
  absent; Qwen3.8 artifacts have no `*_down_inject`, `attn_qkv_gate` or
  `ssm_beta_alpha` tensors.
- The old dense, expert and HC format paths are unchanged. Q5_K was added as an
  accepted format; it does not replace Q8_0, Q6_K, BF16, F16 or F32.
- Qwen3.8's Q6_K embedding/output re-encode path and its exact-geometry WMMA,
  HC/SSM and NPU gates still match the old profile.
- `qwen35` tokenization is unchanged; only `qwen4` enables `ignore_merges`.

A full Qwen3.8 model was not loaded in this session (only its metadata shard is
cached locally), so runtime compatibility was not re-qualified. The old profile
is covered by `qwen38_flash_next_config_test`, and no old-profile value or
fallback was removed.

## Next qualification

1. Recognize the Qwen4 chat template and test reasoning effort, thinking-off,
   tool calls and tool results.
2. Add reference logits for a short Qwen4 prompt and compare the generic and
   specialized paths where they overlap.
3. Re-run Qwen3.8 load and a short generation with the current binary.
4. Exercise 8K, 32K and 262K contexts before claiming the advertised long
   context.
5. Only then record retained benchmark and quality tables.

## RouterFused qualification

`qwen38_flash_next_moe_ids_ops_test` compares `RouterFused` bit-for-bit against
`SmallGemm`+`RouterTopK` across F32/F16/BF16, 1–8 rows, aligned and misaligned
inputs, output guards and replay; uncovered types/shapes return false and
launch nothing. The full-model benchmark used greedy `temperature 0`; no
logits or golden tolerance changed.

## 2026-12-17: UD-Q4_K_XL trunk + MTP Q5_K sidecar

The documented serving configuration on this host now loads and runs. Details
and the rejected alternatives are in [EXPERIMENTS.md](EXPERIMENTS.md); what
was checked, on `build/release/gufo.exe` (HEAD `c6a84df73` + the load/MTP fix),
UD-Q4_K_XL two-shard trunk + `mtp-Qwen4-35B-A3B-Q5_K.gguf`, greedy `-t 0`:

| Check | Scope | Result |
| --- | --- | --- |
| Load | XL trunk + Q5_K MTP sidecar | pass, ~10 s trunk / ~19–24 s with sidecar |
| MTP prefill | `-p 64` and `-p 2048 -n 16` (previously failed: non-finite router logits) | pass; pp2048 2998 t/s, tg16 81.3 t/s |
| AR smoke | `-p 2048 -n 16 --speculative off` | pass; pp2048 3116 t/s, inside the pre-fix 3083–3112 range |
| Repo gate | `--validate-prefill 512/2048/4096 -n 0` | pass at every depth; bit-identical to the 2026-12-16b table (0.538586 / 0.671107 / 0.941133 rmse) |
| Greedy AR vs MTP | same prompt/seed, 48 tokens | byte-identical output |
| Flash-Next inertness | v31 UD-Q4_K_XL tensor scan | non-expert tensors all Q8_0/F32; the fix's `DenseCopy` never fires (only Q5_K triggers it) |

Not checked: sampled decoding, multi-turn continuation, snapshot restore,
contexts past 4096 in the prompt CLI, and the Q8_0 sidecar (not on disk).
The depth-divergence lead (rmse rising with depth vs upstream shrinking) is
pre-existing and unchanged by this fix — see the quality caveat in
[EXPERIMENTS.md](EXPERIMENTS.md).
