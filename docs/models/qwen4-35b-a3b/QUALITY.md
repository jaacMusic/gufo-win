# Qwen4-35B-A3B quality

Status: **unqualified**. This page records what was actually checked, not a
capability score. Measurements are from 2026-12-04 on Windows/gfx1151, plus
re-landed-batch operator checks from 2026-12-18.

## Checks performed

| Check | Scope | Result |
| --- | --- | --- |
| `qwen38_flash_next_config_test` | Qwen3.8 profile and Qwen4 metadata profile | pass |
| `qwen_tokenizer_test` | Qwen35 and Qwen4 pre-tokenizer, `ignore_merges` | pass |
| `qwen38_flash_next_moe_ids_ops` | router-fused expert selection (re-landed batch) | pass, 2026-12-18 |
| `qwen38_flash_next_routed_wmma_ops` | native Q6_K routed-expert vectors | pass, 2026-12-18 |
| `qwen38_flash_next_select_ops` | strict FP32 exact-reduction score selection | pass, 2026-12-18 |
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
- End-to-end golden parity between the native Q6_K routed experts and the
  previous Q8_0 re-encode path; the batch's operator tests pass and the
  numerics legitimately differ.

## Numerical notes

One load-time conversion remains because the production HIP paths do not read
the source format:

- Q5_K `token_embd.weight` becomes Q8_0 (the embedding path's `SmallType`
  supports BF16/F16/Q8_0/F32).

The Q5_K re-encode adds rounding and about 0.2 GiB of device memory. It is
deterministic but not bit-identical to a native Q5_K kernel. The Q6_K -> Q8_0
routed-expert re-encode recorded on 2026-12-04 was removed when the Dec-16/17
batch was re-landed: the routed kernels now decode Q6_K natively, so expert
outputs legitimately differ from the old re-encode path. Fused tensor views
(`Rows`) do not copy or requantize data, so the HC, QKV/gate and beta/alpha
splits are exact sub-ranges.

No reference kernel check was added for the new Qwen4 geometry. The existing
operator suites still cover the generic paths, but they were not rerun against
Qwen4 tensors in this session.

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

## Release-binary gates (2026-12-27)

The `build/release` binary rebuilt at `96c9ce4a2` (the previous binary
predated the 12-24/25 MTP cluster and the 12-26 #2602 port) was
re-qualified before any measurement run:

| Check | Scope | Result |
| --- | --- | --- |
| MTP losslessness spot-check | AR vs MTP `gufo prompt`, greedy, 3 gate prompts (chat-short, math, list) | 3/3 byte-identical |
| `dflash2_check.py` | 9 greedy prompts (chat-short, code, math, list, technical, translate, code-complete, long-ctx, reasoning), AR vs DFlash2 Q4_K_M on the rebuilt binary | 9/9 matched; 3/3 sampled runs coherent |
| `dflash2_check.py --mtp-model` (timed) | 9 greedy prompts, AR vs `--speculative timed` (resident MTP + DFlash2, TimedRouter) on the prompt-CLI-timed rebuild | 9/9 byte-identical |

The DFlash2 drafter weights moved to
`%USERPROFILE%\models\qwen4-35b-a3b\DFLASH\`; the gate scripts were updated
to the new path. The timed row exercises the new prompt-CLI `--speculative
timed` path; the router only chooses which lossless drafter proposes and the
target verifies each draft, so greedy output is identical to AR by
construction — the gate confirms it empirically and covers the integration
serve and bench had not text-diffed. These are equivalence gates, not
independent quality evidence — the "Not checked" list above still stands.

## Next qualification

1. Recognize the Qwen4 chat template and test reasoning effort, thinking-off,
   tool calls and tool results.
2. Add reference logits for a short Qwen4 prompt and compare the generic and
   specialized paths where they overlap.
3. Re-run Qwen3.8 load and a short generation with the current binary.
4. Exercise 8K, 32K and 262K contexts before claiming the advertised long
   context.
5. Only then record retained benchmark and quality tables.
