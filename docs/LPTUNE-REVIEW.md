# LPTune token-efficiency adapter review (2026-12-25)

Review of `latentport/LPTune-Qwen4-35b-Efficient` (HF, Apache-2.0) and its
runtime `github.com/LatentPort/latentport` (`lptune-v1.4.0`; llama.cpp
integration pinned to upstream `80d05b1e6341d6b2c40833417e9b9ce9ea82d3b7` +
patch) — a token-efficiency adapter for Qwen4-35B-A3B. Question asked: what
can we learn and implement? Verdict: **the mechanism is portable and bounded
(~300 LoC + converter + probe); their runtime is not.** It is a feature, not a
perf port — it changes generations by design — so it needs its own gate and
does not join the bit-identity series.

## Mechanism

No weight changes. The model reads the prompt and samples the first output
token normally; just before the model processes that token, LPTune applies
**one learned edit to the live recurrent state of the 30 Gated DeltaNet
layers** (`schedule: once_before_consuming_first_generated_token`); generation
continues with the original weights and the adapter is never called again.
Attention KV and convolution history are untouched. Median edit cost 0.255 ms
(L40S, 423 calls).

Formula (`src/latentport/lptune/adapter.py::_edit`):

```
feature = S * rsqrt(mean(S^2, dim=-1) + eps)
S'      = S + (scale * strength) * (B[l] + G[l] * feature)
```

- Tensors (one `lptune.safetensors`, 63,406,368 B, F32): `B [30, 32, 128,
  128]`, `G [30, 32, 128, 1]`, axes `[layer, v_head_grouped, key, value]`;
  15,851,520 params.
- `layers` = exactly the 30 GDN indices `[0,1,2,4,5,6,8,9,10,...,38]`; the
  missing `[3,7,11,...,39]` are the 10 full-attention layers.
- Config pins: base `Qwen/Qwen4-35B-A3B` revision
  `c93e56b88723044caa5fb44d752795e41f7a0cc8`; adapter sha256
  `8614f0cfdfc876b8bc3d4d9bb8e64223b96bce10ad52cf31ecadc74b2280c6b8`;
  `scale 0.07`, `epsilon 1e-12`, `strength 1.0` default (0 bypasses). The
  RMSnorm runs over the **value** dim (the adapter's last axis).
- Hygiene (their design, worth copying): the prompt cache holds **clean**
  state; the edited decode state belongs to the current request — forks and
  retries never inherit an edit; EOS/cancel/first-token-limit ⇒ zero edits
  performed. Their reference forbids speculation outright ("requires greedy or
  sampled decoding without MTP").

## Their numbers

100 paired coding evaluations (28 GitHub issues × 4 reasoning efforts),
Qwen4-35B-A3B Q4_K_M in llama.cpp on L40S, strength 1.0: **64 vs 63 passes**,
output tokens **−37.0%** (779,020 vs 1,237,468), wall time **−42.1%**
(2h20m45s vs 4h02m53s), tool calls 422 vs 486. Token savings per effort: Off
−34.1% (pass 56.3 vs 50.0), Low −63.8% (64.3 both), High −39.0% (**one pass
lost**, 67.9→64.3), XHigh −30.7% (67.9 vs 64.3). Their caveats: "These
results describe this coding panel." and "Different prefill batch boundaries
can change rounding and generated text."

## Mapping to this fork

Qwen4-35B-A3B (`general.architecture = qwen4exp`) is served by the
`qwen38_flash_next` engine; the GDN path is the #758 chunked DeltaNet WMMA.
The shapes match our config gate exactly (`config.cpp:251-259`:
`ssm_conv_kernel 4`, `ssm_head_dim 128`, `ssm_num_k_heads 16`,
`ssm_num_v_heads 32`).

The one real porting hazard is **layout**: our per-head state is `S[j][i]`
with *j over value, i over key* (`reference.hpp:70`, update loop
`reference.cpp:321-343`), while the adapter is `[key][value]` with the norm
over value. Per head: `B_gufo[l,h,j,i] = B_adapter[l,h,i,j]`, and their
value-dim RMSnorm becomes a per-column (key) norm over value rows in our
layout. Do the transpose in an offline converter, not in the hot loop.

Apply point: `DecodeState`'s per-layer state vectors (`engine.cpp:195-209`,
`state_for()`), one-shot at the prefill→decode boundary (the timed-router tap
at `engine.cpp:1721-1731` is the natural reference point), once per request,
never written back into `--cache-disk` / session clean state. Speculation can
coexist (the edit touches target state only; the verifier stays consistent) —
draft acceptance may shift; measure, do not assume.

## Verdict and minimal plan

Implementable, bounded. If approved:

1. `fetch-lptune.ps1` (pattern: `fetch-qwen4-35b-dflash2.ps1`): download
   `lptune.safetensors` + `config.json`, verify sha256.
2. Offline converter: transpose B/G into our `[h][v][k]` layout → flat bin.
3. `--lptune-model <path>` + `--lptune-strength <f32, default 0>`; validate
   sha256 / schema / shapes / 32×128 head match at load; strength 0 ⇒
   bit-identity untouched.
4. One-shot edit at the decode boundary; per-request cache hygiene as above.
5. Probe: strength-0 bit-identity, then token-delta + quality gate.

**Not porting**: their runtime (`serve.py`, the pip/vLLM/Basalt integrations,
NVIDIA-only auto-setup — we need the mechanism, not their server), the 48-layer
DENSE variant (a different family member), sequence-archive compaction (the
hygiene lesson only), and their no-speculation restriction.

## Risks

- Transpose / norm-axis detail is a silent-bug farm: the strength-0
  bit-identity check and a paired quality gate are mandatory, not optional.
- Base-revision pin: our GGUF conversion should come from `c93e56b8…` or have
  its semantics verified against it.
- Their panel is L40S + llama.cpp + Q4_K_M and High effort lost one pass; our
  numbers will differ — gate on ours.
- The feature changes generations by design: opt-in, its own review, and it
  does not belong in the perf series where bit-identity is the gate.

## Value and eval proposal

−37% output tokens ≈ −37% less decode on token-bound agent work — orthogonal
to the drafter work (that raises tok/s; this lowers the tokens needed). On
Strix Halo, where decode is memory-bound, task time should shrink close to
proportionally. Eval mirroring their methodology: paired runs (strength 0 vs
1) over our eval-corpus prompts; report pass delta, token delta, and
acceptance shift under MTP/DFlash2; adopt only on token savings with no
quality loss beyond noise.

License: adapter Apache-2.0 → portable with attribution; the base model keeps
its own terms.