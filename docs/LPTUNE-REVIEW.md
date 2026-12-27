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

## Implementation (2026-12-25/26)

Landed as `dfa4bd569` (loader, converter, host edit + unit test),
`aec4d58e5` (`--lptune-model` / `--lptune-strength` flags and the one-shot
edit), `674c12c9a` (`fetch-lptune.ps1` + `lptune_probe.py`). Unpushed as of
2026-12-26. `--lptune-strength` defaults to 0, and a strength-0 run is
byte-identical to flag-off.

Paired bench + restart tooling lives in
[tools/models/qwen4_35b_a3b/README.md](../tools/models/qwen4_35b_a3b/README.md)
(`lptune_ab.py` greedy A/B against a running server, `restart_lptune.py`
restart at a chosen strength). Local A/B on 2026-12-26/27 (greedy, spec=off,
xhigh): LPTune strength 1 vs 0 is token-neutral (15,179 vs 15,399 completion
tokens) and quality-preserving (3/3 deterministic checks pass on both arms),
consistent with the benefit concentrating in long agentic runs.

The apply point moved from the review sketch. The timed-router tap sits
inside `Session::PrepareDecode`, which only the speculative path reaches
(via `Session::DecodeStep`); plain serve decode advances through
`Session::Evaluate` and never calls it — an unconditional probe fprintf at
the top of `PrepareDecode` produced zero lines across all probe arms. The
edit now applies at the **end of `Session::Sync`**, after the successful
prefill `Feed` and before the first decode token is processed: the real
prefill→decode boundary. The once-per-conversation guard `lptune_applied_`
is re-armed by `Session::Reset()`, so continuations keep the edited state
and a divergent restart re-edits fresh state ("same live cache across
turns, clean cache per conversation").

Validation on Qwen4-35B-A3B UD-Q4_K_XL (greedy, temp 0): strength-0
reproduces the flag-off completions byte for byte; strength-1 diverges on
both prompts (first difference at char 24 and char 52; 158 vs 153 tokens on
the stop prompt) with throughput unchanged (~62 tok/s — the host round-trip
is ~120 MB per request on unified memory). The unit test checks the
conversion bit-exact against the adapter layout and the edit against the
reference formula to within 1 ulp (max_diff 1.19e-07).

v1 constraints as planned: strength > 0 refuses speculative/timed routing,
the loop adapter and `--cache-disk`; `Executor::ApplyLptune` is a host
round-trip (D2H → `ApplyLptuneEdit` → H2D) with a shortcut comment in the
code; and because the RMS norm reads state before any chain flush, a pending
GDN chain ring would compute the norm on slightly stale values (the
additive part commutes) — accepted for v1, fixed 2026-12-26 (see below).
The eval-corpus gate above remains the precondition for anything beyond
opt-in use.

## Re-validation and fixes (2026-12-26)

Re-reviewed against the reference formula and runtime, and the adapter
artifact (SHA256 matches HF SHA256SUMS — no re-upload). Decisions: keep the
host round-trip edit (one-shot per conversation, throughput unchanged, so
an on-device kernel is not justified yet — the code's shortcut comment
stands) and keep refusing speculation under LPTune (matches the reference
runtime; enabling it needs measurement, not assumption). Three gaps fixed:

1. `Executor::ApplyLptune` now calls `MaterializeGdn` before the D2H
   round-trip, so the RMS norm always reads fully materialized state — this
   closes the one-token-prompt-delta stale-norm edge case above. No-op when
   the ring is empty, which is the normal case.
2. The launcher no longer emits `--cache-disk` or the MTP/DFlash2 spec
   block alongside `--lptune-strength > 0`; the standard entry point
   previously produced a plan gufo refuses to load. It prints a note
   instead, and the engine error message names MTP/DFlash2 explicitly.
3. Re-validation after the fixes: probe PASS — strength-0 byte-identical
   to flag-off; strength-1 differs on both prompts (first difference at
   char 24 and char 52); ~60-62 tok/s in all three arms. Unit test PASS
   (max_diff 1.19e-07), `check-format.py` PASS.

Unrelated pre-existing breakage noted while building: the full gpu-test
tree fails on `tests/models/qwen/hip/ssm_ops_test.cpp`, stale against the
`ssm.hpp` state-I/O refactor in `63fb49ab6`. `gufo.exe` and the LPTune
test target build and pass.

## LPTune x MTP/DFlash2 combination (2026-12-26)

The v1 rejection of speculative decoding was a conservative gate, not a
discovered incompatibility — this review already said the edit touches
target state only and the verifier stays consistent. Measured now: the
engine allows MTP/DFlash2 with `--lptune-strength > 0` (timed routing and
the loop adapter stay off), and `lptune_probe.py --with-spec` adds
mtp-off/mtp-s1 and df-off/df-s1 arms (launcher defaults: MTP drafts 6,
DFlash2 drafts 7/min 1; Qwen4-35B-A3B UD-Q4_K_XL with MTP-Q5_K /
DFlash2-Q8_0, greedy, 2 prompts x 512 max tokens). Acceptance is
accepted/drafted from the response usage fields.

| arm        | acceptance       | avg tok/s |
|------------|------------------|-----------|
| off        | —                | 61.3      |
| mtp-off    | 63.6% (351/552)  | 88.6      |
| mtp-s1     | 59.3% (326/550)  | 79.7      |
| df-off     | 43.4% (301/694)  | 69.1      |
| df-s1      | 42.1% (285/677)  | 66.7      |

Gates: the edit applies under both drafters (completions differ from the
off arms at the same chars 24/52), and the edited trajectory is identical
across spec arms (512/158 tokens), i.e. the verifier stays consistent —
the edit reaches the target state exactly once, before the first decode
step. The acceptance shift is real but modest (-4.3pp MTP, -1.3pp
DFlash2); the combined arms still run well above the no-spec baseline.
Whether the combination is a net win depends on LPTune's token reduction
on the eval corpus (-37% claim, not yet run here) — on these two prompts
the edited trajectory is marginally longer (158 vs 153 tokens), so the
eval-corpus gate remains the precondition for default-on use. The
launcher now forwards speculation with LPTune and keeps refusing the
disk-cache combination (gufo rejects that one).

### Benefit-side proxies (2026-12-26): no robust local savings signal

The -37% token claim comes from a 28-issue coding-agent evaluation we
cannot reproduce here (agent harness + automated issue tests). As a
directional proxy, paired token-length A/Bs ran 8 self-written coding
prompts (greedy, off vs strength 1, one server arm each, total
completion_tokens) at three thinking levels:

| cell | cap | total tokens off -> s1 | delta | shorter |
|------|-----|------------------------|-------|---------|
| --think off | 1024 | 4873 -> 4876 | +0.1% | 3/8 |
| --think on --reasoning-effort low | 2048 | 8330 -> 8689 | +4.3% | 3/8 |
| --think on --reasoning-effort xhigh | 4096 | 17265 -> 16149 | -6.5% | 3/8 |

Censoring: prompts at the cap in either arm cannot show savings (2 capped
at xhigh, 1 at low, 2 at off). Per-prompt spread is wide (-34% to +18% at
xhigh), n=8, no grading: noise-level evidence, not a validated benefit.
The reference panel predicts savings at every level (Off -34.1%, Low
-63.8%, XHigh -30.7%); none reproduces robustly on our stack's single-turn
workload. Single-turn completion length also cannot capture the agentic
compounding the real eval measures. Conclusion: the benefit side stays
unverified locally; the eval-corpus gate remains the precondition for
default use; nothing beyond the opt-in flags is justified.

### Where the reference savings actually live (evaluation.csv, 2026-12-26)

The reference publishes per-issue results (28 GitHub issues x effort
levels, 100 rows). Re-analyzing that CSV locally reproduces the README
panel exactly (off -34.1%, low -63.8%, high -39.0%, xhigh -30.7%) and
locates the benefit by native run size:

| native run size | rows | median token delta | reduced |
|---|---|---|---|
| <1k tokens | 19 | **+10.9%** | 9/19 |
| 1k-5k | 28 | -46.3% | 24/28 |
| 5k-20k | 31 | -50.7% | 27/31 |
| >20k | 22 | -38.4% | 17/22 |

Pass churn is real but net-neutral: 7 issues fixed (0->1), 6 broken
(1->0), across the panel (63 -> 64 passes). The biggest wins are long
agentic runs (issue-04 high 32306 -> 1166 tokens with the pass kept;
issue-25 off 20105 -> 1301 over 58 calls); the biggest losses are short
single-shot tasks in the off bucket (issue-22 off 339 -> 3460 on one
call). This explains the local null result: the 8-prompt single-turn
proxy sits mostly in the <1k bucket where LPTune adds overhead; only the
xhigh cell routinely exceeded 1k-token runs, and its -6.5% is
directionally consistent.

Usage guidance for gufo users: enable LPTune for long multi-step agentic
coding work (native runs above roughly 1k tokens), and leave it off for
short single-shot tasks, where it measurably costs tokens. The
eval-corpus gate for default-on remains, but the opt-in recommendation
is now workload-shaped, not blanket.