# OPTIMIZATION KNOWLEDGE — durable findings (2026-12-21 mission)

Durable technical knowledge for this model/engine/hardware. Update as
experiments complete; do not duplicate EXPERIMENTS.md rows (link them).

## Verified architecture (2026-12-21, code + checkpoint)

See CURRENT_STATE.md "Model" section. Exact weight layout parsed from the
four GGUF shard headers this session (`%TEMP%\opencode\flashnext-mission\
gguf_merge.py`, merged 1224 tensors):

- **Experts 71.73 GiB = 1530 MiB/layer**: gate/up `Q4_K` 450 MiB/layer each,
  **down `Q5_1` 600 MiB/layer** (mixed-precision XL repack; dims
  (2560,640,512) and (640,2560,512)). Per expert ≈ 3.0 MiB.
- **Dense 5.12 GiB**: attn_qkv 0.93, attn_gate 0.56, ssm_out 0.56, attn_q
  0.37, router (ffn_gate_inp) 0.23, attn_output 0.19, hc_* 0.64, shared
  expert 0.23, token_embd+output 1.26, PLE keys/values ~0.03, rest small.
- **PLE hash table 26.82 GiB** in shard 4: `per_layer_token_embd.weight`
  (160, 320001536) IQ4_NL — swappable per README (engram/ set_split.py).
- Total 103.69 GiB ✓ matches engine's reported model size. Shard 1 is
  metadata-only.
- Per decoded token: routed experts 10×48×3.0 MiB ≈ **1.41 GiB**; dense read
  once ≈ 4.4 GiB (excluding untouched PLE rows); total ≈ 5.8 GiB/token.
- A 26-token prefill pass touches ~200 distinct experts/layer ≈ 28 GiB
  ≈ 117 ms at the ~240 GB/s ceiling — matches the documented ~114 ms fixed
  per-pass cost. Low-width prefill is pure expert weight streaming.
- KV: only the 12 full-attention layers keep KV (2 KV heads × 256 × FP16 × K+V
  ≈ 2 KB/token/layer); GDN state is fixed-size per session.

## Hardware ceilings (measured, from repo history)

- Large-buffer memory ceiling ≈ 240 GB/s (tools/bench/gfx1151_peak.hip).
- 32 MiB MALL: small reused matrices can look unrealistically fast; rotate
  beyond capacity when microbenchmarking.
- Decode is bandwidth-bound; GPU busy ~96% in decode (qwen4 mission, same
  executor family).

## Decode profile (2026-12-21, this build/board, GUFO_TRACE graph mode)

Logs `T2-trace-{ar,mtp}.txt`. AR (n-gen 1024, d0):

- verify-body w1 **24.7–25.2 ms/token**, GPU busy 95.3–96.3%, idle 1.0–1.3 ms
  (host). 5.8 GiB/token ÷ 25 ms ≈ **232 GB/s ≈ the 240 GB/s ceiling**: C1 AR
  decode is bandwidth-bound; no host-side headroom.
- MTP (n-gen 2048, d0): busy 93.9–94.6%, 41.4–42.5 ms/cycle, ~2.6 tok/cycle.
  verify-body w2→w8 = 31.3→56.3 ms (weighted 35.9 = 87% of busy);
  verify-prefix 0.95–2.53; draft n1–n8 1.5–2.7; rollback 0.6; idle 2.4–2.7
  (largest host item: prefix-end→body host work ~0.8–0.95 ms).
- Row scaling w1→w2 only +6.6 ms (+27%): weights amortize across verify rows.
- Per-width graph captures confirmed (body graphs 886–932 nodes, draft 51–52).

## Trace semantics (kernels/rocm/trace.hpp + executor.cpp, verified)

- `GUFO_TRACE=1`: GPU wall-clock stamps at phase boundaries, Report() every
  ~10 s of decode → need `-n-gen ≥ 384` for a window flush.
  `GUFO_TRACE_LAYERS=1` forces EAGER execution (decode inflates ~8%:
  verify-body 26.8–27.6 vs clean 24.7–25.2 ms) and enables per-layer/phase
  marks (`MarkPhase` is Layers()-gated; graph mode emits no ph-*/layer* buckets).
- Width labels: layer/phase marks arg = (id<<8)|min(rows,255) → "w255" = rows
  ≥ 255; verify phases cap at 16. "w0" = session-start overlap calibration
  (4 rounds × 2 layouts × 48 layers = 384 eager 1-row MoE passes;
  "decode overlap off (9.71/13.78 ms)" = serial beats overlap, stays off).
- kLayerMark fires at layer START (executor.cpp:4342). Bucket "layerNN" =
  [mark_NN → mark_NN+1]. **No layer47 bucket exists**: "head wW" =
  [mark_47 → kVerifyEnd] = all of layer47 + the head phase. kVerifyBegin
  resets the chain.
- Phase marks fire at phase END: when mark(ph) fires, busy["ph-<ph>"] +=
  tick − previous mark tick (trace.hpp:295–306). So "gdnproj" = the ssm_in +
  alpha_beta projections, "gdnscan" = the GatedDeltaNet call, "gdnout" = the
  ssm_out output projection, "moe" = the routed-MoE work.
- Bench structure (src/cli/bench/bench.cpp:1222–1263): each pp measurement =
  fresh session; loop runs `repetition 0..reps` with only `repetition > 0`
  timed → with `--repetitions 1` the trace window holds 2 prefill passes
  (untimed warm + timed). tg bench uses `prefix_length = 16` at d0 (the w16
  passes); a 32-token `ForwardPromptBatch` warmup also runs at startup.
  verify-body w16 3x896 ms = startup arena/GEMM-tier growth, not steady state.
- Final-layer FFN row skip (executor.cpp:4413–4417): without MTP, prefill
  layer47 finalizes only `max(96, n_logits)` rows (`skipped = (n-needed)/128*128`).

## Prefill attribution (DONE, T2-trace-layers-ar.utf8.txt + width sweep)

pp2048 AR, window 1 (2 w255 passes + 265 w1 tokens), per-pass per-layer w255:

- **moe 11.26 ms/layer = 44% of pass (540 ms)**; inside: moerouter 0.39,
  moeshared 0.39, routed ≈ 10.5.
- GDN layers (36): gdnproj 4.96 + gdnscan 2.46 + gdnout 2.03 = 9.45 → 340 ms
  = 28%. Full-attn layers (12): attnproj 4.13 + attncore 3.28 → 89 ms = 7%.
- All-48 HC: mixA 1.38 + mixF 1.01 + combA 0.82 + combF 1.81 + attn 0.62 =
  5.64 → 269 ms = 22%. head+layer47 60.65 (5%).
- layer01 (PLE) 37.62 vs ~25.5 typical = +12 ms/pass (1%).
- Decode w1 (eager-inflated): layerNN 0.49–0.53, layer01 0.93–1.02 (PLE +0.5
  ms/token = 2%); head bucket 3.13–3.54 incl. layer47 0.49 → **true decode
  head 2.6–3.0 ms ≈ 10–12% of AR body**; ph-moe w1 0.16/layer = 7.68 ms/token
  = 28% at 183 GB/s (76% of ceiling).

Width sweep (T2-wsweep-p{256,512,1024}.txt; same trace, -n-gen 384 rep 1):

| prompt | pp t/s | moe/layer | head bucket |
|-------:|-------:|----------:|------------:|
| 256    |  845.76 |  4.75 ms | 55.16 ms |
| 512    | 1167.95 |  5.79 ms | 58.53 ms |
| 1024   | 1396.75 |  7.85 ms | 63.24 ms |
| 2048   | 1661.37 | 11.26 ms | 60.65 ms |

- moe fits t(w) ≈ **3.82 ms fixed + 0.00363 ms/token** (fixed weight-gather +
  linear compute; 17.9 TF/s aggregate at w2048 vs ~35 TF/s class ceiling).
- **Dense TF/s audit (EXP-2, read-only)**: ssm_in is STACKED
  Stack({ssm_qkv 2560→10240, ssm_gate 2560→6144}) = 2560→**16384** Q8_0
  (device_model.cpp:593–607; weights.cpp:189–196). gdnproj = 2×2048×2560×
  16384 ≈ 172 GF/layer ÷ 4.96 ms = **34.6 TF/s ≥ the qwen4 sibling's 32 TF/s
  WMMA ceiling** — no gap (the earlier 21.7 TF/s estimate wrongly assumed
  10240 outputs, forgetting the stacked z-gate). Cross-checks: gdnout
  (ssm_out 6144→2560) 64.4 GF ÷ 2.03 ms = 31.7 TF/s; full-attn attnproj
  18.2 TF/s remains the known epilogue plateau (qwen4 E4 retune failed). The
  prefill dense stack runs at its ceiling; remaining prefill levers are the
  MoE fixed gather (T3), HC small-GEMM fusion (22%, diffuse), PLE (T5).
- **Head bucket nearly FIXED ~50–63 ms across widths** in 2-pass averages.
  **RESOLVED (T3-reps5-p256.txt, --repetitions 5 → 6 w255 passes/window):
  `head w255 6x24.20`** → with steady s ≈ 2.9 ms (decode head, 286–368
  samples/window) the average implies a **one-time first-call cost C ≈ 130 ms**
  (first touch of the 358 MB lm_head Q4_1 decode copy / first-launch kernel
  init — buffers are pre-allocated at setup, executor.cpp:723–772). **Steady
  prefill head ≈ 3 ms** = 0.24% of pp2048, ~1% of pp256. Prefill head is NOT
  a bottleneck; small-sample trace averages can be dominated by first-call
  cost — always separate with more reps before attributing.
- **Head target — CLOSED by EXP-1 (T7)**: the decode head (2.6–3.0 ms =
  10–12% of the AR body) looked like 55–70% of ceiling, but the standalone
  microbench (tools/bench/head_gemv_bench.hip) put the retained Q4_1 GEMV at
  233.6 GB/s = **1.01× its read ceiling**; rows-per-CTA variants bit-identical,
  no gain. The in-engine extra ~0.9–1.3 ms over the standalone GEMV is
  HcMix/Quantize/D2H/launch small kernels — no kernel-level lever (EXP-1).
  Vocab screening (the architectural avoidance) is correctness-blocked for
  exact AR greedy. Do not re-open without new evidence.

## Head code path (executor.cpp:4693–4728, verified)

- Prefill/decode head: `HcMix(hc_head, res+skip*HcDim, …, n_logits)` →
  `Dense(model_->output(), s_.mixed(float*), s_.logits, n_logits)` → pinned
  D2H. `head_phase(false)` clears prefill_phase → MatrixRows(1)=false →
  narrow path: Quantize → Q4_1 decode copy (`lm_head` is in the copy set) →
  `qfn_mmq_q4_1_dense_vec_preq` → `mul_mat_vec_q8<1,false,1,false,false,true>
  <<<rows=248320, 32>>>` (mmvq.hip.cpp:758–813; one wave per weight row).
- output.weight = 248320×2560 Q8_0 = 644 MiB original; Q4_1 copy ≈ 358 MB.
  Decode head comment (device_model.cpp:1088–1098): Q4_1 copy default since
  Nov 2026, AR +18%, MTP +4.8%, acceptance unharmed.
- kVecBatch = 8 (executor.cpp:114); Q4_1 vec path asserts tokens ≤ 8.
- **Head GEMV is at the memory ceiling (EXP-1, tools/bench/head_gemv_bench.hip):
  retained <<<248320,32>>> Q4_1 GEMV = 1.701 ms = 233.6 GB/s; read ceiling at
  the same geometry = 1.689 ms (1.01× headroom); rows-per-CTA R∈{2,4,8}
  bit-identical, no gain. The in-engine head complex (2.6–3.0 ms) = GEMV at
  ceiling + small mixer/quantize/D2H/launch work. No kernel-level lever;
  vocab screening is correctness-blocked for exact AR output.**

## Engine facts

- Decode-copy mechanism: hot Q8_0 tensor classes are re-encoded to Q4_1 at load
  (GEMV-only copies); for this model the eligible set is
  `ssm_in,attn_qkv,shexp,lm_head,attn_out` (gates: hidden×QDim, low_rank×HcDim;
  commit `79385e480` generalized them without changing this model's behavior).
- Speculative MTP is adaptive by default; `--draft-tokens` caps 1–7; acceptance
  controller + AR backoff; target verifies with the full vocabulary (exact).
- Prefill pass floor: fixed ~110–129 ms/pass regardless of width (expert
  sweep), marginal ~1.3 ms/token (TTFT-WARM-PATH.md, Nov 29).
- Snapshot/restore: PinnedBlockPool reuses parked host blocks; restore ~170 MB
  ≈ 7 ms H2D.

## Failed approaches (do not repeat without new evidence)

- From BENCHMARKS.md/EXPERIMENTS.md: V Q8 KV cache (dead end), screen rescore
  64→128 (no keep), --mtp-relaxed 0.1 (no keep), survival gate 0.40→0.25 (no
  keep), chunked DeltaNet (removed Oct 27), broader warm-boundary skip (broke
  warm hits, reverted), Splice structured copy (removed/reverted Dec).
- From the qwen4-35b-a3b mission (shared executor, same box): attnproj tile
  retune (epilogue-topology-bound, not tiles), LM-head prefill tile sweep
  (1-row GEMV at bandwidth floor), MTP draft-depth retune (controller picks
  width regardless of cap), MTP-block decode copies (Q5_K source ineligible).
- From this mission: head GEMV geometry (EXP-1: 1.01× read ceiling;
  rows-per-CTA variants bit-identical, no gain). gdnproj TF/s retune (EXP-2:
  premise invalid — ssm_in is stacked 2560→16384 → 34.6 TF/s, above the 32
  TF/s ceiling; no gap existed).