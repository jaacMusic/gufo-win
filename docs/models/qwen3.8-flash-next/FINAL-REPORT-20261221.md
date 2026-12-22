# FINAL REPORT — Qwen3.8-Flash-Next inference-engine optimization mission

Date: 2026-12-21 (mission window ~16:00 → 02:00). Machine: AMD Strix Halo
gfx1151 (Radeon 8060S), Windows 11, headless. Engine: `build/release/gufo.exe`
(RELWITHDEBINFO, gfx1151, HEAD engine code). Model: local
`qwen38-flash-next-v31` UD-Q4_K_XL (107.1 GB, 4 shards) + shared-Q8_0 MTP
(2.6 GB). One engine process at a time (103.69 GiB model vs 110.9 GiB device
memory).

## 1. Executive summary

[PLACEHOLDER — fill after T9/T10]

Headline: this session established the first reproducible same-conditions
baseline for this model on this board, verified the architecture from the
checkpoint itself, attributed prefill/decode time per phase with a new trace
semantics understanding, and measured the three largest candidate levers
(LM-head GEMV, GDN input projection, MTP decode idle) — the first two are at
the hardware ceiling (no code win available), the third is itemized below.

## 2. Original vs final results

Baseline (2026-12-21, this board, single rep, greedy, bench filler prompt;
full conditions in BENCHMARK_RESULTS.md):

| Arm | pp2048 d0 | pp2048 d16384 | tg128 d0 | tg128 d16384 |
|-----|-----------|---------------|----------|--------------|
| AR  | 1619.48   | 1476.80       | 37.07    | 32.81        |
| MTP | 1567.55   | 1435.40       | 58.82    | 63.86        |

Final: [PLACEHOLDER — unchanged unless T10 retains a flag config]

Caveats recorded at baseline: tg filler prompt ends its turn after 4/128
tokens (AR) — tg rates include post-turn handling; single repetition;
published Sept–Nov tables predate the Dec-16/18 executor batch and are
historical only.

## 3. Successful optimizations kept

[PLACEHOLDER — T10 outcome]

No production-code change was retained from the kernel-level experiments:
EXP-1 and EXP-2 both measured at the hardware ceiling (below). The retained
artifacts are tooling and knowledge:

- `tools/bench/head_gemv_bench.hip` — standalone LM-head GEMV bench with
  read-ceiling control and bit-identical rows-per-CTA variants.
- Trace semantics documentation (OPTIMIZATION_KNOWLEDGE.md) — how to measure
  this engine correctly (eager/graph inflation, width labels, layer-bucket
  attribution, first-call artifacts).
- `head_gemv_bench` + reps-separation methodology now available for future
  head/decode work.

## 4. Failed / rejected experiments and lessons

**EXP-0 (artifact hunt): "prefill head 35–50 ms" was a first-call artifact.**
The 2-sample trace window showed head w255 ≈ 55–60 ms; a --repetitions 5 run
showed steady head ≈ 3.0 ms (6x24.20 with one ~130 ms first-call cost from
first touch of the 358 MB lm_head Q4_1 copy). Lesson: separate first-call
costs with repetitions before attributing; never build an experiment on a
2-sample window.

**EXP-1 (head GEMV retune): NO MEANINGFUL IMPROVEMENT.** Hypothesis: the
1-row Q8/Q4_1 head GEMV (rows=248320, cols=2560) runs below bandwidth ceiling.
Standalone bench (production tier included verbatim): control 1.701 ms =
233.6 GB/s vs read-ceiling kernel 1.689 ms = 235.2 GB/s → headroom 1.01×.
rows_per_cta<2/4/8> variants bit-identical, no gain. The retained
`mul_mat_vec_q8<1,false,1,false,false,true> <<<248320, 32>>>` (one wave per
weight row) is at the memory ceiling. Reverted: nothing changed. Lesson: the
head is not a lever on this hardware; measure against a read-ceiling control
before retuning launch configs.

**EXP-2 (gdnproj tile retune): premise invalid.** Prefill gdnproj measured
34.6 TF/s ≥ the qwen4 sibling's 32 TF/s "near WMMA ceiling" — the premise
(Flash-Next below sibling) was wrong; the shape difference (2560→10240-ish vs
sibling's narrower projection) explains the earlier apparent gap. No change.
Lesson: compare achieved TF/s on the actual shape, not bucket labels across
models.

**[T9/T10 outcome — PLACEHOLDER]**

## 5. Architecture and bottleneck discoveries

**Architecture verified from the checkpoint, not assumed**: GGUF header of
shard 1 confirms every config.hpp value (qwen4exp family, 48 layers + MTP,
hidden 2560, vocab 248320, ctx 262144, GQA 24/2×256 rope-dim-64 θ=1e7 every
4th layer, GDN 16K/48V×128 conv4 inner 6144, HC 4×320, MoE 512 top-10 +
shared 640, PLE ngram-3, QSA indexer 4×128 top-2048).

**Exact weight layout** (merged 4-shard parse, 1224 tensors = 103.69 GiB):
experts 71.73 GiB — gate/up Q4_K 450 MiB/layer + down Q5_1 600 MiB/layer
(mixed-precision XL), ~3.0 MiB/expert/layer; dense 5.12 GiB (attn_qkv 0.93,
ssm_out 0.56, attn_gate 0.56, attn_q 0.37, hc_* 0.64, router 0.23,
attn_output 0.19, shared 0.23, embd+head 1.26); PLE hash table 26.82 GiB
IQ4_NL (shard 4, swappable). Per decode token: routed 1.41 GiB + dense
~4.4 GiB ≈ 5.8 GiB.

**Prefill attribution (pp2048, per-pass, w255 buckets)**: MoE 44% (540 ms;
t(w) = 3.82 ms fixed + 0.00363 ms/token/layer, fit across p256–p2048);
GDN chain 28% (gdnproj+gdnscan+gdnout ×36 = 340 ms); HC mix/combine 22%
(269 ms, launch-bound small GEMMs); full-attn 7% (attnproj+attncore ×12 =
89 ms, ~18 TF/s epilogue-locked per qwen4 E4); head+layer47 5%; PLE layer01
+12 ms/pass (1%). pp t/s sweep: 845.76 / 1167.95 / 1396.75 / 1661.37 at
p256/512/1024/2048.

**Decode**: AR body 24.7–25.2 ms/token clean (graph mode) ≈ 232 GB/s ≈
97% of the 240 GB/s ceiling — bandwidth-bound overall; ph-moe w1 = 7.68 ms
(28%) at 183 GB/s; steady head 2.6–3.0 ms. MTP cycle 41.4–42.5 ms, GPU busy
93.9–94.6%; verify-body w1 25.16 → w2 31.2 → w8 51.2 ms (marginal ~3–4
ms/row = expert-gather scaling under skewed routing — physics, not a bug);
idle 2.4–2.7 ms/cycle itemized: prefix-end→body ~0.77–0.95 (PLE wait +
launch), rollback-end→draft 0.76–0.80 (host 0.48–0.50), verify-end→rollback
0.66 (host 0.45), draft-end→draft 0.13–0.25.

**Trace semantics** (OPTIMIZATION_KNOWLEDGE.md): GUFO_TRACE_LAYERS forces
eager (+8% decode inflation); width labels min(rows,255)/min(rows,16);
"head" bucket = layer47 + head phase; w0 = overlap-calibration (384 calls);
w16 3x896 ms = startup arena/GEMM-tier growth, not steady state; Report()
needs ≥384 generated tokens to flush.

## 6. MoE findings

- 512 routed experts, top-10 + 1 shared (640 ff); expert ≈ 4.92M params
  ≈ 3.0 MiB (Q4_K gate/up + Q5_1 down).
- Decode: 1.41 GiB/token routed at 183 GB/s (76% of ceiling) — the gather is
  the floor; the decode-overlap layout lost (9.71 serial vs 13.78 ms).
- Prefill: fixed 3.82 ms/layer (weight gather; at/near ceiling for the
  skewed bench routing) + 0.00363 ms/token (batched dequant GEMM compute).
  Width-2048 prefill is NOT bandwidth-bound (full-pool sweep would need only
  ~57 GB/s) — it is compute/gather-mix bound.
- MTP verify scaling (~+3–4 ms/row) = unique-expert count grows with rows
  under skewed routing → more gather per row. Kernel groups rows by expert
  already; no software lever found at these widths.
- Low-width prefill (the ~110–114 ms fixed term, TTFT-WARM-PATH.md) is the
  same fixed gather; amortizing it needs a dispatch redesign (project-scale,
  UNCONVENTIONAL_IDEAS.md #1).

## 7. Methodology and conditions

- Same-conditions A/B: identical model, prompt, depth, quantization, sampling,
  cache history; interleaved pairs where session drift mattered (qwen4
  methodology carried over); repetitions≥5 for steady-state attribution.
- Correctness gates per the optimize-kernel skill: greedy token identity
  (sha/text oracle), shapes/tails, seeded replay for spec changes. [Note
  which gates ran for T10 below.]
- One engine process at a time (tasklist guard before every GPU run);
  external serve process respected (not killed) when it held the device.
- Logs: %TEMP%\opencode\flashnext-mission\ (UTF-16 → decode with
  [System.Text.Encoding]::Unicode).

## 8. Git state and regression analysis

- Mission commits on `main`: `bb511ed3a` (baseline+backlog) → `0f50b1230`
  (prefill attribution) → `f46e037f1` (EXP-1 + tool) → `0afd4390f` (EXP-2/T8
  closure) → [T10 commit — PLACEHOLDER].
- No production code change retained → zero regression risk to AR/prefill
  paths. [T10: if a flag config is retained, the gate is greedy text identity
  + decode_tps/acceptance deltas under identical prompts.]
- User WIP untouched throughout (verified via git status).

## 9. Unfinished experiments and next steps

1. **T9 (PLE wait)**: serve-measurement data [PLACEHOLDER — hit rates];
   decision on prefetch/overlap option.
2. **T10 (MTP flag A/B)**: [PLACEHOLDER — outcome].
3. **MTP host chunks** (~1.0 ms/cycle across rollback-end→draft and
   verify-end→rollback, host 0.45–0.50 each): launch/acceptance overhead —
   needs scheduler-level work (graph-launch batching), risk to spec
   correctness; scoping only.
4. **PLE layer01 fusion**: decode +0.5 ms/token (2%), prefill +12 ms (1%);
   ~10 small kernels, launch-bound (qwen4 E5 carry-over) — project-scale.
5. **Low-width expert-sweep amortization**: the ~110 ms fixed prefill term —
   separate-project sized (UNCONVENTIONAL_IDEAS.md #1).
6. **Attention epilogue rewrite**: ~3% pp potential; topology-locked per
   qwen4 E4 — only with an epilogue redesign.

## 10. Online-research ideas

[PLACEHOLDER — per mission no-busywork rule]

## 11. Recommended priorities

[PLACEHOLDER — fill after research]