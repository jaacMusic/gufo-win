# FINAL REPORT — Qwen3.8-Flash-Next inference-engine optimization mission

Date: 2026-12-21 (mission window ~16:00 → 02:00). Machine: AMD Strix Halo
gfx1151 (Radeon 8060S), Windows 11, headless. Engine: `build/release/gufo.exe`
(RELWITHDEBINFO, gfx1151, HEAD engine code). Model: local
`qwen38-flash-next-v31` UD-Q4_K_XL (107.1 GB, 4 shards) + shared-Q8_0 MTP
(2.6 GB). One engine process at a time (103.69 GiB model vs 110.9 GiB device
memory).

## 1. Executive summary

**Result: no production-code change was retained — this engine build is
already at the hardware ceiling on every lever the mission measured, or the
premise was invalid, or the behavior proved by-design.** Five investigations
ran: (EXP-0) the "prefill head 35–50 ms" signal was a first-call artifact
(steady head ≈ 3 ms); (EXP-1) the LM-head GEMV is at 1.01× the memory
ceiling — bit-identical variants, no gain; (EXP-2) gdnproj prefill runs at
34.6 TF/s ≥ the qwen4 sibling's WMMA ceiling — premise invalid; (EXP-3/T9)
the PLE decode wait is ~2% of cycle and overhead-dominated under filler,
~47% disk-hit under prose but hidden by async workers, full residency
infeasible at 98.7/112.6 GiB; (EXP-4/T10) MTP flag A/B over serve
(latin/survival/both × 2 interleaved rounds): default best both rounds,
greedy text + draft behavior identical — flags are no-ops on this workload;
(T11) the serve prefill 107+5 split is by design (stable chat-template
frontier snapshot for prefix reuse; ~89 ms tail pass ≈ 18–21% of short-prompt
TTFT — engine-layer redesign parked as backlog).

What was retained: the first reproducible same-conditions baseline for this
model on this board, checkpoint-verified architecture, per-phase prefill and
decode attribution with corrected trace semantics, a standalone head-GEMV
bench, the serve measurement instrument (request log line +
`GUFO_TTFT_DEBUG=1`), and a quantified, risk-ranked backlog.

## 2. Original vs final results

Baseline (2026-12-21, this board, single rep, greedy, bench filler prompt;
full conditions in BENCHMARK_RESULTS.md):

| Arm | pp2048 d0 | pp2048 d16384 | tg128 d0 | tg128 d16384 |
|-----|-----------|---------------|----------|--------------|
| AR  | 1619.48   | 1476.80       | 37.07    | 32.81        |
| MTP | 1567.55   | 1435.40       | 58.82    | 63.86        |

Final: **identical to baseline — no code change retained** (every experiment
closed at ceiling, premise invalid, no measurable gain, or by-design). Serve-path
addenda measured this session: MTP chat decode 62.6 tok/s (112-token prose
prompt, 256 tok, C1, greedy, acceptance 80.8%); TTFT 457–512 ms on the short
prompt, dominated by the two-pass prefill split (§4/T11).

Caveats recorded at baseline: tg filler prompt ends its turn after 4/128
tokens (AR) — tg rates include post-turn handling; single repetition;
published Sept–Nov tables predate the Dec-16/18 executor batch and are
historical only.

## 3. Successful optimizations kept

No production-code change was retained (T10: the default config is best —
flags are no-ops on this workload; §4). The retained artifacts are tooling
and knowledge:

- `tools/bench/head_gemv_bench.hip` — standalone LM-head GEMV bench with
  read-ceiling control and bit-identical rows-per-CTA variants.
- Trace semantics documentation (OPTIMIZATION_KNOWLEDGE.md) — how to measure
  this engine correctly (eager/graph inflation, width labels, layer-bucket
  attribution, first-call artifacts).
- Serve measurement instrument: the per-request log line (ngram counters,
  cache state, ttft, decode_tps, acceptance) + `GUFO_TTFT_DEBUG=1` ttft
  probes; scripts in the mission temp dir.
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

**EXP-3 (T9 — PLE wait on the decode critical path): NO CHANGE.** Under bench
filler the prefix-end→body wait is 0.77–0.95 ms/cycle (~2% of the 42 ms MTP
cycle) but is overhead, not I/O: filler PLE rows are highly repetitive →
cache hits. Serve measurement under prose: 8192 rows/request, 112 unique,
~47% hit rate, ~4205 disk reads/request — yet mean ITL matches filler-era
cycle math (async workers hide the I/O); one ~110 ms ITL spike per request
(unattributed: PLE disk read or first-post-prefill token). Full residency of
the 26.82 GiB PLE table is infeasible beside the 103.7 GiB model
(98.7/112.6 GiB device used). Cross-stream overlap is a dead end on gfx1151
(stream concurrency ~21× slower than Vulkan — ROCm/rocm-systems#10836).
Decision: no change; PLE hot-set residency parked as a serving lever.

**EXP-4 (T10 — MTP flag A/B via serve): NO CHANGE.** Four configs (default /
`--mtp-draft-vocab latin` / `--mtp-policy survival` / both) × 2 interleaved
rounds, 112-token prose prompt, 256 tok, greedy, C1: decode_tps means
A 62.63 / B 62.05 / C 61.79 / D 61.31 — **default best in both rounds**
(run #1's apparent B +3.6% did not reproduce → single-sample noise). Greedy
text SHA identical across all 8 samples (exact verification holds); draft
stats identical (193 proposed / 156 accepted / 80.8%) — the latin flag is
wired (startup log: draft vocabulary 130202/248320, +243 MB) but
behaviorally a no-op on this workload. README's Sept claims (latin +4.9%,
survival+latin +8.7%) are bounded to a different board/era/prompt mix;
consistent with qwen4 E10 (flags neutral there). Recommendation: keep
defaults; flags remain available for other workloads.

**T11 (serve prefill 107+5 split): BY DESIGN — mechanism identified.** Every
chat request splits prefill at the stable chat-template frontier:
`PreparePrompt` renders a continuation variant (empty user turn appended);
`cache_prefix_tokens` = first mismatch position (107 of 112) → the prompt
snapshot (246 MB) is placed at that boundary → the runner's snapshot_position
cap splits the prefill → the 5-token tail pass pays the full ~89 ms fixed
prefill cost ≈ 18–21% of the 512 ms TTFT on this prompt. The split is
required for prefix reuse (the tail tokens are replaced by the assistant
reply on the next turn; mid-pass frontier capture is unsupported — the
frontier must be complete incl. logits + draft catch-up). Consistent with
TTFT-WARM-PATH's warm-turn 131–157 ms. Fix = engine-layer redesign (single
pass + mid-pass frontier snapshot) with checkpoint-correctness risk →
backlog. Lesson: the serve instrumentation (request log line +
`GUFO_TTFT_DEBUG=1`) resolved in one run what hours of code reading left
open.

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

**Serve path**: chat requests split prefill at the stable template frontier
(T11); PLE ~47% disk-hit under prose with async-hidden I/O; one ~110 ms ITL
spike/request; load ~51 s; prefix snapshot 246 MB/request
(cache_snapshot_ms ~99–158, partially overlapped).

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
  UNCONVENTIONAL_IDEAS.md #1). The T11 tail pass (~89 ms for 5 tokens) is a
  second, serving-side instance of the same fixed term.

## 7. Methodology and conditions

- Same-conditions A/B: identical model, prompt, depth, quantization, sampling,
  cache history; interleaved pairs where session drift mattered (qwen4
  methodology carried over); repetitions≥5 for steady-state attribution.
- Correctness gates per the optimize-kernel skill: greedy token identity
  (sha/text oracle), shapes/tails, seeded replay for spec changes. Gates
  that ran: T10 — greedy text SHA oracle (identical across all 8 samples) +
  draft-stat identity; EXP-1 — bit-identical variant outputs (0 mismatches);
  EXP-2 — analytic TF/s on the production shape.
- One engine process at a time (tasklist guard before every GPU run);
  external serve process respected (not killed) when it held the device.
- Logs: %TEMP%\opencode\flashnext-mission\ (UTF-16 → decode with
  [System.Text.Encoding]::Unicode).

## 8. Git state and regression analysis

- Mission commits on `main`: `bb511ed3a` (baseline+backlog) → `0f50b1230`
  (prefill attribution) → `f46e037f1` (EXP-1 + tool) → `0afd4390f` (EXP-2/T8
  closure) → `73abe7049` (T9 closed + research findings) → [this docs
  commit: T10/T11 closure + final report].
- No production code change retained → zero regression risk to AR/prefill/
  serving paths. T10 oracle: greedy text identity across configs (verified —
  all 8 samples identical).
- User WIP untouched throughout (verified via git status).

## 9. Unfinished experiments and next steps

1. **T9 (PLE wait)**: CLOSED — no change (§4). Hit rates measured (prose
   ~47%, filler ~100%); disk reads hidden by async workers; the ~110 ms
   ITL spike stays unattributed.
2. **T10 (MTP flag A/B)**: CLOSED — no change (§4); default config
   recommended; flags documented for other workloads.
3. **T11 (prefill split)**: CLOSED — by design (§4). Engine-layer
   single-pass + mid-pass frontier snapshot = backlog candidate (correctness
   risk; needs multi-turn reuse validation). Also observed: serve prefill
   per-token cost on the 107-token pass = 3.33 ms/token vs bench pp256 =
   1.18 ms/token (~2.8×) — unattributed (first-request arena growth? PLE
   lookahead staging? eager path?) — worth its own investigation for
   medium-prompt serve TTFT.
4. **T12 (graph-launch counts)**: OPEN — count graph launches per MTP cycle
   and attribute the 2.4–2.7 ms idle before merging graphs (ROCm#10834
   hypothesis; ~2–4% MTP tg potential).
5. **MTP host chunks** (~1.0 ms/cycle across rollback-end→draft and
   verify-end→rollback, host 0.45–0.50 each): launch/acceptance overhead —
   needs scheduler-level work (graph-launch batching), risk to spec
   correctness; scoping only.
6. **PLE layer01 fusion**: decode +0.5 ms/token (2%), prefill +12 ms (1%);
   ~10 small kernels, launch-bound (qwen4 E5 carry-over) — project-scale.
7. **Low-width expert-sweep amortization**: the ~110 ms fixed prefill term —
   separate-project sized (UNCONVENTIONAL_IDEAS.md #1).
8. **Attention epilogue rewrite**: ~3% pp potential; topology-locked per
   qwen4 E4 — only with an epilogue redesign.

## 10. Online-research ideas

Per the mission no-busywork rule, research ran while T10-v2 executed. Full
detail in UNCONVENTIONAL_IDEAS.md #7–14; applicability to this model/engine/
hardware:

1. **HIP graph-replay dispatch overhead (ROCm/rocm-systems#10834, lhl/hipEngine)** —
   reported ~10x higher than Vulkan command buffers on ROCm. Directly relevant:
   the MTP cycle's 2.4–2.7 ms idle (6%) is largely host/launch gaps. Next step
   (T12): count graph launches per cycle and attribute the idle before merging
   graphs. Potential ~2–4% MTP tg.
2. **gfx1151 stream concurrency broken (ROCm/rocm-systems#10836)** — independent
   streams ~21x slower than Vulkan queues. Durable constraint: all future
   overlap work (draft/verify, PLE prefetch, decode overlap) must be
   single-stream; corroborates our measured decode-overlap loss (9.71 vs
   13.78 ms).
3. **HIP vs RADV/Vulkan gap (ROCm/ROCm#6409)** — Vulkan sometimes much faster
   on gfx1100/gfx1151. Toolchain-level; production stays HIP. Note only.
4. **Strix Halo native engine lab (willitrunai.com)** — independent gfx1151
   engine rejected hipGraph decode capture, token trees, Q8 drafts; adopted
   adaptive verify window {2,4,8} with an online cost model — validates gufo's
   controller design; their graph failure diverges from gufo's working graphs.
5. **vLLM ecosystem (2026-04)** — NGram GPU speculative decoding, zero-bubble
   async scheduling, full-graph MTP, P-EAGLE. Applicability: gufo has PLE +
   prompt-lookup infra; measured this session ~4200 PLE disk reads/request
   under prose → GPU-resident/hot PLE table and scheduler-level async are
   backlog candidates (serving TTFT levers).
6. **FLA/GDN kernel techniques (flash-linear-attention)** — slice Q/K to cut
   register spills; BF16-state HBM + FP32 compute; fuse Conv1D+GDN. The lever
   here is gdnscan (2.46 ms/layer prefill, 7.2% of pass) since gdnproj is at
   the WMMA ceiling (EXP-2). Inspect via tools/prof/isa_mix.py.
7. **PyTorch#171687 (gfx1151)** — that stack's decode is 82–90% memcpy-bound
   at 39% efficiency; gufo's 232 GB/s (97% of ceiling) is near-best-class.
   Corroborating, not actionable.
8. **yasp/Gaia** — "next gains from moving fewer bytes: lower-precision formats
   + speculative decoding": corroborates this mission's two validated
   conclusions (bandwidth ceiling; MTP acceptance-bound gains).
9. **MLxcel/AMD** — capping in-flight GPU work cut peak memory 3.4x with no
   decode-speed change: memory hygiene relevant if PLE residency grows.

Measurement-driven idea (from T9, not online): the PLE hash table (26.82 GiB
shard 4) is not fully device-resident (98.7 GiB used vs ~109+ GiB needed);
hot-set residency sized to the conversational working set is the viable form
(full residency infeasible at long context). See UNCONVENTIONAL_IDEAS idea-2
extension.

## 11. Recommended priorities

1. **Serve TTFT (largest measured remaining gap)**: (a) investigate the serve
   prefill per-token cost (3.33 ms/token vs bench 1.18 — §9.3); (b) engine-layer
   single-pass + mid-pass frontier snapshot to remove the ~89 ms tail pass
   every chat request pays (checkpoint-correctness risk; multi-turn reuse
   validation required); (c) PLE hot-set residency for the ~110 ms ITL spike
   and cold-start latency.
2. **MTP cycle host overhead (~6% of tg)**: T12 — count graph launches per
   cycle (ROCm#10834 hypothesis); merge/reduce graphs only if measured.
   Constraint: no cross-stream overlap on gfx1151 (#10836).
3. **PLE layer01 fusion**: decode +0.5 ms/token (2%); qwen4 E5 carry-over —
   project-scale.
4. **Low-width expert-sweep amortization** (~110 ms fixed prefill term):
   separate-project sized (UNCONVENTIONAL_IDEAS #1).
5. **Attention epilogue rewrite** (~3% pp): only with an epilogue redesign
   (qwen4 E4 topology lock).

No further cheap wins identified on this build: AR decode is at 97% of the
bandwidth ceiling; head GEMV and gdnproj are at their ceilings; prefill MoE
is a gather+compute mix at/near ceiling for skewed routing; MTP flags are
no-ops here; the serve prefill split is by design.