# OPTIMIZATION LOG — mission experiments (2026-12-21)

One section per completed experiment, newest first. Template:

## EXP-<n> <title> — DECISION

- Date/time, hypothesis, targeted bottleneck (with evidence).
- Files/components changed.
- Implementation.
- Before/after under identical conditions (command, depth, repetitions).
- Correctness (sha/oracle/tests) and memory impact.
- Decision: SUCCESS (kept, new baseline) / FAILURE (reverted) / NO MEANINGFUL
  IMPROVEMENT (reverted). Lessons.

Retained results are mirrored into EXPERIMENTS.md (repo convention) when kept.

## EXP-3 MTP idle / PLE I/O audit (T9) — NO CHANGE: cost is small, fixes constrained (2026-12-21)

- Hypothesis: the MTP cycle's 2.4–2.7 ms idle (6%), largest item prefix-end→body
  0.77–0.95 ms, is recoverable host work or overlappable PLE I/O.
- Static itemization (engine.cpp PrepareDecode/FinishDecode): the verify chain
  is fully host-known before verify launches; per-cycle host = acceptance loop
  + sampler + controller + graph-launch gaps — no single heavy item; candidate
  logits D2H only on the sampled fallback path. Greedy path runs
  GreedyMtpPredictions (verify GPU pass + argmax) then a cheap accept loop.
- Serve measurement (T10 run #1): under prose decode the PLE path does ~4200
  disk reads + ~3900 cache hits per 112-token request (~50% unique-row miss on
  diverse text). The PLE hash table (shard 4, 26.82 GiB) is NOT fully
  device-resident (gpu_device_used 98.7 GiB vs ~109+ GiB for full residency).
  Under bench filler (repetitive) hit rates are high → the 0.77–0.95 ms wait
  is mostly overhead, not I/O.
- Decision: **NO CHANGE**. (1) Residual critical-path PLE cost ≈ 2% of the MTP
  cycle; (2) cross-stream overlap is constrained by broken gfx1151 stream
  concurrency (UNCONVENTIONAL_IDEAS #8, ROCm/rocm-systems#10836); (3) full PLE
  residency is infeasible at long context (KV headroom); (4) host-path edits
  carry speculative-sampling correctness risk disproportionate to ~2%.
- Lessons: serve's per-request log line carries ngram_rows/dedup/cache_hits/
  disk_reads — the cheap way to get PLE I/O statistics without instrumentation;
  the model thinks (reasoning_content) — text oracles must read that field.
- Parked as serving levers: PLE hot-set residency / GPU n-gram speculation
  (UNCONVENTIONAL_IDEAS #2 ext., #11); graph-launch-count instrumentation (T12).

## EXP-4 MTP flag A/B on current build (T10) — IN PROGRESS (2026-12-21)

- Question: do the documented MTP flags (--mtp-draft-vocab latin +4.9%,
  --mtp-policy survival +8.7% w/ latin, README/Sept board) hold on this build?
  bench.cpp lacks these flags → A/B through serve (prose prompt, 256 tok greedy).
- Run #1 (single sample): decode_tps A 60.39 / B-latin 62.56 / C-survival
  62.03 / D-both 61.55; identical draft stats (193/156, 80.8%) all configs.
  Text oracle failed (reasoning_content) — fixed in v2.
- Run #2: 4 configs × 2 interleaved rounds (t10-serve-ab-v2.ps1), reasoning
  oracle + full metric lines. Decision rule: consistent gain across rounds AND
  identical greedy text across configs. Result: (pending).

## EXP-2 gdnproj prefill TF/s (T8) — NO CHANGE: premise invalid (2026-12-21)

- Hypothesis: gdnproj (4.96 ms × 36 = 178.6 ms = 14.5% of pp2048) runs at
  ~21.7 TF/s vs the qwen4 sibling's ~32 TF/s (near WMMA ceiling); matching it
  would save ~57 ms/pass (+4.6% pp2048).
- Investigation (read-only; GPU freed mid-mission, no runs needed): the
  21.7 TF/s figure assumed ssm_in = 2560→10240. Actual shape: ssm_in is
  STACKED Stack({ssm_qkv [2560→SsmConvChannels 10240], ssm_gate [2560→
  SsmValueDim 6144]}) = 2560→16384 Q8_0 (device_model.cpp:593–607;
  weights.cpp:189–196; config.hpp:83–88). Phase-mark semantics verified
  (marks fire at phase END, trace.hpp:295–306): the gdnproj bucket = the
  ssm_in + alpha_beta projections; wide prefill takes the fused
  DenseF16SsmGemm (GEMM + conv in the projection's LDS tile,
  executor.cpp:2760–2834) when stackable, else Dense() F16/W8A8 routes.
- Achieved: 2×2048×2560×16384 ≈ 172 GF/layer ÷ 4.96 ms = **34.6 TF/s**, at
  or above the sibling's 32 TF/s WMMA ceiling. Cross-check gdnout (ssm_out
  6144→2560): 64.4 GF ÷ 2.03 ms = 31.7 TF/s. Even charging the whole "attn"
  tail (0.62 ms/layer) to the projections: 30.8 TF/s.
- Decision: **no production change** — the premise was a shape-assumption
  error. The prefill dense stack runs at its ceiling; attnproj's 18.2 TF/s
  stays the known epilogue plateau (qwen4 E4 failed to fix it).
- Lessons: derive FLOP shapes from the weight-loading code (Stack/concat
  changes rows) before targeting a trace bucket; bucket names hide shapes.

## EXP-1 Head GEMV geometry (T7) — NO MEANINGFUL IMPROVEMENT (2026-12-21)

- Hypothesis: the steady decode/verify head complex (2.6–3.0 ms = 10–12% of
  the AR body) is slow because the Q4_1 dense GEMV (M=248320, K=2560, N=1,
  397 MB) runs well below the ~240 GB/s ceiling. Evidence: head bucket vs
  T2 attribution (OPTIMIZATION_KNOWLEDGE.md).
- Isolated implementation: `tools/bench/head_gemv_bench.hip` (new, not wired
  into the engine) — includes the production tier (`mmvq.hip.cpp` +
  `moe_wave64.hip.cpp`) verbatim; control = the retained dispatcher call;
  read-ceiling kernel (same geometry/addresses, no dot products);
  rows-per-CTA variants R∈{2,4,8} (each row keeps the retained lane→block
  mapping, so outputs are bit-identical by construction). Built with the
  repo's Windows pattern (`clang++ -x hip --offload-arch=gfx1151 -O3 ...`,
  TheRock toolchain); ran 30 iters, min-ms timing, full-output bit check.
- Result (397.3 MB counted once per call):

  | variant | min ms | GB/s | bit-identical |
  |---|---:|---:|---|
  | control (retained <<<248320,32>>>) | 1.701 | 233.6 | — |
  | read ceiling <<<248320,32>>> | 1.689 | 235.2 | — |
  | rows_per_cta<2> | 1.703 | 233.3 | yes (0 mismatches) |
  | rows_per_cta<4> | 1.694 | 234.6 | yes |
  | rows_per_cta<8> | 1.682 | 236.2 | yes |

  Headroom control/ceiling = **1.01×**. The retained GEMV is at the memory
  ceiling; no launch-geometry change helps. The in-engine head's extra
  ~0.9–1.3 ms over the standalone GEMV is mixer/quantize/D2H/launch work,
  all small kernels at their own scales — no kernel-level lever found.
- Decision: **NO MEANINGFUL IMPROVEMENT** — no production change (nothing to
  revert; bench kept as a tool). The head is ~10% of the AR body but is
  honest bandwidth work; the only architectural avoidance (vocab screening)
  is correctness-blocked for exact AR greedy output.
- Lessons: (1) microbench before engine work paid off — the "15× gap" was a
  trace-averaging artifact (EXP-0 below); (2) the bit-identity check made the
  rows-per-CTA variants risk-free to measure; (3) standalone min-ms can be
  optimistic vs in-engine cache/DRAM state — winners would still need an
  in-engine A/B (none here).

## EXP-0 Profiling & separation (T1–T3, no code changes)

- T1 baseline: BENCHMARK_RESULTS.md. T2 attribution + width sweep and T3
  reps separation: OPTIMIZATION_KNOWLEDGE.md (trace semantics, prefill
  attribution, head first-call artifact ≈130 ms, steady head ≈3 ms).
- Key methodology lesson: 2-sample trace averages can be dominated by a
  first-call cost — always separate with `--repetitions` before attributing
  (pp256: 2 samples → 55.16 ms head; 6 samples → 24.20 ms; decode 265–368
  samples → 2.6–3.0 ms steady).