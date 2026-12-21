# NEXT RUN BACKLOG — Qwen3.8-Flash-Next (2026-12-21 mission)

Statuses: IN PROGRESS / AWAITING VALIDATION / PROMISING-UNINVESTIGATED /
REJECTED. Every unfinished task must appear here with its exact next action.

## T1 — Establish fresh session baseline — COMPLETE (2026-12-21)

- Results recorded in BENCHMARK_RESULTS.md "Session baseline" (AR pp2048
  1619.48/1476.80, tg128 37.07/32.81; MTP pp2048 1567.55/1435.40, tg128
  58.82/63.86; logs base-ar.txt, base-mtp.txt).
- Architecture independently verified from the checkpoint GGUF header
  (shard1.meta.json); matches config.hpp on every value.
- Remaining (optional): more repetitions/depths only if an A/B comparison
  turns out noise-limited; single-rep caveat recorded.
- Next action: none for T1.

## T2 — Profile pp2048 + decode, confirm ceilings — COMPLETE (2026-12-21)

- Decode attribution DONE (graph-mode GUFO_TRACE; OPTIMIZATION_KNOWLEDGE.md
  "Decode profile"): AR body 24.7-25.2 ms/token ≈ 232 GB/s = bandwidth
  ceiling; MTP cycle 41-42 ms busy (verify-body 87%, draft cheap, idle 6%).
- Prefill LAYERS attribution DONE (T2-trace-layers-ar.utf8.txt + width sweep
  T2-wsweep-p{256,512,1024}.txt): moe 44% of pp2048 (t(w) = 3.82 ms +
  0.00363 ms/token/layer), GDN chain 28%, HC mix/combine 22%, full-attn 7%,
  head+layer47 5%. Trace semantics documented (head bucket = layer47 + head;
  w0 = overlap calibration; no layer47 bucket).
- Head question RESOLVED (T3-reps5-p256.txt): steady prefill head ≈ 3 ms;
  the 2-sample 55 ms average was a ~130 ms first-call artifact. Prefill head
  is not a bottleneck. Methodology lesson recorded in OPTIMIZATION_KNOWLEDGE.
- Next action: none for T2; experiment selection below.

## T7 — Decode/verify head GEMV (steady 2.6-3.0 ms = 10-12% AR body) — IN PROGRESS

- Q4_1 GEMV M=248320, K=2560, N=1 (`mul_mat_vec_q8<1,false,1,false,false,true>
  <<<248320, 32>>>`, mmvq.hip.cpp:758-813) at ~130-160 GB/s vs 240 ceiling.
  MTP verify head same cost per cycle (6-7%), any w ≤ 8.
- Next action: standalone microbench via tools/bench/build.sh — time the
  current launch at this shape, then try rows-per-CTA / wider-wave variants
  preserving each row's exact dot-product order (scatter variant re-associates
  the Q4_1 fma chain — forbidden without qualification). Winner → port to
  mmvq.hip.cpp, rebuild affected target, sha-oracle greedy check, bench
  pp256/2048 + tg1024 AR + MTP tg128 d0. Prize: AR tg +3-5%, MTP +2%.

## T8 — gdnproj prefill efficiency (21.7 TF/s vs sibling 32) — PROMISING-UNINVESTIGATED

- gdnproj 4.96 ms × 36 layers = 178.6 ms = 14.5% of pp2048 at ~21.7 TF/s;
  qwen4 sibling hits 32 TF/s on its gdnproj (near WMMA ceiling). If matched:
  ~57 ms/pass saved = +4.6% pp2048.
- Next action: identify the wide-prefill path for ssm_in (F16 route vs W8A8
  tiled; executor.cpp:1791-1855) and profile/measure that GEMM's achieved
  TF/s at shape 2560→10240 before touching kernels.

## T3 — Low-width prefill expert sweep (ideas 1/2) — PROMISING-UNINVESTIGATED

- See UNCONVENTIONAL_IDEAS.md 1–2. Biggest documented remaining prefill lever
  (~110 ms/pass floor). Sweep fit: moe(w) = 3.82 ms fixed + 0.00363 w; the
  fixed part is likely weight gather at/near ceiling for the bench prompt's
  skewed routing (decode-overlap experiment already lost: 9.71 serial vs
  13.78 overlapped). Validate unique-expert counts vs bytes before any
  implementation; likely at ceiling.

## T4 — Warm-turn TTFT floor (131–157 ms) — PROMISING-UNINVESTIGATED

- Dominated by the same per-pass expert floor for small deltas; serving
  relevance high. Depends on T3 findings.

## T5 — PLE layer fusion (qwen4 E5 carry-over) — PROMISING-UNINVESTIGATED

- +11 ms/prefill-pass outlier; deferred on qwen4, open here. Medium prize,
  high complexity.

## T6 — Attention epilogue rewrite (qwen4 future-op #1) — PROMISING-UNINVESTIGATED

- attnproj 19.4 vs ~35 TF/s; ~3% pp at full-attention widths. High complexity,
  sha-gated (accumulation order).