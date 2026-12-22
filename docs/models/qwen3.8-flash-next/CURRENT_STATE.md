# CURRENT STATE — Qwen3.8-Flash-Next optimization mission (2026-12-21)

Mission window: 2026-12-21 ~16:00 → 2026-12-22 ~02:00 local (10 h max).
Objective: greatest defensible performance improvement, measured, preserved,
documented. Working record lives in this directory (mission files below);
published tables remain BENCHMARKS.md / EXPERIMENTS.md / QUALITY.md.

## Git state

- Branch `main`, HEAD `f46e037f1` + this docs commit (EXP-2/T8 closure, T9
  next — 2026-12-21). Prior: `f46e037f1` (EXP-1 head GEMV at ceiling + bench
  tool), `0f50b1230` (prefill attribution), `bb511ed3a` (mission baseline),
  `4515d0b46` (qwen4 E17).
- Uncommitted user WIP present at session start — DO NOT TOUCH or commit:
  `docs/models/qwen4-35b-a3b/EXPERIMENTS.md` (M), `fetch-qwen4-35b.ps1` (M),
  `gufo-desk/*` (M/??), `tools/serving/ttft-probe/probe-turn.ps1` (M),
  `docs/models/qwen4-35b-a3b/TTFT-ANATOMY.md` (??), `gufo-desk/build.bat`,
  `gufo-desk/fonts/`, `gufo-desk/tools_instantiate_outfit.py`,
  `gufo-desk/verify_gdi_font.go`.
- Build: `build/release/gufo.exe` built 2026-12-21 10:00, includes HEAD engine
  code (last src change 08:53 = `79385e480`, flash-next-neutral for this model).
- Mission binaries/logs: `%TEMP%\opencode\flashnext-mission\`.

## Machine (verified this session)

- AMD Strix Halo gfx1151 (Radeon 8060S), Windows 11.
- Windows-visible RAM: 31.65 GiB (systeminfo 32,407 MB); pagefile fixed
  125 GiB (commit limit ~157 GiB).
- **GPU device memory reported by the engine: 113,564 MiB (~110.9 GiB)**
  (`gpu_device_total_mib` in serve log). The model lives in GPU device memory,
  not the Windows-visible pool. One engine at a time (model does not fit twice).
- HIP toolchain `C:\dev\therock` (placeholder for this box's install root),
  vcpkg `C:\vcpkg`; `build\release` is
  self-contained (42 DLLs incl. amdhip64_7, rocblas); gufo.exe launches clean.
- Prior qwen4-35b-a3b mission (same executor family) ran here today with full
  results: `docs/models/qwen4-35b-a3b/FINAL-REPORT-20261221.md`.

## Model (verified against code + checkpoint, not assumed)

Qwen3.8-Flash-Next, `qwen4exp` GGUF family; engine `src/models/qwen38_flash_next`;
shares the executor profile with Qwen4-35B-A3B. Verified from `config.hpp`
(every value read from the file; comments carry the qualified artifact's values):

- 48 trunk layers (+1 MTP block); hidden 2560; vocab 248,320; context 262,144.
- Hyper-connections: 4 parallel residual streams, low-rank 320 (HcDim 10240).
- Hybrid attention: full gated GQA every 4th layer (12 layers) — 24 Q heads /
  2 KV heads / head_dim 256 / RoPE dim 64 / theta 1e7; other 36 layers are
  Gated DeltaNet linear attention (conv kernel 4, K heads 16 × 128, V heads
  48 × 128, inner 6144).
- QSA indexer on full-attention layers: 4 indexer heads × 128, top-k 2048
  tokens, compress ratio 4.
- MoE: 512 routed experts, top-10 + 1 always-on shared expert, expert_ff 640,
  shared_expert_ff 640.
- PLE n-gram hash embedding (bigram+trigram, 8+8 heads × 160) on one linear
  layer; MTP `nextn` draft block (full attention, shared vocab weights).
- Checkpoint: local `qwen38-flash-next-v31` (Dynamic v3.1 repack of `38bb39ee`,
  revision `d9620119`): UD-Q4_K_XL 4 shards (107.1 GB on disk) + shared-Q8_0
  MTP (2.6 GB) + mmproj-BF16 (0.85 GB). Identities:
  `artifacts/model-identities.json`.

## Baseline

- Published tables (docs BENCHMARKS.md) are from Sept–Nov 2026 on a 128 GB
  board and predate the Dec-16/18 shared-executor perf batch (Q6_K experts,
  WMMA scorer, router fusion, ProposalSupport/grid swaps, +3.1% MTP decode) —
  treat as historical, not current.
- Fresh baseline on this box: RECORDED in BENCHMARK_RESULTS.md (2026-12-21):
  AR pp2048 1619.48 (d0) / 1476.80 (d16384), tg128 37.07 / 32.81; MTP pp2048
  1567.55 / 1435.40, tg128 58.82 / 63.86. Single rep, greedy, early-turn-end
  caveat recorded. Architecture verified from the checkpoint GGUF header.

## Known bottlenecks (measured this session; OPTIMIZATION_KNOWLEDGE.md has detail)

1. **Prefill (pp2048, 1233 ms/pass)**: MoE 44% (t(w) = 3.82 ms fixed +
   0.00363 ms/token/layer; fixed part likely gather at/near ceiling for skewed
   bench routing — T3), GDN chain 28% (gdnproj 34.6 TF/s ≥ sibling ceiling —
   T8 CLOSED EXP-2; gdnout 31.7 TF/s), HC mix/combine 22% (small skinny
   GEMMs, launch-bound; fusion = project-scale), full-attn 7% (attnproj
   ~18 TF/s, epilogue-locked per qwen4 E4), head+layer47 5% (steady head
   ≈ 3 ms — resolved, T3 artifact; GEMV at 1.01× ceiling — EXP-1), PLE
   layer01 +12 ms.
2. **Decode AR (24.7–25.2 ms/token)**: bandwidth-bound overall (~232 GB/s),
   but the steady head complex is 2.6–3.0 ms (10–12%) at only ~55–70% of
   ceiling — T7. ph-moe w1 = 7.68 ms/token (28%) at 183 GB/s (76% ceiling).
3. **MTP cycle (41.4–42.5 ms)**: verify-body 87% busy; idle 2.4–2.7 ms/cycle
   (6%), largest host item prefix-end→body ~0.8–0.95 ms.
4. Fixed ~110–114 ms per prefill pass at low width (TTFT-WARM-PATH.md) — the
   same MoE fixed term; see T3.

## Active experiment

**T10-v2 running** (serve flag A/B, 4 configs × 2 rounds, background shell
sh_29b662d4e001AYQ5Dyi3KD0Aoi, started ~20:47, ETA ~20:57). GPU occupied by
the A/B's own serve processes (one at a time, script-guarded). T9 CLOSED
read-only (EXP-3: PLE cost ~2%, fixes constrained; no change). T8 CLOSED
(EXP-2). Research persisted (UNCONVENTIONAL_IDEAS #7–14).

## Next concrete actions

1. Read T10-v2 results → per-config means across rounds; decide flags
   (consistent gain + identical greedy text); write EXP-4 result, update
   report §3, commit.
2. T11 (backlog): prefill chunk-tail split (112-tok prompt → 107+5 two
   passes; tail pays ~110–130 ms fixed) — read scheduler chunk sizing.
3. T12 (backlog): graph-launch-count instrumentation for the MTP idle gap
   (ROCm/rocm-systems#10834 carry-over).
4. Final report fill-in (§1, §3, §4, §10, §11) + window-end handoff (~02:00).