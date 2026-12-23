# Wide-Path Row-Invariance — Stage-2 Handoff

**Branch:** `verify-row-invariance` (off `dflash2-qwen4-35b-a3b` @ `2ab886e18`)
**Date:** 2026-12-23
**Program:** port crucible-strix-halo's wide-verify techniques to gufo, gated on
proving verify spans >8 rows bit-identical to the ≤8 decode route. crucible clone:
`%TEMP%\opencode\crucible`.

## Current state — Increments 0 + 1 COMPLETE and COMMITTED

The wide batch verify path (`ForwardBatchImpl(wide=true)`, batch.cpp:835-1311) was
**dead code**: the decode loop caps verify at `kDecodeRows=8`, so nothing ever routed
>8-row chains through it. Two increments landed (tree clean, NOT pushed):

- **Increment 0 (gates):** `172438ec0` fix(hip) Check null-safe for unregistered
  error codes; `4972c1e0d` test(qwen4) row-invariance gates —
  `batch_route_rows_test.cpp`, `mtp_audit.cpp` rows-audit harness, `gpu_probe.cpp`,
  `hc_route_ops_test.cpp` repair, CMakeLists. Proved the **batch** route row-invariant
  R=1..16 at kernel level; found the wide **solo** path diverges at R=9..16.
- **Increment 1 (fix):** `d07e5f246` fix(qwen4) — `Executor::DenseBatch`'s >8-row
  branch served the **Q8_0 original** weights while the ≤8 decode route serves the
  **Q4_1 decode copy** (Qwen4's five copy-carrying projections: ssm_in, attn_qkv,
  shexp_down, lm_head, attn_out; `GUFO_DECODE_COPY=balanced`). Q4_1 is a least-squares
  refit, so identical activations × different weights → systematically different dots
  (r0=2.25905, 100% of 248320 logits/row at R=9..16). The fix serves the Q4_1 copy in
  ≤8-row chunks when present. `8ed7db007` test(qwen4) wide-route gates.

**Increment 1 verified 6/6 gates:** rows-audit `VERIFY_ROWS: PASS` (solo-wide R=1..16
bit-exact, every row `0/0`; wide rollback R∈{9,16}×keep{1,8,9,16} all exact; batch
T=1..16 exact), `batch_route_rows_test`, `snapshot_test` (round trips exact=1),
`dflash2_check.py` 9/9 greedy, ctest 4/4 (dflash2_metadata/policy/ops, batch_route),
`check-format.py` PASS (658 files).

**Net:** the wide path is now **proven bit-identical to the serial decode route** at
every width R=1..16 with correct segment-aware Rollback — but is **still DEAD in
production** (verify caps at `kDecodeRows=8`; the decode loop never routes >8-row
chains through it).

### The fix (reference)

`batch.cpp` `Executor::DenseBatch` >8-row Q8_0 branch:
`use_copy = (w.decode_data != nullptr && w.decode_type == core::GgmlType::kQ4_1)`; the
`project` lambda serves `qfn_mmq_q4_1_dense_vec_preq(w.decode_data,…)` in ≤8-row chunks
when `use_copy`, else unchanged `qfn_mmq_q8_0_dense_vec_preq(w.data,…)`. The q4_1 GEMV
caps at 8 tokens/launch (`mul_mat_vec_q4_1_dispatch`, mmvq.hip.cpp:784). The
320×10240 and cols-2560 special cases are hardened ≤8 under a copy (defensive-only —
Qwen4 never hits them with a copy, so untested). ≤8 delegation, non-Q8 `SmallGemm`,
no-copy/F16, serial/prefill/graphs untouched. `executor.hpp` adds the public
`ForwardWide` wrapper (inline, calls `ForwardBatchImpl(wide=true)`).

## Stage-2 — NEXT (the payoff; ~3-5 days; GO/NO-GO)

Wire the wide solo path into the decode loop so >8-row chains verify through the now
bit-exact wide path, then **MEASURE real speed before committing to the full unlock**.

**Why it pays (crucible's numbers, UNPROVEN for gufo):** enables wide copy spans
(7→11→15), DFlash2 burst widening (B=8→16), packed verify-cap scaling with concurrency.
crucible reports **+19-25% copy/edit**, **+4-6% DFlash2 burst**, **+9-30% high-C packed**
— but gufo's wide path has **never run in production**; segment-state copies + eager
execution may cost more than modeled.

**GO/NO-GO FIRST:** prototype minimal solo >8 wiring + benchmark copy-heavy vs the 8-row
cap. If the segmented wide path doesn't pay (kernel cost ≥ saved verify passes), STOP —
the Increment-1 fix stays as dead-code correctness insurance.

**Wiring points** (audit §6.3 + `%TEMP%\opencode\increment1-localization.md`):
- Route solo >8-row chains through `ForwardWide`: `engine.cpp` `DecodeStep`/
  `DecodeBatchImpl` (~:2311-2497 wave loop; chain cap in `PrepareDecode` ~:1601-1604).
- Raise caps: `kDecodeRows` (executor.hpp:282), `max_speculative` (executor.cpp:483-487),
  `PrepareDecode` chain cap (engine.cpp:1601-1604).
- Adaptive copy-depth policy: crucible `CopySpan` analog
  (`%TEMP%\opencode\crucible\engine\runtime\spec_span.h:52-84`: base 7, +4 per
  fully-accepted copy once a consecutive-accepted budget is met, reset to base on any
  miss, cap 15; **wide spans SOLO-only — packed multi-session spans stay ≤8 rows each**).
- Segment-aware Rollback already exists (`wide_segments_`, executor.cpp:4851-4877) —
  proven exact in Increment 1.

**Gates for any Stage-2 work:** `session_test` batch-vs-serial 9..16 rows;
`dflash2_check.py`-style greedy equivalence (9/9); `snapshot_test` segment rollback;
rows-audit `VERIFY_ROWS: PASS`; **plus the real wide-path speed benchmark** (the
go/no-go number).

## Environment

- Host: Windows 11, AMD Strix Halo gfx1151 (Radeon 8060S), 128 GB unified (~96 GB GPU
  dedicated carve). Windows sees only ~32 GB of it; `host_available_mib~23000` is
  **NORMAL** (model weights live in the carve, not host RAM).
- Toolchain: clang++/HIP gfx1151 + vcpkg (see `docs/WINDOWS-DEV.md` for the pinned
  layout). Build dir `build/gpu-test` (RelWithDebInfo, assertions).
  PATH prefix for any gufo/gpu_probe run:
  `build\gpu-test;<toolchain>\bin;<vcpkg>\installed\x64-windows\bin`.
- **Targeted builds only** — a full `cmake --build` is blocked by two PRE-EXISTING
  HEAD-broken test targets unrelated to this work (`ssm_ops_test.cpp`, and historically
  `hc_route_ops_test.cpp` — the latter was repaired in Increment 0).
  Build e.g. `cmake --build build/gpu-test --target qwen38_flash_next_gpu_probe`.
- **ONE engine process at a time** (a second gufo/gpu_probe fails to load — weights do
  not fit twice). Check `tasklist /fi "imagename eq gufo.exe"`.
- Models (Qwen4-35B-A3B ONLY):
  - target `%USERPROFILE%\models\qwen4-35b-a3b\UD-Q4_K_XL\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`
    (+ shard 2)
  - MTP sidecar `%USERPROFILE%\models\qwen4-35b-a3b\MTP\mtp-Qwen4-35B-A3B-Q5_K.gguf`
  - DFlash2 drafter `%USERPROFILE%\models\qwen4-35b-a3b-dflash2\Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf`

### MISSION SCOPE (hard constraint)

**Qwen4-35B-A3B ONLY.** NEVER load, benchmark, or test **Qwen3.8-Flash-Next** weights —
a prior subagent violated this by running gpu_probe against Flash-Next; the run was
aborted and re-done on Qwen4. The shared engine directory
`src/models/qwen38_flash_next/` **IS** the Qwen4 path (the `qwen4exp` GGUF arch is
shared) — reading/editing it is correct and in scope; loading Flash-Next weights is not.

## Key references

- Audit + increment plan: `%TEMP%\opencode\verify-row-invariance-audit.md` (§6.3).
- Results/logs: `%TEMP%\opencode\increment0-results.md`, `increment1-localization.md`,
  `increment2-results.md`, `rows-audit-stage1.log`, `dflash2-check-regate.log`.
  (These are in `%TEMP%` — volatile; the essentials are summarized above.)
- crucible reference files: `engine/runtime/spec_span.h` (CopySpan), `draft_accept.h`
  (DFlashBurstState), `pass_rows.h`/`verify_dispatch.h` (exact-R dispatch),
  `batch_spec_forward.h` (MtpSpans, side buffers), `engine.hip:930-1121` (overlap,
  MtpChainGpu, draft lead).
- Mission progress: `docs/models/qwen4-35b-a3b/DFLASH2_QWEN4_35B_A3B_PROGRESS.md`;
  experiments: `docs/models/qwen4-35b-a3b/EXPERIMENTS.md`; DFlash2: `DFLASH2.md`.
- crucible transfer study (why these techniques): `EXPERIMENTS.md` top entry
  "Crucible speculative-decoding transfer study". Negative results to AVOID porting:
  tree verification (acceptance up but tok/s DOWN on this hardware), k1=N/sync
  draft-chain variants (no gain), BF16 PLE ngram table (~neutral).

## Conventions

- Conventional Commits, single-line message.
- Author `jaacMusic <juan.avila97@gmail.com>` (repo-local git config).
- Hook `check-local-paths.py` blocks personal machine paths in committed files — use
  `%USERPROFILE%` / `C:\dev` placeholders (the `docs/WINDOWS-DEV.md` convention).
- Do **NOT** push unasked.

## Branch history

```
9e7198773 (main)
  → … → 2ab886e18  test(qwen4): speculative depth probe + crucible transfer study
       (on dflash2-qwen4-35b-a3b)
  → 172438ec0  fix(hip): keep Check null-safe for unregistered error codes   [Inc0]
  → 4972c1e0d  test(qwen4): add row-invariance gates for batch verify routes  [Inc0]
  → d07e5f246  fix(qwen4): serve the Q4_1 decode copy in wide batch-route projections [Inc1]
  → 8ed7db007  test(qwen4): extend row-invariance gates to the wide batch route [Inc1]
```

Tree clean, not pushed. **Next action: Stage-2 GO/NO-GO measurement (above).**