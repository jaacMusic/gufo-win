# Performance port actions — next-session handoff (2026-12-24)

Cold-start record for the upstream sweep-and-port work. The sweep verdicts and
ranked rationale live in [REVIEW-20261224.md](REVIEW-20261224.md); this file
is the *what-to-do-next* checklist so a fresh session can continue without
re-deriving anything. Super Roc's own pending items are in
[SUPERROC-HANDOFF-20261224.md](SUPERROC-HANDOFF-20261224.md) — do not duplicate
them here; this file covers the gufo upstream sweep candidates only.

## Where things stand

- Fork `main` at `e38465edf`, tree clean. Upstream swept to `3855184c`
  (209 commits since the 12-19 boundary `583dbd9b`); review clone at
  `%TEMP%\opencode\gufo-upstream` (fetch + `git show <sha>`).
- Pre-port baseline binary preserved at `build\release-baseline\gufo.exe`.
- Bench shape: `gufo bench -p 2048 -n 128 -r 2 --speculative mtp --draft-tokens 6
  --temperature 0.7 --seed 1234` on Qwen4 UD-Q4_K_XL. Recent fork reference:
  tg128 ≈ 59.6, pp2048 ≈ 2990 (LINUX-PERF-PORT port records).
- Three cheap fixes were grep-verified **absent** from the fork this session
  (#2237, #2227, #2328) — they are the safest first ports.

## Pending steps, in priority order

### Phase 0 — cheap verified fixes (one focused session)

1. **#2237 `65aebb59` — preserve reduction order across ROCm SDKs.** Upstream:
   `BlockSum<true>` ordered cross-wave sum + `Materialize(...)` accumulation in
   RmsNorm/PrepareAttention/PoolBlocks (+13/−9, 6 files). Fork target:
   `src/models/qwen38_flash_next/kernels/rocm/kernels.hip.cpp` (`BlockSum` at
   :162 is non-template; unordered call sites at :225, :591, :1361, :2841 and
   siblings). Add the ordered path the way upstream does (template parameter +
   ordered variant in the common header). Gate: existing kernel/unit tests +
   model quality suite; this changes reduction order, so do **not** demand
   bit-identity vs the old binary — verify outputs stay in quality tolerance.
2. **#2227 `e409c3f9` — dense WMMA activation staging in registers.**
   `DenseF16GEMMKernel`: replace `uint4 b_data[kBPer][4]` (fork
   `kernels.hip.cpp:7771`) with an `ext_vector_type(4)` type +
   `__builtin_bit_cast` at the load/store sites (+7/−4 upstream). Same
   arithmetic → expect bit-identity; gate with `--validate-prefill` + greedy
   identity, then A/B bench tg128/pp2048.
3. **#2328 `0b006215` — qwen27b FP16-every-prefill-pass bit-identity fix.**
   Drop the `batch < 1024` gate in `UseQwen27bFp16Prefill`
   (`src/models/qwen/hip/prefill_chunk.cpp:16,21`; live use at :101) and align
   `PrefillPassCost` pricing, so a cache-hit continuation matches cold-prefill
   arithmetic byte for byte (upstream #2300). **Verify first** whether the
   fork's continuation-v3 path can actually restore a mid-prompt checkpoint
   with a short tail; if it always re-prefills full length, downgrade to a
   watch item. This changes short-pass arithmetic Q8_1→FP16: gate on
   continuation-identity (cache-hit rows == cold-prefill rows) +
   `tests/models/qwen27b` targets. Needs Qwen3.8-27B weights
   (`docs/models/qwen3.8-27b/`).

### Phase 1 — the big perf cluster (GPU windows, one port at a time)

Work the candidates in this order; each gets its own session/commit, its own
targeted build+test, and an A/B before keeping:

1. **#2290 `730cfb41` — MTP verification/decoding on Strix Halo** (39 files,
   +2780/−649). Port slice by slice: `mtp_policy.hpp`/`mtp_sampling.hpp`
   (CPU-testable) first, then engine/kernels. Upstream ships
   `mtp_frontier_test`/`mtp_sampling_test` updates — port the tests too.
2. **#2366 `0a0b3ced` — screened verify head + calibrated drafts** (82 files).
   New files (`engine_screen.cpp`, `mask_builder.{hpp,cpp}`) map cleanly;
   `engine.cpp`/`rocm/` diverge — adapt. Note it also touches `src/ext/text.hpp`
   and ext SURFACE/NO_PROMISE markers; check the fork's ext surface before
   copying. Split into policy → head → screen commits if large.
3. **#2426 `3b20d0aa` — bit-exact prefill kernels** (31 files). Fork pp2048 is
   already competitive; measure deep contexts (8K/32K) as well as pp2048 and
   keep only on measured gain.
4. **#2250 `c9d91a33` — deep prompt-row selection without the score matrix**
   (new `kernels_select.hip.cpp` +1194). The fork already ported #1928(e)
   indexer WMMA scoring — first check what upstream's version replaced, and
   port only the delta that helps.
5. **#2277 `ee3b22d6` — in-place planar Q8_0 verify-head screen** (28 files;
   fork has `q8_planar.hpp`). Pairs naturally with #2366 — consider doing them
   in one sitting.
6. **#2274 `fba3378e` + #2275 `0c046e35` — DFlash2 reads the trunk BF16
   embedding/Q6_K head, no Q8_0 head copy.** Before porting, diff against
   mikealanni's DFlash2-tail/requantizer lineage (`12ed03f3`, `056561cf`,
   `34d25abd`, `d1c580cd` in `mikealanni/gufo`); prefer the upstream version
   since the fork tracks upstream, and record any overlap in the port note.

Gates for every Phase 1 port (LINUX-PERF-PORT): targeted test green,
bit-identity where feasible, A/B bench interleaved base→port→port→base
(`bench -p 2048 -n 128 -r 2`, spec flags above). Keep only on measured gain.
ROCm-version caveat from the Super Roc handoff: check the TheRock ROCm 10.0.0
behavior against known register-vs-scratch regressions (`build/release-rock102`
exists for cross-checks).

### Phase 2 — conditional / evaluate-only

- **Cache cluster**: evaluate #2432 `0d51e972` (keep the prompt checkpoint
  when a decode pass is cancelled) and #2479 `3855184c` (deepest-checkpoint
  RAM budget) against the fork's `gufo-text-continuation-v3` cache. #2353
  `6874701b` is N/A (no state page pool). Port only what the fork's cache
  actually needs.
- **libosmos `da157114`** (ROCm True16 codegen-bug workaround): check whether
  fork outputs are SDK-sensitive first; port the workaround only if they are.
- **Idea-only references** (no port without a matching local gap): MBufo
  `e2e11945`/`3cb68929` (attention routing), ik_llama `9014e4ac` (indexer
  topk gating), gufo open PR #2192 (IQ F16 prefill — N/A for Q4_K_XL/Q8_K_XL).

## Loose ends (need a user decision)

1. **Push / PR**: docs and ports stay local until asked. Do **not** push
   unless asked.
2. **Phase 1 scope**: the cluster is large (#2366 alone is 82 files). If a
   session runs out of GPU time, stop between commits — every ported slice is
   independently revertable.

## House rules and environment (apply to every step above)

- **ONE engine process at a time** (weights don't fit twice in the 96 GB
  carve); check `tasklist /fi "imagename eq gufo.exe"` first. git writes
  progress to stderr; `NativeCommandError` noise is harmless.
- **Model scope**: match the session's model scope. The Super Roc handoff
  restricts its own items to Qwen4-35B-A3B only (never Flash-Next weights);
  this sweep's candidates cover both Qwen4 and Flash-Next paths — validate
  against the models the session intends to serve. Model paths per
  [SUPERROC-HANDOFF-20261224.md](SUPERROC-HANDOFF-20261224.md) §1.
- **Builds**: targeted only — `cmake --build --preset gpu-test --target <t>`;
  a full build may hit pre-existing breakage (see Super Roc handoff). Measure
  with `build/release/gufo` or `build/gpu-test` per LINUX-PERF-PORT.
- **Tests**: `ctest --preset gpu-full -R <regex>`; prepend `build\gpu-test` to
  `$env:PATH` before running test exes (else `0xc0000135`).
- **Before committing C++**: `python tools/ci/check-format.py --fix` then
  re-run until PASS. **Before committing docs**: `check-docs.py`. The
  pre-commit hook runs `check-local-paths.py`.
- **Commits**: single-line Conventional Commits, author `jaacMusic`. **Never
  push unless asked.**
- **No personal paths or build logs in committed files** — use `%TEMP%` /
  `%USERPROFILE%` placeholders.
- **Preserve unrelated user work**; stage only task-owned paths.
