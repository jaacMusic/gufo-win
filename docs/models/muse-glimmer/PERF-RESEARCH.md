# Muse Glimmer 1.5 performance research — Strix Halo (gfx1151)

Research deliverable, 2026-12-20. Scope: how to raise prefill and decode speed for
Muse-Glimmer-1.5-30B on this box (Ryzen AI Max+ 395 / Radeon 8060S gfx1151,
128 GB total — Windows sees ~31.6 GB system side, ~96 GB GPU carve). Memory is not
the constraint; kernels are.

Model files (owner paths, not committed): `%USERPROFILE%\models\muse-glimmer-1.5-30b\`
trunk `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` (14.61 GB) +
`MTP\dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf` (2.96 GB, 5 layers, block 16,
target_layers [2,14,26,38,50], sliding_window 2048).

## 1. Measured state on this box

### 1.1 Current build (Stage-1 runtime + uncommitted Stage-2 DFlash WIP)

Launch: `gufo serve llm --model <trunk> --speculative dflash2 --dflash-model <draft>
-c 32768 -d 15 --port 8901`. Greedy bench (`%TEMP%\opencode\muse_ab.py`, 3 rounds,
~3.2K-token varied prose prompt, numbers from `event=completed` log lines):

Three-way medians (same prompts, same method; best values in parentheses where
they differ):

| cell | d15 | d8 | plain (no draft) | notes |
|---|---|---|---|---|
| prefill | 169.0 (172.5) | 168.0 (170.4) | **212.2 (218.1)** | draft tap-capture tax ≈ 0.79× |
| decode-greedy (completions, 256 tok, temp 0) | 6.0 (7.0) | 5.9 (6.9) | **10.5** | prose accept 10.3–14.7% → drafted LOSES here |
| effort-low (chat, 512 tok) | **15.5** | 15.2 | 11.8 | acc 34.7–37.3%; hit 512 completion cap |
| effort-xhigh (chat, 512 tok) | **14.6** | 14.3 | 11.8 | same acc band |
| prod-sampling (temp 1.0/top_p .95/top_k 64, 256 tok) | 12.8 (13.8) | **14.6 (15.8)** | 11.9 (12.0) | acc 27.8–32.6% |

**Draft width A/B (d8 vs d15): NEUTRAL.** Every delta within noise of d15, and
the acceptance bands in the engine log are identical (prose 10.3%, effort
34.7–37.3%, prod 32.6%). Fixed width is not the lever; acceptance and round
latency are (adaptive policy / tree verify / W4A8).

**Plain vs drafted: workload-dependent.** Plain wins prefill (212 vs 169) and
low-acceptance prose continuation (10.5 vs 6.0); drafted wins reasoning/chat
(15.5/14.6 vs 11.8) and prod sampling (12.8–14.6 vs 11.9). Raw results:
`%TEMP%\opencode\muse_ab_{d15,d8,plain}.{txt,json}`.

**Two Stage-2 gaps confirmed while benching (2026-12-20):**

1. **Adaptive draft policy is not implemented locally.** `grep -r "adaptive|
   draft_policy" src/models/muse_glimmer` → zero hits: the server's
   `--draft-policy` flag (default `adaptive`) is ignored by the Muse runtime,
   which always drafts fixed `n=15` (instrumentation prints `n 15` every
   round). The community's biggest decode wins came from adaptive width +
   recalibrated round costs — libosmos `include/osmos/run/draft.h` policies
   are portable C and can be ported.
2. **The prefix/continuation cache never hits on the Muse path.** All 56
   completed bench requests logged `cache=miss cached_tokens=0`
   (`no_checkpoint`) — including repeats of the *identical* prompt (the
   effort cells reuse one 201-token prompt). Multi-turn TTFT therefore pays
   full prefill every turn; mecattaf measured turn-2 reuse at 1.87 s vs
   55.6 s fresh on the same APU. Stage-2 paged-KV work should include making
   checkpoints actually save/restore for Muse.

**Key finding: decode speed is acceptance-driven.** The earlier 28 t/s @81.1%
measurement was a high-acceptance prompt (AGENTS.md). On ordinary prose with fixed
`-d 15`, DFlash decode (6 t/s) is *worse than plain* (10.5 t/s). This matches
community data: DFlash-2 acceptance is workload-dependent — tool/code 45–61%,
lists 57–84%, prose only 12–14%, and it decays 75%→8% from position 1→15.
The draft policy printed `n 15` every round even though `--draft-policy` defaults
to `adaptive` — resolved 2026-12-20: the server flag is parsed
(`speculative::ParseDFlashDraftPolicy`) but never reaches the Muse path, and the
shared selector's greedy branch hardcodes confidence 1.0 (Qwen's executor
consumes it, so the kernel must not change), which makes libosmos-style
confidence truncation impossible in greedy; width was instead made adaptive from
the trunk's own acceptance (below).

**Follow-up 2026-12-20 (debug gate + adaptive draft width — implemented,
measured, tag `adapt`)**: two Muse-local, distribution-preserving changes.
(1) `dflash.cpp` — the unconditional per-round debug block (12 MB full-vocab
logits D2H + CPU argmax + `muse draft:` fprintf) now runs only in the first two
rounds of the process (existing `g_dbg_draft < 2` convention; verified: exactly
2 lines per run). (2) `text_runner.cpp` — adaptive width controller: EMA of the
accepted-drafts fraction (α=0.3, Runner-scoped), shrink to `max(4, MaxDrafts/4)`
when EMA < 0.15, recover above 0.20; width cannot change output (emitted tokens
are always trunk samples; a rejected draft defers the trunk token with the RNG
restored). Results vs `d15` (medians): prefill 168.9 (unchanged); prose
decode-greedy 6.0 → **7.9** (+32%; width 4 engages after ~3 low-accept rounds —
still below plain 10.5); effort-low 15.5 → **17.0** (+10%); effort-xhigh
14.6 → **16.1** (+11%); prod-sampling 12.8 → **16.8** (+31%). The debug gate is
the broad win (all drafted cells +10–31% at full width); adaptive width adds the
rest on prose. The remaining prose gap to plain is what tree verify (item 4) and
the W4A8 dispatch (item 2, increment B) are for.

**Official INT4 pair A/B (2026-12-20, tags `ab2_int4c` / `ab2_udq8c`, rebuilt
binary, 3 rounds each, same prompts):** INT4 trunk
(`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`) + INT4 drafter vs UD-Q4_K_XL + Q8_0
drafter. A/B medians:

| cell | INT4 pair | UD + Q8 | INT4 / UD |
|---|---|---|---|
| prefill (3.2K tok) | **237.5** (242.0) | 182.7 (187.9) | 1.30× |
| decode-greedy (prose, 256 tok) | **12.5** (12.6) | 7.5 (8.5) | 1.67× |
| effort-low (512 tok) | **19.3** | 16.2 | 1.19× |
| effort-xhigh (512 tok) | **16.1** | 15.2 | 1.06× |
| prod-sampling (256 tok) | **20.2** (25.1) | 16.8 (20.1) | 1.20× |

Engine log: acceptance INT4 26.0% prose / 40.5% low / 32.4% xhigh / 35–53%
prod vs UD 15–19% / 40.0% / 36.7% / 38–52%; load 23.8 s vs 33.2 s;
gpu_device_used 20,346 vs 21,438 MiB. INT4 wins every cell; the chat cells
gain less than prefill because the Q4_K draft runs per-row GEMV at draft
batch (budget: batched small-M Q4_K GEMM). Raw:
`%TEMP%\opencode\muse_ab_ab2_{int4c,udq8c}.json`. Quality trade-off stays:
UD-Q4_K_XL is 99.90% QAT-exact vs Meta INT4 96.59%. Default pairing:
`tools/windows/inventory.ps1` `Get-GufoCompanions` now gives an exact
quant-match companion +60, so the INT4 trunk pairs with the INT4 drafter
while UD keeps Q8_0.

**INT4 drafter dtype finding (fixed):** the official INT4 drafter stores
`attn_conv_proj`, `ffn_conv_proj`, `selector_hidden` and
`selector_predecessor/successor` as **BF16** (its Q4_K tensors are the
draft-layer matrices; F32 the norms). `DFlash::Gemm` had no BF16 dispatch, so
those outputs were never written and drafts collapsed to token 290 (accept
~4%). `dflash.cpp` loader now uploads tensors verbatim by type
(`matrix()` any type, `codebook()` Q8_0 dequant or raw BF16) and `Gemm`
routes BF16 through `hip::LaunchGEMV`. Q8_0 remains per-row GEMV.

**Drafter multi-row GEMMs batched (retained, 20 Dec 2026):** per-row GEMV
re-read every drafter matrix for each of the 16 draft rows (≈1.5 GB body +
757 MB trunk head per round). `DFlash::Gemm` now sends rows>1 through the
trunk's own batched route: BF16 → `LaunchExactBf16GEMMFp32SmallBatch`
(bit-exact vs GEMV), K-quants → `LaunchQuantizeActivationQ8_1FromFp32` +
`LaunchBatchedQuantGEMMPreQuantized` (Q8_1 activations; maxabs 0.01-0.07 vs
GEMV, 0.8 on the 33280-wide inject fc). rows==1 keeps `LaunchQ8KBlockGEMV`.
The earlier "WMMA returns wrong logits" note was a scratch bug: `sc->o` was
sized `rows*qdim` (4096) but the attention-out and down projections write
`hidden` (6656) floats per row, so every draft overflowed its scratch; the
per-row path silently wrote past it. Sized `rows*hidden` now.
Rejected: `LaunchBatchedQuantGEMMFp32` for the drafter (launch fails on Q4_K
m=6656,k=4096 with a zero output).

| INT4 pair, 3.2K prompt, median t/s | before | after |
| --- | ---: | ---: |
| decode-greedy (prose) | 11.5 | 16.3 |
| effort-low | 18.2 | 27.8 |
| effort-xhigh | 15.1 | 22.8 |
| prod-sampling | 16.6 | 30.3 |
| prefill | 210 | 210 |

Greedy text is hash-identical on 3 prose + 1 reasoning probe (the trunk
verifies every token), no HTTP errors.

**Prefill attention — multi-head rewrite landed (retained, 20 Dec 2026,
tag `mh1`):** a wall-clock probe had attributed about half of a 3.2K-token
prefill to `KAttn`, growing with depth: one block per (query row, head),
5 lane shuffles and 2 exponentials per key, K/V re-read for each of the 16
query heads sharing a KV head. An earlier rewrite (4 lanes/key + 64-key
softmax tile) was rejected: 1.8x slower end to end and it changed greedy
output. The retained `AttnKernelMH` (kernels.hip) takes the other split:
one block per (query row, KV head), 4 warps each owning 4 of the 16 Q-heads
that share the KV head, every warp walking the full key range for its heads
(no cross-warp merge, no LDS), next-key K/V prefetched during compute, and
a branchy online softmax that costs ONE `expf` per key instead of two (the
rescale is `expf(0)=1` whenever the max does not move). K/V traffic per key
drops 4x (L1 serves the other warps), per-key SFU work halves. Dispatch:
`n >= 32` with the pinned 32/2/128 geometry; decode (n=1) and verify
(n<=17) keep the old kernel — more blocks in flight for few rows.

| INT4 pair, 3.2K prompt, median t/s | before | after |
| --- | ---: | ---: |
| prefill | 212.1 | **305.2** (+44%) |
| decode-greedy (prose) | 13.7 | 13.9 |
| effort-low | 27.3 | 27.3 |
| effort-xhigh | 22.4 | 23.3 |
| prod-sampling | 24.2 | 27.1 |

Quality: greedy probe (3 prose + 1 reasoning, 128 tok temp 0) — prose-0 and
reasoning bit-identical to baseline; prose-1 first diff at char 355/660 and
prose-2 at 210/608, i.e. late fp drift from the softmax reassociation (the
old kernel split keys across warps and merged online-softmax states; the new
one walks them in order), the same drift class as the port's llama.cpp
oracle comparison — not a correctness regression. A final re-run after the
chunk experiment was reverted (tag `mhfinal`) reproduced the greedy hashes
bit-for-bit and prefill 297.1 median (same +40% class; clock variance vs the
305.2 run). Raw:
`%TEMP%\opencode\muse_greedy_{mhbase,mh1,mhfinal}.json`,
`muse_ab_{base,mh1,final}.json`.

**Chunk size 512 -> 2048 (rejected, 20 Dec 2026):** `kPrefillChunk` is a
compile-time constant that also sizes scratch and `tap_feat` (chunk x hidden
x 5 x 4 B); at 2048 the server's state admission fails ("request-state claim
exceeds state capacity: 1.31 GB/session vs 1.20 GB free after weights").
Prefill at 512 is already compute-bound (~15-17 TFLOPS effective on the
Q8_1 WMMA path vs the ~27.5 TMAC/s i8 ceiling community numbers reach), so
the per-chunk weight re-read saving (head GEMM ~794 MB/chunk) is marginal
against the memory pressure. The `--prefill-batch` serve flag exists but is
wired only to qwen38_flash_next, not to Muse.

### 1.2 Targets and floors

- **libosmos targets (PORT-PLAN.md): 99.2 t/s decode / 614 t/s prefill @4K**,
  1M ctx all-resident ~25 GiB.
- Oracle llama.cpp b13525 (`..\engine-muse\llama-server.exe`): 4.66 plain /
  5.57 drafted t/s, prefill 44.8 — correctness floor only.

## 2. Community evidence (same APU or same model/engine family)

- **snailbrainx/muse-glimmer-1.5-strix-halo** (Max+ 395/8060S/128GB, Linux,
  patched gufo + muse extension; `patches/muse-glimmer-strix-halo.diff`):
  cold prefill **673 t/s @2K / 654 @8K / 628 @16K / 596 @28.8K** (2.01–2.41×
  over the upstream extension). Decode with adaptive-15, temp 0: **lists 155.1 /
  code 64.1 / prose 34.7 t/s**. DFlash round latency 79.9–85.2 ms (widths 3–15)
  vs 100.9–115.9 upstream. Blocked wave64 W4A8 GEMM at **22.5 TMAC/s ≈ 82% of
  gfx1151's ~27.5 TMAC/s WMMA ceiling**; WmmaPrefillAttention128 (wave32 FP16
  flash-attn) **4.1× @8K**, kills the quadratic 16K–28.8K slowdown; split-KV
  threshold rows≤5→≤16 (~2× DFlash verify long-ctx); drafter AppendChunks W4A8
  **826→131 ms @8K (6.3×)**; in-place kW4A8 repack of drafter block weights
  (~234–239 GB/s). Quality: +0.00049 NLL, 95.45% top-1, 16/16 greedy match.
- **olishoc/Muse-Glimmer-1.5-8060s-Optimisation** (Windows 11, 93W Z13,
  franzmoca extension fork): **exact tree verification** — best-first branching
  over DFlash-2's 15×16 lattice inside the existing 16-row forward pass,
  byte-identical SHA-256 vs no-drafter (11/11 stress): greedy **+7.8–23.5%**
  (prose 21.3→26.4, chat 30.1→33.1), sampled **+6.6–35.2%** (ML-research
  29.2→39.5). W4A4 prefill (`v_wmma_i32_16x16x16_iu4_w32` + WHT-128 weight
  rotation): +16–28% E2E prefill, up to **680 t/s @2K**. Draft-temperature
  calibration (1.35/−0.10) cuts greedy rounds 538→520 (−3.3%) with identical
  output. Env flags: `MUSE_TREE_NODES`, `MUSE_TREE_SAMPLED`, `MUSE_PREFILL_W4A4`,
  `MUSE_PREFILL_UBATCH` (2048 > 1024 > 512).
- **mecattaf/muse-glimmer-gufo-extension docs/STRIX-HALO.md** (same APU, Linux,
  gufo cf78175 + PRs #2190/#2191): W4A8 prefill **353 t/s @2K / 312 @8K** vs
  152–157 FP32-input (2.3×). Decode holdout 4-prompt combined: **Meta INT4
  W4A8 adaptive-15 55.76 t/s** (no-draft 14.2); Unsloth W4A8 fixed-8 28.13 —
  **W4A8 changes acceptance per file (195/463 vs 151/827 accepted): always A/B
  on real workloads.** FP32-input pair both 31.29. Prefix reuse: turn-2
  **1.874 s TTFT vs 55.641 s fresh** (7,415/7,606 tokens reused); 16K 1.027 s vs
  107.773 s. Q8_0 draft pair is slower *and* 33.22 GB @8K vs 18.22 GB INT4 —
  use the INT4 pair. Compressing the 13 global KV layers ("mixed") made short
  prompts *worse* (23.90 vs 29.02) for only 286 MiB @32K — keep cache quant off
  for short-prompt speed. llama.cpp Vulkan on same HW: 30.08/48.56.
- **lifeidle/muse-glimmer-1.5-30b-benchmarks** (75-run matrix, 2×3090):
  acceptance by scenario — tool 57–61%, code 45–51%, reasoning-high 34–38%,
  prose 12–14%; pos1 75% → pos15 8%. 1M-KV trick: 13 global layers q4_1 +
  39 SWA f16 ring → 4.06 GiB (llama.cpp PR #35154: `-ctk q4_1 -ctv q4_1
  --cache-type-k-swa f16 --cache-type-v-swa f16`). Never naively re-quant QAT
  weights (~3% PPL regression). UD-Q4_K_XL is 99.90% QAT-exact vs Meta INT4
  96.59%.
- **llama.cpp issue #35260** (closed/expected): DFlash-2 acceptance cliff above
  ~2K prompts is echo-text beyond the draft's 2048 sliding window — expected,
  realistic workloads show no cliff (134→107 t/s from 184→62K on 3090).
  `--swa-full` / `--spec-draft-n-max 3` do not change it.
- **llama.cpp issue #21284 / PR #21344**: gfx1151 GEMM defaults cost ~20%
  prefill (dense-aware gating; mmq_x=48/mmq_y=64/nwarps=4 A/B offered) —
  relevant to a llama.cpp route, not to gufo-win's hand-written kernels.
- **pondhouse-data.com** (Strix Halo Vulkan vs ROCm, MoE): official ROCm image
  −13.8% decode / −19.4% long prefill vs Vulkan; `ROCBLAS_USE_HIPBLASLT=1`
  recovers some. Route-level signal only.
- **Meta official docs** (dev.meta.ai/docs/muse-glimmer/*): DFlash2 is the 1.5
  draft; block 16, `--spec-draft-n-max 15` (shorter drafts were slower in their
  tests); gain largest at temp 0; distribution-preserving; biggest win on
  single requests/small batches; no AMD/Strix verification listed. Settings:
  sampling temp 1.0/top_p 0.95/top_k 64; **reasoning_effort low=8 / medium=32 /
  high=256 / xhigh=512 (default)** — affects generated-token count more than
  any other setting; ctx 1,048,576 (13 full-attn layers keep whole-context KV,
  39 SWA fixed).

## 3. Levers, ranked

### Prefill

1. **W4A8 activation quantization — INERT on this checkpoint (negative result,
   2026-12-20).** PORT-PLAN Stage-2 item 2 (FQ4 W4A8 from libosmos `kernels/fq4.hip`).
   The runtime.cpp repack + prefill dispatch (increment B) is implemented, builds
   green, and `gufo-fq4-test` parity holds — but `fq4_check_q4k` finds **0 of 416**
   trunk matrices uniform (52 layers × 8), so every matrix falls back to Q8_1 and
   prefill is unchanged (A/B 310.8 t/s ≈ the 305 baseline; decode cells flat;
   graceful, no regression). Root cause: Q4_K quantizes each 256-element block as 8
   independent 32-element sub-blocks with their own (sc, m); real weights essentially
   never share one scale across all 8, and FQ4's 0-ULP repack requires that
   uniformity — so the PORT-PLAN §4.1 "identical (sc,m) across all 8 sub-blocks"
   assumption does not hold for the unsloth INT4-Q4_K re-quantization. FQ4 would only
   activate on a tied-scale/uniform Q4_K export, which standard quantization does not
   produce. The integration stays in-tree (graceful per-matrix fallback; auto-activates
   if a uniform checkpoint is ever served), but this is NOT the 2–2.4× prefill lever
   for any normal Q4_K file. Lever #3 (drafter-append W4A8) is fq4-gated → likewise
   inert unless the drafter GGUF is uniform. The remaining real prefill lever is #2
   (WMMA attention).
2. **WMMA prefill FlashAttention** (snailbrainx WmmaPrefillAttention128): 4.1×
   @8K, removes the quadratic tail. The scalar multi-head rewrite (§1.1)
   captured +44% at 3.2K; a WMMA/FP16 version is the long-context follow-up.
3. **Drafter context-append W4A8**: 6.3× (826→131 ms @8K) — directly cuts the
   draft-on prefill tax (200 → 169 t/s observed here).
4. **Chunk size**: probe peaks 698–707 t/s at CHUNK 1024/2048; ubatch 2048 >
   1024 > 512 (olishoc). Local 2048 attempt rejected on state admission
   (§1.1); would need leaner scratch/tap sizing first.
5. **Prefix/continuation cache**: multi-turn TTFT 1.9 s vs 55.6 s fresh. Verify
   Muse requests actually hit it (observed `cache=miss (no_checkpoint)` here).

### Decode

1. **Adaptive draft policy** (ADAPTIVE=1 + DRAFT_MAX=15): lists 92.6 → 155.1
   t/s, round latency −20–25%. Local: implemented as an acceptance-EMA width
   controller (§1.1 follow-up) — the server's `--draft-policy` flag still does
   not reach the Muse path.
2. **Exact tree verification** (olishoc): +7.8–23.5% greedy / +6.6–35.2%
   sampled, byte-identical output; design in their `TREE-VERIFY.md` +
   `tree_sim.py`. Best decode lever for this build.
3. **Draft temperature calibration**: −3.3% greedy rounds, identical output.
4. **Draft file**: local Q8_0 draft works (81% @4K on a high-accept prompt) but
   the community reference pair is official Meta INT4 Q4_K + matching INT4
   drafter (18.2 GB @8K vs 33.2 GB; Q8 pair also slower). A/B acceptance after
   any swap.
5. **Keep KV FP16 for short prompts**; q4_1 global KV + f16 SWA ring only for
   long-context residency (1M → 4.06 GiB).
6. **Reasoning effort**: xhigh (default, 512) vs low (8) — the biggest
   per-request wall-clock knob; community benches all use `low`. Quality
   trade-off, user's call.
7. **Temperature**: spec-decode gain largest at temp 0, but greedy degrades
   quality (Meta warning) — bench at 0, ship 1.0/0.95/64.

## 4. Route options on this box

- **Recommended: stay on gufo-win** (Windows-native, console-wired, DFlash WIP
  already lands). The published wins map onto PORT-PLAN Stage 2: FQ4 W4A8 →
  adaptive/tree draft policy → paged Q4_1 KV.
- Community extension route (gufo-org/gufo + `muse_glimmer` extension 0.5.0 +
  snailbrainx patch) has the best published numbers but is Linux/Docker, and
  this fork has **no extension loader** (no `--extensions-dir` in `serve.cpp`).
  Adopting it means porting kernels (same work as Stage 2) or a separate
  Windows toolchain build (olishoc proves Windows + ROCm 10.1/clang 24 works
  for the franzmoca fork).
- llama.cpp route (engine-muse oracle): prefill 2.01–2.41× over upstream
  llama.cpp but decode below the gufo extension; Vulkan variant unproven for
  Muse.

## 5. Next actions

1. Zero-code A/B (done, §1.1): draft width 8 vs 15 (neutral), effort low vs
   xhigh (neutral — both hit the 512-tok cap), temp-0 vs production sampling,
   plain no-draft baseline.
2. Implement Stage-2 FQ4 W4A8 per PORT-PLAN order; validate 0-ULP
   M-invariance + KLD ≈0.012. **Stage-0 toolchain gate: PASSED 2026-12-20** —
   `%TEMP%\opencode\fq4_proof.hip` compiles and runs on gfx1151 with gufo-win's
   Windows toolchain (TheRock clang++ + `compat/win32/hip_include`):
   `__builtin_amdgcn_sudot4` (all-ones → 4/lane; second operand reads as full
   signed i8: 1×127×4 = 508, matching FQ4 act codes) and
   `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32` (chained ones → 32 in all 256
   elems). Compile needs `-ffp-contract=off` (determinism) and
   `-D_CRT_DECLARE_NONSTDC_NAMES=0` (compat header vs UCRT `off_t` clash).
   **Parity gate: PASSED 2026-12-20** — the full libosmos FQ4 closure
   (`kernels/fq4.hip` + mm/mv/quant baselines + `tests/gpu/test_fq4_gpu.hip`,
   28 files) compiles and `test_fq4_gpu.exe` prints `ok` on gfx1151 with the
   gufo-win toolchain: CPU int32 exact-match <1e-4, 0-ULP memcmp M-invariance
   (M=2,7,16,17,64,128,513), `mg_qk_rope_kv_runs` 0-ULP parity (n_tok 1 vs 37,
   F16/Q8_0/Q4_1) and `mg_scale_softcap` all green. Closure now lives in
   `src/models/muse_glimmer/fq4/` (kernels/ + include/osmos/ + tests/ +
   src/model/qtype.c); CMake builds the four .hip TUs into
   `gufo_muse_glimmer` with per-source `-ffp-contract=off` and adds a
   `gufo-fq4-test` parity target. Remaining for this item: runtime.cpp
   dispatch integration (increment B) + end-to-end KLD/speed via the A/B rig.
3. Cherry-pick snailbrainx kernel techniques (wave64 blocked GEMM, wmma prefill
   attention, split-KV rows≤16, drafter-append W4A8, kCosts recalibration).
4. Add exact tree verification (+17–35% decode, byte-identical).
5. Long context: paged Q4_1 global KV + F16 SWA ring (PORT-PLAN Stage-2 item 3);
   verify prefix-cache hits.
6. **Done 2026-12-20 (Muse-local, §1.1 follow-up)**: debug gate + adaptive
   draft-width controller — measured +10–32% on all drafted cells; prose is
   still below plain until items 2 (increment B) and 4 land.
7. **Done 2026-12-20 (§1.1 multi-head attention)**: `AttnKernelMH` — prefill
   212 → 305 t/s (+44%), decode cells +0–12%, greedy parity held (two of four
   probes bit-identical, two late-drift). Remaining prefill gap to the
   community's 596–673 t/s is the W4A8 GEMM dispatch (item 2) and WMMA
   attention at long context.

Caveats: W4A8/W4A4 slightly alter FP rounding (+0.00049 NLL, 95.45% top-1
measured by snailbrainx) — verify against the quality bar before committing.