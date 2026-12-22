# Library and runtime optimization log (mission K)

Last audit: 2026-12-22. Host: Strix Halo (gfx1151), Windows 11, driver
32.0.32015.7029 (AMD Software 26.10.1, 2026-10-17), TheRock ROCm 10.0.0
runtime pinned by the build. One engine process at a time; nothing here
modifies the pinned toolchain or the running server.

## 1. What the engine actually loads (verified, not assumed)

Verified two ways: PE import table of `build\release\gufo.exe` and the live
module list of the running `gufo serve` process.

| Library | Version loaded | Source |
| --- | --- | --- |
| HIP runtime `amdhip64_7.dll` | 10.0.3581.0 | TheRock 10.0.0, copied next to the exe |
| `amd_comgr.dll` (kernel JIT/compile) | 3.3.0.0 | TheRock 10.0.0 |
| hipBLAS `hipblas.dll` | 3.6.0.0 | TheRock 10.0.0 |
| hipBLASLt `libhipblaslt.dll` | 1.4.1.0 | TheRock 10.0.0 |
| rocBLAS `rocblas.dll` | 5.6.0.0 | TheRock 10.0.0 |
| Support DLLs (`rocm_kpack`, `origami`, `rocsolver`, `rocsparse`) | per TheRock | TheRock 10.0.0 |
| `libcurl.dll` | 8.22.0 | vcpkg `x64-windows` |
| OpenSSL `libcrypto/libssl-3-x64.dll` | 3.6.4 | vcpkg |
| ICU `icuuc/icuin/icudt78.dll` | 78.3 | vcpkg |
| Image (`libpng16`, `jpeg62` = libjpeg-turbo, `z.dll`/`zstd.dll`) | 1.5.7 (zstd) | vcpkg |
| MSVC runtime `msvcp140*`/`vcruntime140*` | VS 18 (MSVC 14.51) | Build Tools |
| Kernel databases | `rocblas\library\gfx1151` (150 files), `hipblaslt\library\gfx1151` (100 files) | TheRock 10.0.0, copied by `tools\windows\build.ps1` |

Present in the bundle or tree but NOT loaded by `gufo.exe` (no import, no
module in the live process): MIOpen (TheRock ships it; the engine never links
it — hot paths are the fork's own HIP kernels, with the adapted Composable
Kernel MMQ code, see THIRD_PARTY_NOTICES.md); OpenMP (CMake reports NOTFOUND
on this toolchain; `libomp140.x86_64.dll` sits in `dist\` bundles but is never
loaded); Vulkan / DirectML / Windows ML (no DLLs, no imports);
`hiprtc0715.dll` (shipped for JIT fallback, not observed loaded); XRT
(NPU-staged builds only, not in the GPU-only bundle).

Build configuration (`build\release\CMakeCache.txt`): `RelWithDebInfo`,
clang++ from TheRock 10.0.0 (`-O2 -DNDEBUG -g`), `CMAKE_HIP_ARCHITECTURES=gfx1151`,
`CMAKE_HIP_PLATFORM=amd`.

## 2. Online research findings (2026-12-22)

- TheRock tarballs on AMD's official repo
  (`https://stable.repo.amd.com/rocm/core/tarball/`): pinned
  `therock-dist-windows-gfx1151-10.0.0.tar.gz` (SHA-256 documented in
  docs/WINDOWS.md), plus `...-10.1.0` (2026-10-05) and `...-10.2.0`
  (2026-11-18, 2,232,706,879 bytes). No `.sha256` sidecar is published for
  the Windows tarballs; integrity rests on AMD's HTTPS endpoint.
- TheRock 10.2.0 contents (downloaded, extracted to an isolated tree, §4):
  HIP runtime 10.0.3686 (vs 3581), hipBLAS 3.8.0 (vs 3.6.0), hipBLASLt 1.5.0
  (vs 1.4.1), rocBLAS 5.8.0 (vs 5.6.0), comgr 3.5.0 (vs 3.3.0), rocsparse
  5.1.0, MIOpen with a gfx1151 CK grouped-conv plugin, TensileLite. The
  gfx1151 kernel databases are unchanged in size (hipBLASLt 100 files,
  rocBLAS 150).
- Upstream commit scan for the 10.0 -> 10.2 bump (`ROCm/rocm-libraries`
  `8d1ae90eff...8faffed0f9`, 250 commits): zero gfx1151/Strix-specific
  commits, nothing touching the engine's GEMM/attention shapes. Kernel-level
  perf work lives upstream in `gufo-org/gufo` and is tracked in
  docs/LINUX-PERF-PORT.md, not in library releases.
- GPU driver: Adrenalin 26.12.1 WHQL (2026-12-16, driver store
  32.0.32031.5009) is the current recommended release and lists the Radeon
  8000S series (8060S/8050S) as supported; its headline new feature is
  Microsoft DirectX Compute Graph Compiler (DXCGC) on RX 9000 / Radeon AI
  PRO / Ryzen AI MAX — the engine does not use DirectML/DX compute, so the
  expected inference gain is neutral-to-unknown, not proven. Official
  installer: `https://drivers.amd.com/drivers/whql-amd-software-adrenalin-edition-26.12.1-win11-c.exe`
  (1,786,344,096 bytes; the CDN 302s to a "Download-Incomplete" page unless
  the request carries a browser User-Agent and an `amd.com` Referer — plain
  `curl` without them fails). `winget` carries no Adrenalin package on this
  host, so updates must come from AMD Software or that page.
  Status 2026-12-22: installer downloaded and staged for the maintenance
  window; size matches the CDN Content-Length exactly (1,786,344,096 bytes)
  and the Authenticode signature verifies as Valid, signer "Advanced Micro
  Devices" (CN/O=Advanced Micro Devices, California, US). Not installed: updating the GPU driver resets GPU state and
  would take down the running model server. Installing it resets GPU state: the running
  `gufo serve` (and any loaded model) must be stopped first; do not update
  mid-session without a maintenance window.

## 3. Benchmark: TheRock 10.0.0 vs 10.2.0 (2026-12-22)

Method: `tools/bench` microbenchmarks compiled once per tree with that tree's
clang (`clang++.exe -O3 --offload-arch=gfx1151 -std=c++20`, hipBLASLt via
`libhipblaslt.dll.a`), run twice per tree alternating runtime PATH entries,
with the pinned `gufo serve` running (unified memory is shared; the DRAM
figures below are ceilings under that load, not free-machine numbers).

| Probe | 10.0.0 (clang 23) | 10.2.0 (clang 24) | Verdict |
| --- | --- | --- | --- |
| DRAM read / write / copy (GB/s) | 236 / 204-215 / 206 | 234-236 / 204-218 / 206 | equal |
| INT8 WMMA TOPS (0/2/4/8 triples) | 45.4-45.8 / 42.1 / 37.9 / 32.8 | 45.4-45.5 / 43.0-43.2 / 37.8-38.1 / 32.5 | equal |
| attn_q hipBLASLt (ms, best of 8 algos) | 10.73 | 10.66 | equal |
| attn_k/v hipBLASLt (ms) | 0.79 | 0.82 | equal |
| attn_q / attn_k/v hipBLAS (ms) | 105.1 / 7.2 | 106.3 / 7.3 | equal |
| native blk ssm_out 128x256x4 (ms) | 2.93 | 3.85 | clang-24 regression on this shape |
| native blk ssm_out 256x256x2 (ms) | 4.52 | 3.48 | clang-24 improvement on this shape |

Reading: the runtime swap gives no measurable GEMM or bandwidth gain on the
shapes the engine uses; the residual spread is compiler-codegen noise on the
native kernels embedded in the bench source, not library behavior. Engine
throughput is dominated by the fork's own HIP kernels (custom wave64 GEMM,
MMQ, attention), so external library versions are not the bottleneck here.

### 3b. Engine-level A/B (`gufo bench`, flash-next UD-Q4_K_XL, 2026-12-22)

Full engine built per tree (`build\release` = 10.0.0/clang 23,
`build\release-rock102` = 10.2.0/clang 24, same repo commit), benched with
the documented quick-bench command (`--n-prompt 2048 --n-gen 128 --n-depth
0,16384 --temperature 0`), one engine at a time, GPU otherwise idle. Round 1
ran 1 rep (10.0 first); round 2 ran 2 reps with reversed order (10.2 first).

| Test | R1: 10.0 | R1: 10.2 | R2: 10.2 (first) | R2: 10.0 (second) |
| --- | --- | --- | --- | --- |
| Model load | 48.9 s | 58.9 s | 47.2 s | 46.3 s |
| pp2048 | 1306.1 | 1306.5 | 1549.3 ± 19.3 | **1664.2 ± 6.9** |
| tg128 (d0) | 36.12 | 36.25 | 38.37 ± 0.44 | 38.09 ± 0.40 |
| pp2048 @ d16384 | **1176.5** | 1121.9 | 1386.9 ± 0.5 | **1474.5 ± 2.7** |
| tg128 @ d16384 | 33.65 | 33.58 | 35.17 ± 0.01 | 35.48 ± 0.07 |

(Round 2 absolutes are higher than round 1 on both builds — clock/thermal
drift between sessions; only within-round order matters.)

Verdict: **10.2 regresses prefill 5-7% and never wins.** In round 2 the 10.2
build ran first (best-case clocks) and still lost pp2048 by 6.9% and
pp@d16384 by 6.0%; round 1 showed the same d16384 gap (4.6%) with 10.0 first.
Decode (tg) and model load are equal within noise. The regression is not in
the ROCm libraries (microbenchmarks above are equal) — it is clang 24
codegen for the fork's own prefill kernels compiled into `gufo.exe`.

Numerics also diverge, deterministically per build: the d0 tg run ends its
turn after 4 of 128 tokens on 10.0 vs 13 on 10.2, and 56 vs 36 at d16384 —
the fused-kernel rounding shift docs/WINDOWS.md warns about, now observed at
the generation level. Any future adoption would have to re-run the quality
gates, not just the bench.

Build-script gap found while standing up the 10.2 tree: hipBLASLt 1.5.0
needs `libtensilelite-host.dll`, which was missing from the runtime copy
list (fresh exe died with 0xC0000135 until it was copied next to the exe);
`tools\windows\build.ps1` now copies it.

### 3c. Engine-level A/B on Qwen4-35B-A3B (2026-12-22)

Same two builds, same quick-bench flags, production MTP head
(`mtp-Qwen4-35B-A3B-Q5_K.gguf`, `--speculative mtp --draft-tokens 6`).
Order 10.2 first, then 10.0; plain runs 2 reps, MTP runs 1 rep, plus a
reversed-order MTP d0 confirmation at 2 reps.

| Test | 10.2 (first) | 10.0 (second) | Winner |
| --- | --- | --- | --- |
| Model load | 14.9 s | 15.6 s | equal |
| pp2048 | 2923.8 ± 32.0 | **3069.4 ± 1.2** | 10.0 +5.0% |
| tg128 (d0, plain) | 63.77 ± 0.91 | 63.67 ± 0.76 | equal |
| pp2048 @ d16384 | 2614.7 ± 10.3 | **2749.5 ± 5.4** | 10.0 +5.2% |
| tg128 @ d16384 (plain) | 57.25 ± 0.18 | 56.84 ± 0.02 | equal (±0.7%) |
| MTP pp2048 | 2795.3 | **2911.6** | 10.0 +4.2% |
| MTP tg128 (d0) | 76.69 | **96.72** | 10.0 +26% |
| MTP pp2048 @ d16384 | 2488.7 | **2604.8** | 10.0 +4.7% |
| MTP tg128 @ d16384 | 172.58 | 171.19 | equal |

MTP d0 confirmation, reversed order (10.0 first), 2 reps: pp2048
2996.3 ± 2.5 (10.0) vs 2795.4 ± 25.8 (10.2); MTP tg128 **99.09 ± 0.22
(10.0) vs 77.82 ± 0.78 (10.2)** — the ~26% MTP decode gap reproduces in
both orders and is not an ordering artifact.

Verdict: on the production model the 10.2/clang-24 toolchain loses prefill
by 4-7% in every configuration and loses MTP speculative decode at d0 by
~26% (reproduced); plain decode and d16384 MTP are equal. Part of the MTP
gap is acceptance-rate sensitivity to the numerical divergence noted in
§3b (different tokens drafted/accepted), but whichever mechanism dominates,
the measured production-path throughput favors TheRock 10.0.0. Stay pinned.

## 4. Isolated candidate: TheRock 10.2.0

- Downloaded from AMD's official endpoint and extracted to an isolated tree
  at `C:\TheRock-10.2\build` (~2.2 GB). Nothing in `C:\TheRock\build` or the
  repo was modified. SHA-256 of the tarball:
  `ACED4FF1733A08992140DE463276512B27FB4EC0D4602A5E50E91FABD36DF109`
  (no official sidecar checksum exists to compare against).
- Not adopted: the engine-level A/B (§3b) shows a 5-7% prefill regression
  with the 10.2/clang-24 toolchain and no decode gain, and docs/WINDOWS.md
  pins the port to TheRock 10.0.0 because a newer clang rounds fused kernels
  differently (confirmed at generation level in §3b).
- Exact next-step recipe if a future measurement justifies it: configure a
  separate build directory with the same flags as docs/WINDOWS-DEV.md
  (`RelWithDebInfo`, `CMAKE_HIP_ARCHITECTURES=gfx1151`,
  `CMAKE_PREFIX_PATH=C:\TheRock-10.2\build`), then run the production
  `gufo bench`/serve workload (docs/WINDOWS-DEV.md "Quick benchmark") with
  identical flags as the 10.0 baseline, in a window where no other engine
  process is running. Keep 10.0 as rollback. Note the compiler also moves
  (clang 23 -> 24), so the quality gates in docs/TESTING.md must be re-run,
  not just the bench.

## 5. Conflicts and hygiene notes

- No duplicate ROCm installs: only `C:\TheRock` (10.0, pinned) and the
  isolated `C:\TheRock-10.2`. vcpkg is the single `x64-windows` source.
- System32 carries the Adrenalin driver's own `amdhip64_6/7.dll` and
  `amd_comgr_2/3.dll`; the engine always loads its bundled copies first
  (exe directory wins the DLL search). Do not overwrite either side, and do
  not "fix" the bundle with the System32 file — it is not paired with the
  pinned hipblas/rocblas imports.
- `dist\` bundles carry `libomp140.x86_64.dll`, `rocsparse.dll`,
  `rocsolver.dll`, debug-suffixed ICU/PNG/z/curl (`*-d.dll`) and
  `hiprtc0715.dll` that the GPU-only engine never loads. Trimming them is a
  bundle-size win, not a perf change; left as-is this audit cycle.
- The Adrenalin package's System32 `amdhip64_7.dll` (10.0.3683.0) is newer
  than the bundled runtime (10.0.3581.0); harmless, the bundle wins.

## 6. Recommended configuration (as of this audit)

- Runtime/toolchain: TheRock ROCm 10.0.0 for Windows gfx1151 (pinned,
  verified). No replacement adopted: the 10.2.0 candidate regresses engine
  prefill 4-7% on both bench models, cuts MTP speculative decode ~26% at
  d0 (reproduced in both run orders, §3c), is equal on plain decode, and
  diverges numerically at generation level.
- GPU driver: installed 26.10.1 (32.0.32015.7029). 26.12.1 WHQL (32.0.32031.5009)
  is available and supported on 8060S; no proven inference benefit (its DXCGC
  feature is DirectML-side), so update only in a maintenance window, then
  re-run `gufo bench` to confirm no regression.
- TheRock 10.2.0 retained at `C:\TheRock-10.2` as an isolated candidate with
  the recipe in §4.
- Continuous research note: re-check `stable.repo.amd.com` TheRock tarballs,
  `ROCm/TheRock` releases, and the Adrenalin page before each release cut;
  upstream kernel ports stay tracked in docs/LINUX-PERF-PORT.md.