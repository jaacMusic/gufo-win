# Qwen4-35B-A3B DFlash2 review and benchmarks

Date: 2026-12-23. Host: Windows 11, AMD Strix Halo `gfx1151`, unified memory.
Build: `build/gpu-test/gufo.exe` with the uncommitted Qwen4 DFlash2 work.

## Artifacts

| Item | Value |
| --- | --- |
| Target | `Qwen4-35B-A3B-UD-Q4_K_XL` (two shards) |
| DFlash2 drafter | `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` (240,356,608 B) |
| MTP drafter | `mtp-Qwen4-35B-A3B-Q5_K.gguf` |
| DFlash2 metadata | `hc_mixed`, causal, rope theta `1e7`, layers `20,24,28,32,36`, width 2048, block 8, mask id 248077 |
| DFlash2 weights | Q4_K/Q6_K matrices and F32 norms/conv bases |

`Dflash2::Open` supports only Q4_K/Q6_K matrices (the Q4_K_M recipe). The
`foobarbif/Qwen4-35B-A3B-DFlash2-GGUF` files fetched by the default
`fetch-qwen4-35b-dflash2.ps1` (`Q8_0`, and similarly `BF16`) contain Q8_0/BF16
matrices and fail to load with:

```
DFlash2 draft ...: unexpected tensor fc.weight (the Q4_K_M recipe: Q4_K or Q6_K)
```

The local Q4_K_M file loads and runs. Update the fetcher or add Q8_0/BF16 matrix
support before treating that script as the supported download path.

## Review fixes

- **Feature pass tracking** (`kernels/rocm/executor.hpp/.cpp`, `engine.hpp/.cpp`):
  the executor now records whether the last captured pass was a wide prefill
  or a narrow decode/verify pass; `LastDflashFeatures()` returns that pass's
  buffer. `D2Commit` no longer takes a caller-supplied `prompt` flag. This fixes
  stale wide features for short prefill chunks and for single-token `Evaluate`
  after `Sync`.
- **Batched evaluate position** (`engine.cpp`): `EvaluateBatchImpl` now passes
  the pre-insert token position to `D2Commit` instead of the post-insert size.
- **Teacher forcing** (`engine.cpp`): `TeacherForce` commits DFlash2 context for
  prefill/decode passes; verified rows are still skipped because they roll back.
- **Snapshot/reset safety** (`engine.cpp`): `Reset` and `RestorePayload` clear
  DFlash2 positions and pending state so stale drafter KV cannot survive a
  restored or reused session.
- **Prompt CLI** (`src/cli/prompt/prompt.cpp`): Qwen4exp `prompt` now accepts
  `--speculative dflash2 --dflash-model` instead of rejecting it before model
  load; DFlash2 is passed through to `ModelOptions`.

## Validation

- `python tools/ci/check-format.py`: pass.
- `qwen38_flash_next.dflash2_metadata`: pass.
- `qwen38_flash_next.dflash2_ops`: pass.
- Real-model `gufo prompt` smoke with the Q4_K_M drafter:
  - Greedy `Say hello in one short sentence.` (`-n 8 -t 0 --think off`):
    generated `Hello! It's great to see you`; 75.1 tok/s, 4 cycles, 7 drafted,
    4 accepted.
  - Sampled `Count to three.` (`-n 8 -t 0.8 --top-p 0.95 --seed 1`):
    generated `One, two, three.`; 66.9 tok/s, 2 cycles, 7 drafted, 4 accepted.

## Benchmarks

All runs are greedy (`--temperature 0`), `--repetitions 1`, with the target and
drafters above. `pp` is prompt tokens/s, `tg` is decode tokens/s. Depth is
pre-filled context.

| Workload | Backend | pp tok/s | tg tok/s |
| --- | --- | ---: | ---: |
| 128 prompt / 32 gen @ d0 | off | 1079.65 | 64.72 |
| 128 / 32 @ d0 | DFlash2 | 1080.08 | 67.67 |
| 128 / 32 @ d0 | MTP | 1040.93 | 88.86 |
| 128 / 64 @ d0 | off | 1061.90 | 63.18 |
| 128 / 64 @ d0 | DFlash2 | 1073.33 | 83.12 |
| 128 / 64 @ d0 | MTP | 1049.21 | 92.30 |
| 128 / 64 @ d4096 | off | 1368.89 | 59.61 |
| 128 / 64 @ d4096 | DFlash2 | 1014.17 | 177.18 |
| 128 / 64 @ d4096 | MTP | 1039.15 | 159.16 |
| 512 / 128 @ d0 | DFlash2 | 2136.12 | 88.94 |
| 512 / 128 @ d0 | MTP | 2158.37 | 92.30 |
| 512 / 128 @ d4096 | DFlash2 | 2062.45 | 196.55 |
| 512 / 128 @ d4096 | MTP | 2107.26 | 180.77 |

Load time was 9.8-11.9 s per run. Prompt processing is effectively unchanged
between arms. At depth 0, MTP is faster (about 4-11% over DFlash2); at depth
4096 DFlash2 is faster (about 9-11% over MTP), roughly 3x the AR baseline.
Single-repetition greedy runs and depth filler can inflate speculative
acceptance on repeated prompts, so treat these as directional, not gate-grade.

## Remaining gaps and risks

- Distinct-session subset/constrained table proposal paths exist in `dflash2`
  but are dormant in the engine: `Target::prefix` is 0 and `rq.subset` /
  `rq.constrained` are not set.
- Greedy batched proposal width uses the per-session choice; the joint row
  planner (`ChooseDflash2BatchWidths`) is not ported.
- The policy priors in `dflash2_policy.hpp` come from the upstream Qwen4 table
  and are not calibrated on this host.
- No dedicated regression test currently exercises the executor wide/narrow
  feature-slot selection; validation was by build plus real-model smoke runs.
- Sampled, concurrent/multi-session, and long-context DFlash2 benchmarks were
  not run.
