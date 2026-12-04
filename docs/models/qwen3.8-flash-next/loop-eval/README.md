# Loop adapter A/B at 131K

Compare the same Qwen3.8 Flash-Next checkpoint with and without the loop
adapter at an identical `--context 131072`. Both arms use thinking on and
`--reasoning-effort xhigh`.

## Protocol

- Suite: `gufo eval` against the pinned 75-question Antirez DS4 capability
  fixture. The first 20 cases interleave AIME 2025, GPQA Diamond and SuperGPQA,
  so the default pilot is balanced without running the full set.
- Sampling: greedy (`temperature = 0`). Thinking and effort come from the
  server defaults because `gufo eval` deliberately leaves them unset.
- Arms:
  - `stock`: no `--loop-adapter` (T=1).
  - `loop2`: `--loop-adapter <ckpt_final.safetensors> --loop-passes 2` (T=2).
  - `loop3`: same adapter with `--loop-passes 3` (T=3), optional diagnostic.
- Everything else is identical: model shards, quant, `--context 131072`,
  prefill chunk, MTP settings, `--prompt-lookup`, no disk cache.
- One server process at a time. The runner stops each arm before starting the
  next.
- A one-token warm-up request is sent before the suite so the first graded case
  does not pay the cold-start cost.

`gufo eval` records the full answer and reasoning, the grade, and
`execution.transport_ms` for every case. That wall time is what the summary
uses; it includes prefill, decode and HTTP overhead.

This is a capability and wall-time comparison, not a full AIME/GPQA/LiveCodeBench
qualification. Twenty cases can show direction, not a tight confidence interval.
Increase `-Questions` to 75 for the full pinned suite.

## Run

Set the paths for the machine; the runner does not embed personal paths.

```powershell
$env:GUFO_BIN = "C:\dev\gufo\build\release\gufo.exe"
$env:GUFO_MODEL = "C:\models\Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf"
$env:GUFO_LOOP_ADAPTER = "C:\models\looped-qwen38-flash-next\ckpt_final.safetensors"
# Optional; omit to run AR instead of MTP in both arms.
$env:GUFO_MTP_MODEL = "C:\models\mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf"

powershell -File run.ps1 -Questions 20 -Arm both
powershell -File run.ps1 -Questions 20 -Arm loop3
python summarize.py
python summarize.py results/stock-131k.json results/loop3-131k.json
```

`run.ps1` writes raw JSON and server logs under `results/`; that directory is
ignored by Git. `summarize.py` reads `results/stock-131k.json` and
`results/loop2-131k.json` by default and prints the Markdown tables below.

The production server must be stopped first: only one engine fits in unified
memory, and the runner uses port 8899.

## Findings

Pilot run: 2026-12-03, `gufo` built from the working tree on top of commit
`7bd9134f` (the merged-adapter loader edits were not committed), merged adapter
SHA-256 `43d88b48fac6721978301cb424fdf7fffc5617653df03fd211b2a4fa467aca81`,
MTP Q8_0 on, context 131072, thinking on, effort xhigh, greedy, 20 cases.

| Arm | Passed / total | Pass rate | Total wall time | Median case | Completion tokens | Reasoning tokens | Tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| stock (T=1) | 18 / 20 | 90.0% | 18.6 min | 30.9 s | 59,039 | 55,152 | 52.9 |
| loop2 (T=2) | 19 / 20 | 95.0% | 24.0 min | 25.2 s | 56,269 | 52,015 | 39.2 |
| loop3 (T=3) | 18 / 20 | 90.0% | 32.6 min | 33.7 s | 60,167 | 56,404 | 30.7 |

| Source | Stock | Loop2 | Loop3 |
| --- | ---: | ---: | ---: |
| AIME2025 | 5/6 | 6/6 | 5/6 |
| GPQA Diamond | 6/6 | 5/6 | 6/6 |
| GPQA Diamond (modified) | 1/1 | 1/1 | 1/1 |
| SuperGPQA | 6/7 | 7/7 | 6/7 |

Loop2 gained one net case: it solved `aime2025-02` (stock hit the 16K cap) and
SuperGPQA case 17 (stock answered D, expected I). It lost GPQA case 1, where its
reasoning degenerated into a repeated `...999...` sequence, produced no final
content, and hit the 16K cap after 413 s. Stock solved that case in 98 s.

Excluding loop2's outlier, the arms take about the same wall time (17.1 vs
17.0 min); loop2 is faster at the median (25.2 vs 30.9 s). Overall loop2 emits
4.7% fewer completion tokens and 5.7% fewer reasoning tokens, but decodes at
39.2 vs 52.9 tok/s (26% lower throughput), so the saving roughly cancels. Peak process working set
(mapped weights excluded) rose from 5.99 to 9.56 GiB, matching the ~3.4 GiB
T=2 estimate. Only 3 of 20 final texts were identical; 17 cases passed in both
arms with different wording.

### T=3 diagnostic

T=3 scored 18/20: the same as stock and one below T=2. It recovered GPQA case 1,
which T=2 lost to a 16K repetition loop, but reintroduced the AIME-02 16K
failure (515.6 s and 16,000 tokens, versus T=2 solving it in 359.2 s) and
answered SuperGPQA case 17 as D instead of I. It also took 32.6 min, 36% longer
than T=2, decoded at 30.7 vs 39.2 tok/s, emitted 6.9% more completion tokens,
and peaked at 10.12 GiB versus 9.56 GiB. There is no evidence that T=3 improves
quality; the extra pass only adds work.

Verdict: 20 cases do not establish an intelligence gain (one net case is inside
sampling noise), and the 16K repetition failure is a real risk. T=2 remains the
best of the tested arms. Run the full 75-case suite before claiming a quality
win; if the repetition recurs, isolate it from MTP and from the xhigh effort
setting.

Per-source results and exact-output agreement are printed by `summarize.py`.
Record the adapter SHA-256, `gufo` commit, model file identity, MTP on/off and
the run date alongside the table.

## Notes

- At 131K, T=2 adds about 3.4 GiB over stock (1.13 GiB per-pass state plus
  prefill snapshots and the 268 MB overlay); T=3 adds about 4.5 GiB. See
  [LOOP-ADAPTER.md](../../../LOOP-ADAPTER.md#memory).
- Both arms fit short prompts in the same context; the 131K setting is a ceiling,
  not extra input. Quality differences should therefore come from T=2, not from
  the window size.
- Run order can bias wall time through OS file cache and thermal state. For a
  tighter timing claim, run the pair twice in opposite order and compare the
  medians.
