# BENCHMARK RESULTS — mission working record (2026-12-21)

Working record for this optimization session. Published/retained tables live in
BENCHMARKS.md; this file carries the session's fresh measurements with exact
conditions. All numbers trace to logs in `%TEMP%\opencode\flashnext-mission\`.

## Conditions

- Host: gfx1151 (Radeon 8060S), Windows 11, GPU device memory 113,564 MiB per
  engine report; Windows-visible RAM 31.65 GiB (see CURRENT_STATE.md).
- Binary: `build/release/gufo.exe` built 2026-12-21 10:00 from HEAD `4515d0b46`
  engine code (includes Dec-18 executor perf batch).
- Model: local `%USERPROFILE%\models\qwen38-flash-next-v31` (UD-Q4_K_XL
  rev `d9620119` Dynamic v3.1 + shared-Q8_0 MTP). Greedy `--temperature 0`
  unless noted. One engine process at a time.
- Command (quick bench, WINDOWS-DEV.md):
  `gufo bench --model <shard1> --n-prompt 2048 --n-gen 128 --n-depth 0,16384
  --repetitions 1 --temperature 0` (+ `--speculative mtp --mtp-model <mtp>`
  for the MTP arm).

## Session baseline (2026-12-21, HEAD 4515d0b46, this board)

Logs: `base-ar.txt`, `base-mtp.txt` (mission dir). Single repetition
(`± 0.00` = no repeat, not zero noise); greedy temperature 0.

| Arm | Test | Depth | t/s | Note |
|-----|------|-------|-----|------|
| AR  | pp2048 | 0 | **1619.48** | |
| AR  | tg128  | 0 | **37.07** | turn ended after 4/128 tok; rest is post-turn text |
| AR  | pp2048 | 16384 | **1476.80** | |
| AR  | tg128  | 16384 | **32.81** | turn ended after 56/128 tok |
| MTP | pp2048 | 0 | **1567.55** | −3.2% vs AR (draft setup in pass) |
| MTP | tg128  | 0 | **58.82** | +58.7% vs AR |
| MTP | pp2048 | 16384 | **1435.40** | −2.8% vs AR |
| MTP | tg128  | 16384 | **63.86** | +94.6% vs AR |

Both arms: Model Load ≈ 54.5/55.1 s, model 103.69 GiB on ROCm (HIP), decode
Q4_1 copies 2.43 GiB.

Caveats for future comparisons:

- Early turn end means most tg tokens are post-turn continuation text; MoE
  routing statistics differ from substantive prose. Keep the same bench
  prompt/depth for A/B so the effect cancels.
- Published Sept tg numbers (26.04/25.20 AR, 32.18/33.84 MTP) are much lower
  than today's. Current AR tg matches the Dec-4 spec-mode table (38.65 target)
  and current MTP tg 58.82 ≈ Dec-4 MTP 63.74 range, so the gap is era/board,
  not a regression. Unresolved: which Dec executor change accounts for it.
- pp numbers match published within ~0.5–3%.
- Architecture independently verified from the checkpoint this session:
  GGUF v3 header of shard 1 (metadata-only) confirms every config.hpp value
  (qwen4exp, 48 blocks, 2560 hidden, 24/2 heads, key/value 256, rope sections
  [11,11,10,0] base 1e7, eps 1e-6, 512 experts top-10, expert_ff 640, shared
  640, ssm conv 4 / state 128 / group 16 / rank 48 / inner 6144, interval 4,
  HC 4×320, indexer 4×128 top-k 2048, PLE layers=[1] ngram 3 heads 8 conv 4,
  vocab 248320, ctx 262144, split tensors 1224). Dump:
  `%TEMP%\opencode\flashnext-mission\shard1.meta.json`.

## Published history (for reference, different board/era)

From BENCHMARKS.md (Sept 22–Oct 28 2026, 128 GB board, before the Dec-16/18
executor batch): AR pp2048 1628.52 t/s @ d0, 1457.16 @ d16384; AR tg128 26.04
/ 25.20; MTP tg mixed 32.18 / 33.84; repetitive 59.41 / 50.55. Long-context
prefill 1695 (8K) → 1508 (256K) t/s. Chat-prose decode: AR greedy 35.22,
MTP greedy 44.5–45.2 tok/s.