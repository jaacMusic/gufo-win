# Muse-Glimmer-1.5-30B quality evidence

What the optimization mission changed, and what it proved about output correctness.
Gate rig: 4 greedy probes (3 varied-prose ~3.2K-token completions + 1 reasoning chat),
128 tokens, temperature 0, SHA-256 of the full text, compared across builds
(`muse_greedy_fix.py` / `muse_greedy_diff.py`).

## Gate results (mission window 2026-12-20/21)

| Change | Evidence |
| --- | --- |
| E2 WMMA GQA-16 prefill attention | 3/4 probes bit-identical to the pre-mission baseline; prose-1 late drift at char 406/680 — a semantic-equivalent paraphrase, same drift class as the already-accepted scalar MH rewrite (f16 QK/PV + exp2 softmax vs f32 scalar). Depth curve flattened 1K→16K (354→233 became 384→370 tok/s) with coherent text at every depth. |
| E3 prefill chunk 512→1024 | All 4 probe SHAs bit-identical to the E2 build — chunking is output-neutral (rows independent, same keys per token). |
| E5 continuation cache | Restore path verified **bit-identical to a fresh full-prompt prefill** (served SHA-256 match); multi-turn conversations complete with live-hit reuse; greedy probes bit-identical (cold prompts never hit the cache). |
| E6 32-token WMMA tile (batch 9-32) | All 4 probe SHAs bit-identical; kernel-level: every tile variant produced 0 mismatches vs the wave32 control (tile choice does not change the K accumulation order). Draft acceptance unchanged (397/1453 before and after). |
| E7 WMMA attention at verify sizes (n≥2) | 3/4 probes bit-identical; prose-1 late drift at char 512/666 — the same f16-vs-f32 rounding class as E2's accepted char-406 drift (verify rows now take the WMMA score path instead of the scalar shuffle-walk). Multi-turn identity re-verified OK; long-ctx decode +23%. |
| E9 8x1 warp layout small-batch tiles | All 4 probe SHAs bit-identical (same drift site as E7, unchanged); kernel-level mismatches=0 vs control at b=4/17/32 on all four Muse shapes; qwen4-35b-a3b smoke TokenTrace SHA identical to the pre-E9 build; multi-turn identity OK. |
| E10 129-192-row tails to the mid tile | All 4 probe SHAs bit-identical; kernel-level mismatches=0 vs control at b=162; multi-turn identity OK. |

## Known semantic properties (not regressions)

- **Live-vs-batched drift:** a conversation continued from a live state can differ in
  late-token wording from the same prompt prefilled fresh, because the incremental
  decode path (scalar attention) and the batched prefill path (WMMA attention) round
  differently. This predates the mission (it is the E2 drift class) and the cache does
  not widen it: the retained invariant is *restore == fresh*, which is bit-identical.
  E7 moved verify rows onto the WMMA path, which shifted one late-drift site
  (prose-1 char 512/666) but did not create a new class — the same f16 QK/PV rounding.
- **Drafter independence:** DFlash-2 drafts only propose; the trunk verifies every
  accepted position, so output never depends on the drafter, its width, or the
  adaptive controller. A stale or lost draft ring costs speed, never correctness.
- **xhigh verbosity:** on simple prompts the default xhigh effort can fall into a
  repetition loop before answering. Pre-existing model behavior — the reasoning probe
  SHA is identical to the pre-mission baseline.
- **Artifact choice:** the bench pair (Meta INT4 Q4_K trunk + matching INT4 DFlash-2
  drafter) is 96.59% QAT-exact; the UD-Q4_K_XL + Q8_0 drafter pair is 99.90% and is
  the recommended quality alternative (slower: the Q8_0 drafter alone measured
  −10…−12% on reasoning cells, E4a).

## Spot checks

- Effort-low chat sample (256 tok, temp 0): coherent structured solution with correct
  intermediate arithmetic (unit rates → 1/28 profit per apple → $7.50).
- Edge cases on the final binary: 1-token and 1-char prompts complete; a 40001-token
  prompt is rejected with a clear 400 (context 32768); a concurrent request queues
  behind a 512-token generation and completes; no crashes across ~80 served requests.

## Not covered by this rig

- qwen4-35b-a3b on shared kernels (E6 touches the shared K-quant dispatch; bit-exact
  by construction, but no qwen run was made on this host — its BENCHMARKS.md numbers
  should be re-validated before the next release).
- The cache fast path (exact-state LoadState) fires only in rare cancellation windows;
  it is size-validated and follows the A3B pattern, but was not separately exercised.
- Disk persistence (restart-safe snapshots) is disabled for Muse (`persistence =
  nullopt`); RAM-retained snapshots only.