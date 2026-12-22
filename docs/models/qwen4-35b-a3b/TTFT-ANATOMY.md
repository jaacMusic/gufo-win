# Qwen4-35B-A3B / Swift-Qwen4 — serving TTFT anatomy

**Date:** 2026-12-18 · **Host:** Strix Halo gfx1151, 128 GB unified ·
**Artifacts:** unsloth `UD-Q4_K_XL` (+ `Q5_K` MTP sidecar); Swift-Qwen4
`Q4_K_XL` shares the same weights, so one measurement covers both.

## Question

Can Qwen4 TTFT be *greatly* improved? (And flash-next, Swift.)

## Short answer

Not within the current snapshot/serving design. Qwen4 prefill is already
~1.8× faster per pass than flash-next; the steady-state warm-turn TTFT
(~216 ms) sits at a **structural floor** set by the two-pass prefill split
(forced by boundary-snapshot capture) plus the PLE n-gram gather (already
closed as a fault-service limit). The one removable waste found — a redundant
MTP draft replay on the first warm turn — was eliminated mechanistically but
did **not** reduce TTFT because it overlapped the PLE gather. Reverted as
liability-without-reward. See *Draft fix (negative result)* below.

## Measured

`tools/serving/ttft-probe/probe-turn.ps1` — port 8899, greedy (temp 0),
sessions 1, ctx 32768, ~8600-char prompt (≈2069 tokens), max_tokens 256.
Four turns: turn1 cold, turn2/turn3 warm deltas (~22–26 new tokens on a shared
prefix), turn4 rotated fresh prompt. `ttft_ms` from `usage.gufo`:

| turn | scenario          | MTP-off | MTP-on (baseline) | MTP-on (draft fix) |
|------|-------------------|---------|-------------------|--------------------|
| 1    | cold 2069 tok     |  936.3  | 1106.8            |  925.8             |
| 2    | first warm (+26)  |  230.6  |  316.7            |  326.2             |
| 3    | warm (+22)        |  225.9  |  221.6            |  216.6             |
| 4    | rotated fresh     |  965.6  | 1038.6            | 1014.6             |

Cold turns (1, 4) carry high run-to-run probe variance — treat ±~10% as noise.

**Width scaling** (`gufo bench`, XL, autoregressive): `pp1` 47.3 ms, `pp2048`
716.6 ms → fixed ≈47 ms + ≈0.33 ms/token. Flash-next: fixed ≈114 ms,
≈1.33 ms/token, `pp2048` ≈1268 ms. **Qwen4 prefill passes are ~1.8× faster at
every width** — prefill compute is not the bottleneck.

**Steady-state warm turn (turn3, ~216 ms) anatomy:** chunk1 delta prefill
~79 ms + chunk2 (5-token assistant header) ~64 ms + boundary-snapshot capture
gap ~48 ms + queue/tokenize/first-decode ~38 ms.

## Why TTFT is at a structural floor

1. **The two-pass split is forced.** Every prompt splits at the *stable
   prefix* boundary = `prompt.size() − suffix.size()`, where the suffix is the
   ~5-token assistant special-token header (`src/models/qwen/vision/prompt.cpp`
   sets `stable_prefix_tokens`). The boundary-snapshot capture verifies
   `CheckpointPosition == boundary` (`src/cli/serve/text_model_runner.cpp:764`),
   so prefill must stop there and the 5-token header runs as a second pass that
   re-pays the full ~47 ms expert sweep. The single-pass fix (`6d532551`) was
   **deliberately reverted** in `69c4af858` because the tests encode the
   boundary-checkpoint contract (`docs/REVIEW-20261204.md`).
2. **PLE n-gram gather (~85–106 ms per fresh prompt) is closed.** A
   160M×128 IQ4_NL table (~11.5 GB); the random-row gather is at the
   fault-service limit. Four gather fixes were measured and reverted — see
   flash-next `docs/models/qwen3.8-flash-next/TTFT-WARM-PATH.md`.
3. **Draft replay is not the binding cost.** The redundant ~2064-token MTP
   draft replay on the first warm turn (stale `mtp_position` in the boundary
   snapshot) overlaps the PLE gather; removing it does not cut wall time.

## Draft fix (negative result — do not retry blind)

Change: in `Session::Feed` (`src/models/qwen38_flash_next/engine.cpp`), before
the final `return true;`, sync the draft head to the trunk frontier so the
boundary snapshot (captured after Feed returns) stores a consistent
`mtp_position` and the next turn's `DraftCatchUp` becomes a no-op:

```cpp
if (MtpEnabled() && !tokens_.empty() && !after.empty() &&
    exec.MtpPosition(*session_) < static_cast<std::uint32_t>(tokens_.size())) {
  if (!DraftCatchUp(after[0], false, error_msg))
    return false;
}
```

It **worked mechanically**: turn2 chunk1 forward dropped 183.1 → 100.3 ms
(≈ MTP-off control 84.1), proving the redundant draft replay was eliminated
and the snapshot now stores a synced head. It was safe (no crash, greedy output
unchanged). But **TTFT did not improve** (turn2 316.7 → 326.2 ms, within noise)
because that replay was overlapped with the PLE gather — the binding cost.
Reverted (liability without reward). The `[ttft]` `forward` mark spans
`DraftCatchUp` + trunk `Forward` together (`t_fwd` is set at the top of the
Feed iteration), so a shrinking `forward` mark does not imply a shrinking TTFT.

## Structural 2-pass merge (assessed, not attempted)

Merging chunk1+chunk2 to save the ~47–64 ms header pass is **blocked** by the
`CheckpointPosition == boundary` verify; it would require redesigning
`SnapshotSplit` to freeze a boundary state mid-pass while prefill continues.
The header forward is likely still required, so the net win is unclear.
High-risk — not attempted.

## What could actually move the needle (future, large efforts)

- Redesign `SnapshotSplit` for a mid-pass frozen capture → enables single-pass
  warm turns (~47–64 ms/turn).
- MoE dispatch redesign to cut the fixed per-pass expert sweep (~47 ms, the
  dominant per-pass cost at narrow width).

Both are large, high-risk projects — not tuning misses.

## Repro

```powershell
tools\serving\ttft-probe\probe-turn.ps1 `
  -Model "$env:USERPROFILE\models\qwen4-35b-a3b\UD-Q4_K_XL\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" `
  -Mtp   "$env:USERPROFILE\models\qwen4-35b-a3b\MTP\mtp-Qwen4-35B-A3B-Q5_K.gguf" `
  -Dir   "$env:TEMP\opencode\ttft-qwen4"
```

The `-Mtp` parameter was added to `probe-turn.ps1` during this investigation
(it appends `--speculative mtp --mtp-model <sidecar>`). With `GUFO_TTFT_DEBUG=1`
the per-chunk timeline lands in `<Dir>\serve-turn.err`
(`[ttft] now_ms what n=… dt=…`, ms since first Prefill entry).