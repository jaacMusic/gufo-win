# Loop4-HC v3.0 zero-LoRA recurrent depth

Sidecar for Qwen4-35B-A3B
([`0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B`](https://huggingface.co/0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B)):
the 16-layer core `12..27` runs `T` passes with a depth-attention workspace
entry and four cross-pass mixers. Unlike the v3 gated-workspace adapters in
[LOOP-ADAPTER.md](LOOP-ADAPTER.md), every trunk weight runs stock (all LoRA
ranks are 0), so the overlay carries bridges only — 76 tensors, 66.4 MiB F32.

`--loop-adapter` dispatches on the sidecar JSON `version`: a string starting
with `loop4-hc` takes this path, anything else falls through to the v3 LoRA
adapter loader. A v3 adapter and a Loop4-HC sidecar can sit in the same
directory; the loader picks by the file you pass.

## Usage

```
gufo prompt  --model <Qwen4 gguf> --loop-adapter <loop4hc.safetensors> [--loop-passes N] [--loop-prompt-split]
gufo serve llm --model <Qwen4 gguf> --loop-adapter <loop4hc.safetensors> [--loop-passes N] [--loop-prompt-split]
gufo bench    -m <Qwen4 gguf>     --loop-adapter <loop4hc.safetensors> [--loop-passes N] [--loop-prompt-split]
```

The `.json` sidecar must share the safetensors basename. `--loop-passes 0`
(default) uses the checkpoint's uniform T=3 (`kDefaultPasses`); `1` is the
exact stock forward; the card trains `2..4` (`max_trained_passes 4`).
`--loop-prompt-split` keeps prefill stock and is coerced off at T=1.

## Checkpoint layout

| Field | Value |
| --- | --- |
| `version` | `loop4-hc-v3.0-zero-lora` |
| trunk | 40 layers, hidden 2048, 4 hyper-connection streams, 256 experts, `rms_eps` 1e-6 |
| core | `core_start 12`, `core_end 28` (16 layers: 12 GDN + 4 QSA) |
| mixers | `mixer_layers [15, 19, 23, 27]` → core steps 3, 7, 11, 15 |
| bridges | `entry_rank` / `mixer_rank` 128, `query_dim` 64 |
| LoRA | `lora_rank` / `coda_lora_rank` / `router_lora_rank` all 0 |
| passes | `max_trained_passes` 4, `per_pass_conditioning` true |
| dtype | F32 (BF16 files load too, widened exactly) |

The loader is fatal on any mismatch: trunk config (layers/hidden/hc/experts/
`rms_eps`), rank or query dim, a nonzero LoRA rank, a core range other than
`core_end == core_start + 16` with 8 coda layers, a mixer on a GDN layer, a
pass count outside `1..max_trained_passes`, a missing tensor, or any tensor
the loader never reads. A clean boot therefore proves the checkpoint loaded.

## Semantics

- Layers `0..11` (prelude) and `28..39` (coda) run stock once per token. Pass
  0 runs the core stock; the residual entering layer 12 is the anchor, and the
  residual after each mixer layer is recorded as that layer's tap.
- Pass `p >= 1` re-enters through the workspace entry: depth attention over
  the candidate set `[anchor, pass 0..p-1 exits at the last mixer layer]`.
  Per (token, stream) the RMS-normed rows are projected by `q_proj`/`k_proj`
  (`[stream][dim][64]`); the query stream adds the folded `q_horizon`
  (pass/rem conditioning rows, clamped to the last trained row), the logits
  are scaled by `1/sqrt(64)` and biased by `slot_bias` (row 0 = self, then one
  row per previous exit). The
  softmax blends the RMS-matched candidates into `tilde`; a packed two-norm
  low-rank pair (`entry_a` `[128][2*hc_dim]`, `entry_b` `[hc_dim][128]`)
  produces the delta, RMS-matched to the anchor. The residual becomes
  `anchor + g1 * (tilde - anchor) + g2 * delta` with `g1 = tanh(g_open_base +
  g_open_pass + g_open_rem)` and `g2` likewise from `g_mix_*`.
- Each core layer then runs again with its own per-pass GDN conv/state (12
  layers) and QSA K/V + indexer + pooled blocks (layers 15/19/23/27). After a
  mixer layer, the mixer repeats the depth attention over that layer's output
  and its earlier-pass taps, with the delta RMS-matched to the layer output,
  and blends with `tanh(g_state_*)` / `tanh(gamma_*)`.
- Norms are stored as `(1 + w)`; the per-pass `q_horizon`, `slot_bias` and
  tanh gates are folded at load, so the forward indexes one row set per pass
  instead of recomputing conditioning.
- The coda, PLE and MTP draft are stock and read the final post-loop residual.
  Snapshots include the per-pass GDN state and KV/indexer/blocks, and rollback
  rewinds the per-pass recurrence, so speculation works with the loop.

Out of scope: the v3 adapter's LoopCD branch. The v3.0 sidecar carries no
`loop_cd_omega`; nothing is applied.

## Prompt split

`--loop-prompt-split` matches the reference model's warmup behavior: prompt
tokens run a single stock pass, generated tokens run all `T`. gufo already
separates prefill from decode, so the per-token decode mask reduces to a phase
split:

- Prefill runs pass 0 only (stock weights, stock caches) and never runs the
  bridges. At the end of a prefill chunk the stock core caches are copied
  D2D into every extra pass slot: GDN conv/state for the 12 linear layers,
  K/V for the 4 QSA layers (`rows = start_pos + n`, whole indexer ring and
  pooled blocks). With zero LoRA there is no per-pass weight difference, so
  the copy is the exact stock prompt state.
- Decode runs the full loop. Bridges then act only on the generated rows of
  the current batch, so the tap scratch is parked at 64 rows
  (`kHookParkedRows`) instead of `max_batch`; a decode batch above 64 rows
  errors instead of overflowing.
- Consequence: pass `p >= 1` decode attention reads the stock prompt context,
  while the generated tokens carry the recurrent-depth state. Uniform mode
  (no split) instead applies pass-1 bridges to prompt rows before writing
  their per-pass K/V, which the reference does not do for warmup tokens.

## Memory

- Overlay: 66.4 MiB F32 resident (uploaded as F32 either way).
- Per extra pass: 4 QSA layers × K+V × `context` × 512 × 2 B plus the indexer
  ring, about 0.36 / 1.13 GiB at 32K / 128K context, sharing the v3 adapter's
  per-pass state; the 12 GDN recurrences add about 2 MiB per layer. At the live
  96–104K working set T=3 adds about 1.6 GiB.
- Prompt split does not add state (the per-pass caches are allocated either
  way); it adds one D2D copy of the prompt rows per prefill chunk, negligible
  next to the prefill GEMMs.

## Measured performance

Live `serve llm` run on Strix Halo `gfx1151` (96 GB carve), Qwen4-35B-A3B
`UD-Q4_K_M`, MTP Q8_0, T=3 with prompt split, December 6, 2026. These are
serving-log numbers, not a `gufo bench -r 2` sweep:

| Metric | Loop4-HC T=3, split | Stock baseline (same machine, Dec 4) |
| --- | ---: | ---: |
| Cold prefill, 95.8K / 98.5K tokens | 1,814.9 / 1,779.7 tok/s | AR pp 2,743 / 1,982 / 1,809 at depth 0 / 8K / 32K |
| TTFT at 96K | 52.9 / 55.3 s | — |
| Decode, mixed prompts | 21–43 tok/s, median ~36 | AR tg 61.6 / 58.6 / 54.8; MTP tg 71.9 at depth 0 |
| Decode, 1.6K–3.9K-token generations at ~100K | 21–26 tok/s | — |
| MTP draft acceptance | 68.6–83.6% | — |
| Smoke: "What is 2+2?" (65-token prompt) | `4`, 43.1 tok/s, 28/38 drafts accepted | — |

T=3 runs 72 core-layer passes instead of 40 plus the entry and four mixers
per extra pass, so decode lands near half of stock at depth; that is the
inherent cost, not a misconfiguration. Prompt split keeps cold prefill at
stock speed — without it prefill would run all three passes and drop to
roughly a third of these numbers.

## Verifying a running engine

1. The process command line carries `--loop-adapter <file> --loop-passes N`
   (and `--loop-prompt-split`); the Windows launcher banner labels it
   `loop-split, loop`.
2. A clean boot proves the load: `Loop4Hc::Load` is fatal on any tensor or
   field mismatch and logs no success line of its own.
3. Prefill at stock-class tok/s proves the split is active; decode at roughly
   half of stock proves the loop is active.
4. A live `/v1/chat/completions` returns a sane answer; `loop4hc_test` covers
   the loader, the F32/BF16 fold math and the rejection set offline.

## Console wiring

The `engine_console` repository: `console.html` sends `Loop`, `LoopPasses`
and `LoopPromptSplit` on **every** launch path — the gufo-win inventory
variants are `kind: "bubo"` + `keysOnly` and return from their branch early,
so the fields are added at the top of `formParams()`. `server.py`
`build_args` maps them to `-LoopAdapter <rec.loop>`, `-LoopPasses N` and
`-LoopPromptSplit`; `launcher.ps1` forwards them as `--loop-adapter`,
`--loop-passes` and `--loop-prompt-split` after checking the exe advertises
them.

## Files

- `src/models/qwen38_flash_next/loop4hc.{hpp,cpp}` — sidecar detection,
  validation, F32/BF16 reader, per-pass conditioning fold.
- `src/models/qwen38_flash_next/reference.cpp` — CPU reference loop (taps,
  entry/mixer depth attention, prompt-split cache copy).
- `src/models/qwen38_flash_next/kernels/rocm/kernels.hip.cpp` — `Loop4Bridge`
  and `Loop4Out`; declarations in `kernels.hpp`.
- `src/models/qwen38_flash_next/kernels/rocm/executor.cpp` — v3.0 pass driver
  in `ForwardBody` and `CopyStockLoopCaches`; `device_model.cpp`
  `Loop4Overlay` uploads the folded bridges into `DeviceLoop4`.
- `src/models/qwen38_flash_next/engine.cpp` / `engine.hpp` — dispatch on the
  sidecar version and the `loop_prompt_split` option.
- `tests/models/qwen38_flash_next/loop4hc_test.cpp` — synthetic checkpoint
  load/fold tests (F32 and BF16) and the rejection cases.
