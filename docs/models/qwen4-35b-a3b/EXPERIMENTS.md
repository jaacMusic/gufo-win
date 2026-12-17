# Qwen4-35B-A3B experiments

Short decisions behind the Qwen4 port. Dates are 2026-12-04 unless noted.

## One engine, profile whitelist

**Tried:** a second executor for Qwen4. **Chosen:** add `qwen4_35b_a3b` next to
`qwen38_flash_next` in `Config::FromGguf` and share the executor.

The architecture, recurrent/QSA layout, hyper-connections, router, PLE and MTP
are the same code with different constants. A second engine would duplicate the
largest and least stable part of the model. The directory name
`qwen38_flash_next` is kept to avoid a wide mechanical rename; the profile table
is the supported-model list.

The tradeoff is that geometry checks are centralized and must be extended
deliberately. A model outside both profiles is rejected instead of silently
running with a guessed shape.

## Fused tensor views, not copies

**Tried:** materialize the fused HC/QKV/gate/beta/alpha tensors as separate
buffers. **Chosen:** `Binder::Rows` creates sub-ranges of the mapped tensor.

The converter concatenates whole output rows, so a row offset is exact for the
K-quant formats involved. Views avoid a copy, avoid extra load memory and keep
the old code's `TensorRef` interface. The risk is a wrong row order; it is
pinned by the llama.cpp converter's merge order and checked by the fact that
load and generation produce coherent text.

## Q5_K token embedding to Q8_0

**Tried:** teach the embedding path Q5_K. **Chosen:** re-encode to Q8_0 at load.

`SmallType` is the embedding kernel's compact format set (BF16/F16/Q8_0/F32).
Adding Q5_K there would touch every embedding consumer for one tensor. The
conversion costs about 0.2 GiB and a small amount of rounding. A native Q5_K
embedding path remains future work if the memory or accuracy becomes material.

## Native Q6_K routed-down experts

**Tried first:** re-encode the eight Q6_K `ffn_down_exps` tensors to Q8_0 at
load, because no production routed kernel read Q6_K (the first smoke test
failed at `blk.32.ffn_down_exps.weight`). **Chosen 2026-12-16:** decode Q6_K
natively in the routed kernels and drop the re-encode.

The general routed WMMA kernel grew a Q6_K branch (two code planes per block,
packed `d` halves, 64-row tiles) plus the MMQ and vector tiers, mirroring the
Q4_K/Q5_K plumbing; upstream's separate 128-row down kernel was not needed
because the 64-row and 48-row tiles stay bit-identical at the model shape
(2048x512). The routed ops test pins the vector tier to F64 dots over the
q8_1 activations and the tile widths to each other. Same-day A/B: pp2048 +4%,
MTP tg128 +8%, AR tg128 within noise, load 22 s -> 11 s, and the re-encode's
~0.5 GiB of device memory and rounding are gone; native logits are the exact
Q6_K weights. See [benchmarks](BENCHMARKS.md).

## Wide-prefill WMMA block scoring, with exact-selection repair

**Tried:** keep the scalar FP32 indexer scorer for wide prefill. **Chosen
2026-12-16:** port upstream `858548287`'s F16 WMMA block scorer for wide
prefill (`10e3a167`), then complete it with upstream #1928 (`4ec24c679`)'s
exact-selection repair, which the ported branch predates.

Upstream measured a bit-exact FP32 LDS-tiled rewrite of the same scorer as a
regression, so the scalar kernel is compute-bound and F16 queries are the win.
The WMMA scores are ~5e-3 (relative) from the F32 sums, so shipping the scorer
without the repair risks silent top-k boundary flips at depth; the repair
records each key dimension's largest F16 magnitude (`key_max`), bounds every
score's error from it, and rescores the threshold band exactly with the scalar
routine — the selection equals the exact scorer's bit for bit, with band
overflow rescoreing the whole span. The ported branch's tiling is replaced by
#1928's 32-row workgroups with 128-key LDS-staged chunks, and the gate is
internal (`n_tokens > 8`), so decode and draft verification (8 rows at the
default 7 draft tokens) stay on the scalar kernel and decode output is
bit-identical. Local same-session A/B: the repair keeps every prefill cell at
or above the scalar base (pp32768 +0.5%, pp131072 +2.0%) and gives back
≤0.8% of the no-repair port's numbers. `--validate-prefill 512` is identical
to the base arm (rmse 0.5386, cosine 0.9909) and a greedy 64-token continuation
is byte-identical to the pre-port binary. The 131072-token prefill completes on
this tree; upstream's larger wins (pp131072 +5.1%) sit on their faster prefill
base. See [benchmarks](BENCHMARKS.md).

## Qwen4 fast paths

**Tried:** keep the generic kernels for the first working port.
**Chosen:** once the port passed, extend the specialized paths to the Qwen4
geometry, following upstream's Qwen4 pass (gufo#1614).

| Change | Geometry | Effect |
| --- | --- | --- |
| `WmmaCausalAttention` packs 4 queries x 8 heads | 16 heads / 2 KV | most of the prefill gain |
| Fused attention, SSM+conv, HC down and HC mix prefill GEMMs | 2048 hidden, 256 rank, 12288 SSM rows | rest of the prefill gain |
| One-launch HC decode mixer | rank 256 | decode at depth 0 |
| Q5_K in the routed down kernel at 64-token tiles | expert_ff 512 | prefill at depth |
| Q5_K down view, four rows per wave in MMQ | layers 0-7 (IQ4_XS gate/up) | prefill at depth |

Registered bench (`-p 2048 -n 128 -r 2`, UD-Q4_K_M, AR): 1453 -> 2743 pp2048,
53.2 -> 61.6-63.0 tg128 at depth 0; 1650 -> 1982 pp, 57.4 -> 58.6 tg at 8192;
1496 -> 1809 pp, 52.9 -> 54.8 tg at 32768.

Decode now beats upstream's published Qwen4 numbers at depth 0 and 8192.
Prefill is still behind at depth because the sparse indexer path is the general
one; that is not a Qwen4-specific gap.

## Reviewed and not taken

- **Native Q6_K output head** (#1696/#2018): tried on local UD-Q4_K_XL
  with dp4a (5-rep AR tg128 62.60 -> 61.12, MTP 77.07 -> 68.46 tok/s) and
  upstream int8 WMMA (AR 61.77 -> 60.42, MTP 76.78 -> 66.70); rejected both
  and kept Q8_0 re-encode. Prefill stayed within noise and copies fell
  0.92 -> 0.62 GiB, but decode regressed at every width. Native logits are the
  exact Q6_K weights instead of the lossy Q8_0 copy; code was removed.
- **F16 SSM output-projection route** (+0.6-0.9% upstream): needs an
  `input_stride` dense variant this executor never calls.
- **Built-in MTP from `blk.40`** (upstream: +8%, saves the 2 GiB sidecar): the
  built-in block is Q5_K and dense Q5_K has no decode kernel here; it needs
  upstream's load-time Q8_0 re-encode. The Q8_0 sidecar already gives the
  speedup, so the loader stays sidecar-only.
- **MTP draft vocabulary 65,536** and **unrolled Q6_K head GEMV**: rejected
  upstream; not repeated.

## Tokenizer `qwen4`

**Tried:** treat `qwen4` like `qwen35`. **Chosen:** same splitting, plus an
exact-token check before BPE.

llama.cpp maps both pre-tokenizer names to QWEN35 but enables `ignore_merges`
only for `qwen4`. The test uses a word that is one whole token but would be
split by BPE: `qwen4` must emit the whole token, `qwen35` must not. The old
behavior is unchanged.

## Chat template deferred

**Tried:** recognize the Qwen4 template in the same change. **Chosen:** defer it
and document the fallback.

The template changes system-prompt text, reasoning framing, tool-call XML and
generation prompt. Recognizing the hash without implementing those semantics
would be worse than the current explicit legacy path. Load and HTTP generation
work now; template work is a separate, testable change.

## MTP sidecar

**Tried:** read the MTP block from `blk.40` in the target GGUF. **Chosen:** keep
the existing sidecar flow.

The target contains a nextn block, but the loader intentionally binds only the
trunk and `MtpWeights::Bind` expects a separate reader. The Q8_0 sidecar passes
the same profile and `MtpMatches`, so no new code path is needed. Loading MTP
from the target would be a separate feature, not a Qwen4 requirement.

## Qwen3.8 compatibility

No old profile value, tensor name fallback or Qwen35 tokenizer branch was
removed. The config test still covers the old profile. A full Qwen3.8 run is a
release check, not a reason to duplicate code paths during the port.

## Router projection and top-k fusion

**Tried:** port mikealanni `3a23ee62` (`RouterFused`): for 1–8 decode rows the
router projection and its top-k selection run in one launch, saving one launch
per layer (40 per token). **Chosen:** retain. The projection and softmax/top-k
bodies are shared with the existing `SmallGemm`/`RouterTopK` kernels, so logits,
ids and weights are bit-identical; tests cover F32/F16/BF16, widths 1–8,
aligned and scalar paths, guards, replay and uncovered-shape rejection. Local
UD-Q4_K_XL `-p 2048 -n 128`: AR tg128 62.89→63.18 tok/s (+0.46%, 5 reps), MTP
tg128 78.52→78.99 (+0.60%, 5 reps); depth 8192/32768 within noise; prefill
unchanged.

**Rejected:** cooperative 4 KB LDS F16/BF16 `SmallGemm` (upstream #1937
`bfcd8e8c`). The fork's tokens-specialized `kWhole` vector path was faster at
every runtime shape (e.g. BF16 8192×2048 n=1 42.2 µs vs 49.7 µs), and full-model
AR/MTP regressed about 2%, so the route was deleted.

## WMMA wide-prefill attention: gate on causal extent, not mask stride

**Tried:** porting upstream's multi-pass wide-prefill attention kernel.
**Chosen 2026-12-16:** fix the fork's existing WMMA attention gate so wide
prefills reach it (`650126d19`).

After the block-scorer repair (`095ece239`), wide prefills still ran per-token
attention: `WmmaCausalAttention` refused every masked launch whose
`mask_words` exceeded the 2048-word LDS union, but `mask_words` is the
model-wide mask row stride — 8192 words for this GGUF's 1048576-token
`context_length` — not the capacity the kernel uses. The union kernel's mask
reads are bounded by the launch's causal extent, and the union holds at most
2048 words, so gating on the extent (`ceil(ceil((start_pos + n_tokens) /
ratio) / 32)`) accepts exactly the launches that fit. An old accepted launch
is always still accepted; sessions beyond 262144 tokens are still refused.

Traced runs gained `ph-attncore` marks on all 20 QSA layers (previously
zero); masked prefill cells gained +41–74%, to within 4% of an upstream-base
`5bf9661e` binary on the same host; unmasked pp2048 and tg128 run different
code paths and are unchanged. The attention unit tests (16-head Qwen4
geometry, dense/masked/sparse, worst error 3.3e-4) and the bit-exact
select-ops test pass unchanged. `--validate-prefill 512` is bit-identical to
the pre-fix binary (all rows dense at 512). See [benchmarks](BENCHMARKS.md).

**Quality caveat, pre-existing:** `--validate-prefill` rmse against the
sequential reference grows with depth in this tree (0.54 at 512, 0.67 at 2048,
0.94 at 4096) while an upstream-base binary shrinks (0.55, 0.51, 0.40). The
divergence predates the gate fix — the pre-fix binary already shows 0.82 at
4096 with no sparse-WMMA involvement — and the fix moves the 4096 cell from
over the repo's max-error gate (5.03) to passing (4.82). The root cause of
the fork's batch-vs-reference divergence at depth is still open; it is the
next quality-axis item.
