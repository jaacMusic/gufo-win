# Strata-HotRod review (2026-11-25)

Review of `github.com/sangharshadhyeta/Strata-HotRod` @ `4ea40f1d` (2026-11-24,
MIT), a fork of `Niko1221/Strata` that runs Qwen3.8-Flash-Next 125B on a 12 GB
card, 30 GB of RAM and an NVMe by streaming experts from the SSD. Qwen stays on
`main`; DeepSeek-V4.1-Flash (341 GB) lives on `upstream-dsv41` with its own
engine. The two branches are ported by hand between each other.

Their constraint is memory; ours is not. HotRod exists to answer a 78-111 GB
model from ~42 GB of fast memory: stand-in experts, learned look-ahead,
card/RAM/SSD tiers, cross-layer swap, double slots, low-rank copy sidecars, PLE
on SSD, elastic VRAM and a live batch. Gufo holds the 111 GB Qwen pack and the
80.76 GiB DeepSeek-V4-Flash pack resident on a 128 GB Strix Halo. None of that
machinery has a local trigger, and importing it would add a second memory
regime to maintain.

## Ported

None.

## Already ours

| Item | Evidence |
| --- | --- |
| Probabilistic draft acceptance (`--spec-prob-accept`; batch form in `d250aa39`) | Lossless sampled rejection sampling in `src/core/speculative/speculative_verifier.cpp`: `Uniform() * draft_probability < target_probability`, residual sample on a reject, per-request RNG. `src/core/speculative/draft_backend.hpp` documents the lossless proposal distribution. |
| Prompt-cache LRU survives a restart (`ac1ade5f`) | `continuation_disk_store.cpp:1353` `TouchEntry` updates `last_access` and calls `utimensat(..., AT_SYMLINK_NOFOLLOW)`; `IndexExistingFiles` reads `last_write_time`. Their bug (the time kept only in memory) cannot occur. |
| Unreadable cache metadata is dropped, not fatal (`ac1ade5f`) | Same file: every image is checksum/parse verified before indexing; a failure is `RemoveFileOnly` + `kCorrupt`. There is no JSON sidecar that could be a non-object. |
| Non-finite `max_tokens` refused (`S-03`) | `sampling_request.hpp` `ReadSamplingInteger` rejects `!std::isfinite(number)`, fractional and out-of-range values; `json.hpp` `as_size` also rejects non-finite/negative/fractional. |
| GGUF string/array bounds (`f89b0f1a`) | `src/core/gguf_reader.cpp` `ReadString`/`ReadPod` test `offset > size || len > size - offset` after every length read; no `pos + n` wrap. |
| Speculative window stops at EOS and at the remaining budget (`#4677`, `32fe2a3d`) | `speculative_verifier.cpp` bounds the draft by `max_emitted_tokens - 1`, breaks on `IsStopToken`, commits `accepted_count + 1` only when the chunk completes, and does not commit the bonus token as input. |
| MMQ row-table over-read (`PR #5108`, `32fe2a3d`) | `qfn_mmq.hip.cpp:155,297` sets `const bool use_stream_k = false`, so llama.cpp's stream-k fixup does not run. `mmid.hip.cpp` is our own rank/scatter scan, not the fixup. |
| Shared-expert combine rounding (`0ae3618a`) | Their `__fmul_rn` is the `__else` branch for nvcc, which ignores `#pragma clang fp contract(off)`. Our `HcCombineMoeF16Kernel` (`kernels.hip.cpp:859-920`) builds with clang only and its CPU/GPU parity is defined by the existing tests; forcing `__fmul_rn` would change rounding against that reference without a measured or quality reason. |
| bf16 NaN conversion (`d50f9390`) | No bf16 conversion path in the model math; Gufo uses F16. |
| PLE shard identity (`51d1cc26`) | No PLE/Engram reader; neither Qwen nor DeepSeek-V4-Flash has that path here. |
| STOP before QUIT (`ac1ade5f`), stdin write lock (`F-04`) | The server is in-process; there is no engine stdin/QUIT protocol. Shutdown joins workers and drains the disk store. |
| Config file `0600` (`S-02`), `O_NOFOLLOW` timeline file (`S-04`) | No persisted API-key config and no timeline control file. The cache directory is `0700` (`continuation_disk_store.cpp:654`). |

## Evaluated and rejected

| Item | Reason |
| --- | --- |
| Three-tier expert streaming, stand-ins, cross-layer swap, layout-by-miss, low-rank sidecar, pin segments, peer tier, double slots, elastic VRAM, live `BATCHSET`, online tuner/calibration | All of it serves weights larger than RAM. Ours are resident (111 GB Qwen, 80.76 GiB DeepSeek-V4-Flash); adding the streamed regime would cost a second memory plan and read path with no local trigger. |
| Learned look-ahead predictors (`predictor-qwen38-iq3s-v3`, 89/81/74% guessed) | Predicts which experts to fetch from SSD. With every expert resident there is no fetch to predict. |
| Co-prefill (merge waiting short prompts into one layer-major prefill) | Our scheduler keeps prefill serial and checkpoints shared prefixes instead (`text_generation_scheduler.cpp:494`, `kSharedPrefixMinTokens = 512`). Merging prompts is a scheduler/engine matrix path, not a small port; revisit only if concurrent short-prompt traffic dominates. |
| gfx1151 hipBLASLt table (`tools/hip/gfx1151-hipblaslt-100401.txt`) | Calibrated for ROCm 7.14.1 / hipBLASLt `100401`; we build with TheRock ROCm 10.0.0 / clang 23 and `blaslt.cpp` asks the library for a workspace-free kernel per shape. Dense GEMMs are under 0.5% of prefill (see `STRATA-SPEC-REVIEW.md`), so a foreign-version table is not a win. |
| `--prompt-cache-tail` and `STRATA_CACHE_MESSAGE_BOUNDARY` | The continuation cache already keeps the request-end state and the longest shared-prefix checkpoints. The extra turn-boundary snapshot needs chat-message plumbing and helps only "edit the last user message" traffic, which has no measured demand here. |
| KV int8, `--kv-resident`, `--resident-cpu-experts` | KV placement/quantization for a streamed model. Ours is F16 and fully resident; the Strata review already rejected Q8 KV as a few percent for a new dequant path. |
| "Reading while you type" (`strata_prefill`) | The scheduler already supports incremental prefill and mid-prefill checkpoint restore; the HotRod API shape adds no local capability. |

## Reference value

If Gufo ever runs a pack that does not fit (the 341 GB DeepSeek-V4.1-Flash on a
smaller box is the obvious case), this is the branch to read first:
`docs/STRIX_HALO.md` for the gfx1151 memory plan, `docs/HOTROD-DETAILS.md` and
`docs/perf-ideas.md` for the measured trade-offs, and `docs/UPSTREAM_PORTS.md`
for the port ledger. Their review-fix commits also follow the discipline we use:
the finding read against the code, the check that ran, and what was not measured.
