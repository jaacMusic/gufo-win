# Agnes-3.1-Flash benchmarks

Status: first retained numbers for the single-file `Q4_K_M` artifact on
`gfx1151`. They qualify the profile and the in-file MTP block.

## Environment

| Item | Value |
| --- | --- |
| Date | 2026-12-31 |
| OS | Windows 11 |
| GPU | AMD Strix Halo `gfx1151` |
| Build | Release, `build\release\gufo.exe` |
| Target | `Preyazz/Agnes-3.1-Flash-GGUF` `4e4ee8c`, `Q4_K_M` (36.1 GiB) |
| MTP | In-file `blk.48`, 6 draft tokens |
| Sampling | Greedy (`temperature=0`) |

## Throughput

`gufo bench -p 2048 -n 128 -r 3 --temperature 0`, same binary and artifact,
one engine process at a time:

| Arm | pp2048 | tg128 | Load |
| --- | --- | --- | --- |
| AR | 2393.00 +/- 6.01 | 58.20 +/- 0.12 | 9.46 s |
| MTP, 6 drafts | 2346.98 +/- 2.86 | 81.25 +/- 0.42 | 9.60 s |
| MTP, 4 drafts | 2341.87 +/- 6.55 | 81.28 +/- 0.36 | 9.60 s |

MTP raises decode by 39.6% (58.20 -> 81.25 tok/s) and costs about 1.9% prefill.
The 4- and 6-draft arms are within the printed bars; a single-run sweep over
4/5/6/7 drafts measured 80.80/80.38/80.73/80.75 tok/s. The launcher keeps 6,
matching the shared Qwen4 default.

## Quality and serving checks

- Two greedy 64-token prompts produced byte-identical text under AR and MTP;
  only the printed load time differed.
- `serve` with `--speculative mtp --mtp-model <trunk>` answered a greedy
  `/v1/chat/completions` request (`Hello! How can I help you today?`,
  269 prompt / 9 completion tokens): 84.54 tok/s decode, 10 drafted, 6 accepted.
- Load re-encodes the Q4_K `nextn.eh_proj` tensor to Q8_0 through the shared
  `DenseCopy` path; same-file `--mtp-model` adds no sidecar file.

See [experiments](EXPERIMENTS.md) for the changes and rejected options.
