# Agnes-3.1-Flash experiments

## 2026-12-31: enable the in-file MTP block

The `Q4_K_M` file already carries its full MTP block at `blk.48`
(`nextn_predict_layers=1`), but the runtime rejected
`blk.48.nextn.eh_proj.weight` (Q4_K) and the loader had no Q4_K re-encode path
for dense MTP tensors. The launcher also treated the family as having no MTP.

Changes:

- `weights.cpp`: accept Q4_K for `nextn.eh_proj` only (the shared dense list
  stays unchanged, so other dense projections keep their previous contract).
- `device_model.cpp`: re-encode a Q4_K `DenseCopy` to Q8_0 with
  `DequantizeQ4_K`, mirroring the existing Q5_K MTP path.
- `inventory.ps1`: set `HasMtp` for the 48-trunk `agnes` family.
- `launcher.ps1`: expose MTP for Agnes, accept it in `-MtpInModel`, and emit
  `--speculative mtp --mtp-model <trunk> --draft-tokens 6`.

Measured (`gufo bench -p 2048 -n 128 -r 3 --temperature 0`, greedy):

| Arm | pp2048 | tg128 |
| --- | --- | --- |
| AR | 2393.00 +/- 6.01 | 58.20 +/- 0.12 |
| MTP | 2346.98 +/- 2.86 | 81.25 +/- 0.42 |

Greedy text matched AR on two 64-token prompts, and a `serve` request with MTP
reported 10 drafted / 6 accepted tokens. No extra switch was added: MTP uses
the existing `--speculative mtp --mtp-model <file>` contract, and the launcher
discovers the in-file block automatically.

Draft depth 4/5/6/7 measured 80.80/80.38/80.73/80.75 tok/s in the initial
single-run sweep; `-r 3` showed 4 and 6 drafts equal within noise, so the
shared 6-draft default is kept. The Q4_0 PLE table and other trunk hot spots
were not changed or profiled further in this session.
