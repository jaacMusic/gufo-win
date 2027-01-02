# Agnes-3.1-Flash

Hybrid recurrent/QSA mixture-of-experts text and image model on gfx1151.
Supported target: `Preyazz/Agnes-3.1-Flash-GGUF` **Q4_K_M** with the optional
BF16 `mmproj` vision projector. It uses the shared `qwen4exp` executor as its
own 48-trunk-layer profile; shared architecture and quantization notes are in
[the engine guide](../qwen4exp-engine.md).

Status: profile, template, weight layout and in-file MTP are supported and
measured at greedy benchmark level; see [benchmarks](BENCHMARKS.md) and
[experiments](EXPERIMENTS.md).

## Files

| File | Size | Purpose |
| --- | --- | --- |
| `Agnes-3.1-Flash-Q4_K_M.gguf` | 38,742,420,832 B (36.1 GiB) | Single-file target with in-file MTP block (`blk.48`) and Q4_0 PLE table |
| `mmproj-Agnes-3.1-Flash-BF16.gguf` | 902,822,272 B (0.8 GiB) | Vision projector |

The single file carries its MTP block (`blk.48`), so no separate sidecar is
needed. Point `--mtp-model` at the trunk file itself:

## Download

```powershell
powershell -ExecutionPolicy Bypass -File fetch-agnes-3.1-flash-q4_k_m.ps1
powershell -ExecutionPolicy Bypass -File fetch-agnes-3.1-flash-mmproj-bf16.ps1
```

Or directly:

```sh
hf download Preyazz/Agnes-3.1-Flash-GGUF \
  --revision 4e4ee8caf271a225683015ac439d7dd78ea51e1c \
  Agnes-3.1-Flash-Q4_K_M.gguf mmproj-Agnes-3.1-Flash-BF16.gguf \
  --local-dir models/agnes-3.1-flash
```

## Load and run

From the repository root on Windows:

```powershell
$MODEL = "$env:USERPROFILE\models\agnes-3.1-flash\Agnes-3.1-Flash-Q4_K_M.gguf"
$MMPROJ = "$env:USERPROFILE\models\agnes-3.1-flash\mmproj-Agnes-3.1-Flash-BF16.gguf"

tasklist /fi "imagename eq gufo.exe"
build\release\gufo.exe prompt --model $MODEL --mmproj $MMPROJ `
  --speculative mtp --mtp-model $MODEL --draft-tokens 6 `
  -p "Say hello in one short sentence." -n 32 -t 0 --think off
build\release\gufo.exe serve llm --model $MODEL --mmproj $MMPROJ `
  --speculative mtp --mtp-model $MODEL --draft-tokens 6 `
  --served-model-name Preyazz/Agnes-3.1-Flash --context 131072
```

`tools\windows\start.ps1` detects the target as the `agnes` family, pairs the
`mmproj` automatically and enables the in-file MTP block (`-MtpInModel` is also
accepted). The chat template defaults to `xhigh` reasoning effort, keeps
low/medium/high/xhigh distinct (medium is printed as `high`), and emits its
fixed identity system block after the effort block.
