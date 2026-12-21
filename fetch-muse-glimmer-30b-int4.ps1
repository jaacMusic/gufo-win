# One-shot fetch of the official Muse-Glimmer-1.5-30B INT4-Q4_K trunk (~14.6 GiB)
# from meta-models/Muse-Glimmer-1.5-30B-GGUF into $env:USERPROFILE\models\muse-glimmer-1.5-30b.
# Thin wrapper over the resumable, SHA-256-verified parallel downloader in
# fetch-qwen4-35b-dflash2.ps1: after an interruption, a rerun refetches only the
# missing 1 MiB ranges, and the finished file is verified before it keeps its name.
& "$PSScriptRoot\fetch-qwen4-35b-dflash2.ps1" `
  -Repo meta-models/Muse-Glimmer-1.5-30B-GGUF `
  -Name Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf `
  -Revision main `
  -Dest "$env:USERPROFILE\models\muse-glimmer-1.5-30b"
if ($LASTEXITCODE) { exit $LASTEXITCODE }
