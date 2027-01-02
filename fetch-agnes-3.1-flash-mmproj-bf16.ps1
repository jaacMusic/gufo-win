# One-shot fetch of the Preyazz Agnes-3.1-Flash BF16 vision projector (mmproj,
# ~0.84 GiB) from Preyazz/Agnes-3.1-Flash-GGUF into
# $env:USERPROFILE\models\agnes-3.1-flash (the downloader creates the folder and
# its .parts staging area itself).
# Thin wrapper over the resumable, SHA-256-verified parallel downloader in
# fetch-qwen4-35b-dflash2.ps1: after an interruption, a rerun refetches only the
# missing 1 MiB ranges, and the finished file is verified before it keeps its name.
# main moves: the repo was created 2026-12-31 and main resolved to
# 4e4ee8caf271a225683015ac439d7dd78ea51e1c that day; main has since advanced but
# this blob is unchanged (902822272 bytes, SHA-256 166d38a5...75c85), so the pin
# is kept to match fetch-agnes-3.1-flash-q4_k_m.ps1.
& "$PSScriptRoot\fetch-qwen4-35b-dflash2.ps1" `
  -Repo Preyazz/Agnes-3.1-Flash-GGUF `
  -Name mmproj-Agnes-3.1-Flash-BF16.gguf `
  -Revision 4e4ee8caf271a225683015ac439d7dd78ea51e1c `
  -Dest "$env:USERPROFILE\models\agnes-3.1-flash"
if ($LASTEXITCODE) { exit $LASTEXITCODE }