# One-shot fetch of the Preyazz Agnes-3.1-Flash Q4_K_M trunk (~36.1 GiB) from
# Preyazz/Agnes-3.1-Flash-GGUF into $env:USERPROFILE\models\agnes-3.1-flash
# (the downloader creates the folder and its .parts staging area itself).
# Thin wrapper over the resumable, SHA-256-verified parallel downloader in
# fetch-qwen4-35b-dflash2.ps1: after an interruption, a rerun refetches only the
# missing 1 MiB ranges, and the finished file is verified before it keeps its name.
# main moves: the repo was created 2026-12-31 and main resolved to
# 4e4ee8caf271a225683015ac439d7dd78ea51e1c that day, whose Q4_K_M blob is
# 38742420832 bytes, SHA-256 061654ce...dec060ed.
& "$PSScriptRoot\fetch-qwen4-35b-dflash2.ps1" `
  -Repo Preyazz/Agnes-3.1-Flash-GGUF `
  -Name Agnes-3.1-Flash-Q4_K_M.gguf `
  -Revision 4e4ee8caf271a225683015ac439d7dd78ea51e1c `
  -Dest "$env:USERPROFILE\models\agnes-3.1-flash"
if ($LASTEXITCODE) { exit $LASTEXITCODE }