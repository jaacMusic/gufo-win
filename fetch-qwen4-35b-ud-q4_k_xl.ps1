# One-shot fetch of the unsloth Qwen4-35B-A3B UD-Q4_K_XL trunk, shard 1 of 2 (~23.4 GiB)
# from unsloth/Qwen4-35B-A3B-GGUF at main into $env:USERPROFILE\models\qwen4-35b-a3b.
# Thin wrapper over the resumable, SHA-256-verified parallel downloader in
# fetch-qwen4-35b-dflash2.ps1: after an interruption, a rerun refetches only the
# missing 1 MiB ranges, and the finished file is verified before it keeps its name.
# main moves: on 2026-12-28 it resolved to b068eecc, whose shard 1 differs from the
# 3260a77d copy that was on disk, so this run replaced that file. Pinned to
# b068eeccbecff93347583944ec4d42bca763b8ce (Unsloth Dynamic 3.5): the fetched
# shard 1 verified SHA-256 a890a0e1...b40fd9ce on 2026-12-29, and shard 2 is the
# same blob (419b9385...08dc4b4) in both revisions.
# shortcut: shard 1 only, as requested; loading also needs -00002-of-00002.gguf from the same folder.
& "$PSScriptRoot\fetch-qwen4-35b-dflash2.ps1" `
  -Repo unsloth/Qwen4-35B-A3B-GGUF `
  -Name UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf `
  -Revision b068eeccbecff93347583944ec4d42bca763b8ce `
  -Dest "$env:USERPROFILE\models\qwen4-35b-a3b"
if ($LASTEXITCODE) { exit $LASTEXITCODE }
