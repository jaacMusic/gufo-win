# One-shot fetch of the unsloth Qwen4-35B-A3B UD-Q4_K_XL trunk, shard 1 of 2 (~23.4 GiB)
# from unsloth/Qwen4-35B-A3B-GGUF at main into $env:USERPROFILE\models\qwen4-35b-a3b.
# Thin wrapper over the resumable, SHA-256-verified parallel downloader in
# fetch-qwen4-35b-dflash2.ps1: after an interruption, a rerun refetches only the
# missing 1 MiB ranges, and the finished file is verified before it keeps its name.
# main moves: on 2026-12-28 it resolved to b068eecc, whose shard 1 differs from the
# 3260a77d copy on disk, so this run replaces that file. Pin -Revision on the engine
# for a reproducible fetch.
# shortcut: shard 1 only, as requested; loading also needs -00002-of-00002.gguf from the same folder.
& "$PSScriptRoot\fetch-qwen4-35b-dflash2.ps1" `
  -Repo unsloth/Qwen4-35B-A3B-GGUF `
  -Name UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf `
  -Revision main `
  -Dest "$env:USERPROFILE\models\qwen4-35b-a3b"
if ($LASTEXITCODE) { exit $LASTEXITCODE }
