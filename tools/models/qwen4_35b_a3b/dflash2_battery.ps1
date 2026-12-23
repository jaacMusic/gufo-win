# DFlash2 benchmark battery for Qwen4-35B-A3B (mission: continuous validation).
# One engine process at a time; runs are sequential. Greedy = --temperature 0.
# Sampled arm matches RadixArk eval settings: T=1.0, top-p 0.95, top-k 20, seed 42.
$ErrorActionPreference = 'Continue'
$env:PATH = (Resolve-Path 'build\gpu-test').Path + ';C:\TheRock\build\bin;C:\vcpkg\installed\x64-windows\bin;' + $env:PATH
$gufo = (Resolve-Path 'build\gpu-test\gufo.exe').Path
$M = "$env:USERPROFILE\models\qwen4-35b-a3b\UD-Q4_K_XL\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
$D = "$env:USERPROFILE\models\qwen4-35b-a3b-dflash2\Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf"
$MT = "$env:USERPROFILE\models\qwen4-35b-a3b\MTP\mtp-Qwen4-35B-A3B-Q5_K.gguf"
$S = '--temperature 1.0 --top-p 0.95 --top-k 20 --seed 42'

function Run-Bench([string]$id, [string]$desc, [string]$extra) {
  Write-Host "=== $id : $desc ==="
  $bargs = @('bench', '--model', $M, '--n-prompt', '128', '--n-gen', '64',
             '--repetitions', '1') + ($extra -split ' ' | Where-Object { $_ })
  & $gufo @bargs 2>&1
  Write-Host "--- $id exit: $LASTEXITCODE ---"
}

# Paths contain no spaces; no quoting needed after -split.
$df = '--speculative dflash2 --dflash-model'
Run-Bench 'B01' 'AR greedy 128/64 d0'        "--speculative off"
Run-Bench 'B02' 'DFlash2 greedy 128/64 d0'   "$df $D"
Run-Bench 'B03' 'AR greedy 128/64 d4096'     "--speculative off --n-depth 4096"
Run-Bench 'B04' 'DFlash2 greedy 128/64 d4096' "$df $D --n-depth 4096"
Run-Bench 'B05' 'MTP greedy 128/64 d0'       "--speculative mtp --mtp-model $MT"
Run-Bench 'B06' 'MTP greedy 128/64 d4096'    "--speculative mtp --mtp-model $MT --n-depth 4096"
Run-Bench 'B07' 'AR sampled 128/64 d0'       "--speculative off $S"
Run-Bench 'B08' 'DFlash2 sampled 128/64 d0'  "$df $D $S"
Run-Bench 'B09' 'AR sampled 128/64 d4096'    "--speculative off --n-depth 4096 $S"
Run-Bench 'B10' 'DFlash2 sampled 128/64 d4096' "$df $D --n-depth 4096 $S"
Run-Bench 'B11' 'AR greedy 128/64 d16384'    "--speculative off --n-depth 16384"
Run-Bench 'B12' 'DFlash2 greedy 128/64 d16384' "$df $D --n-depth 16384"
Run-Bench 'B13' 'DFlash2 fixed-policy 128/64 d4096' "$df $D --n-depth 4096 --draft-policy fixed"
Run-Bench 'B14' 'DFlash2 adaptive draft-tokens=3 d4096' "$df $D --n-depth 4096 --draft-tokens 3"
Run-Bench 'B15' 'DFlash2 adaptive draft-tokens=5 d4096' "$df $D --n-depth 4096 --draft-tokens 5"
Write-Host '=== BATTERY COMPLETE ==='