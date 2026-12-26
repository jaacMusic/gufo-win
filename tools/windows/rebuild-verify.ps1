# rebuild-verify.ps1 - stop the running gufo engine, rebuild it, validate.
#
# One engine at a time: the weights do not fit twice in unified memory, and
# build\release\gufo.exe is locked while a serve/bench process runs. This
# script stops every gufo engine, rebuilds, then validates the fresh binary
# (diagnose + bench). Optional contract tests and serve restart.
#
#   powershell -ExecutionPolicy Bypass -File tools\windows\rebuild-verify.ps1
#   ... -Preset gpu-test -Tests        # also run the hosted contract suite
#   ... -SkipBench                     # stop + build only
#   ... -RestartServe                  # bring serve back up after validating
#   ... -Model <gguf> -BenchArgs @("--n-depth","0,16384")
param(
  [ValidateSet("release", "gpu-test")] [string]$Preset = "release",
  [string]$Model = "",
  [switch]$SkipBench,
  [switch]$Tests,
  [switch]$RestartServe,
  [int]$Port = 8888,
  [string[]]$BenchArgs = @()
)
$ErrorActionPreference = "Stop"
$repo = (Resolve-Path "$PSScriptRoot\..\..").Path
$exe = Join-Path $repo "build\$Preset\gufo.exe"
$failures = 0

function Report([string]$name, [bool]$ok, [string]$detail) {
  if ($ok) {
    Write-Host ("  ok    {0,-16} {1}" -f $name, $detail)
  } else {
    Write-Host ("  FAIL  {0,-16} {1}" -f $name, $detail) -ForegroundColor Red
    $script:failures++
  }
}

# Windows PowerShell 5.1 with $ErrorActionPreference=Stop turns any stderr
# write from a native exe into a terminating error. Relax EAP around native
# calls and judge success by the exit code instead.
function Invoke-Capture([scriptblock]$Block) {
  $prev = $ErrorActionPreference
  $ErrorActionPreference = 'Continue'
  try {
    $out = @(& $Block 2>&1 | ForEach-Object { "$_" })
  } finally {
    $ErrorActionPreference = $prev
  }
  [pscustomobject]@{ Output = $out; Code = $LASTEXITCODE }
}

# --- 1. Stop every gufo engine --------------------------------------------------
$names = @("gufo", "gufo-a3b")
$procs = @(Get-Process -Name $names -ErrorAction SilentlyContinue)
if ($procs.Count -gt 0) {
  foreach ($p in $procs) {
    Write-Host ("stopping {0} (PID {1}, {2:N1} GiB)" -f $p.ProcessName, $p.Id, ($p.WorkingSet64 / 1GB))
    Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
  }
  $deadline = (Get-Date).AddSeconds(60)
  while ((Get-Date) -lt $deadline) {
    if (@(Get-Process -Name $names -ErrorAction SilentlyContinue).Count -eq 0) { break }
    Start-Sleep -Milliseconds 500
  }
  Start-Sleep -Seconds 2  # let the driver reclaim the GPU carve
  $left = @(Get-Process -Name $names -ErrorAction SilentlyContinue)
  Report "stop-engine" ($left.Count -eq 0) $(if ($left.Count -eq 0) { "engine stopped" } else { "still running: PID $($left.Id -join ', ')" })
} else {
  Write-Host "no gufo engine running"
  Report "stop-engine" $true "nothing to stop"
}
# --- 2. Rebuild -------------------------------------------------------------------
# serve is restarted on every exit path so the box is never left without its
# engine (the user should not have to start it by hand after a failure).
$hadEngine = $procs.Count -gt 0
try {
  if ($failures -gt 0) { exit 1 }  # engine still up after a failed stop; nothing to restart

  Write-Host "`nbuilding preset $Preset ..." -ForegroundColor Cyan
  $buildFailed = $false
  try {
    & (Join-Path $PSScriptRoot "build.ps1") -Preset $Preset
  } catch {
    $buildFailed = $true
    Write-Host $_ -ForegroundColor Red
  }
  Report "build" (-not $buildFailed -and (Test-Path $exe)) $(if ($buildFailed) { "see error above" } elseif (Test-Path $exe) { "{0:yyyy-MM-dd HH:mm}" -f (Get-Item $exe).LastWriteTime } else { "$exe missing" })
  if ($failures -gt 0) { exit 1 }

  # --- 3. Validate --------------------------------------------------------------
  # 3a. The fresh engine starts and the GPU is usable.
  $diagRun = Invoke-Capture { & $exe diagnose --section gpu }
  $diagCode = $diagRun.Code
  $diag = $diagRun.Output
  $gpuLine = ($diag | Where-Object { $_ -match "GPU Architecture" } | Select-Object -First 1)
  $supported = [bool]($diag | Where-Object { $_ -match "Compatibility Verdict: \[supported\]" })
  Report "diagnose" (($diagCode -eq 0) -and $supported) $(if ($gpuLine) { ($gpuLine -replace "^\S+\s*:\s*", "") } else { "exit $diagCode" })

  # 3b. Bench the model this box serves.
  if (-not $SkipBench) {
    if (-not $Model) {
      $Model = Join-Path $env:USERPROFILE "models\qwen4-35b-a3b\UD-Q4_K_XL\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
    }
    if (-not (Test-Path $Model)) { throw "model not found: $Model (pass -Model)" }
    Write-Host "`nbench: $Model" -ForegroundColor Cyan
    $benchRun = Invoke-Capture {
      & $exe bench --model $Model --n-prompt 2048 --n-gen 128 `
        --repetitions 1 --temperature 0 @BenchArgs
    }
    $benchCode = $benchRun.Code
    $benchOut = $benchRun.Output
    $benchOut | ForEach-Object { Write-Host "  $_" }
    $tg = @($benchOut | Select-String -Pattern "\|\s*tg128\s*\|\s*([\d.]+)" |
      ForEach-Object { [double]$_.Matches[0].Groups[1].Value })
    $pp = @($benchOut | Select-String -Pattern "\|\s*pp2048\s*\|\s*([\d.]+)" |
      ForEach-Object { [double]$_.Matches[0].Groups[1].Value })
    Report "bench" ($benchCode -eq 0 -and $tg.Count -gt 0) $(if ($tg.Count -gt 0) {
      "tg128=$([math]::Round($tg[0],1)) t/s" + $(if ($pp.Count -gt 0) { ", pp2048=$([math]::Round($pp[0],1)) t/s" } else { "" })
    } else { "exit $benchCode" })
  }

  # 3c. Optional hosted contract suite (cpu-test preset).
  if ($Tests) {
    Write-Host "`nrunning check-pr (contract suite) ..." -ForegroundColor Cyan
    $prRun = Invoke-Capture { & cmake --build --preset pr }
    $prRun.Output | Select-Object -Last 6 | ForEach-Object { Write-Host "  $_" }
    Report "check-pr" ($prRun.Code -eq 0) "exit $($prRun.Code)"
  }
} finally {
  # Bring serve back up if it was running before we stopped it.
  if ($hadEngine -and @(Get-Process -Name $names -ErrorAction SilentlyContinue).Count -eq 0) {
    Write-Host "`nrestart serve on port $Port ..." -ForegroundColor Cyan
    try {
      & (Join-Path $PSScriptRoot "serve-session.ps1") -Action Start -Port $Port
    } catch {
      Write-Host "serve restart failed: $_" -ForegroundColor Yellow
    }
  } elseif ($RestartServe -and @(Get-Process -Name $names -ErrorAction SilentlyContinue).Count -eq 0) {
    Write-Host "`nrestart serve on port $Port ..." -ForegroundColor Cyan
    & (Join-Path $PSScriptRoot "serve-session.ps1") -Action Start -Port $Port
  }
}

Write-Host ""
if ($failures -gt 0) {
  Write-Host "$failures validation failure(s)." -ForegroundColor Red
  exit 1
}
Write-Host "rebuild + validation OK." -ForegroundColor Green
exit 0
