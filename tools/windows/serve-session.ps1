# Session helper: stop / start / restart the gufo serve process, replaying the
# launcher's remembered plan (%LOCALAPPDATA%\gufo\launcher.json) so the engine
# this session uses is the one tools\windows\launcher.ps1 would start. Reads
# every user path at runtime; nothing machine-specific is hardcoded.
#
#   powershell -ExecutionPolicy Bypass -File tools\windows\serve-session.ps1            # restart
#   ... -Action Stop | Start | Status        -Port 8888            -Wait
#
# Not part of the product; safe to delete. One engine process at a time.
param(
  [ValidateSet("Stop", "Start", "Restart", "Status")]
  [string]$Action = "Restart",
  [int]$Port = 8888,
  [switch]$Wait
)
$ErrorActionPreference = "Stop"
$repo = (Resolve-Path "$PSScriptRoot\..\..").Path
$exe = Join-Path $repo "build\release\gufo.exe"
$planFile = Join-Path $env:LOCALAPPDATA "gufo\launcher.json"

function Get-Plan {
  if (-not (Test-Path -LiteralPath $planFile)) {
    throw "no launcher plan at $planFile; start serve once with tools\windows\launcher.ps1"
  }
  $j = Get-Content -LiteralPath $planFile -Raw | ConvertFrom-Json
  if (-not $j.Last) { throw "launcher plan has no Last entry; run launcher.ps1 once" }
  return $j.Last
}

function Get-Gufo {
  @(Get-Process -Name "gufo" -ErrorAction SilentlyContinue)
}

function Stop-Gufo {
  $procs = Get-Gufo
  if ($procs.Count -eq 0) { Write-Host "no gufo process running"; return }
  foreach ($p in $procs) {
    Write-Host ("stopping gufo PID {0}" -f $p.Id)
    Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
  }
  $deadline = (Get-Date).AddSeconds(30)
  while ((Get-Date) -lt $deadline) {
    if ((Get-Gufo).Count -eq 0) { Start-Sleep -Seconds 2; Write-Host "gufo stopped, GPU released"; return }
    Start-Sleep -Milliseconds 500
  }
  Write-Host "gufo still exiting after 30s" -ForegroundColor Yellow
}

function Start-Gufo {
  $plan = Get-Plan
  if (-not (Test-Path -LiteralPath $exe)) { throw "gufo.exe not found at $exe; build it first (tools\windows\build.ps1)" }
  $args = @($plan.Args)
  $pi = [array]::IndexOf($args, "--port")
  if ($pi -ge 0) { $args[$pi + 1] = "$Port" }
  $joined = ($args | ForEach-Object { if ($_ -match '\s') { '"' + ($_ -replace '"', '\"') + '"' } else { $_ } }) -join " "
  $logDir = Join-Path $repo "logs"
  if (-not (Test-Path -LiteralPath $logDir)) { $null = New-Item -ItemType Directory -Path $logDir }
  $stamp = Get-Date -Format "yyyyMMdd-HHmmss"
  $outLog = Join-Path $logDir "serve-$stamp.out.log"
  $errLog = Join-Path $logDir "serve-$stamp.err.log"
  Write-Host ("starting gufo serve on port $Port") -ForegroundColor Cyan
  Write-Host ("  $exe $joined") -ForegroundColor DarkGray
  Write-Host ("  logs: $outLog / $errLog") -ForegroundColor DarkGray
  $proc = Start-Process -FilePath $exe -ArgumentList $joined -RedirectStandardOutput $outLog `
    -RedirectStandardError $errLog -WindowStyle Hidden -PassThru
  Write-Host ("gufo PID {0}" -f $proc.Id) -ForegroundColor Green
  if ($Wait) { Wait-Ready -OutLog $outLog -ErrLog $errLog -Pid $proc.Id }
}

function Wait-Ready {
  param($OutLog, $ErrLog, $Pid)
  $deadline = (Get-Date).AddMinutes(5)
  Write-Host "waiting for serve to come up (event=listening / load_completed)..." -ForegroundColor Cyan
  while ((Get-Date) -lt $deadline) {
    if (-not (Get-Process -Id $Pid -ErrorAction SilentlyContinue)) {
      Write-Host "gufo exited before becoming ready; see $ErrLog" -ForegroundColor Red
      if (Test-Path -LiteralPath $ErrLog) { Get-Content -LiteralPath $ErrLog -Tail 20 | Write-Host }
      exit 1
    }
    $text = ""
    foreach ($f in @($OutLog, $ErrLog)) { if (Test-Path -LiteralPath $f) { $text += (Get-Content -LiteralPath $f -Raw -ErrorAction SilentlyContinue) } }
    if ($text -match "event=listening" -or $text -match "load_completed") {
      Write-Host ("READY: http://127.0.0.1:$Port/v1") -ForegroundColor Green
      return
    }
    Start-Sleep -Milliseconds 750
  }
  Write-Host "serve not ready after 5 min; see $ErrLog" -ForegroundColor Yellow
}

function Show-Status {
  $procs = Get-Gufo
  if ($procs.Count -eq 0) { Write-Host "gufo: not running"; return }
  foreach ($p in $procs) {
    Write-Host ("gufo PID {0}, {1:N1} GiB, started {2}" -f $p.Id, ($p.WorkingSet64 / 1GB), $p.StartTime)
  }
  $listener = Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue | Select-Object -First 1
  if ($listener) { Write-Host ("port ${Port}: listening (PID $($listener.OwningProcess))") }
  else { Write-Host "port ${Port}: not listening" }
}

switch ($Action) {
  "Stop" { Stop-Gufo }
  "Start" { Start-Gufo }
  "Restart" { Stop-Gufo; Start-Gufo }
  "Status" { Show-Status }
}
