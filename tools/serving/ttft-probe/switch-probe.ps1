# A/B flow for warm-turn TTFT work: stop the session engine (saving its exact
# command line), relink build\release, run probe-turn.ps1, relaunch the engine.
# A running engine holds gufo.exe open, so linking without this fails with
# lld-link "permission denied". The interrupted session recovers once the
# engine is back (~2 min model load). See
# docs/models/qwen3.8-flash-next/TTFT-WARM-PATH.md.
param(
  [string]$Root = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path,
  [string]$Model = "$env:USERPROFILE\models\qwen38-flash-next-v31\UD-Q4_K_XL\Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf",
  [string]$HipBin = 'C:\dev\TheRock\build\bin',
  [string]$Dir = "$env:TEMP\opencode\ttft"
)
$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Force $Dir | Out-Null
$log = "$Dir\switch.log"
function Log($m) { "$(Get-Date -Format o) $m" | Add-Content $log }

# 1. Capture and stop the running session engine (not a leftover probe on 8899).
$eng = Get-CimInstance Win32_Process -Filter "Name='gufo.exe'" |
  Where-Object { $_.CommandLine -notmatch '8899' } | Select-Object -First 1
$captured = $null
if ($eng) {
  $cl = $eng.CommandLine
  if ($cl -match '^"([^"]*)"(.*)$') { $e = $Matches[1]; $a = $Matches[2].Trim() }
  else { $i = $cl.IndexOf(' '); $e = $cl.Substring(0, $i); $a = $cl.Substring($i + 1).Trim() }
  $captured = [pscustomobject]@{ Exe = $e; Args = $a }
  $captured | ConvertTo-Json | Set-Content "$Dir\engine-before.json"
  Log "stopping engine pid=$($eng.ProcessId) cmd=$cl"
  Stop-Process -Id $eng.ProcessId -Force
  Wait-Process -Id $eng.ProcessId -Timeout 60 -ErrorAction SilentlyContinue
} else { Log 'no engine running' }
Start-Sleep -Seconds 3

# 2. Relink the patched binary (compile steps are cached).
Log 'relinking gufo.exe'
cmake --build "$Root\build\release" --target gufo --parallel 8 *>&1 | Add-Content "$Dir\build-after.log"
if ($LASTEXITCODE -ne 0) { Log "BUILD FAILED exit=$LASTEXITCODE"; exit 1 }
Log 'relink ok'

# 3. Run the probe (its own server on :8899; writes turn2-metrics.json).
Log 'running probe'
& "$PSScriptRoot\probe-turn.ps1" -Root $Root -Model $Model -HipBin $HipBin -Dir $Dir *>&1 |
  Tee-Object "$Dir\probe-out.txt" | ForEach-Object { Log "probe: $_" }
Log 'probe done'

# 4. Relaunch the session engine exactly as it was.
if ($captured) {
  Log "relaunching engine: $($captured.Exe) $($captured.Args)"
  Start-Process -FilePath $captured.Exe -ArgumentList $captured.Args `
    -WorkingDirectory (Split-Path $captured.Exe -Parent) | Out-Null
  $ok = $false
  for ($i = 0; $i -lt 180; $i++) {
    Start-Sleep -Seconds 1
    try {
      $p = Get-Process gufo -ErrorAction Stop | Select-Object -First 1
      if ($p) { Log "engine back as pid=$($p.Id)"; $ok = $true; break }
    } catch {}
  }
  if (-not $ok) { Log 'engine did NOT come back within 180 s' }
}
Log 'switch complete'
