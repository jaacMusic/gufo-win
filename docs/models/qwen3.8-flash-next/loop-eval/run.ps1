#requires -Version 5.1
<#
Run the loop-adapter quality/timing A/B at 131K context.

The stock and loop arms use the same server flags, model, quant and MTP
settings. Only --loop-adapter/--loop-passes differ. Thinking is forced on with
xhigh effort through the server defaults; gufo eval leaves both unset.
#>
param(
  [string]$Gufo = $env:GUFO_BIN,
  [string]$Model = $env:GUFO_MODEL,
  [string]$LoopAdapter = $env:GUFO_LOOP_ADAPTER,
  [string]$MtpModel = $env:GUFO_MTP_MODEL,
  [string]$Port = "8899",
  [ValidateRange(1, 75)][int]$Questions = 20,
  [int]$MaxCompletionTokens = 16000,
  [ValidateSet("stock", "loop2", "loop3", "both")][string]$Arm = "both",
  [string]$Results
)

$ErrorActionPreference = "Stop"
if (-not $Results) {
  $Results = Join-Path $PSScriptRoot "results"
}

foreach ($required in @($Gufo, $Model)) {
  if (-not $required -or -not (Test-Path -LiteralPath $required -PathType Leaf)) {
    throw "Set GUFO_BIN and GUFO_MODEL to existing files."
  }
}
if ($Arm -ne "stock" -and
    (-not $LoopAdapter -or -not (Test-Path -LiteralPath $LoopAdapter -PathType Leaf))) {
  throw "Set GUFO_LOOP_ADAPTER to ckpt_final.safetensors for the loop arm."
}
if ($MtpModel -and -not (Test-Path -LiteralPath $MtpModel -PathType Leaf)) {
  throw "GUFO_MTP_MODEL does not exist."
}

$context = 131072
$base = "http://127.0.0.1:$Port/v1"
$health = "http://127.0.0.1:$Port/health"
New-Item -ItemType Directory -Force -Path $Results | Out-Null

function Quote-Argument([string]$value) {
  if ($value -eq "" -or $value -match '[\s"]') {
    return '"' + ($value -replace '"', '\"') + '"'
  }
  return $value
}

function Wait-For-Port([int]$seconds) {
  for ($i = 0; $i -lt $seconds; $i++) {
    if (-not (Get-NetTCPConnection -LocalPort $Port -State Listen `
          -ErrorAction SilentlyContinue)) {
      return
    }
    Start-Sleep -Seconds 1
  }
  throw "port $Port is still in use"
}

function Loop-Passes([string]$arm) {
  switch ($arm) {
    "loop2" { return 2 }
    "loop3" { return 3 }
    default { return 1 }
  }
}

function Start-TestServer([string]$arm, [string]$stdout, [string]$stderr) {
  $serverArgs = @(
    "serve", "--host", "127.0.0.1", "--port", $Port,
    "--sessions", "1", "--max-request-bytes", "33554432",
    "llm", "--model", $Model,
    "--context", "$context", "--max-output-bytes", "8388608",
    "--think", "on", "--reasoning-effort", "xhigh",
    "--temperature", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0",
    "--prompt-lookup"
  )
  if ($MtpModel) {
    $serverArgs += @(
      "--speculative", "mtp", "--mtp-model", $MtpModel,
      "--mtp-draft-vocab", "latin", "--mtp-policy", "survival"
    )
  }
  if ($arm -ne "stock") {
    $serverArgs += @(
      "--loop-adapter", $LoopAdapter, "--loop-passes", "$(Loop-Passes $arm)"
    )
  }
  $line = ($serverArgs | ForEach-Object { Quote-Argument $_ }) -join " "
  return Start-Process -FilePath $Gufo -ArgumentList $line `
    -WorkingDirectory (Split-Path -Parent $Gufo) -WindowStyle Hidden `
    -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
}

function Wait-ForHealth($process, [int]$seconds) {
  for ($i = 0; $i -lt $seconds; $i++) {
    if ($process.HasExited) {
      throw "server exited before becoming ready (exit $($process.ExitCode))"
    }
    try {
      $response = Invoke-WebRequest -UseBasicParsing -Uri $health -TimeoutSec 2
      if ($response.StatusCode -eq 200) {
        return
      }
    } catch {
      # Still loading.
    }
    Start-Sleep -Seconds 1
  }
  throw "server did not become healthy within $seconds seconds"
}

function Invoke-Arm([string]$arm) {
  $stem = if ($arm -eq "stock") { "stock-131k" } else { "loop$(Loop-Passes $arm)-131k" }
  $evalPath = Join-Path $Results "$stem.json"
  $stdout = Join-Path $Results "$stem.server.out.log"
  $stderr = Join-Path $Results "$stem.server.err.log"
  $metaPath = Join-Path $Results "$stem.meta.json"

  Wait-For-Port 20
  $process = $null
  try {
    Write-Host "starting $arm at context $context"
    $process = Start-TestServer $arm $stdout $stderr
    Wait-ForHealth $process 600

    $models = Invoke-RestMethod -Uri "$base/models" -TimeoutSec 10
    $modelId = $models.data[0].id
    $warm = @{
      model = $modelId
      messages = @(@{ role = "user"; content = "Reply with OK." })
      max_completion_tokens = 8
      temperature = 0
      reasoning_effort = "off"
    } | ConvertTo-Json -Depth 5
    Invoke-RestMethod -Uri "$base/chat/completions" -Method Post -Body $warm `
      -ContentType "application/json" -TimeoutSec 300 | Out-Null

    $process.Refresh()
    $resident = $process.WorkingSet64
    $started = (Get-Date).ToString("o")
    Write-Host "running $Questions cases"
    & $Gufo eval --base-url $base --questions $Questions `
      --max-completion-tokens $MaxCompletionTokens --greedy --output $evalPath
    if ($LASTEXITCODE -ne 0) {
      throw "gufo eval failed with exit $LASTEXITCODE"
    }
    $process.Refresh()
    $peak = $process.PeakWorkingSet64
    $finished = (Get-Date).ToString("o")

    $repo = (Resolve-Path (Join-Path $PSScriptRoot "../../../..")).Path
    $commit = (& git -C $repo rev-parse HEAD 2>$null)
    $adapterHash = $null
    if ($arm -ne "stock") {
      $adapterHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $LoopAdapter).Hash.ToLowerInvariant()
    }
    $meta = [ordered]@{
      schema = "gufo.loop-eval.run.v1"
      arm = $arm
      context = $context
      questions = $Questions
      max_completion_tokens = $MaxCompletionTokens
      thinking = "on"
      reasoning_effort = "xhigh"
      mtp = [bool]$MtpModel
      loop_passes = Loop-Passes $arm
      loop_adapter_sha256 = $adapterHash
      gufo_commit = $commit
      started_at = $started
      finished_at = $finished
      resident_bytes_after_warmup = $resident
      peak_working_set_bytes = $peak
      eval_output = $evalPath
      server_stdout = $stdout
      server_stderr = $stderr
    }
    $meta | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $metaPath -Encoding utf8
    Write-Host "wrote $evalPath"
  } finally {
    if ($process -and -not $process.HasExited) {
      Stop-Process -Id $process.Id -Force
      try { Wait-Process -Id $process.Id -Timeout 30 -ErrorAction SilentlyContinue } catch {}
    }
  }
}

$arms = if ($Arm -eq "both") { @("stock", "loop2") } else { @($Arm) }
foreach ($name in $arms) {
  Invoke-Arm $name
}
Write-Host "done"
