# Resumable, parallel download of unsloth/Muse-Glimmer-1.5-30B-GGUF for gufo.
#
# Each file is pulled as independent 1 MiB byte ranges under <Dest>\.parts with
# $Workers curl processes at once, so a rerun fetches only the missing or short
# ranges and an interruption costs one range at most. Sizes and SHA-256 digests
# come from the Hub API, so a finished file is verified before it keeps its name.
# An exclusive lock keeps it to one run, which lets Task Scheduler keep
# relaunching it after a drop, a reboot or a killed shell.
param(
  [string]$Quant = 'Q4_K_XL',
  [string]$Revision = '2dd5a0f81302c37277e463196ef0f0fe71d331ee',
  [string]$Dest = "$env:USERPROFILE\models\muse-glimmer-1.5-30b",
  [int]$Workers = 16
)
$ErrorActionPreference = 'Stop'
$Repo = 'unsloth/Muse-Glimmer-1.5-30B-GGUF'
$chunk = [int64]1MB    # Int64: [math]::Min must not pick the Int32 overload on 20 GB files. One dropped range costs at most 1 MB.

New-Item -ItemType Directory -Force $Dest | Out-Null
$partsRoot = Join-Path $Dest '.parts'
New-Item -ItemType Directory -Force $partsRoot | Out-Null
try { $lock = [IO.File]::Open((Join-Path $partsRoot 'fetch.lock'), 'OpenOrCreate', 'ReadWrite', 'None') }
catch {
  # A live instance owns the parts; say so on screen and in the log, since detached runs have no console.
  Write-Host "another fetch is already running, exiting" -ForegroundColor Yellow
  Add-Content -Path (Join-Path $partsRoot 'fetch.log') -Value ("{0}  another fetch is already running, exiting" -f (Get-Date).ToString('HH:mm:ss'))
  exit 0
}

function Say($m, $color = 'Gray') {
  $line = "{0}  {1}" -f (Get-Date).ToString('HH:mm:ss'), $m
  Write-Host $line -ForegroundColor $color
  # Detached runs have no console to capture; keep the log beside the parts.
  Add-Content -Path (Join-Path $partsRoot 'fetch.log') -Value $line
}
# A detached run has no console: failures must reach the log, and exit 1 tells Task Scheduler to relaunch.
trap { Write-Host ''; Say "FAILED: $($_.Exception.Message)" Red; Add-Content -Path (Join-Path $partsRoot 'fetch.log') -Value $_.ScriptStackTrace -ErrorAction SilentlyContinue; exit 1 }
$t0 = Get-Date

# Sleep would silently pause a multi-hour transfer; hold the system awake while
# this process lives (the flag is released when it exits).
$sig = '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(int f);'
$power = Add-Type -Namespace Win32 -Name Power -MemberDefinition $sig -PassThru
$null = $power::SetThreadExecutionState(0x80000001)

$api = "https://huggingface.co/api/models/$Repo/revision/$Revision`?blobs=true"
try { $listing = (Invoke-RestMethod -Uri $api -TimeoutSec 60).siblings }
catch { throw "Hub rejected $Repo@$Revision (repo moved or offline?): $($_.Exception.Message)" }
# This repo keeps root-level files named Muse-Glimmer-1.5-30B-UD-<quant>.gguf, not a quant folder.
$targets = @($listing | Where-Object { $_.rfilename -eq "Muse-Glimmer-1.5-30B-UD-$Quant.gguf" } |
  ForEach-Object { [pscustomobject]@{ n = $_.rfilename; size = [int64]$_.size; sha = if ($_.lfs) { if ($_.lfs.sha256) { $_.lfs.sha256 } else { $_.lfs.oid } } else { $null } } })
if ($targets.Count -eq 0) { throw "no file in $Repo@$Revision matches: Muse-Glimmer-1.5-30B-UD-$Quant.gguf" }
$grand = ($targets | Measure-Object size -Sum).Sum
$base = "https://huggingface.co/$Repo/resolve/$Revision"
Add-Content -Path (Join-Path $partsRoot 'fetch.log') -Value ("{0}  {1}@{2}: {3} files, {4:N1} GB" -f (Get-Date).ToString('HH:mm:ss'), $Repo, $Revision, $targets.Count, ($grand / 1GB))
function Start-Chunk($job, $url) {
  # curl -o truncates, so a range goes to .tmp and is renamed only once complete.
  # No -C -: curl's --retry would append a from-zero retry at the file offset.
  $psi = New-Object Diagnostics.ProcessStartInfo
  $psi.FileName = 'curl.exe'
  $psi.Arguments = "-fsSL --retry 2 --retry-delay 3 --connect-timeout 20 --speed-limit 51200 --speed-time 30 " +
    "--max-time 600 -r $($job.start)-$($job.end) -o `"$($job.path).tmp`" `"$url`""
  $psi.UseShellExecute = $false
  $psi.CreateNoWindow = $true
  [pscustomobject]@{ p = [Diagnostics.Process]::Start($psi); job = $job; started = Get-Date }
}

function Stop-ProcessTree($p) {
  $p.Kill(); $p.WaitForExit()
}

function Bar($done, $total) {
  # Both as double: an Int32 progress value beside an Int64 size makes Min pick its Int32 overload.
  $n = [int](30 * [math]::Min([double]$done, [double]$total) / $total)
  Write-Host ('#' * $n) -ForegroundColor Green -NoNewline
  Write-Host ((('-' * (30 - $n)) + ' ')) -ForegroundColor DarkGray -NoNewline
}

$doneAll = 0; $idx = 0
foreach ($s in $targets) {
  $idx++
  $final = Join-Path $Dest $s.n
  $marker = Join-Path $partsRoot ($s.n + '.ok')
  $stamp = if ($s.sha) { $s.sha } else { "$($s.size)" }
  # Sizes can match across requants, so the digest decides. A file already on disk without a
  # marker (other tool, older layout, killed during verification) is hashed once instead of refetched.
  $ok = (Test-Path $marker) -and (((Get-Content $marker -Raw) -replace '\s', '') -eq $stamp)
  if (-not $ok -and (Test-Path $final) -and (Get-Item $final).Length -eq $s.size) {
    Say "[$idx/$($targets.Count)] hashing existing $($s.n)" DarkGray
    $ok = if ($s.sha) { (Get-FileHash -Algorithm SHA256 $final).Hash.ToLower() -eq $s.sha } else { $true }
    if ($ok) { Set-Content -Path $marker -Value $stamp }
    else { Say "[$idx/$($targets.Count)] stale $($s.n), fetching again" Yellow }
  }
  if ($ok) {
    Say "[$idx/$($targets.Count)] skip $($s.n) (already assembled)" DarkGray
    $doneAll += $s.size
    continue
  }

  # Digest-tagged so a rerun after a requant starts from clean ranges instead of reassembling stale ones.
  $partsDir = Join-Path $partsRoot ($s.n + '.' + $stamp.Substring(0, [math]::Min(12, $stamp.Length)))
  New-Item -ItemType Directory -Force $partsDir | Out-Null
  New-Item -ItemType Directory -Force (Split-Path $final) | Out-Null
  $count = [int][math]::Ceiling($s.size / $chunk)

  $queue = New-Object System.Collections.ArrayList
  $have = 0
  for ($i = 0; $i -lt $count; $i++) {
    $start = [int64]$i * $chunk
    $len = [math]::Min($chunk, $s.size - $start)
    $p = Join-Path $partsDir ('{0:D6}' -f $i)
    if ((Test-Path $p) -and (Get-Item $p).Length -eq $len) { $have += $len; continue }
    Remove-Item $p, "$p.tmp" -Force -ErrorAction SilentlyContinue   # short or empty leftovers
    [void]$queue.Add([pscustomobject]@{ start = $start; end = ($start + $len - 1); len = $len; path = $p; tries = 0 })
  }
  Add-Content -Path (Join-Path $partsRoot 'fetch.log') -Value ("{0}  {1}: {2} chunks, {3} to fetch" -f (Get-Date).ToString('HH:mm:ss'), $s.n, $count, $queue.Count)

  $running = @()
  $lastTick = Get-Date; $lastDone = $have; $speed = 0
  $etaText = '--:--:--'
  while ($queue.Count -gt 0 -or $running.Count -gt 0) {
    while ($queue.Count -gt 0 -and $running.Count -lt $Workers) {
      $running += , (Start-Chunk $queue[0] "$base/$($s.n)")
      $queue.RemoveAt(0)
    }
    # 1 MiB ranges finish fast; a slow poll would idle the workers and cap the speed.
    Start-Sleep -Milliseconds 100

    foreach ($e in @($running)) {
      # curl caps each attempt at 10 min; anything past 15 min is wedged.
      if (-not $e.p.HasExited -and ((Get-Date) - $e.started).TotalMinutes -gt 15) { Stop-ProcessTree $e.p }
      if (-not $e.p.HasExited) { continue }
      $e.p.WaitForExit()
      $j = $e.job
      $ok = ($e.p.ExitCode -eq 0) -and (Test-Path "$($j.path).tmp") -and (Get-Item "$($j.path).tmp").Length -eq $j.len
      if ($ok) {
        Move-Item "$($j.path).tmp" $j.path -Force
        $have += $j.len
      } else {
        Remove-Item "$($j.path).tmp" -Force -ErrorAction SilentlyContinue
        $j.tries++
        # A rerun would fight these curls over the same .tmp files, so nothing outlives the run.
        if ($j.tries -lt 20) { [void]$queue.Add($j) }
        else { foreach ($o in $running) { if (-not $o.p.HasExited) { $o.p.Kill() } }; throw "GIVE UP $($j.path) after 20 tries" }
      }
      $running = @($running | Where-Object { $_ -ne $e })
    }

    $now = Get-Date
    $dt = ($now - $lastTick).TotalSeconds
    if ($dt -ge 1) {
      # Bytes already landed in the in-flight ranges count as progress too.
      $inflight = 0
      foreach ($e in $running) { if (Test-Path "$($e.job.path).tmp") { $inflight += (Get-Item "$($e.job.path).tmp").Length } }
      $total = $have + $inflight
      $speed = 0.7 * $speed + 0.3 * (($total - $lastDone) / $dt / 1MB)
      $lastDone = $total; $lastTick = $now
      $eta = if ($speed -gt 0.05) { [TimeSpan]::FromSeconds(($s.size - $total) / ($speed * 1MB)) } else { [TimeSpan]::Zero }
      $etaText = if ($speed -gt 0.05) { '{0:d\:hh\:mm\:ss}' -f $eta } else { '--:--:--' }
      # One line that overwrites itself; it must fit the window or the wrap leaves a new line every second.
      # Detached runs have no console: WindowWidth throws "handle is invalid".
      if (-not [Console]::IsOutputRedirected) {
        Write-Host "`r" -NoNewline
        Bar $total $s.size
        $text = "{0,3:P0}  {1,6:N2}/{2,6:N2} GB  {3,6:N1} MB/s  eta {4}  [{5}/{6}] {7}" -f ($total / $s.size), ($total / 1GB), ($s.size / 1GB), $speed, $etaText, $idx, $targets.Count, (Split-Path $s.n -Leaf)
        $room = [math]::Max(([Console]::WindowWidth - 53), 60)
        $text = $text.PadRight($room)
        Write-Host $text.Substring(0, $room) -NoNewline
      }
    }
  }
  Write-Host ''

  Say "[$idx/$($targets.Count)] assembling $($s.n)" Yellow
  $out = [IO.File]::Create($final)
  try {
    for ($i = 0; $i -lt $count; $i++) {
      $in = [IO.File]::OpenRead((Join-Path $partsDir ('{0:D6}' -f $i)))
      try { $in.CopyTo($out, 4MB) } finally { $in.Dispose() }
    }
  } finally { $out.Dispose() }
  if ($s.sha) {
    $got = (Get-FileHash -Algorithm SHA256 $final).Hash.ToLower()
    if ($got -ne $s.sha) {
      Remove-Item $final, $partsDir -Recurse -Force
      throw "SHA256 mismatch for $($s.n): got $got, parts discarded for a clean refetch"
    }
    Say "[$idx/$($targets.Count)] ok $($s.n) sha256 matches" Green
  } else { Say "[$idx/$($targets.Count)] ok $($s.n) size matches (no published digest)" Yellow }
  Remove-Item $partsDir -Recurse -Force
  Set-Content -Path $marker -Value $(if ($s.sha) { $s.sha } else { $s.size })
  $doneAll += $s.size
}
Say ("all {0} files present and verified in {1:d\:hh\:mm\:ss}" -f $targets.Count, ((Get-Date) - $t0)) Green

