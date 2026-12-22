# Multi-turn TTFT probe: cold turn, then a follow-up sharing the first prompt.
# Reports usage.gufo per turn (ttft/prefill/restore/snapshot) and dumps
# turn2-metrics.json. See docs/models/qwen3.8-flash-next/TTFT-WARM-PATH.md.
# Run through switch-probe.ps1 so the session engine is stopped first: only
# one gufo engine fits in unified memory at a time.
param(
  [string]$Root = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path,
  [string]$Model = "$env:USERPROFILE\models\qwen38-flash-next-v31\UD-Q4_K_XL\Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf",
  [string]$HipBin = 'C:\dev\TheRock\build\bin',
  [string]$Dir = "$env:TEMP\opencode\ttft",
  [string]$Mtp = ''  # MTP sidecar GGUF; empty = no speculative decoding
)
$ErrorActionPreference = 'Stop'
$exe = Join-Path $Root 'build\release\gufo.exe'
New-Item -ItemType Directory -Force $Dir | Out-Null
$env:PATH = "$(Split-Path $exe -Parent);$HipBin;$env:PATH"
$env:GUFO_TTFT_DEBUG = '1'  # per-chunk/capture timestamps -> serve-turn.err

$body = (Get-Content (Join-Path $Root 'docs\TESTING.md') -Raw)
$text = ''
while ($text.Length -lt 8600) { $text += $body }
$text = $text.Substring(0, 8600) + ' Marker TURN.'

function Payload($messages) {
  @{ model = 'gufo'; messages = $messages; max_tokens = 256; temperature = 0; stream = $false } |
    ConvertTo-Json -Depth 6
}

$serveArgs = @(
  'serve', '--host', '127.0.0.1', '--port', '8899', '--sessions', '1',
  '--model', "`"$Model`"", '--context', '32768'
)
if ($Mtp) { $serveArgs += @('--speculative', 'mtp', '--mtp-model', "`"$Mtp`"") }
$proc = Start-Process -FilePath $exe -ArgumentList $serveArgs `
  -RedirectStandardOutput "$Dir\serve-turn.out" -RedirectStandardError "$Dir\serve-turn.err" -PassThru -NoNewWindow

try {
  $up = $false
  for ($i = 0; $i -lt 180; $i++) {
    Start-Sleep -Seconds 1
    try { $null = Invoke-RestMethod 'http://127.0.0.1:8899/health' -TimeoutSec 2; $up = $true; break } catch {}
    if ($proc.HasExited) { throw "serve exited: $(Get-Content "$Dir\serve-turn.err" -Tail 5)" }
  }
  if (-not $up) { throw 'serve did not become healthy in 180 s' }
  $served = (Invoke-RestMethod 'http://127.0.0.1:8899/v1/models').data[0].id

  $turn1 = @(@{ role = 'user'; content = $text })
  $r1 = Invoke-RestMethod 'http://127.0.0.1:8899/v1/chat/completions' -Method Post `
    -ContentType 'application/json' -Body ((Payload $turn1) -replace '"model":\s*"gufo"', ('"model":"' + $served + '"')) -TimeoutSec 600
  $reply = $r1.choices[0].message.content
  $g = $r1.usage.gufo
  $g | ConvertTo-Json -Depth 4 | Set-Content "$Dir\turn1-metrics.json"
  "turn1 cold: ttft_ms=$($g.ttft_ms) prefill_ms=$([math]::Round($g.prefill_ms,1)) prefill_chunks=$($g.prefill_chunks) hit=$($g.cache_hit) snapshot_ms=$($g.cache_snapshot_ms) queue_ms=$([math]::Round($g.queue_ms,1))"

  $turn2 = @(
    @{ role = 'user'; content = $text },
    @{ role = 'assistant'; content = $reply },
    @{ role = 'user'; content = 'Now summarize that in one sentence.' }
  )
  $sw = [Diagnostics.Stopwatch]::StartNew()
  $r2 = Invoke-RestMethod 'http://127.0.0.1:8899/v1/chat/completions' -Method Post `
    -ContentType 'application/json' -Body ((Payload $turn2) -replace '"model":\s*"gufo"', ('"model":"' + $served + '"')) -TimeoutSec 600
  $sw.Stop()
  $g = $r2.usage.gufo
  $g | ConvertTo-Json -Depth 4 | Set-Content "$Dir\turn2-metrics.json"
  "turn2 (client wall $([math]::Round($sw.Elapsed.TotalSeconds,2)) s): ttft_ms=$($g.ttft_ms) prefill_ms=$([math]::Round($g.prefill_ms,1)) prefill_chunks=$($g.prefill_chunks) prefill_tokens=$($g.prefill_tokens) hit=$($g.cache_hit) miss=$($g.cache_miss_reason) common_prefix=$($g.cache_common_prefix_tokens) checkpoint=$($g.cache_checkpoint_tokens) shared=$($g.cache_shared_prefix_bytes) restore_ms=$($g.cache_restore_ms)"
  "turn2 extra: queue_ms=$([math]::Round($g.queue_ms,1)) decode_ms=$([math]::Round($g.decode_ms,1)) snapshot_ms=$([math]::Round($g.cache_snapshot_ms,1)) snapshot_bytes=$($g.cache_snapshot_bytes) disk_enqueue_ms=$($g.cache_disk_enqueue_ms) plan=$($g.execution_plan)"
  "turn2 reply: $($r2.choices[0].message.content)"

  $turn3 = $turn2 + @(
    @{ role = 'assistant'; content = $r2.choices[0].message.content },
    @{ role = 'user'; content = 'Shorter.' }
  )
  $r3 = Invoke-RestMethod 'http://127.0.0.1:8899/v1/chat/completions' -Method Post `
    -ContentType 'application/json' -Body ((Payload $turn3) -replace '"model":\s*"gufo"', ('"model":"' + $served + '"')) -TimeoutSec 600
  $g = $r3.usage.gufo
  "turn3: ttft_ms=$($g.ttft_ms) prefill_ms=$([math]::Round($g.prefill_ms,1)) prefill_chunks=$($g.prefill_chunks) prefill_tokens=$($g.prefill_tokens) hit=$($g.cache_hit) miss=$($g.cache_miss_reason) restore_ms=$($g.cache_restore_ms)"

  # turn4: same text rotated so every token differs from turn1's session -> a
  # fresh ~2064-token pass in a warm process with the n-gram rows already
  # cached. If this pass matches the bench rate (1268 ms) the turn1 gap was
  # cold-process I/O/page effects; if it stays ~1590 the gap is the pass itself.
  $rotated = $text.Substring(4300) + $text.Substring(0, 4300) + ' Marker FOUR.'
  $turn4 = @(@{ role = 'user'; content = $rotated })
  $r4 = Invoke-RestMethod 'http://127.0.0.1:8899/v1/chat/completions' -Method Post `
    -ContentType 'application/json' -Body ((Payload $turn4) -replace '"model":\s*"gufo"', ('"model":"' + $served + '"')) -TimeoutSec 600
  $g4 = $r4.usage.gufo
  "turn4 rotated: ttft_ms=$($g4.ttft_ms) prefill_ms=$([math]::Round($g4.prefill_ms,1)) prefill_chunks=$($g4.prefill_chunks) hit=$($g4.cache_hit) queue_ms=$([math]::Round($g4.queue_ms,1)) ngram_hits=$($g4.ngram_cache_hits) ngram_reads=$($g4.ngram_disk_reads)"
} finally {
  Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
}
