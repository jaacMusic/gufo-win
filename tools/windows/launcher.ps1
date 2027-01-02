# Gufo mini launcher (start.cmd): finds the models on this machine with their
# drafts and vision sidecars, then picks a model and its features with single
# number keys. Everything that is exact and measured faster is on by default;
# the Latin draft vocabulary is the one opt-in (recommended for English use).
#
#   start.cmd            menu
#   start.cmd -Last      start the previous choice again
#   start.cmd -DryRun    print the gufo command instead of starting it
#   start.cmd -Bin DIR   use gufo.exe from DIR
#
# Choices are remembered in %LOCALAPPDATA%\gufo\launcher.json. The full
# question-by-question launcher is tools\windows\start.ps1.
param(
  [switch]$Last,
  [switch]$DryRun,
  [string]$Bin = "",
  # Testing: key presses to replay instead of reading the keyboard (E = Enter).
  [string]$Keys = "",
  # Deterministic feature overrides, e.g. "vision=off,think=on" (name=on|off,
  # comma-separated). Applied after saved settings; unavailable features clamp.
  [string]$Features = "",
  # Engine --reasoning-effort level; empty = the model profile default.
  [ValidateSet("", "auto", "minimal", "low", "medium", "high", "xhigh", "max")]
  [string]$ReasoningEffort = "",
  # Optional engine overrides for scripted (non-interactive) runs; 0/"" = the
  # launcher's own menu defaults (interactive use unchanged).
  [int]$Context = 0,
  [int]$Port = 0,
  [int]$Sessions = 0,
  [int]$MaxPendingPerClient = 0,
  [int]$PrefillChunk = 0,
  [string]$CacheDiskDir = "",
  # Scripted runs: full path of one GGUF. It becomes the only menu entry, so
  # `-Keys 1E` starts it whatever its position in the full list.
  [string]$Model = "",
  # MTP draft head for this launch (gufo --mtp-model). Overrides discovery:
  # the console pins the model's own MTP\ sidecar, or a file the user picked
  # when that folder is empty. Empty = the menu/inventory choice.
  [string]$MtpModel = "",
  # Run the MTP layers inside the model GGUF instead of a sidecar (drops
  # --mtp-model). Only models that carry them; Qwen4 needs the sidecar.
  # Mutually exclusive with -MtpModel.
  [switch]$MtpInModel,
  # Draft scheme for this launch: "" = the launcher's own choice (MTP for
  # Qwen4, DFlash2 where the family has one); "dflash" = the model's DFlash2
  # drafter sidecar (Qwen4-35B-A3B); "timed" = route solo greedy cycles between
  # both resident drafters (serve --speculative timed). Console-settable via
  # its Draft field.
  [ValidateSet("", "mtp", "dflash", "timed")]
  [string]$DraftSel = "",
  # Looped recurrent-depth adapter (gufo --loop-adapter): ckpt_final.safetensors
  # with its JSON sidecar beside it. 0 passes = the checkpoint's num_passes.
  [string]$LoopAdapter = "",
  [ValidateRange(0, 8)] [int]$LoopPasses = 0,
  # Loop4-HC prompt split (gufo --loop-prompt-split): stock pass-0 prefill,
  # loop only on generated tokens.
  [switch]$LoopPromptSplit,
  # LPTune recurrent-state edit (gufo --lptune-model/--lptune-strength):
  # latentport/LPTune adapter safetensors; 0 = off (byte-identical to no
  # flag). Console-settable via its Lptune strength field.
  [string]$LptuneModel = "",
  [ValidateRange(0, 100)] [double]$LptuneStrength = 0,
  # Draft tokens per step for speculative decoding (gufo --draft-tokens).
  # 0 = the launcher's own per-family defaults (6/7/3). Console-settable.
  [ValidateRange(0, 64)] [int]$DraftTokens = 0
)
$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "inventory.ps1")
$invariant = [Globalization.CultureInfo]::InvariantCulture

# --- gufo.exe: a source build, or the prebuilt package's bin folder ---------------
$exe = $null
foreach ($dir in @($Bin, (Join-Path $GufoRoot "build\release"), (Join-Path $GufoRoot "bin"), $GufoRoot)) {
  if ($dir -and (Test-Path (Join-Path $dir "gufo.exe"))) { $exe = Join-Path $dir "gufo.exe"; break }
}
if (-not $exe) {
  Write-Host "gufo.exe not found. Build it with tools\windows\build.ps1, or use the prebuilt package." -ForegroundColor Yellow
  exit 1
}
# builds drift (gufo-master dropped these); only emit switches the target exe knows
$exeHelp = (& $exe serve llm --help 2>$null) -join "`n"

# hipBLASLt's kernel files have long names; past Windows' 260-character path
# limit it crashes on the first matrix multiply, so say so up front.
$longest = Get-ChildItem (Join-Path (Split-Path $exe) "hipblaslt"), (Join-Path (Split-Path $exe) "rocblas") -Recurse -File -ErrorAction SilentlyContinue |
  Sort-Object { $_.FullName.Length } -Descending | Select-Object -First 1
if ($longest -and $longest.FullName.Length -ge 260) {
  Write-Host ("This folder is too deep: GPU kernel files reach {0} characters, past Windows' 260 limit, and gufo would crash." -f $longest.FullName.Length) -ForegroundColor Red
  Write-Host ("Move it to a shorter path, e.g. C:\gufo (at most {0} characters for the folder)." -f (259 - ($longest.FullName.Length - (Split-Path $exe).Length))) -ForegroundColor Red
  exit 1
}

# --- Remembered choices ----------------------------------------------------------
$settingsPath = Join-Path $env:LOCALAPPDATA "gufo\launcher.json"
$settings = @{ Last = $null; Features = @{} }
try {
  if (Test-Path $settingsPath) {
    $saved = Get-Content $settingsPath -Raw | ConvertFrom-Json
    if ($saved.Last) { $settings.Last = $saved.Last }
    if ($saved.Features) { $saved.Features.PSObject.Properties | ForEach-Object { $settings.Features[$_.Name] = $_.Value } }
  }
} catch { }
function Save-Settings {
  try {
    New-Item -ItemType Directory -Force (Split-Path $settingsPath) | Out-Null
    $settings | ConvertTo-Json -Depth 6 | Set-Content -Encoding UTF8 $settingsPath
  } catch { }
}

function Get-PortOwner([int]$Port) {
  $listener = Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue | Select-Object -First 1
  if (-not $listener) { return $null }
  $process = Get-Process -Id $listener.OwningProcess -ErrorAction SilentlyContinue
  if ($process) { return "$($process.ProcessName) (PID $($process.Id))" }
  "PID $($listener.OwningProcess)"
}

function Start-Plan($Plan) {
  $gufoArgs = @($Plan.Args)
  # -Last replays a saved plan; older ones still carry another port. Explicit
  # -Port override wins, else pin 8888 (console expects it).
  $port = if ($Port) { $Port } else { 8888 }
  $portIndex = [array]::IndexOf($gufoArgs, "--port")
  if ($portIndex -ge 0) { $gufoArgs[$portIndex + 1] = "$port" }
  $owner = Get-PortOwner $port
  if ($owner) {
    Write-Host "port $port is taken by $owner (gufo only serves on $port)" -ForegroundColor Yellow
    if (-not $DryRun) { exit 1 }
  }
  $running = @(Get-Process -Name "gufo" -ErrorAction SilentlyContinue)
  if ($running.Count -gt 0 -and -not $DryRun) {
    Write-Host ("gufo is already running (PID {0}) and holds GPU memory; close it first for the full memory." -f ($running.Id -join ", ")) -ForegroundColor Yellow
  }
  # Diagnostic switches from the shell must not leak into a normal start.
  # The NPU prefill lane and the platform tuning tail_skip switch are runtime
  # feature envs (the console sets them), so they survive the strip.
  $npuEnv = @{}
  foreach ($name in @("GUFO_NPU_PREFILL", "GUFO_NPU_DIR", "GUFO_PLATFORM_TUNING")) {
    if (Test-Path "Env:$name") { $npuEnv[$name] = (Get-Item "Env:$name").Value }
  }
  foreach ($variable in Get-GufoEnvSwitches) { Remove-Item "Env:$($variable.Name)" -ErrorAction SilentlyContinue }
  foreach ($name in $npuEnv.Keys) { Set-Item "Env:$name" $npuEnv[$name] }
  foreach ($property in $Plan.Env.PSObject.Properties) { Set-Item "Env:$($property.Name)" $property.Value }
  $shown = ($gufoArgs | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }) -join " "
  $envText = ($Plan.Env.PSObject.Properties | ForEach-Object { "set $($_.Name)=$($_.Value) && " }) -join ""
  Write-Host ""
  Write-Host $Plan.Title -ForegroundColor Cyan
  Write-Host "$envText`"$exe`" $shown" -ForegroundColor DarkGray
  if ($DryRun) { return }
  Write-Host ("OpenAI API: http://{0}:{1}/v1  model `"{2}`"   (ready at event=listening; Ctrl+C stops)" -f
    $(if ($Plan.Host -eq "0.0.0.0") { "<this-pc>" } else { "127.0.0.1" }), $port, $Plan.ServedName) -ForegroundColor Green
  Write-Host ""
  & $exe @gufoArgs
}

if ($Last) {
  if (-not $settings.Last) { Write-Host "nothing started yet; run start.cmd without -Last" -ForegroundColor Yellow; exit 1 }
  Start-Plan $settings.Last
  exit $LASTEXITCODE
}

# --- What is on this machine ---------------------------------------------------------
Write-Host "Looking for models..." -ForegroundColor DarkGray
$all = @(Find-GufoGgufs)
$memory = Get-GufoMemory
$familyOrder = @{ "fn" = 0; "27b" = 1; "a3b" = 2; "muse" = 3; "agnes" = 4 }
$targets = @($all | Where-Object { $_.Kind -eq "target" -and $_.MissingShards.Count -eq 0 } |
  Sort-Object @{ Expression = { $familyOrder[$_.Family] } }, Name, @{ Expression = "Bytes"; Descending = $true })
if ($Model) {
  # by path; the snapshot folder differs between checkouts, so fall back to the
  # file name + size (one quant of one model is a unique pair)
  $leaf = Split-Path $Model -Leaf
  $len = if (Test-Path -LiteralPath $Model) { (Get-Item -LiteralPath $Model).Length } else { -1 }
  $one = @($targets | Where-Object { $_.Path -eq $Model })
  if ($one.Count -eq 0) {
    # same file in another snapshot: same name and same bytes on disk
    $one = @($targets | Where-Object { $_.FileName -eq $leaf -and (Get-Item -LiteralPath $_.Path -ErrorAction SilentlyContinue).Length -eq $len })
  }
  if ($one.Count -eq 0) { Write-Host "model not found or not servable: $Model" -ForegroundColor Red; exit 1 }
  $targets = @($one[0])
}

# Per target: the draft, the vision sidecar and which features apply.
function Get-Option($Target) {
  $info = Get-GufoFamilyInfo $Target.Family
  $info.ServedName = Get-GufoServedName $Target
  $draft = $null; $draftKind = ""; $timedDflash = $null
  switch ($Target.Family) {
    "fn" { $draft = @(Get-GufoCompanions $Target $all "mtp" | ForEach-Object { $_.Record }) | Select-Object -First 1; if ($draft) { $draftKind = "MTP" } }
    "27b" { $draft = @(Get-GufoCompanions $Target $all "dflash" | ForEach-Object { $_.Record }) | Select-Object -First 1; if ($draft) { $draftKind = "DFlash2" } }
    "muse" { $draft = @(Get-GufoCompanions $Target $all "dflash" | ForEach-Object { $_.Record }) | Select-Object -First 1; if ($draft) { $draftKind = "DFlash2" } }
    "a3b" {
      if ($Target.Arch -eq "qwen4exp") {
        if ($DraftSel -eq "timed") {
          # Timed drafter routing keeps both drafters resident (--speculative
          # timed): the MTP sidecar plus the DFlash2 companion.
          $draft = @(Get-GufoCompanions $Target $all "mtp" | ForEach-Object { $_.Record }) | Select-Object -First 1
          $timedDflash = @(Get-GufoCompanions $Target $all "dflash" | ForEach-Object { $_.Record }) | Select-Object -First 1
          if (-not $draft -or -not $timedDflash) {
            Write-Host "timed routing needs both drafters for $($Target.Name): an MTP\ sidecar and a DFLASH\ DFlash2 GGUF" -ForegroundColor Red
            exit 1
          }
          $draftKind = "timed"
        } elseif ($DraftSel -eq "dflash") {
          # Qwen4-35B-A3B also runs DFlash2 drafters (the console's Draft
          # field); the drafter is a companion GGUF like Muse's.
          $draft = @(Get-GufoCompanions $Target $all "dflash" | ForEach-Object { $_.Record }) | Select-Object -First 1
          if ($draft) { $draftKind = "DFlash2" }
          else {
            Write-Host "no DFlash2 drafter for $($Target.Name): put a DFlash2 Q8_0/Q4_K_M GGUF in the model's DFLASH folder (hf download mxxm-t/Qwen4-35B-A3B-DFlash2-GGUF dflash2-Qwen4-35B-A3B-Q8_0.gguf)" -ForegroundColor Red
            exit 1
          }
        } else {
          # The in-file nextn block is not enough: serve requires --mtp-model.
          $draft = @(Get-GufoCompanions $Target $all "mtp" | ForEach-Object { $_.Record }) | Select-Object -First 1
          if ($draft) { $draftKind = "MTP" }
        }
      } elseif ($Target.HasMtp) { $draftKind = "MTP" }
      else {
        $draft = @(Get-GufoCompanions $Target $all "dflash" | ForEach-Object { $_.Record }) | Select-Object -First 1
        if ($draft) { $draftKind = "DFlash2" }
      }
    }
    "agnes" { if ($Target.HasMtp) { $draftKind = "MTP" } }
  }
  $vision = @(Get-GufoCompanions $Target $all "mmproj" | ForEach-Object { $_.Record }) | Select-Object -First 1
  if (-not $vision -and $Target.Family -eq "a3b" -and $Target.Arch -ne "qwen4exp") {
    # Fine-tunes of Qwen3.6-35B-A3B keep its vision tower: any BF16 Qwen3.6 sidecar.
    $vision = @($all | Where-Object { $_.Kind -eq "mmproj" -and $_.Embedding -eq $Target.Embedding -and
      [int](Get-HeaderValue $_.Header "general.file_type" 32) -eq 32 }) | Select-Object -First 1
  }
  $limit = if ($Target.NativeContext -gt 0) { $Target.NativeContext } else { 262144 }
  $contexts = @($GufoKnownContexts | Where-Object { $_ -le $limit })
  $context = $contexts[0]
  foreach ($candidate in $contexts) {
    if ($candidate -gt $info.DefaultContext) { break }
    if ((Get-GufoFit (Get-GufoMemoryEstimate $Target $candidate 1 $draft) $memory) -ne "fits" -and $candidate -ne $contexts[0]) { break }
    $context = $candidate
  }
  [pscustomobject]@{ Target = $Target; Info = $info; Draft = $draft; DraftKind = $draftKind; TimedDflash = $timedDflash; DraftSelf = $false; Vision = $vision
    Contexts = $contexts; Context = $context; Key = "$($Target.Family)|$($Target.FileName)" }
}

$options = @($targets | ForEach-Object { Get-Option $_ })

# The console pins the draft head: the model's own MTP\ sidecar, or a file the
# user browsed when that folder is empty. Override discovery for this launch.
if ($MtpModel) {
  if ($DraftSel -eq "timed") { Write-Host "-MtpModel and -DraftSel timed are mutually exclusive" -ForegroundColor Red; exit 1 }
  if (-not (Test-Path -LiteralPath $MtpModel -PathType Leaf)) {
    Write-Host "draft head not found: $MtpModel" -ForegroundColor Red; exit 1
  }
  $mtpFile = Get-Item -LiteralPath $MtpModel
  if ($mtpFile.Length -eq 0) { Write-Host "draft head is empty: $MtpModel" -ForegroundColor Red; exit 1 }
  foreach ($o in $options) {
    $o.Draft = [pscustomobject]@{ Path = $mtpFile.FullName; FileName = $mtpFile.Name; Bytes = $mtpFile.Length }
    # Muse drafts are DFlash2 heads, not MTP - the family switch in New-Plan
    # emits --dflash-model for them regardless of this kind. The same holds
    # for a Qwen4 launch pinned to its DFlash2 drafter (-DraftSel dflash).
    $o.DraftKind = if ($o.Target.Family -eq "muse" -or $DraftSel -eq "dflash") { "DFlash2" } else { "MTP" }
  }
}
# The console can ask for the MTP layers inside the model GGUF instead of a
# sidecar. serve still requires --mtp-model, and the nextn block lives in the
# trunk file itself (a3b/qwen4exp), so name the trunk as the head. fn has none.
if ($MtpInModel) {
  if ($MtpModel) { Write-Host "-MtpInModel and -MtpModel are mutually exclusive" -ForegroundColor Red; exit 1 }
  if ($DraftSel -in @("dflash", "timed")) { Write-Host "-MtpInModel and -DraftSel $DraftSel are mutually exclusive" -ForegroundColor Red; exit 1 }
  foreach ($o in $options) {
    if (($o.Target.Family -ne "a3b" -and $o.Target.Family -ne "agnes") -or -not $o.Target.HasMtp) {
      Write-Host "no in-model MTP layers: $($o.Target.Name) needs an MTP sidecar" -ForegroundColor Red; exit 1
    }
    $o.Draft = $null
    $o.DraftSelf = $o.Target.Arch -eq "qwen4exp"   # --mtp-model <trunk>
    $o.DraftKind = "MTP"
  }
}
$gpu = if ($memory.GpuName) { "$($memory.GpuName), $($memory.DedicatedGiB) GB GPU memory" } else { "no Radeon GPU found" }

function Show-Models {
  Clear-Host
  Write-Host "  gufo  -  $gpu" -ForegroundColor Cyan
  Write-Host ""
  if ($options.Count -eq 0) { Write-Host "  no model gufo can serve was found" -ForegroundColor Yellow }
  for ($i = 0; $i -lt [math]::Min(9, $options.Count); $i++) {
    $o = $options[$i]
    $tags = @()
    if ($o.DraftKind) { $tags += $o.DraftKind }
    if ($o.Vision) { $tags += "vision" }
    $draftEst = if ($o.TimedDflash) { [pscustomobject]@{ Bytes = [int64]$o.Draft.Bytes + [int64]$o.TimedDflash.Bytes } } else { $o.Draft }
    $need = Get-GufoMemoryEstimate $o.Target $o.Context 1 $draftEst
    $fit = Get-GufoFit $need $memory
    $color = if ($fit -eq "fits") { "White" } else { "Yellow" }
    Write-Host ("  {0}  {1,-26} {2,-12} {3,9}  {4,-14} {5}" -f ($i + 1), $o.Target.Name, $o.Target.Quant,
      (Format-GufoGiB ($o.Target.Bytes / 1GB)), ($tags -join " + "), $(if ($fit -eq "fits") { "" } else { $fit })) -ForegroundColor $color
  }
  $missing = @("fn", "27b", "a3b", "muse", "agnes") | Where-Object { $f = $_; -not ($targets | Where-Object { $_.Family -eq $f }) }
  if ($missing) {
    Write-Host ""
    Write-Host "  Not on this machine (pip install -U huggingface_hub, then):" -ForegroundColor DarkGray
    foreach ($f in $missing) { $i = Get-GufoFamilyInfo $f; Write-Host ("    {0,-20} {1}" -f $i.Title, $i.Download) -ForegroundColor DarkGray }
  }
  Write-Host ""
  $lastText = if ($settings.Last) { "Enter = start the last one ($($settings.Last.Title))   " } else { "" }
  Write-Host "  ${lastText}Q = quit" -ForegroundColor DarkGray
}

# Feature switches, by family. Lookup, survival and the draft vocabulary ride on
# speculative decoding; 27B has no survival or draft-vocab switch, and Muse's
# DFlash2 head carries neither (serve accepts --speculative dflash2 only).
function Get-Features($o) {
  $saved = $settings.Features[$o.Key]
  $f = [ordered]@{ Spec = [bool]$o.DraftKind
    Lookup = [bool]$o.DraftKind -and $o.Target.Family -ne "muse"
    Survival = $o.Target.Family -ne "27b" -and $o.Target.Family -ne "muse" -and [bool]$o.DraftKind
    Vocab = $false; Vision = [bool]$o.Vision; Think = $true; Context = $o.Context; Lan = $false }
  if ($saved) {
    foreach ($name in @($f.Keys)) { if ($null -ne $saved.$name) { $f[$name] = $saved.$name } }
  }
  if (-not $o.DraftKind) { $f.Spec = $false }
  if (-not $o.Vision) { $f.Vision = $false }
  if ($o.Contexts -notcontains [int]$f.Context) { $f.Context = $o.Context }
  $f
}

function Show-Features($o, $f) {
  Clear-Host
  Write-Host ("  {0} {1}" -f $o.Target.Name, $o.Target.Quant) -ForegroundColor Cyan
  Write-Host ("  {0}" -f $o.Target.Path) -ForegroundColor DarkGray
  Write-Host ""
  $box = { param($on, $available) if (-not $available) { "[-]" } elseif ($on) { "[x]" } else { "[ ]" } }
  $spec = [bool]$o.DraftKind; $rides = $spec -and $f.Spec; $family = $o.Target.Family
  $draftLabel = if ($o.DraftKind -eq "timed") { "timed: $($o.Draft.FileName) + $($o.TimedDflash.FileName)" }
    elseif ($spec) { "$($o.DraftKind)$(if ($o.Draft) { ': ' + $o.Draft.FileName })" }
    else { "no draft found: $($o.Info.DraftDownload)" }
  $rows = @(
    @("1", (& $box $f.Spec $spec), "Speculative decoding", $draftLabel, $spec),
    @("2", (& $box $f.Lookup ($rides -and $family -ne "muse")), "Prompt lookup", "drafts copied from the context; big win on code edits", ($rides -and $family -ne "muse")),
    @("3", (& $box $f.Survival ($rides -and $family -notin @("27b", "muse"))), "Survival stopping", "stop a draft chain once it is unlikely to be accepted", ($rides -and $family -notin @("27b", "muse"))),
    @("4", (& $box $f.Vocab ($rides -and $family -notin @("27b", "muse"))), "Latin draft vocabulary", "RECOMMENDED for English: ~5% faster, output identical", ($rides -and $family -notin @("27b", "muse"))),
    @("5", (& $box $f.Vision ([bool]$o.Vision)), "Images (vision)", $(if ($o.Vision) { $o.Vision.FileName } else { "no matching mmproj-BF16.gguf found" }), [bool]$o.Vision),
    @("6", (& $box $f.Think $true), "Thinking", "reasoning before the answer (clients can still turn it off per request)", $true),
    @("7", "   ", "Context", ("{0}K tokens per request  (press 7 to change)" -f ([int]$f.Context / 1024)), $true),
    @("8", (& $box $f.Lan $true), "Open to the network", $(if ($f.Lan) { "0.0.0.0, asks for an API key" } else { "this PC only (127.0.0.1)" }), $true))
  foreach ($r in $rows) {
    $color = if (-not $r[4]) { "DarkGray" } elseif ($r[0] -eq "4" -and -not $f.Vocab) { "Yellow" } else { "White" }
    Write-Host ("  {0} {1} {2,-24} {3}" -f $r[0], $r[1], $r[2], $r[3]) -ForegroundColor $color
  }
  $draftEst = if ($f.Spec) { if ($o.TimedDflash) { [pscustomobject]@{ Bytes = [int64]$o.Draft.Bytes + [int64]$o.TimedDflash.Bytes } } else { $o.Draft } } else { $null }
  $need = Get-GufoMemoryEstimate $o.Target ([int]$f.Context) 1 $draftEst
  Write-Host ""
  Write-Host ("  ~{0} of GPU memory: {1}" -f (Format-GufoGiB $need), (Get-GufoFit $need $memory)) -ForegroundColor DarkGray
  Write-Host "  Enter = start   B = back   D = show the command   Q = quit" -ForegroundColor DarkGray
}

function New-Plan($o, $f) {
  $t = $o.Target; $family = $t.Family
  $sampling = if ($f.Think) {
    $temp = if ($null -ne $t.Sampler.Temperature) { $t.Sampler.Temperature } else { 1.0 }
    $topP = if ($null -ne $t.Sampler.TopP) { $t.Sampler.TopP } else { 0.95 }
    $topK = if ($null -ne $t.Sampler.TopK) { $t.Sampler.TopK } else { 20 }
    @("--temperature", $temp.ToString($invariant), "--top-p", $topP.ToString($invariant), "--top-k", "$topK", "--min-p", "0")
  } else { @("--temperature", "0.7", "--top-p", "0.8", "--top-k", "20", "--min-p", "0") }
  $hostName = if ($f.Lan) { "0.0.0.0" } else { "127.0.0.1" }
  $server = @("serve", "--host", $hostName, "--port", "$(if ($Port) { $Port } else { 8888 })",
    "--sessions", "$(if ($Sessions) { $Sessions } else { 1 })")
  if ($f.Vision) { $server += @("--max-request-bytes", "134217728") }   # 64 images: base64 inflates 80 MiB to ~107 MiB
  $llm = @("llm", "--model", $t.Path, "--served-model-name", $o.Info.ServedName, "--context", "$(if ($Context) { $Context } else { $f.Context })",
    "--max-output-bytes", "8388608", "--think", $(if ($f.Think) { "on" } else { "off" })) + $sampling
  if ($script:ReasoningEffort -and $exeHelp -match '--reasoning-effort') { $llm += @("--reasoning-effort", $script:ReasoningEffort) }
  if ($MaxPendingPerClient) { $llm += @("--max-pending-per-client", "$MaxPendingPerClient") }
  if ($PrefillChunk) { $llm += @("--prefill-chunk", "$PrefillChunk") }
  # LPTune v1 edits live state once per conversation: gufo refuses the
  # disk-cache combination, so it is not emitted (the note in the lptune
  # block below says so).
  if ($CacheDiskDir -and $exeHelp -match '--cache-disk ' -and $LptuneStrength -le 0) { $llm += @("--cache-disk", $CacheDiskDir) }
  $vars = [ordered]@{}
  $labels = @()
  if ($f.Spec -and $o.DraftKind) {
    $dt = if ($script:DraftTokens) { "$script:DraftTokens" }   # else per-family defaults below
    $rest = @()
    switch ($family) {
      "fn" { $llm += @("--speculative", "mtp", "--mtp-model", $o.Draft.Path); if ($dt -and $exeHelp -match '--draft-tokens') { $llm += @("--draft-tokens", $dt) } }
      "27b" {
        $llm += @("--speculative", "dflash2", "--dflash-model", $o.Draft.Path)
        # DFlash2 keeps its 3-draft cap; lookup copies run up to 7.
        if ($f.Lookup) { $llm += @("--draft-tokens", $(if ($dt) { $dt } else { "7" })); $vars["GUFO_QWEN27_LOOKUP"] = "3" } else { $llm += @("--draft-tokens", $(if ($dt) { $dt } else { "3" })) }
      }
      "muse" {
        # Muse-Glimmer serves DFlash2 only (serve rejects every other backend).
        # 15 drafts measured best at 32K: docs\models\muse-glimmer\PERF-RESEARCH.md
        $llm += @("--speculative", "dflash2", "--dflash-model", $o.Draft.Path, "--draft-tokens", $(if ($dt) { $dt } else { "15" }))
      }
      "agnes" {
        $llm += @("--speculative", "mtp", "--mtp-model", $t.Path, "--draft-tokens", $(if ($dt) { $dt } else { "6" }))
      }
      "a3b" {
        if ($o.DraftKind -eq "timed") {
          $llm += @("--speculative", "timed", "--mtp-model", $o.Draft.Path, "--dflash-model", $o.TimedDflash.Path, "--min-draft-tokens", "1")
          if ($dt -and $exeHelp -match '--draft-tokens') { $llm += @("--draft-tokens", $dt) }
        }
        elseif ($o.DraftKind -eq "MTP") {
          $llm += @("--speculative", "mtp", "--draft-tokens", $(if ($dt) { $dt } else { "6" }))
          if ($o.DraftSelf) { $llm += @("--mtp-model", $o.Target.Path) }
          elseif ($o.Draft) { $llm += @("--mtp-model", $o.Draft.Path) }
        }
        else { $llm += @("--speculative", "dflash2", "--dflash-model", $o.Draft.Path, "--draft-tokens", $(if ($dt) { $dt } else { "7" }), "--min-draft-tokens", "1") }
      }
    }
    $labels += $o.DraftKind
    if ($family -notin @("27b", "muse")) {
      if ($f.Survival -and $exeHelp -match '--mtp-policy') { $llm += @("--mtp-policy", "survival"); $labels += "survival" }
      if ($f.Vocab -and $exeHelp -match '--mtp-draft-vocab') { $llm += @("--mtp-draft-vocab", "latin"); $labels += "latin vocab" }
      if ($f.Lookup -and $exeHelp -match '--prompt-lookup') { $llm += "--prompt-lookup"; $labels += "lookup" }
    }
    if ($f.Lookup -and $family -eq "27b") { $labels += "lookup" }
  } else { $labels += "no speculation" }
  if ($f.Vision) { $llm += @("--mmproj", $o.Vision.Path); $labels += "vision" }
  if ($LoopAdapter) {
    if (-not (Test-Path -LiteralPath $LoopAdapter)) { throw "loop adapter not found: $LoopAdapter" }
    if ($exeHelp -notmatch '--loop-adapter') { throw "this gufo.exe has no --loop-adapter (use the gufo-win build)" }
    $llm += @("--loop-adapter", $LoopAdapter)
    if ($LoopPasses -gt 0) { $llm += @("--loop-passes", "$LoopPasses") }
    if ($LoopPromptSplit) {
      if ($exeHelp -notmatch '--loop-prompt-split') { throw "this gufo.exe has no --loop-prompt-split (rebuild gufo-win)" }
      $llm += "--loop-prompt-split"
      $labels += "loop-split"
    }
    $labels += "loop"
  }
  if ($LptuneStrength -gt 0) {
    if (-not $LptuneModel) { throw "lptune strength needs -LptuneModel (adapter safetensors path)" }
    if (-not (Test-Path -LiteralPath $LptuneModel)) { throw "lptune model not found: $LptuneModel" }
    if ($exeHelp -notmatch '--lptune-model') { throw "this gufo.exe has no --lptune-model (rebuild gufo-win)" }
    if ($f.Spec -or $CacheDiskDir) {
      Write-Host "  note: LPTune runs without the disk cache (gufo rejects it); speculation is allowed but draft acceptance may shift" -ForegroundColor Yellow
    }
    $llm += @("--lptune-model", $LptuneModel, "--lptune-strength", $LptuneStrength.ToString($invariant))
    $labels += "lptune"
  }
  if ($f.Lan) {
    $key = Read-Host "  API key clients must send (Enter = none: anyone on the network can use the server)"
    if ($key) { $server += @("--api-key", $key) }
  }
  [pscustomobject]@{
    Title = "$($t.Name) $($t.Quant): $($labels -join ', '), $([int]$f.Context / 1024)K context, thinking $(if ($f.Think) { 'on' } else { 'off' })"
    Args = @($server + $llm); Env = [pscustomobject]$vars; Port = 8888; Host = $hostName; ServedName = $o.Info.ServedName
  }
}

$script:queue = [System.Collections.Generic.Queue[char]]::new([char[]]$Keys)
function Read-Key {
  if ($script:queue.Count -gt 0) {
    $c = $script:queue.Dequeue()
    if ($c -eq "E") { return [pscustomobject]@{ Key = "Enter"; KeyChar = [char]13 } }
    return [pscustomobject]@{ Key = [string]$c; KeyChar = $c }
  }
  if ($Keys) { exit 0 }
  [Console]::ReadKey($true)
}

while ($true) {
  Show-Models
  $key = Read-Key
  if ($key.Key -eq "Q" -or $key.Key -eq "Escape") { exit 0 }
  if ($key.Key -eq "Enter" -and $settings.Last) { Start-Plan $settings.Last; exit $LASTEXITCODE }
  $n = 0
  if (-not [int]::TryParse([string]$key.KeyChar, [ref]$n) -or $n -lt 1 -or $n -gt [math]::Min(9, $options.Count)) { continue }
  $o = $options[$n - 1]
  $f = Get-Features $o
  if ($Features) {
    # console overrides win over remembered choices
    foreach ($kv in ($Features -split ",")) {
      $p = $kv -split "=", 2
      $hit = @($f.Keys) | Where-Object { $_ -ieq $p[0] } | Select-Object -First 1
      if ($p.Count -eq 2 -and $hit) { $f[$hit] = ($p[1] -eq "on") }
    }
    # clamp to what this model actually has (same rules as Get-Features)
    if (-not $o.DraftKind) { $f.Spec = $false }
    if (-not $o.Vision) { $f.Vision = $false }
    if ($o.Target.Family -eq "27b") { $f.Survival = $false; $f.Vocab = $false }
    if ($o.Target.Family -eq "muse") { $f.Survival = $false; $f.Vocab = $false; $f.Lookup = $false }
    if ($o.Contexts -notcontains [int]$f.Context) { $f.Context = $o.Context }
  }
  $back = $false
  while (-not $back) {
    Show-Features $o $f
    $key = Read-Key
    switch -regex ([string]$key.KeyChar) {
      "1" { if ($o.DraftKind) { $f.Spec = -not $f.Spec } }
      "2" { if ($o.Target.Family -ne "muse") { $f.Lookup = -not $f.Lookup } }
      "3" { if ($o.Target.Family -notin @("27b", "muse")) { $f.Survival = -not $f.Survival } }
      "4" { if ($o.Target.Family -notin @("27b", "muse")) { $f.Vocab = -not $f.Vocab } }
      "5" { if ($o.Vision) { $f.Vision = -not $f.Vision } }
      "6" { $f.Think = -not $f.Think }
      "7" { $i = [array]::IndexOf($o.Contexts, [int]$f.Context); $f.Context = $o.Contexts[($i + 1) % $o.Contexts.Count] }
      "8" { $f.Lan = -not $f.Lan }
      "[bB]" { $back = $true }
      "[qQ]" { exit 0 }
      "[dD]" { $saveDry = $DryRun; $DryRun = $true; Start-Plan (New-Plan $o $f); $DryRun = $saveDry; Write-Host "  (any key)" -ForegroundColor DarkGray; [void](Read-Key) }
    }
    if ($key.Key -eq "Enter") {
      $plan = New-Plan $o $f
      $settings.Features[$o.Key] = [pscustomobject]$f
      if (-not $DryRun) { $settings.Last = $plan; Save-Settings }
      Start-Plan $plan
      exit $LASTEXITCODE
    }
  }
}
