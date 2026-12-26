# Fetch + verify the LPTune adapter for Qwen4-35B-A3B (docs/LPTUNE-REVIEW.md).
#
# LPTune is a one-shot learned edit of the 30 Gated DeltaNet recurrent states:
# the engine loads it with --lptune-model and applies it with --lptune-strength.
# The engine validates schema and shapes itself; this script only fetches the
# two small files and checks the published SHA-256, so a truncated or moved
# download cannot masquerade as the adapter.
param(
  [string]$Revision = 'main',
  [string]$Dest = "$env:USERPROFILE\models\lptune"
)
$ErrorActionPreference = 'Stop'
$repo = 'latentport/LPTune-Qwen4-35b-Efficient'
$files = @(
  @{ name = 'lptune.safetensors'; size = 63406368; sha = '8614f0cfdfc876b8bc3d4d9bb8e64223b96bce10ad52cf31ecadc74b2280c6b8' },
  @{ name = 'config.json';        size = 1029;     sha = '314cc44fb2488398b748f3ed39b0fedf724af279f1cab84664f9bae8fc63068c' }
)
New-Item -ItemType Directory -Force $Dest | Out-Null
foreach ($f in $files) {
  $out = Join-Path $Dest $f.name
  if ((Test-Path $out) -and (Get-Item $out).Length -eq $f.size -and
      (Get-FileHash -Algorithm SHA256 $out).Hash.ToLower() -eq $f.sha) {
    Write-Host "skip $($f.name) (present, sha256 matches)"
    continue
  }
  $url = "https://huggingface.co/$repo/resolve/$Revision/$($f.name)"
  Write-Host "fetching $url"
  Invoke-WebRequest -Uri $url -OutFile "$out.tmp" -TimeoutSec 300
  if ((Get-Item "$out.tmp").Length -ne $f.size) { Remove-Item "$out.tmp" -Force; throw "size mismatch for $($f.name)" }
  $got = (Get-FileHash -Algorithm SHA256 "$out.tmp").Hash.ToLower()
  if ($got -ne $f.sha) { Remove-Item "$out.tmp" -Force; throw "sha256 mismatch for $($f.name): got $got" }
  Move-Item "$out.tmp" $out -Force
  Write-Host "ok $($f.name) sha256 matches"
}
exit 0
