# Release procedure

Releases are tagged `vX.Y.Z` on `main` and published from
https://github.com/jaacMusic/gufo-win/releases. The release body is the
hand-written notes file (headline, measured tables, What changed), in the
style of `release-0.4.0-notes.md` / `release-0.6.0-notes.md` at the repo root.

## Asset naming convention

Exactly one zip per release, named `gufo-windows-v<version>.zip`
(`gufo-windows-v0.5.0.zip`, `gufo-windows-v0.6.0.zip`). No date-stamped
names for tagged releases.

## Release body conventions

Every delta in the body is **positive when it is an improvement**, so a
reader never has to decode a sign. Two shapes, never a bare negative:

- Higher-is-better (tok/s, prefill throughput): `+33%`, `+13.7%`.
- Lower-is-better (latency, TTFT, load time, token count): the gain carries
  a direction word — `+40% faster`, `+89% less`. A bare `+89%` beside the
  word "prefill" reads as *more* prefill, and `−40%` reads as a regression.

Tables keep `Baseline | Final` (plus a `Δ` column where the table already has
one); the sign carries improvement and the direction word carries the metric
direction. The model docs under `docs/models/<model>/` keep the raw arithmetic
sign (`−39.8%`) because they record measurement, not presentation — only the
release body is normalised.

## Steps

1. Finish and **commit everything the release claims**: the release binary
   is built from the working tree, so uncommitted changes (code or docs)
   make the tag lie about what shipped. Verify with `git status --short`.
2. Build: `tools\windows\build.ps1` (preset release).
3. Package: `powershell -ExecutionPolicy Bypass -File tools\windows\package.ps1 -Version v0.6.0`
   -> `dist\gufo-windows-v0.6.0.zip`. The staged `README.txt` records the
   commit it was built from.
4. Push `main` (fast-forward; `--force-with-lease` only after history
   rewrites, then confirm the remote tip author is
   `jaacMusic <juan.avila97@gmail.com>`).
5. Tag and push: `git tag -a v0.6.0 -m "v0.6.0" <commit> && git push origin v0.6.0`.
   Re-pointing a published tag: delete remote and local tag, re-tag, push —
   and note GitHub turns the release into a **draft** when its tag is deleted;
   republish with `gh release edit v0.6.0 -R jaacMusic/gufo-win --draft=false`.
6. Publish with gh, targeting the fork explicitly (a bare `gh` command can
   resolve to the upstream `gufo-org/gufo` repo):
   `gh release create v0.6.0 -R jaacMusic/gufo-win --title "Gufo-win v0.6.0" --notes-file release-0.6.0-notes.md --verify-tag`
7. Attach the zip: `gh release upload v0.6.0 -R jaacMusic/gufo-win dist\gufo-windows-v0.6.0.zip --clobber`.
8. Verify asset name and release body at the release URL.

## Correcting an already-published body

`gh release edit <tag> -R jaacMusic/gufo-win --notes-file release-<version>-notes.md`
replaces **only** the body: title, draft flag and attached assets survive
(confirmed on v0.10.0 — title `Gufo-win v0.10.0`, asset
`gufo-windows-v0.10.0.zip`, `isDraft=false` all intact). Commit and push the
notes file in the same change so the tracked file and the published body stay
byte-identical.

## Verifying a published body on Windows

PowerShell decodes `gh` stdout with the console code page, not UTF-8, so `→`,
`—` and `−` come back mangled and any regex over them fails silently — a
"0 minus signs" result can be a decoding artefact rather than a clean body.
Set the code page first, and read the file as UTF-8 without a BOM:

```powershell
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$enc = New-Object System.Text.UTF8Encoding($false)
$a = (([System.IO.File]::ReadAllText((Resolve-Path release-0.10.0-notes.md), $enc)) -replace "`r`n", "`n")
$b = (((gh release view v0.10.0 -R jaacMusic/gufo-win --json body -q .body) -join "`n") -replace "`r`n", "`n")
$a.TrimEnd() -eq $b.TrimEnd()                        # must be True
([char[]]$b | Where-Object { $_ -eq [char]0x2212 }).Count   # must be 0
```

Normalise **and trim both sides** — trimming only one reports a false mismatch
on the trailing newline.

`--json body -q .body` yields an **array of lines** here, so `-join` it before
comparing lengths. `gh release view` has no `title` field — the release title
is `name`. And never trust a bare `gh release view`/`list` in this tree: it
resolves to the upstream `gufo-org/gufo` (v0.44.0) while the fork's latest is
v0.10.0, so the two "latest releases" are different projects.

Benchmarks quoted in the notes follow [BENCHMARKS.md](BENCHMARKS.md):
one engine process at a time, same snapshot and bench command on both
sides, and the comparison table refreshed in the model's `BENCHMARKS.md`.
