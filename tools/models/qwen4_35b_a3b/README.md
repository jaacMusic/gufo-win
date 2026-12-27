# LPTune A/B bench + engine restart (Qwen4-35B-A3B)

Tooling for paired LPTune on/off benchmarking and for restarting the gufo
engine at a chosen LPTune strength. Companion to the mechanism write-up in
[docs/LPTUNE-REVIEW.md](../../../docs/LPTUNE-REVIEW.md).

## Scripts

### `lptune_ab.py` — paired bench against a running server

Hits an already-running OpenAI-compatible endpoint (it does **not** launch an
engine). Runs three deterministic checks (1234*5678, capital of Australia,
only even prime) plus five long-form coding/reasoning prompts at greedy
temperature, records completion/prompt tokens, wall time, tok/s, content and
reasoning length, and writes `%TEMP%\lptune-ab\<label>.json`.

```
python lptune_ab.py --base http://127.0.0.1:8888 --label on     # arm 1
python lptune_ab.py --base http://127.0.0.1:8888 --label off    # arm 2
python lptune_ab.py --compare "%TEMP%\lptune-ab\on.json" "%TEMP%\lptune-ab\off.json"
```

Defaults: `--temp 0 --max-gen 4096 --max-check 2048`. Caps must allow
completions to finish naturally or token deltas are censored (the xhigh
reasoning budget can exceed both). Check rows store an `expect` field;
`--compare` reads it.

### `restart_lptune.py` — restart the engine at a chosen strength

```
python restart_lptune.py 0     # OFF: emits no --lptune flags (byte-identical to off)
python restart_lptune.py 1     # ON:  --lptune-model + --lptune-strength 1
```

Kills `gufo.exe`, waits for the port to free, relaunches gufo with the
production arg set (loopback, `--think on`, xhigh, vision, spec=off), waits
for `/v1/models` (default `--timeout 60`; model load is ~30s), then verifies
`engine_ready` and that the live command line matches the requested strength
(strength 0 must have **no** lptune flags; strength>0 must have them). Prints
the engine log tail on failure.

**Why a scheduled task.** The engine must run in the logged-in user's
interactive session (session 1) to reach the GPU, and must survive the
calling shell exiting. `subprocess.Popen` (job-killed by the harness) and WMI
`Win32_Process Create` (session 0 / wrong context) both fail for this. The
script registers a one-shot task `gufo-lptune-restart` with an **Interactive
principal** (`LogonType Interactive`, `ExecutionTimeLimit 0`), which runs
gufo in your session and leaves it running. This mirrors how the repo launches
persistent processes (see [docs/WINDOWS-DEV.md](../../../docs/WINDOWS-DEV.md)
for the fetch-script precedent).

## Constraints

- **One engine at a time.** ~113 GiB unified memory; a second gufo fails with
  `hipMalloc`. `restart_lptune.py` kills the current engine first. Check
  `tasklist /fi "imagename eq gufo.exe"` before benching.
- **The console cannot drive this.** `engine_console` gates launch/stop behind
  login+MFA; its Bearer key only gates the `/v1` passthrough. This script is
  the restart path. Killing the engine orphans the console's slot (its
  `/api/status` is port-based, so it still shows running; the stop button may
  be stale until the next console launch).
- Greedy (`--temp 0`) makes the A/B comparable; the engine honors per-request
  temperature even though it launches with `--temperature 1`.

## A/B result (2026-12-26/27, greedy, spec=off, xhigh)

| | ON (strength 1) | OFF (strength 0) |
|---|---|---|
| Deterministic checks | 3/3 pass | 3/3 pass |
| Total completion tokens | 15,179 | 15,399 |
| Throughput | ~50–63 tok/s | ~29–62 tok/s |

Per-prompt deltas (ON vs OFF) are mixed: cache +3.8%, train −7.9%,
multiproc +17.9%, sort 0%, cap −6.5%; TOTAL +1.4% toward ON. **LPTune is
token-neutral and quality-preserving on short single-turn prompts.** That is
consistent with docs/LPTUNE-REVIEW.md: the benefit concentrates in long
multi-step agentic runs (native >1k tokens), not one-shots.

## Caveats / how to extend for future tests

- This is a small local proxy, **not** the eval-corpus gate (paired strength 0
  vs 1 over a coding-agent corpus) that docs/LPTUNE-REVIEW.md requires before
  any default-on. For a real gate, raise `--max-gen`/`--max-check` and the
  prompt set, and run more than one repetition per arm.
- `train` and `sort` hit the 4096 cap on both arms (partial censoring); raise
  `--max-gen` if you need uncapped counts.
- Both arms ran spec=off to match. To bench LPTune × speculation, launch with
  the spec feature on and note that draft acceptance shifts under the edit
  (docs/LPTUNE-REVIEW.md: −4.3pp MTP, −1.3pp DFlash2).
- To add prompts, edit `CHECKS` / `GEN` in `lptune_ab.py`; to change the
  production arg set, edit the `gufo_args` list in `restart_lptune.py`.
