"""GPU validation probe: LPTune adapter flags on Qwen4-35B-A3B.

Three sequential arms, one engine process at a time:
  off  no LPTune flags (baseline greedy completions)
  s0   --lptune-model <adapter> --lptune-strength 0
  s1   --lptune-model <adapter> --lptune-strength 1

Two gates:
  * strength 0 must reproduce the off arm byte for byte -- the adapter is
    loaded but never applied, so this arm protects existing bit-identity.
  * strength 1 must DIFFER from off -- the one-shot GDN state edit is the
    feature; identical completions would mean the edit never reached the
    recurrent state (wrong layer map, stale state, or a silent no-op).
Token counts and tok/s are reported for the delta; quality is out of scope
here (see docs/LPTUNE-REVIEW.md for the eval proposal).

--with-spec adds four speculative arms (MTP and DFlash2, each off vs
strength 1) and reports per-request draft acceptance from the response
usage -- the review's "acceptance shift under MTP/DFlash2" measurement.

Usage: python lptune_probe.py [--with-spec]   (run fetch-lptune.ps1 first)
"""
import json
import os
import subprocess
import sys
import time
import urllib.request

GUFO = r"build\gpu-test\gufo.exe"
_HOME = os.path.expanduser("~")
MODEL = os.path.join(
    _HOME, r"models\qwen4-35b-a3b\UD-Q4_K_XL"
           r"\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
LPTUNE = os.path.join(_HOME, r"models\lptune\lptune.safetensors")
MTP = os.path.join(
    _HOME, r"models\qwen4-35b-a3b\MTP\mtp-Qwen4-35B-A3B-Q5_K.gguf")
DFLASH = os.path.join(
    _HOME, r"models\qwen4-35b-a3b\DFLASH\dflash2-Qwen4-35B-A3B-Q8_0.gguf")
# Launcher a3b-family defaults: MTP drafts 6; DFlash2 drafts 7, min 1.
MTP_ARGS = ["--speculative", "mtp", "--mtp-model", MTP,
            "--draft-tokens", "6"]
DF_ARGS = ["--speculative", "dflash2", "--dflash-model", DFLASH,
           "--draft-tokens", "7", "--min-draft-tokens", "1"]
PORT = 8098
MAX_TOKENS = 512

# Generative prompts (same two the timed probe uses): fresh prose gives the
# edit a long canvas, so a working state edit almost surely diverges.
PROMPTS = [
    "Explain in clear prose how speculative decoding lets a large language "
    "model generate tokens faster without changing its output. Describe the "
    "distinct roles of the draft model and the target model, and why the "
    "target still has to check every proposed token.",
    "Write a short, vivid paragraph describing a storm gathering over the sea "
    "at dusk, with careful attention to the changing light and the wind.",
]


def post(path: str, payload: dict) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.loads(r.read().decode())


def wait_ready(proc: subprocess.Popen) -> bool:
    deadline = time.time() + 240
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(
                    f"http://127.0.0.1:{PORT}/v1/models", timeout=5) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False


def run_arm(name: str, extra_args: list, completions: dict,
            draft_stats: dict | None = None,
            rates: dict | None = None) -> bool:
    cmd = [
        GUFO, "serve", "--host", "127.0.0.1", "--port", str(PORT),
        "--sessions", "1", "--max-request-bytes", "134217728", "llm",
        "--model", MODEL, "--served-model-name", "unsloth/Qwen4-35B-A3B",
        "--context", "262144", "--max-output-bytes", "8388608",
        "--think", "off",
    ] + extra_args
    print(f"\n=== arm={name} starting "
          f"({' '.join(extra_args) or 'no lptune flags'}) ===", flush=True)
    log_path = os.path.join(os.environ["TEMP"], f"lptune-probe-server-{name}.log")
    log = open(log_path, "wb")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    try:
        if not wait_ready(proc):
            print("SERVER FAILED TO START", flush=True)
            return False
        print(f"{'pr':>2} {'prompt_tok':>10} {'gen':>4} {'tok/s':>7}", flush=True)
        for i, prompt in enumerate(PROMPTS):
            t0 = time.time()
            resp = post("/v1/chat/completions", {
                "model": "unsloth/Qwen4-35B-A3B",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": MAX_TOKENS,
                "temperature": 0,
            })
            dt = time.time() - t0
            usage = resp.get("usage", {})
            pt = usage.get("prompt_tokens", 0)
            ct = usage.get("completion_tokens", 0)
            tps = ct / dt if dt else 0.0
            drafted = usage.get("draft_tokens", 0) or 0
            accepted = usage.get("draft_tokens_accepted", 0) or 0
            if not drafted:
                timings = resp.get("timings", {}) or {}
                drafted = timings.get("draft_n", 0) or 0
                accepted = timings.get("draft_n_accepted", 0) or 0
            if draft_stats is not None:
                draft_stats[i] = (drafted, accepted)
            if rates is not None:
                rates[i] = tps
            print(f"{i:>2} {pt:>10} {ct:>4} {tps:>7.1f}", flush=True)
            completions[i] = resp["choices"][0]["message"]["content"]
        return True
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()


def main() -> int:
    # One engine process at a time: a second gufo.exe OOMs the shared carve.
    running = subprocess.run(
        ["tasklist", "/fi", "imagename eq gufo.exe"],
        capture_output=True, text=True).stdout
    if "gufo.exe" in running:
        print("refusing to start: gufo.exe is already running", flush=True)
        return 1
    if not os.path.exists(LPTUNE):
        print(f"missing {LPTUNE} -- run fetch-lptune.ps1 first", flush=True)
        return 1
    with_spec = "--with-spec" in sys.argv[1:]
    if with_spec:
        for path in (MTP, DFLASH):
            if not os.path.exists(path):
                print(f"missing {path}", flush=True)
                return 1

    off: dict = {}
    s0: dict = {}
    s1: dict = {}
    ok_off = run_arm("off", [], off)
    ok_s0 = run_arm("s0", ["--lptune-model", LPTUNE,
                           "--lptune-strength", "0"], s0)
    ok_s1 = run_arm("s1", ["--lptune-model", LPTUNE,
                           "--lptune-strength", "1"], s1)

    print("\n=== gates ===", flush=True)
    inv = ok_off and ok_s0 and all(
        off.get(i) == s0.get(i) and i in off for i in range(len(PROMPTS)))
    print(f"strength-0 bit-identity (off == s0): {'PASS' if inv else 'FAIL'}",
          flush=True)

    applied = ok_s1
    for i in range(len(PROMPTS)):
        a, b = off.get(i, ""), s1.get(i, "")
        differs = a != b and bool(b)
        applied = applied and differs
        first = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]),
                     min(len(a), len(b)))
        print(f"prompt={i}: {'DIFFERS' if differs else 'IDENTICAL'} "
              f"(first difference at char {first}; off {len(a)} chars, "
              f"s1 {len(b)} chars)", flush=True)
    print(f"strength-1 edit applied (differs from off): "
          f"{'PASS' if applied else 'FAIL'}", flush=True)

    spec_ok = True
    if with_spec:
        spec_arms = []
        for fam, args in (("mtp", MTP_ARGS), ("df", DF_ARGS)):
            base: dict = {}
            edited: dict = {}
            base_stats: dict = {}
            edited_stats: dict = {}
            base_rates: dict = {}
            edited_rates: dict = {}
            ok = (
                run_arm(f"{fam}-off", args, base, base_stats, base_rates)
                and run_arm(
                    f"{fam}-s1",
                    args + ["--lptune-model", LPTUNE,
                            "--lptune-strength", "1"],
                    edited, edited_stats, edited_rates))
            spec_arms.append((fam, base, edited, base_stats, edited_stats,
                              base_rates, edited_rates, ok))

        print("\n=== spec gates ===", flush=True)
        for (fam, base, edited, base_stats, edited_stats,
                base_rates, edited_rates, ok) in spec_arms:
            differs = ok
            for i in range(len(PROMPTS)):
                a, b = base.get(i, ""), edited.get(i, "")
                d = a != b and bool(b)
                differs = differs and d
                first = next((k for k in range(min(len(a), len(b)))
                              if a[k] != b[k]), min(len(a), len(b)))
                print(f"{fam} prompt={i}: "
                      f"{'DIFFERS' if d else 'IDENTICAL'} "
                      f"(first diff at char {first})", flush=True)
            print(f"{fam}: edit applied under speculation: "
                  f"{'PASS' if differs else 'FAIL'}", flush=True)
            spec_ok = spec_ok and differs
            for label, stats, rts in (("off", base_stats, base_rates),
                                      ("s1", edited_stats, edited_rates)):
                drafted = sum(v[0] for v in stats.values())
                accepted = sum(v[1] for v in stats.values())
                acc = 100.0 * accepted / drafted if drafted else float("nan")
                tps = sum(rts.values()) / len(rts) if rts else float("nan")
                print(f"  {fam}-{label}: acceptance {acc:.1f}% "
                      f"({accepted}/{drafted}), {tps:.1f} tok/s avg",
                      flush=True)

    log_path = os.path.join(os.environ["TEMP"], "lptune-probe-server-s1.log")
    try:
        with open(log_path, "r", errors="replace") as f:
            errs = [ln.strip() for ln in f
                    if "LPTune" in ln and ("fail" in ln.lower()
                                           or "error" in ln.lower())]
        for e in errs[:5]:
            print(f"  s1 log: {e}", flush=True)
    except OSError:
        pass

    verdict = inv and applied and spec_ok
    print(f"\n=== verdict: {'PASS' if verdict else 'FAIL'} ===", flush=True)
    return 0 if verdict else 1


if __name__ == "__main__":
    sys.exit(main())
