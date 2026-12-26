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

Usage: python lptune_probe.py   (run fetch-lptune.ps1 first)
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


def run_arm(name: str, extra_args: list, completions: dict) -> bool:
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

    verdict = inv and applied
    print(f"\n=== verdict: {'PASS' if verdict else 'FAIL'} ===", flush=True)
    return 0 if verdict else 1


if __name__ == "__main__":
    sys.exit(main())
