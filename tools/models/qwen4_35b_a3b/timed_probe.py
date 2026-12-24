"""GPU validation probe: timed drafter routing (item 1) vs MTP-only.

Starts gufo serve twice on a greedy GENERATIVE workload -- one arm with the
MTP sidecar alone (--speculative mtp), one with timed routing over both the
MTP sidecar and the DFlash2 drafter (--speculative timed). The workload is
generative on purpose: the timed router counts a cycle invalid when prompt
lookup copies history (kCopy), so a copy-heavy workload would starve the
trial; fresh prose gives it valid MTP/DFlash2 cycles to choose between.

Two things must hold:
  * row-invariance -- the timed arm reproduces the MTP arm's greedy
    completions token-for-token. The target verifies every drafted token, so
    the drafter choice cannot change greedy output; a DIFFERS verdict is a bug.
  * router engagement -- the timed arm's server log shows the router deciding.

Usage: python timed_probe.py   (Qwen4-35B-A3B + MTP + DFlash2)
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
MTP = os.path.join(
    _HOME, r"models\qwen4-35b-a3b\MTP\mtp-Qwen4-35B-A3B-Q5_K.gguf")
DFLASH2 = os.path.join(
    _HOME, r"models\qwen4-35b-a3b\DFLASH"
           r"\dflash2-Qwen4-35B-A3B-Q8_0.gguf")
PORT = 8098
MAX_TOKENS = 512

# Generative prompts: the model writes fresh prose, so draft cycles are valid
# (not prompt-lookup copies) and the router has real observations to weigh.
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


def run_arm(name: str, spec_args: list, completions: dict) -> bool:
    cmd = [
        GUFO, "serve", "--host", "127.0.0.1", "--port", str(PORT),
        "--sessions", "1", "--max-request-bytes", "134217728", "llm",
        "--model", MODEL, "--served-model-name", "unsloth/Qwen4-35B-A3B",
        "--context", "262144", "--max-output-bytes", "8388608",
        "--think", "off",
    ] + spec_args
    print(f"\n=== arm={name} starting ({' '.join(spec_args)}) ===", flush=True)
    log_path = os.path.join(os.environ["TEMP"], f"timed-probe-server-{name}.log")
    log = open(log_path, "wb")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    try:
        if not wait_ready(proc):
            print("SERVER FAILED TO START", flush=True)
            return False
        print(f"{'pr':>2} {'prompt_tok':>10} {'gen':>4} {'drafted':>8} "
              f"{'accepted':>8} {'accept%':>8} {'tok/s':>7}", flush=True)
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
            drafted = usage.get("draft_tokens", 0)
            accepted = usage.get("draft_tokens_accepted", 0)
            acc = 100.0 * accepted / drafted if drafted else 0.0
            tps = ct / dt if dt else 0.0
            print(f"{i:>2} {pt:>10} {ct:>4} {drafted:>8} {accepted:>8} "
                  f"{acc:>8.1f} {tps:>7.1f}", flush=True)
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
    mtp: dict = {}
    timed: dict = {}
    run_arm("mtp", ["--speculative", "mtp", "--mtp-model", MTP], mtp)
    run_arm("timed", ["--speculative", "timed", "--mtp-model", MTP,
                      "--dflash-model", DFLASH2, "--min-draft-tokens", "1"],
            timed)

    print("\n=== cross-arm completion check (timed must be token-exact) ===",
          flush=True)
    ok = True
    for i in range(len(PROMPTS)):
        same = mtp.get(i) == timed.get(i)
        ok = ok and same and i in mtp and i in timed
        print(f"prompt={i}: {'IDENTICAL' if same else 'DIFFERS'}", flush=True)

    # Router engagement: the timed arm must log at least one decision.
    log_path = os.path.join(os.environ["TEMP"], "timed-probe-server-timed.log")
    decisions = []
    try:
        with open(log_path, "r", errors="replace") as f:
            decisions = [ln.strip() for ln in f
                         if "timed drafter routing decided" in ln]
    except OSError as exc:
        print(f"could not read timed server log: {exc}", flush=True)
    print(f"\nrouter decisions logged: {len(decisions)}", flush=True)
    for d in decisions[:5]:
        print(f"  {d}", flush=True)
    router_engaged = len(decisions) > 0

    print(f"\n=== verdict ===", flush=True)
    print(f"row-invariance (timed == mtp): {'PASS' if ok else 'FAIL'}",
          flush=True)
    print(f"router engaged: {'PASS' if router_engaged else 'FAIL'}",
          flush=True)
    return 0 if (ok and router_engaged) else 1


if __name__ == "__main__":
    sys.exit(main())