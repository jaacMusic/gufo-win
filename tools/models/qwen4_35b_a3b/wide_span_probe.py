"""GO/NO-GO probe: wide copy spans vs the 8-row decode cap (copy-heavy).

Starts gufo serve twice on one copy-heavy workload -- a long unique text the
model must repeat verbatim, so prompt lookup fills chains with history
copies -- once with the decode cap as shipped (GUFO_WIDE_SPAN unset) and
once with GUFO_WIDE_SPAN=16 so solo greedy copy chains verify through the
wide segments. A wide win on this workload is the signal to keep wiring;
a loss or tie says stop (the Inc1 fix stays as correctness insurance).

Prefill is identical in both arms (same prompt, same weights), so the tok/s
difference is decode speed diluted by a shared prefill cost; drafted and
accepted confirm the copy mechanism actually engaged.

Usage: python wide_span_probe.py   (Qwen4-35B-A3B + MTP only)
"""
import json
import os
import random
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
PORT = 8098
SPAN = 16
DEPTHS = [2048, 8192, 32768]
MAX_TOKENS = 512

SUBJECTS = [
    "the compiler pipeline", "the runtime scheduler", "the memory allocator",
    "the network stack", "the query planner", "the cache layer",
    "the tokenizer frontend", "the attention kernel", "the batch decoder",
    "the sampling controller", "the kv store", "the profiler daemon",
    "the checkpoint writer", "the shard rebalancer", "the error tracker",
    "the log compressor", "the metrics collector", "the session manager",
    "the draft verifier", "the weight loader",
]
VERBS = [
    "processes", "validates", "reorders", "compresses", "forwards",
    "replays", "inspects", "partitions", "reduces", "traces",
]
OBJECTS = [
    "each incoming record", "the pending queue", "a stalled worker",
    "the hot partition", "every sampled block", "the fallback path",
    "a rejected draft", "the warm cache", "each committed token",
    "the tail latency",
]


def filler_tokens(target: int) -> str:
    """Unique non-repeating prose sized by the measured ~1.6 tokens/word."""
    rng = random.Random(7)
    sents = []
    words = 0
    i = 0
    target_words = max(64, int(target / 1.6))
    while words < target_words:
        s = rng.choice(SUBJECTS)
        v = rng.choice(VERBS)
        o = rng.choice(OBJECTS)
        n = i
        i += 1
        sent = (f"Section {n}: {s} {v} {o} while keeping record {n} intact "
                f"and reporting its checksum {n * 7919 % 100000} downstream.")
        sents.append(sent)
        words += len(sent.split())
    return " ".join(sents)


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


def run_arm(name, span, completions) -> bool:
    env = dict(os.environ)
    if span is None:
        env.pop("GUFO_WIDE_SPAN", None)
    else:
        env["GUFO_WIDE_SPAN"] = str(span)
    cmd = [
        GUFO, "serve", "--host", "127.0.0.1", "--port", str(PORT),
        "--sessions", "1", "--max-request-bytes", "134217728", "llm",
        "--model", MODEL, "--served-model-name", "unsloth/Qwen4-35B-A3B",
        "--context", "262144", "--max-output-bytes", "8388608",
        "--think", "off", "--speculative", "mtp", "--mtp-model", MTP,
    ]
    print(f"\n=== arm={name} (GUFO_WIDE_SPAN={span}) starting ===", flush=True)
    log = open(os.path.join(os.environ["TEMP"],
                            f"wide-span-probe-server-{name}.log"), "wb")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    try:
        if not wait_ready(proc):
            print("SERVER FAILED TO START", flush=True)
            return False
        print(f"{'depth':>8} {'prompt_tok':>10} {'gen':>4} "
              f"{'drafted':>8} {'accepted':>8} {'accept%':>8} {'tok/s':>7}",
              flush=True)
        for depth in DEPTHS:
            text = filler_tokens(depth)
            prompt = (text + " Copy the sections above exactly, in order, "
                              "starting from the first one. Repeat them word "
                              "for word without adding, omitting, or changing "
                              "anything.")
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
            print(f"{depth:>8} {pt:>10} {ct:>4} {drafted:>8} {accepted:>8}"
                  f" {acc:>8.1f} {tps:>7.1f}", flush=True)
            content = resp["choices"][0]["message"]["content"]
            completions[depth] = content
            print(f"         completion head: {content[:80]!r}", flush=True)
        return True
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()


def main() -> int:
    baseline: dict = {}
    wide: dict = {}
    run_arm("baseline", None, baseline)
    run_arm("wide", SPAN, wide)
    print("\n=== cross-arm completion check (wide must be token-exact) ===",
          flush=True)
    ok = True
    for depth in DEPTHS:
        same = baseline.get(depth) == wide.get(depth)
        ok = ok and same and depth in baseline and depth in wide
        print(f"depth={depth}: {'IDENTICAL' if same else 'DIFFERS'}",
              flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())