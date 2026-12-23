"""Probe speculative draft acceptance vs prompt depth on the serve path.

Arm 1 = MTP, arm 2 = dflash2 (default mtp). Starts gufo serve with the
drafter, sends one greedy completion per depth with a non-repeating filler
prompt (no prompt lookup to confound), and prints prompt_tokens /
draft_tokens / draft_tokens_accepted / tok/s.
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
DF2 = os.path.join(
    _HOME, r"models\qwen4-35b-a3b-dflash2"
           r"\Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf")
ARM = (sys.argv[1] if len(sys.argv) > 1 else "mtp").lower()
PORT = 8098
DEPTHS = [512, 4096, 16384, 65536, 131072]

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
    """Non-repeating synthetic prose sized by the measured ~1.6 tokens/word.

    The old version counted sentences as words (~20 words each) and overshot
    every depth by 15-25x; count actual words and size by the token ratio.
    """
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


def wait_ready(proc: subprocess.Popen, log) -> bool:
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


def main() -> int:
    spec = (["--speculative", "dflash2", "--dflash-model", DF2]
            if ARM == "dflash2" else ["--speculative", "mtp", "--mtp-model",
                                      MTP])
    cmd = [
        GUFO, "serve", "--host", "127.0.0.1", "--port", str(PORT),
        "--sessions", "1", "--max-request-bytes", "134217728", "llm",
        "--model", MODEL, "--served-model-name", "unsloth/Qwen4-35B-A3B",
        "--context", "262144", "--max-output-bytes", "8388608",
        "--think", "off", *spec,
    ]
    print(f"arm={ARM} starting:", " ".join(cmd[:6]), "...", flush=True)
    log = open(os.path.join(os.environ["TEMP"],
               f"mtp-depth-probe-server-{ARM}.log"), "wb")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    try:
        if not wait_ready(proc, log):
            print("SERVER FAILED TO START", flush=True)
            return 1
        print(f"{'depth':>8} {'prompt_tok':>10} {'gen':>4} "
              f"{'drafted':>8} {'accepted':>8} {'accept%':>8} {'tok/s':>7}",
              flush=True)
        for depth in DEPTHS:
            text = filler_tokens(depth)
            prompt = (text + " In one sentence, what does the section above "
                             "describe?")
            t0 = time.time()
            resp = post("/v1/chat/completions", {
                "model": "unsloth/Qwen4-35B-A3B",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 64,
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
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()


if __name__ == "__main__":
    sys.exit(main())
