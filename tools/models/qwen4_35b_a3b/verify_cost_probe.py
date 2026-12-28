"""Verify-cost receipts for the item-2 cost-model re-fit (NEURALSPLICE-REVIEW).

Collects the receipts needed to fit round_ms / plain_step_ms = a + b*rows on
this box: one AR server and one MTP server per draft width (1/2/4/7). Width
is held exact with --mtp-policy survival (full width, then capped by
--draft-tokens; engine.cpp clamps drafts to max_draft_tokens). Each cell
sends greedy generative prompts -- fresh prose, so draft cycles are valid
drafter proposals, not prompt-lookup copies -- at max_tokens=1 (prefill +
first cycle) and at full length, and records the serve usage counters.

verify_cost_fit.py turns these into steps = C - A, measured rows per cycle
= D/S + 1 and step cost per width. Receipts and server logs land in
%TEMP%\\opencode\\verify-cost-*; nothing personal is committed.

Usage: python verify_cost_probe.py [--gufo <path>] [--quick]
       (--quick sends one prompt per arm; smoke only, not decision-grade)
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

_HOME = os.path.expanduser("~")
MODEL = os.path.join(
    _HOME, r"models\qwen4-35b-a3b\UD-Q4_K_XL"
           r"\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
MTP = os.path.join(
    _HOME, r"models\qwen4-35b-a3b\MTP\mtp-Qwen4-35B-A3B-Q5_K.gguf")
PORT = 8098
MAX_TOKENS = 512
WIDTHS = [1, 2, 4, 7]

# Generative prompts: the model writes fresh prose, so draft cycles are valid
# (same reasoning as timed_probe.py; copy-heavy text would measure prompt
# lookup, not the drafter+verify curve).
PROMPTS = [
    "Explain in clear prose how speculative decoding lets a large language "
    "model generate tokens faster without changing its output. Describe the "
    "distinct roles of the draft model and the target model, and why the "
    "target still has to check every proposed token.",
    "Write a short, vivid paragraph describing a storm gathering over the sea "
    "at dusk, with careful attention to the changing light and the wind.",
    "Describe, in plain prose, how an operating system decides which process "
    "runs next, and what happens when a process waits for disk or network.",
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


def timed_request(prompt: str, max_tokens: int):
    t0 = time.time()
    resp = post("/v1/chat/completions", {
        "model": "unsloth/Qwen4-35B-A3B",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
    })
    return (time.time() - t0) * 1000.0, resp


def run_arm(name: str, gufo: str, spec_args: list, prompts: list) -> list:
    cmd = [
        gufo, "serve", "--host", "127.0.0.1",
        "--port", str(PORT),
        "--sessions", "1", "--max-request-bytes", "134217728", "llm",
        "--model", MODEL, "--served-model-name", "unsloth/Qwen4-35B-A3B",
        "--context", "262144", "--max-output-bytes", "8388608",
        "--think", "off", *spec_args,
    ]
    print(f"\n=== arm={name} starting ({' '.join(spec_args) or 'AR'}) ===",
          flush=True)
    log_path = os.path.join(
        os.environ["TEMP"], f"verify-cost-server-{name}.log")
    log = open(log_path, "wb")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    cells = []
    try:
        if not wait_ready(proc):
            print(f"SERVER FAILED TO START (arm={name}); see {log_path}",
                  flush=True)
            sys.exit(1)
        for i, prompt in enumerate(prompts):
            ttft_ms, _ = timed_request(prompt, 1)
            total_ms, resp = timed_request(prompt, MAX_TOKENS)
            usage = resp.get("usage", {})
            cell = {
                "arm": name,
                "prompt": i,
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "C": usage.get("completion_tokens", 0),
                "D": usage.get("draft_tokens", 0) or 0,
                "A": usage.get("draft_tokens_accepted", 0) or 0,
                "total_ms": round(total_ms, 1),
                "ttft_ms": round(ttft_ms, 1),
            }
            cells.append(cell)
            s = max(cell["C"] - cell["A"], 1)
            width = cell["D"] / s if cell["D"] else 0.0
            step = ((total_ms - ttft_ms) / (s - 1)) if s > 1 else 0.0
            print(f"  prompt={i} C={cell['C']} D={cell['D']} A={cell['A']} "
                  f"S={s} width={width:.2f} step_ms={step:.2f} "
                  f"tok/s={cell['C'] * 1000 / total_ms:.1f}", flush=True)
        return cells
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gufo", default=r"build\release\gufo.exe",
                    help="gufo binary (default: production release build)")
    ap.add_argument("--quick", action="store_true",
                    help="one prompt per arm (smoke only)")
    args = ap.parse_args()
    if not os.path.exists(args.gufo):
        print(f"gufo binary not found: {args.gufo}", flush=True)
        return 1

    prompts = PROMPTS[:1] if args.quick else PROMPTS
    cells = run_arm("ar", args.gufo, [], prompts)
    for k in WIDTHS:
        cells += run_arm(
            f"mtp-k{k}", args.gufo,
            ["--speculative", "mtp", "--mtp-model", MTP,
             "--draft-tokens", str(k), "--min-draft-tokens", "1",
             "--mtp-policy", "survival"],
            prompts)

    # The sweep is only decision-grade if the arms actually measured
    # different widths; a collapsed width policy would fake the curve.
    # Check arm MEANS: within-arm spread across prompts is natural
    # (survival width is text-dependent), arm collapse is not.
    widths = {}
    for c in cells:
        if c["D"]:
            s = max(c["C"] - c["A"], 1)
            widths.setdefault(c["arm"], []).append(c["D"] / s)
    means = {a: sum(v) / len(v) for a, v in widths.items()}
    if len(means) > 1 and max(means.values()) - min(means.values()) < 0.5:
        lo, hi = min(means.values()), max(means.values())
        print(f"WARNING: arm mean widths did not spread "
              f"({lo:.2f}..{hi:.2f}); the sweep may be invalid",
              flush=True)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = os.path.join(os.environ["TEMP"], "opencode",
                           f"verify-cost-{stamp}")
    os.makedirs(out_dir, exist_ok=True)
    receipt = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "gufo": args.gufo,
        "model": MODEL,
        "mtp": MTP,
        "max_tokens": MAX_TOKENS,
        "quick": args.quick,
        "cells": cells,
    }
    path = os.path.join(out_dir, "receipts.json")
    with open(path, "w") as f:
        json.dump(receipt, f, indent=1)
    print(f"\nreceipts: {path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())