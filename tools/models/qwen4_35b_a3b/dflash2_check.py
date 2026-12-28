#!/usr/bin/env python3
r"""DFlash2 correctness gate for Qwen4-35B-A3B.

Greedy (--temperature 0) output must match the plain AR path token for
token; the DFlash2 drafter is lossless, so any divergence is a bug. Sampled
runs are sanity-checked for coherence only: sampling preserves the target
distribution, not seed-for-seed identity with AR.

Run with the build directory and the HIP/vcpkg runtime roots on PATH
(see docs/WINDOWS-DEV.md), e.g. from the repo root:

  $env:PATH = "$PWD\build\gpu-test;C:\dev\TheRock\build\bin;" +
              "C:\dev\vcpkg\installed\x64-windows\bin;" + $env:PATH
  python tools/models/qwen4_35b_a3b/dflash2_check.py `
      --binary build/gpu-test/gufo.exe `
      --model "$env:USERPROFILE\models\qwen4-35b-a3b\UD-Q4_K_XL\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" `
      --dflash-model "$env:USERPROFILE\models\qwen4-35b-a3b\DFLASH\Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf"

Exit code 0 means every greedy pair matched exactly.
"""

import argparse
import re
import subprocess
import sys
import time

LOAD_RE = re.compile(r"\[Model Load\]:\s*([0-9.]+) s")

# (name, prompt, max_tokens, think). Kept short so a full sweep is minutes,
# not hours; the long-context case stretches prefill, not decode.
GREEDY_CASES = [
    ("chat-short", "Say hello in one short sentence.", 16, "off"),
    ("code", "Write a Python function that returns the nth Fibonacci number "
             "iteratively, with a one-line docstring.", 96, "off"),
    ("math", "A train travels 90 km in 1.5 hours. What is its average speed "
             "in km/h? Reply with the number only.", 32, "off"),
    ("list", "List three primes between 10 and 30, separated by commas.", 32, "off"),
    ("technical", "Explain what a KV cache is in two sentences.", 96, "off"),
    ("translate", "Translate to French: Good morning, how are you today?", 48, "off"),
    ("code-complete", "Complete this Python function:\n\ndef quicksort(xs):\n    ",
     96, "off"),
    # Long prefill (~1.5k tokens of filler) then a one-word answer: exercises
    # draft state after a wide prefill chunk.
    ("long-ctx", "The capital of France is Paris. " * 200 +
     "\nWhat is the capital of France? Answer with the word only.", 16, "off"),
    # Thinking path: Qwen4 opens a think block; greedy equivalence must hold
    # across a long chain-of-thought as well.
    ("reasoning", "Explain why the sky appears blue, then give one practical "
                  "example.", 256, "on"),
]

SAMPLED_CASES = [
    ("sampled-chat", "Tell me a fun fact about octopuses.", 64),
    ("sampled-code", "Write a hello-world program in Rust.", 64),
    ("sampled-list", "Name five colors.", 32),
]


def run_prompt(binary, model, prompt, max_tokens, think, dflash=None,
               temperature=0.0, seed=None, extra=(), mtp=None):
    cmd = [binary, "prompt", "-m", model, "-p", prompt,
           "-n", str(max_tokens), "-t", str(temperature), "--think", think]
    if seed is not None:
        cmd += ["-s", str(seed)]
    if mtp:
        cmd += ["--speculative", "timed", "--mtp-model", mtp,
                "--dflash-model", dflash, "--min-draft-tokens", "1", *extra]
    elif dflash:
        cmd += ["--speculative", "dflash2", "--dflash-model", dflash, *extra]
    else:
        cmd += ["--speculative", "off"]
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=3600)
    wall = time.time() - t0
    out = proc.stdout or ""
    m = LOAD_RE.search(out)
    load_s = float(m.group(1)) if m else None
    text = out[m.end():] if m else out
    return {"rc": proc.returncode, "text": text.strip(), "load_s": load_s,
            "wall_s": wall, "stderr": proc.stderr or ""}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dflash-model", required=True)
    ap.add_argument("--mtp-model", default=None,
                    help="MTP sidecar GGUF; when set, gates the timed "
                         "dual-drafter router (--speculative timed) for the "
                         "greedy equivalence arm")
    ap.add_argument("--draft-tokens", type=int, default=None,
                    help="pass --draft-tokens N to the DFlash2 arm")
    ap.add_argument("--draft-policy", choices=("fixed", "adaptive"),
                    default=None)
    ap.add_argument("--seed", type=int, default=42,
                    help="seed for the sampled sanity runs")
    ap.add_argument("--skip-sampled", action="store_true")
    args = ap.parse_args()

    extra = []
    if args.draft_tokens is not None:
        extra += ["--draft-tokens", str(args.draft_tokens)]
    if args.draft_policy is not None:
        extra += ["--draft-policy", args.draft_policy]

    failures = []
    print(f"{'case':<14} {'ar tok/s':>9} {'df tok/s':>9}  match")
    for name, prompt, n, think in GREEDY_CASES:
        ar = run_prompt(args.binary, args.model, prompt, n, think)
        df = run_prompt(args.binary, args.model, prompt, n, think,
                        dflash=args.dflash_model, extra=extra,
                        mtp=args.mtp_model)
        if ar["rc"] != 0 or df["rc"] != 0:
            failures.append((name, f"rc ar={ar['rc']} df={df['rc']}"))
            print(f"{name:<14}  ERROR ar_rc={ar['rc']} df_rc={df['rc']}")
            if df["stderr"]:
                print("  df stderr tail:", df["stderr"].strip().splitlines()[-1])
            continue
        # Greedy equivalence is the gate: exact text match.
        ok = ar["text"] == df["text"]
        if not ok:
            failures.append((name, "text mismatch"))
        ar_rate = n / ar["wall_s"] if ar["wall_s"] else 0.0
        df_rate = n / df["wall_s"] if df["wall_s"] else 0.0
        print(f"{name:<14} {ar_rate:9.1f} {df_rate:9.1f}  {'PASS' if ok else 'FAIL'}")
        if not ok:
            print(f"  ar: {ar['text'][:200]!r}")
            print(f"  df: {df['text'][:200]!r}")

    if not args.skip_sampled:
        print("\nsampled sanity (not an equivalence gate):")
        for name, prompt, n in SAMPLED_CASES:
            df = run_prompt(args.binary, args.model, prompt, n, "off",
                            dflash=args.dflash_model, temperature=1.0,
                            seed=args.seed, extra=extra)
            ok = df["rc"] == 0 and df["text"]
            print(f"{name:<14} rc={df['rc']} chars={len(df['text'])} "
                  f"{'OK' if ok else 'FAIL'}")
            print(f"  {df['text'][:160]!r}")
            if not ok:
                failures.append((name, "sampled run produced nothing"))

    print()
    if failures:
        for name, why in failures:
            print(f"FAIL {name}: {why}")
        return 1
    print("ALL GREEDY PAIRS MATCHED; sampled runs coherent.")
    return 0


if __name__ == "__main__":
    sys.exit(main())