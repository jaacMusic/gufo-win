"""Paired LPTune A/B bench: hit an existing OpenAI endpoint, record tokens + text.

Companion to lptune_probe.py. The probe launches its own engine and checks the
functional gates (strength-0 bit-identity, strength-1 divergence). This script
does not start anything: it points at a running server so you can A/B the
LPTune-on engine against a LPTune-off restart with an identical workload.

For each prompt it records completion/prompt tokens, wall time, tok/s, and the
generated text (plus reasoning length when think is on). Run it once per arm
with --label, then diff the two JSON files (--compare) to see the token delta
and whether any deterministic answer flipped.

Usage:
  python lptune_ab.py --base http://127.0.0.1:8888 --label on
  python lptune_ab.py --base http://127.0.0.1:8888 --label off
  python lptune_ab.py --compare on.json off.json
"""
import argparse
import json
import os
import time
import urllib.request

MODEL = "unsloth/Qwen4-35B-A3B"
OUT_DIR = os.path.join(os.environ.get("TEMP", "."), "lptune-ab")

# Deterministic checks: (prompt, substring the answer must contain).
CHECKS = [
    ("What is 1234 * 5678? Reply with only the number.", "7006652"),
    ("What is the capital city of Australia? Reply with only the city.", "canberra"),
    ("Name the only even prime number. Reply with only the number.", "2"),
]

# Generative prompts: coding/reasoning that run long (LPTune's benefit regime).
GEN = [
    ("cache", "Write a production-quality Python LRU cache with TTL expiration. "
              "Include type hints, docstrings, thread-safety, and a short paragraph "
              "on the design trade-offs versus functools.lru_cache."),
    ("train", "Three trains A, B, C move on one track. A is 120 km/h, B is 90 km/h "
              "and starts 30 minutes later, C closes the gap. Show every step of your "
              "reasoning and find when B catches A, assuming they start together from "
              "the same point at t=0 with B actually leaving 30 min after A."),
    ("multiproc", "Explain the difference between process-based and thread-based "
                  "parallelism in Python. Give concrete code for each and say when to "
                  "pick which, covering the GIL and memory overhead."),
    ("sort", "Implement a stable merge sort in Rust that works on any type implementing "
             "Ord, with tests. Explain the stability argument and the allocation cost."),
    ("cap", "Describe the CAP theorem and the PACELC extension. Be concrete about what "
            "trades happen during a network partition versus normal operation."),
]


def post(base: str, payload: dict, timeout: int = 1800) -> dict:
    req = urllib.request.Request(
        base.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def run(base: str, temp: float, max_gen: int, max_check: int) -> dict:
    rows = []
    for q, expected in CHECKS:
        t0 = time.time()
        resp = post(base, {"model": MODEL, "max_tokens": max_check,
                           "temperature": temp,
                           "messages": [{"role": "user", "content": q}]})
        dt = time.time() - t0
        msg = resp["choices"][0]["message"]
        content = (msg.get("content") or "").strip()
        usage = resp.get("usage", {})
        rows.append({
            "kind": "check", "name": q, "expect": expected,
            "completion_tokens": usage.get("completion_tokens"),
            "prompt_tokens": usage.get("prompt_tokens"),
            "wall_s": round(dt, 2),
            "tps": round(usage.get("completion_tokens", 0) / dt, 1) if dt else 0,
            "content": content,
            "reasoning_chars": len(msg.get("reasoning_content") or ""),
        })
    for name, prompt in GEN:
        t0 = time.time()
        resp = post(base, {"model": MODEL, "max_tokens": max_gen,
                           "temperature": temp,
                           "messages": [{"role": "user", "content": prompt}]})
        dt = time.time() - t0
        msg = resp["choices"][0]["message"]
        usage = resp.get("usage", {})
        rows.append({
            "kind": "gen", "name": name, "prompt": prompt,
            "completion_tokens": usage.get("completion_tokens"),
            "prompt_tokens": usage.get("prompt_tokens"),
            "wall_s": round(dt, 2),
            "tps": round(usage.get("completion_tokens", 0) / dt, 1) if dt else 0,
            "content": (msg.get("content") or "").strip(),
            "reasoning_chars": len(msg.get("reasoning_content") or ""),
        })
    return {"base": base, "temp": temp, "rows": rows}


def compare(a: dict, b: dict) -> None:
    ra = {r["name"]: r for r in a["rows"]}
    rb = {r["name"]: r for r in b["rows"]}
    print(f"{'prompt':>10} {'kind':>6} {'tok A':>7} {'tok B':>7} {'dTok%':>7} "
          f"{'tpsA':>6} {'tpsB':>6}  check")
    ta = tb = 0
    for name in ra:
        x, y = ra[name], rb.get(name, {})
        xa = x.get("completion_tokens") or 0
        xb = y.get("completion_tokens") or 0
        ta += xa
        tb += xb
        d = (100.0 * (xb - xa) / xa) if xa else 0.0
        mark = ""
        if x["kind"] == "check":
            want = (x.get("expect") or "").lower()
            oka = bool(want) and want in x["content"].lower()
            okb = bool(want) and want in (y.get("content") or "").lower()
            mark = f"A={'ok' if oka else 'MISS'} B={'ok' if okb else 'MISS'}"
        print(f"{name:>10} {x['kind']:>6} {xa:>7} {xb:>7} {d:>+7.1f} "
              f"{x.get('tps',0):>6} {y.get('tps',0):>6}  {mark}")
    d = (100.0 * (tb - ta) / ta) if ta else 0.0
    print(f"{'TOTAL':>10} {'':>6} {ta:>7} {tb:>7} {d:>+7.1f}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8888")
    ap.add_argument("--label", default="arm")
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--max-gen", type=int, default=4096)
    ap.add_argument("--max-check", type=int, default=2048)
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    if args.compare:
        a = json.load(open(args.compare[0], encoding="utf-8"))
        b = json.load(open(args.compare[1], encoding="utf-8"))
        compare(a, b)
        return 0
    res = run(args.base, args.temp, args.max_gen, args.max_check)
    path = os.path.join(OUT_DIR, f"{args.label}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    tot = sum(r["completion_tokens"] or 0 for r in res["rows"])
    print(f"arm={args.label} base={args.base} temp={args.temp} "
          f"total_completion_tokens={tot} -> {path}")
    for r in res["rows"]:
        print(f"  {r['name']:>10} {r['kind']:>5} tok={r['completion_tokens']} "
              f"tps={r['tps']} reason={r['reasoning_chars']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
