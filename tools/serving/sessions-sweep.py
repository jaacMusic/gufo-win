#!/usr/bin/env python3
"""Sessions-sweep harness: serve one model at several --sessions values and
benchmark each arm with tools/serving/gufo-serving-bench.py.

For every sessions value the script kills any running gufo engine (one engine
process at a time is a hard platform rule), relaunches `gufo serve` with the
production-equivalent flags for the model family, waits for readiness, raises
the per-client pending cap (all localhost clients share one admission queue),
runs the concurrency matrix, and collects the artifact. A final table compares
aggregate output throughput, inter-token latency and TTFT across arms.

  sessions-sweep.py --model qwen4 --sessions 1,4 --context 524288
  sessions-sweep.py --model qwen4 --sessions 1,4 --no-mtp          # AR arm
  sessions-sweep.py --model qwen4 --sessions 1,4 --dflash-model <drafter.gguf>
  sessions-sweep.py --model flash-next --sessions 1,2 --context 131072
  sessions-sweep.py --model qwen4 --sessions 1,4 --dry-run   # print commands only
  sessions-sweep.py --model qwen4 -- --temperature 0 --suite my-suite.json

Args after `--` are forwarded verbatim to gufo-serving-bench.py. Model files
are discovered under the usual roots (HF cache, ./models, ../models,
~/models, LM Studio, llama.cpp cache); --model-path overrides discovery.
Artifacts land in /artifacts/sessions-sweep/<timestamp>/ (git-ignored).
"""

import argparse
import datetime
import http.client
import json
import os
import re
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# Production-equivalent serve flags per model family (mirrors the saved
# launcher configuration and tools/windows/run-flash-next.ps1). Sampling is
# part of the workload definition: keep it identical across arms.
FAMILIES = {
    "qwen4": {
        "dirs": ["qwen4-35b-a3b*", "qwen4-35b-a3b"],
        "quant": "UD-Q4_K_XL",
        "served": "unsloth/Qwen4-35B-A3B",
        "context": 524288,
        "sampling": ["--think", "on", "--temperature", "1", "--top-p", "0.95",
                     "--top-k", "20", "--min-p", "0", "--reasoning-effort", "xhigh"],
        "mtp_extra": ["--draft-tokens", "6", "--mtp-policy", "survival",
                      "--mtp-draft-vocab", "latin", "--prompt-lookup"],
        "mtp_pattern": "mtp-*Q5_K*.gguf",
    },
    "flash-next": {
        "dirs": ["qwen38-flash-next*", "qwen3.8-flash-next*"],
        "quant": "UD-Q4_K_XL",
        "served": "flash-next",
        "context": 262144,
        "sampling": ["--think", "on", "--temperature", "1.0", "--top-p", "0.95",
                     "--top-k", "20", "--min-p", "0"],
        "mtp_extra": ["--mtp-policy", "survival", "--mtp-draft-vocab", "latin",
                      "--prompt-lookup"],
        "mtp_pattern": "mtp-*.gguf",
    },
}


def model_roots():
    hub = os.environ.get("HF_HUB_CACHE")
    if not hub:
        hf_home = os.environ.get("HF_HOME")
        hub = (os.path.join(hf_home, "hub") if hf_home
               else str(Path.home() / ".cache" / "huggingface" / "hub"))
    local_appdata = os.environ.get("LOCALAPPDATA", "")
    candidates = [
        Path(hub), REPO / "models", REPO.parent / "models", Path.home() / "models",
        Path.home() / ".lmstudio" / "models",
        Path.home() / ".cache" / "lm-studio" / "models",
        Path(local_appdata) / "llama.cpp" if local_appdata else None,
    ]
    seen, roots = set(), []
    for c in candidates:
        if c is None or not c.is_dir():
            continue
        full = c.resolve()
        if full not in seen:
            seen.add(full)
            roots.append(full)
    return roots


def _shards(quant_dir, quant):
    for pattern in ("*00001-of-*.gguf", "*.gguf"):
        for shard in sorted(quant_dir.glob(pattern)):
            name = shard.name.lower()
            if "mmproj" in name or name.startswith("mtp"):
                continue
            return shard
    return None


def discover(family):
    """Return (model, mtp, mmproj, description) or raise with a hint."""
    fam = FAMILIES[family]
    for root in model_roots():
        for pattern in fam["dirs"]:
            for snap in sorted(root.glob(pattern)):
                quant_dir = snap / fam["quant"]
                if not quant_dir.is_dir():
                    continue
                model = _shards(quant_dir, fam["quant"])
                if model is None:
                    continue
                mtp = None
                for cand in sorted((snap / "MTP").glob(fam["mtp_pattern"])):
                    if cand.is_file():
                        mtp = cand
                        break
                mmproj = None
                for cand_dir in (snap, quant_dir):
                    for cand in sorted(cand_dir.glob("mmproj*.gguf")):
                        if cand.is_file():
                            mmproj = cand
                            break
                    if mmproj:
                        break
                return model, mtp, mmproj, f"{snap} ({fam['quant']})"
    raise SystemExit(
        f"no {family} {fam['quant']} snapshot found under the usual model roots; "
        f"pass --model-path explicitly")


def api_request(base, method, path, body=None, timeout=30):
    u = urllib.parse.urlparse(base)
    conn = http.client.HTTPConnection(u.hostname, u.port, timeout=timeout)
    try:
        conn.request(method, path,
                     json.dumps(body) if body is not None else None,
                     {"Content-Type": "application/json"})
        resp = conn.getresponse()
        data = resp.read().decode(errors="replace")
        return resp.status, data
    finally:
        conn.close()


def kill_gufo(timeout_s=60):
    subprocess.run(["taskkill", "/F", "/IM", "gufo.exe"],
                   capture_output=True)
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        out = subprocess.run(["tasklist", "/FI", "imagename eq gufo.exe", "/NH"],
                             capture_output=True, text=True).stdout
        if "gufo.exe" not in out:
            return True
        time.sleep(1)
    return False


def tail(path, lines=40):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return "".join(fh.readlines()[-lines:])
    except OSError:
        return ""


def load_error(log_path):
    """Pull the actionable line out of a failed engine log."""
    text = tail(log_path, 200)
    for pat in (r".*exceeds state capacity.*", r".*hipMalloc failed.*",
                r".*failed to load.*", r".*error.*"):
        m = re.findall(pat, text, re.IGNORECASE)
        if m:
            return m[-1].strip()[:300]
    return text.strip().splitlines()[-1][:300] if text.strip() else "no log"


def serve_cmd(gufo, fam, model, mtp, mmproj, sessions, context, port,
              dflash=None):
    cmd = [str(gufo), "serve", "--host", "127.0.0.1", "--port", str(port),
           "--sessions", str(sessions), "--max-request-bytes", "134217728",
           "llm", "--model", str(model), "--served-model-name", fam["served"],
           "--context", str(context), "--max-output-bytes", "8388608"]
    cmd += fam["sampling"]
    if dflash:
        # DFlash2 and MTP are exclusive drafters; the DFlash2 arm wins.
        cmd += ["--speculative", "dflash2", "--dflash-model", str(dflash)]
    elif mtp:
        cmd += ["--speculative", "mtp", "--mtp-model", str(mtp)] + fam["mtp_extra"]
    if mmproj:
        cmd += ["--mmproj", str(mmproj)]
    return cmd


def wait_ready(base, proc, log_path, timeout_s):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            return False, load_error(log_path)
        try:
            status, _ = api_request(base, "GET", "/v1/models", timeout=5)
            if status == 200:
                return True, ""
        except OSError:
            pass
        time.sleep(2)
    return False, f"not ready within {timeout_s}s"


def stat(d, *keys, default=None):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def arm_row(sessions, result):
    agg = result.get("aggregate", {})
    lat = result.get("latency", {})
    stage = result.get("stage", {})
    return {
        "sessions": sessions,
        "concurrency": result.get("_concurrency"),
        "output_tok_s_median": stat(agg, "output_tokens_per_second", "median"),
        "output_tok_s_p95": stat(agg, "output_tokens_per_second", "p95"),
        "decode_tok_s_median": stat(stage, "decode_tokens_per_second", "median"),
        "itl_median_ms": stat(lat, "server_inter_token_ms", "median"),
        "itl_p95_ms": stat(lat, "server_inter_token_ms", "p95"),
        "ttft_median_ms": stat(lat, "server_ttft_ms", "median"),
        "request_p50_ms": stat(lat, "request_ms", "median"),
        "request_p95_ms": stat(lat, "request_ms", "p95"),
        "plans": result.get("executionPlans"),
    }


def print_table(rows):
    header = (f"{'sess':>4} {'C':>2} | {'out/s':>7} {'p95':>7} {'dec/s':>7} | "
              f"{'ITL':>7} {'p95':>7} | {'TTFT':>8} | {'req p50':>8} {'p95':>8} | plans")
    print(header)
    print("-" * len(header))
    for r in rows:
        if r.get("error"):
            print(f"{r['sessions']:>4} {'-':>2} | FAILED: {r['error']}")
            continue

        def fmt(v, spec="7.1f"):
            return format(v, spec) if isinstance(v, (int, float)) else "-"
        print(f"{r['sessions']:>4} {r['concurrency']:>2} | "
              f"{fmt(r['output_tok_s_median'])} {fmt(r['output_tok_s_p95'])} "
              f"{fmt(r['decode_tok_s_median'])} | "
              f"{fmt(r['itl_median_ms'], '7.2f')} {fmt(r['itl_p95_ms'], '7.2f')} | "
              f"{fmt(r['ttft_median_ms'], '8.1f')} | "
              f"{fmt(r['request_p50_ms'], '8.1f')} {fmt(r['request_p95_ms'], '8.1f')} | "
              f"{','.join(r['plans'] or [])}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=sorted(FAMILIES))
    ap.add_argument("--model-path", help="explicit GGUF (skips discovery; sidecars "
                                         "are looked up beside it)")
    ap.add_argument("--dflash-model",
                    help="DFlash2 drafter GGUF; arms then serve with "
                         "--speculative dflash2 instead of the MTP sidecar")
    ap.add_argument("--no-mtp", action="store_true",
                    help="serve without any drafter (AR baseline arm)")
    ap.add_argument("--sessions", default="1,2,4,8", help="comma-separated arms")
    ap.add_argument("--context", type=int, default=None,
                    help="default: family production context "
                         "(qwen4 524288, flash-next 262144)")
    ap.add_argument("--port", type=int, default=8888)
    ap.add_argument("--concurrency", default="1,2,4,8")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--repetitions", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--gufo", default=str(REPO / "build" / "release" / "gufo.exe"))
    ap.add_argument("--out", default=None, help="artifact dir "
                    "(default /artifacts/sessions-sweep/<timestamp>)")
    ap.add_argument("--ready-timeout", type=int, default=600)
    ap.add_argument("--keep-server", action="store_true",
                    help="leave the last engine running")
    ap.add_argument("--dry-run", action="store_true",
                    help="print discovery + commands without running")
    # Everything after `--` is forwarded verbatim to gufo-serving-bench.py.
    argv = sys.argv[1:]
    if "--" in argv:
        cut = argv.index("--")
        bench_args = ap.parse_args(argv[:cut])
        extra = argv[cut + 1:]
    else:
        bench_args, extra = ap.parse_args(argv), []

    sessions = [int(s) for s in bench_args.sessions.split(",") if s.strip()]
    if any(s < 1 for s in sessions):
        ap.error("--sessions values must be >= 1")
    context = bench_args.context or FAMILIES[bench_args.model]["context"]
    fam = FAMILIES[bench_args.model]
    gufo = Path(bench_args.gufo)
    base = f"http://127.0.0.1:{bench_args.port}"
    bench_entry = REPO / "tools" / "serving" / "gufo-serving-bench.py"

    if bench_args.model_path:
        model = Path(bench_args.model_path).resolve()
        snap = model.parent          # quant dir; its parent holds MTP/ and mmproj
        mtp = next(iter(sorted((snap.parent / "MTP").glob(fam["mtp_pattern"]))), None)
        mmproj = next((c for d in (snap.parent, snap)
                       for c in sorted(d.glob("mmproj*.gguf")) if c.is_file()), None)
        desc = f"{model} (explicit)"
    else:
        model, mtp, mmproj, desc = discover(bench_args.model)

    dflash = None
    if bench_args.dflash_model:
        dflash = Path(bench_args.dflash_model).resolve()
        if not dflash.is_file():
            ap.error(f"--dflash-model not found: {dflash}")
    if bench_args.no_mtp:
        mtp = None

    print(f"model:    {desc}")
    print(f"shard:    {model}")
    print(f"dflash2:  {dflash or 'not set'}")
    print(f"mtp:      {mtp or 'NOT FOUND (speculative disabled)'}")
    print(f"mmproj:   {mmproj or 'NOT FOUND (text only)'}")
    print(f"engine:   {gufo}")
    print(f"arms:     sessions={sessions} context={context} port={bench_args.port}")

    if not bench_args.dry_run and not gufo.is_file():
        raise SystemExit(f"gufo engine not found at {gufo}; build it first "
                         f"(tools/windows/build.ps1) or pass --gufo")

    out_dir = Path(bench_args.out) if bench_args.out else \
        REPO / "artifacts" / "sessions-sweep" / \
        datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    if not bench_args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        if not bench_args.keep_server:
            # Also runs when the sweep crashes mid-arm, so no engine is left
            # orphaned holding the GPU.
            import atexit
            atexit.register(kill_gufo)

    bench_cmd = [sys.executable, str(bench_entry), "--base-url", base,
                 "--gufo", str(gufo), "--concurrency", bench_args.concurrency,
                 "--warmup", str(bench_args.warmup),
                 "--repetitions", str(bench_args.repetitions),
                 "--max-tokens", str(bench_args.max_tokens)] + extra

    rows, arm_records = [], []
    for sessions_n in sessions:
        tag = f"s{sessions_n}-c{context}"
        serve = serve_cmd(gufo, fam, model, mtp, mmproj, sessions_n, context,
                          bench_args.port, dflash=dflash)
        artifact = out_dir / f"bench-{bench_args.model}-{tag}.json"
        print(f"\n=== sessions={sessions_n} context={context} ===")
        print("serve:", " ".join(serve))
        if bench_args.dry_run:
            print("bench:", " ".join(bench_cmd + ["--output", str(artifact)]))
            continue
        if not kill_gufo():
            rows.append({"sessions": sessions_n, "error": "gufo.exe would not exit"})
            arm_records.append({"sessions": sessions_n, "status": "failed",
                                "error": "gufo.exe would not exit"})
            continue
        log_path = out_dir / f"gufo-{tag}.log"
        with open(log_path, "w", encoding="utf-8") as log:
            proc = subprocess.Popen(serve, stdout=log, stderr=subprocess.STDOUT)
            ready, err = wait_ready(base, proc, log_path, bench_args.ready_timeout)
        if not ready:
            print(f"FAILED to serve: {err}")
            rows.append({"sessions": sessions_n, "error": err})
            arm_records.append({"sessions": sessions_n, "status": "failed",
                                "error": err, "log": str(log_path)})
            continue
        try:
            api_request(base, "POST", "/admin/config",
                        {"max-pending": 16, "max-pending-per-client": 16})
        except OSError as exc:
            print(f"warning: could not raise pending caps: {exc}")
        print("ready; benching ...")
        bench_log = out_dir / f"bench-{tag}.log"
        with open(bench_log, "w", encoding="utf-8") as blog:
            rc = subprocess.run(bench_cmd + ["--output", str(artifact)],
                                stdout=blog, stderr=subprocess.STDOUT).returncode
        if rc != 0 or not artifact.is_file():
            print(f"bench FAILED (rc={rc}); tail:\n{tail(bench_log, 25)}")
            rows.append({"sessions": sessions_n, "error": f"bench rc={rc}"})
            arm_records.append({"sessions": sessions_n, "status": "failed",
                                "error": f"bench rc={rc}", "log": str(bench_log)})
            continue
        try:
            data = json.loads(artifact.read_text(encoding="utf-8"))
            for key, result in data.get("results", {}).items():
                m = re.fullmatch(r"c(\d+)", key)
                if m:
                    row = arm_row(sessions_n, result)
                    row["concurrency"] = int(m.group(1))
                    rows.append(row)
            for warning in data.get("warnings", []):
                print(f"warning: {warning}")
            arm_records.append({"sessions": sessions_n, "status": "ok",
                                "artifact": str(artifact)})
        except (ValueError, OSError) as exc:
            print(f"could not read artifact: {exc}")
            rows.append({"sessions": sessions_n, "error": f"artifact: {exc}"})
            arm_records.append({"sessions": sessions_n, "status": "failed",
                                "error": str(exc)})

    rows.sort(key=lambda r: (r["sessions"], r.get("concurrency", 0)))
    print("\n=== comparison (output tok/s = effective end-to-end per round) ===")
    print_table(rows)
    if not bench_args.dry_run:
        summary = {"model": bench_args.model, "context": context,
                   "port": bench_args.port, "gufo": str(gufo),
                   "concurrency": bench_args.concurrency,
                   "warmup": bench_args.warmup,
                   "repetitions": bench_args.repetitions,
                   "max_tokens": bench_args.max_tokens,
                   "bench_args": extra, "arms": arm_records, "rows": rows}
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2),
                                              encoding="utf-8")
        print(f"\nartifacts: {out_dir}")


if __name__ == "__main__":
    main()