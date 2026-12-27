"""Restart the gufo engine at a chosen LPTune strength and wait until it serves.

Companion to lptune_ab.py for the A/B: the bench only points at a running
server, so this driver owns the (disruptive) restart. It kills the current
engine, relaunches it through tools\\windows\\launcher.ps1 with -LptuneStrength
<0|1> (0 emits no --lptune flags => byte-identical to off), waits for
/v1/models, and reports whether the live gufo command line actually carries the
lptune flags. One engine at a time (unified memory).

Usage: python restart_lptune.py <0|1> [--port 8888] [--timeout 300]
"""
import argparse
import base64
import os
import socket
import subprocess
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
LAUNCHER = os.path.join(ROOT, "tools", "windows", "launcher.ps1")
# Model paths resolve under the user profile (spec_depth_probe.py convention);
# override with GUFO_QWEN4_MODEL / GUFO_LPTUNE when the layout differs.
_HOME = os.path.expanduser("~")
MODEL = os.environ.get("GUFO_QWEN4_MODEL") or os.path.join(
    _HOME, r"models\qwen4-35b-a3b\UD-Q4_K_XL",
    "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
LPTUNE = os.environ.get("GUFO_LPTUNE") or os.path.join(
    _HOME, r"models\lptune\lptune.safetensors")
MMPROJ = os.path.join(_HOME, r"models\qwen4-35b-a3b\mmproj-BF16.gguf")
SERVED = "unsloth/Qwen4-35B-A3B"
EXE = os.path.join(ROOT, "build", "release", "gufo.exe")
# Mirrors the console launch (spec=off, vision+think on, xhigh).
FEATURES = ("spec=off,lookup=on,survival=on,vocab=off,vision=on,think=on")


def port_busy(port: int) -> bool:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(1)
    try:
        s.connect(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def wait_port_free(port: int, timeout: float) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if not port_busy(port):
            return True
        time.sleep(0.5)
    return False


def wait_ready(port: int, timeout: float) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        try:
            with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/v1/models", timeout=5) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False


def gufo_cmdlines() -> str:
    ps = ("Get-CimInstance Win32_Process -Filter \"name='gufo.exe'\" | "
          "ForEach-Object { $_.CommandLine }")
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                       capture_output=True, text=True)
    return r.stdout or ""


TASK_NAME = "gufo-lptune-restart"


def launch_via_task(wrapper_ps1: str) -> tuple:
    # Run the launcher through a one-shot scheduled task with an Interactive
    # principal, so it executes in the logged-in user's session (GPU access,
    # correct DLL/PATH environment) and is not killed when this shell exits.
    # This mirrors how the repo launches persistent processes (WINDOWS-DEV.md).
    ps = f"""
$ErrorActionPreference = 'Stop'
$act = New-ScheduledTaskAction -Execute 'powershell.exe' `
    -Argument '-NoProfile -ExecutionPolicy Bypass -File \"{wrapper_ps1}\"'
$prin = New-ScheduledTaskPrincipal -UserId \"$env:USERNAME\" -LogonType Interactive -RunLevel Limited
$set = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Seconds 0) -MultipleInstances IgnoreNew
Unregister-ScheduledTask -TaskName '{TASK_NAME}' -Confirm:$false -ErrorAction SilentlyContinue
Register-ScheduledTask -TaskName '{TASK_NAME}' -Action $act -Principal $prin -Settings $set | Out-Null
Start-ScheduledTask -TaskName '{TASK_NAME}'
Start-Sleep -Seconds 2
\"task_state=$((Get-ScheduledTask -TaskName '{TASK_NAME}').State)\"
"""
    enc = base64.b64encode(ps.encode("utf-16-le")).decode()
    r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
                        "-EncodedCommand", enc], capture_output=True, text=True)
    out = ((r.stdout or "") + (r.stderr or "")).strip()
    ok = r.returncode == 0 and "task_state=Running" in out
    return ok, out or f"task launch failed rc={r.returncode}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("strength", choices=["0", "1"])
    ap.add_argument("--port", type=int, default=8888)
    ap.add_argument("--timeout", type=float, default=60)
    args = ap.parse_args()

    subprocess.run(["taskkill", "/IM", "gufo.exe", "/T", "/F"],
                   capture_output=True)
    freed = wait_port_free(args.port, 20)
    if not freed:
        print(f"WARN: port {args.port} still busy 20s after kill", flush=True)

    gufo_args = ["serve", "--host", "127.0.0.1", "--port", str(args.port),
                 "--sessions", "1", "--max-request-bytes", "134217728",
                 "llm", "--model", MODEL, "--served-model-name", SERVED,
                 "--context", "524288", "--max-output-bytes", "8388608",
                 "--think", "on", "--temperature", "1", "--top-p", "0.95",
                 "--top-k", "20", "--min-p", "0", "--reasoning-effort", "xhigh",
                 "--max-pending-per-client", "4", "--mmproj", MMPROJ]
    if args.strength != "0":
        gufo_args += ["--lptune-model", LPTUNE,
                      "--lptune-strength", args.strength]
    log_dir = os.path.join(os.environ.get("TEMP", "."), "lptune-ab")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"restart-s{args.strength}.log")
    wrapper_ps1 = os.path.join(log_dir, f"restart-s{args.strength}.ps1")
    arr = "@(" + ",".join("'%s'" % a.replace("'", "''") for a in gufo_args) + ")"
    with open(wrapper_ps1, "w", encoding="utf-8") as f:
        f.write(
            "$ErrorActionPreference = 'Continue'\n"
            "Set-Location -LiteralPath '%s'\n"
            "$a = %s\n"
            "try { & '%s' @a *>> '%s' } catch { \"THROW: $_\" | Out-File -Append -Encoding utf8 '%s' }\n"
            "\"EXIT=$LASTEXITCODE time=$(Get-Date -Format o)\" | Out-File -Append -Encoding utf8 '%s'\n"
            % (ROOT, arr, EXE.replace("'", "''"),
               log_path.replace("'", "''"), log_path.replace("'", "''"),
               log_path.replace("'", "''")))
    ok, detail = launch_via_task(wrapper_ps1)
    print(f"launched strength={args.strength} ({detail}); "
          f"waiting for engine on :{args.port} (<= {args.timeout:.0f}s) ...",
          flush=True)
    ready = wait_ready(args.port, args.timeout)
    cl = gufo_cmdlines().lower()
    # strength 0 emits no lptune flags; strength>0 must carry them.
    lptune_ok = ("lptune" in cl) if args.strength != "0" else ("lptune" not in cl)
    print(f"engine_ready={ready} lptune_matches_strength={lptune_ok} "
          f"(strength={args.strength})", flush=True)
    if not ready:
        tail = ""
        try:
            with open(log_path, encoding="utf-8", errors="replace") as lf:
                tail = lf.read()[-800:]
        except OSError:
            pass
        print(f"--- engine did not come up; log tail ---\n{tail}", flush=True)
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
