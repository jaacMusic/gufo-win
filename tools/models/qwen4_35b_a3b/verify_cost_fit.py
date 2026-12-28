"""Fit the speculative round-cost curve from verify_cost_probe.py receipts.

NeuralSplice's MoE note (docs/moe-verify-cost-model.md upstream) fits
round_ms / plain_step_ms = a + b * rows on consumer cards and reports a
weight-traffic-bound ceiling near 2.2x. Item 2 of docs/NEURALSPLICE-REVIEW.md
asks for the same fit on our own gfx1151 receipts: on unified memory a
batched verify row should cost far less than their 0.46 (weights stream once
per pass, amortized over rows). If our b is small, draft-width and drafter
work pay off; if b matches theirs, it does not.

Per receipt cell (arm, draft width K, prompt): steps S = C - A, measured
rows per cycle R = D/S + 1 (anchor + drafts), step cost from
(total_ms - ttft_ms)/(S - 1); AR cells give plain_step_ms. Least squares
over the per-width means. Pure python; runs anywhere.

Usage:
  python verify_cost_fit.py receipts.json
  python verify_cost_fit.py --self-test
"""
import argparse
import json
import random
import sys

WIDTHS = [1, 2, 4, 7]


def cell_metrics(cell: dict):
    """(steps, step_ms, rows, emitted, acc) for one receipt cell."""
    c, d, a = cell["C"], cell["D"], cell["A"]
    s = c - a
    if s < 2:
        raise ValueError(f"cell has {s} steps; need >= 2: {cell}")
    step_ms = (cell["total_ms"] - cell["ttft_ms"]) / (s - 1)
    rows = (d / s + 1.0) if d else 1.0
    return s, step_ms, rows, c / s, (a / d if d else 0.0)


def arm_means(cells: list) -> dict:
    out = {"step_ms": [], "rows": [], "emitted": [], "acc": []}
    for cell in cells:
        _, step_ms, rows, emitted, acc = cell_metrics(cell)
        out["step_ms"].append(step_ms)
        out["rows"].append(rows)
        out["emitted"].append(emitted)
        out["acc"].append(acc)
    n = len(out["step_ms"])
    return {k: sum(v) / n for k, v in out.items()} | {"n": n}


def fit_line(points: list):
    """Least squares y = a + b*x over (x, y) points; None if underdetermined."""
    n = len(points)
    if n < 2:
        return None
    sx = sum(x for x, _ in points)
    sy = sum(y for _, y in points)
    sxx = sum(x * x for x, _ in points)
    sxy = sum(x * y for x, y in points)
    den = n * sxx - sx * sx
    if den == 0:
        return None
    b = (n * sxy - sx * sy) / den
    a = (sy - b * sx) / n
    return a, b


def fit_receipts(receipt: dict) -> dict:
    by_arm = {}
    for cell in receipt["cells"]:
        by_arm.setdefault(cell["arm"], []).append(cell)
    if "ar" not in by_arm:
        raise ValueError("receipts have no AR arm; plain_step_ms is unknown")
    plain = arm_means(by_arm["ar"])["step_ms"]
    widths = []
    for arm in sorted(by_arm):
        if arm == "ar":
            continue
        m = arm_means(by_arm[arm])
        ratio = m["step_ms"] / plain
        widths.append({
            "arm": arm, "rows": m["rows"], "ratio": ratio,
            "emitted": m["emitted"], "acc": m["acc"],
            "speedup": m["emitted"] / ratio,
        })
    line = fit_line([(w["rows"], w["ratio"]) for w in widths])
    for w in widths:
        w["predicted"] = (line[0] + line[1] * w["rows"]) if line else None
        w["residual"] = (abs(w["ratio"] - w["predicted"])
                         if line else None)
    return {"plain_step_ms": plain, "widths": widths, "line": line}


def report(result: dict) -> None:
    plain = result["plain_step_ms"]
    print(f"plain_step_ms (AR) = {plain:.3f}")
    line = result["line"]
    if line:
        print(f"fit: round_ms/plain_step_ms = {line[0]:.3f} + "
              f"{line[1]:.3f} * rows")
        max_res = max(w["residual"] for w in result["widths"])
        print(f"max residual = {max_res:.3f}")
    print(f"{'arm':>10} {'rows':>6} {'ratio':>7} {'pred':>7} {'resid':>6} "
          f"{'emit/step':>9} {'acc%':>6} {'speedup':>8}")
    for w in result["widths"]:
        pred = f"{w['predicted']:.3f}" if w["predicted"] is not None else "-"
        res = f"{w['residual']:.3f}" if w["residual"] is not None else "-"
        print(f"{w['arm']:>10} {w['rows']:>6.2f} {w['ratio']:>7.3f} "
              f"{pred:>7} {res:>6} {w['emitted']:>9.3f} "
              f"{100 * w['acc']:>6.1f} {w['speedup']:>8.3f}")
    if not line:
        return
    b = line[1]
    if b < 0.2:
        verdict = ("rows are cheap on this box (b < 0.2): wider drafting "
                   "and drafter work should pay")
    elif b < 0.4:
        verdict = ("rows cost moderately (0.2 <= b < 0.4): judge each "
                   "draft item against its measured acceptance")
    else:
        verdict = ("round cost is weight-traffic bound (b >= 0.4, "
                   "NeuralSplice-like): drafter-quality work is the wrong "
                   "lever")
    print(f"verdict: {verdict}")


def self_test() -> int:
    rng = random.Random(11)
    a_true, b_true, plain = 0.5, 0.3, 16.0
    cells = []
    for k in WIDTHS:
        ratio = a_true + b_true * (k + 1)
        s = 128
        d = k * s
        a = round(0.72 * d)
        c = s + a
        ttft = 50.0
        total = ttft + (s - 1) * plain * ratio * (1 + rng.uniform(-0.01, 0.01))
        cells.append({"arm": f"mtp-k{k}", "prompt": 0, "C": c, "D": d,
                      "A": a, "total_ms": total, "ttft_ms": ttft})
    cells.append({"arm": "ar", "prompt": 0, "C": 512, "D": 0, "A": 0,
                  "total_ms": 50.0 + 511 * plain, "ttft_ms": 50.0})
    result = fit_receipts({"cells": cells})
    a_hat, b_hat = result["line"]
    assert abs(a_hat - a_true) <= 0.03, f"a not recovered: {a_hat}"
    assert abs(b_hat - b_true) <= 0.03, f"b not recovered: {b_hat}"
    # Degenerate input must not crash: one width only -> no line.
    one = [c for c in cells if c["arm"] == "mtp-k4"] + \
          [c for c in cells if c["arm"] == "ar"]
    assert fit_receipts({"cells": one})["line"] is None
    # Too-few-steps cell must raise, not divide by zero.
    try:
        cell_metrics({"C": 3, "D": 0, "A": 2, "total_ms": 10, "ttft_ms": 5})
        raise AssertionError("expected ValueError for s < 2")
    except ValueError:
        pass
    print(f"self-test PASS (a {a_hat:.3f}~{a_true}, b {b_hat:.3f}~{b_true}, "
          "degenerate + guard cases ok)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("receipts", nargs="?", help="receipts.json from the probe")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if not args.receipts:
        ap.error("receipts.json path required (or --self-test)")
    with open(args.receipts) as f:
        receipt = json.load(f)
    report(fit_receipts(receipt))
    return 0


if __name__ == "__main__":
    sys.exit(main())