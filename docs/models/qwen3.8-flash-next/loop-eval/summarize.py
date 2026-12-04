#!/usr/bin/env python3
"""Summarize a stock-vs-loop gufo eval pair."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any


def load(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def duration(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.1f} s"
    return f"{seconds / 60:.1f} min"


def case_ms(case: dict[str, Any]) -> float | None:
    value = case.get("execution", {}).get("transport_ms")
    return float(value) if isinstance(value, (int, float)) else None


def case_tokens(case: dict[str, Any]) -> int:
    value = case.get("usage", {}).get("completion_tokens")
    return int(value) if isinstance(value, (int, float)) else 0


def reasoning_tokens(case: dict[str, Any]) -> int:
    details = case.get("usage", {}).get("completion_tokens_details")
    value = details.get("reasoning_tokens") if isinstance(details, dict) else None
    return int(value) if isinstance(value, (int, float)) else 0


def stats(report: dict[str, Any]) -> dict[str, Any]:
    cases = report.get("cases", [])
    passed = sum(case.get("grade", {}).get("verdict") == "passed" for case in cases)
    failed = sum(case.get("grade", {}).get("verdict") == "failed" for case in cases)
    errors = len(cases) - passed - failed
    times = [value for case in cases if (value := case_ms(case)) is not None]
    tokens = sum(case_tokens(case) for case in cases)
    reasoning = sum(reasoning_tokens(case) for case in cases)
    total_seconds = sum(times) / 1000.0
    return {
        "cases": cases,
        "total": len(cases),
        "passed": passed,
        "failed": failed,
        "errors": errors,
        "total_seconds": total_seconds,
        "median_seconds": statistics.median(times) / 1000.0 if times else 0.0,
        "tokens": tokens,
        "reasoning_tokens": reasoning,
        "tokens_per_second": tokens / total_seconds if total_seconds else 0.0,
    }


def by_source(cases: list[dict[str, Any]]) -> dict[str, tuple[int, int]]:
    result: dict[str, list[int]] = {}
    for case in cases:
        source = str(case.get("source", "?"))
        counts = result.setdefault(source, [0, 0])
        counts[1] += 1
        if case.get("grade", {}).get("verdict") == "passed":
            counts[0] += 1
    return {source: (counts[0], counts[1]) for source, counts in result.items()}


def meta_for(path: Path) -> dict[str, Any]:
    meta_path = path.with_name(path.stem + ".meta.json")
    if not meta_path.exists():
        return {}
    try:
        return load(meta_path)
    except (OSError, json.JSONDecodeError):
        return {}


def arm_label(path: Path, default: str) -> str:
    passes = meta_for(path).get("loop_passes")
    if path.stem.startswith("stock") or passes == 1:
        return "stock (T=1)"
    if isinstance(passes, int):
        return f"loop (T={passes})"
    return default


def render(stock_path: Path, loop_path: Path) -> str:
    stock_report = load(stock_path)
    loop_report = load(loop_path)
    stock = stats(stock_report)
    loop = stats(loop_report)
    stock_label = arm_label(stock_path, "stock (T=1)")
    loop_label = arm_label(loop_path, "loop")

    lines = [
        "# Loop A/B summary",
        "",
        f"- stock: `{stock_path}`",
        f"- loop: `{loop_path}`",
        f"- model: `{stock_report.get('run', {}).get('model', {}).get('id', '?')}`",
        f"- cases: {stock['total']}",
        "",
        "| Arm | Passed / total | Pass rate | Total wall time | Median case | Completion tokens | Reasoning tokens | Tokens/s |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, result in ((stock_label, stock), (loop_label, loop)):
        rate = 100.0 * result["passed"] / result["total"] if result["total"] else 0.0
        lines.append(
            f"| {name} | {result['passed']} / {result['total']} | {rate:.1f}% | "
            f"{duration(result['total_seconds'])} | {duration(result['median_seconds'])} | "
            f"{result['tokens']} | {result['reasoning_tokens']} | "
            f"{result['tokens_per_second']:.1f} |"
        )

    lines += ["", "## By source", "", "| Source | Stock | Loop |", "| --- | ---: | ---: |"]
    stock_sources = by_source(stock["cases"])
    loop_sources = by_source(loop["cases"])
    for source in sorted(set(stock_sources) | set(loop_sources)):
        stock_pass, stock_total = stock_sources.get(source, (0, 0))
        loop_pass, loop_total = loop_sources.get(source, (0, 0))
        lines.append(
            f"| {source} | {stock_pass}/{stock_total} | {loop_pass}/{loop_total} |"
        )

    stock_cases = {case.get("ds4_index"): case for case in stock["cases"]}
    loop_cases = {case.get("ds4_index"): case for case in loop["cases"]}
    common = sorted(set(stock_cases) & set(loop_cases))
    same_text = 0
    both_pass = 0
    both_fail = 0
    stock_only: list[dict[str, Any]] = []
    loop_only: list[dict[str, Any]] = []
    for index in common:
        left = stock_cases[index]
        right = loop_cases[index]
        left_text = left.get("response", {}).get("content")
        right_text = right.get("response", {}).get("content")
        same_text += left_text == right_text
        left_pass = left.get("grade", {}).get("verdict") == "passed"
        right_pass = right.get("grade", {}).get("verdict") == "passed"
        if left_pass and right_pass:
            both_pass += 1
        elif not left_pass and not right_pass:
            both_fail += 1
        elif left_pass:
            stock_only.append(left)
        else:
            loop_only.append(right)

    lines += [
        "",
        "## Agreement",
        "",
        f"- identical final text: {same_text}/{len(common)}",
        f"- both pass: {both_pass}",
        f"- both fail: {both_fail}",
        f"- stock passes, loop fails: {len(stock_only)}",
        f"- loop passes, stock fails: {len(loop_only)}",
    ]
    for label, cases in (("stock-only", stock_only), ("loop-only", loop_only)):
        for case in cases[:10]:
            lines.append(
                f"- {label}: case {case.get('ds4_index')} "
                f"({case.get('source')}, expected {case.get('expected_answer')}, "
                f"got {case.get('grade', {}).get('extracted_answer')})"
            )

    for name, path in ((stock_label, stock_path), (loop_label, loop_path)):
        meta = meta_for(path)
        if not meta:
            continue
        lines += [
            "",
            f"## {name} run",
            "",
            f"- adapter SHA-256: `{meta.get('loop_adapter_sha256') or 'none'}`",
            f"- gufo commit: `{meta.get('gufo_commit') or '?'}`",
            f"- MTP: {meta.get('mtp')}",
            f"- peak process working set (mapped weights excluded): "
            f"{int(meta.get('peak_working_set_bytes') or 0) / 2**30:.2f} GiB",
            f"- resident after warm-up (mapped weights excluded): "
            f"{int(meta.get('resident_bytes_after_warmup') or 0) / 2**30:.2f} GiB",
        ]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stock",
        nargs="?",
        type=Path,
        default=Path(__file__).with_name("results") / "stock-131k.json",
    )
    parser.add_argument(
        "loop",
        nargs="?",
        type=Path,
        default=Path(__file__).with_name("results") / "loop2-131k.json",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    text = render(args.stock, args.loop)
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
