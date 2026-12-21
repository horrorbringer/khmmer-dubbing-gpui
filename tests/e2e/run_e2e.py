"""CLI runner for the opaque-box E2E test suite (`tests/e2e/`)."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from tests.e2e.helpers import DEFAULT_EP01_PATH, TestResult
from tests.e2e.tier1_features import run_tier1
from tests.e2e.tier2_boundaries import run_tier2
from tests.e2e.tier3_combinations import run_tier3
from tests.e2e.tier4_workloads import run_tier4


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tests.e2e.run_e2e",
        description="Run the opaque-box E2E test suite (Tiers 1-4) for khmer-dubbing.",
    )
    parser.add_argument(
        "--tier",
        default="all",
        choices=["1", "2", "3", "4", "all"],
        help="Tier to execute (1, 2, 3, 4, or all). Default: all.",
    )
    parser.add_argument(
        "--feature",
        default=None,
        choices=["F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8"],
        help="Optional feature filter (F1..F8).",
    )
    parser.add_argument(
        "--ep01",
        action="store_true",
        help="Enable Tier 4 Scenario 5 (full EP01.mp4 studio dubbing run).",
    )
    parser.add_argument(
        "--profile-ep01",
        action="store_true",
        help="Enable Scenario 5 with cold-cache stage timing + 60s optional-features benchmark.",
    )
    parser.add_argument(
        "--ep01-path",
        type=Path,
        default=DEFAULT_EP01_PATH,
        help=f"Path to EP01.mp4. Default: {DEFAULT_EP01_PATH}",
    )
    parser.add_argument(
        "--json-report",
        type=Path,
        default=None,
        help="Optional path to write structured JSON report.",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Base temporary working directory for E2E runs.",
    )
    parser.add_argument(
        "--keep-artifacts",
        action="store_true",
        help="Preserve per-test temporary artifacts for inspection.",
    )
    parser.add_argument(
        "--strict-network",
        action="store_true",
        help="Fail instead of skipping if external network/model downloads are unavailable.",
    )
    return parser


def _print_report(results: list[TestResult], total_sec: float) -> None:
    print("\n=== Khmer Dubbing Opaque-Box E2E Results ===", flush=True)
    header = f"{'Test':<12} {'Tier':<4} {'Feature':<18} {'Status':<6} {'Time(s)':>8}  Details"
    print(header)
    print("-" * len(header) + "-" * 24)
    for r in results:
        detail_str = r.details.replace("\n", " ")[:110]
        print(f"{r.name:<12} T{r.tier:<3} {r.feature:<18} {r.status:<6} {r.duration_sec:>8.2f}  {detail_str}")
        if r.metrics and any(k.endswith("_sec") for k in r.metrics):
            timing_bits = [
                f"{k}={v}"
                for k, v in r.metrics.items()
                if k.endswith("_sec") or k.startswith("bench_60s_")
            ]
            if timing_bits:
                print(f"{'':<12} {'':<4} {'':<18} {'':<6} {'':>8}  timings: {', '.join(timing_bits)}")

    passed = sum(1 for r in results if r.status == "PASS")
    failed = sum(1 for r in results if r.status == "FAIL")
    skipped = sum(1 for r in results if r.status == "SKIP")
    print("-" * 80)
    print(
        f"Summary: total={len(results)} | PASS={passed} | FAIL={failed} | SKIP={skipped} | wall={total_sec:.2f}s",
        flush=True,
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    created_work_dir = args.work_dir is None
    if args.work_dir is not None:
        base_work_dir = args.work_dir.resolve()
        base_work_dir.mkdir(parents=True, exist_ok=True)
    else:
        base_work_dir = Path(tempfile.mkdtemp(prefix="khmer_dub_e2e_"))

    t_start = time.monotonic()
    all_results: list[TestResult] = []
    tiers_to_run = [1, 2, 3, 4] if args.tier == "all" else [int(args.tier)]

    try:
        for tier in tiers_to_run:
            print(f"\n[E2E] Running Tier {tier}...", flush=True)
            if tier == 1:
                tier_res = run_tier1(
                    base_work_dir,
                    feature_filter=args.feature,
                    keep_artifacts=args.keep_artifacts,
                    strict_network=args.strict_network,
                )
            elif tier == 2:
                tier_res = run_tier2(
                    base_work_dir,
                    feature_filter=args.feature,
                    keep_artifacts=args.keep_artifacts,
                )
            elif tier == 3:
                tier_res = run_tier3(
                    base_work_dir,
                    feature_filter=args.feature,
                    keep_artifacts=args.keep_artifacts,
                    strict_network=args.strict_network,
                )
            else:
                tier_res = run_tier4(
                    base_work_dir,
                    feature_filter=args.feature,
                    keep_artifacts=args.keep_artifacts,
                    strict_network=args.strict_network,
                    ep01=args.ep01,
                    profile_ep01=args.profile_ep01,
                    ep01_path=args.ep01_path,
                )
            all_results.extend(tier_res)

        total_sec = round(time.monotonic() - t_start, 3)
        _print_report(all_results, total_sec)

        passed = sum(1 for r in all_results if r.status == "PASS")
        failed = sum(1 for r in all_results if r.status == "FAIL")
        skipped = sum(1 for r in all_results if r.status == "SKIP")

        if args.json_report is not None:
            report_payload: dict[str, Any] = {
                "summary": {
                    "total": len(all_results),
                    "pass": passed,
                    "fail": failed,
                    "skip": skipped,
                    "wall_sec": total_sec,
                    "tier": args.tier,
                    "feature": args.feature,
                    "ep01": bool(args.ep01 or args.profile_ep01),
                    "profile_ep01": bool(args.profile_ep01),
                },
                "results": [asdict(r) for r in all_results],
            }
            args.json_report.parent.mkdir(parents=True, exist_ok=True)
            args.json_report.write_text(
                json.dumps(report_payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(f"Wrote JSON report to {args.json_report}", flush=True)

        return 0 if failed == 0 else 1
    finally:
        if created_work_dir and not args.keep_artifacts:
            shutil.rmtree(base_work_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
