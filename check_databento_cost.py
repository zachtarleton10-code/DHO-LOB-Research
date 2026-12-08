"""Check Databento CME Globex (GLBX.MDP3) historical data costs before downloading.

Reads your API key from the DATABENTO_API_KEY environment variable (never hardcode keys).
Only calls `metadata.get_cost` and `metadata.get_billable_size` -- incurs $0.00.

Usage (PowerShell):
    $env:DATABENTO_API_KEY = "db-..."
    uv run --with databento python check_databento_cost.py
    uv run --with databento python check_databento_cost.py --start 2026-10-01T13:30:00Z --end 2026-10-01T20:00:00Z
"""

from __future__ import annotations

import argparse
import os
import sys

import databento as db

DEFAULT_SYMBOLS = ["ES.c.0", "MES.c.0", "NQ.c.0", "ZN.c.0"]
DEFAULT_SCHEMAS = ["mbp-10"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Estimate Databento GLBX.MDP3 cost and size (no data downloaded)."
    )
    parser.add_argument(
        "--dataset",
        default="GLBX.MDP3",
        help="Databento dataset ID (default: GLBX.MDP3 for CME Globex).",
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=DEFAULT_SYMBOLS,
        help="Continuous symbols to check (default: ES.c.0 MES.c.0 NQ.c.0 ZN.c.0).",
    )
    parser.add_argument(
        "--schemas",
        nargs="+",
        default=DEFAULT_SCHEMAS,
        help="Schemas to check, e.g. mbp-10 mbo trades (default: mbp-10).",
    )
    parser.add_argument(
        "--start",
        default="2026-10-01T13:30:00Z",
        help="UTC start timestamp (default: 1 RTH session start 2026-10-01T13:30:00Z).",
    )
    parser.add_argument(
        "--end",
        default="2026-10-01T20:00:00Z",
        help="UTC end timestamp (default: 1 RTH session end 2026-10-01T20:00:00Z).",
    )
    parser.add_argument(
        "--credit",
        type=float,
        default=125.0,
        help="Available credit in USD for estimating how many sessions fit (default: 125.0).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    api_key = os.environ.get("DATABENTO_API_KEY")
    if not api_key:
        print(
            "ERROR: DATABENTO_API_KEY environment variable is not set.\n"
            'In PowerShell, run:  $env:DATABENTO_API_KEY = "db-your-key-here"',
            file=sys.stderr,
        )
        sys.exit(1)

    client = db.Historical(api_key)

    print(f"Dataset : {args.dataset}")
    print(f"Window  : {args.start} -> {args.end}")
    print(f"Budget  : ${args.credit:.2f}\n")
    print(f"{'Symbol':<10} {'Schema':<10} {'Size (MB)':>10} {'Cost (USD)':>12} {'Sessions / $125':>17}")
    print("-" * 65)

    for symbol in args.symbols:
        for schema in args.schemas:
            try:
                cost = client.metadata.get_cost(
                    dataset=args.dataset,
                    symbols=[symbol],
                    stype_in="continuous",
                    schema=schema,
                    start=args.start,
                    end=args.end,
                )
                size_bytes = client.metadata.get_billable_size(
                    dataset=args.dataset,
                    symbols=[symbol],
                    stype_in="continuous",
                    schema=schema,
                    start=args.start,
                    end=args.end,
                )
                size_mb = size_bytes / (1024 * 1024)
                sessions = f"{args.credit / cost:.1f}" if cost > 0 else "inf"
                print(f"{symbol:<10} {schema:<10} {size_mb:>10.1f} ${cost:>11.2f} {sessions:>17}")
            except Exception as exc:  # noqa: BLE001
                print(f"{symbol:<10} {schema:<10} ERROR: {exc}")


if __name__ == "__main__":
    main()
