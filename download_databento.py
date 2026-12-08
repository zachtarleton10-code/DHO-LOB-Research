"""DST-aware Databento GLBX.MDP3 cost estimator and downloader for DHO LOB research.

Defaults to --dry-run ($0.00) using metadata.get_cost / metadata.get_billable_size.
Requires explicit --download flag to pull data, and enforces --max-cost before downloading.

Examples (PowerShell):
    uv run --with databento --with tzdata python download_databento.py --symbols ES.c.0 ZN.c.0 NQ.c.0 --dates 2026-10-06 --schemas mbp-10 mbo
    uv run --with databento --with tzdata python download_databento.py --symbols ES.c.0 --dates 2026-10-06 --schemas mbp-10 --download --max-cost 5.0
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import databento as db

NY_TZ = ZoneInfo("America/New_York")
UTC_TZ = ZoneInfo("UTC")

# Major 2026 US market holidays & half-days to exclude from clean RTH samples
EXCLUDED_DATES_2026 = {
    dt.date(2026, 1, 1),   # New Year's Day
    dt.date(2026, 1, 19),  # MLK Day
    dt.date(2026, 2, 16),  # Presidents' Day
    dt.date(2026, 4, 3),   # Good Friday
    dt.date(2026, 5, 25),  # Memorial Day
    dt.date(2026, 6, 19),  # Juneteenth
    dt.date(2026, 7, 3),   # Independence Day observed
    dt.date(2026, 9, 7),   # Labor Day
    dt.date(2026, 11, 26), # Thanksgiving
    dt.date(2026, 11, 27), # Day after Thanksgiving (early close)
    dt.date(2026, 12, 24), # Christmas Eve (early close)
    dt.date(2026, 12, 25), # Christmas Day
}


def rth_window_utc(
    trade_date: dt.date,
    rth_start: str = "09:30",
    rth_end: str = "16:00",
    from_utc_midnight: bool = False,
) -> tuple[str, str]:
    """Return (start_iso, end_iso) in UTC for a trading date, respecting EDT/EST."""
    eh, em = map(int, rth_end.split(":"))
    end_ny = dt.datetime(trade_date.year, trade_date.month, trade_date.day, eh, em, tzinfo=NY_TZ)
    end_utc = end_ny.astimezone(UTC_TZ)

    if from_utc_midnight:
        start_utc = dt.datetime(trade_date.year, trade_date.month, trade_date.day, 0, 0, tzinfo=UTC_TZ)
    else:
        sh, sm = map(int, rth_start.split(":"))
        start_ny = dt.datetime(trade_date.year, trade_date.month, trade_date.day, sh, sm, tzinfo=NY_TZ)
        start_utc = start_ny.astimezone(UTC_TZ)

    return start_utc.strftime("%Y-%m-%dT%H:%M:%SZ"), end_utc.strftime("%Y-%m-%dT%H:%M:%SZ")


def expand_dates(
    dates: list[str] | None,
    start_date: str | None,
    end_date: str | None,
) -> list[dt.date]:
    if dates:
        return [dt.date.fromisoformat(d) for d in dates]
    if start_date and end_date:
        cur = dt.date.fromisoformat(start_date)
        end = dt.date.fromisoformat(end_date)
        out: list[dt.date] = []
        while cur <= end:
            if cur.weekday() < 5 and cur not in EXCLUDED_DATES_2026:
                out.append(cur)
            cur += dt.timedelta(days=1)
        return out
    raise ValueError("Specify either --dates or both --start-date and --end-date.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cost-check and download Databento GLBX.MDP3 sessions.")
    parser.add_argument("--dataset", default="GLBX.MDP3")
    parser.add_argument("--symbols", nargs="+", default=["ES.c.0"])
    parser.add_argument("--schemas", nargs="+", default=["mbp-10"])
    parser.add_argument("--dates", nargs="+", help="Explicit YYYY-MM-DD dates.")
    parser.add_argument("--start-date", help="Inclusive start date YYYY-MM-DD (weekdays, ex-holidays).")
    parser.add_argument("--end-date", help="Inclusive end date YYYY-MM-DD (weekdays, ex-holidays).")
    parser.add_argument("--rth-start", default="09:30", help="ET session start HH:MM (default 09:30).")
    parser.add_argument("--rth-end", default="16:00", help="ET session end HH:MM (default 16:00).")
    parser.add_argument(
        "--mbo-utc-midnight",
        action="store_true",
        help="Start MBO requests at 00:00:00Z to include Databento's synthetic full-book snapshot.",
    )
    parser.add_argument("--out-dir", default="data/raw", help="Output root directory.")
    parser.add_argument("--max-cost", type=float, default=120.0, help="Hard USD cap before downloading.")
    parser.add_argument("--download", action="store_true", help="Actually download data (default is dry-run).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    api_key = os.environ.get("DATABENTO_API_KEY")
    if not api_key:
        print("ERROR: DATABENTO_API_KEY environment variable is not set.", file=sys.stderr)
        sys.exit(1)

    trade_dates = expand_dates(args.dates, args.start_date, args.end_date)
    client = db.Historical(api_key)
    out_root = Path(args.out_dir)

    jobs: list[dict] = []
    print(f"Dataset : {args.dataset}")
    print(f"Dates   : {len(trade_dates)} sessions ({trade_dates[0]} .. {trade_dates[-1]})")
    print(f"Mode    : {'DOWNLOAD' if args.download else 'DRY-RUN ($0.00)'}\n")
    print(f"{'Date':<12} {'Symbol':<8} {'Schema':<8} {'UTC Window':<27} {'Size(MB)':>9} {'Cost($)':>9} {'Status'}")
    print("-" * 90)

    total_cost = 0.0
    total_mb = 0.0
    pending_cost = 0.0

    for d in trade_dates:
        for sym in args.symbols:
            for schema in args.schemas:
                use_midnight = args.mbo_utc_midnight and schema == "mbo"
                start_iso, end_iso = rth_window_utc(
                    d,
                    rth_start=args.rth_start,
                    rth_end=args.rth_end,
                    from_utc_midnight=use_midnight,
                )
                out_path = out_root / sym.replace(".", "_") / schema / f"{d.isoformat()}.dbn.zst"
                exists = out_path.exists() and out_path.stat().st_size > 0

                cost = client.metadata.get_cost(
                    dataset=args.dataset,
                    symbols=[sym],
                    stype_in="continuous",
                    schema=schema,
                    start=start_iso,
                    end=end_iso,
                )
                size_mb = (
                    client.metadata.get_billable_size(
                        dataset=args.dataset,
                        symbols=[sym],
                        stype_in="continuous",
                        schema=schema,
                        start=start_iso,
                        end=end_iso,
                    )
                    / (1024 * 1024)
                )
                total_cost += cost
                total_mb += size_mb
                if not exists:
                    pending_cost += cost
                    jobs.append(
                        {
                            "date": d.isoformat(),
                            "symbol": sym,
                            "schema": schema,
                            "start": start_iso,
                            "end": end_iso,
                            "cost": cost,
                            "size_mb": size_mb,
                            "out_path": out_path,
                        }
                    )
                status = "CACHED" if exists else "PENDING"
                win_str = f"{start_iso[11:16]}->{end_iso[11:16]}Z"
                print(
                    f"{d.isoformat():<12} {sym:<8} {schema:<8} {win_str:<27} {size_mb:>9.1f} {cost:>9.2f} {status}"
                )

    print("-" * 90)
    print(f"Total across {len(trade_dates)} dates x {len(args.symbols)} symbols x {len(args.schemas)} schemas:")
    print(f"  Billable size : {total_mb:,.1f} MB ({total_mb / 1024:.2f} GiB)")
    print(f"  Total cost    : USD {total_cost:,.2f} (pending download: USD {pending_cost:,.2f})")

    if not args.download:
        print("\nDry-run complete ($0.00 spent). Re-run with --download to fetch pending files.")
        return

    if pending_cost > args.max_cost:
        print(
            f"\nABORTED: Pending cost USD {pending_cost:.2f} exceeds --max-cost USD {args.max_cost:.2f}.",
            file=sys.stderr,
        )
        sys.exit(2)

    print(f"\nDownloading {len(jobs)} pending file(s) (est. USD {pending_cost:.2f})...")
    for j in jobs:
        j["out_path"].parent.mkdir(parents=True, exist_ok=True)
        print(f"  -> Fetching {j['symbol']} {j['schema']} {j['date']} ({j['start']} .. {j['end']}) ...")
        client.timeseries.get_range(
            dataset=args.dataset,
            symbols=[j["symbol"]],
            stype_in="continuous",
            schema=j["schema"],
            start=j["start"],
            end=j["end"],
            path=str(j["out_path"]),
        )
        disk_mb = j["out_path"].stat().st_size / (1024 * 1024)
        print(f"     Saved {j['out_path']} ({disk_mb:.1f} MB compressed on disk)")


if __name__ == "__main__":
    main()
