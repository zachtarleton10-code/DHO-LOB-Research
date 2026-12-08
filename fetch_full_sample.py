"""Exact cost estimator & budget-capped downloader for the full DHO-LOB multi-asset sample.

Sample design (single-contract December futures ESZ6/ZNZ6/NQZ6, zero contract rolls):
  - ES.c.0 (mbp-10, 09:30-16:00 ET): 2026-10-01 .. 2026-11-20 (37 RTH sessions; 2026-10-20 cached)
  - ZN.c.0 (mbp-10, 09:30-16:00 ET): 2026-10-01 .. 2026-11-20 ex bond holidays Oct 12 & Nov 11 (35 sessions)
  - NQ.c.0 (mbp-10, 09:30-16:00 ET): 2026-11-02 .. 2026-11-20 (up to 15 sessions, auto-trimmed if needed
    so pending download cost stays strictly <= --max-pending-cost, default $120.00).

Usage:
  uv run --with databento --with tzdata python fetch_full_sample.py                  # dry-run ($0.00)
  uv run --with databento --with tzdata python fetch_full_sample.py --download       # download capped set
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from zoneinfo import ZoneInfo

import databento as db

NY_TZ = ZoneInfo("America/New_York")
UTC_TZ = ZoneInfo("UTC")

BOND_HOLIDAYS_2026 = {
    dt.date(2026, 10, 12),  # Columbus Day (SIFMA bond close)
    dt.date(2026, 11, 11),  # Veterans Day (SIFMA bond close)
}


def weekdays(start: dt.date, end: dt.date, exclude: set[dt.date] | None = None) -> list[dt.date]:
    excl = exclude or set()
    out: list[dt.date] = []
    cur = start
    while cur <= end:
        if cur.weekday() < 5 and cur not in excl:
            out.append(cur)
        cur += dt.timedelta(days=1)
    return out


def rth_utc(d: dt.date) -> tuple[str, str]:
    s = dt.datetime(d.year, d.month, d.day, 9, 30, tzinfo=NY_TZ).astimezone(UTC_TZ)
    e = dt.datetime(d.year, d.month, d.day, 16, 0, tzinfo=NY_TZ).astimezone(UTC_TZ)
    return s.strftime("%Y-%m-%dT%H:%M:%SZ"), e.strftime("%Y-%m-%dT%H:%M:%SZ")


def build_candidate_jobs(out_root: Path) -> list[dict]:
    specs = [
        ("ES.c.0", "primary", weekdays(dt.date(2026, 10, 1), dt.date(2026, 11, 20))),
        ("ZN.c.0", "control", weekdays(dt.date(2026, 10, 1), dt.date(2026, 11, 20), BOND_HOLIDAYS_2026)),
        ("NQ.c.0", "contrast", weekdays(dt.date(2026, 11, 2), dt.date(2026, 11, 20))),
    ]
    jobs: list[dict] = []
    for sym, role, dates in specs:
        for d in dates:
            start_iso, end_iso = rth_utc(d)
            out_path = out_root / sym.replace(".", "_") / "mbp-10" / f"{d.isoformat()}.dbn.zst"
            jobs.append(
                {
                    "symbol": sym,
                    "role": role,
                    "schema": "mbp-10",
                    "date": d.isoformat(),
                    "start": start_iso,
                    "end": end_iso,
                    "out_path": out_path,
                    "cached": out_path.exists() and out_path.stat().st_size > 0,
                }
            )
    return jobs


def quote_job(api_key: str, dataset: str, job: dict) -> dict:
    client = db.Historical(api_key)
    cost = float(
        client.metadata.get_cost(
            dataset=dataset,
            symbols=[job["symbol"]],
            stype_in="continuous",
            schema=job["schema"],
            start=job["start"],
            end=job["end"],
        )
    )
    size_mb = (
        float(
            client.metadata.get_billable_size(
                dataset=dataset,
                symbols=[job["symbol"]],
                stype_in="continuous",
                schema=job["schema"],
                start=job["start"],
                end=job["end"],
            )
        )
        / (1024 * 1024)
    )
    return {**job, "cost": cost, "size_mb": size_mb}


def select_within_budget(quoted: list[dict], max_pending: float) -> tuple[list[dict], list[dict]]:
    """Keep all ES and ZN; trim NQ (from earliest dates first) if needed to stay <= max_pending.
    If ES + ZN alone ever exceeded max_pending, trim earliest ZN then ES."""
    selected = list(quoted)
    dropped: list[dict] = []

    def pending_total(items: list[dict]) -> float:
        return sum(x["cost"] for x in items if not x["cached"])

    # Trim order: NQ earliest first -> ZN earliest first -> ES earliest first
    for sym in ["NQ.c.0", "ZN.c.0", "ES.c.0"]:
        while pending_total(selected) > max_pending:
            candidates = [x for x in selected if x["symbol"] == sym and not x["cached"]]
            if not candidates:
                break
            candidates.sort(key=lambda x: x["date"])
            victim = candidates[0]
            selected.remove(victim)
            dropped.append(victim)

    return selected, dropped


def download_one(api_key: str, dataset: str, job: dict) -> tuple[dict, float]:
    client = db.Historical(api_key)
    out_path: Path = job["out_path"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".zst.part")
    if tmp_path.exists():
        tmp_path.unlink()
    client.timeseries.get_range(
        dataset=dataset,
        symbols=[job["symbol"]],
        stype_in="continuous",
        schema=job["schema"],
        start=job["start"],
        end=job["end"],
        path=str(tmp_path),
    )
    tmp_path.replace(out_path)
    disk_mb = out_path.stat().st_size / (1024 * 1024)
    return job, disk_mb


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="GLBX.MDP3")
    parser.add_argument("--out-dir", default="data/raw")
    parser.add_argument("--manifest", default="data/sample_manifest.csv")
    parser.add_argument(
        "--max-pending-cost",
        type=float,
        default=120.0,
        help="Strict cap on NEW pending downloads in USD (leaving safety buffer under $125 credit).",
    )
    parser.add_argument("--workers", type=int, default=4, help="Parallel workers for quoting/downloading.")
    parser.add_argument("--download", action="store_true", help="Execute downloads after budget check.")
    args = parser.parse_args()

    api_key = os.environ.get("DATABENTO_API_KEY")
    if not api_key:
        print("ERROR: DATABENTO_API_KEY is not set.", file=sys.stderr)
        sys.exit(1)

    jobs = build_candidate_jobs(Path(args.out_dir))
    print(f"Quoting {len(jobs)} candidate RTH mbp-10 sessions ($0.00)...")

    quoted: list[dict] = []
    with ThreadPoolExecutor(max_workers=min(8, max(2, args.workers * 2))) as ex:
        futs = [ex.submit(quote_job, api_key, args.dataset, j) for j in jobs]
        for fut in as_completed(futs):
            quoted.append(fut.result())

    quoted.sort(key=lambda x: (["ES.c.0", "ZN.c.0", "NQ.c.0"].index(x["symbol"]), x["date"]))

    # Print summary before trimming
    print("\n=== Full Candidate Cost Breakdown ===")
    for sym in ["ES.c.0", "ZN.c.0", "NQ.c.0"]:
        sub = [x for x in quoted if x["symbol"] == sym]
        c_all = sum(x["cost"] for x in sub)
        c_pend = sum(x["cost"] for x in sub if not x["cached"])
        mb_all = sum(x["size_mb"] for x in sub)
        print(
            f"  {sym:<7}: {len(sub):2d} sessions ({sub[0]['date']}..{sub[-1]['date']}) | "
            f"billable {mb_all/1024:6.2f} GiB | total USD {c_all:6.2f} | pending USD {c_pend:6.2f}"
        )
    raw_total = sum(x["cost"] for x in quoted)
    raw_pending = sum(x["cost"] for x in quoted if not x["cached"])
    print(f"  ALL    : {len(quoted):2d} sessions | total USD {raw_total:6.2f} | pending USD {raw_pending:6.2f}")

    selected, dropped = select_within_budget(quoted, args.max_pending_cost)
    sel_total = sum(x["cost"] for x in selected)
    sel_pending = sum(x["cost"] for x in selected if not x["cached"])
    sel_cached = sum(x["cost"] for x in selected if x["cached"])

    if dropped:
        print(f"\nAuto-trimmed {len(dropped)} session(s) to stay <= USD {args.max_pending_cost:.2f} pending cap:")
        for d in dropped:
            print(f"  - dropped {d['symbol']} {d['date']} (USD {d['cost']:.2f})")

    print("\n=== Final Budget-Capped Sample Plan ===")
    for sym in ["ES.c.0", "ZN.c.0", "NQ.c.0"]:
        sub = [x for x in selected if x["symbol"] == sym]
        if not sub:
            continue
        c_all = sum(x["cost"] for x in sub)
        c_pend = sum(x["cost"] for x in sub if not x["cached"])
        mb_all = sum(x["size_mb"] for x in sub)
        n_cached = sum(1 for x in sub if x["cached"])
        print(
            f"  {sym:<7}: {len(sub):2d} sessions ({sub[0]['date']}..{sub[-1]['date']}, {n_cached} cached) | "
            f"billable {mb_all/1024:6.2f} GiB | total USD {c_all:6.2f} | pending USD {c_pend:6.2f}"
        )
    print(
        f"  FINAL  : {len(selected):2d} sessions | cached USD {sel_cached:.2f} + pending USD {sel_pending:.2f} "
        f"= total USD {sel_total:.2f} (cap: USD {args.max_pending_cost:.2f} pending)"
    )

    # Save manifest
    manifest_path = Path(args.manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["symbol", "role", "schema", "date", "start", "end", "size_mb", "cost", "cached", "out_path"],
        )
        w.writeheader()
        for x in selected:
            row = {k: x[k] for k in w.fieldnames}
            row["out_path"] = str(x["out_path"])
            w.writerow(row)
    print(f"Manifest saved to {manifest_path}")

    if not args.download:
        print("\nDry-run complete ($0.00 spent). Re-run with --download to pull pending sessions.")
        return

    if sel_pending > args.max_pending_cost + 1e-6:
        print(f"ABORTED: pending USD {sel_pending:.2f} > cap USD {args.max_pending_cost:.2f}", file=sys.stderr)
        sys.exit(2)

    pending = [x for x in selected if not x["cached"]]
    print(f"\nDownloading {len(pending)} pending sessions (est. USD {sel_pending:.2f}) with {args.workers} workers...")
    done = 0
    total_disk_mb = 0.0
    failed: list[tuple[dict, str]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(download_one, api_key, args.dataset, j): j for j in pending}
        for fut in as_completed(futs):
            j = futs[fut]
            try:
                _, disk_mb = fut.result()
                done += 1
                total_disk_mb += disk_mb
                print(
                    f"  [{done:2d}/{len(pending)}] {j['symbol']:<6} {j['date']}  "
                    f"USD {j['cost']:5.2f}  ({disk_mb:5.1f} MB on disk)",
                    flush=True,
                )
            except Exception as exc:  # noqa: BLE001
                failed.append((j, str(exc)))
                print(f"  [ERR] {j['symbol']} {j['date']}: {exc}", file=sys.stderr, flush=True)

    print(
        f"\nDownload finished: {done}/{len(pending)} succeeded, {len(failed)} failed, "
        f"{total_disk_mb/1024:.2f} GiB written on disk."
    )
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
