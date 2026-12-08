"""Quick streaming inspection of a downloaded Databento mbp-10 .dbn.zst file."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import databento as db
import numpy as np


def inspect_file(path: Path) -> None:
    store = db.DBNStore.from_file(path)
    meta = store.metadata
    print(f"File       : {path}")
    print(f"Dataset    : {meta.dataset} | Schema: {meta.schema}")
    print(f"Symbols    : {meta.symbols}")
    print(f"Mappings   : {meta.mappings}")

    total_rows = 0
    f_last_rows = 0
    action_counts: Counter[str] = Counter()
    side_counts: Counter[str] = Counter()
    spread_counts: Counter[float] = Counter()
    crossed_f_last = 0
    missing_bbo = 0
    first_ts = None
    last_ts = None
    cols = None

    for chunk in store.to_df(count=500_000):
        if cols is None:
            cols = list(chunk.columns)
            first_ts = chunk.index[0]
        last_ts = chunk.index[-1]
        n = len(chunk)
        total_rows += n

        for k, v in chunk["action"].value_counts().items():
            action_counts[str(k)] += int(v)
        for k, v in chunk["side"].value_counts().items():
            side_counts[str(k)] += int(v)

        is_last = (chunk["flags"].to_numpy() & int(db.RecordFlags.F_LAST)) != 0
        f_last_rows += int(is_last.sum())

        b0 = chunk["bid_px_00"].to_numpy()[is_last]
        a0 = chunk["ask_px_00"].to_numpy()[is_last]
        valid = np.isfinite(b0) & np.isfinite(a0)
        missing_bbo += int((~valid).sum())
        sp = np.round(a0[valid] - b0[valid], 6)
        crossed_f_last += int((sp <= 0).sum())
        vals, cnts = np.unique(sp, return_counts=True)
        for val, cnt in zip(vals, cnts):
            spread_counts[float(val)] += int(cnt)

    print(f"\nTime range : {first_ts} -> {last_ts}")
    print(f"Total rows : {total_rows:,} | F_LAST rows: {f_last_rows:,} ({100*f_last_rows/max(total_rows,1):.1f}%)")
    print(f"Columns ({len(cols or [])}): {cols[:18]} ...")
    print(f"\nActions    : {dict(action_counts.most_common())}")
    print(f"Sides      : {dict(side_counts.most_common())}")
    print(f"Missing BBO (F_LAST): {missing_bbo:,} | Crossed/locked (F_LAST): {crossed_f_last:,}")
    print("\nTop spread values (on F_LAST ticks):")
    for sp, cnt in spread_counts.most_common(8):
        print(f"  spread = {sp:6.2f} ({sp/0.25:4.1f} ticks): {cnt:>10,} ({100*cnt/max(f_last_rows,1):5.2f}%)")


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/raw/ES_c_0/mbp-10/2026-10-20.dbn.zst")
    inspect_file(target)
