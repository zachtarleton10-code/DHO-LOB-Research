"""Parallel 79-session feature & trajectory extractor for the DHO-LOB multi-asset study.

Scans all complete .dbn.zst files in data/raw/ once, using 6 worker processes, and saves:
  - data/processed/shocks.parquet         : event-level causal proxies, shock features, & outcomes
  - data/processed/trajectories_100ms.npz : (N, 1201) normalized mid-price paths y(tau) & spreads [0..120s]
  - data/processed/session_stats.parquet  : per-session quality & microstructure summary (79 rows)

Strictly causal design:
  - Volatility sigma_1s(t): rolling 300s RMS of 1s mid-price returns, shifted by 1s.
  - Pre-shock proxies: computed strictly on [t0 - 31s, t0 - 1s) (prior to shock onset t0 - 1s).
  - Shock detection: |z_1s| > 3.0 AND |dP_1s| >= max(2 * tick_size, 2.0 * spread_pre),
    with 30s non-overlapping cooldown and DST-aware ET macro/open/close exclusions.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from zoneinfo import ZoneInfo

import databento as db
import numpy as np
import pandas as pd

NY_TZ = ZoneInfo("America/New_York")
GRID_NS = 100_000_000  # 100 ms
HORIZON_BINS = 1201    # 0.0s .. 120.0s inclusive at 100ms

INSTRUMENT_SPECS = {
    "ES_c_0": {"symbol": "ES.c.0", "tick": 0.25, "point_value": 50.0, "rt_fee_usd": 4.00},
    "ZN_c_0": {"symbol": "ZN.c.0", "tick": 0.015625, "point_value": 1000.0, "rt_fee_usd": 3.00},
    "NQ_c_0": {"symbol": "NQ.c.0", "tick": 0.25, "point_value": 20.0, "rt_fee_usd": 4.00},
}


def event_time_persistence(signs: np.ndarray) -> tuple[float, float]:
    """Return (lag-1 sign autocorr, mean same-sign run length) for +/-1 market-order signs."""
    n = len(signs)
    if n < 5:
        return 0.0, 1.0
    changes = int(np.sum(signs[1:] != signs[:-1]))
    mean_run = float(n / (changes + 1))
    s0, s1 = signs[:-1], signs[1:]
    if np.std(s0) > 0 and np.std(s1) > 0:
        rho1 = float(np.corrcoef(s0, s1)[0, 1])
    else:
        rho1 = 0.0
    return rho1, mean_run


def process_one_session(file_str: str) -> tuple[dict, list[dict], np.ndarray, np.ndarray]:
    """Extract session stats, shock records, and (N, 1201) y/spread trajectories for one file."""
    path = Path(file_str)
    sym_dir = path.parent.parent.name
    spec = INSTRUMENT_SPECS[sym_dir]
    symbol = spec["symbol"]
    tick = spec["tick"]
    date_str = path.name.replace(".dbn.zst", "")

    store = db.DBNStore.from_file(path)

    grid_start_ns: int | None = None
    n_bins = 234_600  # 6.5h + 60s buffer at 100ms
    bid0 = ask0 = k_bid_t = k_ask_t = depth_top3 = depth_bid5 = depth_ask5 = None
    add_sz_top3 = cancel_sz_top3 = trade_vol = signed_trade_vol = None

    tr_ts_list: list[np.ndarray] = []
    tr_svol_list: list[np.ndarray] = []
    total_rows = 0
    f_last_rows = 0

    for chunk in store.to_df(count=500_000):
        total_rows += len(chunk)
        ts_ns = chunk.index.view("int64")
        if grid_start_ns is None:
            grid_start_ns = int((ts_ns[0] // 1_000_000_000) * 1_000_000_000)
            bid0 = np.full(n_bins, np.nan, dtype=np.float64)
            ask0 = np.full(n_bins, np.nan, dtype=np.float64)
            k_bid_t = np.full(n_bins, np.nan, dtype=np.float64)
            k_ask_t = np.full(n_bins, np.nan, dtype=np.float64)
            depth_top3 = np.full(n_bins, np.nan, dtype=np.float64)
            depth_bid5 = np.full(n_bins, np.nan, dtype=np.float64)
            depth_ask5 = np.full(n_bins, np.nan, dtype=np.float64)
            add_sz_top3 = np.zeros(n_bins, dtype=np.float64)
            cancel_sz_top3 = np.zeros(n_bins, dtype=np.float64)
            trade_vol = np.zeros(n_bins, dtype=np.float64)
            signed_trade_vol = np.zeros(n_bins, dtype=np.float64)

        bins = (ts_ns - grid_start_ns) // GRID_NS
        in_range = (bins >= 0) & (bins < n_bins)
        if not in_range.any():
            continue

        bins_r = bins[in_range]
        ts_r = ts_ns[in_range]
        action = chunk["action"].to_numpy()[in_range]
        side = chunk["side"].to_numpy()[in_range]
        depth = chunk["depth"].to_numpy()[in_range]
        size = chunk["size"].to_numpy()[in_range].astype(np.float64)
        flags = chunk["flags"].to_numpy()[in_range]

        is_add = (action == "A") & (depth <= 2)
        if is_add.any():
            np.add.at(add_sz_top3, bins_r[is_add], size[is_add])

        is_can = (action == "C") & (depth <= 2)
        if is_can.any():
            np.add.at(cancel_sz_top3, bins_r[is_can], size[is_can])

        is_tr = action == "T"
        if is_tr.any():
            tb = bins_r[is_tr]
            tsz = size[is_tr]
            sgn = np.where(side[is_tr] == "B", 1.0, np.where(side[is_tr] == "A", -1.0, 0.0))
            np.add.at(trade_vol, tb, tsz)
            np.add.at(signed_trade_vol, tb, sgn * tsz)
            valid_t = sgn != 0.0
            if valid_t.any():
                tr_ts_list.append(ts_r[is_tr][valid_t])
                tr_svol_list.append(sgn[valid_t] * tsz[valid_t])

        is_last = (flags & int(db.RecordFlags.F_LAST)) != 0
        f_last_rows += int(is_last.sum())
        if is_last.any():
            bl = bins_r[is_last]
            rev_idx = len(bl) - 1 - np.unique(bl[::-1], return_index=True)[1]
            uniq_bins = bl[rev_idx]
            idx_c = np.flatnonzero(in_range)[is_last][rev_idx]

            b0_v = chunk["bid_px_00"].to_numpy()[idx_c]
            a0_v = chunk["ask_px_00"].to_numpy()[idx_c]
            b4_v = chunk["bid_px_04"].to_numpy()[idx_c]
            a4_v = chunk["ask_px_04"].to_numpy()[idx_c]

            b_vol5 = sum(chunk[f"bid_sz_0{i}"].to_numpy()[idx_c] for i in range(5))
            a_vol5 = sum(chunk[f"ask_sz_0{i}"].to_numpy()[idx_c] for i in range(5))
            d3 = sum(
                chunk[f"bid_sz_0{i}"].to_numpy()[idx_c] + chunk[f"ask_sz_0{i}"].to_numpy()[idx_c]
                for i in range(3)
            )
            # Span in ticks (minimum 5 ticks if dense, larger if sparse) -> contracts per tick
            b_span_ticks = np.maximum((b0_v - b4_v) / tick, 1.0) + 1.0
            a_span_ticks = np.maximum((a4_v - a0_v) / tick, 1.0) + 1.0

            valid_px = np.isfinite(b0_v) & np.isfinite(a0_v) & (a0_v > b0_v)
            if valid_px.any():
                ub = uniq_bins[valid_px]
                bid0[ub] = b0_v[valid_px]
                ask0[ub] = a0_v[valid_px]
                k_bid_t[ub] = b_vol5[valid_px] / b_span_ticks[valid_px]
                k_ask_t[ub] = a_vol5[valid_px] / a_span_ticks[valid_px]
                depth_top3[ub] = d3[valid_px]
                depth_bid5[ub] = b_vol5[valid_px]
                depth_ask5[ub] = a_vol5[valid_px]

    valid_bins = np.flatnonzero(np.isfinite(bid0))
    end_bin = int(valid_bins[-1]) + 1
    ts_utc = pd.to_datetime(grid_start_ns + np.arange(end_bin) * GRID_NS, utc=True)

    df = pd.DataFrame(
        {
            "bid0": bid0[:end_bin],
            "ask0": ask0[:end_bin],
            "k_bid_t": k_bid_t[:end_bin],
            "k_ask_t": k_ask_t[:end_bin],
            "depth_top3": depth_top3[:end_bin],
            "depth_bid5": depth_bid5[:end_bin],
            "depth_ask5": depth_ask5[:end_bin],
            "add_sz_top3": add_sz_top3[:end_bin],
            "cancel_sz_top3": cancel_sz_top3[:end_bin],
            "trade_vol": trade_vol[:end_bin],
            "signed_trade_vol": signed_trade_vol[:end_bin],
        },
        index=ts_utc,
    )
    for col in ["bid0", "ask0", "k_bid_t", "k_ask_t", "depth_top3", "depth_bid5", "depth_ask5"]:
        df[col] = df[col].ffill()
    df["mid"] = 0.5 * (df["bid0"] + df["ask0"])
    df["spread"] = df["ask0"] - df["bid0"]
    df["k_sym_t"] = 0.5 * (df["k_bid_t"] + df["k_ask_t"])

    # Atomic market orders grouped by identical ts_event
    if tr_ts_list:
        all_ts = np.concatenate(tr_ts_list)
        all_sv = np.concatenate(tr_svol_list)
        new_mo = np.empty(len(all_ts), dtype=bool)
        new_mo[0] = True
        new_mo[1:] = all_ts[1:] != all_ts[:-1]
        starts = np.flatnonzero(new_mo)
        mo_ts = all_ts[starts]
        mo_svol = np.add.reduceat(all_sv, starts)
        nz = mo_svol != 0.0
        mo_ts = mo_ts[nz]
        mo_sign = np.sign(mo_svol[nz])
    else:
        mo_ts = np.empty(0, dtype=np.int64)
        mo_sign = np.empty(0, dtype=np.float64)

    sess_rho1, sess_run = event_time_persistence(mo_sign)

    # 1-second grid for strictly causal shock detection
    df_1s = df.iloc[::10]
    ret_1s = df_1s["mid"].diff()
    sigma_1s = np.sqrt((ret_1s**2).rolling(300, min_periods=120).mean()).shift(1)
    z_1s = ret_1s / sigma_1s
    sp_pre_1s = df_1s["spread"].shift(1)

    # DST-aware ET clock time for open/close/macro exclusions
    ts_et = df_1s.index.tz_convert(NY_TZ)
    et_mins = ts_et.hour.to_numpy() * 60 + ts_et.minute.to_numpy() + ts_et.second.to_numpy() / 60.0
    is_wed = bool(ts_et[0].weekday() == 2)

    # Exclusions:
    # - Open 09:30-09:35 ET (570..575)
    # - Close 15:55-16:00 ET (955..960) and ensure >= 120s left in session
    # - 10:00 ET macro releases: 09:59-10:05 ET (599..605)
    # - 13:00 ET Treasury auction window: 12:59-13:05 ET (779..785)
    # - 14:00 ET FOMC / Minutes window: 13:59-14:15 ET (all days) and 13:59-14:35 ET (Wednesdays)
    excl_open_close = (et_mins < 575.0) | (et_mins > 955.0)
    excl_1000 = (et_mins >= 599.0) & (et_mins <= 605.0)
    excl_1300 = (et_mins >= 779.0) & (et_mins <= 785.0)
    excl_1400 = (et_mins >= 839.0) & (et_mins <= (875.0 if is_wed else 855.0))

    min_amp = np.maximum(2.0 * tick, 2.0 * sp_pre_1s.to_numpy())
    eligible = (
        (~excl_open_close)
        & (~excl_1000)
        & (~excl_1300)
        & (~excl_1400)
        & np.isfinite(z_1s.to_numpy())
        & np.isfinite(min_amp)
    )

    cand_idx = np.flatnonzero(
        eligible & (np.abs(z_1s.to_numpy()) > 3.0) & (np.abs(ret_1s.to_numpy()) >= min_amp - 1e-12)
    )
    shock_secs: list[int] = []
    last_s = -999
    for idx in cand_idx:
        if idx - last_s >= 30:
            shock_secs.append(int(idx))
            last_s = int(idx)

    mid = df["mid"].to_numpy()
    sp = df["spread"].to_numpy()
    k_sym_arr = df["k_sym_t"].to_numpy()
    k_bid_arr = df["k_bid_t"].to_numpy()
    k_ask_arr = df["k_ask_t"].to_numpy()
    d3_arr = df["depth_top3"].to_numpy()
    db5_arr = df["depth_bid5"].to_numpy()
    da5_arr = df["depth_ask5"].to_numpy()
    add_arr = df["add_sz_top3"].to_numpy()
    can_arr = df["cancel_sz_top3"].to_numpy()
    trv_arr = df["trade_vol"].to_numpy()
    stv_arr = df["signed_trade_vol"].to_numpy()
    grid_ns = df.index.view("int64")

    records: list[dict] = []
    y_list: list[np.ndarray] = []
    sp_list: list[np.ndarray] = []

    for s_idx in shock_secs:
        b0 = s_idx * 10
        if b0 < 310 or b0 + HORIZON_BINS > len(df):
            continue

        p_pre = mid[b0 - 10]
        p_0 = mid[b0]
        dp = p_0 - p_pre
        amp = abs(dp)
        if not np.isfinite(amp) or amp <= 0:
            continue
        sgn = 1.0 if dp > 0 else -1.0

        # Strictly causal pre-shock window: [t0 - 31s, t0 - 1s)
        t_w0 = grid_ns[b0 - 310]
        t_w1 = grid_ns[b0 - 10]
        i0 = int(np.searchsorted(mo_ts, t_w0, side="left"))
        i1 = int(np.searchsorted(mo_ts, t_w1, side="left"))
        rho1_sign, m_run = event_time_persistence(mo_sign[i0:i1])
        m_rho = 1.0 / max(1.0 - float(np.clip(rho1_sign, -0.5, 0.90)), 0.1)

        k_sym = float(np.nanmean(k_sym_arr[b0 - 110 : b0 - 10]))
        k_hit = float(np.nanmean(k_ask_arr[b0 - 110 : b0 - 10] if sgn > 0 else k_bid_arr[b0 - 110 : b0 - 10]))
        k_opp = float(np.nanmean(k_bid_arr[b0 - 110 : b0 - 10] if sgn > 0 else k_ask_arr[b0 - 110 : b0 - 10]))
        d3_pre = float(np.nanmean(d3_arr[b0 - 310 : b0 - 10]))
        d5_hit_pre = float(np.nanmean(da5_arr[b0 - 110 : b0 - 10] if sgn > 0 else db5_arr[b0 - 110 : b0 - 10]))
        d5_hit_t0 = float(da5_arr[b0] if sgn > 0 else db5_arr[b0])
        book_depletion = (d5_hit_pre - d5_hit_t0) / max(d5_hit_pre, 1.0)

        add_sum = float(add_arr[b0 - 310 : b0 - 10].sum())
        can_sum = float(can_arr[b0 - 310 : b0 - 10].sum())
        trv_sum = float(trv_arr[b0 - 310 : b0 - 10].sum())
        gamma_raw = add_sum / 30.0
        gamma_turn = gamma_raw / max(d3_pre, 1.0)
        gamma_ratio = add_sum / max(can_sum + trv_sum, 1.0)
        cancel_rate = can_sum / 30.0
        trade_rate_pre = trv_sum / 30.0
        spread_pre = float(np.nanmean(sp[b0 - 110 : b0 - 10]))

        # Shock-second microstructure [t0 - 1s, t0] -> bins [b0 - 9 : b0 + 1]
        shock_trv = float(trv_arr[b0 - 9 : b0 + 1].sum())
        shock_stv = float(stv_arr[b0 - 9 : b0 + 1].sum())
        shock_ofi_align = (sgn * shock_stv) / max(shock_trv, 1.0)

        # Post-shock trajectories [0.0s .. 120.0s]
        path_p = mid[b0 : b0 + HORIZON_BINS]
        path_sp = sp[b0 : b0 + HORIZON_BINS]
        y = sgn * (path_p - p_pre) / amp

        # Executable fade PnLs (fading shock direction: position = -sgn)
        # 1) Immediate entry at t0 (crossing half-spread at t0 and exit)
        sp_t0 = float(path_sp[0])
        exec_t0_5s = -sgn * (path_p[50] - p_0) - 0.5 * (sp_t0 + float(path_sp[50]))
        exec_t0_10s = -sgn * (path_p[100] - p_0) - 0.5 * (sp_t0 + float(path_sp[100]))
        exec_t0_30s = -sgn * (path_p[300] - p_0) - 0.5 * (sp_t0 + float(path_sp[300]))

        # 2) Deceleration entry (proposal): enter once 0.5s velocity slows/reverses (dy <= 0)
        dy_05 = y[5:301] - y[0:296]
        trig = np.flatnonzero(dy_05 <= 0.0)
        if len(trig) > 0 and trig[0] + 5 <= 150:
            eb = int(trig[0] + 5)
            p_ent = path_p[eb]
            sp_ent = float(path_sp[eb])
            decel_delay_s = eb * 0.1
            exec_dec_5s = -sgn * (path_p[eb + 50] - p_ent) - 0.5 * (sp_ent + float(path_sp[eb + 50]))
            exec_dec_10s = -sgn * (path_p[eb + 100] - p_ent) - 0.5 * (sp_ent + float(path_sp[eb + 100]))
            exec_dec_30s = -sgn * (path_p[eb + 300] - p_ent) - 0.5 * (sp_ent + float(path_sp[eb + 300]))
            gross_dec_10s = -sgn * (path_p[eb + 100] - p_ent)
            gross_dec_30s = -sgn * (path_p[eb + 300] - p_ent)
        else:
            decel_delay_s = np.nan
            exec_dec_5s = exec_dec_10s = exec_dec_30s = gross_dec_10s = gross_dec_30s = np.nan

        min_y_30 = float(np.min(y[:301]))
        t_min_30 = float(np.argmin(y[:301]) * 0.1)
        min_y_60 = float(np.min(y[:601]))

        records.append(
            {
                "symbol": symbol,
                "date": date_str,
                "ts_utc": df_1s.index[s_idx],
                "et_mins": float(et_mins[s_idx]),
                "sgn": sgn,
                "tick": tick,
                "point_value": spec["point_value"],
                "rt_fee_pts": spec["rt_fee_usd"] / spec["point_value"],
                "amp_pts": amp,
                "amp_ticks": amp / tick,
                "z_1s": float(z_1s.iloc[s_idx]),
                "sigma_1s_pts": float(sigma_1s.iloc[s_idx]),
                "sigma_1s_ticks": float(sigma_1s.iloc[s_idx]) / tick,
                "spread_pre_pts": spread_pre,
                "spread_pre_ticks": spread_pre / tick,
                "spread_t0_pts": sp_t0,
                "spread_t0_ticks": sp_t0 / tick,
                "shock_trv": shock_trv,
                "shock_ofi_align": shock_ofi_align,
                "book_depletion": book_depletion,
                "k_sym": k_sym,
                "k_hit": k_hit,
                "k_opp": k_opp,
                "depth_top3": d3_pre,
                "gamma_raw": gamma_raw,
                "gamma_turn": gamma_turn,
                "gamma_ratio": gamma_ratio,
                "cancel_rate": cancel_rate,
                "trade_rate_pre": trade_rate_pre,
                "rho1_sign": rho1_sign,
                "m_run": m_run,
                "m_rho": m_rho,
                "n_mo_pre": i1 - i0,
                # Reversion outcomes (gross, in pts & ticks)
                "rev_1s_pts": -sgn * (path_p[10] - p_0),
                "rev_2s_pts": -sgn * (path_p[20] - p_0),
                "rev_5s_pts": -sgn * (path_p[50] - p_0),
                "rev_10s_pts": -sgn * (path_p[100] - p_0),
                "rev_20s_pts": -sgn * (path_p[200] - p_0),
                "rev_30s_pts": -sgn * (path_p[300] - p_0),
                "rev_60s_pts": -sgn * (path_p[600] - p_0),
                "rev_120s_pts": -sgn * (path_p[1200] - p_0),
                "y_1s": float(y[10]),
                "y_2s": float(y[20]),
                "y_5s": float(y[50]),
                "y_10s": float(y[100]),
                "y_30s": float(y[300]),
                "y_60s": float(y[600]),
                "y_120s": float(y[1200]),
                "min_y_30s": min_y_30,
                "t_min_y_30s": t_min_30,
                "min_y_60s": min_y_60,
                "overshot_30s": float(min_y_30 < 0.0),
                "overshot_60s": float(min_y_60 < 0.0),
                # Executable fade outcomes (pts, net of actual entry+exit half-spreads)
                "exec_t0_5s_net_sp_pts": exec_t0_5s,
                "exec_t0_10s_net_sp_pts": exec_t0_10s,
                "exec_t0_30s_net_sp_pts": exec_t0_30s,
                "decel_delay_s": decel_delay_s,
                "gross_dec_10s_pts": gross_dec_10s,
                "gross_dec_30s_pts": gross_dec_30s,
                "exec_dec_5s_net_sp_pts": exec_dec_5s,
                "exec_dec_10s_net_sp_pts": exec_dec_10s,
                "exec_dec_30s_net_sp_pts": exec_dec_30s,
            }
        )
        y_list.append(y.astype(np.float32))
        sp_list.append(path_sp.astype(np.float32))

    sess_stat = {
        "symbol": symbol,
        "date": date_str,
        "total_rows": total_rows,
        "f_last_rows": f_last_rows,
        "n_atomic_mo": len(mo_ts),
        "mo_rho1_sign": sess_rho1,
        "mo_mean_run": sess_run,
        "med_spread_ticks": float(np.nanmedian(sp) / tick),
        "med_sigma_1s_ticks": float(np.nanmedian(sigma_1s) / tick),
        "med_k_sym_ticks": float(np.nanmedian(k_sym_arr)),
        "med_gamma_turn": float(np.nanmedian((df["add_sz_top3"].rolling(300).sum() / 30.0) / df["depth_top3"])),
        "n_shocks": len(records),
    }

    if y_list:
        y_arr = np.vstack(y_list)
        sp_arr = np.vstack(sp_list)
    else:
        y_arr = np.empty((0, HORIZON_BINS), dtype=np.float32)
        sp_arr = np.empty((0, HORIZON_BINS), dtype=np.float32)

    return sess_stat, records, y_arr, sp_arr


def main() -> None:
    t0 = time.time()
    raw_root = Path("data/raw")
    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(str(p) for p in raw_root.rglob("*.dbn.zst"))
    print(f"Found {len(files)} complete .dbn.zst sessions. Extracting with 6 workers...")

    results_by_file: dict[str, tuple[dict, list[dict], np.ndarray, np.ndarray]] = {}
    done = 0
    with ProcessPoolExecutor(max_workers=min(6, os.cpu_count() or 4)) as ex:
        futs = {ex.submit(process_one_session, f): f for f in files}
        for fut in as_completed(futs):
            f = futs[fut]
            st, recs, y_arr, sp_arr = fut.result()
            results_by_file[f] = (st, recs, y_arr, sp_arr)
            done += 1
            if done % 10 == 0 or done == len(files):
                print(
                    f"  [{done:2d}/{len(files)}] {st['symbol']} {st['date']} -> {st['n_shocks']:3d} shocks "
                    f"({time.time()-t0:.1f}s elapsed)",
                    flush=True,
                )

    # Deterministic ordering by (symbol, date)
    sess_stats = []
    all_recs = []
    all_y = []
    all_sp = []
    for f in sorted(results_by_file.keys()):
        st, recs, y_arr, sp_arr = results_by_file[f]
        sess_stats.append(st)
        all_recs.extend(recs)
        if len(y_arr) > 0:
            all_y.append(y_arr)
            all_sp.append(sp_arr)

    df_stats = pd.DataFrame(sess_stats).sort_values(["symbol", "date"]).reset_index(drop=True)
    df_shocks = pd.DataFrame(all_recs)
    # Sort shocks chronologically within each symbol and keep trajectory arrays aligned!
    order = df_shocks.sort_values(["symbol", "ts_utc"]).index.to_numpy()
    df_shocks = df_shocks.iloc[order].reset_index(drop=True)
    Y = np.vstack(all_y)[order]
    SP = np.vstack(all_sp)[order]

    df_stats.to_parquet(out_dir / "session_stats.parquet", index=False)
    df_shocks.to_parquet(out_dir / "shocks.parquet", index=False)
    np.savez_compressed(out_dir / "trajectories_100ms.npz", Y=Y, SP=SP)

    print(f"\nExtraction complete in {time.time()-t0:.1f}s!")
    print(f"Saved {len(df_stats)} session summaries and {len(df_shocks):,} total shocks:")
    for sym, grp in df_shocks.groupby("symbol"):
        s_grp = df_stats[df_stats["symbol"] == sym]
        print(
            f"  {sym:<6}: {len(s_grp):2d} sessions | {len(grp):5,d} shocks ({len(grp)/len(s_grp):5.1f}/day) | "
            f"med_amp={grp['amp_ticks'].median():4.1f} ticks | med_k={grp['k_sym'].median():7.1f} cts/tk | "
            f"med_gamma_turn={grp['gamma_turn'].median():.3f}/s | med_rho1={grp['rho1_sign'].median():+.3f}"
        )


if __name__ == "__main__":
    main()
