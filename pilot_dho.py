"""Pilot DHO LOB relaxation pipeline on a single Databento GLBX.MDP3 mbp-10 RTH session.

Implements:
1. Streaming ingestion into a 100ms grid (F_LAST book states + event-level trade/quote flows).
2. Strictly causal >3-sigma 1-second shock detection with cooldown & macro-window exclusion.
3. Strictly causal pre-shock proxies:
   - k_hat     : local LOB depth slope (contracts / index point across top 5 levels)
   - gamma_hat : passive quote replenishment rate (top-3 level Add size / sec)
   - m_hat     : short-horizon signed trade-flow persistence (100ms OFI lag-1 autocorr)
4. Post-shock sign-normalized trajectories y(tau), DHO vs exponential relaxation fits,
   and half-spread-adjusted reversion diagnostics.
"""

from __future__ import annotations

import sys
from pathlib import Path

import databento as db
import numpy as np
import pandas as pd
from scipy.optimize import least_squares


TICK_SIZE = 0.25
GRID_NS = 100_000_000  # 100 ms in nanoseconds


def build_100ms_series(path: Path) -> tuple[pd.DataFrame, dict[str, float]]:
    """Stream mbp-10 file into a 100ms regular grid of book states and flow counters."""
    store = db.DBNStore.from_file(path)

    # First pass / chunked aggregation onto 100ms integer bins
    # Track trade side convention diagnostic (do side=='B' trades hit ask_px_00?)
    trade_b_at_ask = 0
    trade_b_at_bid = 0
    trade_a_at_bid = 0
    trade_a_at_ask = 0

    grid_start_ns: int | None = None
    grid_end_ns: int | None = None

    # First get exact session start/end from metadata or first/last chunks -> easier:
    # Session is 13:30:00Z -> 20:00:00Z (6.5 hours = 23,400 s = 234,000 100ms bins).
    # We infer floor(first_ts / 1h) or exact first second from first chunk.
    n_bins = 0
    bid0 = ask0 = mid = spread = k_bid = k_ask = None
    add_sz_top3 = cancel_sz_top3 = trade_vol = signed_trade_vol = None
    last_bin_filled = None

    for chunk in store.to_df(count=500_000):
        ts_ns = chunk.index.view("int64")
        if grid_start_ns is None:
            # Align to start of the RTH second (13:30:00Z / 14:30:00Z)
            first_sec = (ts_ns[0] // 1_000_000_000) * 1_000_000_000
            grid_start_ns = int(first_sec)
            # Allocate 6.5 hours + 60s buffer = 234,600 bins
            n_bins = 234_600
            grid_end_ns = grid_start_ns + n_bins * GRID_NS
            bid0 = np.full(n_bins, np.nan, dtype=np.float64)
            ask0 = np.full(n_bins, np.nan, dtype=np.float64)
            k_bid = np.full(n_bins, np.nan, dtype=np.float64)
            k_ask = np.full(n_bins, np.nan, dtype=np.float64)
            add_sz_top3 = np.zeros(n_bins, dtype=np.float64)
            cancel_sz_top3 = np.zeros(n_bins, dtype=np.float64)
            trade_vol = np.zeros(n_bins, dtype=np.float64)
            signed_trade_vol = np.zeros(n_bins, dtype=np.float64)

        bins = (ts_ns - grid_start_ns) // GRID_NS
        in_range = (bins >= 0) & (bins < n_bins)
        if not in_range.any():
            continue

        bins_r = bins[in_range]
        action = chunk["action"].to_numpy()[in_range]
        side = chunk["side"].to_numpy()[in_range]
        depth = chunk["depth"].to_numpy()[in_range]
        size = chunk["size"].to_numpy()[in_range].astype(np.float64)
        price = chunk["price"].to_numpy()[in_range].astype(np.float64)
        flags = chunk["flags"].to_numpy()[in_range]

        # 1) Flow accumulators (ALL events, not just F_LAST)
        is_add_top3 = (action == "A") & (depth <= 2)
        if is_add_top3.any():
            np.add.at(add_sz_top3, bins_r[is_add_top3], size[is_add_top3])

        is_can_top3 = (action == "C") & (depth <= 2)
        if is_can_top3.any():
            np.add.at(cancel_sz_top3, bins_r[is_can_top3], size[is_can_top3])

        is_trade = action == "T"
        if is_trade.any():
            tb = bins_r[is_trade]
            ts_sz = size[is_trade]
            ts_side = side[is_trade]
            ts_px = price[is_trade]
            b0_t = chunk["bid_px_00"].to_numpy()[in_range][is_trade]
            a0_t = chunk["ask_px_00"].to_numpy()[in_range][is_trade]

            trade_b_at_ask += int(((ts_side == "B") & (ts_px >= a0_t - 1e-9)).sum())
            trade_b_at_bid += int(((ts_side == "B") & (ts_px <= b0_t + 1e-9)).sum())
            trade_a_at_bid += int(((ts_side == "A") & (ts_px <= b0_t + 1e-9)).sum())
            trade_a_at_ask += int(((ts_side == "A") & (ts_px >= a0_t - 1e-9)).sum())

            sgn = np.where(ts_side == "B", 1.0, np.where(ts_side == "A", -1.0, 0.0))
            np.add.at(trade_vol, tb, ts_sz)
            np.add.at(signed_trade_vol, tb, sgn * ts_sz)

        # 2) Book state snapshots (F_LAST only -> last state in each 100ms bin)
        is_last = (flags & int(db.RecordFlags.F_LAST)) != 0
        if is_last.any():
            bl = bins_r[is_last]
            # Because timestamps are non-decreasing, later entries overwrite earlier ones in same bin
            # Vectorized last-write per bin via numpy indexing (wait: numpy fancy indexing with duplicates
            # is order-dependent only if we deduplicate from the right!)
            rev_idx = len(bl) - 1 - np.unique(bl[::-1], return_index=True)[1]
            uniq_bins = bl[rev_idx]
            idx_in_chunk = np.flatnonzero(in_range)[is_last][rev_idx]

            b0_v = chunk["bid_px_00"].to_numpy()[idx_in_chunk]
            a0_v = chunk["ask_px_00"].to_numpy()[idx_in_chunk]
            b4_v = chunk["bid_px_04"].to_numpy()[idx_in_chunk]
            a4_v = chunk["ask_px_04"].to_numpy()[idx_in_chunk]

            # Cumulative depth across top 5 levels (0..4) divided by price span + 1 tick
            b_vol5 = sum(chunk[f"bid_sz_0{i}"].to_numpy()[idx_in_chunk] for i in range(5))
            a_vol5 = sum(chunk[f"ask_sz_0{i}"].to_numpy()[idx_in_chunk] for i in range(5))
            b_span = np.maximum(b0_v - b4_v, TICK_SIZE) + TICK_SIZE
            a_span = np.maximum(a4_v - a0_v, TICK_SIZE) + TICK_SIZE

            bid0[uniq_bins] = b0_v
            ask0[uniq_bins] = a0_v
            k_bid[uniq_bins] = b_vol5 / b_span
            k_ask[uniq_bins] = a_vol5 / a_span

    # Trim trailing empty bins after actual session end
    valid_bins = np.flatnonzero(np.isfinite(bid0))
    end_bin = int(valid_bins[-1]) + 1

    ts_index = pd.to_datetime(grid_start_ns + np.arange(end_bin) * GRID_NS, utc=True)
    df = pd.DataFrame(
        {
            "bid0": bid0[:end_bin],
            "ask0": ask0[:end_bin],
            "k_bid": k_bid[:end_bin],
            "k_ask": k_ask[:end_bin],
            "add_sz_top3": add_sz_top3[:end_bin],
            "cancel_sz_top3": cancel_sz_top3[:end_bin],
            "trade_vol": trade_vol[:end_bin],
            "signed_trade_vol": signed_trade_vol[:end_bin],
        },
        index=ts_index,
    )
    # Forward-fill book snapshots across quiet 100ms bins (causal!)
    for col in ["bid0", "ask0", "k_bid", "k_ask"]:
        df[col] = df[col].ffill()
    df["mid"] = 0.5 * (df["bid0"] + df["ask0"])
    df["spread"] = df["ask0"] - df["bid0"]
    df["k_sym"] = 0.5 * (df["k_bid"] + df["k_ask"])

    diag = {
        "trade_b_at_ask": trade_b_at_ask,
        "trade_b_at_bid": trade_b_at_bid,
        "trade_a_at_bid": trade_a_at_bid,
        "trade_a_at_ask": trade_a_at_ask,
    }
    return df, diag


def fit_dho(tau: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Fit post-shock trajectory y(tau) to DHO + permanent shift c vs 1st-order exponential."""
    # 1) First-order exponential (purely overdamped baseline): y(t) = c + (1 - c) * exp(-lam * t)
    def res_exp(params: np.ndarray) -> np.ndarray:
        c, lam = params
        return (c + (1.0 - c) * np.exp(-lam * tau)) - y

    fit_e = least_squares(res_exp, x0=[0.5, 0.3], bounds=([-1.0, 1e-3], [2.0, 20.0]))
    rmse_exp = float(np.sqrt(np.mean(fit_e.fun**2)))

    # 2) General DHO with permanent shift c and initial velocity v0:
    #    y(0) = 1 => A = 1 - c
    #    y'(0) = v0
    def dho_eval(c: float, omega0: float, zeta: float, v0: float) -> np.ndarray:
        A = 1.0 - c
        if abs(zeta - 1.0) < 1e-4:
            return c + np.exp(-omega0 * tau) * (A + (v0 + omega0 * A) * tau)
        elif zeta < 1.0:
            wd = omega0 * np.sqrt(1.0 - zeta**2)
            B = (v0 + zeta * omega0 * A) / wd
            return c + np.exp(-zeta * omega0 * tau) * (A * np.cos(wd * tau) + B * np.sin(wd * tau))
        else:
            al = omega0 * np.sqrt(zeta**2 - 1.0)
            B = (v0 + zeta * omega0 * A) / al
            return c + np.exp(-zeta * omega0 * tau) * (A * np.cosh(al * tau) + B * np.sinh(al * tau))

    def res_dho(params: np.ndarray) -> np.ndarray:
        return dho_eval(*params) - y

    best_fit = None
    for z0 in [0.3, 0.8, 1.5]:
        f = least_squares(
            res_dho,
            x0=[float(fit_e.x[0]), 0.5, z0, 0.0],
            bounds=([-1.0, 0.02, 0.05, -2.0], [2.0, 10.0, 10.0, 2.0]),
            max_nfev=400,
        )
        if best_fit is None or f.cost < best_fit.cost:
            best_fit = f

    rmse_dho = float(np.sqrt(np.mean(best_fit.fun**2)))
    c_hat, w0_hat, zeta_hat, v0_hat = best_fit.x
    return {
        "c_exp": float(fit_e.x[0]),
        "lam_exp": float(fit_e.x[1]),
        "rmse_exp": rmse_exp,
        "c_dho": float(c_hat),
        "omega0": float(w0_hat),
        "zeta_fit": float(zeta_hat),
        "v0_fit": float(v0_hat),
        "rmse_dho": rmse_dho,
    }


def run_pilot(path: Path) -> None:
    print(f"Building 100ms grid from {path} ...")
    df, diag = build_100ms_series(path)
    print(f"Grid shape : {df.shape[0]:,} bins ({df.index[0]} -> {df.index[-1]})")
    print(
        f"Trade side check: B@ask={diag['trade_b_at_ask']:,}, B@bid={diag['trade_b_at_bid']:,} | "
        f"A@bid={diag['trade_a_at_bid']:,}, A@ask={diag['trade_a_at_ask']:,}"
    )

    # 1-second return on 100ms grid: dP_1s(t) = mid(t) - mid(t - 10 bins)
    mid = df["mid"].to_numpy()
    dP_1s = np.full(len(df), np.nan)
    dP_1s[10:] = mid[10:] - mid[:-10]

    # Strictly causal rolling 5-minute (300s) std of non-overlapping 1s returns
    # Compute on 1-second series, shift by 1s so sigma(t) never includes current shock
    df_1s = df.iloc[::10].copy()
    ret_1s = df_1s["mid"].diff()
    # Rolling 300s RMS (zero-mean 1s volatility), shifted by 1 second (strictly causal)
    sigma_1s = np.sqrt((ret_1s**2).rolling(300, min_periods=120).mean()).shift(1)
    z_1s = ret_1s / sigma_1s

    # Exclude first 5m (13:30-13:35Z), last 5m (19:55-20:00Z), and 10:00 ET macro window (13:59-14:05Z)
    ts_1s = df_1s.index
    t_sec = (ts_1s - ts_1s[0]).total_seconds().to_numpy()
    valid_window = (t_sec >= 300) & (t_sec <= 23400 - 300)
    # 10:00 ET on 2026-10-20 (EDT) is 14:00:00Z (t_sec = 1800)
    macro_excl = (t_sec >= 1740) & (t_sec <= 2100)
    eligible = valid_window & (~macro_excl) & np.isfinite(z_1s.to_numpy())

    # Detect > 3 sigma shocks with 30-second non-overlapping cooldown & min move >= 1.0 pt (4 ticks)
    cand_idx = np.flatnonzero(
        eligible & (np.abs(z_1s.to_numpy()) > 3.0) & (np.abs(ret_1s.to_numpy()) >= 1.0)
    )
    shock_secs: list[int] = []
    last_s = -999
    for idx in cand_idx:
        if idx - last_s >= 30:
            shock_secs.append(int(idx))
            last_s = int(idx)

    print(
        f"\n1s vol (median sigma_1s): {np.nanmedian(sigma_1s):.4f} pts ({np.nanmedian(sigma_1s)/TICK_SIZE:.2f} ticks)"
    )
    print(f"Detected shocks (|z|>3, |dP|>=1.0 pt, 30s cooldown, ex-open/close/10:00ET): {len(shock_secs)}")

    if not shock_secs:
        print("No shocks detected with current thresholds.")
        return

    tau = np.arange(0, 301) * 0.1  # 0.0s .. 30.0s at 100ms
    rows = []
    trajs = []

    k_sym_arr = df["k_sym"].to_numpy()
    k_bid_arr = df["k_bid"].to_numpy()
    k_ask_arr = df["k_ask"].to_numpy()
    add_arr = df["add_sz_top3"].to_numpy()
    can_arr = df["cancel_sz_top3"].to_numpy()
    sflow_arr = df["signed_trade_vol"].to_numpy()
    sp_arr = df["spread"].to_numpy()

    for s_idx in shock_secs:
        b0 = s_idx * 10  # 100ms bin at shock end t0
        if b0 < 310 or b0 + 301 >= len(df):
            continue

        p_pre = mid[b0 - 10]
        p_0 = mid[b0]
        dp = p_0 - p_pre
        sgn = 1.0 if dp > 0 else -1.0
        amp = abs(dp)

        # Strictly causal pre-shock window: [t0 - 31s, t0 - 1s) -> bins [b0 - 310 : b0 - 10]
        # Depth slope averaged over [t0 - 11s, t0 - 1s) -> bins [b0 - 110 : b0 - 10]
        k_sym_pre = float(np.nanmean(k_sym_arr[b0 - 110 : b0 - 10]))
        k_hit_pre = float(
            np.nanmean(k_ask_arr[b0 - 110 : b0 - 10] if sgn > 0 else k_bid_arr[b0 - 110 : b0 - 10])
        )
        # Passive quote replenishment: top-3 adds/sec over [t0 - 31s, t0 - 1s)
        gamma_pre = float(add_arr[b0 - 310 : b0 - 10].sum() / 30.0)
        cancel_pre = float(can_arr[b0 - 310 : b0 - 10].sum() / 30.0)

        # Trade-flow persistence: lag-1 autocorr of 100ms signed trade volume on [t0 - 31s, t0 - 1s)
        sf_win = sflow_arr[b0 - 310 : b0 - 10]
        if np.std(sf_win[:-1]) > 0 and np.std(sf_win[1:]) > 0:
            rho1 = float(np.corrcoef(sf_win[:-1], sf_win[1:])[0, 1])
        else:
            rho1 = 0.0
        # Map persistence rho1 in (-1, 1) to effective inertia m_hat > 0
        m_pre = 1.0 / max(1.0 - max(rho1, 0.0), 0.05)

        # Post-shock sign-normalized trajectory y(tau)
        path_p = mid[b0 : b0 + 301]
        y = sgn * (path_p - p_pre) / amp
        trajs.append(y)

        # Raw gross reversion in index points from entry at t0 (fading the shock: -sgn)
        rev_1s = -sgn * (path_p[10] - p_0)
        rev_2s = -sgn * (path_p[20] - p_0)
        rev_5s = -sgn * (path_p[50] - p_0)
        rev_10s = -sgn * (path_p[100] - p_0)
        rev_30s = -sgn * (path_p[300] - p_0)
        half_sp_t0 = 0.5 * sp_arr[b0]

        # Wait-for-deceleration entry (proposal): enter once 0.5s velocity slows/reverses (dy <= 0)
        dy_05 = y[5:] - y[:-5]
        rev_trig = np.flatnonzero(dy_05 <= 0.0)
        if len(rev_trig) > 0 and rev_trig[0] + 5 < 250:
            ent_b = int(rev_trig[0] + 5)  # bin offset from t0
            p_ent = path_p[ent_b]
            half_sp_ent = 0.5 * sp_arr[b0 + ent_b]
            fade_10s_from_ent = -sgn * (path_p[min(ent_b + 100, 300)] - p_ent)
            fade_net_10s = fade_10s_from_ent - half_sp_ent - 0.5 * sp_arr[b0 + min(ent_b + 100, 300)]
        else:
            ent_b = -1
            fade_10s_from_ent = np.nan
            fade_net_10s = np.nan

        # Overshoot indicator: did price cross back beyond P_pre within 30s?
        min_y = float(np.min(y))
        overshot = min_y < 0.0

        fit = fit_dho(tau, y)
        rows.append(
            {
                "ts": ts_1s[s_idx],
                "sgn": sgn,
                "amp_pts": amp,
                "z_1s": float(z_1s.iloc[s_idx]),
                "spread_t0": float(sp_arr[b0]),
                "k_sym": k_sym_pre,
                "k_hit": k_hit_pre,
                "gamma": gamma_pre,
                "cancel_rate": cancel_pre,
                "rho1": rho1,
                "m_hat": m_pre,
                "zeta_proxy_raw": gamma_pre / (2.0 * np.sqrt(max(m_pre * k_sym_pre, 1e-9))),
                "rev_1s": rev_1s,
                "rev_2s": rev_2s,
                "rev_5s": rev_5s,
                "rev_10s": rev_10s,
                "rev_30s": rev_30s,
                "half_sp_t0": half_sp_t0,
                "ent_delay_s": ent_b * 0.1 if ent_b >= 0 else np.nan,
                "fade_10s_gross": fade_10s_from_ent,
                "fade_10s_net_sp": fade_net_10s,
                "min_y": min_y,
                "overshot": overshot,
                **fit,
            }
        )

    res = pd.DataFrame(rows)
    trajs_arr = np.vstack(trajs)
    mean_y = trajs_arr.mean(axis=0)
    med_y = np.median(trajs_arr, axis=0)

    print("\n=== Shock Summary (n = %d) ===" % len(res))
    print(f"Shock amplitude (pts) : median={res['amp_pts'].median():.2f}, mean={res['amp_pts'].mean():.2f}, max={res['amp_pts'].max():.2f}")
    print(f"Pre-shock k_sym       : median={res['k_sym'].median():.1f} cts/pt (IQR {res['k_sym'].quantile(0.25):.1f} - {res['k_sym'].quantile(0.75):.1f})")
    print(f"Pre-shock gamma       : median={res['gamma'].median():.1f} cts/s  (IQR {res['gamma'].quantile(0.25):.1f} - {res['gamma'].quantile(0.75):.1f})")
    print(f"Pre-shock rho1 (OFI)  : median={res['rho1'].median():.3f} (IQR {res['rho1'].quantile(0.25):.3f} - {res['rho1'].quantile(0.75):.3f})")
    print(f"Spread at t0 (pts)    : median={res['spread_t0'].median():.2f}, mean={res['spread_t0'].mean():.3f}")

    print("\n=== Average Post-Shock Normalized Trajectory y(tau) [1.0=shock peak, 0.0=full reversion] ===")
    for sec in [0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0]:
        idx = int(sec * 10)
        print(f"  tau = {sec:4.1f}s : mean y = {mean_y[idx]:+.3f} | median y = {med_y[idx]:+.3f}")

    # Fit ensemble-average trajectory too
    ens_fit = fit_dho(tau, mean_y)
    print(
        f"\nEnsemble-mean fit: Exp(c={ens_fit['c_exp']:.3f}, lam={ens_fit['lam_exp']:.3f}, RMSE={ens_fit['rmse_exp']:.4f}) "
        f"vs DHO(c={ens_fit['c_dho']:.3f}, w0={ens_fit['omega0']:.3f}, zeta={ens_fit['zeta_fit']:.3f}, RMSE={ens_fit['rmse_dho']:.4f})"
    )

    print("\n=== Individual Event Fits & Reversion Diagnostics ===")
    print(f"Overshoot rate (y < 0 within 30s) : {100*res['overshot'].mean():.1f}%")
    print(f"Fitted DHO zeta < 1 (underdamped) : {100*(res['zeta_fit'] < 1.0).mean():.1f}% | median zeta_fit={res['zeta_fit'].median():.2f}")
    print(f"Median permanent impact c_dho     : {res['c_dho'].median():.2f} (1.0=permanent, 0.0=full reversion)")
    print(f"Median RMSE: Exp={res['rmse_exp'].median():.3f} vs DHO={res['rmse_dho'].median():.3f}")

    print("\n=== Unconditional Fade Reversion (pts; 1 tick = 0.25 pts, round-trip half-spread ~ 0.25 pts) ===")
    for h in ["rev_1s", "rev_2s", "rev_5s", "rev_10s", "rev_30s"]:
        print(f"  {h:<8}: mean = {res[h].mean():+.3f} pts | median = {res[h].median():+.3f} pts | win%>0 = {100*(res[h]>0).mean():4.1f}%")
    print(
        f"  Decel-entry 10s fade (median delay {res['ent_delay_s'].median():.1f}s): "
        f"gross = {res['fade_10s_gross'].mean():+.3f} pts | net-of-spread = {res['fade_10s_net_sp'].mean():+.3f} pts"
    )

    # Diagnostic split by pre-shock zeta_proxy_raw (median split — illustrative only on 1 day!)
    med_z = res["zeta_proxy_raw"].median()
    lo = res[res["zeta_proxy_raw"] <= med_z]
    hi = res[res["zeta_proxy_raw"] > med_z]
    print("\n=== Pilot Split by Causal Pre-Shock zeta_proxy (1-day diagnostic only, N=%d vs %d) ===" % (len(lo), len(hi)))
    for label, sub in [("Low  zeta_proxy (underdamped cand.)", lo), ("High zeta_proxy (overdamped cand.)", hi)]:
        print(
            f"  {label}: amp={sub['amp_pts'].mean():.2f} pts | rev_5s={sub['rev_5s'].mean():+.3f} | "
            f"rev_10s={sub['rev_10s'].mean():+.3f} | rev_30s={sub['rev_30s'].mean():+.3f} | "
            f"overshoot={100*sub['overshot'].mean():.0f}% | med_c_dho={sub['c_dho'].median():.2f}"
        )


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/raw/ES_c_0/mbp-10/2026-10-20.dbn.zst")
    run_pilot(target)
