"""Refined pilot DHO analysis (v2) testing improved causal proxies on a single RTH session.

Refinements over pilot_dho.py:
1. Event-time trade-flow persistence m_hat:
   - Collapses simultaneous CME fills sharing the same ts_event into atomic market orders.
   - Measures market-order sign autocorrelation (rho1_sign) and mean same-sign run length.
2. Activity-normalized quote replenishment gamma_hat:
   - gamma_raw   : top-3 passive Add volume / sec
   - gamma_turn  : (top-3 Add volume / sec) / (standing top-3 depth)  [units: s^-1]
   - gamma_ratio : top-3 Add volume / (top-3 Cancel + Trade volume)   [dimensionless resilience]
3. Confounding controls:
   - Partial OLS regressions of post-shock reversion (y_10s, rev_10s) on each causal proxy
     controlling for pre-shock volatility (sigma_1s) and shock amplitude (amp_pts).
4. Tercile ensemble DHO vs 1st-order exponential fits (avoiding single-event NLS overfitting).
"""

from __future__ import annotations

import sys
from pathlib import Path

import databento as db
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import spearmanr

TICK_SIZE = 0.25
GRID_NS = 100_000_000  # 100 ms


def load_session_data(path: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Stream mbp-10 into:
    - df: 100ms grid of F_LAST book states + flow accumulators
    - mo_ts_ns, mo_sign, mo_vol: atomic market-order event stream (grouped by ts_event)
    """
    store = db.DBNStore.from_file(path)

    grid_start_ns: int | None = None
    n_bins = 234_600
    bid0 = ask0 = k_bid = k_ask = depth_top3 = None
    add_sz_top3 = cancel_sz_top3 = trade_vol = None

    # Accumulate raw trade events (small: ~350k rows/day -> ~8 MB total)
    tr_ts_list: list[np.ndarray] = []
    tr_svol_list: list[np.ndarray] = []

    for chunk in store.to_df(count=500_000):
        ts_ns = chunk.index.view("int64")
        if grid_start_ns is None:
            grid_start_ns = int((ts_ns[0] // 1_000_000_000) * 1_000_000_000)
            bid0 = np.full(n_bins, np.nan, dtype=np.float64)
            ask0 = np.full(n_bins, np.nan, dtype=np.float64)
            k_bid = np.full(n_bins, np.nan, dtype=np.float64)
            k_ask = np.full(n_bins, np.nan, dtype=np.float64)
            depth_top3 = np.full(n_bins, np.nan, dtype=np.float64)
            add_sz_top3 = np.zeros(n_bins, dtype=np.float64)
            cancel_sz_top3 = np.zeros(n_bins, dtype=np.float64)
            trade_vol = np.zeros(n_bins, dtype=np.float64)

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
            np.add.at(trade_vol, bins_r[is_tr], size[is_tr])
            sgn = np.where(side[is_tr] == "B", 1.0, np.where(side[is_tr] == "A", -1.0, 0.0))
            valid_t = sgn != 0.0
            if valid_t.any():
                tr_ts_list.append(ts_r[is_tr][valid_t])
                tr_svol_list.append(sgn[valid_t] * size[is_tr][valid_t])

        is_last = (flags & int(db.RecordFlags.F_LAST)) != 0
        if is_last.any():
            bl = bins_r[is_last]
            rev_idx = len(bl) - 1 - np.unique(bl[::-1], return_index=True)[1]
            uniq_bins = bl[rev_idx]
            idx_in_chunk = np.flatnonzero(in_range)[is_last][rev_idx]

            b0_v = chunk["bid_px_00"].to_numpy()[idx_in_chunk]
            a0_v = chunk["ask_px_00"].to_numpy()[idx_in_chunk]
            b4_v = chunk["bid_px_04"].to_numpy()[idx_in_chunk]
            a4_v = chunk["ask_px_04"].to_numpy()[idx_in_chunk]

            b_vol5 = sum(chunk[f"bid_sz_0{i}"].to_numpy()[idx_in_chunk] for i in range(5))
            a_vol5 = sum(chunk[f"ask_sz_0{i}"].to_numpy()[idx_in_chunk] for i in range(5))
            d_top3 = sum(
                chunk[f"bid_sz_0{i}"].to_numpy()[idx_in_chunk] + chunk[f"ask_sz_0{i}"].to_numpy()[idx_in_chunk]
                for i in range(3)
            )
            b_span = np.maximum(b0_v - b4_v, TICK_SIZE) + TICK_SIZE
            a_span = np.maximum(a4_v - a0_v, TICK_SIZE) + TICK_SIZE

            bid0[uniq_bins] = b0_v
            ask0[uniq_bins] = a0_v
            k_bid[uniq_bins] = b_vol5 / b_span
            k_ask[uniq_bins] = a_vol5 / a_span
            depth_top3[uniq_bins] = d_top3

    end_bin = int(np.flatnonzero(np.isfinite(bid0))[-1]) + 1
    ts_index = pd.to_datetime(grid_start_ns + np.arange(end_bin) * GRID_NS, utc=True)
    df = pd.DataFrame(
        {
            "bid0": bid0[:end_bin],
            "ask0": ask0[:end_bin],
            "k_bid": k_bid[:end_bin],
            "k_ask": k_ask[:end_bin],
            "depth_top3": depth_top3[:end_bin],
            "add_sz_top3": add_sz_top3[:end_bin],
            "cancel_sz_top3": cancel_sz_top3[:end_bin],
            "trade_vol": trade_vol[:end_bin],
        },
        index=ts_index,
    )
    for c in ["bid0", "ask0", "k_bid", "k_ask", "depth_top3"]:
        df[c] = df[c].ffill()
    df["mid"] = 0.5 * (df["bid0"] + df["ask0"])
    df["spread"] = df["ask0"] - df["bid0"]
    df["k_sym"] = 0.5 * (df["k_bid"] + df["k_ask"])

    # Collapse fills sharing identical ts_event into atomic market orders
    all_ts = np.concatenate(tr_ts_list)
    all_sv = np.concatenate(tr_svol_list)
    # Identify boundaries where ts_event changes
    new_mo = np.empty(len(all_ts), dtype=bool)
    new_mo[0] = True
    new_mo[1:] = all_ts[1:] != all_ts[:-1]
    starts = np.flatnonzero(new_mo)
    mo_ts = all_ts[starts]
    mo_svol = np.add.reduceat(all_sv, starts)
    nz = mo_svol != 0.0
    mo_ts = mo_ts[nz]
    mo_svol = mo_svol[nz]
    mo_sign = np.sign(mo_svol)
    return df, mo_ts, mo_sign, np.abs(mo_svol)


def event_time_persistence(signs: np.ndarray) -> tuple[float, float]:
    """Return (lag-1 sign autocorr, mean same-sign run length) for a sequence of +/-1 signs."""
    n = len(signs)
    if n < 5:
        return 0.0, 1.0
    # Mean run length
    changes = np.sum(signs[1:] != signs[:-1])
    mean_run = float(n / (changes + 1))
    # Lag-1 autocorrelation
    s0, s1 = signs[:-1], signs[1:]
    if np.std(s0) > 0 and np.std(s1) > 0:
        rho1 = float(np.corrcoef(s0, s1)[0, 1])
    else:
        rho1 = 0.0
    return rho1, mean_run


def fit_ensemble_dho(tau: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Fit ensemble trajectory to 1st-order exponential vs damped harmonic oscillator."""
    def res_exp(p: np.ndarray) -> np.ndarray:
        c, lam = p
        return (c + (1.0 - c) * np.exp(-lam * tau)) - y

    fe = least_squares(res_exp, x0=[0.8, 0.3], bounds=([-1.0, 1e-3], [2.5, 20.0]))
    rmse_exp = float(np.sqrt(np.mean(fe.fun**2)))

    def eval_dho(c: float, w0: float, zeta: float, v0: float) -> np.ndarray:
        A = 1.0 - c
        if abs(zeta - 1.0) < 1e-4:
            return c + np.exp(-w0 * tau) * (A + (v0 + w0 * A) * tau)
        elif zeta < 1.0:
            wd = w0 * np.sqrt(1.0 - zeta**2)
            B = (v0 + zeta * w0 * A) / wd
            return c + np.exp(-zeta * w0 * tau) * (A * np.cos(wd * tau) + B * np.sin(wd * tau))
        else:
            al = w0 * np.sqrt(zeta**2 - 1.0)
            B = (v0 + zeta * w0 * A) / al
            return c + np.exp(-zeta * w0 * tau) * (A * np.cosh(al * tau) + B * np.sinh(al * tau))

    best = None
    for z0 in [0.25, 0.6, 1.2, 2.5]:
        for w0_init in [0.2, 0.8]:
            f = least_squares(
                lambda p: eval_dho(*p) - y,
                x0=[float(fe.x[0]), w0_init, z0, 0.0],
                bounds=([-1.0, 0.03, 0.05, -2.0], [2.5, 10.0, 10.0, 2.0]),
                max_nfev=600,
            )
            if best is None or f.cost < best.cost:
                best = f
    rmse_dho = float(np.sqrt(np.mean(best.fun**2)))
    c_d, w0_d, z_d, v0_d = best.x
    return {
        "c_exp": float(fe.x[0]),
        "lam_exp": float(fe.x[1]),
        "rmse_exp": rmse_exp,
        "c_dho": float(c_d),
        "omega0": float(w0_d),
        "zeta": float(z_d),
        "v0": float(v0_d),
        "rmse_dho": rmse_dho,
    }


def ols_tstat(y: np.ndarray, X: np.ndarray, col_idx: int) -> tuple[float, float]:
    """Simple OLS beta and t-stat for column col_idx (X should include intercept)."""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    n, k = X.shape
    s2 = float(np.sum(resid**2) / max(n - k, 1))
    cov = s2 * np.linalg.pinv(X.T @ X)
    se = float(np.sqrt(max(cov[col_idx, col_idx], 1e-18)))
    return float(beta[col_idx]), float(beta[col_idx] / se)


def run_v2(path: Path) -> None:
    df, mo_ts, mo_sign, mo_vol = load_session_data(path)
    print(f"Loaded {path.name}: {len(df):,} 100ms bins | {len(mo_ts):,} atomic market orders")

    # Session-wide market-order sign persistence sanity check
    r_all, run_all = event_time_persistence(mo_sign)
    print(f"Session-wide atomic MO persistence: lag-1 sign autocorr = {r_all:+.4f}, mean run len = {run_all:.2f}")

    df_1s = df.iloc[::10]
    ret_1s = df_1s["mid"].diff()
    sigma_1s = np.sqrt((ret_1s**2).rolling(300, min_periods=120).mean()).shift(1)
    z_1s = ret_1s / sigma_1s

    ts_1s = df_1s.index
    t_sec = (ts_1s - ts_1s[0]).total_seconds().to_numpy()
    eligible = (t_sec >= 300) & (t_sec <= 23400 - 300) & ~((t_sec >= 1740) & (t_sec <= 2100)) & np.isfinite(z_1s.to_numpy())

    cand = np.flatnonzero(eligible & (np.abs(z_1s.to_numpy()) > 3.0) & (np.abs(ret_1s.to_numpy()) >= 1.0))
    shock_secs: list[int] = []
    last_s = -999
    for idx in cand:
        if idx - last_s >= 30:
            shock_secs.append(int(idx))
            last_s = int(idx)

    mid = df["mid"].to_numpy()
    k_sym_arr = df["k_sym"].to_numpy()
    k_bid_arr = df["k_bid"].to_numpy()
    k_ask_arr = df["k_ask"].to_numpy()
    d3_arr = df["depth_top3"].to_numpy()
    add_arr = df["add_sz_top3"].to_numpy()
    can_arr = df["cancel_sz_top3"].to_numpy()
    trv_arr = df["trade_vol"].to_numpy()
    grid_ns = df.index.view("int64")

    tau = np.arange(0, 301) * 0.1
    rows = []
    trajs = []

    for s_idx in shock_secs:
        b0 = s_idx * 10
        if b0 < 310 or b0 + 301 >= len(df):
            continue
        p_pre = mid[b0 - 10]
        p_0 = mid[b0]
        dp = p_0 - p_pre
        sgn = 1.0 if dp > 0 else -1.0
        amp = abs(dp)

        # Strictly causal pre-shock window [t0 - 31s, t0 - 1s)
        t_win_start = grid_ns[b0 - 310]
        t_win_end = grid_ns[b0 - 10]
        i0 = int(np.searchsorted(mo_ts, t_win_start, side="left"))
        i1 = int(np.searchsorted(mo_ts, t_win_end, side="left"))
        rho1_sign, mean_run = event_time_persistence(mo_sign[i0:i1])
        n_mo_pre = i1 - i0

        k_sym = float(np.nanmean(k_sym_arr[b0 - 110 : b0 - 10]))
        k_hit = float(np.nanmean(k_ask_arr[b0 - 110 : b0 - 10] if sgn > 0 else k_bid_arr[b0 - 110 : b0 - 10]))
        d3_mean = float(np.nanmean(d3_arr[b0 - 310 : b0 - 10]))

        add_sum = float(add_arr[b0 - 310 : b0 - 10].sum())
        can_sum = float(can_arr[b0 - 310 : b0 - 10].sum())
        trv_sum = float(trv_arr[b0 - 310 : b0 - 10].sum())

        gamma_raw = add_sum / 30.0
        gamma_turn = gamma_raw / max(d3_mean, 1.0)
        gamma_ratio = add_sum / max(can_sum + trv_sum, 1.0)
        m_run = mean_run
        m_rho = 1.0 / max(1.0 - np.clip(rho1_sign, -0.5, 0.90), 0.1)

        path_p = mid[b0 : b0 + 301]
        y = sgn * (path_p - p_pre) / amp
        trajs.append(y)

        rows.append(
            {
                "sigma_1s": float(sigma_1s.iloc[s_idx]),
                "amp_pts": amp,
                "n_mo_pre": n_mo_pre,
                "k_sym": k_sym,
                "k_hit": k_hit,
                "gamma_raw": gamma_raw,
                "gamma_turn": gamma_turn,
                "gamma_ratio": gamma_ratio,
                "rho1_sign": rho1_sign,
                "m_run": m_run,
                "m_rho": m_rho,
                "zeta_raw": gamma_raw / (2.0 * np.sqrt(max(m_run * k_sym, 1e-9))),
                "zeta_turn": gamma_turn / (2.0 * np.sqrt(max(m_run * k_sym, 1e-9))),
                "zeta_ratio": gamma_ratio / (2.0 * np.sqrt(max(m_run * k_sym, 1e-9))),
                "rev_5s": -sgn * (path_p[50] - p_0),
                "rev_10s": -sgn * (path_p[100] - p_0),
                "rev_30s": -sgn * (path_p[300] - p_0),
                "y_10s": float(y[100]),
                "overshot": float(np.min(y) < 0.0),
            }
        )

    res = pd.DataFrame(rows)
    trajs_arr = np.vstack(trajs)

    print(f"\n=== Refined Pre-Shock Proxy Distributions (N = {len(res)}) ===")
    for col in ["k_sym", "gamma_raw", "gamma_turn", "gamma_ratio", "rho1_sign", "m_run", "n_mo_pre"]:
        s = res[col]
        print(f"  {col:<12}: median={s.median():8.3f} | IQR=[{s.quantile(0.25):8.3f}, {s.quantile(0.75):8.3f}] | corr(sigma_1s)={s.corr(res['sigma_1s']):+.2f}")

    # Build z-scored dimensionless log-zeta composite: log(zeta) = log(gamma) - 0.5*log(m) - 0.5*log(k)
    def zscore(s: pd.Series) -> pd.Series:
        return (s - s.mean()) / (s.std() + 1e-12)

    res["log_zeta_turn"] = zscore(np.log(res["gamma_turn"])) - 0.5 * zscore(np.log(res["m_run"])) - 0.5 * zscore(np.log(res["k_sym"]))
    res["log_zeta_ratio"] = zscore(np.log(res["gamma_ratio"])) - 0.5 * zscore(np.log(res["m_run"])) - 0.5 * zscore(np.log(res["k_sym"]))

    print("\n=== Univariate & Vol/Amp-Controlled Predictiveness for 10s Reversion (rev_10s, pts) ===")
    print(f"{'Proxy':<16} {'Spearman r':>11} {'p-val':>8} | {'Partial t (ctrl sig+amp)':>24} {'Corr w/ sig_1s':>15}")
    print("-" * 82)
    y_target = res["rev_10s"].to_numpy()
    sig_z = zscore(res["sigma_1s"]).to_numpy()
    amp_z = zscore(res["amp_pts"]).to_numpy()
    for col in [
        "k_sym", "k_hit", "gamma_raw", "gamma_turn", "gamma_ratio",
        "rho1_sign", "m_run", "zeta_raw", "log_zeta_turn", "log_zeta_ratio",
    ]:
        x_raw = res[col].to_numpy()
        r_sp, p_sp = spearmanr(x_raw, y_target)
        X = np.column_stack([np.ones(len(res)), zscore(res[col]).to_numpy(), sig_z, amp_z])
        _, t_val = ols_tstat(y_target, X, 1)
        c_sig = float(res[col].corr(res["sigma_1s"]))
        print(f"{col:<16} {r_sp:>+11.3f} {p_sp:>8.3f} | {t_val:>+24.2f} {c_sig:>+15.2f}")

    print("\n=== Tercile Ensemble DHO Fits by log_zeta_turn (1-day diagnostic, N=30/tercile) ===")
    q_labels = pd.qcut(res["log_zeta_turn"], 3, labels=["T1 Low zeta", "T2 Mid zeta", "T3 High zeta"])
    for lbl in ["T1 Low zeta", "T2 Mid zeta", "T3 High zeta"]:
        mask = (q_labels == lbl).to_numpy()
        sub = res[mask]
        mean_y = trajs_arr[mask].mean(axis=0)
        ef = fit_ensemble_dho(tau, mean_y)
        print(
            f"  {lbl:<13} (n={mask.sum():2d}): rev_10s={sub['rev_10s'].mean():+.3f} pts | overshoot={100*sub['overshot'].mean():4.0f}% | "
            f"y(10s)={mean_y[100]:.3f} | DHO(c={ef['c_dho']:.2f}, w0={ef['omega0']:.2f}, z={ef['zeta']:.2f}, RMSE={ef['rmse_dho']:.3f} vs Exp {ef['rmse_exp']:.3f})"
        )


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/raw/ES_c_0/mbp-10/2026-10-20.dbn.zst")
    run_v2(target)
