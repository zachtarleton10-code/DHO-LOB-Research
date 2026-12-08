"""Compute formal Table 1 (79-session summary) & referee robustness checks on cached Parquet files.

Robustness checks (strictly zero additional data cost):
  1. Table 1: Total raw events, F_LAST book states, atomic market orders, median spread,
     median 1s vol, median k_sym, median gamma_turn, MO persistence, and shocks/day across 79 sessions.
  2. Day Fixed Effects + Intraday Time-of-Day Fixed Effects (30-min buckets) CR1 date-clustered
     regressions on ES.c.0 (N = 5,438 shocks).
  3. Subsample Regime Stability on ES.c.0: Calm October (Oct 1 - Oct 30, 22 sessions) vs.
     High-Volatility November (Nov 2 - Nov 20, 15 sessions), including gross/net fade PnL,
     permanent impact y(10s)/y(60s), and causal DHO proxy partial t-stats in each regime.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def cluster_mean_se(values: np.ndarray, clusters: np.ndarray) -> tuple[float, float, float]:
    valid = np.isfinite(values)
    v, c = values[valid], clusters[valid]
    n = len(v)
    if n < 2:
        return np.nan, np.nan, np.nan
    mu = float(np.mean(v))
    uniq = np.unique(c)
    G = len(uniq)
    u_g = np.array([np.sum(v[c == g] - mu) for g in uniq], dtype=np.float64)
    var_mu = (G / max(G - 1, 1)) * float(np.sum(u_g**2)) / (n**2)
    se = float(np.sqrt(max(var_mu, 1e-18)))
    return mu, se, mu / se


def cluster_ols(y: np.ndarray, X: np.ndarray, clusters: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    valid = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    yv, Xv, cv = y[valid], X[valid], clusters[valid]
    n, k = Xv.shape
    XtX_inv = np.linalg.pinv(Xv.T @ Xv)
    beta = XtX_inv @ (Xv.T @ yv)
    resid = yv - Xv @ beta
    uniq = np.unique(cv)
    G = len(uniq)
    meat = np.zeros((k, k), dtype=np.float64)
    for g in uniq:
        m = cv == g
        sg = Xv[m].T @ resid[m]
        meat += np.outer(sg, sg)
    scale = (G / max(G - 1, 1)) * ((n - 1) / max(n - k, 1))
    cov = scale * (XtX_inv @ meat @ XtX_inv)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    return beta, se, beta / se


def main() -> None:
    proc = Path("data/processed")
    stats = pd.read_parquet(proc / "session_stats.parquet")
    df = pd.read_parquet(proc / "shocks.parquet")

    print("=" * 95)
    print("TABLE 1: DATASET & MICROSTRUCTURE SUMMARY (79 COMPLETE GLBX.MDP3 mbp-10 RTH SESSIONS)")
    print("=" * 95)
    for sym in ["ZN.c.0", "ES.c.0", "NQ.c.0"]:
        s = stats[stats["symbol"] == sym]
        sh = df[df["symbol"] == sym]
        print(
            f"{sym:<7} | sessions={len(s):2d} ({s['date'].min()}..{s['date'].max()}) | "
            f"raw_events={s['total_rows'].sum():13,d} | f_last={s['f_last_rows'].sum():13,d} | "
            f"atomic_MO={s['n_atomic_mo'].sum():10,d} | shocks={len(sh):5,d} ({len(sh)/len(s):5.1f}/d) | "
            f"med_sp={s['med_spread_ticks'].median():.1f} tk | med_sig1s={s['med_sigma_1s_ticks'].median():.2f} tk | "
            f"med_MO_rho1={s['mo_rho1_sign'].median():+.3f}"
        )
    print(
        f"TOTAL   | sessions={len(stats):2d} | raw_events={stats['total_rows'].sum():13,d} | "
        f"f_last={stats['f_last_rows'].sum():13,d} | atomic_MO={stats['n_atomic_mo'].sum():10,d} | shocks={len(df):5,d}"
    )

    # Prepare ES.c.0 derived columns
    es = df[df["symbol"] == "ES.c.0"].copy().reset_index(drop=True)
    es["rev_10s_ticks"] = es["rev_10s_pts"] / es["tick"]
    es["rev_30s_ticks"] = es["rev_30s_pts"] / es["tick"]
    es["rt_fee_ticks"] = es["rt_fee_pts"] / es["tick"]
    es["net_t0_10s_ticks"] = es["exec_t0_10s_net_sp_pts"] / es["tick"] - es["rt_fee_ticks"]
    es["net_dec_10s_ticks"] = es["exec_dec_10s_net_sp_pts"] / es["tick"] - es["rt_fee_ticks"]

    es["log_k_sym"] = np.log(np.maximum(es["k_sym"], 1e-6))
    es["log_gamma_raw"] = np.log(np.maximum(es["gamma_raw"], 1e-6))
    es["log_gamma_turn"] = np.log(np.maximum(es["gamma_turn"], 1e-6))
    es["log_gamma_ratio"] = np.log(np.maximum(es["gamma_ratio"], 1e-6))
    es["log_m_run"] = np.log(np.maximum(es["m_run"], 1.0))
    es["log_sigma"] = np.log(np.maximum(es["sigma_1s_ticks"], 1e-6))
    es["log_amp"] = np.log(np.maximum(es["amp_ticks"], 1e-6))
    es["log_zeta_turn"] = es["log_gamma_turn"] - 0.5 * es["log_m_run"] - 0.5 * es["log_k_sym"]
    es["log_zeta_ratio"] = es["log_gamma_ratio"] - 0.5 * es["log_m_run"] - 0.5 * es["log_k_sym"]

    # 30-minute intraday ET buckets (09:30..16:00 -> 13 buckets)
    es["tod_bucket"] = ((es["et_mins"] - 570.0) // 30).astype(int)
    day_dummies = pd.get_dummies(es["date"], drop_first=True, dtype=float).to_numpy()
    tod_dummies = pd.get_dummies(es["tod_bucket"], drop_first=True, dtype=float).to_numpy()
    sig_z = ((es["log_sigma"] - es["log_sigma"].mean()) / es["log_sigma"].std()).to_numpy()
    amp_z = ((es["log_amp"] - es["log_amp"].mean()) / es["log_amp"].std()).to_numpy()
    dates = es["date"].to_numpy()
    ones = np.ones(len(es))

    print("\n" + "=" * 95)
    print("ROBUSTNESS 1: DAY + TIME-OF-DAY FIXED EFFECTS (37 DAY FE + 12 TOD FE + VOL + AMP, CR1 SEs)")
    print("=" * 95)
    print(f"{'Causal Proxy':<17} | {'FE rev_10s b(t)':>17} | {'FE y_30s b(t)':>16} | {'FE ovsht_30 b(t)':>17}")
    print("-" * 78)
    for pcol in ["log_k_sym", "log_gamma_raw", "log_gamma_turn", "log_gamma_ratio", "log_m_run", "log_zeta_turn", "log_zeta_ratio"]:
        xz = ((es[pcol] - es[pcol].mean()) / es[pcol].std()).to_numpy()
        X_fe = np.column_stack([ones, xz, sig_z, amp_z, day_dummies, tod_dummies])
        b10, _, t10 = cluster_ols(es["rev_10s_ticks"].to_numpy(), X_fe, dates)
        by, _, ty = cluster_ols(es["y_30s"].to_numpy(), X_fe, dates)
        bo, _, to = cluster_ols(es["overshot_30s"].to_numpy(), X_fe, dates)
        print(f"{pcol:<17} | {b10[1]:+6.3f} ({t10[1]:+6.2f}) | {by[1]:+5.3f} ({ty[1]:+6.2f}) | {bo[1]:+6.3f} ({to[1]:+6.2f})")

    print("\n" + "=" * 95)
    print("ROBUSTNESS 2: CALM OCTOBER (22 DAYS) VS HIGH-VOL NOVEMBER (15 DAYS) SUBSAMPLE SPLIT (ES.c.0)")
    print("=" * 95)
    for label, mask in [
        ("October 2026 (Oct 1 - Oct 30)", (es["date"] < "2026-11-01").to_numpy()),
        ("November 2026 (Nov 2 - Nov 20)", (es["date"] >= "2026-11-01").to_numpy()),
    ]:
        sub = es[mask]
        d_sub = sub["date"].to_numpy()
        g10, _, tg10 = cluster_mean_se(sub["rev_10s_ticks"].to_numpy(), d_sub)
        n10, _, tn10 = cluster_mean_se(sub["net_t0_10s_ticks"].to_numpy(), d_sub)
        nd10, _, tnd10 = cluster_mean_se(sub["net_dec_10s_ticks"].to_numpy(), d_sub)
        y10, _, _ = cluster_mean_se(sub["y_10s"].to_numpy(), d_sub)
        y60, _, _ = cluster_mean_se(sub["y_60s"].to_numpy(), d_sub)

        # Vol+amp controlled t-stats for log_zeta_turn and log_k_sym inside this regime
        o_s = np.ones(len(sub))
        sz = ((sub["log_sigma"] - sub["log_sigma"].mean()) / sub["log_sigma"].std()).to_numpy()
        az = ((sub["log_amp"] - sub["log_amp"].mean()) / sub["log_amp"].std()).to_numpy()
        zt = ((sub["log_zeta_turn"] - sub["log_zeta_turn"].mean()) / sub["log_zeta_turn"].std()).to_numpy()
        ks = ((sub["log_k_sym"] - sub["log_k_sym"].mean()) / sub["log_k_sym"].std()).to_numpy()
        bz, _, tz = cluster_ols(sub["rev_10s_ticks"].to_numpy(), np.column_stack([o_s, zt, sz, az]), d_sub)
        bk, _, tk = cluster_ols(sub["rev_10s_ticks"].to_numpy(), np.column_stack([o_s, ks, sz, az]), d_sub)

        print(f"\n--- {label} ({sub['date'].nunique()} days, N={len(sub):,} shocks) ---")
        print(
            f"  Med sigma_1s={sub['sigma_1s_ticks'].median():.2f} tk | med amp={sub['amp_ticks'].median():.1f} tk | "
            f"med k_sym={sub['k_sym'].median():.1f} cts/tk | med gamma_turn={sub['gamma_turn'].median():.3f}/s"
        )
        print(
            f"  y(10s)={y10:.3f} | y(60s)={y60:.3f} | overshoot_30s={100*sub['overshot_30s'].mean():.1f}%"
        )
        print(
            f"  Gross 10s={g10:+.3f} tk (t={tg10:+.2f}) | Net t0->10s={n10:+.3f} tk (t={tn10:+.2f}) | "
            f"Net decel->10s={nd10:+.3f} tk (t={tnd10:+.2f})"
        )
        print(
            f"  Vol+Amp controlled rev_10s: log_zeta_turn b={bz[1]:+.3f} (t={tz[1]:+.2f}) | "
            f"log_k_sym b={bk[1]:+.3f} (t={tk[1]:+.2f})"
        )

    # Also check sub-second sweeps Oct vs Nov subsample stability
    sw = pd.read_parquet(proc / "subsecond_sweeps.parquet")
    print("\n--- Sub-Second Passive Maker (STEP_IN 1ms & JOIN_BBO 1ms) Oct vs Nov Split ---")
    for label, mask in [
        ("October 2026", (sw["date"] < "2026-11-01").to_numpy()),
        ("November 2026", (sw["date"] >= "2026-11-01").to_numpy()),
    ]:
        sub = sw[mask]
        for cfg in ["step_in_1ms", "join_bbo_1ms"]:
            fil = sub[f"{cfg}_filled"].to_numpy() == 1.0
            p10, _, t10 = cluster_mean_se(sub.loc[fil, f"{cfg}_pnl_10s_tk"].to_numpy(), sub.loc[fil, "date"].to_numpy())
            print(f"  {label:<14} {cfg:<13} (N_sweeps={len(sub):5,d}, fills={fil.sum():5,d}): PnL 10s={p10:+.3f} tk (t={t10:+.2f})")


if __name__ == "__main__":
    main()
