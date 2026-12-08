"""Full 79-session empirical DHO-LOB relaxation study & OOS falsification test suite.

Reads cached outputs from data/processed/ (created by extract_all_shocks.py):
  - shocks.parquet
  - trajectories_100ms.npz
  - session_stats.parquet

Outputs:
  - Comprehensive console report (Parts A, B, C, D)
  - Publication-grade matplotlib figures in figures/
  - Summary JSON in data/processed/study_summary.json
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import t as student_t


def cluster_mean_se(values: np.ndarray, clusters: np.ndarray) -> tuple[float, float, float]:
    """Mean, cluster-robust SE (by date), and t-stat for a 1D outcome."""
    valid = np.isfinite(values)
    v = values[valid]
    c = clusters[valid]
    n = len(v)
    if n < 2:
        return float(np.nan), float(np.nan), float(np.nan)
    mu = float(np.mean(v))
    uniq = np.unique(c)
    G = len(uniq)
    if G < 2:
        se = float(np.std(v, ddof=1) / np.sqrt(n))
        return mu, se, mu / max(se, 1e-12)
    # Cluster sum of demeaned residuals
    u_g = np.array([np.sum(v[c == g] - mu) for g in uniq], dtype=np.float64)
    # Finite-cluster correction G/(G-1)
    var_mu = (G / (G - 1)) * float(np.sum(u_g**2)) / (n**2)
    se = float(np.sqrt(max(var_mu, 1e-18)))
    return mu, se, mu / se


def cluster_ols(y: np.ndarray, X: np.ndarray, clusters: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """OLS with Liang-Zeger / CR1 cluster-robust standard errors (clustered by date)."""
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
    # CR1 finite-sample adjustment
    scale = (G / max(G - 1, 1)) * ((n - 1) / max(n - k, 1))
    cov = scale * (XtX_inv @ meat @ XtX_inv)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    tstat = beta / se
    return beta, se, tstat


def dho_curve(tau: np.ndarray, c: float, w0: float, zeta: float, v0: float) -> np.ndarray:
    A = 1.0 - c
    if abs(zeta - 1.0) < 1e-4:
        return c + np.exp(-w0 * tau) * (A + (v0 + w0 * A) * tau)
    elif zeta < 1.0:
        wd = w0 * np.sqrt(1.0 - zeta**2)
        B = (v0 + zeta * w0 * A) / wd
        return c + np.exp(-zeta * w0 * tau) * (A * np.cos(wd * tau) + B * np.sin(wd * tau))
    else:
        al = w0 * np.sqrt(zeta**2 - 1.0)
        # Stable decaying-exponential form: avoids cosh/sinh overflow for large zeta*w0*tau
        r1 = zeta * w0 - al  # slow decay rate (> 0)
        r2 = zeta * w0 + al  # fast decay rate (> 0)
        c1 = 0.5 * (A + (v0 + zeta * w0 * A) / al)
        c2 = 0.5 * (A - (v0 + zeta * w0 * A) / al)
        return c + c1 * np.exp(-r1 * tau) + c2 * np.exp(-r2 * tau)


def fit_ensemble_models(tau: np.ndarray, y: np.ndarray, c_anchor: float | None = None) -> dict[str, float]:
    """Fit 1st-order exponential (Obizhaeva-Wang) vs 2nd-order DHO on an ensemble mean path.
    If c_anchor is provided, also reports anchored fits where permanent shift c is fixed at y(60s..120s).
    """
    n = len(tau)

    # 1) Unconstrained 1st-order exponential: c + (1-c)*exp(-lam*tau)  (k=2)
    fe = least_squares(
        lambda p: (p[0] + (1.0 - p[0]) * np.exp(-p[1] * tau)) - y,
        x0=[float(y[-1]), 0.3],
        bounds=([-0.5, 1e-3], [2.0, 20.0]),
    )
    rss_exp = float(np.sum(fe.fun**2))
    rmse_exp = float(np.sqrt(rss_exp / n))
    bic_exp = n * np.log(max(rss_exp / n, 1e-18)) + 2 * np.log(n)

    # 2) Unconstrained 2nd-order DHO: (c, w0, zeta, v0)  (k=4)
    best = None
    for z0 in [0.25, 0.7, 1.3, 2.5]:
        for w0_init in [0.15, 0.6, 1.5]:
            f = least_squares(
                lambda p: dho_curve(tau, *p) - y,
                x0=[float(y[-1]), w0_init, z0, 0.0],
                bounds=([-0.5, 0.02, 0.05, -2.0], [2.0, 15.0, 10.0, 2.0]),
                max_nfev=600,
            )
            if best is None or f.cost < best.cost:
                best = f
    rss_dho = float(np.sum(best.fun**2))
    rmse_dho = float(np.sqrt(rss_dho / n))
    bic_dho = n * np.log(max(rss_dho / n, 1e-18)) + 4 * np.log(n)

    out = {
        "c_exp": float(fe.x[0]),
        "lam_exp": float(fe.x[1]),
        "rmse_exp": rmse_exp,
        "bic_exp": float(bic_exp),
        "c_dho": float(best.x[0]),
        "w0_dho": float(best.x[1]),
        "zeta_dho": float(best.x[2]),
        "v0_dho": float(best.x[3]),
        "rmse_dho": rmse_dho,
        "bic_dho": float(bic_dho),
        "delta_bic_dho_minus_exp": float(bic_dho - bic_exp),
    }

    if c_anchor is not None:
        fe_a = least_squares(
            lambda p: (c_anchor + (1.0 - c_anchor) * np.exp(-p[0] * tau)) - y,
            x0=[0.3],
            bounds=([1e-3], [20.0]),
        )
        best_a = None
        for z0 in [0.25, 0.7, 1.3, 2.5]:
            for w0_init in [0.15, 0.6, 1.5]:
                fa = least_squares(
                    lambda p: dho_curve(tau, c_anchor, p[0], p[1], p[2]) - y,
                    x0=[w0_init, z0, 0.0],
                    bounds=([0.02, 0.05, -2.0], [15.0, 10.0, 2.0]),
                    max_nfev=600,
                )
                if best_a is None or fa.cost < best_a.cost:
                    best_a = fa
        out.update(
            {
                "c_anchor": float(c_anchor),
                "anch_lam_exp": float(fe_a.x[0]),
                "anch_rmse_exp": float(np.sqrt(np.mean(fe_a.fun**2))),
                "anch_w0_dho": float(best_a.x[0]),
                "anch_zeta_dho": float(best_a.x[1]),
                "anch_v0_dho": float(best_a.x[2]),
                "anch_rmse_dho": float(np.sqrt(np.mean(best_a.fun**2))),
            }
        )
    return out


def add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for h in [1, 2, 5, 10, 20, 30, 60, 120]:
        df[f"rev_{h}s_ticks"] = df[f"rev_{h}s_pts"] / df["tick"]
    df["exec_t0_5s_net_sp_ticks"] = df["exec_t0_5s_net_sp_pts"] / df["tick"]
    df["exec_t0_10s_net_sp_ticks"] = df["exec_t0_10s_net_sp_pts"] / df["tick"]
    df["exec_t0_30s_net_sp_ticks"] = df["exec_t0_30s_net_sp_pts"] / df["tick"]
    df["exec_dec_5s_net_sp_ticks"] = df["exec_dec_5s_net_sp_pts"] / df["tick"]
    df["exec_dec_10s_net_sp_ticks"] = df["exec_dec_10s_net_sp_pts"] / df["tick"]
    df["exec_dec_30s_net_sp_ticks"] = df["exec_dec_30s_net_sp_pts"] / df["tick"]
    df["gross_dec_10s_ticks"] = df["gross_dec_10s_pts"] / df["tick"]
    df["gross_dec_30s_ticks"] = df["gross_dec_30s_pts"] / df["tick"]
    df["rt_fee_ticks"] = df["rt_fee_pts"] / df["tick"]

    # Net of BOTH actual spread AND realistic CME round-trip fee
    for col in ["exec_t0_5s", "exec_t0_10s", "exec_t0_30s", "exec_dec_5s", "exec_dec_10s", "exec_dec_30s"]:
        df[f"{col}_net_all_ticks"] = df[f"{col}_net_sp_ticks"] - df["rt_fee_ticks"]
        df[f"{col}_net_all_usd"] = (df[f"{col}_net_sp_pts"] - df["rt_fee_pts"]) * df["point_value"]

    # Strictly causal log proxies (raw physical scale)
    df["log_k_sym"] = np.log(np.maximum(df["k_sym"], 1e-6))
    df["log_k_hit"] = np.log(np.maximum(df["k_hit"], 1e-6))
    df["log_gamma_raw"] = np.log(np.maximum(df["gamma_raw"], 1e-6))
    df["log_gamma_turn"] = np.log(np.maximum(df["gamma_turn"], 1e-6))
    df["log_gamma_ratio"] = np.log(np.maximum(df["gamma_ratio"], 1e-6))
    df["log_m_run"] = np.log(np.maximum(df["m_run"], 1.0))
    df["log_sigma"] = np.log(np.maximum(df["sigma_1s_ticks"], 1e-6))
    df["log_amp"] = np.log(np.maximum(df["amp_ticks"], 1e-6))

    # Exact DHO formula in log space: log(zeta) = log(gamma) - 0.5*log(m) - 0.5*log(k) + const
    df["log_zeta_raw"] = df["log_gamma_raw"] - 0.5 * df["log_m_run"] - 0.5 * df["log_k_sym"]
    df["log_zeta_turn"] = df["log_gamma_turn"] - 0.5 * df["log_m_run"] - 0.5 * df["log_k_sym"]
    df["log_zeta_ratio"] = df["log_gamma_ratio"] - 0.5 * df["log_m_run"] - 0.5 * df["log_k_sym"]
    return df


def main() -> None:
    proc = Path("data/processed")
    fig_dir = Path("figures")
    fig_dir.mkdir(exist_ok=True)

    df = add_derived_columns(pd.read_parquet(proc / "shocks.parquet"))
    stats = pd.read_parquet(proc / "session_stats.parquet")
    npz = np.load(proc / "trajectories_100ms.npz")
    Y = npz["Y"]  # (N, 1201)
    tau_full = np.arange(Y.shape[1]) * 0.1
    tau_30 = tau_full[:301]

    summary: dict = {}

    print("=" * 95)
    print("PART A: CROSS-ASSET MICROSTRUCTURE & UNCONDITIONAL POST-SHOCK RELAXATION (79 SESSIONS)")
    print("=" * 95)

    cross_asset_curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for sym in ["ZN.c.0", "ES.c.0", "NQ.c.0"]:
        m = (df["symbol"] == sym).to_numpy()
        sub = df[m]
        Ys = Y[m]
        dates = sub["date"].to_numpy()
        mean_y = Ys.mean(axis=0)
        # Day-clustered SE band on y(tau) at key horizons
        c_anchor = float(np.mean(mean_y[600:1201]))  # avg 60s..120s permanent shift
        fit30 = fit_ensemble_models(tau_30, mean_y[:301], c_anchor=c_anchor)
        cross_asset_curves[sym] = (mean_y, Ys)

        print(f"\n--- {sym} (N={len(sub):,} shocks across {sub['date'].nunique()} sessions) ---")
        print(
            f"  Pre-shock medians: k_sym={sub['k_sym'].median():.1f} cts/tk | "
            f"gamma_turn={sub['gamma_turn'].median():.3f}/s | gamma_ratio={sub['gamma_ratio'].median():.3f} | "
            f"rho1={sub['rho1_sign'].median():+.3f} (run={sub['m_run'].median():.2f}) | "
            f"spread_t0={sub['spread_t0_ticks'].median():.1f} tk | amp={sub['amp_ticks'].median():.1f} tk"
        )
        pts_str = []
        for s_h in [0.5, 1, 2, 5, 10, 30, 60, 120]:
            idx = int(s_h * 10)
            mu_h, se_h, _ = cluster_mean_se(Ys[:, idx], dates)
            pts_str.append(f"{s_h}s:{mu_h:.3f}±{se_h:.3f}")
        print("  Mean y(tau) [1=shock, 0=full revert]: " + " | ".join(pts_str))

        r5, se5, t5 = cluster_mean_se(sub["rev_5s_ticks"].to_numpy(), dates)
        r10, se10, t10 = cluster_mean_se(sub["rev_10s_ticks"].to_numpy(), dates)
        r30, se30, t30 = cluster_mean_se(sub["rev_30s_ticks"].to_numpy(), dates)
        n10, sen10, tn10 = cluster_mean_se(sub["exec_t0_10s_net_all_ticks"].to_numpy(), dates)
        nd10, send10, tnd10 = cluster_mean_se(sub["exec_dec_10s_net_all_ticks"].to_numpy(), dates)
        print(
            f"  Unconditional fade (ticks): gross 5s={r5:+.3f}(t={t5:+.2f}), "
            f"10s={r10:+.3f}(t={t10:+.2f}), 30s={r30:+.3f}(t={t30:+.2f}) | "
            f"overshoot_30s={100*sub['overshot_30s'].mean():.1f}%"
        )
        print(
            f"  Unconditional NET (spread+fee, ticks): t0->10s={n10:+.3f}(t={tn10:+.2f}) | "
            f"decel->10s={nd10:+.3f}(t={tnd10:+.2f})"
        )
        print(
            f"  Ensemble 0-30s fit: Exp(c={fit30['c_exp']:.3f}, lam={fit30['lam_exp']:.3f}, RMSE={fit30['rmse_exp']:.4f}) vs "
            f"DHO(c={fit30['c_dho']:.3f}, w0={fit30['w0_dho']:.3f}, zeta={fit30['zeta_dho']:.3f}, RMSE={fit30['rmse_dho']:.4f}, "
            f"dBIC={fit30['delta_bic_dho_minus_exp']:+.1f})"
        )
        print(
            f"  Anchored (c_60-120={c_anchor:.3f}): Exp(lam={fit30['anch_lam_exp']:.3f}, RMSE={fit30['anch_rmse_exp']:.4f}) vs "
            f"DHO(w0={fit30['anch_w0_dho']:.3f}, zeta={fit30['anch_zeta_dho']:.3f}, RMSE={fit30['anch_rmse_dho']:.4f})"
        )
        summary[f"cross_{sym}"] = {
            "n_shocks": int(len(sub)),
            "n_sessions": int(sub["date"].nunique()),
            "y_10s": float(mean_y[100]),
            "y_30s": float(mean_y[300]),
            "y_60s": float(mean_y[600]),
            "y_120s": float(mean_y[1200]),
            "rev_10s_ticks": r10,
            "rev_10s_t": t10,
            "net_t0_10s_ticks": n10,
            "net_dec_10s_ticks": nd10,
            "overshoot_30s": float(sub["overshot_30s"].mean()),
            "fit30": fit30,
        }

    # =========================================================================
    # PART B: CAUSAL PROXY REGRESSIONS & QUINTILE STRATIFICATION (FALSIFICATION #1)
    # =========================================================================
    print("\n" + "=" * 95)
    print("PART B: CAUSAL PROXY PREDICTIVENESS (DAY-CLUSTERED SEs) — FALSIFICATION CRITERION #1")
    print("=" * 95)

    proxies = [
        "log_k_sym",
        "log_k_hit",
        "log_gamma_raw",
        "log_gamma_turn",
        "log_gamma_ratio",
        "rho1_sign",
        "log_m_run",
        "log_zeta_raw",
        "log_zeta_turn",
        "log_zeta_ratio",
    ]

    for sym in ["ES.c.0", "NQ.c.0", "ZN.c.0"]:
        sub = df[df["symbol"] == sym].copy()
        dates = sub["date"].to_numpy()
        print(f"\n--- {sym} (N={len(sub):,}, {sub['date'].nunique()} date clusters): Predicting Reversion & Overshoot ---")
        print(
            f"{'Causal Proxy':<17} | {'Univ rev10s b(t)':>18} | {'Ctrl rev10s b(t)':>18} | "
            f"{'Ctrl y30s b(t)':>16} | {'Ctrl ovsht30 b(t)':>17} | {'r(sig)':>7}"
        )
        print("-" * 106)

        sig_z = (sub["log_sigma"] - sub["log_sigma"].mean()) / (sub["log_sigma"].std() + 1e-12)
        amp_z = (sub["log_amp"] - sub["log_amp"].mean()) / (sub["log_amp"].std() + 1e-12)
        ones = np.ones(len(sub))

        for pcol in proxies:
            xz = ((sub[pcol] - sub[pcol].mean()) / (sub[pcol].std() + 1e-12)).to_numpy()
            X_u = np.column_stack([ones, xz])
            X_c = np.column_stack([ones, xz, sig_z.to_numpy(), amp_z.to_numpy()])

            bu, _, tu = cluster_ols(sub["rev_10s_ticks"].to_numpy(), X_u, dates)
            bc, _, tc = cluster_ols(sub["rev_10s_ticks"].to_numpy(), X_c, dates)
            by, _, ty = cluster_ols(sub["y_30s"].to_numpy(), X_c, dates)
            bo, _, to = cluster_ols(sub["overshot_30s"].to_numpy(), X_c, dates)
            r_sig = float(sub[pcol].corr(sub["log_sigma"]))
            print(
                f"{pcol:<17} | {bu[1]:+6.3f} ({tu[1]:+6.2f}) | {bc[1]:+6.3f} ({tc[1]:+6.2f}) | "
                f"{by[1]:+5.3f} ({ty[1]:+6.2f}) | {bo[1]:+6.3f} ({to[1]:+6.2f}) | {r_sig:+7.2f}"
            )

    # Quintile stratification on ES.c.0 (5,438 shocks -> ~1,088/quintile!)
    es_mask = (df["symbol"] == "ES.c.0").to_numpy()
    es = df[es_mask].copy().reset_index(drop=True)
    Y_es = Y[es_mask]
    dates_es = es["date"].to_numpy()

    # Volatility-residualized log_zeta_turn (strictly causal per-day or full-sample diagnostic;
    # in Part D we do strictly causal expanding-window residualization!)
    X_vol = np.column_stack([np.ones(len(es)), es["log_sigma"].to_numpy()])
    b_v = np.linalg.lstsq(X_vol, es["log_zeta_turn"].to_numpy(), rcond=None)[0]
    es["log_zeta_turn_volresid"] = es["log_zeta_turn"].to_numpy() - X_vol @ b_v

    print("\n--- ES.c.0 Quintile Ensemble Stratification (N=5,438; ~1,088 shocks/quintile) ---")
    quintile_curves: dict[str, dict[str, np.ndarray]] = {}
    for sort_col, title in [
        ("log_zeta_turn", "Raw log(zeta_turn) = log(gamma_turn) - 0.5*log(m) - 0.5*log(k)"),
        ("log_zeta_turn_volresid", "Vol-Residualized log(zeta_turn) [orthogonal to sigma_1s]"),
        ("log_k_sym", "Pre-shock Stiffness log(k_sym)"),
        ("log_gamma_ratio", "Vol-Orthogonal Replenishment log(gamma_ratio)"),
        ("log_m_run", "Event-Time Trade-Flow Persistence log(m_run)"),
    ]:
        print(f"\n  Sorted by: {title}")
        print(
            f"  {'Bin':<5} {'N':>5} {'amp_tk':>6} {'sig_tk':>6} | {'rev5s_tk(t)':>14} {'rev10s_tk(t)':>14} "
            f"{'rev30s_tk(t)':>14} | {'y(10s)':>6} {'y(30s)':>6} {'ov30%':>6} | {'net10s_tk':>9} | DHO(c,w0,z)"
        )
        qs = pd.qcut(es[sort_col], 5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"])
        q_map: dict[str, np.ndarray] = {}
        for ql in ["Q1", "Q2", "Q3", "Q4", "Q5"]:
            qm = (qs == ql).to_numpy()
            sub = es[qm]
            d_sub = dates_es[qm]
            r5, _, t5 = cluster_mean_se(sub["rev_5s_ticks"].to_numpy(), d_sub)
            r10, _, t10 = cluster_mean_se(sub["rev_10s_ticks"].to_numpy(), d_sub)
            r30, _, t30 = cluster_mean_se(sub["rev_30s_ticks"].to_numpy(), d_sub)
            n10, _, _ = cluster_mean_se(sub["exec_t0_10s_net_all_ticks"].to_numpy(), d_sub)
            my = Y_es[qm].mean(axis=0)
            q_map[ql] = my
            c_anc = float(np.mean(my[600:1201]))
            ef = fit_ensemble_models(tau_30, my[:301], c_anchor=c_anc)
            print(
                f"  {ql:<5} {qm.sum():>5} {sub['amp_ticks'].mean():>6.2f} {sub['sigma_1s_ticks'].mean():>6.2f} | "
                f"{r5:+6.3f}({t5:+5.2f}) {r10:+6.3f}({t10:+5.2f}) {r30:+6.3f}({t30:+5.2f}) | "
                f"{my[100]:>6.3f} {my[300]:>6.3f} {100*sub['overshot_30s'].mean():>5.1f}% | "
                f"{n10:>+9.3f} | ({ef['c_dho']:.2f},{ef['w0_dho']:.2f},{ef['zeta_dho']:.2f})"
            )
        # Q1 minus Q5 spread test (clustered by date!)
        m1 = (qs == "Q1").to_numpy()
        m5 = (qs == "Q5").to_numpy()
        sub15 = es[m1 | m5]
        ind1 = (qs[m1 | m5] == "Q1").astype(float).to_numpy()
        X15 = np.column_stack([np.ones(len(sub15)), ind1])
        b10, _, t10 = cluster_ols(sub15["rev_10s_ticks"].to_numpy(), X15, dates_es[m1 | m5])
        b30, _, t30 = cluster_ols(sub15["rev_30s_ticks"].to_numpy(), X15, dates_es[m1 | m5])
        bo, _, to = cluster_ols(sub15["overshot_30s"].to_numpy(), X15, dates_es[m1 | m5])
        print(
            f"  --> Q1 - Q5 diff (date-clustered): rev_10s={b10[1]:+.3f} tk (t={t10[1]:+.2f}) | "
            f"rev_30s={b30[1]:+.3f} tk (t={t30[1]:+.2f}) | overshoot_30s={100*bo[1]:+.1f}% (t={to[1]:+.2f})"
        )
        quintile_curves[sort_col] = q_map

    # =========================================================================
    # PART C: MICROSTRUCTURE ABLATION — LIQUIDITY SWEEPS VS DIFFUSE DRIFTS (ES)
    # =========================================================================
    print("\n" + "=" * 95)
    print("PART C: MICROSTRUCTURE ABLATION ON ES.c.0 (CAUSAL AT t0: BOOK DEPLETION, SPREAD, OFI, |z|)")
    print("=" * 95)
    ablations = [
        ("All ES >3s shocks (baseline)", np.ones(len(es), dtype=bool)),
        ("Spread widened at t0 (spread_t0 >= 2 ticks)", (es["spread_t0_ticks"] >= 2.0).to_numpy()),
        ("High book depletion (top 25%)", (es["book_depletion"] >= es["book_depletion"].quantile(0.75)).to_numpy()),
        ("Low book depletion (bottom 25%)", (es["book_depletion"] <= es["book_depletion"].quantile(0.25)).to_numpy()),
        ("High aggressor OFI align (>= 0.85)", (es["shock_ofi_align"] >= 0.85).to_numpy()),
        ("Low aggressor OFI align (< 0.50)", (es["shock_ofi_align"] < 0.50).to_numpy()),
        ("Extreme shocks (|z_1s| >= 5.0)", (es["z_1s"].abs() >= 5.0).to_numpy()),
        ("Large amplitude (>= 8 ticks / 2 pts)", (es["amp_ticks"] >= 8.0).to_numpy()),
    ]
    print(
        f"{'Subset':<44} {'N':>5} | {'rev5s_tk(t)':>14} {'rev10s_tk(t)':>14} {'rev30s_tk(t)':>14} | "
        f"{'y(10s)':>6} {'ov30%':>6} | {'t0 net10s':>9} {'dec net10s':>10}"
    )
    print("-" * 136)
    for label, mask in ablations:
        sub = es[mask]
        d_sub = dates_es[mask]
        r5, _, t5 = cluster_mean_se(sub["rev_5s_ticks"].to_numpy(), d_sub)
        r10, _, t10 = cluster_mean_se(sub["rev_10s_ticks"].to_numpy(), d_sub)
        r30, _, t30 = cluster_mean_se(sub["rev_30s_ticks"].to_numpy(), d_sub)
        n_t0, _, _ = cluster_mean_se(sub["exec_t0_10s_net_all_ticks"].to_numpy(), d_sub)
        n_dec, _, _ = cluster_mean_se(sub["exec_dec_10s_net_all_ticks"].to_numpy(), d_sub)
        print(
            f"{label:<44} {mask.sum():>5} | {r5:+6.3f}({t5:+5.2f}) {r10:+6.3f}({t10:+5.2f}) {r30:+6.3f}({t30:+5.2f}) | "
            f"{sub['y_10s'].mean():>6.3f} {100*sub['overshot_30s'].mean():>5.1f}% | {n_t0:>+9.3f} {n_dec:>+10.3f}"
        )

    # =========================================================================
    # PART D: STRICTLY CAUSAL EXPANDING & ROLLING OOS BACKTEST — FALSIFICATION #2
    # =========================================================================
    print("\n" + "=" * 95)
    print("PART D: EXPANDING & ROLLING OOS BACKTEST ON ES.c.0 (27 OOS DAYS: OCT 15 - NOV 20) — FALSIFICATION #2")
    print("=" * 95)

    unique_days = sorted(es["date"].unique())
    warmup = 10  # Train initial cutoffs on first 10 trading days, evaluate strictly OOS on remaining 27 days
    oos_days = unique_days[warmup:]
    es["is_oos"] = es["date"].isin(oos_days)

    # Evaluate multiple strictly causal OOS strategies (both expanding & 10-day rolling windows)
    def run_oos_eval(window_mode: str) -> pd.DataFrame:
        # Strategies:
        # 1) Unconditional baseline (fade all shocks)
        # 2) Low log_zeta_turn (bottom 25% of training days -> underdamped/high-k calm candidate)
        # 3) High log_zeta_turn (top 25% -> falsification check of opposite tail)
        # 4) Low vol-residualized log_zeta_turn (bottom 25%, OLS residualized strictly on train days)
        # 5) High log_k_sym (top 25% thickest book strictly from train days)
        # 6) OOS OLS multi-factor DHO score: predict rev_10s from (log_k_sym, log_gamma_turn, log_gamma_ratio, log_m_run)
        #    and take top 25% predicted reversion strictly OOS!
        # 7) OOS Volatility-only control: bottom 25% log_sigma strictly from train days
        flags = {
            "unconditional": np.zeros(len(es), dtype=bool),
            "low_zeta_turn_Q1": np.zeros(len(es), dtype=bool),
            "high_zeta_turn_Q4": np.zeros(len(es), dtype=bool),
            "low_zeta_volresid_Q1": np.zeros(len(es), dtype=bool),
            "high_k_sym_Q4": np.zeros(len(es), dtype=bool),
            "ols_dho_score_top25": np.zeros(len(es), dtype=bool),
            "low_vol_only_Q1": np.zeros(len(es), dtype=bool),
        }

        feat_cols = ["log_k_sym", "log_gamma_turn", "log_gamma_ratio", "log_m_run"]

        for i_d in range(warmup, len(unique_days)):
            test_day = unique_days[i_d]
            if window_mode == "expanding":
                train_days = unique_days[:i_d]
            else:
                train_days = unique_days[i_d - warmup : i_d]

            tr_m = es["date"].isin(train_days).to_numpy()
            te_m = (es["date"] == test_day).to_numpy()
            tr = es[tr_m]
            te = es[te_m]

            flags["unconditional"][te_m] = True
            flags["low_zeta_turn_Q1"][te_m] = te["log_zeta_turn"].to_numpy() <= np.quantile(tr["log_zeta_turn"], 0.25)
            flags["high_zeta_turn_Q4"][te_m] = te["log_zeta_turn"].to_numpy() >= np.quantile(tr["log_zeta_turn"], 0.75)
            flags["high_k_sym_Q4"][te_m] = te["log_k_sym"].to_numpy() >= np.quantile(tr["log_k_sym"], 0.75)
            flags["low_vol_only_Q1"][te_m] = te["log_sigma"].to_numpy() <= np.quantile(tr["log_sigma"], 0.25)

            # Strictly causal vol-residualization on train only
            X_tr_v = np.column_stack([np.ones(len(tr)), tr["log_sigma"].to_numpy()])
            b_tr_v = np.linalg.lstsq(X_tr_v, tr["log_zeta_turn"].to_numpy(), rcond=None)[0]
            tr_res = tr["log_zeta_turn"].to_numpy() - X_tr_v @ b_tr_v
            X_te_v = np.column_stack([np.ones(len(te)), te["log_sigma"].to_numpy()])
            te_res = te["log_zeta_turn"].to_numpy() - X_te_v @ b_tr_v
            flags["low_zeta_volresid_Q1"][te_m] = te_res <= np.quantile(tr_res, 0.25)

            # Strictly causal linear DHO proxy model on train only (Ridge-regularized)
            mu_f = tr[feat_cols].mean().to_numpy()
            sd_f = tr[feat_cols].std().to_numpy() + 1e-12
            X_tr_f = np.column_stack([np.ones(len(tr)), (tr[feat_cols].to_numpy() - mu_f) / sd_f])
            y_tr = tr["rev_10s_ticks"].to_numpy()
            reg = np.diag([0.0, 10.0, 10.0, 10.0, 10.0])
            b_f = np.linalg.solve(X_tr_f.T @ X_tr_f + reg, X_tr_f.T @ y_tr)
            tr_pred = X_tr_f @ b_f
            X_te_f = np.column_stack([np.ones(len(te)), (te[feat_cols].to_numpy() - mu_f) / sd_f])
            te_pred = X_te_f @ b_f
            flags["ols_dho_score_top25"][te_m] = te_pred >= np.quantile(tr_pred, 0.75)

        out_rows = []
        oos_all = es[flags["unconditional"]]
        base_gross10 = float(oos_all["rev_10s_ticks"].mean())
        for name, m in flags.items():
            sub = es[m]
            d_sub = sub["date"].to_numpy()
            # Gross 10s, Net-of-spread 10s (t0 & decel), Net-of-spread+fee 10s (t0 & decel), Net-of-all 30s
            g10, _, tg10 = cluster_mean_se(sub["rev_10s_ticks"].to_numpy(), d_sub)
            g30, _, tg30 = cluster_mean_se(sub["rev_30s_ticks"].to_numpy(), d_sub)
            n_t0_sp, _, _ = cluster_mean_se(sub["exec_t0_10s_net_sp_ticks"].to_numpy(), d_sub)
            n_t0_all, _, tn_t0 = cluster_mean_se(sub["exec_t0_10s_net_all_ticks"].to_numpy(), d_sub)
            n_dec_sp, _, _ = cluster_mean_se(sub["exec_dec_10s_net_sp_ticks"].to_numpy(), d_sub)
            n_dec_all, _, tn_dec = cluster_mean_se(sub["exec_dec_10s_net_all_ticks"].to_numpy(), d_sub)
            # Daily PnL Sharpe (1 contract, decel 10s net of spread+fee)
            daily_usd = sub.groupby("date")["exec_dec_10s_net_all_usd"].sum().reindex(oos_days, fill_value=0.0)
            sharpe = float((daily_usd.mean() / (daily_usd.std(ddof=1) + 1e-12)) * np.sqrt(252))
            # Alpha vs unconditional (gross 10s difference)
            if name != "unconditional":
                # Test difference between selected OOS trades vs non-selected OOS trades (date-clustered)
                sel_ind = m[flags["unconditional"]].astype(float)
                X_diff = np.column_stack([np.ones(len(oos_all)), sel_ind])
                bd, _, td = cluster_ols(oos_all["rev_10s_ticks"].to_numpy(), X_diff, oos_all["date"].to_numpy())
                diff_vs_rest, t_diff = float(bd[1]), float(td[1])
            else:
                diff_vs_rest, t_diff = 0.0, 0.0

            out_rows.append(
                {
                    "window": window_mode,
                    "strategy": name,
                    "n_trades": int(m.sum()),
                    "gross_10s_tk": g10,
                    "t_gross_10s": tg10,
                    "gross_30s_tk": g30,
                    "diff_vs_rest_tk": diff_vs_rest,
                    "t_diff_vs_rest": t_diff,
                    "t0_net_sp_tk": n_t0_sp,
                    "t0_net_all_tk": n_t0_all,
                    "dec_net_sp_tk": n_dec_sp,
                    "dec_net_all_tk": n_dec_all,
                    "t_dec_net_all": tn_dec,
                    "daily_usd_sum": float(daily_usd.sum()),
                    "ann_sharpe": sharpe,
                }
            )
        return pd.DataFrame(out_rows)

    for wmode in ["expanding", "rolling_10d"]:
        res_oos = run_oos_eval(wmode)
        print(f"\n--- ES.c.0 OOS Results ({wmode}, 27 OOS trading days: {oos_days[0]} .. {oos_days[-1]}) ---")
        print(
            f"{'Strategy':<22} {'N':>5} | {'Gross10s(t)':>14} {'vsRest(t)':>13} | "
            f"{'t0 NetSp':>8} {'t0 NetAll':>9} {'Dec NetSp':>9} {'Dec NetAll(t)':>15} | {'Sum$':>8} {'Shrp':>6}"
        )
        print("-" * 124)
        for _, r in res_oos.iterrows():
            print(
                f"{r['strategy']:<22} {r['n_trades']:>5} | {r['gross_10s_tk']:+6.3f}({r['t_gross_10s']:+5.2f}) "
                f"{r['diff_vs_rest_tk']:+5.3f}({r['t_diff_vs_rest']:+5.2f}) | "
                f"{r['t0_net_sp_tk']:>+8.3f} {r['t0_net_all_tk']:>+9.3f} {r['dec_net_sp_tk']:>+9.3f} "
                f"{r['dec_net_all_tk']:>+6.3f}({r['t_dec_net_all']:+5.2f}) | "
                f"{r['daily_usd_sum']:>+8.0f} {r['ann_sharpe']:>+6.2f}"
            )
        summary[f"oos_{wmode}"] = res_oos.to_dict(orient="records")

    # =========================================================================
    # GENERATE PUBLICATION-GRADE DIAGNOSTIC FIGURES
    # =========================================================================
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    # Figure 1: Cross-Asset Post-Shock Relaxation Trajectories + DHO vs Exp Fits (0..60s)
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), sharey=False)
    colors = {"ZN.c.0": "#1b9e77", "ES.c.0": "#2b6cb0", "NQ.c.0": "#d95f02"}
    for ax, sym in zip(axes, ["ZN.c.0", "ES.c.0", "NQ.c.0"]):
        my, Ys = cross_asset_curves[sym]
        sub = df[df["symbol"] == sym]
        dates = sub["date"].to_numpy()
        # Compute pointwise day-clustered SE on a sparse grid for shading
        grid_idx = np.arange(0, 601, 5)
        ses = np.array([cluster_mean_se(Ys[:, i], dates)[1] for i in grid_idx])
        ax.plot(tau_full[:601], my[:601], color=colors[sym], lw=2.0, label=f"Empirical mean (N={len(sub):,})")
        ax.fill_between(
            tau_full[grid_idx],
            my[grid_idx] - 1.96 * ses,
            my[grid_idx] + 1.96 * ses,
            color=colors[sym],
            alpha=0.18,
            label="95% date-clustered CI",
        )
        # Overlay 0..30s DHO & Exp fits
        f30 = summary[f"cross_{sym}"]["fit30"]
        y_exp = f30["c_exp"] + (1.0 - f30["c_exp"]) * np.exp(-f30["lam_exp"] * tau_30)
        y_dho = dho_curve(tau_30, f30["c_dho"], f30["w0_dho"], f30["zeta_dho"], f30["v0_dho"])
        ax.plot(tau_30, y_exp, "--", color="black", lw=1.2, alpha=0.8, label=f"1st-order Exp (RMSE={f30['rmse_exp']:.3f})")
        ax.plot(tau_30, y_dho, ":", color="#e41a1c", lw=1.8, label=f"DHO (z={f30['zeta_dho']:.2f}, RMSE={f30['rmse_dho']:.3f})")
        ax.axhline(1.0, color="gray", lw=0.8, ls="-")
        ax.axhline(0.0, color="gray", lw=0.8, ls="--")
        ax.set_title(f"{sym} ({sub['date'].nunique()} sessions)")
        ax.set_xlabel("Time after shock τ (seconds)")
        if sym == "ZN.c.0":
            ax.set_ylabel("Normalized displacement y(τ) [1=shock, 0=revert]")
        ax.legend(fontsize=8, loc="best")
    fig.suptitle("Post-Shock LOB Relaxation Trajectories Across Three Damping Regimes (GLBX.MDP3 mbp-10)", y=1.02)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_cross_asset_relaxation.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: ES.c.0 Quintile Stratification by Raw vs Vol-Residualized log(zeta_turn) and k_sym
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), sharey=True)
    q_cols = [
        ("log_zeta_turn", "Raw log(ζ_turn) Quintiles"),
        ("log_zeta_turn_volresid", "Vol-Residualized log(ζ_turn) Quintiles"),
        ("log_k_sym", "Pre-Shock Stiffness log(k_sym) Quintiles"),
    ]
    q_palette = ["#1a9850", "#91cf60", "#888888", "#fc8d59", "#d73027"]
    for ax, (col, ttl) in zip(axes, q_cols):
        q_map = quintile_curves[col]
        for ql, col_hex in zip(["Q1", "Q2", "Q3", "Q4", "Q5"], q_palette):
            ax.plot(tau_full[:601], q_map[ql][:601], lw=1.8, color=col_hex, label=ql)
        ax.axhline(1.0, color="black", lw=0.8, ls="--", alpha=0.6)
        ax.set_title(ttl)
        ax.set_xlabel("Time after shock τ (seconds)")
        ax.legend(fontsize=8, ncol=2)
    axes[0].set_ylabel("Mean normalized displacement y(τ)")
    fig.suptitle("ES.c.0 (N=5,438 Shocks, 37 Sessions): Trajectory Stratification by Causal Pre-Shock Proxies", y=1.02)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_es_quintile_trajectories.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Figure 3: ES.c.0 OOS Gross vs Net-of-Spread+Fee Reversion Across Causal Strategies
    res_exp = pd.DataFrame(summary["oos_expanding"])
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    x = np.arange(len(res_exp))
    w = 0.26
    ax.bar(x - w, res_exp["gross_10s_tk"], width=w, label="Gross 10s reversion (t0)", color="#2b6cb0")
    ax.bar(x, res_exp["t0_net_sp_tk"], width=w, label="Net of spread (t0 -> 10s)", color="#dd6b20")
    ax.bar(x + w, res_exp["dec_net_all_tk"], width=w, label="Net of spread + fee (decel -> 10s)", color="#c53030")
    ax.axhline(0.0, color="black", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(res_exp["strategy"], rotation=22, ha="right")
    ax.set_ylabel("Mean OOS PnL per shock (ES ticks; 1 tick = $12.50)")
    ax.set_title("ES.c.0 Expanding-Window OOS Evaluation (27 OOS Days, Oct 15 – Nov 20, 2026)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_es_oos_backtest.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    with (proc / "study_summary.json").open("w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved figures to {fig_dir}/ and summary JSON to {proc / 'study_summary.json'}")


if __name__ == "__main__":
    main()
