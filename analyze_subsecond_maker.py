"""Sub-second (1ms..10s) DHO relaxation & passive maker replenishment analysis on 25,966 ES.c.0 sweeps.

Reads cached data/processed/subsecond_sweeps.parquet & subsecond_paths.npz.
Produces:
  - Part 1: Sub-second spread refill distribution, Trade-Driven vs Cancel-Driven relaxation,
            0..2000ms DHO vs 1st-order Exponential ensemble fits, and CR1 date-clustered causal regressions.
  - Part 2: Conservative FIFO passive maker evaluation across latencies {1ms, 5ms, 20ms, 50ms},
            adverse-selection diagnostics (filled vs unfilled), fee-tier net PnL (CME Member vs Retail DMA),
            and strictly causal expanding-window OOS evaluation (27 OOS days: Oct 15 - Nov 20).
  - Figures: figures/fig4_subsecond_relaxation.png, fig5_maker_latency_adverse_selection.png, fig6_maker_regime_pnl.png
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

CME_MEMBER_FEE_TK = 0.08   # ~$1.00 round-trip / $12.50 per tick
RETAIL_DMA_FEE_TK = 0.32   # ~$4.00 round-trip / $12.50 per tick
LATENCIES_MS = [1, 5, 20, 50]


def cluster_mean_se(values: np.ndarray, clusters: np.ndarray) -> tuple[float, float, float]:
    valid = np.isfinite(values)
    v, c = values[valid], clusters[valid]
    n = len(v)
    if n < 2:
        return np.nan, np.nan, np.nan
    mu = float(np.mean(v))
    uniq = np.unique(c)
    G = len(uniq)
    if G < 2:
        se = float(np.std(v, ddof=1) / np.sqrt(n))
        return mu, se, mu / max(se, 1e-12)
    u_g = np.array([np.sum(v[c == g] - mu) for g in uniq], dtype=np.float64)
    var_mu = (G / (G - 1)) * float(np.sum(u_g**2)) / (n**2)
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
        r1 = zeta * w0 - al
        r2 = zeta * w0 + al
        c1 = 0.5 * (A + (v0 + zeta * w0 * A) / al)
        c2 = 0.5 * (A - (v0 + zeta * w0 * A) / al)
        return c + c1 * np.exp(-r1 * tau) + c2 * np.exp(-r2 * tau)


def fit_subsecond(tau_s: np.ndarray, y: np.ndarray) -> dict[str, float]:
    n = len(tau_s)
    fe = least_squares(
        lambda p: (p[0] + (1.0 - p[0]) * np.exp(-p[1] * tau_s)) - y,
        x0=[float(y[-1]), 5.0],
        bounds=([0.0, 0.05], [1.5, 500.0]),
    )
    rss_e = float(np.sum(fe.fun**2))
    bic_e = n * np.log(max(rss_e / n, 1e-18)) + 2 * np.log(n)

    best = None
    for z0 in [0.3, 0.8, 1.5, 4.0]:
        for w0_i in [1.0, 10.0, 50.0]:
            f = least_squares(
                lambda p: dho_curve(tau_s, *p) - y,
                x0=[float(fe.x[0]), w0_i, z0, 0.0],
                bounds=([0.0, 0.05, 0.05, -50.0], [1.5, 500.0, 20.0, 50.0]),
                max_nfev=600,
            )
            if best is None or f.cost < best.cost:
                best = f
    rss_d = float(np.sum(best.fun**2))
    bic_d = n * np.log(max(rss_d / n, 1e-18)) + 4 * np.log(n)
    return {
        "c_exp": float(fe.x[0]),
        "lam_exp": float(fe.x[1]),
        "half_life_ms": float(1000.0 * np.log(2) / max(fe.x[1], 1e-9)),
        "rmse_exp": float(np.sqrt(rss_e / n)),
        "c_dho": float(best.x[0]),
        "w0_dho": float(best.x[1]),
        "zeta_dho": float(best.x[2]),
        "v0_dho": float(best.x[3]),
        "rmse_dho": float(np.sqrt(rss_d / n)),
        "dBIC": float(bic_d - bic_e),
    }


def main() -> None:
    proc = Path("data/processed")
    fig_dir = Path("figures")
    fig_dir.mkdir(exist_ok=True)

    df = pd.read_parquet(proc / "subsecond_sweeps.parquet")
    npz = np.load(proc / "subsecond_paths.npz")
    sample_ms = npz["sample_ms"]
    Y = npz["Y"]
    SP = npz["SP"]

    # Alignment sanity check
    assert df["ts_ns"].is_monotonic_increasing, "ts_ns not sorted!"
    max_align_err = float(np.max(np.abs(df["y_100ms"].to_numpy() - Y[:, 10])))
    assert max_align_err < 1e-5, f"Alignment error {max_align_err}"

    # Add causal log proxies
    df["log_k_sym"] = np.log(np.maximum(df["k_sym"], 1e-6))
    df["log_gamma_raw"] = np.log(np.maximum(df["gamma_raw"], 1e-6))
    df["log_gamma_turn"] = np.log(np.maximum(df["gamma_turn"], 1e-6))
    df["log_gamma_ratio"] = np.log(np.maximum(df["gamma_ratio"], 1e-6))
    df["log_m_run"] = np.log(np.maximum(df["m_run"], 1.0))
    df["log_sigma"] = np.log(np.maximum(df["sigma_1s_ticks"], 1e-6))
    df["log_amp"] = np.log(np.maximum(df["amp_ticks"], 1e-6))
    df["log_zeta_turn"] = df["log_gamma_turn"] - 0.5 * df["log_m_run"] - 0.5 * df["log_k_sym"]
    df["log_zeta_ratio"] = df["log_gamma_ratio"] - 0.5 * df["log_m_run"] - 0.5 * df["log_k_sym"]

    dates = df["date"].to_numpy()
    tau_2s = sample_ms[:21] / 1000.0  # 0ms .. 2000ms

    print("=" * 100)
    print(f"PART 1: SUB-SECOND (0ms - 10s) LOB RELAXATION ON {len(df):,} ES.c.0 SPREAD-WIDENING SWEEPS (37 SESSIONS)")
    print("=" * 100)

    # Spread refill distribution
    qs = np.percentile(df["refill_ms"], [10, 25, 50, 75, 90, 95, 99])
    print("Spread refill time (collapse from >=2 ticks back to 1 tick):")
    print(
        f"  Percentiles (ms): p10={qs[0]:.2f}, p25={qs[1]:.2f}, p50={qs[2]:.2f}, "
        f"p75={qs[3]:.1f}, p90={qs[4]:.1f}, p95={qs[5]:.1f}, p99={qs[6]:.1f}"
    )
    still_wide = [f">={L}ms: {100*(df['refill_ms'] > L).mean():.1f}%" for L in [1, 5, 20, 50, 100, 500, 1000]]
    print("  Still widened (>=2 ticks) at: " + " | ".join(still_wide))

    # Stratify sweeps by microstructure physics
    groups = {
        "All Sweeps": np.ones(len(df), dtype=bool),
        "Trade-Driven (trade_share >= 0.70)": (df["trade_share"] >= 0.70).to_numpy(),
        "Mixed (0.10 < trade_share < 0.70)": ((df["trade_share"] > 0.10) & (df["trade_share"] < 0.70)).to_numpy(),
        "Cancel-Driven (trade_share <= 0.10)": (df["trade_share"] <= 0.10).to_numpy(),
        "Wide Vacuum (spread_t0 >= 3 ticks)": (df["spread_t0_ticks"] >= 3.0).to_numpy(),
        "Large Sweep (amp >= 4 ticks)": (df["amp_ticks"] >= 4.0).to_numpy(),
        "Persistent Vacuum (refill >= 20ms)": (df["refill_ms"] >= 20.0).to_numpy(),
        "Instant Refill (refill < 1ms)": (df["refill_ms"] < 1.0).to_numpy(),
    }

    print(
        f"\n{'Sweep Regime':<36} {'N':>6} | {'y(10ms)':>7} {'y(100ms)':>8} {'y(500ms)':>8} {'y(2s)':>6} {'y(10s)':>6} | "
        f"{'rev1s(t)':>13} {'rev10s(t)':>13} | Exp(c,t1/2) vs DHO(c,z,dBIC)"
    )
    print("-" * 145)
    group_fits = {}
    for name, m in groups.items():
        sub = df[m]
        d_sub = dates[m]
        ym = Y[m].mean(axis=0)
        r1, _, t1 = cluster_mean_se(sub["rev_1s_tk"].to_numpy(), d_sub)
        r10, _, t10 = cluster_mean_se(sub["rev_10s_tk"].to_numpy(), d_sub)
        fit = fit_subsecond(tau_2s, ym[:21])
        group_fits[name] = (ym, SP[m].mean(axis=0), fit)
        print(
            f"{name:<36} {m.sum():>6} | {ym[4]:>7.3f} {ym[10]:>8.3f} {ym[15]:>8.3f} {ym[20]:>6.3f} {ym[24]:>6.3f} | "
            f"{r1:+5.3f}({t1:+5.2f}) {r10:+5.3f}({t10:+5.2f}) | "
            f"({fit['c_exp']:.2f},{fit['half_life_ms']:5.0f}ms) vs ({fit['c_dho']:.2f},z={fit['zeta_dho']:.2f},{fit['dBIC']:+5.1f})"
        )

    # Sub-second causal proxy regressions (CR1 date-clustered, controlling for log_sigma + log_amp)
    print("\n--- Sub-Second Causal Proxy Regressions (All 25,966 Sweeps; CR1 Date-Clustered, Ctrl: log_sigma + log_amp) ---")
    print(f"{'Causal Proxy':<17} | {'rev_100ms b(t)':>16} | {'rev_500ms b(t)':>16} | {'rev_2s b(t)':>16} | {'rev_10s b(t)':>16} | {'r(sig)':>7}")
    print("-" * 102)
    ones = np.ones(len(df))
    sig_z = ((df["log_sigma"] - df["log_sigma"].mean()) / df["log_sigma"].std()).to_numpy()
    amp_z = ((df["log_amp"] - df["log_amp"].mean()) / df["log_amp"].std()).to_numpy()
    for pcol in ["log_k_sym", "log_gamma_raw", "log_gamma_turn", "log_gamma_ratio", "log_m_run", "log_zeta_turn", "log_zeta_ratio", "trade_share", "ofi_align"]:
        xz = ((df[pcol] - df[pcol].mean()) / (df[pcol].std() + 1e-12)).to_numpy()
        Xc = np.column_stack([ones, xz, sig_z, amp_z])
        cols_out = []
        for ycol in ["rev_100ms_tk", "rev_500ms_tk", "rev_2s_tk", "rev_10s_tk"]:
            b, _, t = cluster_ols(df[ycol].to_numpy(), Xc, dates)
            cols_out.append(f"{b[1]:+6.3f}({t[1]:+6.2f})")
        rs = float(df[pcol].corr(df["log_sigma"]))
        print(f"{pcol:<17} | " + " | ".join(cols_out) + f" | {rs:+7.2f}")

    # =========================================================================
    # PART 2: CONSERVATIVE FIFO PASSIVE MAKER SIMULATION (LATENCY & ADVERSE SELECTION)
    # =========================================================================
    print("\n" + "=" * 100)
    print("PART 2: PASSIVE MAKER REPLENISHMENT SIMULATION (EXACT FIFO, ZERO OPTIMISM; TICKS / FILL)")
    print(f"Fee hurdles: CME Member/Co-lo = {CME_MEMBER_FEE_TK:.2f} ticks ($1.00 RT) | Retail/DMA = {RETAIL_DMA_FEE_TK:.2f} ticks ($4.00 RT)")
    print("=" * 100)

    maker_table = []
    for mode in ["step_in", "join_bbo"]:
        print(f"\n--- Placement Mode: {mode.upper()} ({'Vacated tick inside spread, Q=0' if mode=='step_in' else 'Join BBO behind existing queue Q=bbo_sz'}) ---")
        print(
            f"{'Latency':<8} {'Placed%':>7} {'Fill%|Plc':>9} {'N_fill':>6} {'MedFillMs':>9} | "
            f"{'AdvSel: Fil vs Unf 10s':>22} | {'PnL 1s(t)':>13} {'PnL 5s(t)':>13} {'PnL 10s(t)':>14} {'PnL PT2(t)':>14} | "
            f"{'NetMem10s':>9} {'NetRet10s':>9}"
        )
        print("-" * 150)
        for lat in LATENCIES_MS:
            pfx = f"{mode}_{lat}ms"
            placed = df[f"{pfx}_placed"].to_numpy() == 1.0
            filled = df[f"{pfx}_filled"].to_numpy() == 1.0
            unfilled = placed & (~filled)

            plc_pct = 100.0 * placed.mean()
            fil_pct = 100.0 * filled.sum() / max(placed.sum(), 1)
            med_ms = float(df.loc[filled, f"{pfx}_fill_ms"].median()) if filled.any() else np.nan

            # Adverse selection diagnostic: gross 10s mid reversion on FILLED vs UNFILLED placed orders!
            adv_fil = float(df.loc[filled, "rev_10s_tk"].mean()) if filled.any() else np.nan
            adv_unf = float(df.loc[unfilled, "rev_10s_tk"].mean()) if unfilled.any() else np.nan

            d_fil = dates[filled]
            p1, _, t1 = cluster_mean_se(df.loc[filled, f"{pfx}_pnl_1s_tk"].to_numpy(), d_fil)
            p5, _, t5 = cluster_mean_se(df.loc[filled, f"{pfx}_pnl_5s_tk"].to_numpy(), d_fil)
            p10, _, t10 = cluster_mean_se(df.loc[filled, f"{pfx}_pnl_10s_tk"].to_numpy(), d_fil)
            ppt, _, tpt = cluster_mean_se(df.loc[filled, f"{pfx}_pnl_pt2_tk"].to_numpy(), d_fil)

            net_mem = p10 - CME_MEMBER_FEE_TK
            net_ret = p10 - RETAIL_DMA_FEE_TK
            print(
                f"{lat:>5} ms {plc_pct:>6.1f}% {fil_pct:>8.1f}% {int(filled.sum()):>6} {med_ms:>9.1f} | "
                f"{adv_fil:+6.2f} vs {adv_unf:+6.2f} (gap {adv_fil-adv_unf:+5.2f}) | "
                f"{p1:+5.3f}({t1:+5.2f}) {p5:+5.3f}({t5:+5.2f}) {p10:+6.3f}({t10:+5.2f}) {ppt:+6.3f}({tpt:+5.2f}) | "
                f"{net_mem:>+9.3f} {net_ret:>+9.3f}"
            )
            maker_table.append(
                {
                    "mode": mode, "lat_ms": lat, "placed_pct": plc_pct, "fill_pct_placed": fil_pct,
                    "n_fill": int(filled.sum()), "med_fill_ms": med_ms,
                    "adv_fil_10s": adv_fil, "adv_unf_10s": adv_unf,
                    "pnl_1s": p1, "t_1s": t1, "pnl_5s": p5, "t_5s": t5,
                    "pnl_10s": p10, "t_10s": t10, "pnl_pt2": ppt, "t_pt2": tpt,
                    "net_mem_10s": net_mem, "net_ret_10s": net_ret,
                }
            )

    # Regime breakdown for passive maker (both 1ms co-lo and 20ms DMA, step_in & join_bbo)
    print("\n--- Passive Maker PnL by Sweep Physics Regime (1ms Co-lo vs 20ms Institutional DMA) ---")
    regime_subsets = [
        ("All Sweeps", np.ones(len(df), dtype=bool)),
        ("Trade-Driven (trade_share >= 0.70)", (df["trade_share"] >= 0.70).to_numpy()),
        ("Cancel-Driven (trade_share <= 0.10)", (df["trade_share"] <= 0.10).to_numpy()),
        ("Wide Vacuum (spread_t0 >= 3 ticks)", (df["spread_t0_ticks"] >= 3.0).to_numpy()),
        ("Large Sweep (amp >= 4 ticks)", (df["amp_ticks"] >= 4.0).to_numpy()),
        ("Trade-Driven AND amp >= 4 ticks", ((df["trade_share"] >= 0.70) & (df["amp_ticks"] >= 4.0)).to_numpy()),
        ("High Book Stiffness (top 25% k_sym)", (df["k_sym"] >= df["k_sym"].quantile(0.75)).to_numpy()),
        ("Low Book Stiffness (bot 25% k_sym)", (df["k_sym"] <= df["k_sym"].quantile(0.25)).to_numpy()),
    ]
    regime_plot_rows = []
    for mode, lat in [("step_in", 1), ("step_in", 5), ("step_in", 20), ("join_bbo", 1), ("join_bbo", 20)]:
        pfx = f"{mode}_{lat}ms"
        print(f"\n  [{mode.upper()} @ {lat}ms]")
        print(
            f"  {'Regime':<36} {'Plc':>5} {'Fil':>5} {'Fil%':>6} | "
            f"{'PnL 1s(t)':>13} {'PnL 5s(t)':>13} {'PnL 10s(t)':>14} {'PnL PT2(t)':>14} | {'NetMem10s':>9} {'NetRet10s':>9}"
        )
        for rname, rmask in regime_subsets:
            plc = rmask & (df[f"{pfx}_placed"].to_numpy() == 1.0)
            fil = rmask & (df[f"{pfx}_filled"].to_numpy() == 1.0)
            d_fil = dates[fil]
            p1, _, t1 = cluster_mean_se(df.loc[fil, f"{pfx}_pnl_1s_tk"].to_numpy(), d_fil)
            p5, _, t5 = cluster_mean_se(df.loc[fil, f"{pfx}_pnl_5s_tk"].to_numpy(), d_fil)
            p10, _, t10 = cluster_mean_se(df.loc[fil, f"{pfx}_pnl_10s_tk"].to_numpy(), d_fil)
            ppt, _, tpt = cluster_mean_se(df.loc[fil, f"{pfx}_pnl_pt2_tk"].to_numpy(), d_fil)
            fpct = 100.0 * fil.sum() / max(plc.sum(), 1)
            print(
                f"  {rname:<36} {plc.sum():>5} {fil.sum():>5} {fpct:>5.1f}% | "
                f"{p1:+5.3f}({t1:+5.2f}) {p5:+5.3f}({t5:+5.2f}) {p10:+6.3f}({t10:+5.2f}) {ppt:+6.3f}({tpt:+5.2f}) | "
                f"{p10 - CME_MEMBER_FEE_TK:>+9.3f} {p10 - RETAIL_DMA_FEE_TK:>+9.3f}"
            )
            if (mode == "step_in" and lat in (1, 20)) or (mode == "join_bbo" and lat == 1):
                regime_plot_rows.append(
                    {"cfg": f"{mode}_{lat}ms", "regime": rname, "n_fil": int(fil.sum()), "pnl_1s": p1, "pnl_10s": p10, "pnl_pt2": ppt}
                )

    # =========================================================================
    # PART 3: STRICTLY CAUSAL EXPANDING-WINDOW OOS EVALUATION (27 OOS DAYS)
    # =========================================================================
    print("\n" + "=" * 100)
    print("PART 3: STRICTLY CAUSAL EXPANDING-WINDOW OOS PASSIVE MAKER TEST (27 OOS DAYS: OCT 15 - NOV 20)")
    print("=" * 100)
    unique_days = sorted(df["date"].unique())
    oos_days = unique_days[10:]
    oos_mask = df["date"].isin(oos_days).to_numpy()

    # Build strictly causal expanding-window flags for OOS
    oos_strats = {
        "All Sweeps (unconditional)": np.zeros(len(df), dtype=bool),
        "Trade-Driven (trade_share>=0.7)": np.zeros(len(df), dtype=bool),
        "Wide Vacuum (spread_t0>=3 tk)": np.zeros(len(df), dtype=bool),
        "Large Sweep (amp>=4 tk)": np.zeros(len(df), dtype=bool),
        "Causal Low zeta_turn (Q1)": np.zeros(len(df), dtype=bool),
        "Causal High k_sym (Q4)": np.zeros(len(df), dtype=bool),
    }
    for i_d in range(10, len(unique_days)):
        td = unique_days[i_d]
        tr = df[df["date"].isin(unique_days[:i_d])]
        te_m = (df["date"] == td).to_numpy()
        te = df[te_m]
        oos_strats["All Sweeps (unconditional)"][te_m] = True
        oos_strats["Trade-Driven (trade_share>=0.7)"][te_m] = (te["trade_share"] >= 0.70).to_numpy()
        oos_strats["Wide Vacuum (spread_t0>=3 tk)"][te_m] = (te["spread_t0_ticks"] >= 3.0).to_numpy()
        oos_strats["Large Sweep (amp>=4 tk)"][te_m] = (te["amp_ticks"] >= 4.0).to_numpy()
        oos_strats["Causal Low zeta_turn (Q1)"][te_m] = te["log_zeta_turn"].to_numpy() <= np.quantile(tr["log_zeta_turn"], 0.25)
        oos_strats["Causal High k_sym (Q4)"][te_m] = te["k_sym"].to_numpy() >= np.quantile(tr["k_sym"], 0.75)

    for cfg in ["step_in_1ms", "step_in_5ms", "step_in_20ms", "join_bbo_1ms"]:
        print(f"\n  OOS [{cfg}] (27 days: {oos_days[0]}..{oos_days[-1]})")
        print(
            f"  {'Strategy':<34} {'Fills':>5} | {'PnL 1s(t)':>13} {'PnL 10s(t)':>14} {'PT2(t)':>13} | "
            f"{'NetMem10s(t)':>14} {'NetRet10s':>9} | {'Mem$Sum':>8} {'Shrp':>6}"
        )
        for sname, smask in oos_strats.items():
            fil = smask & (df[f"{cfg}_filled"].to_numpy() == 1.0)
            d_fil = dates[fil]
            p1, _, t1 = cluster_mean_se(df.loc[fil, f"{cfg}_pnl_1s_tk"].to_numpy(), d_fil)
            p10, _, t10 = cluster_mean_se(df.loc[fil, f"{cfg}_pnl_10s_tk"].to_numpy(), d_fil)
            ppt, _, tpt = cluster_mean_se(df.loc[fil, f"{cfg}_pnl_pt2_tk"].to_numpy(), d_fil)
            net_m, _, tm = cluster_mean_se(df.loc[fil, f"{cfg}_pnl_10s_tk"].to_numpy() - CME_MEMBER_FEE_TK, d_fil)
            net_r = p10 - RETAIL_DMA_FEE_TK
            # Daily USD PnL at CME member fee ($12.50/tick)
            sub_f = df.loc[fil].copy()
            sub_f["usd_mem"] = (sub_f[f"{cfg}_pnl_10s_tk"] - CME_MEMBER_FEE_TK) * 12.50
            daily_usd = sub_f.groupby("date")["usd_mem"].sum().reindex(oos_days, fill_value=0.0)
            shrp = float((daily_usd.mean() / (daily_usd.std(ddof=1) + 1e-12)) * np.sqrt(252))
            print(
                f"  {sname:<34} {fil.sum():>5} | {p1:+5.3f}({t1:+5.2f}) {p10:+6.3f}({t10:+5.2f}) {ppt:+5.3f}({tpt:+5.2f}) | "
                f"{net_m:+6.3f}({tm:+5.2f}) {net_r:>+9.3f} | {daily_usd.sum():>+8.0f} {shrp:>+6.2f}"
            )

    # =========================================================================
    # FIGURES
    # =========================================================================
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    # Figure 4: Sub-second (0..2000ms) Mid-Price Relaxation & Spread Collapse
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
    # Plot x = log(1 + ms) or semilogx using ms + 1
    x_ms = sample_ms[:21] + 0.5  # shift 0ms -> 0.5ms for log display
    plot_specs = [
        ("All Sweeps", "#2b6cb0", "-"),
        ("Trade-Driven (trade_share >= 0.70)", "#1b9e77", "-"),
        ("Cancel-Driven (trade_share <= 0.10)", "#d95f02", "-"),
        ("Wide Vacuum (spread_t0 >= 3 ticks)", "#7570b3", "--"),
    ]
    for label, col, ls in plot_specs:
        ym, spm, fit = group_fits[label]
        n_g = int(groups[label].sum())
        axes[0].plot(x_ms, ym[:21], color=col, ls=ls, lw=2.0, label=f"{label} (N={n_g:,})")
        axes[1].plot(x_ms, spm[:21], color=col, ls=ls, lw=2.0, label=label)

    # Overlay DHO vs Exp fit on Trade-Driven sweeps
    _, _, fit_td = group_fits["Trade-Driven (trade_share >= 0.70)"]
    tau_fine = np.linspace(0, 2.0, 400)
    y_exp_td = fit_td["c_exp"] + (1.0 - fit_td["c_exp"]) * np.exp(-fit_td["lam_exp"] * tau_fine)
    axes[0].plot(tau_fine * 1000 + 0.5, y_exp_td, ":", color="black", lw=1.4, label=f"Trade-Driven 1st-order Exp (t1/2={fit_td['half_life_ms']:.0f}ms)")

    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks([0.5, 1.5, 5.5, 20.5, 100.5, 500.5, 2000.5])
        ax.set_xticklabels(["0ms", "1ms", "5ms", "20ms", "100ms", "500ms", "2s"])
        ax.set_xlabel("Time after spread-widening sweep τ (log scale)")
    axes[0].axhline(1.0, color="gray", lw=0.8, ls="--")
    axes[0].set_ylabel("Mean normalized mid displacement y(τ)")
    axes[0].set_title("Sub-Second Mid-Price Relaxation (0ms – 2s)")
    axes[0].legend(fontsize=8, loc="best")

    axes[1].axhline(1.0, color="gray", lw=0.8, ls="--")
    axes[1].set_ylabel("Mean bid-ask spread S(τ) (ES ticks)")
    axes[1].set_title("Sub-Second Spread Collapse (0ms – 2s)")
    axes[1].legend(fontsize=8, loc="best")

    fig.suptitle("ES.c.0 Nanosecond Spread-Widening Sweeps (N=25,966, 37 Sessions): Sub-Second Relaxation Physics", y=1.02)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_subsecond_relaxation.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Figure 5: Latency Decay, Placement/Fill Rates & Adverse Selection Gap
    mt = pd.DataFrame(maker_table)
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))
    for mode, col, mk in [("step_in", "#1b9e77", "o"), ("join_bbo", "#2b6cb0", "s")]:
        sub = mt[mt["mode"] == mode]
        eff_fill = sub["placed_pct"] * sub["fill_pct_placed"] / 100.0
        axes[0].plot(sub["lat_ms"], sub["placed_pct"], color=col, marker=mk, ls="--", lw=1.6, label=f"{mode}: Placed %")
        axes[0].plot(sub["lat_ms"], eff_fill, color=col, marker=mk, ls="-", lw=2.0, label=f"{mode}: Overall Fill %")
        axes[1].plot(sub["lat_ms"], sub["adv_fil_10s"], color=col, marker=mk, ls="-", lw=2.0, label=f"{mode}: Filled 10s mid rev")
        axes[1].plot(sub["lat_ms"], sub["adv_unf_10s"], color=col, marker=mk, ls=":", lw=1.8, label=f"{mode}: Unfilled 10s mid rev")
        axes[2].plot(sub["lat_ms"], sub["pnl_10s"], color=col, marker=mk, ls="-", lw=2.0, label=f"{mode}: 10s PnL (gross of fee)")
        axes[2].plot(sub["lat_ms"], sub["pnl_pt2"], color=col, marker=mk, ls="--", lw=1.6, label=f"{mode}: PT2 PnL (gross of fee)")

    axes[0].set_title("Opportunity Decay vs. Latency")
    axes[0].set_ylabel("% of all 25,966 sweeps")
    axes[0].legend(fontsize=7.5)

    axes[1].axhline(0.0, color="black", lw=0.8)
    axes[1].set_title("Adverse Selection: Filled vs. Unfilled Sweeps")
    axes[1].set_ylabel("Mean 10s mid reversion (ES ticks)")
    axes[1].legend(fontsize=7.5)

    axes[2].axhline(0.0, color="black", lw=0.8)
    axes[2].axhline(CME_MEMBER_FEE_TK, color="#2ca02c", ls=":", lw=1.3, label="CME Member fee (0.08 tk)")
    axes[2].axhline(RETAIL_DMA_FEE_TK, color="#d62728", ls=":", lw=1.3, label="Retail DMA fee (0.32 tk)")
    axes[2].set_title("Passive Maker PnL vs. Fee Hurdles")
    axes[2].set_ylabel("Mean PnL per fill (ES ticks, net of spread)")
    axes[2].legend(fontsize=7.5)

    for ax in axes:
        ax.set_xlabel("Order-to-Exchange Latency L (ms)")
        ax.set_xticks(LATENCIES_MS)

    fig.suptitle("Passive Maker Replenishment Across Latency Tiers (Exact Conservative FIFO Simulation)", y=1.02)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig5_maker_latency_adverse_selection.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Figure 6: Maker PnL across Sweep Regimes (step_in 1ms vs step_in 20ms vs join_bbo 1ms)
    rp = pd.DataFrame(regime_plot_rows)
    regimes_order = [r[0] for r in regime_subsets]
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    x = np.arange(len(regimes_order))
    w = 0.25
    for idx_c, (cfg, col, lbl) in enumerate([
        ("step_in_1ms", "#1b9e77", "Step-In (Q=0) @ 1ms — 10s exit"),
        ("step_in_20ms", "#7570b3", "Step-In (Q=0) @ 20ms — 10s exit"),
        ("join_bbo_1ms", "#2b6cb0", "Join BBO (FIFO) @ 1ms — 10s exit"),
    ]):
        sub = rp[rp["cfg"] == cfg].set_index("regime").loc[regimes_order]
        ax.bar(x + (idx_c - 1) * w, sub["pnl_10s"], width=w, color=col, label=lbl)
    ax.axhline(0.0, color="black", lw=1.0)
    ax.axhline(CME_MEMBER_FEE_TK, color="#2ca02c", ls="--", lw=1.4, label="CME Member RT fee (0.08 tk)")
    ax.axhline(RETAIL_DMA_FEE_TK, color="#d62728", ls="--", lw=1.4, label="Retail DMA RT fee (0.32 tk)")
    ax.set_xticks(x)
    ax.set_xticklabels(regimes_order, rotation=20, ha="right")
    ax.set_ylabel("Mean PnL per fill (ES ticks, net of spread, gross of fee)")
    ax.set_title("Passive Maker 10s Exit PnL by Sweep Physics Regime (37 ES.c.0 Sessions)")
    ax.legend(fontsize=8.5, ncol=2)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig6_maker_regime_pnl.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    with (proc / "subsecond_summary.json").open("w") as f:
        json.dump({"maker_table": maker_table}, f, indent=2)
    print(f"\nSaved figures fig4-fig6 to {fig_dir}/ and summary JSON to {proc / 'subsecond_summary.json'}")


if __name__ == "__main__":
    main()
