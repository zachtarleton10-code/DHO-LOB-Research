# Empirical Study Report: Limit Order Book Relaxation After Liquidity Shocks as a Damped Harmonic Oscillator

**Author / Project:** Zachary Tarleton — DHO-LOB-Research  
**Dataset:** Databento CME Globex `GLBX.MDP3` (`mbp-10`, nanosecond timestamps, RTH `09:30–16:00 ET`, DST-adjusted)  
**Sample:** 79 complete single-contract sessions (`ESZ6`, `ZNZ6`, `NQZ6`, zero contract rolls, `2026-10-01` – `2026-11-20`), **6,539 shocks**  
**Reproducibility:** [extract_all_shocks.py](extract_all_shocks.py) → `data/processed/` → [run_dho_study.py](run_dho_study.py)

---

## 1. Executive Summary & Pre-Registered Falsification Verdicts

We tested the proposal's core hypotheses and both pre-registered falsification criteria on 79 full RTH sessions across three CME futures spanning over three orders of magnitude in order-book stiffness (`ZN.c.0`, `ES.c.0`, `NQ.c.0`), using strictly causal pre-shock proxies, CR1 date-clustered standard errors, and strictly causal expanding/rolling out-of-sample (OOS) backtests.

| Pre-Registered Falsification Criterion | Result | Key Evidence (`ES.c.0`, 37 sessions, $N = 5,438$ shocks) |
|---|---|---|
| **Criterion #1:** Statistically significant separation in post-shock reversion/overshoot trajectories conditioned on strictly causal $(\hat{k}, \hat{\gamma}, \hat{m}, \hat{\zeta})$ vs. unconditional baseline | **REJECTED (FAIL)** | Pre-shock $\hat{\gamma}_{\text{turn}}$ ($r = +0.97$), $\hat{\zeta}_{\text{turn}}$ ($r = +0.96$), and $\hat{k}_{\text{sym}}$ ($r = -0.85$) are strongly collinear with pre-shock volatility $\hat{\sigma}_{1\text{s}}$. Controlling for $\hat{\sigma}_{1\text{s}}$ and shock amplitude, **every causal DHO proxy has null partial $t$-stats** for 10s reversion (`|t| ≤ 0.91`) and 30s normalized displacement (`|t| ≤ 0.73`). Higher vol-residualized $\hat{\zeta}_{\text{turn}}$ predicts *higher* `y < 0` crossing rates (`t = +3.14`), the **opposite** sign of DHO damping, because quote churn proxies instantaneous diffusion variance rather than viscous friction. |
| **Criterion #2:** Gross reversion in the target $\hat{\zeta}$ regime clears realistic half-spread + CME fee hurdles out-of-sample | **REJECTED (FAIL)** | Across 27 strictly OOS trading days (`Oct 15 – Nov 20`, $N = 3,878$ shocks), **95–96% of a `> 3σ` 1-second move in `ES.c.0` is permanent** ($\Delta P_{\text{eq}} \approx 0.96\,\Delta P_0$). Unconditional gross 10s reversion is statistically positive (`+0.150` ticks, $t = +1.97$) but **8.8× too small** to clear the `~1.32`-tick round-trip hurdle (`1.0` tick spread + `0.32` ticks CME fee). Every OOS causal DHO strategy loses **`-1.02` to `-1.44` ticks/trade** net of spread + fees (`t < -5.2`, annualized Sharpe `-5.3` to `-20.5`). |

### What the Data *Did* Uncover (Genuine Empirical Findings)
1. **Permanent information impact dominates 1-second `> 3σ` shocks:** In `ES.c.0`, ensemble mean normalized displacement stabilizes at $y(10\text{s}) = 0.958 \pm 0.012$ and $y(120\text{s}) = 0.953 \pm 0.045$. In `NQ.c.0`, shocks experience a brief 10s dip ($y(10\text{s}) = 0.955 \pm 0.028$) followed by momentum continuation ($y(120\text{s}) = 1.153 \pm 0.106$). Only large-tick `ZN.c.0` exhibits clean monotonic mean reversion ($y(1\text{s}) = 0.863 \pm 0.031 \to y(120\text{s}) = 0.696 \pm 0.129$, `2.8%` overshoot).
2. **Cross-asset DHO algebra sign inversion:** Empirically, fitted ensemble damping declines from thick-book `ZN` ($\zeta = 3.20$, `2.8%` overshoot) → `ES` ($\zeta = 0.62$, `41.6%` overshoot) → thin-book `NQ` ($\zeta = 0.21$, `48.8%` overshoot). Yet by the oscillator formula $\zeta = \gamma / (2\sqrt{mk})$, `ZN` has $1{,}540\times$ larger $\hat{k}$ and $537\times$ smaller $\hat{\gamma}_{\text{turn}}$ than `NQ`, which predicts the **opposite** ordering. Large tick discreteness acts as a non-linear friction barrier suppressing diffusion in `ZN`, while small ticks + high volatility generate Brownian zero-crossings in `NQ` that masquerade as underdamped "overshoot."
3. **Genuine gross reversion lives in spread-widening liquidity vacuums:** Conditioning on shocks where the spread actively widens at `t0` (`spread_t0 >= 2 ticks`, $N = 253$ in `ES.c.0`) increases gross 10s reversion **6×** over baseline (`+1.028` ticks, $t = +2.41$, vs. `+0.170` ticks). Even there, crossing a widened spread leaves taker fade negative (`-0.616` to `-0.842` ticks net)—implying that any monetizable edge in post-shock LOB relaxation requires **passive liquidity provision (maker replenishment)**, not aggressive taker fading.

---

## 2. Dataset & Methodology

- **Zero-roll single-contract window (`2026-10-01` – `2026-11-20`):**
  - `ES.c.0`: 37 RTH sessions (tick `0.25`, \$50/pt, RT fee \$4.00 = `0.32` ticks) → **5,438 shocks** (`147.0/day`)
  - `ZN.c.0`: 35 RTH sessions ex-bond holidays Oct 12 & Nov 11 (tick `0.015625`, \$1,000/pt, RT fee \$3.00 = `0.19` ticks) → **72 shocks** (`2.1/day`, active on 30 days)
  - `NQ.c.0`: 7 contiguous RTH sessions `2026-11-11` – `2026-11-19` (tick `0.25`, \$20/pt, RT fee \$4.00 = `0.80` ticks) → **1,029 shocks** (`147.0/day`)
- **Book integrity:** Filtered to CME atomic packet boundaries (`F_LAST`) for mid-price, spread, and 5-level depth; retained all `A`/`C`/`M`/`T` events for flow counters and collapsed simultaneous fills sharing identical `ts_event` into atomic market orders.
- **Strictly causal shock definition:** `|z_1s| > 3.0` (using 5-minute rolling RMS 1s volatility shifted by 1s) AND `|ΔP_1s| ≥ max(2 ticks, 2 × spread_pre)`, with a 30-second cooldown and DST-aware ET exclusions for open (`09:30–09:35`), close (`15:55–16:00`), `10:00 ET` macro drops (`09:59–10:05`), `13:00 ET` Treasury auctions (`12:59–13:05`), and `14:00 ET` FOMC/Minutes windows (`13:59–14:15`, extended to `14:35` on Wednesdays).
- **Strictly causal pre-shock proxies (measured on `[t0 - 31s, t0 - 1s)`):**
  - $\hat{k}_{\text{sym}}$: mean top-5 depth slope (contracts per tick) on `[t0 - 11s, t0 - 1s)`
  - $\hat{\gamma}_{\text{raw}}$ (top-3 Adds/s), $\hat{\gamma}_{\text{turn}} = (\text{Adds/s}) / \text{Depth}_{\text{top3}}$ ($\text{s}^{-1}$), and vol-orthogonal $\hat{\gamma}_{\text{ratio}} = \text{Adds} / (\text{Cancels} + \text{Trades})$
  - $\hat{m}_{\text{run}}$: mean same-sign run length of atomic market orders (and lag-1 sign autocorrelation $\rho_1$)
  - Composite log-damping: $\log\hat{\zeta} = \log\hat{\gamma} - \frac{1}{2}\log\hat{m} - \frac{1}{2}\log\hat{k}$

---

## 3. Part A: Cross-Asset Microstructure & Ensemble Relaxation

![Cross-Asset Relaxation Trajectories](figures/fig1_cross_asset_relaxation.png)

| Instrument | $N$ (Days) | $\hat{k}_{\text{sym}}$ (cts/tk) | $\hat{\gamma}_{\text{turn}}$ ($\text{s}^{-1}$) | $\rho_1$ (run) | $y(1\text{s})$ | $y(10\text{s})$ | $y(60\text{s})$ | Gross 10s (tk, $t$) | Net `t0→10s` (tk, $t$) | Overshoot 30s | 0–30s DHO $(c, \omega_0, \zeta)$ | $\Delta\text{BIC}$ (DHO−Exp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **`ZN.c.0`** | 72 (30) | 4,162.4 | 0.039 | +0.743 (7.66) | 0.863 | 0.847 | 0.716 | `+0.319` (+2.07) | **`-0.873`** (-5.67) | 2.8% | `(0.84, 0.57, 3.20)` | -60.5 |
| **`ES.c.0`** | 5,438 (37) | 47.8 | 0.756 | +0.218 (2.57) | 0.986 | 0.958 | 0.954 | `+0.170` (+2.92) | **`-1.197`** (-21.16) | 41.6% | `(0.96, 0.17, 0.62)` | -50.0 |
| **`NQ.c.0`** | 1,029 (7) | 2.7 | 20.933 | +0.189 (2.47) | 1.004 | 0.955 | 1.105 | `+1.513` (+1.44) | **`-2.595`** (-2.02) | 48.8% | `(1.01, 0.12, 0.21)` | -349.6 |

*Note:* Although DHO lowers ensemble BIC vs. 1st-order exponential decay, in `ES.c.0` the absolute RMSE improvement is only `0.0049 → 0.0044` on top of a `96%` permanent step, and in `NQ.c.0` the DHO fit is fitting post-shock drift past `y = 1.0`.

---

## 4. Part B: Within-Asset Causal Regressions & Quintile Stratification (`ES.c.0`)

![ES Quintile Stratification](figures/fig2_es_quintile_trajectories.png)

### Day-Clustered OLS Regressions on `ES.c.0` ($N = 5,438$, 37 Date Clusters)

| Causal Pre-Shock Proxy (z-scored) | Univariate `rev_10s` $\beta$ ($t$) | Vol+Amp Controlled `rev_10s` $\beta$ ($t$) | Vol+Amp Controlled `y(30s)` $\beta$ ($t$) | Vol+Amp Controlled `overshot_30s` $\beta$ ($t$) | Corr w/ $\log\hat{\sigma}_{1\text{s}}$ |
|---|---:|---:|---:|---:|---:|
| `log_k_sym` | -0.107 (-1.32) | -0.001 (-0.00) | -0.007 (-0.19) | -0.014 (-0.99) | **-0.85** |
| `log_gamma_raw` | +0.117 (+1.58) | +0.025 (+0.12) | -0.000 (-0.01) | +0.032 (+2.21) | **+0.87** |
| `log_gamma_turn` | +0.122 (+1.77) | -0.025 (-0.08) | +0.005 (+0.07) | **+0.096 (+3.76)** | **+0.97** |
| `log_gamma_ratio` | +0.024 (+0.38) | +0.055 (+0.91) | -0.015 (-0.73) | -0.010 (-1.67) | -0.25 |
| `log_m_run` | -0.094 (-1.54) | -0.027 (-0.39) | +0.014 (+0.50) | -0.010 (-1.12) | -0.59 |
| `log_zeta_raw` | +0.127 (+1.80) | +0.061 (+0.22) | -0.002 (-0.03) | **+0.078 (+3.76)** | **+0.95** |
| `log_zeta_turn` | +0.122 (+1.77) | -0.004 (-0.02) | +0.002 (+0.03) | **+0.087 (+3.14)** | **+0.96** |
| `log_zeta_ratio` | +0.115 (+1.47) | +0.028 (+0.21) | -0.005 (-0.13) | +0.014 (+0.94) | +0.84 |

- **Vol-residualized `log_zeta_turn` quintiles (Q1 vs. Q5, ~1,088 shocks/bin):**
  - `rev_10s` Q1 − Q5 = `-0.120` ticks ($t = -0.75$); `rev_30s` Q1 − Q5 = `-0.056` ticks ($t = -0.14$) — **zero reversion separation**.
  - `overshot_30s` increases monotonically from `39.2%` (Q1) to `46.7%` (Q5; Q1 − Q5 = `-7.4%`, $t = -2.82$) — opposite to the DHO prediction that higher $\zeta$ suppresses overshoot.
- **Cross-asset checks:** `ZN.c.0` ($N = 72$, 30 clusters) shows zero significance on all proxies (`|t| ≤ 1.38`). `NQ.c.0` ($N = 1,029$, 7 clusters) shows positive controlled `rev_10s` slopes for `log_gamma_raw` ($t = +2.57$) and `log_gamma_turn` ($t = +2.14$), but null `log_zeta_turn` ($t = +0.76$), null `y(30s)` (`|t| ≤ 0.24`), and null `overshot_30s` (`|t| ≤ 1.43`).

---

## 5. Part C: Shock-Time Microstructure Ablations (`ES.c.0`)

| Causal Subset at `t0` | $N$ | Gross 5s (tk, $t$) | Gross 10s (tk, $t$) | $y(10\text{s})$ | Overshoot 30s | Net `t0→10s` (tk) | Net `decel→10s` (tk) |
|---|---:|---:|---:|---:|---:|---:|---:|
| All `ES > 3σ` shocks (baseline) | 5,438 | `+0.001` (+0.01) | `+0.170` (+2.92) | 0.958 | 41.6% | -1.197 | -1.229 |
| **Spread widened (`spread_t0 ≥ 2 tk`)** | **253** | **`+0.686` (+2.15)** | **`+1.028` (+2.41)** | **0.907** | **46.2%** | **-0.842** | **-0.616** |
| Large amplitude (`≥ 8 ticks / 2 pts`) | 817 | `-0.071` (-0.37) | `+0.645` (+3.96) | 0.936 | 44.1% | -0.811 | -0.855 |
| Low book depletion (bottom 25%) | 1,360 | `+0.117` (+1.14) | `+0.456` (+4.02) | 0.920 | 43.1% | -0.935 | -1.046 |
| High book depletion (top 25%) | 1,360 | `-0.321` (-2.37) | `+0.041` (+0.29) | 0.984 | 41.5% | -1.330 | -1.302 |
| Extreme shocks (`|z_1s| ≥ 5.0`) | 573 | `-0.263` (-1.04) | `+0.041` (+0.13) | 0.998 | 24.3% | -1.339 | -1.357 |

Notably, **high book depletion** (top 25%) actually *continues* over 5s (`-0.321` ticks, $t = -2.37$) and shows near-100% permanent impact ($y(10\text{s}) = 0.984$), consistent with informed institutional sweeps clearing the book, whereas **spread-widening liquidity vacuums** (`spread_t0 ≥ 2 ticks`) snap back by `+1.028` ticks gross at 10s.

---

## 6. Part D: Strictly Causal OOS Strategy Backtest (`ES.c.0`, 27 OOS Days)

![ES OOS Backtest](figures/fig3_es_oos_backtest.png)

Training strictly on prior days (10-day warmup `Oct 1 – Oct 14`; OOS evaluation on `Oct 15 – Nov 20`, 27 trading days, 3,878 OOS shocks):

### Expanding Window OOS
| Strategy | OOS $N$ | Gross 10s (tk, $t$) | vs. Rest (tk, $t$) | `t0` Net Spread | `t0` Net All | `Decel` Net All (tk, $t$) | Total PnL (1 ct) | Ann. Sharpe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `unconditional` | 3,878 | `+0.150` (+1.97) | `0.000` (0.00) | -0.909 | -1.229 | `-1.239` (-14.77) | -\$60,037 | -41.90 |
| `low_zeta_turn_Q1` | 188 | `+0.120` (+0.93) | `-0.032` (-0.22) | -0.888 | -1.208 | `-1.309` (-8.59) | -\$3,077 | -6.47 |
| `high_zeta_turn_Q4` | 2,222 | `+0.291` (+2.37) | `+0.331` (+1.97) | -0.796 | -1.116 | `-1.122` (-8.03) | -\$31,150 | -18.33 |
| `low_zeta_volresid_Q1` | 649 | `+0.129` (+0.63) | `-0.026` (-0.12) | -0.931 | -1.251 | `-1.197` (-5.99) | -\$9,708 | -15.77 |
| `high_k_sym_Q4` | 165 | `+0.324` (+2.13) | `+0.182` (+1.06) | -0.697 | -1.017 | `-1.096` (-8.42) | -\$2,260 | -5.26 |
| `ols_dho_score_top25` | 1,727 | `+0.097` (+0.94) | `-0.096` (-0.73) | -0.990 | -1.310 | `-1.253` (-10.16) | -\$27,058 | -18.27 |
| `low_vol_only_Q1` | 238 | `+0.145` (+0.97) | `-0.005` (-0.03) | -0.861 | -1.181 | `-1.236` (-11.17) | -\$3,677 | -7.13 |

### Rolling 10-Day Window OOS
Results are equally decisive (and slightly worse for low-$\hat{\zeta}$ conditioning): `low_zeta_turn_Q1` averages `-0.047` ticks gross (`-1.437` ticks net, $t = -10.07$); `low_zeta_volresid_Q1` averages `-0.013` ticks gross (`-1.320` ticks net, $t = -8.40$); `ols_dho_score_top25` averages `+0.084` ticks gross (`-1.313` ticks net, $t = -7.02$).

---

## 7. Constructive Research Pivots (Using the Existing Cached Dataset, \$0 Additional Spend)

A decisive empirical falsification is a strong scientific outcome—especially when it pinpoints *why* the continuum oscillator model fails (96% permanent information impact, `r ≈ 0.96` volatility collinearity of pre-shock LOB proxies, and tick-size discretization). Using the **16 GB of `mbp-10` data already on disk** (zero additional Databento cost), three high-signal follow-ups are immediately testable:

1. **Sub-second (`10ms – 2000ms`) relaxation inside spread-widening sweeps:** On 1-second bars, most genuine LOB mechanical resilience has *already occurred* within 50–500ms of the aggressive sweep. Resampling around millisecond sweep bursts (`spread_t0 ≥ 2 ticks`) isolates physical quote replenishment before informed follow-through dominates.
2. **Passive maker replenishment vs. taker fading:** Simulate resting passive limit-order placement at the vacated BBO tick after `spread_t0 ≥ 2 tick` sweeps (accounting explicitly for queue position and adverse selection) to test whether liquidity *provision*—rather than liquidity taking—captures the `+1.03`-tick reversion.
3. **Permanent vs. transient impact decomposition (`Hasbrouck` / `Obizhaeva-Wang`):** Reframe the paper around why a 2nd-order continuum DHO breaks down across CME tick regimes (`ZN` vs. `ES` vs. `NQ`), showing quantitatively that permanent impact ($\Delta P_{\text{eq}}$) and tick-discreteness friction dominate inertial overshoot at 1–30s horizons.
