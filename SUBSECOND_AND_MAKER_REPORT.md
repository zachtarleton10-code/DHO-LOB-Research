# Sub-Second Relaxation & Passive Maker Replenishment Study (`ES.c.0`)

**Sample:** All 37 `ES.c.0` RTH `mbp-10` sessions (`2026-10-01` – `2026-11-20`, single front-month `ESZ6`)  
**Events:** **25,966** exact nanosecond spread-widening sweeps (`F_LAST` transition from `1 tick` → `≥ 2 ticks` with `≥ 2 ticks` mid displacement over prior `100ms`, `5s` cooldown, ex-open/close/macro windows)  
**Reproducibility:** [extract_subsecond_sweeps.py](extract_subsecond_sweeps.py) → `data/processed/subsecond_sweeps.parquet` → [analyze_subsecond_maker.py](analyze_subsecond_maker.py)

---

## 1. Executive Summary

Following up on the 1-second study's finding that `spread_t0 ≥ 2 ticks` shocks reverted `+1.03` ticks gross at 10s, we zoomed into the raw nanosecond event stream to test (1) whether true DHO relaxation occurs at millisecond timescales (`1ms – 2000ms`), and (2) whether **passive maker liquidity provision** (rather than taker fading) captures positive net-of-fee edge.

**Both hypotheses are decisively rejected by the nanosecond data:**

1. **Microsecond HFT refill speed:** The median spread-collapse time from `≥ 2 ticks` back to `1 tick` in `ES.c.0` is **`0.06 ms` (60 microseconds)** (`p75 = 0.3 ms`, `p90 = 2.4 ms`, `p99 = 19.2 ms`). Only `16.0%` of initial vacuums remain wide at `1ms` and `0.9%` at `20ms`.
2. **Sub-second continuation, not spring reversion:** Over `0ms – 100ms`, post-sweep mid-prices do **not** bounce back toward $P_{\text{pre}}$ — they **continue further in the sweep direction** ($y(10\text{ms}) = 1.047$, `rev_1s = -0.146 ticks`, CR1 date-clustered $t = -8.90$). On **trade-driven sweeps** (`trade_share ≥ 0.70`, $N = 2,394$), price surges another **`+16.5%`** in the sweep direction within `10–100ms` (`rev_1s = -0.412 ticks`, $t = -6.88$; `trade_share` partial $t = -7.57$), consistent with informed cross-venue sweeping and immediate market-maker repricing rather than mechanical spring relaxation.
3. **Severe adverse selection destroys passive maker PnL:** Under conservative tick-by-tick FIFO matching (no optimistic mid fills), unfilled orders miss massive reversions (`+2.64` to `+6.32` ticks over 10s), while filled orders suffer immediate adverse continuation (`-0.26` to `-1.01` ticks — an **adverse-selection gap of `-3.5` to `-6.6` ticks**). Unconditional passive maker PnL is **`-0.72` to `-0.84` ticks/fill BEFORE fees** across every latency (`1ms`–`50ms`) and both placement modes (`step_in` at `Q = 0` inside spread and `join_bbo` behind existing queue; all $t < -6.0$).
4. **No robust OOS edge after multiple-testing control:** Across 27 strictly OOS trading days (`Oct 15 – Nov 20`), causal DHO filters (`Low ζ_turn Q1`, `High k_sym Q4`) lose `-0.43` to `-1.18` ticks/fill net of CME member fees (`$1.00` RT = `0.08` ticks). No regime clears Bonferroni significance across the 24 tested OOS latency × filter cells.

---

## 2. Part 1: Sub-Second Relaxation Physics (`0ms – 10s`)

![Sub-Second Mid-Price Relaxation and Spread Collapse](figures/fig4_subsecond_relaxation.png)

### Spread Refill Speed (`spread ≥ 2 ticks` → `1 tick`, $N = 25,966$)
- **Percentiles:** `p10 = 0.00 ms`, `p25 = 0.01 ms`, **`p50 = 0.06 ms`**, `p75 = 0.3 ms`, `p90 = 2.4 ms`, `p95 = 6.2 ms`, `p99 = 19.2 ms`.
- **Still wide (`≥ 2 ticks`):** `16.0%` at `1ms` | `6.0%` at `5ms` | `0.9%` at `20ms` | `0.1%` at `50ms` | `0.0%` at `≥ 100ms`.

### Ensemble Trajectories by Sweep Microstructure (`ES.c.0`, 37 Sessions)

| Sweep Regime | $N$ | $y(10\text{ms})$ | $y(100\text{ms})$ | $y(500\text{ms})$ | $y(2\text{s})$ | $y(10\text{s})$ | `rev_1s` (tk, $t$) | `rev_10s` (tk, $t$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **All Sweeps** | 25,966 | 1.047 | 1.049 | 1.052 | 1.062 | 1.085 | `-0.146` (-8.90) | `-0.205` (-4.97) |
| **Trade-Driven (`trade_share ≥ 0.70`)** | 2,394 | 1.141 | 1.165 | 1.161 | 1.161 | 1.179 | **`-0.412` (-6.88)** | **`-0.449` (-2.98)** |
| **Mixed (`0.10 < trade_share < 0.70`)** | 20,587 | 1.043 | 1.043 | 1.047 | 1.058 | 1.080 | `-0.134` (-7.16) | `-0.187` (-3.88) |
| **Cancel-Driven (`trade_share ≤ 0.10`)** | 2,985 | 1.000 | 1.003 | 0.999 | 1.011 | 1.049 | `-0.015` (-0.41) | `-0.129` (-1.78) |
| **Wide Vacuum (`spread_t0 ≥ 3 ticks`)** | 1,428 | 1.165 | 1.184 | 1.185 | 1.200 | 1.112 | `-0.453` (-4.89) | `-0.203` (-1.20) |
| **Large Sweep (`amp ≥ 4 ticks`)** | 370 | 1.063 | 1.119 | 1.115 | 1.105 | 1.032 | `-0.564` (-2.21) | `-0.116` (-0.28) |
| **Persistent Vacuum (`refill ≥ 20ms`)** | 244 | 1.000 | 1.007 | 0.990 | 1.049 | 1.054 | `-0.113` (-0.53) | `-0.086` (-0.22) |

### Sub-Second Causal Regressions (CR1 Date-Clustered, Controlling for $\log\hat{\sigma}_{1\text{s}}$ & $\log|\Delta P_0|$)
- **`trade_share` (aggressor share of burst):** strongly **negative** (more continuation / less reversion): `100ms` $t = -7.57$, `500ms` $t = -5.11$, `2s` $t = -3.82$.
- **`ofi_align` (signed aggressor alignment):** negative across all horizons: `100ms` $t = -4.19$, `500ms` $t = -3.45$, `10s` $t = -2.03$.
- **Pre-sweep DHO proxies:** `log_k_sym`, `log_gamma_ratio`, and `log_m_run` are completely null (`|t| ≤ 1.10`) at all sub-second horizons. `log_gamma_turn` shows a tiny `+0.05`–`+0.11` tick positive partial effect at `100ms–500ms` ($t = +2.25, +2.44$, `r(sigma) = +0.93`) that vanishes completely by `2s` ($t = +0.27$) and `10s` ($t = +0.82$).

---

## 3. Part 2: Conservative FIFO Passive Maker Simulation

![Latency Decay, Adverse Selection, and Maker PnL](figures/fig5_maker_latency_adverse_selection.png)

Simulation rules (zero optimistic fill bias):
- **`STEP_IN`:** At `t_arr = t_sweep + L`, if `spread(t_arr) ≥ 2 ticks`, post passive limit order 1 tick inside the spread (`Q_ahead = 0`, front of queue); otherwise skip.
- **`JOIN_BBO`:** Always post passively at the swept-side BBO behind existing resting queue `Q_ahead = bbo_sz(t_arr)` (no credit for cancels ahead of us).
- **Fill rule (`2.0s` timeout):** Filled only when price trades strictly through `P_lim`, opposing BBO touches/crosses `P_lim`, or cumulative aggressor trade volume at `P_lim` exceeds `Q_ahead`.
- **Exit rules:** Marketable exit at actual opposing BBO at `t_fill + {1s, 5s, 10s}`, plus a `2-tick` passive profit-target (`PT2`, filled conservatively only when opposing quote reaches `P_tgt` within 10s, else flatten at 10s).

### Unconditional Passive Maker Performance Across Latencies (All 37 Sessions)

| Mode | Latency | Placed % | Fill % \| Plc | Fills | Med Fill (ms) | Adv. Sel. (`Fil` vs `Unf` 10s) | PnL `1s` (tk, $t$) | PnL `10s` (tk, $t$) | PnL `PT2` (tk, $t$) | Net Member (`10s`) | Net Retail (`10s`) |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| **`STEP_IN`** | 1 ms | 29.2% | 95.8% | 7,263 | 6.4 | `-0.33` vs `+3.37` (`-3.70`) | `-0.753` (-22.08) | `-0.822` (-10.01) | `-0.571` (-8.98) | **-0.902** | **-1.142** |
| **`STEP_IN`** | 5 ms | 20.1% | 97.0% | 5,068 | 6.5 | `-0.26` vs `+5.28` (`-5.54`) | `-0.789` (-16.88) | `-0.775` (-6.08) | `-0.598` (-8.58) | **-0.855** | **-1.095** |
| **`STEP_IN`** | 20 ms | 13.6% | 97.6% | 3,454 | 9.4 | `-0.26` vs `+4.52` (`-4.79`) | `-0.726` (-14.30) | `-0.786` (-6.77) | `-0.431` (-3.85) | **-0.866** | **-1.106** |
| **`STEP_IN`** | 50 ms | 12.4% | 97.5% | 3,140 | 12.9 | `-0.27` vs `+6.32` (`-6.60`) | `-0.734` (-15.97) | `-0.830` (-8.68) | `-0.367` (-4.97) | **-0.910** | **-1.150** |
| **`JOIN_BBO`** | 1 ms | 100.0% | 78.3% | 20,331 | 84.2 | `-1.01` vs `+2.71` (`-3.72`) | `-0.744` (-36.66) | `-0.843` (-21.00) | `-0.592` (-12.75) | **-0.923** | **-1.163** |
| **`JOIN_BBO`** | 5 ms | 100.0% | 80.4% | 20,877 | 81.1 | `-0.90` vs `+2.65` (`-3.55`) | `-0.724` (-35.91) | `-0.791` (-20.04) | `-0.558` (-11.91) | **-0.871** | **-1.111** |
| **`JOIN_BBO`** | 20 ms | 100.0% | 80.7% | 20,958 | 90.9 | `-0.88` vs `+2.64` (`-3.53`) | `-0.727` (-38.09) | `-0.787` (-14.66) | `-0.565` (-11.83) | **-0.867** | **-1.107** |
| **`JOIN_BBO`** | 50 ms | 100.0% | 80.6% | 20,916 | 105.5 | `-0.90` vs `+2.68` (`-3.58`) | `-0.741` (-32.78) | `-0.797` (-16.59) | `-0.532` (-11.31) | **-0.877** | **-1.117** |

---

## 4. Part 3: Regime Breakdown & Expanding-Window OOS Verdict (`27 OOS Days`)

![Passive Maker PnL by Sweep Regime](figures/fig6_maker_regime_pnl.png)

Evaluating strictly OOS on `2026-10-15` – `2026-11-20` (27 trading days, 10-day initial warmup):
- **Causal DHO filters (`Low ζ_turn Q1`, `High k_sym Q4`):** Consistently negative across all latencies and both placement modes (`-0.43` to `-1.18` ticks/fill net of CME member fees, Sharpe `-2.77` to `-14.74`).
- **Sweep-physics filters (`Trade-Driven`, `Wide Vacuum`, `Large Sweep`):**
  - `JOIN_BBO @ 1ms` loses significantly in every single subset (`-0.71` to `-1.13` ticks net of member fees, all $t \le -1.40$, most $t < -4.4$).
  - Under `STEP_IN`, only two small-sample cells turn positive OOS (`Large Sweep` at `5ms`: $N=82$, `+0.835` tk net member, $t = +1.08$, collapsing to `-2.84` tk at `20ms`; `Wide Vacuum` at `20ms`: $N=119$, `+1.676` tk net member, $t = +1.86$, yet `-0.10` to `-0.17` tk at `1ms` and `5ms`). Neither is consistent across adjacent latencies or statistically significant after multiple-testing adjustment across the 24 tested OOS cells.

### Bottom-Line Microstructure Conclusion
Combining the 1-second multi-asset study ([EMPIRICAL_STUDY_REPORT.md](EMPIRICAL_STUDY_REPORT.md)) with this nanosecond sweep & maker study closes the entire empirical loop cleanly:
- **Physical cause of failure:** In modern electronic futures (`ES.c.0`), aggressive sweeps carry **immediate sub-second informed continuation** (`+5%` to `+17%` over `1–100ms`), resting spreads close in **`60 microseconds`**, and **`95–96%` of 1-second `>3σ` moves persist permanently**.
- **Execution consequence:** Both **taker fading** (paying `~1.32` ticks of spread+fees against `~0.17` ticks of 10s gross reversion) and **passive maker fading** (suffering `-3.5` to `-6.6` ticks of adverse selection between filled and unfilled sweeps, netting `-0.85` to `-1.17` ticks/fill) fail decisively out-of-sample.
