# DHO Limit Order Book Relaxation Research

Research workspace for **Modelling Limit Order Book Relaxation After Liquidity Shocks as a Damped Harmonic Oscillator** (Zachary Tarleton).

## Research Setup

- **Physical model:** Treat post-shock mid-price displacement $x(t) = P(t) - P_{\text{eq}}$ after an aggressive liquidity sweep (`> 3σ` 1-second mid-price move, excluding macro releases) as a forced damped harmonic oscillator:
  $$\ddot{x}(t) + 2\zeta\omega_0 \dot{x}(t) + \omega_0^2 x(t) = \frac{F_{\text{ext}}(t)}{m}, \qquad \omega_0 = \sqrt{\frac{k}{m}}, \qquad \zeta = \frac{\gamma}{2\sqrt{mk}}$$
- **Pre-shock state proxies (strictly causal, measured prior to shock):**
  - $\hat{k}$: local order-book depth slope ($\Delta V / \Delta P$)
  - $\hat{\gamma}$: passive quote replenishment rate
  - $\hat{m}$: short-horizon trade-flow persistence
- **Validation & falsification:**
  - Expanding / rolling out-of-sample test comparing the $\zeta$-conditioned fade strategy (entry once $\dot{x}(t)$ slows/reverses) against an unconditional contrarian baseline fading every $3\sigma$ shock equally.
  - Rejection criteria: (1) no statistically significant separation in post-shock reversion/overshoot trajectories conditioned on $\hat{k}, \hat{\gamma}$ vs unconditional baseline, or (2) gross reversion in the target regime fails to clear realistic half-spread + fee hurdles OOS.
- **Note to check in proposal draft:** Verify the algebra of $\zeta = \gamma / (2\sqrt{mk})$ ($\partial\zeta/\partial k < 0$) and the mapping between overdamped/underdamped regimes vs permanent $P_{\text{eq}}$ shifts, plus populate the `References` section.

## Data Plan (Databento CME Globex `GLBX.MDP3`)

Using Databento's free \$125 historical credit for nanosecond-stamped CME futures (`ES.c.0`, `MES.c.0`, `NQ.c.0`, `ZN.c.0`, `mbp-10` or `mbo`).

### Step 1: Check Cost Before Downloading (\$0.00)

```powershell
cd "c:\Files\Quant work\DHO-LOB-Research"
$env:DATABENTO_API_KEY = "db-your-key-here"
uv run --with databento python check_databento_cost.py
```

## Completed Dataset & Empirical Results

- **Downloaded sample (`data/raw/`, gitignored):** 79 complete single-contract RTH `mbp-10` sessions (`2026-10-01` – `2026-11-20`, zero rolls): `37 ES.c.0` (9.11 GB), `35 ZN.c.0` (2.41 GB), `7 NQ.c.0` (4.47 GB), extracting **6,539 shocks** into `data/processed/`.
- **Reports & Notes:**
  - [DHO_FORMULATION_CHECK.md](DHO_FORMULATION_CHECK.md): Exact $\zeta = \gamma / (2\sqrt{mk})$ partial-derivative checks, permanent-impact identifiability, proxy refinements, and literature references.
  - [EMPIRICAL_STUDY_REPORT.md](EMPIRICAL_STUDY_REPORT.md): Full 79-session empirical results, cross-asset ensemble DHO fits, day-clustered regressions, OOS falsification verdicts, and diagnostic figures (`figures/fig1–fig3`).
  - [SUBSECOND_AND_MAKER_REPORT.md](SUBSECOND_AND_MAKER_REPORT.md): Nanosecond (`1ms–10s`) relaxation analysis and conservative FIFO passive maker simulation across 25,966 `ES.c.0` spread-widening sweeps (`figures/fig4–fig6`).
- **Pipeline Scripts:**
  - [fetch_full_sample.py](fetch_full_sample.py): DST-aware cost-capped multi-asset downloader.
  - [extract_all_shocks.py](extract_all_shocks.py): Parallel 6-worker feature & 120s `100ms` trajectory extractor.
  - [run_dho_study.py](run_dho_study.py): Cross-asset ensemble fits, CR1 date-clustered regressions, ablations, expanding/rolling OOS backtest, and plotting.
  - [extract_subsecond_sweeps.py](extract_subsecond_sweeps.py) & [analyze_subsecond_maker.py](analyze_subsecond_maker.py): Millisecond sweep extractor, conservative FIFO passive maker simulator, and OOS evaluation.
  - [run_robustness_and_tables.py](run_robustness_and_tables.py): Table 1 (662.4M events), Day+TOD fixed-effects CR1 regressions, and October-vs-November subsample stability checks.
