# DHO Formulation Check, Proxy Refinements & Literature References

Companion note for **Modelling Limit Order Book Relaxation After Liquidity Shocks as a Damped Harmonic Oscillator** (Zachary Tarleton), incorporating empirical diagnostics from the `ES.c.0` (`2026-10-20`) pilot session.

---

## 1. Exact Algebra & Partial-Derivative Signs

Starting from the forced damped harmonic oscillator for post-shock displacement $x(t) = P(t) - P_{\text{eq}}'$:

$$m\ddot{x}(t) + \gamma\dot{x}(t) + kx(t) = F_{\text{ext}}(t) \iff \ddot{x}(t) + 2\zeta\omega_0 \dot{x}(t) + \omega_0^2 x(t) = \frac{F_{\text{ext}}(t)}{m}$$

with natural frequency $\omega_0 = \sqrt{k/m}$ and dimensionless damping ratio $\zeta = \frac{\gamma}{2\sqrt{mk}}$ ($m, k, \gamma > 0$):

| Parameter | Derivative of $\zeta$ | Derivative of $\omega_0$ | Physical / LOB Regime Effect |
|---|---|---|---|
| **Replenishment / friction $\gamma$** | $\dfrac{\partial \zeta}{\partial \gamma} = \dfrac{1}{2\sqrt{mk}} > 0$ | $0$ | Higher $\gamma$ pushes toward **overdamped** ($\zeta > 1$): monotonic, sluggish return without overshoot. |
| **Book depth slope / stiffness $k$** | $\dfrac{\partial \zeta}{\partial k} = -\dfrac{\gamma}{4\sqrt{m}\,k^{3/2}} < 0$ | $\dfrac{1}{2\sqrt{mk}} > 0$ | **Key sign check:** Higher stiffness $k$ (thicker resting book) **decreases $\zeta$** and increases $\omega_0$ — pushing toward faster **underdamped** snap-back / overshoot, *not* overdamped decay. |
| **Order-flow inertia $m$** | $\dfrac{\partial \zeta}{\partial m} = -\dfrac{\gamma}{4 m^{3/2}\sqrt{k}} < 0$ | $-\dfrac{\sqrt{k}}{2 m^{3/2}} < 0$ | Higher persistence $m$ lowers both $\zeta$ and $\omega_0$ — price carries slower momentum and is more prone to overshoot past $P_{\text{eq}}'$. |

**Check in proposal draft:** Ensure every prose statement about thick vs. thin books aligns with $\partial\zeta/\partial k < 0$: a *stiff* (deep) book has stronger restoring force per tick displaced, lowering $\zeta$ (for fixed $\gamma, m$), whereas a *thin* book (low $k$) with high quote friction ($\gamma$) has high $\zeta$ (weak restoring pull).

---

## 2. Permanent Equilibrium Shifts ($\Delta P_{\text{eq}}$) vs. Overdamped Regimes

A physical overdamped oscillator ($\zeta > 1$) still returns to $x(\infty) = 0$ on the slow relaxation timescale:

$$\tau_{\text{slow}} = \frac{1}{\omega_0\left(\zeta - \sqrt{\zeta^2 - 1}\right)} \approx \frac{2\zeta}{\omega_0} = \frac{\gamma}{k} \qquad (\zeta \gg 1)$$

In a limit order book, however, aggressive order flow can carry private information (permanent price impact $\Delta P_{\text{eq}}$). The observable mid-price trajectory after a shock $\Delta P_0 = P(t_0) - P_{\text{pre}}$ decomposes as:

$$P(t_0 + \tau) - P_{\text{pre}} = \Delta P_{\text{eq}} + x(\tau), \qquad y(\tau) \equiv \frac{\operatorname{sgn}(\Delta P_0)\bigl(P(t_0 + \tau) - P_{\text{pre}}\bigr)}{|\Delta P_0|} = c + (1 - c)\,\Phi(\tau;\,\omega_0, \zeta, v_0)$$

where $c = \Delta P_{\text{eq}} / \Delta P_0$ is the permanent-impact fraction and $\Phi(0) = 1$, $\Phi(\infty) = 0$.

### Identifiability Caveat & Fix
- Over a finite window ($\tau \in [0, 30\text{s}]$), a pure overdamped decay with $\tau_{\text{slow}} \gg 30\text{s}$ and $c = 0$ is nearly collinear with a permanent information shift $c \approx 1$.
- **Recommended estimation protocol for the full 80-session study:**
  1. Fit DHO vs. 1st-order exponential ($y(\tau) = c + (1-c)e^{-\lambda \tau}$) on **regime-binned ensemble trajectories** (by causal $\hat{\zeta}$ quantiles), rather than unconstrained 4-parameter NLS on single noisy 30s paths.
  2. Anchor or cross-check $c$ at a longer post-shock horizon (e.g., $\tau = 60\text{s}$–$120\text{s}$) so permanent impact $c$ and transient damping $\zeta$ are separately identified.
  3. Keep the pre-registered `> 3σ` 1-second shock definition as the primary sample, and report an explicit **microstructure ablation** separating high-aggressor-imbalance liquidity sweeps from diffuse price drifts.

---

## 3. Causal Proxy Refinements from Pilot (`ES.c.0`, `2026-10-20`)

| Proxy | Pilot v1 Issue | Pilot v2 Fix & Diagnostic (`N = 90` shocks) |
|---|---|---|
| **$\hat{m}$ (trade-flow inertia)** | 100ms clock-bin OFI lag-1 autocorr was `-0.006` (mostly empty bins). | Collapsing simultaneous CME fills by `ts_event` into atomic market orders recovers strong event-time persistence: session-wide $\rho_1 = +0.208$ (mean run length `2.52`); pre-shock median $\rho_1 = +0.168$, `m_run = 2.42`. |
| **$\hat{\gamma}$ (quote replenishment)** | Raw `add_sz_top3 / s` had `+0.83` correlation with pre-shock volatility $\hat{\sigma}_{1\text{s}}$, confounding damping with high-vol trending bursts. | Test both turnover-normalized $\hat{\gamma}_{\text{turn}} = (\text{Adds/s}) / \text{Depth}_{\text{top3}}$ (units $\text{s}^{-1}$, matching $2\zeta\omega_0$) and vol-orthogonal resilience ratio $\hat{\gamma}_{\text{ratio}} = \text{Adds} / (\text{Cancels} + \text{Trades})$ (`corr(sigma_1s) = -0.03`), and always include $\hat{\sigma}_{1\text{s}}$ + shock amplitude as regression controls. |
| **$\hat{k}$ (LOB depth slope)** | `k_sym` has `-0.63` correlation with $\hat{\sigma}_{1\text{s}}$ (book thins in high vol). | Measure both symmetric top-5 slope $\hat{k}_{\text{sym}}$ and shocked-side slope $\hat{k}_{\text{hit}}$, and evaluate both raw composite $\hat{\zeta}$ and volatility-residualized $\hat{\zeta}_\perp$. |

---

## 4. Suggested Core References for the Proposal Draft

1. **Obizhaeva, A. A., & Wang, J. (2013).** Optimal trading strategy and supply/demand dynamics. *Journal of Financial Markets*, 16(1), 1–32. *(Canonical exponential LOB resilience model — the first-order / purely overdamped benchmark against which a second-order DHO adds inertia $m$ and underdamped overshoot.)*
2. **Bouchaud, J.-P., Gefen, Y., Potters, M., & Wyart, M. (2004).** Fluctuations and response in financial markets: the subtle nature of 'random' price changes. *Quantitative Finance*, 4(2), 176–190. *(Transient impact propagator and sign-autocorrelation interplay.)*
3. **Lillo, F., & Farmer, J. D. (2004).** The long memory of the efficient market. *Studies in Nonlinear Dynamics & Econometrics*, 8(3). *(Empirical order-flow sign persistence — direct microfoundation for trade-flow inertia $\hat{m}$.)*
4. **Bouchaud, J.-P., Bonart, J., Donier, J., & Gould, M. (2018).** *Trades, Quotes and Prices: Financial Markets Under the Microscope*. Cambridge University Press. *(Comprehensive reference on LOB depth profiles $k$, quote replenishment, and impact relaxation.)*
5. **Cont, R., Kukanov, A., & Stoikov, S. (2014).** The price impact of order book events. *Journal of Financial Econometrics*, 12(1), 47–88. *(Linear price impact from top-of-book order flow imbalance and depth scaling.)*
6. **Hasbrouck, J. (1991).** Measuring the information content of stock trades. *The Journal of Finance*, 46(1), 179–207. *(Structural VAR decomposition of permanent $\Delta P_{\text{eq}}$ vs. transient price impact.)*
7. **Kyle, A. S. (1985).** Continuous auctions and insider trading. *Econometrica*, 53(6), 1315–1335. *(Foundational permanent price impact and market depth $\lambda \sim 1/k$.)*
8. **Ponzi, A., Lillo, F., & Mantegna, R. N. (2009).** Market reaction to a bid-ask spread change: A power-law relaxation dynamics. *Physical Review E*, 80(1), 016112. *(Empirical relaxation dynamics of the limit order book after liquidity perturbations.)*
9. **Biais, B., Hillion, P., & Spatt, C. (1995).** An empirical analysis of the limit order book and the order flow in the Paris Bourse. *The Journal of Finance*, 50(5), 1655–1689. *(Empirical order-book replenishment following large trades and spread widening.)*
