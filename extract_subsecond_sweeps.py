"""Parallel 37-session ES.c.0 sub-second sweep extractor & tick-level passive maker simulator.

Detects exact nanosecond liquidity-vacuum sweeps (F_LAST transition from 1-tick spread to
>= 2-tick spread with >= 2-tick mid displacement over prior 100ms), separates trade-driven
sweeps from cancel-driven quote pulls, captures millisecond relaxation paths (0ms..10s),
and runs exact tick-by-tick conservative FIFO passive maker simulations across latencies
L in {1ms, 5ms, 20ms, 50ms}.

Outputs (cached in data/processed/):
  - subsecond_sweeps.parquet : per-sweep causal proxies, microstructure flags, & maker outcomes
  - subsecond_paths.npz      : (N, len(SAMPLE_MS)) mid-price y(tau) & spread S(tau) trajectories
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
TICK = 0.25
POINT_VALUE = 50.0
NS_PER_MS = 1_000_000
NS_PER_S = 1_000_000_000

# Sub-second to 10-second trajectory sampling grid (ms)
SAMPLE_MS = np.array(
    [
        0, 1, 2, 5, 10, 15, 20, 30, 50, 75, 100, 150, 200, 300, 400, 500,
        750, 1000, 1250, 1500, 2000, 3000, 5000, 7500, 10000,
    ],
    dtype=np.int64,
)
LATENCIES_MS = [1, 5, 20, 50]
FILL_TIMEOUT_MS = 2000  # Cancel unfilled passive order after 2.0 seconds


def event_time_persistence(signs: np.ndarray) -> tuple[float, float]:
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


def load_es_arrays(path: Path) -> dict[str, np.ndarray]:
    """Stream one ES.c.0 mbp-10 file into compact numpy arrays for exact nanosecond simulation."""
    store = db.DBNStore.from_file(path)

    # F_LAST book arrays
    fl_ts: list[np.ndarray] = []
    fl_b0: list[np.ndarray] = []
    fl_a0: list[np.ndarray] = []
    fl_bsz0: list[np.ndarray] = []
    fl_asz0: list[np.ndarray] = []
    fl_k_sym: list[np.ndarray] = []
    fl_d3: list[np.ndarray] = []

    # Event-level flow arrays (trades, top-3 adds, top-3 cancels)
    tr_ts: list[np.ndarray] = []
    tr_px: list[np.ndarray] = []
    tr_sz: list[np.ndarray] = []
    tr_sgn: list[np.ndarray] = []

    add_ts: list[np.ndarray] = []
    add_sz: list[np.ndarray] = []
    can_ts: list[np.ndarray] = []
    can_sz: list[np.ndarray] = []

    for chunk in store.to_df(count=500_000):
        ts = chunk.index.view("int64")
        action = chunk["action"].to_numpy()
        side = chunk["side"].to_numpy()
        depth = chunk["depth"].to_numpy()
        size = chunk["size"].to_numpy().astype(np.float32)
        price = chunk["price"].to_numpy().astype(np.float64)
        flags = chunk["flags"].to_numpy()

        # Trades
        is_t = action == "T"
        if is_t.any():
            sgn = np.where(side[is_t] == "B", 1, np.where(side[is_t] == "A", -1, 0)).astype(np.int8)
            valid_t = sgn != 0
            if valid_t.any():
                tr_ts.append(ts[is_t][valid_t])
                tr_px.append(price[is_t][valid_t])
                tr_sz.append(size[is_t][valid_t])
                tr_sgn.append(sgn[valid_t])

        # Top-3 passive adds / cancels
        is_a = (action == "A") & (depth <= 2)
        if is_a.any():
            add_ts.append(ts[is_a])
            add_sz.append(size[is_a])

        is_c = (action == "C") & (depth <= 2)
        if is_c.any():
            can_ts.append(ts[is_c])
            can_sz.append(size[is_c])

        # F_LAST book states
        is_l = (flags & int(db.RecordFlags.F_LAST)) != 0
        if is_l.any():
            b0 = chunk["bid_px_00"].to_numpy()[is_l]
            a0 = chunk["ask_px_00"].to_numpy()[is_l]
            valid = np.isfinite(b0) & np.isfinite(a0) & (a0 > b0)
            if valid.any():
                idx = np.flatnonzero(is_l)[valid]
                b0v = chunk["bid_px_00"].to_numpy()[idx]
                a0v = chunk["ask_px_00"].to_numpy()[idx]
                b4v = chunk["bid_px_04"].to_numpy()[idx]
                a4v = chunk["ask_px_04"].to_numpy()[idx]
                bv5 = sum(chunk[f"bid_sz_0{i}"].to_numpy()[idx] for i in range(5)).astype(np.float32)
                av5 = sum(chunk[f"ask_sz_0{i}"].to_numpy()[idx] for i in range(5)).astype(np.float32)
                d3 = sum(
                    chunk[f"bid_sz_0{i}"].to_numpy()[idx] + chunk[f"ask_sz_0{i}"].to_numpy()[idx]
                    for i in range(3)
                ).astype(np.float32)
                b_span = np.maximum((b0v - b4v) / TICK, 1.0) + 1.0
                a_span = np.maximum((a4v - a0v) / TICK, 1.0) + 1.0
                ksym = (0.5 * (bv5 / b_span + av5 / a_span)).astype(np.float32)

                fl_ts.append(ts[idx])
                fl_b0.append(b0v)
                fl_a0.append(a0v)
                fl_bsz0.append(chunk["bid_sz_00"].to_numpy()[idx].astype(np.float32))
                fl_asz0.append(chunk["ask_sz_00"].to_numpy()[idx].astype(np.float32))
                fl_k_sym.append(ksym)
                fl_d3.append(d3)

    return {
        "fl_ts": np.concatenate(fl_ts),
        "fl_b0": np.concatenate(fl_b0),
        "fl_a0": np.concatenate(fl_a0),
        "fl_bsz0": np.concatenate(fl_bsz0),
        "fl_asz0": np.concatenate(fl_asz0),
        "fl_k_sym": np.concatenate(fl_k_sym),
        "fl_d3": np.concatenate(fl_d3),
        "tr_ts": np.concatenate(tr_ts),
        "tr_px": np.concatenate(tr_px),
        "tr_sz": np.concatenate(tr_sz),
        "tr_sgn": np.concatenate(tr_sgn),
        "add_ts": np.concatenate(add_ts),
        "add_sz": np.concatenate(add_sz),
        "can_ts": np.concatenate(can_ts),
        "can_sz": np.concatenate(can_sz),
    }


def simulate_maker_trade(
    t_arr: int,
    sgn: float,
    mode: str,
    fl_ts: np.ndarray,
    fl_b0: np.ndarray,
    fl_a0: np.ndarray,
    fl_bsz0: np.ndarray,
    fl_asz0: np.ndarray,
    tr_ts: np.ndarray,
    tr_px: np.ndarray,
    tr_sz: np.ndarray,
    tr_sgn: np.ndarray,
) -> dict[str, float]:
    """Conservative tick-by-tick FIFO passive maker simulation fading a sweep of sign `sgn`.

    sgn = +1 (upward sweep) -> we SELL passively to fade, and later BUY back to exit.
    sgn = -1 (downward sweep) -> we BUY passively to fade, and later SELL to exit.

    Modes:
      - 'step_in': if spread(t_arr) >= 2 ticks, post strictly inside spread (1 tick better than BBO)
                   with queue ahead Q = 0. If spread already collapsed to 1 tick, skip (not placed).
      - 'join_bbo': always post at BBO (ask_0 for sell / bid_0 for buy) behind existing queue Q = bbo_sz.

    Fill rule (conservative, no credit for cancels ahead of us):
      - Filled at earliest event in [t_arr, t_arr + 2000ms] where:
        (a) market trades strictly through P_lim (or opposing BBO reaches/crosses P_lim), OR
        (b) cumulative aggressor trade volume at P_lim exceeds Q_ahead (for Q_ahead == 0, any trade at P_lim fills).
    """
    # Book state at exact arrival timestamp t_arr (last F_LAST <= t_arr)
    idx_arr = int(np.searchsorted(fl_ts, t_arr, side="right")) - 1
    if idx_arr < 0:
        return {"placed": 0.0, "filled": 0.0, "fill_ms": np.nan, "pnl_1s_tk": np.nan, "pnl_5s_tk": np.nan, "pnl_10s_tk": np.nan, "pnl_pt2_tk": np.nan}

    b_arr = float(fl_b0[idx_arr])
    a_arr = float(fl_a0[idx_arr])
    sp_arr = a_arr - b_arr

    if mode == "step_in":
        if sp_arr < 2.0 * TICK - 1e-9:
            return {"placed": 0.0, "filled": 0.0, "fill_ms": np.nan, "pnl_1s_tk": np.nan, "pnl_5s_tk": np.nan, "pnl_10s_tk": np.nan, "pnl_pt2_tk": np.nan}
        p_lim = (a_arr - TICK) if sgn > 0 else (b_arr + TICK)
        q_ahead = 0.0
    elif mode == "join_bbo":
        p_lim = a_arr if sgn > 0 else b_arr
        q_ahead = float(fl_asz0[idx_arr] if sgn > 0 else fl_bsz0[idx_arr])
    else:
        raise ValueError(mode)

    t_deadline = t_arr + FILL_TIMEOUT_MS * NS_PER_MS

    # 1) Earliest book-cross fill (opposing BBO reaches P_lim)
    f_start = idx_arr + 1
    f_end = int(np.searchsorted(fl_ts, t_deadline, side="right"))
    t_fill_book = t_deadline + 1
    if f_start < f_end:
        if sgn > 0:
            hits = np.flatnonzero(fl_b0[f_start:f_end] >= p_lim - 1e-9)
        else:
            hits = np.flatnonzero(fl_a0[f_start:f_end] <= p_lim + 1e-9)
        if len(hits) > 0:
            t_fill_book = int(fl_ts[f_start + hits[0]])

    # 2) Earliest trade-through or FIFO queue depletion fill
    t_start = int(np.searchsorted(tr_ts, t_arr, side="right"))
    t_end = int(np.searchsorted(tr_ts, min(t_deadline, t_fill_book), side="right"))
    t_fill_tr = t_deadline + 1
    if t_start < t_end:
        px_w = tr_px[t_start:t_end]
        sz_w = tr_sz[t_start:t_end]
        sg_w = tr_sgn[t_start:t_end]
        ts_w = tr_ts[t_start:t_end]

        # Trade strictly through our price (guaranteed fill regardless of queue)
        if sgn > 0:
            thru = px_w > p_lim + 1e-9
            at_lvl = (np.abs(px_w - p_lim) < 1e-9) & (sg_w > 0)
        else:
            thru = px_w < p_lim - 1e-9
            at_lvl = (np.abs(px_w - p_lim) < 1e-9) & (sg_w < 0)

        idx_thru = int(np.flatnonzero(thru)[0]) if thru.any() else len(ts_w)
        idx_fifo = len(ts_w)
        if at_lvl.any():
            cum_at = np.cumsum(np.where(at_lvl, sz_w, 0.0))
            # If q_ahead == 0 (front of queue), first trade at level fills us (cum_at > 0)
            # If q_ahead > 0, require cumulative volume > q_ahead (conservative: ignores cancels)
            hit_q = np.flatnonzero(cum_at > q_ahead)
            if len(hit_q) > 0:
                idx_fifo = int(hit_q[0])

        best_i = min(idx_thru, idx_fifo)
        if best_i < len(ts_w):
            t_fill_tr = int(ts_w[best_i])

    t_fill = min(t_fill_book, t_fill_tr)
    if t_fill > t_deadline:
        return {"placed": 1.0, "filled": 0.0, "fill_ms": np.nan, "pnl_1s_tk": np.nan, "pnl_5s_tk": np.nan, "pnl_10s_tk": np.nan, "pnl_pt2_tk": np.nan}

    fill_ms = (t_fill - t_arr) / NS_PER_MS

    # Exit 1: Taker exits at t_fill + {1s, 5s, 10s} paying actual opposing BBO
    # (Short sell at p_lim exits by buying at ask0; long buy at p_lim exits by selling at bid0)
    pnls = {}
    for h_s in [1, 5, 10]:
        idx_ex = int(np.searchsorted(fl_ts, t_fill + h_s * NS_PER_S, side="right")) - 1
        if idx_ex < 0:
            pnls[h_s] = np.nan
        else:
            p_ex = float(fl_a0[idx_ex] if sgn > 0 else fl_b0[idx_ex])
            pnls[h_s] = (sgn * (p_lim - p_ex)) / TICK  # Gross of fee, EXACT net of spread/slippage!

    # Exit 2: Passive 2-tick profit-target limit order (p_target = p_lim - sgn * 2*TICK),
    # filled conservatively only if opposing quote touches OR trades strictly through p_target within 10s;
    # otherwise flatten aggressively at t_fill + 10s.
    p_tgt = p_lim - sgn * 2.0 * TICK
    ex_start = int(np.searchsorted(fl_ts, t_fill, side="right"))
    ex_end = int(np.searchsorted(fl_ts, t_fill + 10 * NS_PER_S, side="right"))
    hit_tgt = False
    if ex_start < ex_end:
        if sgn > 0:
            # Want to BUY at p_tgt -> guaranteed fill if ask_px_00 <= p_tgt (or bid < p_tgt)
            if (fl_a0[ex_start:ex_end] <= p_tgt + 1e-9).any():
                hit_tgt = True
        else:
            # Want to SELL at p_tgt -> guaranteed fill if bid_px_00 >= p_tgt
            if (fl_b0[ex_start:ex_end] >= p_tgt - 1e-9).any():
                hit_tgt = True
    pnl_pt2 = 2.0 if hit_tgt else pnls[10]

    return {
        "placed": 1.0,
        "filled": 1.0,
        "fill_ms": float(fill_ms),
        "pnl_1s_tk": float(pnls[1]),
        "pnl_5s_tk": float(pnls[5]),
        "pnl_10s_tk": float(pnls[10]),
        "pnl_pt2_tk": float(pnl_pt2),
    }


def process_session(file_str: str) -> tuple[list[dict], np.ndarray, np.ndarray]:
    path = Path(file_str)
    date_str = path.name.replace(".dbn.zst", "")
    d = load_es_arrays(path)

    fl_ts = d["fl_ts"]
    fl_b0 = d["fl_b0"]
    fl_a0 = d["fl_a0"]
    fl_mid = 0.5 * (fl_b0 + fl_a0)
    fl_sp = fl_a0 - fl_b0

    # Atomic market orders (group identical ts_event) for event-time m_hat
    tr_ts = d["tr_ts"]
    tr_sv = d["tr_sgn"].astype(np.float64) * d["tr_sz"].astype(np.float64)
    new_mo = np.empty(len(tr_ts), dtype=bool)
    new_mo[0] = True
    new_mo[1:] = tr_ts[1:] != tr_ts[:-1]
    mo_starts = np.flatnonzero(new_mo)
    mo_ts = tr_ts[mo_starts]
    mo_sv = np.add.reduceat(tr_sv, mo_starts)
    nz = mo_sv != 0.0
    mo_ts = mo_ts[nz]
    mo_sign = np.sign(mo_sv[nz])

    # Pre-compute prefix sums for O(log N) causal pre-shock flow lookups!
    add_ts, add_cs = d["add_ts"], np.concatenate([[0.0], np.cumsum(d["add_sz"], dtype=np.float64)])
    can_ts, can_cs = d["can_ts"], np.concatenate([[0.0], np.cumsum(d["can_sz"], dtype=np.float64)])
    tr_cs = np.concatenate([[0.0], np.cumsum(d["tr_sz"], dtype=np.float64)])
    tr_sv_cs = np.concatenate([[0.0], np.cumsum(tr_sv, dtype=np.float64)])

    # 1-second grid strictly for causal 5-min rolling sigma_1s
    t0_sec = int((fl_ts[0] // NS_PER_S) * NS_PER_S)
    t_end_sec = int((fl_ts[-1] // NS_PER_S) * NS_PER_S)
    sec_grid = np.arange(t0_sec, t_end_sec + NS_PER_S, NS_PER_S, dtype=np.int64)
    sec_idx = np.clip(np.searchsorted(fl_ts, sec_grid, side="right") - 1, 0, len(fl_ts) - 1)
    mid_1s = fl_mid[sec_idx]
    ret_1s = np.diff(mid_1s, prepend=mid_1s[0])
    sig_1s_ser = np.sqrt(pd.Series(ret_1s**2).rolling(300, min_periods=120).mean()).shift(1).to_numpy()

    # DST-aware ET clock time for each second in sec_grid -> fast macro/open/close mask
    sec_et = pd.to_datetime(sec_grid, utc=True).tz_convert(NY_TZ)
    et_mins_1s = sec_et.hour.to_numpy() * 60 + sec_et.minute.to_numpy() + sec_et.second.to_numpy() / 60.0
    is_wed = bool(sec_et[0].weekday() == 2)
    excl_1s = (
        (et_mins_1s < 575.0)
        | (et_mins_1s > 955.0)
        | ((et_mins_1s >= 599.0) & (et_mins_1s <= 605.0))
        | ((et_mins_1s >= 779.0) & (et_mins_1s <= 785.0))
        | ((et_mins_1s >= 839.0) & (et_mins_1s <= (875.0 if is_wed else 855.0)))
    )

    # Detect exact nanosecond F_LAST transitions: spread(i-1) == 1 tick -> spread(i) >= 2 ticks
    wide_trans = np.flatnonzero((fl_sp[1:] >= 2.0 * TICK - 1e-9) & (fl_sp[:-1] <= TICK + 1e-9)) + 1

    # Filter transitions: require directional mid displacement >= 2 ticks vs 100ms prior,
    # non-excluded ET window, >= 31s from session start and >= 15s before session end, 5s cooldown
    recs: list[dict] = []
    y_paths: list[np.ndarray] = []
    sp_paths: list[np.ndarray] = []

    last_sweep_ts = -1
    session_start_ns = int(fl_ts[0])
    session_end_ns = int(fl_ts[-1])

    for i in wide_trans:
        ts_sw = int(fl_ts[i])
        if ts_sw - session_start_ns < 31 * NS_PER_S or session_end_ns - ts_sw < 15 * NS_PER_S:
            continue
        if last_sweep_ts > 0 and (ts_sw - last_sweep_ts) < 5 * NS_PER_S:
            continue

        sec_pos = int((ts_sw - t0_sec) // NS_PER_S)
        if sec_pos < 0 or sec_pos >= len(excl_1s) or excl_1s[sec_pos]:
            continue
        sig_cur = float(sig_1s_ser[sec_pos])
        if not np.isfinite(sig_cur) or sig_cur <= 0:
            continue

        # Pre-sweep reference 100ms earlier
        i_pre = int(np.searchsorted(fl_ts, ts_sw - 100 * NS_PER_MS, side="right")) - 1
        if i_pre < 0:
            continue
        p_pre = float(fl_mid[i_pre])
        p_0 = float(fl_mid[i])
        dp = p_0 - p_pre
        amp = abs(dp)
        if amp < 2.0 * TICK - 1e-9:
            continue
        sgn = 1.0 if dp > 0 else -1.0

        last_sweep_ts = ts_sw

        # Sweep-burst microstructure in [ts_sw - 50ms, ts_sw]: trade-driven vs cancel-driven!
        t_b0 = ts_sw - 50 * NS_PER_MS
        it0 = int(np.searchsorted(tr_ts, t_b0, side="left"))
        it1 = int(np.searchsorted(tr_ts, ts_sw, side="right"))
        burst_tr_vol = float(tr_cs[it1] - tr_cs[it0])
        burst_sv_signed = float(sgn * (tr_sv_cs[it1] - tr_sv_cs[it0]))
        ic0 = int(np.searchsorted(can_ts, t_b0, side="left"))
        ic1 = int(np.searchsorted(can_ts, ts_sw, side="right"))
        burst_can_vol = float(can_cs[ic1] - can_cs[ic0])

        # Trade share of total burst depletion (high = aggressive sweep; low = HFT cancel pull)
        trade_share = burst_tr_vol / max(burst_tr_vol + burst_can_vol, 1.0)
        ofi_align = burst_sv_signed / max(burst_tr_vol, 1.0)

        # Strictly causal pre-sweep proxies on [ts_sw - 31s, ts_sw - 1s)
        w0 = ts_sw - 31 * NS_PER_S
        w1 = ts_sw - 1 * NS_PER_S
        w10 = ts_sw - 11 * NS_PER_S

        ia0, ia1 = int(np.searchsorted(add_ts, w0)), int(np.searchsorted(add_ts, w1))
        ic_p0, ic_p1 = int(np.searchsorted(can_ts, w0)), int(np.searchsorted(can_ts, w1))
        it_p0, it_p1 = int(np.searchsorted(tr_ts, w0)), int(np.searchsorted(tr_ts, w1))
        add_pre = float(add_cs[ia1] - add_cs[ia0])
        can_pre = float(can_cs[ic_p1] - can_cs[ic_p0])
        tr_pre = float(tr_cs[it_p1] - tr_cs[it_p0])

        if0, if1 = int(np.searchsorted(fl_ts, w10)), int(np.searchsorted(fl_ts, w1))
        if if1 > if0:
            # Sample uniformly up to 200 snapshots in [t-11s, t-1s) for fast accurate mean
            step = max(1, (if1 - if0) // 200)
            k_sym_pre = float(np.mean(d["fl_k_sym"][if0:if1:step]))
            d3_pre = float(np.mean(d["fl_d3"][if0:if1:step]))
        else:
            k_sym_pre = float(d["fl_k_sym"][max(if0 - 1, 0)])
            d3_pre = float(d["fl_d3"][max(if0 - 1, 0)])

        im0, im1 = int(np.searchsorted(mo_ts, w0)), int(np.searchsorted(mo_ts, w1))
        rho1_pre, m_run_pre = event_time_persistence(mo_sign[im0:im1])

        gamma_raw = add_pre / 30.0
        gamma_turn = gamma_raw / max(d3_pre, 1.0)
        gamma_ratio = add_pre / max(can_pre + tr_pre, 1.0)

        # Sub-second trajectory on SAMPLE_MS [0ms .. 10,000ms]
        sample_ns = ts_sw + SAMPLE_MS * NS_PER_MS
        s_idx = np.clip(np.searchsorted(fl_ts, sample_ns, side="right") - 1, 0, len(fl_ts) - 1)
        mids_s = fl_mid[s_idx]
        sps_s = fl_sp[s_idx]
        y_s = sgn * (mids_s - p_pre) / amp
        sp_ticks_s = sps_s / TICK

        # Measure exact time until spread collapses back to 1 tick (ms)
        i_refill_end = int(np.searchsorted(fl_ts, ts_sw + 10 * NS_PER_S, side="right"))
        refill_hits = np.flatnonzero(fl_sp[i + 1 : i_refill_end] <= TICK + 1e-9)
        if len(refill_hits) > 0:
            refill_ms = float((fl_ts[i + 1 + refill_hits[0]] - ts_sw) / NS_PER_MS)
        else:
            refill_ms = 10000.0

        row = {
            "date": date_str,
            "ts_ns": ts_sw,
            "sgn": sgn,
            "amp_ticks": amp / TICK,
            "spread_t0_ticks": float(fl_sp[i] / TICK),
            "sigma_1s_ticks": sig_cur / TICK,
            "burst_tr_vol": burst_tr_vol,
            "burst_can_vol": burst_can_vol,
            "trade_share": trade_share,
            "ofi_align": ofi_align,
            "refill_ms": refill_ms,
            "k_sym": k_sym_pre,
            "gamma_raw": gamma_raw,
            "gamma_turn": gamma_turn,
            "gamma_ratio": gamma_ratio,
            "rho1_sign": rho1_pre,
            "m_run": m_run_pre,
            # Gross mid reversion from t_sweep (in ticks)
            "rev_10ms_tk": float(-sgn * (mids_s[4] - p_0) / TICK),
            "rev_50ms_tk": float(-sgn * (mids_s[8] - p_0) / TICK),
            "rev_100ms_tk": float(-sgn * (mids_s[10] - p_0) / TICK),
            "rev_500ms_tk": float(-sgn * (mids_s[15] - p_0) / TICK),
            "rev_1s_tk": float(-sgn * (mids_s[17] - p_0) / TICK),
            "rev_2s_tk": float(-sgn * (mids_s[20] - p_0) / TICK),
            "rev_5s_tk": float(-sgn * (mids_s[22] - p_0) / TICK),
            "rev_10s_tk": float(-sgn * (mids_s[24] - p_0) / TICK),
            "y_100ms": float(y_s[10]),
            "y_500ms": float(y_s[15]),
            "y_2s": float(y_s[20]),
            "y_10s": float(y_s[24]),
            "overshot_2s": float(np.min(y_s[:21]) < 0.0),
            "overshot_10s": float(np.min(y_s) < 0.0),
        }

        # Run exact passive maker simulations across all latencies and both placement modes
        for lat in LATENCIES_MS:
            t_arr = ts_sw + lat * NS_PER_MS
            for mode in ["step_in", "join_bbo"]:
                sim = simulate_maker_trade(
                    t_arr, sgn, mode,
                    fl_ts, fl_b0, fl_a0, d["fl_bsz0"], d["fl_asz0"],
                    tr_ts, d["tr_px"], d["tr_sz"], d["tr_sgn"],
                )
                pfx = f"{mode}_{lat}ms"
                for k_s, v_s in sim.items():
                    row[f"{pfx}_{k_s}"] = v_s

        recs.append(row)
        y_paths.append(y_s.astype(np.float32))
        sp_paths.append(sp_ticks_s.astype(np.float32))

    if y_paths:
        return recs, np.vstack(y_paths), np.vstack(sp_paths)
    return [], np.empty((0, len(SAMPLE_MS)), dtype=np.float32), np.empty((0, len(SAMPLE_MS)), dtype=np.float32)


def main() -> None:
    t0 = time.time()
    files = sorted(str(p) for p in Path("data/raw/ES_c_0/mbp-10").glob("*.dbn.zst"))
    print(f"Scanning {len(files)} ES.c.0 sessions for nanosecond spread-widening sweeps (6 workers)...")

    res_by_f: dict[str, tuple[list[dict], np.ndarray, np.ndarray]] = {}
    done = 0
    with ProcessPoolExecutor(max_workers=min(6, os.cpu_count() or 4)) as ex:
        futs = {ex.submit(process_session, f): f for f in files}
        for fut in as_completed(futs):
            f = futs[fut]
            recs, yp, spp = fut.result()
            res_by_f[f] = (recs, yp, spp)
            done += 1
            if done % 8 == 0 or done == len(files):
                print(
                    f"  [{done:2d}/{len(files)}] {Path(f).name} -> {len(recs):4d} sweeps ({time.time()-t0:.1f}s)",
                    flush=True,
                )

    all_recs = []
    all_y = []
    all_sp = []
    for f in sorted(res_by_f.keys()):
        recs, yp, spp = res_by_f[f]
        all_recs.extend(recs)
        if len(yp) > 0:
            all_y.append(yp)
            all_sp.append(spp)

    df = pd.DataFrame(all_recs).sort_values("ts_ns").reset_index(drop=True)
    Y = np.vstack(all_y)
    SP = np.vstack(all_sp)

    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / "subsecond_sweeps.parquet", index=False)
    np.savez_compressed(out_dir / "subsecond_paths.npz", sample_ms=SAMPLE_MS, Y=Y, SP=SP)

    print(f"\nDone in {time.time()-t0:.1f}s! Extracted {len(df):,} nanosecond spread-widening sweeps across {len(files)} ES.c.0 sessions.")
    print(
        f"  Median amp={df['amp_ticks'].median():.1f} ticks | spread_t0={df['spread_t0_ticks'].median():.1f} ticks | "
        f"median refill_ms={df['refill_ms'].median():.1f} ms | median trade_share={df['trade_share'].median():.2f}"
    )


if __name__ == "__main__":
    main()
