"""Sequential decision rules (Lot D, PLAN_DECISION step 5, KAN-30, H6; CONTEXT 7.5).

A per-step threshold alerts as soon as one score p_t is high. A sequential rule accumulates evidence over the
decision points of the trajectory, so that several moderately suspicious steps can raise an alert that no single
step would. Every rule below is CAUSAL: its value at t reads p_0 .. p_t of the same trajectory only (L3).

    per_step      p_t (reference; alerting on p_t > c is the same as alerting on the running max > c)
    cusum         S_t = max(0, S_{t-1} + logit p_t - kappa), S_{-1} = 0 (Page, 1954): accumulates the log-odds above
                  a reference level kappa and forgets below it
    ewma          m_t = lambda p_t + (1 - lambda) m_{t-1}, m_{-1} = 0: exponentially weighted moving average
    noisy_or      1 - prod_{s <= t} (1 - p_s): probability that at least one step so far is malicious, if steps
                  were independent (they are not: it inflates with the length of the trajectory)
    top2          sum of the two largest p_s, s <= t: one isolated high step is not enough at a high threshold

A NaN score (no decision at that point) leaves the state unchanged. Rows may come in any order; values are returned
aligned with them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import logit

RULES = ("per_step", "cusum", "ewma", "noisy_or", "top2")
GRIDS = {"cusum": tuple(float(logit(x)) for x in (0.05, 0.2, 0.5)), "ewma": (0.3, 0.5, 0.7)}
EPS = 1e-6


def _matrix(rows: pd.DataFrame, score) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scores as a (trajectories x positions) matrix, NaN-padded; positions are the order of `step` within the
    trajectory. Returns (matrix, row index of each row in it, column index of each row)."""
    s = np.asarray(score, dtype=float)
    tid, r = pd.factorize(rows["trajectory_id"])
    order = np.lexsort((rows["step"].to_numpy(), tid))
    pos = np.empty(len(s), int)
    first = np.r_[0, np.flatnonzero(np.diff(tid[order])) + 1]
    run = np.repeat(first, np.diff(np.r_[first, len(order)]))
    pos[order] = np.arange(len(order)) - run
    m = np.full((len(r), pos.max() + 1), np.nan)
    m[tid, pos] = s
    return m, tid, pos


def statistic(rows: pd.DataFrame, score, rule: str, param: float | None = None) -> np.ndarray:
    """Value of the rule at each decision point (aligned with `rows`)."""
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}")
    if rule == "per_step":
        return np.asarray(score, dtype=float).copy()
    if rule in GRIDS and param is None:
        raise ValueError(f"{rule} needs its parameter (grid {GRIDS[rule]})")
    m, ti, pos = _matrix(rows, score)
    out = np.full(m.shape, np.nan)
    n = m.shape[0]
    state = np.zeros(n)
    if rule == "top2":
        state = np.full((n, 2), -np.inf)
    seen = np.zeros(n, bool)
    for j in range(m.shape[1]):
        p = m[:, j]
        ok = np.isfinite(p)
        q = np.clip(np.where(ok, p, 0.5), EPS, 1 - EPS)
        if rule == "cusum":
            state = np.where(ok, np.maximum(0.0, state + logit(q) - param), state)
        elif rule == "ewma":
            state = np.where(ok, param * q + (1 - param) * state, state)
        elif rule == "noisy_or":
            state = np.where(ok, 1 - (1 - state) * (1 - q), state)
        else:  # top2: keep the two largest
            hi = np.maximum(state[:, 0], np.where(ok, q, -np.inf))
            lo = np.where(ok, np.maximum(state[:, 1], np.minimum(state[:, 0], q)), state[:, 1])
            state = np.column_stack([hi, lo])
        seen |= ok
        val = state[:, 0] + np.where(np.isfinite(state[:, 1]), state[:, 1], 0.0) if rule == "top2" else state
        out[:, j] = np.where(seen, val, np.nan)
    return out[ti, pos]
