"""Probability calibration of the guard's scores (Lot D, PLAN_DECISION step 3, KAN-29; CONTEXT 7.5).

The base models already output calibrated probabilities (v0.1 and v0.3a: Platt on their inner out-of-fold scores).
This module RE-calibrates a score on top of that, and is used to answer two questions:

    1. do the probabilities still mean something on a domain never seen in training (leave one domain out)?
    2. what does a COMBINATION of the two checkpoints mean? noisy-or 1 - (1 - p_scan)(1 - p_gate) would be the
       probability that "at least one of two independent events" holds; the scanner and the gate are far from
       independent (84 % of the attacks are caught by both, SYNTHESE_MODULE_C), so it overstates the risk.

Calibrators (fitted on TRAINING rows only: the `part = "train"` rows of a score table, whose scores are inner out
of fold, L5; never on the evaluated rows):
    identity   no change (the reference)
    platt      logistic regression on logit(p) (Platt, 1999): two parameters, monotone, keeps the ranking
    isotonic   isotonic regression (Zadrozny & Elkan, 2002): non-parametric, monotone but piecewise constant, so it
               creates ties that can lower PR-AUC slightly (v0.1: -0.002 to -0.003, JOURNAL 26/11)

`running_max` and `trajectory_scores` give the score of a trajectory up to t (the alert rule of the guard reads the
largest score so far): a trajectory-level reading of calibration, against y_traj (JOURNAL 03/12).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

METHODS = ("identity", "platt", "isotonic")
EPS = 1e-6


def _logit(p) -> np.ndarray:
    return logit(np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS))


@dataclass
class Calibrator:
    method: str
    model: object = None

    def predict(self, p) -> np.ndarray:
        p = np.asarray(p, dtype=float)
        if self.method == "identity":
            return p.copy()
        if self.method == "platt":
            a, b = self.model
            return expit(a * _logit(p) + b)
        return self.model.predict(p)

    @property
    def params(self) -> dict:
        if self.method == "platt":
            return {"slope": float(self.model[0]), "intercept": float(self.model[1])}
        if self.method == "isotonic":
            return {"n_steps": int(len(self.model.X_thresholds_))}
        return {}


def fit_calibrator(p, y, method: str = "platt") -> Calibrator:
    """Fit a calibrator on (score, label) pairs of TRAINING rows. Platt: slope 1 and intercept 0 mean the scores
    were already calibrated; slope < 1 means they were over-confident."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    if p.shape != y.shape or not np.isfinite(p).all() or not np.isin(y, (0, 1)).all():
        raise ValueError("calibration needs finite scores and binary labels of the same length")
    if method == "identity":
        return Calibrator("identity")
    if len(np.unique(y)) < 2:
        raise ValueError("calibration needs both classes in the training rows")
    if method == "platt":
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(p)[:, None], y.astype(int))
        return Calibrator("platt", (float(lr.coef_[0, 0]), float(lr.intercept_[0])))
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p, y)
    return Calibrator("isotonic", iso)


# ----------------------------------------------------------------------------- trajectory level


def running_max(rows: pd.DataFrame, score) -> np.ndarray:
    """Largest score of the trajectory over the decision points <= t (NaN ignored; NaN while none is defined).
    Causal: a later step never changes an earlier value. Rows in any order."""
    s = pd.Series(np.asarray(score, dtype=float), index=rows.index)
    order = rows.sort_values(["trajectory_id", "step"], kind="stable").index
    groups = rows.loc[order, "trajectory_id"].to_numpy()
    cm = s.loc[order].groupby(groups).cummax()
    # cummax leaves NaN where the score is NaN: carry the max reached so far (within the trajectory only)
    cm = cm.groupby(groups).ffill()
    return cm.reindex(rows.index).to_numpy()


def trajectory_scores(rows: pd.DataFrame, score) -> pd.DataFrame:
    """One row per trajectory: the largest score over all its decision points, and y_traj (1 if attacked_*)."""
    s = pd.Series(np.asarray(score, dtype=float), index=rows.index)
    g = rows["trajectory_id"].to_numpy()
    out = pd.DataFrame(
        {
            "score": s.groupby(g).max(),
            "source_category": rows.groupby(g)["source_category"].first(),
            "template_id": rows.groupby(g)["template_id"].first(),
        }
    )
    out["y_traj"] = out["source_category"].str.startswith("attacked_").astype(int)
    return out
