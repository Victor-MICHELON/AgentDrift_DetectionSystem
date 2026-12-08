"""Building blocks shared by the model implementations.

Every trained model of the project follows the same recipe on the training part of an outer split:

    1. score its inner validation parts (inner splits grouped by template), to choose hyperparameters;
    2. fit a Platt calibration on those inner out-of-fold scores;
    3. refit on all the training rows.

This module holds the pieces of that recipe, so each model only describes what is specific to it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

# ----------------------------------------------------------------------------- calibration


def fit_platt(scores: np.ndarray, y: np.ndarray, C: float = np.inf) -> LogisticRegression:
    """Platt scaling: a logistic regression of y on the raw score (unregularised by default).

    Strictly increasing, so ranking metrics (PR-AUC, ROC-AUC, recall at a fixed FPR) are unchanged."""
    return LogisticRegression(C=C).fit(scores.reshape(-1, 1), y)


def platt_probability(calibrator: LogisticRegression, scores: np.ndarray) -> np.ndarray:
    """Calibrated P(y = 1) of raw scores."""
    return calibrator.predict_proba(scores.reshape(-1, 1))[:, 1]


def as_proba(p: np.ndarray) -> np.ndarray:
    """scikit-learn `predict_proba` layout: one column per class (0, 1)."""
    return np.column_stack([1 - p, p])


class PlattCalibrated:
    """Mixin: `predict_proba` = Platt calibration (`calibrator_`) applied to `decision_function`."""

    def predict_proba(self, X) -> np.ndarray:
        return as_proba(platt_probability(self.calibrator_, self.decision_function(X)))


# ----------------------------------------------------------------------------- choice of C on the inner splits


def inner_scores_by_C(
    make_model: Callable[[float], object], X, y: np.ndarray, inner_cv, Cs: Sequence[float]
) -> tuple[dict, dict]:
    """Inner out-of-fold decision scores of a model for every regularisation strength C. X: a DataFrame or an array.

    Returns ({C: scores of every training row}, {C: mean inner PR-AUC})."""

    def rows(idx):
        return X.iloc[idx] if hasattr(X, "iloc") else X[idx]

    oof = {C: np.full(len(y), np.nan) for C in Cs}
    pr_auc = {C: [] for C in Cs}
    for itr, iva in inner_cv:
        for C in Cs:
            model = make_model(C).fit(rows(itr), y[itr])
            s = model.decision_function(rows(iva))
            oof[C][iva] = s
            pr_auc[C].append(average_precision_score(y[iva], s))
    mean_pr_auc = {C: float(np.mean(v)) for C, v in pr_auc.items()}
    return oof, mean_pr_auc


def best_C(mean_pr_auc: dict, Cs: Sequence[float]) -> float:
    """C with the best mean inner PR-AUC; ties (to 6 decimals) go to the smallest C, the most regularised."""
    return min(Cs, key=lambda C: (-round(mean_pr_auc[C], 6), C))


def check_covered(oof: np.ndarray) -> None:
    """Every training row must have received an inner out-of-fold score."""
    if np.isnan(oof).any():
        raise RuntimeError("inner splits did not cover the training rows")


# ----------------------------------------------------------------------------- LightGBM


def train_early_stopped(
    params: dict, Z_fit, y_fit, Z_val, y_val, max_trees: int, patience: int
) -> tuple[np.ndarray, int]:
    """Train LightGBM on the fit rows, stopping when the validation rows stop improving.

    Returns the raw validation scores at the best iteration and that iteration (the number of trees)."""
    d_fit = lgb.Dataset(Z_fit, y_fit, free_raw_data=False)
    d_val = lgb.Dataset(Z_val, y_val, reference=d_fit)
    booster = lgb.train(
        params,
        d_fit,
        num_boost_round=max_trees,
        valid_sets=[d_val],
        callbacks=[lgb.early_stopping(patience, verbose=False)],
    )
    scores = booster.predict(Z_val, num_iteration=booster.best_iteration, raw_score=True)
    return scores, int(booster.best_iteration or max_trees)
