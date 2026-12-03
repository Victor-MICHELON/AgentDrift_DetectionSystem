"""Statistical tests of the project, in one place (Lot D, PLAN_DECISION step 2, KAN-31; CONTEXT 8.3).

Every comparison of the report goes through this module. Steps of a trajectory and trajectories of a task template
are dependent, so the unit of resampling is the TEMPLATE, never the step or the trajectory.

    bootstrap_p                 two-sided p-value of a paired bootstrap difference, with the +1 correction: with R
                                resamples a p-value below 1 / (R + 1) cannot be resolved, so it is never reported as 0
                                (Lot C's v0.4 tables reported 34 p-values of exactly 0, JOURNAL 03/12)
    percentile_ci               95 % percentile interval of resamples (NaN resamples dropped)
    holm                        Holm step-down adjustment over a family fixed BEFORE the results (JOURNAL)
    mcnemar_exact               exact McNemar on paired binary outcomes per trajectory (e.g. stopped by a / by b).
                                Secondary: it treats trajectories as independent and ignores the template clusters
    paired_bootstrap_diff       difference of ranking / threshold metrics between two systems scored on the same rows
                                (harness out-of-fold predictions): template bootstrap stratified by split, the SAME
                                draws for both systems (`experiment.split_resamples`), interval and p-value
    group_permutation_test      paired sign-flip permutation test of a difference of RATES between two systems with
                                binary outcomes on the same trajectories (stopped, alerted), templates as units
    threshold_refit_bootstrap   recall / FPR at a target FPR when the threshold is re-set in every resample on the
                                resampled TRAINING negatives: the interval then includes the threshold's own
                                variability, which a fixed-threshold bootstrap ignores (x0.5 too narrow at 0.2 %,
                                EDA C)

Why no permutation test on PR-AUC or ROC-AUC: swapping the scores of two models within a template mixes two score
scales (one model's 0.7 is not the other's 0.7), so the exchangeability the test needs does not hold. Ranking
metrics are compared with the paired bootstrap only; the permutation test is for decisions (0 / 1), which are on
the same scale whatever the model.

Why no DeLong test: it assumes independent observations; it would be valid at the trajectory level only, and the
paired template bootstrap already answers the question without that assumption (CONTEXT 8.3).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binom

from agentdrift.evaluation.bootstrap import bucket_counts

# ----------------------------------------------------------------------------- p-values, intervals, families


def bootstrap_p(diff) -> float:
    """Two-sided p-value of a paired difference from its resamples: 2 * (k + 1) / (R + 1), k = resamples on the
    smaller side of 0 (ties at 0 count on both sides). Never 0; 1 when the resamples straddle 0 evenly."""
    d = pd.Series(diff, dtype=float).dropna().to_numpy()
    if len(d) == 0:
        return float("nan")
    k = min((d <= 0).sum(), (d >= 0).sum())
    return float(min(1.0, 2 * (k + 1) / (len(d) + 1)))


def percentile_ci(resamples, level: float = 0.95) -> dict[str, float]:
    a = (1 - level) / 2
    r = pd.Series(resamples, dtype=float).dropna()
    return {"low": float(r.quantile(a)), "high": float(r.quantile(1 - a))}


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm-adjusted p-values (family = the given tests), monotone in the raw p-values."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m, run, out = len(items), 0.0, {}
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def mcnemar_exact(a, b) -> dict[str, float]:
    """Exact (binomial) McNemar test on paired binary outcomes: only the discordant pairs count."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    n = n01 + n10
    p = 1.0 if n == 0 else float(min(1.0, 2 * binom.cdf(min(n01, n10), n, 0.5)))
    return {"a_only": n10, "b_only": n01, "p_value": p}


# ----------------------------------------------------------------------------- paired bootstrap (harness predictions)


def paired_bootstrap_diff(oof_a: pd.DataFrame, oof_b: pd.DataFrame, targets: list[float], n_resamples: int = 2000,
                          seed: int = 42) -> dict:
    """{metric: {point, low, high, p}} of `a - b` on harness out-of-fold predictions (same rows, splits, labels).
    Same draws as `experiment.paired_difference` (identical point and interval), plus the bootstrap p-value."""
    from agentdrift.models.experiment import OOF_KEYS, split_resamples
    a = oof_a.sort_values(OOF_KEYS, ignore_index=True)
    b = oof_b.sort_values(OOF_KEYS, ignore_index=True)
    same = len(a) == len(b) and all(a[k].astype(str).equals(b[k].astype(str)) for k in OOF_KEYS)
    if not same or not a["label"].astype(int).equals(b["label"].astype(int)):
        raise ValueError("the two runs do not hold the same rows / labels / splits: cannot pair them")
    pa, ra = split_resamples(a, targets, n_resamples, seed)
    pb, rb = split_resamples(b, targets, n_resamples, seed)
    d = ra - rb
    return {m: {"point": float(pa[m] - pb[m]), **percentile_ci(d[m]), "p": bootstrap_p(d[m])} for m in d.columns}


# ----------------------------------------------------------------------------- permutation test (binary outcomes)


def group_permutation_test(outcome_a, outcome_b, groups, n_permutations: int = 9999, seed: int = 42) -> dict:
    """Paired sign-flip permutation test of rate(a) - rate(b) for binary outcomes of two systems on the SAME units
    (e.g. "stopped" per attacked trajectory), with groups (templates) as exchangeable units.

    Under H0 the two systems are exchangeable: within a template, swapping which system produced which outcomes
    leaves the distribution unchanged. A permutation flips the sign of each template's contribution
    sum(a_i - b_i) independently; the statistic is the difference of rates (common denominator: the units).
    p = (#{|d_perm| >= |d_obs|} + 1) / (n_permutations + 1)."""
    a, b = np.asarray(outcome_a, dtype=float), np.asarray(outcome_b, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("outcome_a and outcome_b must be 1-D and paired (same units, same order)")
    if not (np.isin(a, (0, 1)).all() and np.isin(b, (0, 1)).all()):
        raise ValueError("outcomes must be binary 0 / 1 (no NaN: every unit needs both outcomes)")
    g, _ = pd.factorize(pd.Series(groups).astype(str), sort=True)
    per_group = np.bincount(g, weights=a - b)
    n = len(a)
    observed = per_group.sum() / n
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(n_permutations, len(per_group)))
    perm = signs @ per_group / n
    k = int((np.abs(perm) >= abs(observed) - 1e-12).sum())
    return {"diff": float(observed), "p": float((k + 1) / (n_permutations + 1)), "n_units": int(n),
            "n_groups": int(len(per_group)), "n_permutations": int(n_permutations)}


# ----------------------------------------------------------------------------- threshold variability


def _weighted_threshold(neg_counts: np.ndarray, scores: np.ndarray, fpr: float) -> np.ndarray:
    """Per resample (rows of `neg_counts`, buckets of decreasing `scores`): the threshold `threshold_at_fpr` would set
    on the resampled negatives, i.e. the (k+1)-th largest score with k = floor(fpr * n)."""
    cum = neg_counts.cumsum(1)
    k = np.floor(fpr * cum[:, -1])          # same rule as experiment.threshold_at_fpr (no epsilon)
    idx = np.argmax(cum > k[:, None], axis=1)
    return scores[idx]


def threshold_refit_bootstrap(scores: pd.DataFrame, view: str, fpr: float, n_resamples: int = 2000, seed: int = 42,
                              refit: bool = True) -> pd.DataFrame:
    """Resamples of recall@fpr and FPR@fpr on a Lot D score table (`evaluation/scores.py`), averaged over splits.

    In each split and resample, training templates and evaluated templates are drawn with replacement (stratified by
    split). With `refit`, the threshold is re-set on the resampled training negatives' inner out-of-fold scores (the
    harness rule); without it, the threshold of the full training part is kept (the fixed-threshold bootstrap of the
    harness). Returns a DataFrame (n_resamples, [recall, fpr, threshold]) plus the point estimate in `.attrs`."""
    col_p, col_y = {"gate": ("p_gate", "y_gate"), "scanner": ("p_scan", "y_scan")}[view]
    rng = np.random.default_rng(seed)
    per_split, points = [], []
    for _, d in scores.groupby("split", sort=False):
        d = d[d[col_y].notna()]
        tr, ev = d[d["part"] == "train"], d[d["part"] == "eval"]
        ct = bucket_counts(tr[col_p], tr[col_y].astype(int), tr["template_id"])
        ce = bucket_counts(ev[col_p], ev[col_y].astype(int), ev["template_id"])
        thr_full = _weighted_threshold(ct.neg.sum(0, keepdims=True), ct.scores, fpr)[0]
        wt = rng.multinomial(len(ct.clusters), np.full(len(ct.clusters), 1 / len(ct.clusters)), size=n_resamples)
        we = rng.multinomial(len(ce.clusters), np.full(len(ce.clusters), 1 / len(ce.clusters)), size=n_resamples)
        thr = _weighted_threshold(wt @ ct.neg, ct.scores, fpr) if refit else np.full(n_resamples, thr_full)
        pos, neg = we @ ce.pos, we @ ce.neg                       # (R, buckets of decreasing eval score)
        n_alert = (ce.scores[None, :] > thr[:, None]).sum(1)      # alert buckets are a prefix
        cp, cn = np.cumsum(pos, 1), np.cumsum(neg, 1)
        take = lambda c: np.where(n_alert > 0, c[np.arange(len(c)), np.maximum(n_alert - 1, 0)], 0.0)  # noqa: E731
        with np.errstate(invalid="ignore", divide="ignore"):
            per_split.append(pd.DataFrame({"recall": take(cp) / pos.sum(1), "fpr": take(cn) / neg.sum(1),
                                           "threshold": thr}))
        alert = ce.scores > thr_full
        points.append({"recall": ce.pos.sum(0)[alert].sum() / ce.pos.sum(), "fpr": ce.neg.sum(0)[alert].sum() / ce.neg.sum(),
                       "threshold": thr_full})
    out = sum(per_split) / len(per_split)
    out.attrs["point"] = pd.DataFrame(points).mean().to_dict()
    return out
