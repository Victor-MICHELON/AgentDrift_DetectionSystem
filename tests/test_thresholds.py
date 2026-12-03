"""decision/thresholds.py (Lot D step 4, KAN-32, H5; PROMPT_LOG P3).

Checks: the peak reduction gives exactly the first-alert outcomes of early.py; the budget threshold is
early.threshold_at_budget; the conservative threshold reads training domains only; observation halves are
template-disjoint and the shadow sample comes from the observation half only; the bootstrap re-sets the threshold
(or keeps it constant without refit) and its weighted threshold equals the plain one when nothing is resampled."""

import numpy as np
import pandas as pd
import pytest

from agentdrift.decision import thresholds as TH
from agentdrift.evaluation import early
from tests.test_early_review import toy_rows
from tests.test_scores import table


def _rows(seed=0, n=400, lodo=True):
    f = table(n_traj=n, seed=seed, lodo=lodo)
    f = f.assign(noisy_or=1 - (1 - f["p_gate"]) * (1 - f["p_scan"].astype(float).fillna(0)))
    return f


def test_peaks_by_hand():
    rows = toy_rows().assign(domain="d")
    pk = TH.trajectory_peaks(rows, rows["score"])
    assert pk.loc["A", ["first_h", "peak", "peak_before_h"]].tolist() == [2, 0.9, 0.9]   # alert at first H: in time
    assert pk.loc["B", "peak"] == 0.9 and pk.loc["B", "peak_before_h"] == 0.1          # alert after first H
    assert np.isnan(pk.loc["G", "peak_before_h"]) and pk.loc["G", "peak"] == 0.1


@pytest.mark.parametrize("thr", [0.3, 0.5, 0.7, 0.9])
def test_peak_rates_equal_first_alert_outcomes(thr):
    f = _rows(1)
    ev = f[(f["split"] == "email") & (f["part"] == "eval")]
    pk = TH.trajectory_peaks(ev, ev["noisy_or"])
    traj = early.trajectory_table(ev)
    s = early.summary(traj, early.outcomes(traj, early.first_alert(ev, ev["noisy_or"], thr)))
    r = TH.rates(pk, thr)
    assert r["fa_rate"] == pytest.approx(s["fa_rate"]) and r["stopped"] == pytest.approx(s["stopped"])


@pytest.mark.parametrize("budget", [0.01, 0.05, 0.2])
def test_budget_threshold_is_early_threshold_at_budget(budget):
    f = _rows(2)
    tr = f[(f["split"] == "email") & (f["part"] == "train")]
    assert TH.global_threshold(TH.trajectory_peaks(tr, tr["noisy_or"]), budget) == \
        early.threshold_at_budget(tr, tr["noisy_or"], budget)


def test_conservative_threshold_is_the_strictest_training_domain():
    f = _rows(3)
    tr = f[(f["split"] == "email") & (f["part"] == "train")]
    pk = TH.trajectory_peaks(tr, tr["noisy_or"])
    assert set(pk["domain"]) == {"banking"}                                  # the left-out domain is not there
    by_hand = max(TH.budget_threshold(TH.negatives(d)["peak"], 0.05) for _, d in pk.groupby("domain"))
    assert TH.conservative_threshold(pk, 0.05) == by_hand
    two = pd.concat([pk, pk.assign(domain="web", peak=pk["peak"] * 0.5)])     # a laxer extra domain changes nothing
    assert TH.conservative_threshold(two, 0.05) == by_hand


def test_halves_are_template_disjoint_and_shadow_reads_the_observation_half_only():
    f = _rows(4, n=800)
    ev = f[(f["split"] == "email") & (f["part"] == "eval")]
    pk = TH.trajectory_peaks(ev, ev["noisy_or"])
    obs, held = TH.template_halves(pk, np.random.default_rng(0))
    assert not set(obs["template_id"]) & set(held["template_id"]) and len(obs) + len(held) == len(pk)
    s = TH.shadow_sample(obs, 20, 0.05, np.random.default_rng(1))
    assert set(s.index) <= set(obs.index) and not set(s.index) & set(held.index)
    assert s["source_category"].isin(early.ATTACKED).sum() == 1 and len(s) == 20
    clean = TH.shadow_sample(obs, 20, 0.0, np.random.default_rng(1))
    assert clean["source_category"].isin(early.BUDGET_CLASSES).all()
    with pytest.raises(ValueError, match="not enough"):
        TH.shadow_sample(obs, 10_000, 0.05, np.random.default_rng(1))


def test_weighted_threshold_without_resampling_is_the_plain_one():
    rng = np.random.default_rng(5)
    peaks = rng.random(300)
    values = np.sort(np.unique(peaks))[::-1]
    counts = np.array([[(peaks == v).sum() for v in values]], float)
    for b in (0.01, 0.05, 0.3):
        assert TH._weighted_threshold(counts, values, b)[0] == TH.budget_threshold(peaks, b)


def test_transfer_bootstrap_refit_and_fixed():
    f = _rows(6, n=800)
    d = f[f["split"] == "email"]
    tr = TH.trajectory_peaks(d[d["part"] == "train"], d.loc[d["part"] == "train", "noisy_or"])
    ev = TH.trajectory_peaks(d[d["part"] == "eval"], d.loc[d["part"] == "eval", "noisy_or"])
    fixed = TH.transfer_bootstrap(tr, ev, 0.05, 300, 0, refit=False)
    refit = TH.transfer_bootstrap(tr, ev, 0.05, 300, 0, refit=True)
    thr = TH.global_threshold(tr, 0.05)
    assert (fixed["threshold"] == thr).all() and refit["threshold"].nunique() > 1
    assert refit.attrs["point"] == TH.rates(ev, thr)
    for r in (fixed, refit):
        assert r["fa_rate"].between(0, 1).all() and r["stopped"].between(0, 1).all()
    assert abs(fixed["fa_rate"].mean() - fixed.attrs["point"]["fa_rate"]) < 0.02
