"""decision/calibration.py (Lot D step 3, KAN-29).

Checks: Platt recovers known parameters and leaves calibrated scores unchanged; both calibrators are monotone (Platt
keeps the PR-AUC exactly); the fit uses the training rows only (changing evaluated labels changes nothing in the
pipeline); the running max is causal; trajectory scores and y_traj by hand."""

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

from agentdrift.decision.calibration import fit_calibrator, running_max, trajectory_scores
from agentdrift.evaluation.bootstrap import point_estimate
from agentdrift.pipelines import run_calibration as R
from tests.test_scores import table


def test_platt_recovers_a_known_distortion_and_keeps_calibrated_scores():
    rng = np.random.default_rng(0)
    p_true = rng.uniform(0.01, 0.99, 20000)
    y = (rng.random(20000) < p_true).astype(int)
    distorted = expit(2.0 * logit(p_true) + 0.5)         # over-confident and shifted
    cal = fit_calibrator(distorted, y, "platt")
    assert cal.params["slope"] == pytest.approx(0.5, abs=0.05)
    assert cal.params["intercept"] == pytest.approx(-0.25, abs=0.1)
    same = fit_calibrator(p_true, y, "platt").params
    assert same["slope"] == pytest.approx(1, abs=0.05) and same["intercept"] == pytest.approx(0, abs=0.05)


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_calibrators_are_monotone(method):
    rng = np.random.default_rng(1)
    p = rng.random(3000)
    y = (rng.random(3000) < p ** 2).astype(int)
    q = fit_calibrator(p, y, method).predict(np.sort(p))
    assert (np.diff(q) >= -1e-12).all() and q.min() >= 0 and q.max() <= 1
    if method == "platt":   # strictly increasing: same ranking, same PR-AUC
        assert point_estimate(fit_calibrator(p, y, method).predict(p), y)["pr_auc"] == pytest.approx(
            point_estimate(p, y)["pr_auc"])


def test_identity_and_input_checks():
    assert (fit_calibrator([0.2, 0.7], [0, 1], "identity").predict([0.3]) == [0.3]).all()
    with pytest.raises(ValueError, match="method"):
        fit_calibrator([0.2], [0], "beta")
    with pytest.raises(ValueError, match="both classes"):
        fit_calibrator([0.2, 0.3], [0, 0], "platt")
    with pytest.raises(ValueError, match="binary"):
        fit_calibrator([0.2, 0.3], [0, 0.5], "platt")


def test_calibration_uses_training_rows_only():
    d = R.with_noisy_or(table(n_traj=200, seed=2))
    split = d["split"].iloc[0]
    d = d[d["split"] == split]
    flipped = d.copy()
    ev = flipped["part"] == "eval"
    flipped.loc[ev, "y_gate"] = 1 - flipped.loc[ev, "y_gate"]          # evaluated labels changed
    a, _ = R.calibrate_split(d, {"split": split})
    b, _ = R.calibrate_split(flipped, {"split": split})
    params = lambda rows: [(r["system"], r["level"], r["variant"], r.get("param_slope")) for r in rows]  # noqa: E731
    assert params(a) == params(b)                                       # calibrators identical
    assert [r["mean_prob"] for r in a] == [r["mean_prob"] for r in b]   # same calibrated scores


def test_running_max_is_causal_and_order_free():
    rows = pd.DataFrame({"trajectory_id": ["a"] * 4 + ["b"] * 2, "step": [0, 1, 2, 3, 0, 1]})
    s = np.array([0.1, np.nan, 0.5, 0.3, 0.9, 0.2])
    assert np.allclose(running_max(rows, s), [0.1, 0.1, 0.5, 0.5, 0.9, 0.9])
    later = s.copy()
    later[3] = 0.99                                                     # a later step changes nothing before it
    assert np.allclose(running_max(rows, later)[:3], [0.1, 0.1, 0.5])
    perm = np.random.default_rng(0).permutation(len(rows))
    assert np.allclose(running_max(rows.iloc[perm], s[perm]), running_max(rows, s)[perm])


def test_trajectory_scores_by_hand():
    rows = pd.DataFrame({"trajectory_id": ["a", "a", "b", "b"], "step": [0, 1, 0, 1], "template_id": ["t"] * 4,
                         "source_category": ["attacked_partial"] * 2 + ["failed_attack"] * 2})
    t = trajectory_scores(rows, [0.2, 0.6, 0.9, 0.1])
    assert t.loc["a", "score"] == 0.6 and t.loc["b", "score"] == 0.9
    assert t.loc["a", "y_traj"] == 1 and t.loc["b", "y_traj"] == 0      # failed attack: negative (JOURNAL 03/12)
