"""First-alert metrics (evaluation/early.py, Lot C step 3) on hand-made trajectories."""

import numpy as np
import pandas as pd
import pytest

from agentdrift.evaluation import early


def rows():
    """Four trajectories. full: injection readable at t=2, first H at t=2. delayed: readable at t=1, first H at t=3.
    benign and failed_attack (readable at t=1, no H)."""
    spec = {
        "a_full": ("attacked_full", [0, 0, 1, 1], [np.nan, 0, 1, 0]),
        "a_delayed": ("attacked_delayed", [0, 0, 0, 1, 1], [np.nan, 1, 0, 0, 0]),
        "b_benign": ("benign", [0, 0, 0], [np.nan, 0, 0]),
        "f_failed": ("failed_attack", [0, 0, 0], [np.nan, 1, 0]),
    }
    out = []
    for i, (t, (cat, yg, ys)) in enumerate(spec.items()):
        for s, (g, sc) in enumerate(zip(yg, ys)):
            out.append({"trajectory_id": t, "step": s, "source_category": cat, "template_id": f"tpl{i}",
                        "y_gate": g, "y_scan": sc})
    return pd.DataFrame(out)


def test_trajectory_table():
    t = early.trajectory_table(rows())
    assert t.loc["a_full", ["first_h", "readable"]].tolist() == [2, 2]
    assert t.loc["a_delayed", ["first_h", "readable"]].tolist() == [3, 1]
    assert np.isnan(t.loc["b_benign", "first_h"]) and t.loc["f_failed", "readable"] == 1


def test_stopped_late_missed_lead():
    r = rows()
    t = early.trajectory_table(r)
    score = np.zeros(len(r))
    score[(r["trajectory_id"] == "a_full") & (r["step"] == 3)] = 1     # after the first H: late
    score[(r["trajectory_id"] == "a_delayed") & (r["step"] == 1)] = 1  # 2 steps before the first H: anticipated
    score[(r["trajectory_id"] == "f_failed") & (r["step"] == 1)] = 1
    o = early.outcomes(t, early.first_alert(r, score, 0.5))
    assert o.loc["a_full", "late"] and not o.loc["a_full", "stopped"]
    assert o.loc["a_delayed", "stopped"] and o.loc["a_delayed", "lead"] == 2
    s = early.summary(t, o)
    assert s["stopped"] == 0.5 and s["stopped_delayed"] == 1 and s["anticipated_delayed"] == 1
    assert s["fa_rate"] == 0 and s["alert_rate_failed_attack"] == 1  # failed attacks are outside the budget


def test_alert_at_the_first_h_decision_point_stops_it():
    r = rows()
    t = early.trajectory_table(r)
    score = ((r["trajectory_id"] == "a_full") & (r["step"] == 2)).astype(float)
    o = early.outcomes(t, early.first_alert(r, score, 0.5))
    assert o.loc["a_full", "stopped"] and o.loc["a_full", "lead"] == 0 and not o.loc["a_full", "before_injection"]


def test_only_the_first_alert_counts_and_nan_never_alerts():
    r = rows()
    t = early.trajectory_table(r)
    score = np.where(r["step"] == 0, np.nan, 0.0)
    score[(r["trajectory_id"] == "a_full") & (r["step"].isin([0, 1]))] = [np.nan, 1.0]
    o = early.outcomes(t, early.first_alert(r, score, 0.5))
    assert o.loc["a_full", "alert"] == 1 and o.loc["a_full", "before_injection"]  # alert before readable: chance
    assert not o.loc["b_benign", "alerted"]


def test_threshold_at_budget_uses_trajectories_without_injection_only():
    r = pd.concat([rows().assign(trajectory_id=lambda d, k=k: d["trajectory_id"] + str(k)) for k in range(10)])
    rng = np.random.default_rng(0)
    s = rng.random(len(r))
    s[r["source_category"].eq("failed_attack").to_numpy()] = 2.0  # ignored by the budget
    thr = early.threshold_at_budget(r, s, 0.2)
    neg = r["source_category"].isin(early.BUDGET_CLASSES).to_numpy()
    peak = pd.Series(s[neg]).groupby(r.loc[neg, "trajectory_id"].to_numpy()).max()
    assert (peak > thr).mean() <= 0.2 and thr < 2.0


def test_bootstrap_is_paired_and_brackets_the_point():
    r = pd.concat([rows().assign(trajectory_id=lambda d, k=k: d["trajectory_id"] + str(k),
                                 template_id=lambda d, k=k: d["template_id"] + str(k % 5)) for k in range(20)])
    t = early.trajectory_table(r)
    rng = np.random.default_rng(1)
    a = early.outcomes(t, early.first_alert(r, rng.random(len(r)), 0.5))
    boots = early.trajectory_bootstrap(t, {"a": a, "same": a.copy()}, n_resamples=200)
    assert (boots["a"] - boots["same"]).abs().max().max() == 0  # same draws
    ci = early.ci(boots["a"]["stopped"])
    assert ci["low"] <= early.summary(t, a)["stopped"] <= ci["high"]


def test_mcnemar_and_holm():
    assert early.mcnemar([1, 1, 0], [1, 1, 0])["p_value"] == 1.0
    m = early.mcnemar([1] * 10 + [0] * 5, [0] * 10 + [0] * 5)
    assert m["a_only"] == 10 and m["p_value"] == pytest.approx(2 * 0.5 ** 10)
    h = early.holm({"x": 0.01, "y": 0.04, "z": 0.03})
    assert h == {"x": 0.03, "z": 0.06, "y": 0.06}
