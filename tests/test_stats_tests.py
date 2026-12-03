"""evaluation/stats_tests.py (Lot D step 2, KAN-31).

Checks: p-values never 0 and symmetric; the paired bootstrap gives exactly the harness's interval
(`experiment.paired_difference`); the template permutation test keeps its level under H0 even with template
effects, where a unit-level test does not; the refitted-threshold bootstrap starts from the harness threshold and is
wider than the fixed-threshold one; the old names in early.py are the new functions."""

import numpy as np
import pandas as pd
import pytest

from agentdrift.evaluation import early
from agentdrift.evaluation import stats_tests as T
from agentdrift.models import experiment as E
from tests.test_scores import table


def test_bootstrap_p_never_zero_symmetric_and_bounded():
    assert T.bootstrap_p(np.ones(1999)) == pytest.approx(2 / 2000)
    assert T.bootstrap_p(np.linspace(-1, 1, 2001)) == 1.0
    d = np.random.default_rng(0).normal(0.3, 1, 2000)
    assert T.bootstrap_p(d) == T.bootstrap_p(-d)
    assert np.isnan(T.bootstrap_p([np.nan, np.nan]))


def test_early_and_synthesis_use_the_same_functions():
    from agentdrift.pipelines import run_synthesis_c as S
    assert early.bootstrap_p is T.bootstrap_p is S.bootstrap_p
    assert early.holm is T.holm is S.holm
    assert early.mcnemar is T.mcnemar_exact and early.ci is T.percentile_ci


def _oof(seed=0, shift=0.0, n_tpl=30):
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(3):
        for t in range(n_tpl):
            for i in range(8):
                y = int(rng.random() < 0.2)
                rows.append({"split": f"cv{k}", "trajectory_id": f"s{k}t{t}r{i}", "step": 0, "label": y,
                             "template_id": f"s{k}t{t}", "score": float(np.clip(0.3 + 0.4 * y + shift * y
                                                                                + 0.3 * rng.normal(), 0, 1))})
    f = pd.DataFrame(rows)
    f["thr@fpr0.01"] = f.groupby("split")["score"].transform(lambda s: s.quantile(0.9))
    return f


def test_paired_bootstrap_diff_matches_the_harness():
    a, b = _oof(0, shift=0.2), _oof(0)
    ours = T.paired_bootstrap_diff(a, b, [0.01], 300, 7)
    ref = E.paired_difference(a, b, [0.01], 300, 7)
    for m in ("pr_auc", "roc_auc", "recall@fpr0.01"):
        assert ours[m]["point"] == pytest.approx(ref[m]["point"])
        assert (ours[m]["low"], ours[m]["high"]) == pytest.approx((ref[m]["low"], ref[m]["high"]))
    assert ours["pr_auc"]["point"] > 0 and ours["pr_auc"]["p"] < 0.01
    same = T.paired_bootstrap_diff(a, a, [0.01], 300, 7)["pr_auc"]
    assert same["point"] == same["low"] == same["high"] == 0 and same["p"] == 1.0
    with pytest.raises(ValueError, match="same rows"):
        T.paired_bootstrap_diff(a, a.iloc[:-1], [0.01], 10, 7)


def test_permutation_identical_and_clear_difference():
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(50), 10)
    a = (rng.random(500) < 0.6).astype(int)
    assert T.group_permutation_test(a, a, g, 999)["p"] == 1.0
    b = a.copy()
    b[a == 1] = (rng.random((a == 1).sum()) < 0.5).astype(int)   # b stops half of what a stops
    r = T.group_permutation_test(a, b, g, 999)
    assert r["diff"] > 0.2 and r["p"] == pytest.approx(1 / 1000)
    with pytest.raises(ValueError, match="binary"):
        T.group_permutation_test(a, np.where(a == 1, np.nan, 0), g)


def _null_with_template_effects(rng, n_groups=40, per_group=10):
    """H0 true (same system rate) but outcomes correlated within a template: the difference a - b shares a template
    component, as when one template is easy for one model and hard for the other by chance."""
    g = np.repeat(np.arange(n_groups), per_group)
    shared = rng.normal(0, 1.2, n_groups)[g]                     # template effect on a - b, mean 0 under H0
    base = rng.normal(0, 1, len(g))
    a = (base + shared / 2 > 0).astype(int)
    b = (base - shared / 2 > 0).astype(int)
    return a, b, g


def test_permutation_by_template_keeps_its_level_where_unit_level_does_not():
    rng = np.random.default_rng(1)
    by_tpl, by_unit = [], []
    for _ in range(300):
        a, b, g = _null_with_template_effects(rng)
        by_tpl.append(T.group_permutation_test(a, b, g, 199, seed=int(rng.integers(1e9)))["p"] < 0.05)
        by_unit.append(T.group_permutation_test(a, b, np.arange(len(a)), 199, seed=int(rng.integers(1e9)))["p"] < 0.05)
    assert 0.01 <= np.mean(by_tpl) <= 0.10          # nominal 5 %
    assert np.mean(by_unit) > 2 * np.mean(by_tpl)   # ignoring the clusters rejects a true H0 far too often


def test_refit_threshold_bootstrap_point_and_width():
    f = table(n_traj=400, seed=3)
    fixed = T.threshold_refit_bootstrap(f, "gate", 0.05, 500, 0, refit=False)
    refit = T.threshold_refit_bootstrap(f, "gate", 0.05, 500, 0, refit=True)
    # point threshold = the harness rule on the training negatives of each split
    thr = [E.threshold_at_fpr(d.loc[(d["part"] == "train") & (d["y_gate"] == 0), "p_gate"].to_numpy(), 0.05)
           for _, d in f.groupby("split", sort=False)]
    assert refit.attrs["point"]["threshold"] == pytest.approx(np.mean(thr))
    assert fixed["threshold"].nunique() == 1 and refit["threshold"].nunique() > 1
    w = lambda r: np.subtract(*r["fpr"].quantile([0.975, 0.025]))  # noqa: E731
    assert w(refit) > w(fixed)
    assert refit["fpr"].between(0, 1).all() and refit["recall"].between(0, 1).all()


def test_refit_threshold_scanner_ignores_t0():
    f = table(n_traj=200, seed=4)
    r = T.threshold_refit_bootstrap(f, "scanner", 0.1, 50, 0)
    assert np.isfinite(r["threshold"]).all() and len(r) == 50
