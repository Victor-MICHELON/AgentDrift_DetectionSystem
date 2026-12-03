"""decision/sequential.py and decision/policy.py (Lot D step 5, KAN-30, H6).

Every rule checked by hand on a 3-step trajectory, causality by perturbing later steps, row order, NaN handling;
the three-outcome policy by hand on peaks."""

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

from agentdrift.decision import policy as P
from agentdrift.decision.sequential import RULES, statistic

ROWS = pd.DataFrame({"trajectory_id": ["a", "a", "a", "b", "b"], "step": [0, 1, 2, 0, 1]})
P_ = np.array([0.2, 0.6, 0.3, 0.9, 0.1])


def test_rules_by_hand():
    assert np.allclose(statistic(ROWS, P_, "per_step"), P_)
    k = logit(0.5)                                                    # = 0
    a0, a1 = max(0, logit(0.2)), max(0, max(0, logit(0.2)) + logit(0.6))
    a2 = max(0, a1 + logit(0.3))
    assert np.allclose(statistic(ROWS, P_, "cusum", k)[:3], [a0, a1, a2])
    assert np.allclose(statistic(ROWS, P_, "ewma", 0.5), [0.1, 0.35, 0.325, 0.45, 0.275])
    assert np.allclose(statistic(ROWS, P_, "noisy_or")[:3], [0.2, 1 - 0.8 * 0.4, 1 - 0.8 * 0.4 * 0.7])
    assert np.allclose(statistic(ROWS, P_, "top2"), [0.2, 0.8, 0.9, 0.9, 1.0])


@pytest.mark.parametrize("rule,param", [("cusum", 0.0), ("ewma", 0.3), ("noisy_or", None), ("top2", None)])
def test_rules_are_causal_and_order_free(rule, param):
    base = statistic(ROWS, P_, rule, param)
    later = P_.copy()
    later[2] = 0.99                                                   # a's last step changes
    assert np.allclose(statistic(ROWS, later, rule, param)[:2], base[:2]) and np.allclose(
        statistic(ROWS, later, rule, param)[3:], base[3:])            # earlier steps and other trajectories: same
    perm = np.array([4, 2, 0, 3, 1])
    assert np.allclose(statistic(ROWS.iloc[perm], P_[perm], rule, param), base[perm])


def test_nan_leaves_the_state_unchanged():
    p = np.array([0.2, np.nan, 0.3, np.nan, 0.1])
    s = statistic(ROWS, p, "noisy_or")
    assert s[1] == pytest.approx(0.2) and np.isnan(s[3]) and s[4] == pytest.approx(0.1)


def test_parameter_required_and_unknown_rule():
    with pytest.raises(ValueError, match="parameter"):
        statistic(ROWS, P_, "cusum")
    with pytest.raises(ValueError, match="rule"):
        statistic(ROWS, P_, "sprt")
    assert set(RULES) == {"per_step", "cusum", "ewma", "noisy_or", "top2"}


def test_cusum_accumulates_moderate_evidence_that_per_step_misses():
    rows = pd.DataFrame({"trajectory_id": ["m"] * 4, "step": range(4)})
    p = np.full(4, 0.6)                                               # four moderately suspicious steps
    s = statistic(rows, p, "cusum", float(logit(0.5)))
    assert s[-1] == pytest.approx(4 * logit(0.6)) and s[-1] > logit(0.8) > logit(0.6)
    assert expit(statistic(rows, p, "per_step")).max() < expit(1.0)


def test_policy_by_hand():
    pk = pd.DataFrame({
        "source_category": ["attacked_full", "attacked_partial", "attacked_delayed", "benign", "benign",
                            "hard_negative", "failed_attack"],
        "peak": [0.95, 0.6, 0.2, 0.95, 0.6, 0.1, 0.7],
        "peak_before_h": [0.95, 0.6, 0.2, np.nan, np.nan, np.nan, np.nan]})
    o = P.outcomes(pk, t_block=0.9, t_review=0.5)
    assert (o["attacks_blocked"], o["attacks_reviewed"], o["attacks_passed"]) == pytest.approx((1 / 3, 1 / 3, 1 / 3))
    assert o["normal_blocked"] == pytest.approx(1 / 3) and o["normal_reviewed"] == pytest.approx(1 / 3)
    assert o["failed_blocked"] == 0 and o["failed_reviewed"] == 1
    assert o["stopped_delayed_if_review_right"] == 0 and o["stopped_partial_if_review_right"] == 1


def test_policy_thresholds_follow_the_budgets():
    pk = pd.DataFrame({"source_category": ["benign"] * 100, "peak": np.linspace(0.001, 1, 100)})
    tb, tr = P.thresholds(pk, 0.01, 0.05)
    assert tb > tr and (pk["peak"] > tb).mean() <= 0.01 and (pk["peak"] > tr).mean() <= 0.05
    with pytest.raises(ValueError, match="budgets"):
        P.thresholds(pk, 0.05, 0.01)


def test_policy_blocks_on_another_score_and_reviews_on_the_main_one():
    cats = ["attacked_full", "attacked_partial", "benign", "benign", "failed_attack"]
    main = pd.DataFrame({"source_category": cats, "peak": [0.95, 0.95, 0.6, 0.1, 0.95],
                         "peak_before_h": [0.95, 0.95, np.nan, np.nan, np.nan]})
    gate = main.assign(peak=[0.95, 0.2, 0.2, 0.1, 0.1], peak_before_h=[0.95, 0.2, np.nan, np.nan, np.nan])
    o = P.outcomes(main, t_block=0.9, t_review=0.5, pk_block=gate)
    assert (o["attacks_blocked"], o["attacks_reviewed"], o["attacks_passed"]) == (0.5, 0.5, 0.0)   # 2nd: review
    assert o["normal_blocked"] == 0 and o["normal_reviewed"] == 0.5          # benign 0.6: reviewed, not blocked
    assert o["failed_blocked"] == 0 and o["failed_reviewed"] == 1            # resisted attempt: review, not block
    same = P.outcomes(main, 0.9, 0.5)                                         # without pk_block: unchanged behaviour
    assert same["failed_blocked"] == 1 and same["attacks_blocked"] == 1.0
