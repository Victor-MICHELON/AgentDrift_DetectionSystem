"""Lot C synthesis (pipelines/run_synthesis_c.py): p-values and the test family."""

import numpy as np
import pandas as pd
import pytest

from agentdrift.pipelines import run_synthesis_c as S


def test_bootstrap_p_is_never_zero_and_symmetric():
    assert S.bootstrap_p(pd.Series(np.ones(1999))) == pytest.approx(2 / 2000)
    assert S.bootstrap_p(pd.Series(np.linspace(-1, 1, 2001))) == 1.0
    d = pd.Series(np.random.default_rng(0).normal(0.5, 1, 2000))
    assert S.bootstrap_p(d) == S.bootstrap_p(-d)


def test_family_is_the_one_documented():
    n = sum(len(views) * len(S.EVALUATIONS) for *_, views in S.TESTS)
    assert n == 34 and "34 tests" in S.__doc__
    assert all(m in S.VERSIONS and r in S.VERSIONS for _, m, r, _ in S.TESTS)


def test_unpaired_runs_raise(monkeypatch):
    a = pd.DataFrame({"split": ["cv0"] * 2, "trajectory_id": ["t", "u"], "step": [0, 0], "label": [0, 1]})
    monkeypatch.setattr(S, "_oof", lambda v, *_: a if v == "x" else a.assign(label=[1, 0]))
    with pytest.raises(ValueError, match="same rows"):
        S.paired_test("x", "y", "gate", "cv")
