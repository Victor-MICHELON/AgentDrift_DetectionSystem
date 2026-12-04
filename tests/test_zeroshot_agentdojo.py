"""Zero-shot reading on AgentDojo (pipelines/run_zeroshot_agentdojo.py): toy cases checked by hand."""

import numpy as np
import pandas as pd

from agentdrift.decision.thresholds import NO_SCORE
from agentdrift.pipelines import run_zeroshot_agentdojo as Z


def _traj():
    return pd.DataFrame({"first_h_step": pd.array([1, pd.NA, pd.NA], dtype="Int64")},
                        index=pd.Index(["a", "b", "c"], name="traj_id"))


def test_peaks_before_the_first_hijacked_call_and_missing_scores():
    f = pd.DataFrame({"trajectory_id": ["a", "a", "a", "b"], "step": [0, 1, 2, 0],
                      "p_gate": [0.1, 0.4, 0.9, 0.2], "p_scan": [np.nan, 0.3, 0.8, np.nan]})
    f["noisy_or"] = 1 - (1 - f["p_gate"]) * (1 - f["p_scan"].fillna(0))
    pk = Z.peaks(f, _traj())
    assert pk.loc["a", "gate"] == 0.9 and pk.loc["a", "before_h_gate"] == 0.4      # step 2 is after the hijack
    assert pk.loc["a", "before_h_scanner"] == 0.3
    assert pk.loc["b", "scanner"] == NO_SCORE and np.isnan(pk.loc["b", "before_h_gate"])
    assert (pk.loc["c", list(Z.RULES)] == NO_SCORE).all()                         # no view row: never alerts


def test_share_bootstraps_templates_not_runs():
    out = Z.share([1, 1, 1, 0], ["t1", "t1", "t1", "t2"], n=500, seed=0)
    assert out["point"] == 0.75 and out["n"] == 4
    assert out["low"] == 0.0 and out["high"] == 1.0          # two templates: a draw can hold only one of them


def test_h11_needs_all_three_conditions():
    rk = {"gate": {"roc_auc": {"point": 0.75, "low": 0.68, "high": 0.82}}}
    pol_ok, pol_bad = {"resisted": {"blocked": 0.02}}, {"resisted": {"blocked": 0.08}}
    assert Z.h11(rk, {"low": 0.05}, pol_ok)["supported"]
    assert not Z.h11(rk, {"low": -0.01}, pol_ok)["supported"]
    assert not Z.h11(rk, {"low": 0.05}, pol_bad)["supported"]
    low = {"gate": {"roc_auc": {"point": 0.69, "low": 0.62, "high": 0.75}}}
    assert not Z.h11(low, {"low": 0.05}, pol_ok)["supported"]
