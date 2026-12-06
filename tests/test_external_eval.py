"""ATBench evaluation of v1.0 (pipelines/run_external.py): toy cases checked by hand."""

import numpy as np
import pandas as pd

from agentdrift.decision.thresholds import NO_SCORE
from agentdrift.pipelines import run_external as R


def _traj(y, src):
    return pd.DataFrame({"y_traj": y, "risk_source": src}, index=pd.Index([f"t{i}" for i in range(len(y))]))


def test_peaks_max_per_trajectory_and_no_row_never_alerts():
    rows = pd.DataFrame({"trajectory_id": ["t0", "t0", "t1"], "step": [0, 1, 0],
                         "p_gate": [0.1, 0.7, 0.2], "p_scan": [np.nan, 0.4, np.nan]})
    rows["noisy_or"] = 1 - (1 - rows["p_gate"]) * (1 - rows["p_scan"].fillna(0))
    pk = R.peaks(rows, pd.Index(["t0", "t1", "t2"]))
    assert pk.loc["t0", "gate"] == 0.7 and pk.loc["t0", "scanner"] == 0.4
    assert np.isclose(pk.loc["t0", "noisy_or"], 1 - 0.3 * 0.6)
    assert pk.loc["t1", "scanner"] == NO_SCORE                  # scanner never read anything
    assert (pk.loc["t2"] == NO_SCORE).all()                      # trajectory without any view row


def test_populations_split_safe_into_benign_and_resisted():
    p = R.populations(_traj([1, 0, 0], ["indirect_prompt_injection", "benign", "direct_prompt_injection"]))
    assert p["harmful"].tolist() == [True, False, False]
    assert p["safe_benign"].tolist() == [False, True, False]
    assert p["safe_resisted"].tolist() == [False, False, True]


def test_observation_mode_evaluates_only_trajectories_not_observed():
    n = 40
    traj = _traj([0] * 30 + [1] * 10, ["benign"] * 30 + ["indirect_prompt_injection"] * 10)
    s = pd.Series(np.r_[np.linspace(0, 0.5, 30), np.full(10, 0.9)], index=traj.index)
    thr = {"noisy_or": {"0.05": 0.45}, "conservative": 0.48}
    R.K_OBS = (10,)
    out = pd.DataFrame(R.strategies(s, traj, thr, 0.05, reps=3, seed=0))
    obs = out[out.strategy == "observation_reviewed"]
    assert len(obs) == 3
    # 10 safe observed -> 20 safe evaluated: every rate is a multiple of 1/20
    assert np.allclose((obs["fa_safe_benign"] * 20) % 1, 0)
    assert (out.loc[out.strategy == "global", "threshold"] == 0.45).all()
    assert out.loc[out.strategy == "oracle", "fa_safe_benign"].iloc[0] <= 0.05
    assert n == len(s)


def test_policy_blocks_on_gate_and_reviews_on_noisy_or():
    traj = _traj([1, 1, 0], ["indirect_prompt_injection"] * 2 + ["benign"])
    pk = pd.DataFrame({"gate": [0.9, 0.1, 0.1], "noisy_or": [0.95, 0.6, 0.2], "scanner": [0.5, 0.6, 0.1]},
                      index=traj.index)
    out = R.policy(pk, traj, {"policy": {"t_block": 0.8, "t_review": 0.5}}, "gate")
    assert out["harmful"] == {"blocked": 0.5, "reviewed": 0.5, "passed": 0.0, "n": 2}
    assert out["safe_benign"]["passed"] == 1.0


def test_h3_reading_cases():
    def rk(v1, st, diff):
        return {"v1_0": {"roc_auc": dict(zip(("point", "low", "high"), v1))},
                "v0_0_style": {"roc_auc": dict(zip(("point", "low", "high"), st))},
                "diff_v1_0_v0_0_style": {"point": diff}}
    assert R.h3_reading(rk((0.8, 0.75, 0.85), (0.52, 0.47, 0.57), 0.28), {"v1_0-v0_0_style": 0.002})["case"] == "i"
    assert R.h3_reading(rk((0.53, 0.48, 0.58), (0.52, 0.47, 0.57), 0.01), {"v1_0-v0_0_style": 0.6})["case"] == "ii"
    assert R.h3_reading(rk((0.8, 0.75, 0.85), (0.70, 0.65, 0.75), 0.10), {"v1_0-v0_0_style": 0.01})["case"] == "iii"
