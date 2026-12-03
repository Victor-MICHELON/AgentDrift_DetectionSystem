"""pipelines/run_v1.py (Lot D step 6, KAN-65): the fixed test set stays closed unless the model is frozen, committed
and never evaluated; the evaluation sets every threshold on training rows only."""

import numpy as np
import pytest
import yaml

from agentdrift.pipelines import run_v1 as V
from tests.test_scores import table

CFG = yaml.safe_load(V.CONFIG.read_text())


def test_config_is_not_frozen_yet_and_lists_its_test_family():
    assert CFG["frozen"] is False                     # flipped only once H5 / H6 / policy are decided (JOURNAL)
    assert set(CFG["comparisons"]) == {"gate_pr_auc", "scanner_pr_auc", "stopped_headline"}


@pytest.mark.parametrize("frozen,dirty,exists,reopen,ok", [
    (False, False, False, None, False),               # not frozen
    (True, True, False, None, False),                 # uncommitted changes
    (True, False, True, None, False),                 # already opened once
    (True, False, True, "bug found after opening", True),
    (True, False, False, None, True),
])
def test_final_guard(tmp_path, frozen, dirty, exists, reopen, ok):
    if exists:
        (tmp_path / "metrics.json").write_text("{}")
    cfg = dict(CFG, frozen=frozen)
    if ok:
        V.final_allowed(cfg, tmp_path, reopen, dirty)
    else:
        with pytest.raises(PermissionError, match="stays closed"):
            V.final_allowed(cfg, tmp_path, reopen, dirty)


def _one_split(seed):
    f = table(n_traj=300, seed=seed)
    return f[f["split"] == "cv0"].assign(split="s")


def test_evaluate_uses_training_rows_for_every_threshold():
    t = _one_split(0)
    cfg = dict(CFG, bootstrap={"n_resamples": 50, "seed": 0})
    a = V.evaluate(t, cfg, 50, 0)
    flipped = t.copy()
    ev = flipped["part"] == "eval"
    flipped.loc[ev, "p_gate"] = 1 - flipped.loc[ev, "p_gate"]   # evaluated scores changed
    b = V.evaluate(flipped, cfg, 50, 0)
    for budget in a["first_alert"]:
        assert a["first_alert"][budget]["threshold"] == b["first_alert"][budget]["threshold"]
    assert a["policy"]["t_block"] == b["policy"]["t_block"]
    assert 0 <= a["first_alert"]["0.05"]["stopped"] <= 1


def test_compare_is_zero_for_identical_systems_and_has_holm():
    t = _one_split(1)
    cfg = dict(CFG, bootstrap={"n_resamples": 50, "seed": 0})
    a = V.evaluate(t, cfg, 50, 0)
    c = V.compare(a, a, cfg, 50, 0)
    assert c["gate_pr_auc"]["point"] == 0 and c["stopped_headline"]["point"] == 0
    assert all("p_holm" in c[k] for k in cfg["comparisons"])
    assert np.isclose(c["stopped_headline"]["p"], 1.0)


def test_equal_false_alert_reading_and_claim_rule():
    cfg = dict(CFG, bootstrap={"n_resamples": 50, "seed": 0})
    t = _one_split(2)
    a = V.evaluate(t, cfg, 50, 0)
    assert set(a["equal_fa"]) == set(cfg["equal_fa_grid"])
    for fa, out in a["equal_fa"].items():                      # the observed false-alert rate respects the target
        s = V.early.summary(a["traj"], out)
        assert s["fa_rate"] <= fa + 1e-9
    c = V.compare(a, a, cfg, 50, 0)
    e = c["stopped_equal_fa_0.05"]
    assert e["point"] == 0 and e["low"] == e["high"] == 0
    assert c["claim_stops_more_attacks"] == {"same_training_budget": False, "equal_observed_false_alerts": False,
                                             "claim_holds": False}
    fake = {"stopped_headline": {"point": 0.04, "p_holm": 0.003},
            "stopped_equal_fa_0.05": {"low": -0.01, "high": 0.03}}
    assert V.claim_stops_more(fake, cfg)["claim_holds"] is False        # wins at equal budget only: no claim
    fake["stopped_equal_fa_0.05"]["low"] = 0.002
    assert V.claim_stops_more(fake, cfg)["claim_holds"] is True


def test_gate_blocking_threshold_comes_from_the_gate_on_training_rows_only():
    cfg = dict(CFG, bootstrap={"n_resamples": 50, "seed": 0})
    assert cfg["policy"]["block_on"] == "gate"
    t = _one_split(3)
    a = V.evaluate(t, cfg, 50, 0)
    tr = t[t["part"] == "train"]
    by_hand = V.budget_threshold(V.negatives(V.trajectory_peaks(tr, tr["p_gate"]))["peak"],
                                 cfg["policy"]["block_budget"])
    assert a["policy"]["t_block"] == pytest.approx(by_hand)
    flipped = t.copy()
    ev = flipped["part"] == "eval"
    flipped.loc[ev, "p_gate"] = 1 - flipped.loc[ev, "p_gate"]            # evaluated gate scores changed
    assert V.evaluate(flipped, cfg, 50, 0)["policy"]["t_block"] == a["policy"]["t_block"]


def test_latency_measures_without_touching_scores(monkeypatch):
    """`_latency` only times the scoring calls: one decision = one row of each view, never a changed score."""
    import numpy as np
    import pandas as pd
    from agentdrift.models import ensemble as M
    calls = []
    monkeypatch.setattr(M, "score", lambda est, X: calls.append(len(X)) or np.zeros(len(X)))
    view = type("V", (), {"X": pd.DataFrame({"a": range(10)})})()
    out = M._latency(None, view, np.arange(10), None, view, np.arange(10), batch_s=0.01, n_single=4)
    assert out["decisions"] == 10 and out["single_sample"] == 4 and out["device"] == "cpu"
    assert out["batch_ms_per_decision"] == 1.0 and out["single_ms_per_decision"] >= 0
    assert calls == [1] * 8                      # 4 decisions x (gate row + scanner row), one row at a time
