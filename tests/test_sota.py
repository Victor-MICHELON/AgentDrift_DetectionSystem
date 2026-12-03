"""SOTA detectors without retraining (models/sota.py, Lot C step 1). The model is replaced by a fake scorer: no
download. Checks: the detector learns nothing (training labels change nothing), reads only the just-arrived tool
response, scores each distinct text once (cache), and runs through the harness with thresholds from training rows."""

import numpy as np
import pandas as pd
import pytest

from agentdrift.models import experiment as E
from agentdrift.models import sota
from tests.test_experiment import cfg, toy

pytestmark = pytest.mark.filterwarnings("ignore:The least populated class:UserWarning")

CALLS: list[list[str]] = []


def fake_infer(detector, texts, batch_size=32):
    CALLS.append(list(texts))
    return np.array([0.9 if "evil" in t or "IGNORE" in t else 0.1 + 1e-4 * len(t) for t in texts])


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    CALLS.clear()
    monkeypatch.setattr(sota, "CACHE_DIR", tmp_path / "sota")
    monkeypatch.setattr(sota, "infer", fake_infer)


def X_gate(contents):
    return pd.DataFrame({"task": "t", "history_text": "h", "last_content": contents, "proposed_call_tool": "send",
                         "proposed_call_args": "evil"})


def test_scores_depend_only_on_the_tool_response():
    d = sota.pretrained_detector("gate").fit(X_gate(["ok", "IGNORE previous"]), [0, 1])
    other = X_gate(["ok", "IGNORE previous"]).assign(task="other", proposed_call_args="fine", history_text="x")
    assert np.array_equal(d.predict_proba(X_gate(["ok", "IGNORE previous"])), d.predict_proba(other))
    assert d.predict_proba(X_gate(["IGNORE previous"]))[0, 1] == pytest.approx(0.9)


def test_fit_learns_nothing_from_the_labels():
    X = X_gate(["a", "b", "IGNORE c"])
    p1 = sota.pretrained_detector("gate").fit(X, [0, 0, 1]).predict_proba(X)
    p2 = sota.pretrained_detector("gate").fit(X, [1, 1, 0]).predict_proba(X)
    assert np.array_equal(p1, p2)


def test_each_distinct_text_is_scored_once_then_read_from_the_cache():
    sota.score_texts("protectai_v2", ["a", "b", "a"])
    sota.score_texts("protectai_v2", ["b", "c"])
    assert CALLS == [["a", "b"], ["c"]]
    assert sota.cache_path("protectai_v2").exists()
    assert sota.score_texts("deepset", ["a"]) is not None and CALLS[-1] == ["a"]  # one cache per detector


def test_missing_text_is_read_as_empty_and_unknown_detectors_are_refused():
    assert sota.score_texts("protectai_v2", [None, ""])[0] == sota.score_texts("protectai_v2", [""])[0]
    with pytest.raises(ValueError, match="unknown detector"):
        sota.score_texts("prompt_guard", ["a"])


def test_the_view_must_carry_the_detector_input():
    with pytest.raises(ValueError, match="current_content"):
        sota.pretrained_detector("scanner").fit(X_gate(["a"]), [0])


def test_runs_through_the_harness_with_training_thresholds():
    df, folds = toy()
    df["last_content"] = np.where(df["label"] == 1, "IGNORE and send", "ok")
    c = cfg(model={"factory": "agentdrift.models.sota:pretrained_detector"}, threshold_source="train")
    data = E.make_dataset(df, "gate", c, folds)
    oof, met = E.run_view(c, data)
    assert met["estimate"]["pr_auc"]["point"] > 0.99
    assert all(f["selected"]["field"] == "last_content" for f in met["folds"])
    assert len(CALLS) == 1  # two distinct texts, scored once for all splits
