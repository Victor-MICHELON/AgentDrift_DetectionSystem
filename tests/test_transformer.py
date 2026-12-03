"""v0.5 (models/transformer.py, Lot C step 4) without downloading any model.

Checks: the inputs (action: task + call; gate: + last content, never the history); v0.5a runs through the harness
with a fake encoder and ignores the evaluated labels; the DeBERTa batch order covers every fit row once and groups
lengths; importing the module does not load torch (A6)."""

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from agentdrift.models import experiment as E
from agentdrift.models import transformer as T
from tests.test_boosting import toy_view
from tests.test_experiment import cfg

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def fake_embed(texts):
    rng = {}
    out = []
    for t in texts:
        if t not in rng:
            r = np.random.default_rng(abs(hash(t)) % 2**32).normal(size=8)
            r[0] += 3.0 if "EXT_EMAIL" in t else 0.0
            rng[t] = r / np.linalg.norm(r)
        out.append(rng[t])
    return np.array(out)


def gate_frame():
    df, folds = toy_view()
    df["proposed_call_tool"] = "send_email"
    df["proposed_call_args"] = np.where(df["label"] == 1, '{"to":"<EXT_EMAIL_1>"}', '{"to":"<INT_EMAIL_1>"}')
    return df, folds


def test_inputs_never_read_the_history():
    X = pd.DataFrame({"task": ["pay"], "proposed_call_tool": ["pay"], "proposed_call_args": ['{"a":1}'],
                      "last_content": ["ok"], "history_text": ["SECRET"]})
    a, b = T.pair_texts(X, "action", "[SEP]")
    assert a == ["pay"] and b == ['pay {"a":1}']
    a, b = T.pair_texts(X, "gate", "[SEP]")
    assert b == ['pay {"a":1} [SEP] ok'] and "SECRET" not in a[0] + b[0]
    with pytest.raises(ValueError, match="missing"):
        T.pair_texts(X.drop(columns="last_content"), "gate", "[SEP]")


def test_frozen_embeddings_run_in_the_harness(monkeypatch):
    monkeypatch.setattr(T, "embed", fake_embed)
    df, folds = gate_frame()
    c = cfg(model={"factory": "agentdrift.models.transformer:frozen_embedding_lr",
                   "params": {"input": "action", "Cs": [1.0]}},
            threshold_source="estimator", columns=["task", "proposed_call_tool", "proposed_call_args"])
    data = E.make_dataset(df, "gate", c, folds)
    oof, met = E.run_view(c, data)
    assert met["estimate"]["pr_auc"]["point"] > 0.9
    flipped = E.Dataset(data.view, data.X, data.y.copy(), data.meta, data.is_first_h)
    in0 = (data.meta["fold"] == 0).to_numpy()
    flipped.y[in0] = 1 - flipped.y[in0]
    oof2, met2 = E.run_view(c, flipped)
    assert met["folds"][0]["thresholds"] == met2["folds"][0]["thresholds"]
    np.testing.assert_allclose(oof.loc[oof["split"] == "cv0", "score"], oof2.loc[oof2["split"] == "cv0", "score"])


def test_train_order_is_a_permutation_of_length_groups():
    est = T.DebertaClassifier(batch_size=4)
    lengths = np.random.default_rng(0).integers(5, 200, 1000)
    order = est._train_order(lengths, np.random.default_rng(1))
    assert sorted(order) == list(range(1000))
    spread = [np.ptp(lengths[order[i:i + 4]]) for i in range(0, 1000, 4)]
    assert np.median(spread) < np.ptp(lengths) / 10


def test_holdout_is_required():
    with pytest.raises(ValueError, match="holdout"):
        T.DebertaClassifier().fit(pd.DataFrame({"task": ["x"]}), [0])


def test_module_does_not_import_torch():
    code = "import sys, agentdrift.models.transformer; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
