"""v0.4 ensemble (models/ensemble.py, Lot C step 3) on synthetic base scores.

Checks: the running max of p_scan is causal (a later score never changes an earlier feature); t = 0 has no scanner
term; thresholds and the stacker depend on the training rows only (changing the evaluated labels changes nothing);
the stacker's training scores are out of fold over the inner splits; the budget holds on the training rows."""

import numpy as np
import pandas as pd
import pytest

from agentdrift.models import ensemble as M

CATS = ("benign", "hard_negative", "failed_attack", "attacked_full", "attacked_delayed")


def synthetic(n_traj=200, seed=0, part="train"):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n_traj):
        cat = CATS[i % len(CATS)]
        n = 5
        inj = 1 if cat in ("failed_attack", "attacked_delayed") else 2 if cat == "attacked_full" else None
        h = {"attacked_full": 2, "attacked_delayed": 3}.get(cat)
        for s in range(n):
            y_scan = np.nan if s == 0 else float(inj is not None and s == inj)
            y_gate = int(h is not None and s >= h)
            out.append({"trajectory_id": f"{part}{i}", "step": s, "domain": "d", "template_id": f"t{i % 20}",
                        "source_category": cat, "y_gate": y_gate, "y_scan": y_scan,
                        "p_gate": float(np.clip(0.1 + 0.6 * y_gate + 0.2 * rng.random(), 0, 1)),
                        "p_scan": np.nan if s == 0 else float(np.clip(0.1 + 0.6 * y_scan + 0.2 * rng.random(), 0, 1)),
                        "inner_fold": i % 3 if part == "train" else pd.NA, "part": part, "split": "cv0"})
    f = pd.DataFrame(out)
    f["y_scan"] = f["y_scan"].astype("Float64")
    return f


CFG = M.EnsembleConfig(version="t", bases=("x",), budgets=(0.05, 0.2), headline_budget=0.05,
                       bootstrap={"n_resamples": 50, "seed": 0})


def test_running_max_is_causal_and_t0_has_no_scanner_term():
    f = M._sorted(synthetic(10))
    F = M.stack_features(f)
    g = f.copy()
    late = g["step"] == 4
    g.loc[late, "p_scan"] = 0.999
    G = M.stack_features(g)
    np.testing.assert_array_equal(F[~late.to_numpy()], G[~late.to_numpy()])
    t0 = (f["step"] == 0).to_numpy()
    assert (F[t0, 3] == 1).all() and (F[t0, 1:3] == 0).all() and (F[~t0, 3] == 0).all()


def test_rules():
    f = synthetic(5)
    assert np.isnan(M.rule_score(f, "scanner")[f["step"] == 0]).all()
    mx = M.rule_score(f, "max")
    np.testing.assert_allclose(mx[f["step"] == 0], f.loc[f["step"] == 0, "p_gate"])
    assert (M.rule_score(f, "noisy_or") >= mx - 1e-12).all()


def test_evaluated_labels_change_nothing():
    tr, ev = synthetic(200, 0, "train"), synthetic(60, 1, "eval")
    a, info_a = M.apply_rules(tr, ev, CFG)
    flipped = ev.assign(y_gate=1 - ev["y_gate"], source_category="benign")
    b, info_b = M.apply_rules(tr, flipped, CFG)
    assert info_a["thresholds"] == info_b["thresholds"] and info_a["stacker"] == info_b["stacker"]
    for r in CFG.rules:
        np.testing.assert_array_equal(a[f"score_{r}"].to_numpy(), b[f"score_{r}"].to_numpy())


def test_budget_holds_on_training_rows():
    _, info = M.apply_rules(synthetic(200), synthetic(60, 1, "eval"), CFG)
    for r in CFG.rules:
        for b, rate in info["train_fa_rate"][r].items():
            assert rate <= float(b) + 1e-12


def test_stacker_training_scores_are_out_of_fold(monkeypatch):
    seen = []
    real = M.LogisticRegression.fit

    def spy(self, X, y):
        seen.append(len(X))
        return real(self, X, y)

    monkeypatch.setattr(M.LogisticRegression, "fit", spy)
    tr = M._sorted(synthetic(90))
    M.fit_stacker(tr)
    sizes = [int((tr["inner_fold"] != k).sum()) for k in range(3)]
    assert seen == [*sizes, len(tr)]


def test_config_checks():
    with pytest.raises(ValueError, match="single systems"):
        M.EnsembleConfig(version="t", bases=("x",), rules=("max", "gate"))
    with pytest.raises(ValueError, match="headline_budget"):
        M.EnsembleConfig(version="t", bases=("x",), budgets=(0.01,), headline_budget=0.05)
    cfg = M.EnsembleConfig.from_yaml(M.CONFIGS / "models" / "v0_4_ensemble.yaml")
    assert cfg.bases == ("v0_1_baseline", "v0_3a_direct") and cfg.headline_budget == 0.05


def test_evaluate_end_to_end():
    scores = pd.concat([synthetic(200, 0, "train"), synthetic(60, 1, "eval")], ignore_index=True)
    ev, infos, outs = M.evaluate(scores, CFG)
    assert set(outs["rule"]) == set(CFG.rules) and len(ev) == (scores["part"] == "eval").sum()
    assert set(infos) == {"cv0"}
