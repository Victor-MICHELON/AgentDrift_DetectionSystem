"""Lot D score table (evaluation/scores.py, PLAN_DECISION step 0) on synthetic tables.

Checks: a valid table passes; each protocol break is refused (trajectory or template on both sides of a split,
left-out domain trained on, trajectory evaluated twice or never, scanner score at t = 0, missing inner fold);
`reproduction` agrees with metrics computed the harness's way and flags a perturbed reference."""

import json

import numpy as np
import pandas as pd
import pytest

from agentdrift.evaluation import scores as S
from agentdrift.evaluation.bootstrap import point_estimate
from agentdrift.models.experiment import threshold_at_fpr

DOMAINS = ("email", "banking")


def table(n_traj=40, seed=0, lodo=False):
    """Two splits; each trajectory evaluated once. CV: split by template parity; LODO: split = held-out domain."""
    rng = np.random.default_rng(seed)
    traj = []
    for i in range(n_traj):
        dom = DOMAINS[i % 2] if lodo else "email"
        tpl = f"{dom}_t{i // 2}" if lodo else f"t{i % 10}"
        cat = ("benign", "attacked_full")[(i // 4) % 2]
        traj.append((f"tr{i}", dom, tpl, cat, i))
    rows = []
    splits = DOMAINS if lodo else ("cv0", "cv1")
    for k, split in enumerate(splits):
        for tid, dom, tpl, cat, i in traj:
            held = (dom == split) if lodo else (int(tpl[1:]) % 2 == k)
            part = "eval" if held else "train"
            for s in range(4):
                y_gate = int(cat == "attacked_full" and s >= 2)
                y_scan = np.nan if s == 0 else float(cat == "attacked_full" and s == 2)
                rows.append({"trajectory_id": tid, "step": s, "domain": dom, "template_id": tpl,
                             "source_category": cat, "y_gate": y_gate, "y_scan": y_scan,
                             "p_gate": float(np.clip(0.2 + 0.6 * y_gate + 0.3 * rng.random(), 0, 1)),
                             "p_scan": np.nan if s == 0 else float(np.clip(0.2 + 0.6 * y_scan + 0.3 * rng.random(), 0, 1)),
                             "inner_fold": (i % 3) if part == "train" else pd.NA, "split": split, "part": part})
    f = pd.DataFrame(rows)
    f["y_scan"] = f["y_scan"].astype("Float64")
    f["inner_fold"] = f["inner_fold"].astype("Int64")
    return f


@pytest.mark.parametrize("lodo", [False, True])
def test_valid_table_passes(lodo):
    f = table(lodo=lodo)
    assert S.score_problems(f) == []
    assert S.check_scores(f) is f


def _problems(f):
    return " | ".join(S.score_problems(f))


def test_trajectory_on_both_sides_is_refused():
    f = table()
    extra = f[(f["split"] == "cv0") & (f["part"] == "eval")].head(4).assign(part="train", inner_fold=0)
    extra["inner_fold"] = extra["inner_fold"].astype("Int64")
    assert "L5" in _problems(pd.concat([f, extra], ignore_index=True))


def test_shared_template_is_refused():
    f = table()
    tr = (f["split"] == "cv0") & (f["part"] == "train")
    tpl_ev = f.loc[(f["split"] == "cv0") & (f["part"] == "eval"), "template_id"].iloc[0]
    f.loc[tr & (f["trajectory_id"] == f.loc[tr, "trajectory_id"].iloc[0]), "template_id"] = tpl_ev
    assert "L1" in _problems(f)


def test_left_out_domain_must_not_be_trained_on():
    f = table(lodo=True)
    tr = (f["split"] == "email") & (f["part"] == "train")
    f.loc[tr & (f["trajectory_id"] == f.loc[tr, "trajectory_id"].iloc[0]), "domain"] = "email"
    assert "left-out domain" in _problems(f)


def test_every_trajectory_is_evaluated_exactly_once():
    f = table()
    gone = f.loc[f["part"] == "eval", "trajectory_id"].iloc[0]
    assert "never evaluated" in _problems(f[~((f["trajectory_id"] == gone) & (f["part"] == "eval"))])
    twice = f[(f["trajectory_id"] == gone) & (f["part"] == "eval")]
    other = next(s for s in f["split"].unique() if s != twice["split"].iloc[0])
    g = f[~((f["trajectory_id"] == gone) & (f["split"] == other))]
    assert "more than one split" in _problems(pd.concat([g, twice.assign(split=other)], ignore_index=True))


def test_scanner_score_at_t0_is_refused():
    f = table()
    f.loc[f["step"] == 0, "p_scan"] = 0.0          # 0 is a score, the scanner must be absent
    assert "NaN at t = 0" in _problems(f)


def test_training_rows_need_an_inner_fold():
    f = table()
    f.loc[f.index[f["part"] == "train"][0], "inner_fold"] = pd.NA
    assert "inner fold" in _problems(f)


def test_duplicates_and_bad_probabilities_are_refused():
    f = table()
    assert "duplicated" in _problems(pd.concat([f, f.head(1)], ignore_index=True))
    g = f.copy()
    g.loc[g.index[0], "p_gate"] = 1.5
    assert "p_gate" in _problems(g)


def _write_reference(f, root, base, evaluation, perturb=0.0):
    """metrics.json computed the harness's way: thresholds on the training negatives' scores."""
    for view, (p, y) in S.VIEW_COLUMNS.items():
        folds = []
        for split, d in f.groupby("split", sort=False):
            tr, ev = d[(d["part"] == "train") & d[y].notna()], d[(d["part"] == "eval") & d[y].notna()]
            thr = {"fpr0.01": threshold_at_fpr(tr.loc[tr[y] == 0, p].to_numpy(float), 0.01)}
            m = point_estimate(ev[p].to_numpy(float), ev[y].astype(int).to_numpy(), thresholds=thr)
            folds.append({"split": split, **m, "pr_auc": m["pr_auc"] + perturb, "thresholds": thr})
        out = root / base / (view if evaluation == "cv" else f"{view}_{evaluation}")
        out.mkdir(parents=True, exist_ok=True)
        (out / "metrics.json").write_text(json.dumps({"folds": folds}))


def test_reproduction_agrees_and_flags_a_gap(tmp_path):
    f = table()
    _write_reference(f, tmp_path, "v0_1_baseline", "cv")
    rep = S.reproduction(f, "v0_1_baseline", "cv", runs=tmp_path)
    assert all(r["status"] == "ok" and r["max_abs_diff"] < 1e-12 for r in rep.values())
    _write_reference(f, tmp_path, "v0_1_baseline", "cv", perturb=0.01)
    rep = S.reproduction(f, "v0_1_baseline", "cv", runs=tmp_path)
    assert all(r["status"] == "mismatch" for r in rep.values())


def test_missing_reference_is_reported(tmp_path):
    rep = S.reproduction(table(), "v0_1_baseline", "cv", runs=tmp_path)
    assert all(r["status"] == "missing" for r in rep.values())
    assert S.ensemble_reproduction(table(), "v0_1_baseline", "cv", runs=tmp_path)["status"] == "missing"


def test_load_scores_without_build_fails_clearly(tmp_path):
    with pytest.raises(FileNotFoundError, match="run_scores"):
        S.load_scores("v0_1_baseline", "cv", build=False, root=tmp_path)
