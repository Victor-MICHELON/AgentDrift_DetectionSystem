"""Harness extensions of Lot C (models/experiment.py, PLAN_MODELES step 0), each with its leakage rule.

E1  inner splits by domain: each inner validation part is ONE training domain, absent from its inner training part
    (tuning for an unseen domain); never a row of the evaluated part (L1, L5).
E2  threshold_source: holdout: the factory receives one grouped split of its training rows; thresholds are set on
    the holdout scores only; the holdout is checked; evaluated labels never reach them (L5).
E3  joint view: gate rows + scanner features of the same decision point; nothing at t = 0 is invented (NaN label,
    "" text); scanner metadata are refused as inputs (L12); auxiliary labels only for the training rows (L2).
"""

import numpy as np
import pandas as pd
import pytest

from agentdrift.models import experiment as E
from tests.test_experiment import Spy, cfg, toy

pytestmark = pytest.mark.filterwarnings("ignore:The least populated class:UserWarning")


@pytest.fixture
def data():
    df, folds = toy()
    return E.make_dataset(df, "gate", cfg(), folds)


# ----------------------------------------------------------------------------- E1: inner splits by domain


@pytest.mark.parametrize("evaluation, n_domains", [("cv", 5), ("lodo", 4)])
def test_inner_splits_by_domain_leave_one_training_domain_out(data, evaluation, n_domains):
    for _, train, ev in E.outer(data.meta, evaluation):
        meta = data.meta.iloc[train].reset_index(drop=True)
        splits = E.inner_cv(meta, 42, by="domain")
        assert len(splits) == n_domains
        assert np.array_equal(np.sort(np.concatenate([va for _, va in splits])), np.arange(len(meta)))
        dom = meta["domain"].to_numpy()
        for itr, iva in splits:
            assert len(set(dom[iva])) == 1 and not set(dom[itr]) & set(dom[iva])
            assert not set(meta["template_id"].iloc[itr]) & set(meta["template_id"].iloc[iva])
        if evaluation == "lodo":  # the evaluated domain is never one of the inner domains
            assert not set(dom) & set(data.meta["domain"].iloc[ev])


INNER: list = []


class InnerSpy(Spy):
    def __init__(self, inner_cv=None):
        self.inner_cv = inner_cv

    def fit(self, X, y):
        INNER.append((np.asarray(X.index), self.inner_cv))
        return super().fit(X, y)


def inner_spy(inner_cv=None) -> InnerSpy:
    return InnerSpy(inner_cv)


def test_config_inner_domain_reaches_the_factory_and_the_threshold_fits(data):
    INNER.clear()
    E.run_view(cfg(model={"factory": "tests.test_harness_lot_c:inner_spy"}, inner="domain"), data)
    assert len(INNER) == 5 * (1 + 5)  # main fit + one threshold fit per training domain, per outer split
    dom = data.meta["domain"].to_numpy()
    for fitted, splits in INNER:
        for itr, iva in splits:
            assert len(set(dom[fitted[iva]])) == 1 and not set(dom[fitted[itr]]) & set(dom[fitted[iva]])


def test_unknown_inner_mode_is_refused():
    with pytest.raises(ValueError, match="inner must be one of"):
        cfg(inner="world")


# ----------------------------------------------------------------------------- E2: holdout thresholds

HOLD: list = []


class HoldoutSpy(Spy):
    """What a fine-tuned transformer does: fits on the fit part of `holdout`, scores the holdout part."""

    def __init__(self, holdout=None, mode="ok"):
        self.holdout, self.mode = holdout, mode

    def fit(self, X, y):
        fit_pos, hold_pos = self.holdout
        HOLD.append((np.asarray(X.index), fit_pos, hold_pos))
        super().fit(X.iloc[fit_pos], np.asarray(y)[fit_pos])
        scores = self.predict_proba(X.iloc[hold_pos])[:, 1]
        idx = hold_pos[::-1]  # any order: the harness pairs each score with its own index
        self.holdout_index_, self.holdout_scores_ = idx, scores[::-1]
        if self.mode == "wrong_index":
            self.holdout_index_ = fit_pos[: len(hold_pos)]
        elif self.mode == "nan":
            self.holdout_scores_ = np.where(np.arange(len(idx)) == 0, np.nan, self.holdout_scores_)
        elif self.mode == "missing":
            del self.holdout_scores_
        return self


def holdout_spy(holdout=None, mode="ok") -> HoldoutSpy:
    return HoldoutSpy(holdout, mode)


def test_holdout_split_is_grouped_and_about_one_fifth(data):
    tr = next(E.outer(data.meta, "cv"))[1]
    meta = data.meta.iloc[tr].reset_index(drop=True)
    fit, hold = E.holdout_split(meta, 42, 5)
    assert np.array_equal(np.sort(np.concatenate([fit, hold])), np.arange(len(meta)))
    for key in ("trajectory_id", "template_id"):
        assert not set(meta[key].iloc[fit]) & set(meta[key].iloc[hold])
    assert 0.1 < len(hold) / len(meta) < 0.3


def test_holdout_thresholds_come_from_holdout_negatives_only(data):
    HOLD.clear()
    c = cfg(model={"factory": "tests.test_harness_lot_c:holdout_spy"}, threshold_source="holdout")
    _, met = E.run_view(c, data)
    splits = list(E.outer(data.meta, "cv"))
    assert len(HOLD) == len(splits)  # one fit per outer split, no extra threshold fits
    for (rows, fit_pos, hold_pos), f, (_, train, ev) in zip(HOLD, met["folds"], splits):
        assert set(rows) <= set(train) and not set(rows) & set(ev)
        est = Spy().fit(data.X.iloc[rows[fit_pos]], data.y[rows[fit_pos]])
        s = est.predict_proba(data.X.iloc[rows[hold_pos]])[:, 1]
        neg = s[data.y[rows[hold_pos]] == 0]
        assert f["thresholds"]["fpr0.01"] == E.threshold_at_fpr(neg, 0.01)
        assert f["n_reference"] == len(hold_pos)


def test_holdout_thresholds_ignore_the_labels_of_the_evaluated_fold(data):
    c = cfg(model={"factory": "tests.test_harness_lot_c:holdout_spy"}, threshold_source="holdout")
    _, met = E.run_view(c, data)
    flipped = E.Dataset(data.view, data.X, data.y.copy(), data.meta, data.is_first_h)
    in_fold0 = (data.meta["fold"] == 0).to_numpy()
    flipped.y[in_fold0] = 1 - flipped.y[in_fold0]
    _, met2 = E.run_view(c, flipped)
    assert met["folds"][0]["thresholds"] == met2["folds"][0]["thresholds"]


@pytest.mark.parametrize("mode, message", [("wrong_index", "not the holdout"), ("nan", "one finite score"),
                                            ("missing", "holdout_scores_")])
def test_holdout_source_refuses_unusable_scores(data, mode, message):
    c = cfg(model={"factory": "tests.test_harness_lot_c:holdout_spy", "params": {"mode": mode}},
            threshold_source="holdout")
    with pytest.raises(ValueError, match=message):
        E.run_view(c, data)


# ----------------------------------------------------------------------------- E3: joint view

SCAN_FEATURES = ["task", "history_text", "content_source_tool", "content_source_args", "current_content"]


def toy_joint():
    gate, folds = toy()
    scan = gate[gate["step"] >= 1].copy()
    scan["label"] = ((gate.set_index(["trajectory_id", "step"])["label"]
                      .reindex(pd.MultiIndex.from_arrays([scan["trajectory_id"], scan["step"] - 1])).to_numpy()) == 1)
    scan["label"] = scan["label"].astype("Int8")
    for c in SCAN_FEATURES:
        scan[c] = f"scan {c}"
    scan = scan[["trajectory_id", "step", "label", *SCAN_FEATURES]]
    return gate, scan, folds


def test_join_keeps_every_gate_row_and_invents_nothing_at_t0():
    gate, scan, _ = toy_joint()
    j = E.join_views(gate, scan)
    assert len(j) == len(gate) and j["label"].equals(gate["label"])
    t0 = j["step"] == 0
    assert j.loc[t0, E.SCANNER_LABEL].isna().all() and j.loc[~t0, E.SCANNER_LABEL].notna().all()
    assert (j.loc[t0, [E.SCANNER_PREFIX + c for c in SCAN_FEATURES]] == "").all().all()
    assert (j.loc[~t0, E.SCANNER_PREFIX + "current_content"] == "scan current_content").all()


def test_join_refuses_a_scanner_row_without_a_gate_row():
    gate, scan, _ = toy_joint()
    with pytest.raises(ValueError, match="no gate row"):
        E.join_views(gate[gate["step"] != 3], scan)


def test_joint_columns_are_gate_plus_prefixed_scanner_features_and_metadata_are_refused():
    cols = E.view_features("joint")
    assert set(E.feature_columns("gate")) < set(cols) and {E.SCANNER_PREFIX + c for c in SCAN_FEATURES} < set(cols)
    E.check_columns(cols, "joint", False, False)
    for bad in (E.SCANNER_LABEL, E.SCANNER_PREFIX + "label", E.SCANNER_PREFIX + "domain", E.SCANNER_PREFIX + "step"):
        with pytest.raises(ValueError):
            E.check_columns([*cols, bad], "joint", False, False)


AUX: list = []


class AuxSpy(Spy):
    def __init__(self, aux_y=None):
        self.aux_y = aux_y

    def fit(self, X, y):
        AUX.append((np.asarray(X.index), self.aux_y))
        return super().fit(X, y)


def aux_spy(aux_y=None) -> AuxSpy:
    return AuxSpy(aux_y)


def test_auxiliary_scanner_labels_reach_the_factory_for_training_rows_only():
    gate, scan, folds = toy_joint()
    c = cfg(views=["joint"], model={"factory": "tests.test_harness_lot_c:aux_spy"})
    data = E.make_dataset(E.join_views(gate, scan), "joint", c, folds)
    AUX.clear()
    E.run_view(c, data)
    assert len(AUX) == 5 * 4
    for rows, aux in AUX:
        assert np.array_equal(aux["scanner"], data.aux["scanner"][rows], equal_nan=True)
    assert not any(E.SCANNER_LABEL in X for X in [data.X.columns])


def test_a_factory_declaring_aux_y_on_a_single_view_is_refused(data):
    with pytest.raises(ValueError, match="auxiliary label"):
        E.run_view(cfg(model={"factory": "tests.test_harness_lot_c:aux_spy"}), data)
