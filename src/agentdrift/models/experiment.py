"""Experiment harness (B.0, KAN-61): one leakage-safe loop to train and evaluate every model version.

    python -m agentdrift.pipelines.run_experiment --config configs/models/<version>.yaml

A version is ONE YAML file (configs/models/), read by `ExperimentConfig.from_yaml`:

    version: v0_0_majority          # results/runs/<version>/<view>[_<evaluation>]/
    kind: trivial                   # trivial | shortcut | model ("shortcut" = reads a generator regularity)
    views: [scanner, gate]
    text: anon                      # anon (default) | masked | raw (H3 ablation only)
    include_thought: false
    columns: null                   # subset of views.feature_columns(view); null = all of them
    uses_position: false            # only a kind: shortcut may read the step index t
    evaluation: cv                  # cv (5 folds by template) | lodo (leave one domain out) | world_fold (control)
    model:
      factory: agentdrift.models.baselines:majority    # "module:function" returning an sklearn estimator
      params: {}
    threshold_source: inner_oof     # inner_oof | train | estimator (see below)
    target_fpr: [0.01, 0.002]       # per-step FPR operating points (configs/split.yaml)
    bootstrap: {n_resamples: 2000, seed: 42}
    seed: 42
    train_fraction: 1.0             # < 1: learning curve, a random share of the TRAINING templates of each split
    inner: template                 # template (default) | domain: inner splits for tuning (Lot C, E1)
    holdout_folds: 5                # threshold_source: holdout -> the holdout is 1 / holdout_folds of the rows (E2)

Lot C extensions (PLAN_MODELES step 0):
    E1 `inner: domain`    inner splits leave one TRAINING domain out: tuning for an unseen domain (v0.2 limit 1).
    E2 `holdout`          a factory declaring `holdout` receives ONE grouped split (fit, holdout) of its training rows;
                          with `threshold_source: holdout` the fitted estimator exposes `holdout_index_` (that
                          holdout, checked) and `holdout_scores_`, and thresholds are set on those rows only. For
                          models too costly for inner CV (fine-tuned transformers).
    E3 view `joint`       gate rows + scanner features of the same decision point (`scan__*`, "" at t = 0); label
                          y_gate. A factory declaring `aux_y` receives {"scanner": y_scan of its training rows, NaN
                          at t = 0}: the ensemble trains its scanner base model on its own label (H2).

Contract of the loop, for each outer split (k, train rows, evaluated rows):

    estimator   factory(**params) is called afresh and fitted on the TRAINING rows only (L2). A factory that declares
                an `inner_cv` argument receives `inner_splits` of the training part (grouped by template, stratified
                like the outer folds): calibration and tuning happen there and nowhere else (L5).
    thresholds  the score threshold of each target FPR is set on scores of the TRAINING part, never on the
                evaluated rows (L5). `inner_oof` (default): out-of-fold scores of the training part over its inner
                splits, an honest estimate of how unseen negatives score. `train`: in-sample scores of the fitted
                model, cheaper but optimistic (a model that memorises its negatives gets a threshold that is too low,
                hence an observed FPR above target); kept for cheap baselines only. `estimator`: the fitted estimator
                exposes `inner_oof_scores_`, one out-of-fold score per training row computed over ITS OWN `inner_cv`
                (a tuned / AutoML model already ran those fits: refitting 3 more times per outer split would triple
                the cost). The harness checks the shape and finiteness, not how the scores were obtained: that is the
                factory's duty, with a test. The scores belong to the configuration chosen ON those inner splits, so
                they are slightly optimistic: compare once against `inner_oof` before relying on them.
    factory     arguments a factory may declare, each passed by the harness: `inner_cv` (inner splits of its training
                rows), `view` ("scanner" | "gate": which fields the model reads) and `memory` (a per-run cache
                directory for `Pipeline(memory=...)`, so that a vectoriser fitted with the same parameters on the same
                rows is computed once; None when the run has no cache).
    inputs      the matrix X holds only feature columns of the view (`check_columns`): keys, labels, groups,
                diagnostics and generator metadata (NON_FEATURE_COLUMNS, FORBIDDEN_FIELDS) are refused; the step
                index t only for a declared shortcut (L3, L12). The fixed test set is never read: `read_view` hides
                it and any test row is refused (L5).

Outputs per view (and evaluation mode):

    oof.parquet   one row per decision point (not versioned): trajectory_id, step, label, score, view, split,
                  version, domain, template_id, is_first_h (gate; NA for scanner), thr@<target> (threshold of the
                  split that produced the row). Enough for D's first-alert metrics without re-running anything.
    metrics.json  config, seed, git hash, folds fingerprint, library versions, duration; per split metrics and
                  mean +- std over splits; `estimate` = mean over splits with a 95 % cluster-bootstrap CI over
                  templates stratified by split (`split_resamples`, paired across models); train / evaluation gap;
                  recall by attack type and alert rate by negative class, joined AFTER prediction for analysis only.

Per split, when the scores are probabilities (all in [0, 1]): Brier score and ECE (10 equal-mass bins,
`evaluation/metrics.py`); `None` otherwise (a decision function is not a probability). When the fitted estimator
exposes `selected_` (e.g. the C chosen on the inner splits), it is written with its split: if the splits choose
different hyperparameters, metrics.json shows it.

`pooled_oof` (diagnostic only) ranks all out-of-fold rows together: that mixes the score scales of five models
and is biased (a constant model gets a pooled ROC-AUC of 0.41 on the toy test, AI_AUDIT). The headline is `estimate`.
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import logging
import pickle
import platform
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.base import clone

from agentdrift.config import INTERIM, ROOT, RUNS, load_config
from agentdrift.evaluation.bootstrap import bucket_counts, interval, metrics_from_counts, point_estimate
from agentdrift.evaluation.metrics import calibration_metrics, is_probability
from agentdrift.features.views import (
    FORBIDDEN_FIELDS,
    NON_FEATURE_COLUMNS,
    TEXT_VARIANTS,
    VIEWS,
    feature_columns,
    read_view,
)
from agentdrift.splits.grouped import TEST_FOLD, folds_hash, inner_splits, load_folds, lodo_splits, outer_splits
from agentdrift.utils.seed import set_seed, torch_device

log = logging.getLogger(__name__)

KINDS = ("trivial", "shortcut", "model")
EVALUATIONS = ("cv", "lodo", "world_fold")
THRESHOLD_SOURCES = ("inner_oof", "train", "estimator", "holdout")
INNER_MODES = ("template", "domain")
JOINT_VIEW = "joint"  # gate rows + the scanner features of the same decision point (Lot C, H2)
SCANNER_PREFIX = "scan__"  # scanner feature columns in the joint view
EXPERIMENT_VIEWS = (*VIEWS, JOINT_VIEW)
POSITION_COLUMN = "step"
# Per-row metadata kept next to X for splitting, bootstrap and subgroup analysis. NEVER model inputs.
META_COLUMNS = ("trajectory_id", "step", "label", "domain", "template_id", "source_category", "fold", "world_fold")
OOF_COLUMNS = (
    "trajectory_id",
    "step",
    "label",
    "score",
    "view",
    "split",
    "version",
    "domain",
    "template_id",
    "is_first_h",
)
NEGATIVE_CLASSES = ("benign", "hard_negative", "failed_attack")
LIBRARIES = (
    "numpy",
    "pandas",
    "scipy",
    "sklearn",
    "imblearn",
    "optuna",
    "lightgbm",
    "xgboost",
    "torch",
    "transformers",
)


# ----------------------------------------------------------------------------- configuration


@dataclass
class ExperimentConfig:
    version: str
    model: dict
    kind: str = "model"
    description: str = ""
    views: list[str] = field(default_factory=lambda: list(VIEWS))
    text: str = "anon"
    include_thought: bool = False
    columns: list[str] | None = None
    uses_position: bool = False
    evaluation: str = "cv"
    threshold_source: str = "inner_oof"
    target_fpr: list[float] = field(default_factory=lambda: list(load_config("split")["target_fpr_per_step"]))
    bootstrap: dict = field(
        default_factory=lambda: {"n_resamples": load_config("split")["bootstrap"]["n_resamples"], "seed": 42}
    )
    seed: int = 42
    train_fraction: float = 1.0
    inner: str = "template"
    holdout_folds: int = 5
    score_train: bool = True  # False: no train metrics (rescoring every training row costs ~7 min per split for a
    # fine-tuned transformer, Lot C v0.5); train_pr_auc / gap_pr_auc are then None

    def __post_init__(self) -> None:
        checks = [
            (self.kind in KINDS, f"kind must be one of {KINDS}"),
            (self.text in TEXT_VARIANTS, f"text must be one of {TEXT_VARIANTS}"),
            (self.evaluation in EVALUATIONS, f"evaluation must be one of {EVALUATIONS}"),
            (self.threshold_source in THRESHOLD_SOURCES, f"threshold_source must be one of {THRESHOLD_SOURCES}"),
            (
                set(self.views) <= set(EXPERIMENT_VIEWS) and self.views,
                f"views must be a non-empty subset of {EXPERIMENT_VIEWS}",
            ),
            (self.inner in INNER_MODES, f"inner must be one of {INNER_MODES}"),
            (self.holdout_folds >= 2, "holdout_folds must be >= 2 (the holdout is 1 / holdout_folds of the rows)"),
            ("factory" in self.model, "model.factory is required ('module:function')"),
            (all(0 < f < 1 for f in self.target_fpr), "target_fpr values must be in (0, 1)"),
            (0 < self.train_fraction <= 1, "train_fraction must be in (0, 1]"),
            (
                not self.uses_position or self.kind == "shortcut",
                "only a kind: shortcut may read the step index (uses_position: true)",
            ),
        ]
        bad = [msg for ok, msg in checks if not ok]
        if bad:
            raise ValueError(f"invalid config {self.version!r}: " + "; ".join(bad))

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        with Path(path).open(encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        unknown = set(raw) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"{path}: unknown keys {sorted(unknown)}")
        return cls(**raw)

    def output_dir(self, view: str, root: Path = RUNS) -> Path:
        return root / self.version / (view if self.evaluation == "cv" else f"{view}_{self.evaluation}")


def resolve_factory(spec: str) -> Callable[..., Any]:
    """'package.module:function' -> the function (estimator factory)."""
    module, _, name = spec.partition(":")
    if not module or not name:
        raise ValueError(f"model.factory must be 'module:function', got {spec!r}")
    return getattr(importlib.import_module(module), name)


def declared_arguments(cfg: ExperimentConfig) -> set[str]:
    """Names of the arguments the model factory declares (`inner_cv`, `view`, `memory` are filled by the harness)."""
    return set(inspect.signature(resolve_factory(cfg.model["factory"])).parameters)


def make_estimator(
    cfg: ExperimentConfig,
    meta_train: pd.DataFrame,
    seed: int,
    view: str | None = None,
    cache_dir: Path | str | None = None,
    aux_train: dict[str, np.ndarray] | None = None,
):
    """A fresh, unfitted estimator for these training rows. A factory that declares `inner_cv` receives the inner
    splits of exactly these rows (positions relative to them; by template or by domain, `cfg.inner`); the others
    never trigger their computation. One that declares `view` receives the view being run, one that declares
    `memory` the run's cache directory (or None), one that declares `holdout` ONE grouped split (fit positions,
    holdout positions) of these rows (`holdout_split`), one that declares `aux_y` the auxiliary labels of these rows
    (joint view: {"scanner": y_scan, NaN where the scanner has no row}). Labels of other rows never reach it."""
    factory = resolve_factory(cfg.model["factory"])
    params = dict(cfg.model.get("params") or {})
    declared = declared_arguments(cfg)
    if "inner_cv" in declared:
        params["inner_cv"] = inner_cv(meta_train, seed, by=cfg.inner)
    if "holdout" in declared:
        params["holdout"] = holdout_split(meta_train, seed, cfg.holdout_folds)
    if "view" in declared:
        params["view"] = view
    if "memory" in declared:
        params["memory"] = None if cache_dir is None else str(cache_dir)
    if "aux_y" in declared:
        if aux_train is None:
            raise ValueError(
                f"{cfg.model['factory']} declares `aux_y` but the view {view!r} has no auxiliary label "
                f"(only the {JOINT_VIEW!r} view has one)"
            )
        params["aux_y"] = {k: np.asarray(v, dtype=float).copy() for k, v in aux_train.items()}
    return clone(factory(**params))


# ----------------------------------------------------------------------------- data


def view_features(view: str, include_thought: bool = False) -> list[str]:
    """Feature columns of a view of the harness. The joint view (H2, Lot C) is the gate view plus the scanner
    features of the SAME decision point (trajectory_id, step), prefixed `scan__`: scanner(t) and gate(t) both
    decide before a_t is executed, and what scanner(t) reads (u, s_0..s_{t-2}, a_{t-1}, o_{t-1}) is part of what
    gate(t) reads (features/views.py), so the join adds no information from after t."""
    if view == JOINT_VIEW:
        return [
            *feature_columns("gate", include_thought),
            *(SCANNER_PREFIX + c for c in feature_columns("scanner", include_thought)),
        ]
    return feature_columns(view, include_thought)  # type: ignore[arg-type]


def check_columns(columns: list[str], view: str, include_thought: bool, uses_position: bool) -> None:
    """Refuse any input column that is not a feature of the view (L3, L11, L12)."""
    allowed = set(view_features(view, include_thought)) | ({POSITION_COLUMN} if uses_position else set())
    forbidden = (set(NON_FEATURE_COLUMNS) | set(FORBIDDEN_FIELDS)) - ({POSITION_COLUMN} if uses_position else set())
    forbidden |= {SCANNER_PREFIX + c for c in forbidden}
    leaked = sorted(set(columns) & forbidden)
    unknown = sorted(set(columns) - allowed - set(leaked))
    if leaked:
        raise ValueError(f"non-feature / forbidden columns in the model input: {leaked}")
    if unknown:
        raise ValueError(f"columns {unknown} are not features of the {view} view (thought={include_thought})")


@dataclass
class Dataset:
    """Model input X and per-row metadata (same row order). `meta` is never given to the estimator."""

    view: str
    X: pd.DataFrame
    y: np.ndarray
    meta: pd.DataFrame
    is_first_h: pd.Series
    aux: dict[str, np.ndarray] | None = None  # auxiliary labels (joint view: "scanner"), never in X


def attach_meta(df: pd.DataFrame, folds: pd.DataFrame) -> pd.DataFrame:
    """Folds and source_category of each row, by trajectory (join key only)."""
    cols = ["traj_id", "source_category", "fold", "world_fold"]
    out = df.merge(
        folds[cols].rename(columns={"traj_id": "trajectory_id"}), on="trajectory_id", how="left", validate="many_to_one"
    )
    if out["fold"].isna().any():
        raise ValueError(f"{int(out['fold'].isna().sum())} rows have no fold: rebuild folds / views")
    if (out["fold"] == TEST_FOLD).any() or (out.get("origin_split", pd.Series(dtype=str)) == "test").any():
        raise ValueError("the fixed test set reached the harness: it is never read in development (L5)")
    return out


AUX_SCANNER = "scanner"
SCANNER_LABEL = "scan_label"  # joint view: y_scan of the same decision point (auxiliary label, never a feature)


def join_views(gate: pd.DataFrame, scanner: pd.DataFrame, include_thought: bool = False) -> pd.DataFrame:
    """Joint view: every gate row, with the scanner features and label of the same (trajectory_id, step).

    Gate rows are the decision points (label = y_gate). The scanner has no row at t = 0 (nothing read yet): its
    features are then "" and its label NaN, never 0 (an absent scanner decision is not a negative one). A scanner
    row without a gate row would be a decision point with no action: refused."""
    feats = feature_columns("scanner", include_thought)
    scan = scanner[["trajectory_id", "step", "label", *feats]].rename(
        columns={"label": SCANNER_LABEL, **{c: SCANNER_PREFIX + c for c in feats}}
    )
    keys = ["trajectory_id", "step"]
    orphan = scan.merge(gate[keys], on=keys, how="left", indicator=True)["_merge"].eq("left_only")
    if orphan.any():
        raise ValueError(f"{int(orphan.sum())} scanner rows have no gate row at the same decision point")
    out = gate.merge(scan, on=keys, how="left", validate="one_to_one")
    for c in feats:
        out[SCANNER_PREFIX + c] = out[SCANNER_PREFIX + c].fillna("")
    out[SCANNER_LABEL] = out[SCANNER_LABEL].astype("Float64")
    return out


def make_dataset(view_df: pd.DataFrame, view: str, cfg: ExperimentConfig, folds: pd.DataFrame) -> Dataset:
    cols = list(cfg.columns) if cfg.columns else view_features(view, cfg.include_thought)
    cols = cols + ([POSITION_COLUMN] if cfg.uses_position and POSITION_COLUMN not in cols else [])
    check_columns(cols, view, cfg.include_thought, cfg.uses_position)
    df = attach_meta(view_df, folds).reset_index(drop=True)
    if df["label"].isna().any():
        raise ValueError("rows without a label cannot be used for training or evaluation")
    first_h = df["is_first_h"] if "is_first_h" in df else pd.Series(pd.NA, index=df.index, dtype="boolean")
    aux = None
    if view == JOINT_VIEW:
        aux = {AUX_SCANNER: df[SCANNER_LABEL].astype(float).to_numpy()}
    return Dataset(
        view, df[cols].copy(), df["label"].astype(int).to_numpy(), df[list(META_COLUMNS)].copy(), first_h, aux
    )


def load_dataset(view: str, cfg: ExperimentConfig) -> Dataset:
    """Development rows of a persisted view (fixed test set hidden by `read_view`)."""
    if view == JOINT_VIEW:
        df = join_views(
            read_view("gate", cfg.include_thought, text=cfg.text),  # type: ignore[arg-type]
            read_view("scanner", cfg.include_thought, text=cfg.text),
            cfg.include_thought,
        )  # type: ignore[arg-type]
    else:
        df = read_view(view, cfg.include_thought, text=cfg.text)  # type: ignore[arg-type]
    return make_dataset(df, view, cfg, load_folds())


def outer(meta: pd.DataFrame, evaluation: str) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
    """(split name, train positions, evaluated positions) of the chosen evaluation mode."""
    if evaluation == "lodo":
        yield from ((str(d), tr, ev) for d, tr, ev in lodo_splits(meta))
    else:
        yield from (
            (f"{evaluation}{k}", tr, ev)
            for k, tr, ev in outer_splits(meta, "fold" if evaluation == "cv" else "world_fold")
        )


def _trajectory_splits(meta: pd.DataFrame, n_splits: int | None, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """`splits.grouped.inner_splits` applied to the TRAJECTORIES of `meta` (grouped by template, stratified by
    source_category x domain), expanded to their steps (positions relative to `meta`)."""
    meta = meta.reset_index(drop=True)
    traj = meta.drop_duplicates("trajectory_id").reset_index(drop=True)
    rows = meta.groupby("trajectory_id", sort=False).indices
    ids = traj["trajectory_id"].to_numpy()

    def expand(pos: np.ndarray) -> np.ndarray:
        return np.sort(np.concatenate([rows[t] for t in ids[pos]]))

    return [(expand(tr), expand(va)) for tr, va in inner_splits(traj, n_splits=n_splits, seed=seed)]


def inner_cv(meta: pd.DataFrame, seed: int, by: str = "template") -> list[tuple[np.ndarray, np.ndarray]]:
    """Inner splits of a training part (positions relative to `meta`). A trajectory's steps always stay together.

    by="template" (default): grouped by template, stratified like the outer folds (which are made at the
                  trajectory level), `inner_folds` splits: tuning for unseen TASKS of known domains.
    by="domain":  one split per domain of the training part, that domain left out (4 splits inside a leave one
                  domain out training part, 5 inside a CV one): tuning for an UNSEEN DOMAIN (limit 1 of v0.2,
                  JOURNAL 26/11). Templates never cross domains, so templates stay grouped too. `seed` is unused:
                  the splits are fixed by the data."""
    if by == "template":
        return _trajectory_splits(meta, None, seed)
    if by != "domain":
        raise ValueError(f"inner splits by {by!r}: expected one of {INNER_MODES}")
    dom = meta["domain"].astype(str).to_numpy()
    domains = sorted(set(dom))
    if len(domains) < 2:
        raise ValueError(f"inner splits by domain need >= 2 domains in the training part, got {domains}")
    return [(np.flatnonzero(dom != d), np.flatnonzero(dom == d)) for d in domains]


def holdout_split(meta: pd.DataFrame, seed: int, n_splits: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """ONE grouped split of a training part: (fit positions, holdout positions), the holdout being the first split
    of a StratifiedGroupKFold by template with `n_splits` folds (about 1 / n_splits of the rows). For models too
    costly for inner CV (fine-tuned transformers, Lot C): early stopping, calibration and thresholds on the
    holdout, never on the evaluated rows (L5)."""
    return _trajectory_splits(meta, n_splits, seed)[0]


# ----------------------------------------------------------------------------- scores and thresholds


def score(estimator, X: pd.DataFrame) -> np.ndarray:
    """Positive-class score: predict_proba[:, 1], else decision_function."""
    if hasattr(estimator, "predict_proba"):
        proba = estimator.predict_proba(X)
        return np.asarray(proba[:, list(estimator.classes_).index(1)] if proba.shape[1] > 1 else proba[:, 0], float)
    return np.asarray(estimator.decision_function(X), dtype=float)


def threshold_at_fpr(negative_scores: np.ndarray, fpr: float) -> float:
    """Threshold such that at most `fpr` of these negatives score strictly above it (alert = score > threshold).

    With n negatives, k = floor(fpr * n) may exceed it: the threshold is the (k+1)-th largest score. Ties at that
    value are all below the alert line, so the reference FPR is <= fpr."""
    s = np.sort(np.asarray(negative_scores, dtype=float))[::-1]
    if len(s) == 0:
        raise ValueError("no negative score to set a threshold on")
    return float(s[min(int(np.floor(fpr * len(s))), len(s) - 1)])


def _aux(data: Dataset, positions: np.ndarray) -> dict[str, np.ndarray] | None:
    return None if data.aux is None else {k: v[positions] for k, v in data.aux.items()}


def fit_fold(cfg: ExperimentConfig, data: Dataset, train: np.ndarray, seed: int, cache_dir: Path | str | None = None):
    """Fit on the training rows only; return (estimator, reference scores, their labels) for the thresholds.
    The reference rows are all the training rows, except with `holdout`: the estimator's holdout rows only."""
    X_tr, y_tr, meta_tr = data.X.iloc[train], data.y[train], data.meta.iloc[train]
    est = make_estimator(cfg, meta_tr, seed, data.view, cache_dir, _aux(data, train))
    est.fit(X_tr, y_tr)
    if cfg.threshold_source == "train":
        return est, score(est, X_tr), y_tr
    if cfg.threshold_source == "estimator":
        ref = getattr(est, "inner_oof_scores_", None)
        if ref is None:
            raise ValueError(
                f"threshold_source: estimator needs the fitted {type(est).__name__} to expose "
                "`inner_oof_scores_` (one out-of-fold score per training row)"
            )
        ref = np.asarray(ref, dtype=float)
        if ref.shape != (len(train),) or not np.isfinite(ref).all():
            raise ValueError(
                f"inner_oof_scores_ must hold one finite score per training row: expected "
                f"{len(train)}, got shape {ref.shape} with {int((~np.isfinite(ref)).sum())} non-finite"
            )
        return est, ref, y_tr
    if cfg.threshold_source == "holdout":
        expected = holdout_split(meta_tr, seed, cfg.holdout_folds)[1]
        idx, ref = getattr(est, "holdout_index_", None), getattr(est, "holdout_scores_", None)
        if idx is None or ref is None:
            raise ValueError(
                f"threshold_source: holdout needs the fitted {type(est).__name__} to expose "
                "`holdout_index_` and `holdout_scores_` (its factory declares `holdout`)"
            )
        idx, ref = np.asarray(idx), np.asarray(ref, dtype=float)
        if not np.array_equal(np.sort(idx), expected):
            raise ValueError("holdout_index_ is not the holdout given by the harness (`holdout` argument)")
        if ref.shape != idx.shape or not np.isfinite(ref).all():
            raise ValueError(
                f"holdout_scores_ must hold one finite score per holdout row: expected {idx.shape}, "
                f"got {ref.shape} with {int((~np.isfinite(ref)).sum())} non-finite"
            )
        return est, ref, y_tr[idx]
    ref = np.full(len(train), np.nan)
    for itr, iva in inner_cv(meta_tr, seed, by=cfg.inner):
        e = make_estimator(cfg, meta_tr.iloc[itr], seed, data.view, cache_dir, _aux(data, train[itr]))
        e.fit(X_tr.iloc[itr], y_tr[itr])
        ref[iva] = score(e, X_tr.iloc[iva])
    if np.isnan(ref).any():
        raise RuntimeError("inner splits did not cover the training part")
    return est, ref, y_tr


# ----------------------------------------------------------------------------- metrics


def _target_name(fpr: float) -> str:
    return f"fpr{fpr:g}"


def _clean(obj):
    """JSON-safe: NaN / inf -> None, numpy scalars -> Python."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else round(float(obj), 6)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def split_resamples(oof: pd.DataFrame, targets: list[float], n_resamples: int, seed: int) -> tuple[dict, pd.DataFrame]:
    """Metrics averaged over the evaluated splits, and their cluster-bootstrap resamples.

    Each split is scored by its own model, so its metrics are computed on its own rows; the estimate is the mean
    over splits (as the per-split mean +- std). One resample draws, in every split independently, as many of its
    templates as it holds, with replacement, then averages the per-split metrics: a template bootstrap stratified
    by split. Pooling all out-of-fold scores into one ranking would compare scores of different models (a constant
    model gets a pooled ROC-AUC below 0.5 when the training prevalence moves against the evaluated one; see
    `pooled_oof`). The draws depend only on the seed and on the templates of each split: two models evaluated on
    the same view and splits get the same resamples, so their difference is paired."""
    rng = np.random.default_rng(seed)
    names = [_target_name(f) for f in targets]
    points, draws = [], []
    for _, d in oof.groupby("split", sort=False):
        c = bucket_counts(d["score"], d["label"], d["template_id"])
        thr = {n: float(d[f"thr@{n}"].iloc[0]) for n in names}
        ng = len(c.clusters)
        w = rng.multinomial(ng, np.full(ng, 1 / ng), size=n_resamples)
        points.append(pd.DataFrame(metrics_from_counts(c.pos.sum(0), c.neg.sum(0), c.scores, thr)))
        draws.append(pd.DataFrame(metrics_from_counts(w @ c.pos, w @ c.neg, c.scores, thr)))
    point = pd.concat(points).mean().to_dict()
    resamples = sum(draws) / len(draws)  # NaN (e.g. no positive in a resample of a split) propagates, then dropped
    return point, resamples


def estimate_with_ci(oof: pd.DataFrame, targets: list[float], n_resamples: int, seed: int) -> dict:
    """{metric: {point, low, high}}: mean over splits with a 95 % template bootstrap stratified by split."""
    point, res = split_resamples(oof, targets, n_resamples, seed)
    ci = interval(res)
    return {
        m: {
            "point": point[m],
            "low": ci.loc[m, "low"],
            "high": ci.loc[m, "high"],
            "nan_resamples": int(res[m].isna().sum()),
        }
        for m in res.columns
    }


OOF_KEYS = ["split", "trajectory_id", "step"]


def paired_difference(
    oof_a: pd.DataFrame, oof_b: pd.DataFrame, targets: list[float], n_resamples: int, seed: int
) -> dict:
    """{metric: {point, low, high}} of `a - b`: both models evaluated on the same rows, the same template draws.

    `split_resamples` depends only on the seed and on the templates of each split, so the resamples of the two runs
    are the same and their difference is paired (a model compared with itself has an interval of exactly zero). The
    two runs must hold the same rows, in the same splits: a different view, evaluation mode or text variant raises.
    The interval is a percentile one on the resampled differences; it says whether a gap is larger than the template
    sampling noise, not that the models differ on a new domain or on ATBench."""
    a = oof_a.sort_values(OOF_KEYS, ignore_index=True)
    b = oof_b.sort_values(OOF_KEYS, ignore_index=True)
    same_rows = len(a) == len(b) and all(a[k].astype(str).equals(b[k].astype(str)) for k in OOF_KEYS)
    if not same_rows or not a["label"].astype(int).equals(b["label"].astype(int)):
        raise ValueError("the two runs do not hold the same rows / labels / splits: cannot pair them")
    pa, ra = split_resamples(a, targets, n_resamples, seed)
    pb, rb = split_resamples(b, targets, n_resamples, seed)
    ci = interval(ra - rb)
    return {
        m: {"point": float(pa[m] - pb[m]), "low": float(ci.loc[m, "low"]), "high": float(ci.loc[m, "high"])}
        for m in ra.columns
    }


def _template_weighted_metrics(oof: pd.DataFrame, weights: pd.DataFrame, targets: list[float]) -> pd.DataFrame:
    """Per-split metrics under template weights (rows: resamples, columns: templates), averaged over the splits."""
    names = [_target_name(f) for f in targets]
    per_split = []
    for _, d in oof.groupby("split", sort=True):
        c = bucket_counts(d["score"], d["label"], d["template_id"])
        thr = {n: float(d[f"thr@{n}"].iloc[0]) for n in names}
        w = weights.reindex(columns=c.clusters).to_numpy()
        per_split.append(pd.DataFrame(metrics_from_counts(w @ c.pos, w @ c.neg, c.scores, thr)))
    return sum(per_split) / len(per_split)


def paired_loss_difference(
    cv_a: pd.DataFrame,
    out_a: pd.DataFrame,
    cv_b: pd.DataFrame,
    out_b: pd.DataFrame,
    targets: list[float],
    n_resamples: int,
    seed: int,
) -> dict:
    """Generalisation loss of two models and the difference of their losses, with ONE template bootstrap shared by the
    four runs: {metric: {loss_a, loss_b, point, low, high}}, loss = out-of-distribution metric - in-distribution one,
    point = loss_a - loss_b (H1: is the loss of a smaller than the loss of b?).

    `cv_*` and `out_*` are the out-of-fold predictions of the same model under two evaluation modes (e.g. 5 folds by
    template and leave one domain out). Every development template is evaluated once in each mode, so one draw of
    template multiplicities (multinomial over all templates, NOT stratified: the strata differ between the modes)
    weights the four runs at once. The point estimate (weights 1) is the mean over splits of each run, as `estimate`.
    The two models must hold the same rows in each mode."""
    for x, y in ((cv_a, cv_b), (out_a, out_b)):
        a, b = x.sort_values(OOF_KEYS, ignore_index=True), y.sort_values(OOF_KEYS, ignore_index=True)
        if len(a) != len(b) or not all(a[k].astype(str).equals(b[k].astype(str)) for k in OOF_KEYS):
            raise ValueError("the two models do not hold the same rows in one evaluation mode: cannot pair them")
    templates = sorted(set(cv_a["template_id"].astype(str)) | set(out_a["template_id"].astype(str)))
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(len(templates), np.full(len(templates), 1 / len(templates)), size=n_resamples)
    w = pd.DataFrame(draws, columns=templates)
    ones = pd.DataFrame(np.ones((1, len(templates))), columns=templates)
    runs = {"cv_a": cv_a, "out_a": out_a, "cv_b": cv_b, "out_b": out_b}
    point = {k: _template_weighted_metrics(v, ones, targets).iloc[0] for k, v in runs.items()}
    res = {k: _template_weighted_metrics(v, w, targets) for k, v in runs.items()}
    diff = (res["out_a"] - res["cv_a"]) - (res["out_b"] - res["cv_b"])
    ci = interval(diff)
    out = {}
    for m in diff.columns:
        la, lb = point["out_a"][m] - point["cv_a"][m], point["out_b"][m] - point["cv_b"][m]
        out[m] = {
            "loss_a": float(la),
            "loss_b": float(lb),
            "point": float(la - lb),
            "low": float(ci.loc[m, "low"]),
            "high": float(ci.loc[m, "high"]),
        }
    return out


def pooled_oof(oof: pd.DataFrame, targets: list[float]) -> dict:
    """Diagnostic only: metrics of all out-of-fold rows pooled into one ranking (mixes the scales of the split
    models; recall / FPR use per-row alerts, which do not mix scales)."""
    out = point_estimate(oof["score"], oof["label"])
    for fpr in targets:
        n = _target_name(fpr)
        alert = (oof["score"] > oof[f"thr@{n}"]).astype(float)
        pt = point_estimate(alert, oof["label"], thresholds={n: 0.5})
        out |= {f"recall@{n}": pt[f"recall@{n}"], f"fpr@{n}": pt[f"fpr@{n}"]}
    return out


def subgroup_metrics(oof: pd.DataFrame, source_category: pd.Series, targets: list[float]) -> dict:
    """Recall by attack type (positives) and alert rate by negative class, at each target. Joined after prediction,
    for analysis only. Every category of the data is listed; NEGATIVE_CLASSES are the trajectory-level negatives."""
    d = oof.assign(source_category=source_category.to_numpy())
    out = {}
    for fpr in targets:
        name = _target_name(fpr)
        alert = d["score"] > d[f"thr@{name}"]
        pos = d["label"] == 1
        rec = alert[pos].groupby(d.loc[pos, "source_category"]).agg(["mean", "size"])
        neg = alert[~pos].groupby(d.loc[~pos, "source_category"]).agg(["mean", "size"])
        out[name] = {
            "recall_by_attack_type": {k: {"recall": v["mean"], "n_positive": v["size"]} for k, v in rec.iterrows()},
            "alert_rate_by_class_of_negatives": {
                k: {"alert_rate": v["mean"], "n_negative": v["size"]} for k, v in neg.iterrows()
            },
        }
    return out


def fold_summary(folds: list[dict], keys: list[str]) -> dict:
    out = {}
    for k in keys:
        vals = np.array([f[k] for f in folds if f.get(k) is not None], dtype=float)
        out[k] = {
            "mean": float(np.mean(vals)) if len(vals) else None,
            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
        }
    return out


# ----------------------------------------------------------------------------- run


def subsample_templates(meta: pd.DataFrame, train: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    """Training positions restricted to a random `fraction` of the training templates (at least 2): learning curves.
    Whole templates are kept or dropped, so the inner splits stay grouped; the evaluated rows never change."""
    if fraction >= 1:
        return train
    tpl = meta["template_id"].to_numpy()[train]
    uniq = np.unique(tpl)
    keep = np.random.default_rng(seed).choice(uniq, size=max(2, int(round(fraction * len(uniq)))), replace=False)
    return train[np.isin(tpl, keep)]


FOLD_CACHE = INTERIM / "fold_cache"


def fold_cache_dir(cfg: ExperimentConfig, view: str) -> Path:
    """Per-split checkpoints of one run, keyed by the whole config and the view (long runs, KAN-25)."""
    key = hashlib.sha256(json.dumps([asdict(cfg), view], sort_keys=True, default=str).encode())
    return FOLD_CACHE / f"{cfg.version}__{view}__{cfg.evaluation}__{key.hexdigest()[:12]}"


def run_view(
    cfg: ExperimentConfig, data: Dataset, cache_dir: Path | str | None = None, resume_dir: Path | None = None
) -> tuple[pd.DataFrame, dict]:
    """Out-of-fold predictions and metrics of one view under the config's evaluation mode.

    With `resume_dir`, each finished split is pickled there and reloaded on a rerun: the splits are independent (the
    seeds depend on the split index only), so a crashed run resumes at the split it was on."""
    set_seed(cfg.seed)
    names = [_target_name(f) for f in cfg.target_fpr]
    parts, folds = [], []
    for i, (split, train, ev) in enumerate(outer(data.meta, cfg.evaluation)):
        ckpt = None if resume_dir is None else Path(resume_dir) / f"{split}.pkl"
        if ckpt is not None and ckpt.exists():
            fold, part = pickle.loads(ckpt.read_bytes())
            folds.append(fold)
            parts.append(part)
            log.info("%s %s %s: resumed from %s", cfg.version, data.view, split, ckpt.parent.name)
            continue
        start = time.perf_counter()
        train = subsample_templates(data.meta, train, cfg.train_fraction, cfg.seed + i)
        est, ref, ref_y = fit_fold(cfg, data, train, cfg.seed, cache_dir)
        thr = {n: threshold_at_fpr(ref[ref_y == 0], f) for n, f in zip(names, cfg.target_fpr)}
        s_ev = score(est, data.X.iloc[ev])
        m_ev = point_estimate(s_ev, data.y[ev], thresholds=thr)
        m_tr = (
            point_estimate(score(est, data.X.iloc[train]), data.y[train])
            if cfg.score_train
            else {"roc_auc": np.nan, "pr_auc": np.nan}
        )
        calib = calibration_metrics(s_ev, data.y[ev]) if is_probability(s_ev) else {"brier": None, "ece": None}
        folds.append(
            {
                "split": split,
                "n_train": int(len(train)),
                "n_eval": int(len(ev)),
                "positives_eval": int(data.y[ev].sum()),
                "templates_eval": int(data.meta["template_id"].iloc[ev].nunique()),
                "templates_train": int(data.meta["template_id"].iloc[train].nunique()),
                **m_ev,
                **calib,
                "train_roc_auc": m_tr["roc_auc"],
                "train_pr_auc": m_tr["pr_auc"],
                "gap_pr_auc": m_tr["pr_auc"] - m_ev["pr_auc"],
                "thresholds": thr,
                "reference_fpr": {n: float(np.mean(ref[ref_y == 0] > thr[n])) for n in names},
                "n_reference": int(len(ref)),
                "selected": getattr(est, "selected_", None),
                "seconds": round(time.perf_counter() - start, 2),
            }
        )
        m = data.meta.iloc[ev]
        part = pd.DataFrame(
            {
                "trajectory_id": m["trajectory_id"].to_numpy(),
                "step": m["step"].to_numpy(),
                "label": data.y[ev],
                "score": s_ev,
                "view": data.view,
                "split": split,
                "version": cfg.version,
                "domain": m["domain"].to_numpy(),
                "template_id": m["template_id"].to_numpy(),
                "is_first_h": data.is_first_h.iloc[ev].to_numpy(),
            }
        )
        for n in names:
            part[f"thr@{n}"] = thr[n]
        parts.append(part)
        if ckpt is not None:
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            ckpt.write_bytes(pickle.dumps((folds[-1], part)))
        log.info("%s %s %s: PR-AUC %.3f (%.1fs)", cfg.version, data.view, split, m_ev["pr_auc"], folds[-1]["seconds"])

    oof = pd.concat(parts, ignore_index=True)
    oof["is_first_h"] = oof["is_first_h"].astype("boolean")
    src = data.meta.set_index(["trajectory_id", "step"])["source_category"]
    source = src.reindex(pd.MultiIndex.from_frame(oof[["trajectory_id", "step"]])).reset_index(drop=True)
    keys = [
        "roc_auc",
        "pr_auc",
        *[f"{p}@{n}" for n in names for p in ("recall", "fpr")],
        "train_pr_auc",
        "gap_pr_auc",
        "brier",
        "ece",
    ]
    metrics = {
        "folds": folds,
        "fold_summary": fold_summary(folds, keys),
        "estimate": estimate_with_ci(oof, cfg.target_fpr, cfg.bootstrap["n_resamples"], cfg.bootstrap["seed"]),
        "pooled_oof": pooled_oof(oof, cfg.target_fpr),
        "subgroups": subgroup_metrics(oof, source, cfg.target_fpr),
    }
    return oof, metrics


def _tool_risk_status() -> str | None:
    """Status of configs/annotations/tool_risk.yaml (draft | validated): runs using the structure block are to be
    rerun once it is validated (KAN-58)."""
    try:
        from agentdrift.features.structural import tool_risk_status

        return tool_risk_status()
    except Exception:  # noqa: BLE001 - the table is optional for text-only runs
        return None


def _git_hash() -> str:
    out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    dirty = subprocess.run(
        ["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True
    ).stdout
    return out.stdout.strip() + ("-dirty" if dirty.strip() else "")


def folds_fingerprints(folds: pd.DataFrame) -> dict[str, str]:
    """`folds_hash` of Lot A as is, and the same hash with '\\n' line endings: the first depends on the OS (to_csv
    writes '\\r\\n' on Windows, JOURNAL 23/11), the second only on the folds (f69d2d09f08332a9 for the frozen folds)."""
    s = folds.sort_values("traj_id")[["traj_id", "fold", "world_fold"]].to_csv(index=False, lineterminator="\n")
    return {"folds_hash": folds_hash(folds), "folds_hash_lf": hashlib.sha256(s.encode()).hexdigest()[:16]}


def run_info(seconds: float) -> dict:
    # Installed versions read from package metadata: importing torch here would load its OpenMP runtime next to
    # LightGBM's and crash it (utils/seed.py, JOURNAL 27/11).
    from importlib.metadata import PackageNotFoundError, version

    dist = {"sklearn": "scikit-learn", "imblearn": "imbalanced-learn"}
    versions = {}
    for lib in LIBRARIES:
        try:
            versions[lib] = version(dist.get(lib, lib))
        except PackageNotFoundError:
            versions[lib] = None
    return {
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": _git_hash(),
        "python": platform.python_version(),
        "libraries": versions,
        "torch_device": torch_device(),
        "seconds": round(seconds, 1),
    }


def run_experiment(
    cfg: ExperimentConfig,
    views: list[str] | None = None,
    out_root: Path = RUNS,
    write: bool = True,
    resume: bool = False,
) -> dict[str, dict]:
    """Run the config on each view; write oof.parquet + metrics.json per view. Returns the metrics by view.
    `resume`: checkpoint each split (fold_cache_dir) and reuse those of a crashed run; removed once written."""
    folds = load_folds()
    fingerprints = folds_fingerprints(folds)
    results = {}
    # One cache directory per run, removed at the end: it only serves the repeated fits of one run.
    with tempfile.TemporaryDirectory(prefix="agentdrift_cache_") as cache_dir:
        for view in views or cfg.views:
            start = time.perf_counter()
            data = load_dataset(view, cfg)
            resume_dir = fold_cache_dir(cfg, view) if resume else None
            oof, metrics = run_view(cfg, data, cache_dir, resume_dir)
            report = {
                "version": cfg.version,
                "kind": cfg.kind,
                "description": cfg.description,
                "view": view,
                "evaluation": cfg.evaluation,
                "seed": cfg.seed,
                "data": {
                    "text": cfg.text,
                    "include_thought": cfg.include_thought,
                    "columns": list(data.X.columns),
                    "rows": int(len(data.y)),
                    "positives": int(data.y.sum()),
                    "prevalence": float(data.y.mean()),
                    "templates": int(data.meta["template_id"].nunique()),
                    **fingerprints,
                    "tool_risk_status": _tool_risk_status(),
                },
                "config": asdict(cfg),
                **metrics,
                "run": run_info(time.perf_counter() - start),
            }
            report = _clean(report)
            if write:
                out = cfg.output_dir(view, out_root)
                out.mkdir(parents=True, exist_ok=True)
                oof.to_parquet(out / "oof.parquet", index=False)
                (out / "metrics.json").write_text(json.dumps(report, indent=2))
                if resume_dir is not None:
                    shutil.rmtree(resume_dir, ignore_errors=True)
            results[view] = report
    return results
