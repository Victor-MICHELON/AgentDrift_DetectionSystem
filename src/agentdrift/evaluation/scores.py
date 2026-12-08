"""Score table of Lot D (PLAN_DECISION step 0, KAN-28): the single input of every decision and evaluation
computation of the lot (calibration, thresholds, H5, H6, three-outcome policy).

    python -m agentdrift.pipelines.run_scores        (builds the tables if missing, checks them, reproduction report)

Why this table and not the harness's oof.parquet: Lot D must set thresholds, calibrators and sequential rules on
TRAINING scores only (L5), for many rules, without refitting the models each time. `models/ensemble.base_scores`
(Lot C, v0.4) already produces exactly that, so it is reused rather than duplicated in the harness:

    one row per (split, part, trajectory_id, step) gate decision point of one base version and evaluation mode
    part = "train"   training rows of the outer split; p_gate / p_scan are their INNER out-of-fold scores
                     (calibrated, `threshold_source: estimator`), with `inner_fold`: no model scored a row it saw
    part = "eval"    evaluated rows of the outer split; scores of the models refitted on all its training rows
    p_scan           NaN at t = 0 (the scanner has no decision before any tool output), never 0
    y_gate, y_scan   labels, read for evaluation and for fitting on TRAINING rows only

Cached in data/interim/ensemble/<base>__<evaluation>.parquet (not versioned), shared with `run_ensemble`.

`check_scores` refuses a table that breaks the protocol: a trajectory or template on both sides of a split (L1,
L5), a left-out domain seen in training (leave one domain out), a trajectory evaluated twice or never, a scanner
score at t = 0, scores outside [0, 1].

`reproduction` compares the evaluated scores with the versioned metrics.json of the base version (per split
PR-AUC, recall at the target FPR, thresholds), `ensemble_reproduction` the v0.4 first-alert table. Both must agree
within `TOLERANCE` before any Lot D number is computed (PLAN_DECISION step 0).
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from agentdrift.config import CONFIGS, INTERIM, RUNS
from agentdrift.evaluation.bootstrap import point_estimate

log = logging.getLogger(__name__)

CACHE = INTERIM / "ensemble"
BASES = ("v0_1_baseline", "v0_3a_direct")
EVALUATIONS = ("cv", "lodo")
PARTS = ("train", "eval")
KEYS = ["trajectory_id", "step"]
REQUIRED = (
    "trajectory_id",
    "step",
    "domain",
    "template_id",
    "source_category",
    "y_gate",
    "y_scan",
    "p_gate",
    "p_scan",
    "inner_fold",
    "split",
    "part",
)
TOLERANCE = 1e-3
ENSEMBLE_STATS = ("stopped", "fa_rate", "stopped_full", "stopped_partial", "stopped_delayed")


def cache_path(base: str, evaluation: str, root: Path = CACHE) -> Path:
    return root / f"{base}__{evaluation}.parquet"


def load_scores(base: str, evaluation: str, build: bool = True, root: Path = CACHE) -> pd.DataFrame:
    """Score table of one base version and evaluation mode: read from the cache, else built by
    `ensemble.base_scores` (refits both views per outer split: ~4 min for v0.1, ~40 min for v0.3a) and cached."""
    path = cache_path(base, evaluation, root)
    if path.exists():
        return pd.read_parquet(path)
    if not build:
        raise FileNotFoundError(f"{path} is missing: run `python -m agentdrift.pipelines.run_scores`")
    from agentdrift.models import ensemble  # heavy imports only when a table has to be built

    start = time.perf_counter()
    scores = ensemble.base_scores(ensemble.base_config(base), evaluation)
    path.parent.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(path, index=False)
    log.info("%s %s: score table built in %.0fs", base, evaluation, time.perf_counter() - start)
    return scores


# ----------------------------------------------------------------------------- contract


def score_problems(f: pd.DataFrame) -> list[str]:
    """Every way the table breaks the protocol (empty list: valid)."""
    missing = sorted(set(REQUIRED) - set(f.columns))
    if missing:
        return [f"missing columns {missing}"]
    out = []
    bad_part = sorted(set(f["part"].astype(str)) - set(PARTS))
    if bad_part:
        out.append(f"unknown parts {bad_part}")
    dup = f.duplicated(["split", "part", *KEYS])
    if dup.any():
        out.append(f"{int(dup.sum())} duplicated (split, part, trajectory_id, step) rows")
    pg, ps = f["p_gate"].to_numpy(float), f["p_scan"].astype(float).to_numpy()
    if not (np.isfinite(pg).all() and ((pg >= 0) & (pg <= 1)).all()):
        out.append("p_gate must be a finite probability on every row")
    t0 = f["step"].to_numpy() == 0
    if np.isfinite(ps[t0]).any():
        out.append("p_scan must be NaN at t = 0 (no scanner decision before any tool output)")
    if not (np.isfinite(ps[~t0]).all() and ((ps[~t0] >= 0) & (ps[~t0] <= 1)).all()):
        out.append("p_scan must be a finite probability at every t >= 1")
    if f.loc[t0, "y_scan"].notna().any() or f.loc[~t0, "y_scan"].isna().any():
        out.append("y_scan must be NaN exactly at t = 0")
    train = f["part"] == "train"
    if f.loc[train, "inner_fold"].isna().any():
        out.append("every training row needs its inner fold (its score must be out of fold)")
    if f.loc[~train, "inner_fold"].notna().any():
        out.append("evaluated rows must not carry an inner fold")
    for split, d in f.groupby("split", sort=False):
        tr, ev = d[d["part"] == "train"], d[d["part"] == "eval"]
        if tr.empty or ev.empty:
            out.append(f"{split}: needs both training and evaluated rows")
            continue
        if set(tr["trajectory_id"]) & set(ev["trajectory_id"]):
            out.append(f"{split}: a trajectory is both trained on and evaluated (L5)")
        if set(tr["template_id"]) & set(ev["template_id"]):
            out.append(f"{split}: a template is on both sides of the split (L1)")
        if str(split) in set(f["domain"].astype(str)):  # leave one domain out: the split is named after it
            if set(ev["domain"].astype(str)) != {str(split)} or str(split) in set(tr["domain"].astype(str)):
                out.append(f"{split}: the left-out domain must be evaluated only and never trained on")
    ev_traj = f.loc[f["part"] == "eval"].groupby("trajectory_id")["split"].nunique()
    if (ev_traj > 1).any():
        out.append(f"{int((ev_traj > 1).sum())} trajectories evaluated in more than one split")
    never = set(f["trajectory_id"]) - set(ev_traj.index)
    if never:
        out.append(f"{len(never)} trajectories are never evaluated")
    return out


def check_scores(f: pd.DataFrame) -> pd.DataFrame:
    """Raise ValueError listing every protocol problem of the table; return it unchanged when valid."""
    problems = score_problems(f)
    if problems:
        raise ValueError("invalid score table: " + "; ".join(problems))
    return f


# ----------------------------------------------------------------------------- reproduction


VIEW_COLUMNS = {"gate": ("p_gate", "y_gate"), "scanner": ("p_scan", "y_scan")}


def _view_rows(d: pd.DataFrame, view: str) -> tuple[np.ndarray, np.ndarray]:
    p, y = VIEW_COLUMNS[view]
    d = d[d[y].notna()]
    return d[p].to_numpy(float), d[y].astype(float).to_numpy().astype(int)


def _threshold(negative_scores: np.ndarray, fpr: float) -> float:
    from agentdrift.models.experiment import threshold_at_fpr  # same rule as the harness

    return threshold_at_fpr(negative_scores, fpr)


def reproduction(scores: pd.DataFrame, base: str, evaluation: str, runs: Path = RUNS) -> dict:
    """Per view and split: PR-AUC, ROC-AUC, recall / FPR at each target and the thresholds recomputed from the
    table, against the base version's versioned metrics.json. Thresholds use the training part's inner out-of-fold
    scores, as the harness did (`threshold_source: estimator`)."""
    from agentdrift.models.experiment import ExperimentConfig

    cfg = replace(ExperimentConfig.from_yaml(CONFIGS / "models" / f"{base}.yaml"), evaluation=evaluation)
    out = {}
    for view in VIEW_COLUMNS:
        path = cfg.output_dir(view, runs) / "metrics.json"
        if not path.exists():
            out[view] = {"status": "missing", "path": str(path)}
            continue
        ref = {f["split"]: f for f in json.loads(path.read_text())["folds"]}
        rows, worst = [], 0.0
        for split, d in scores.groupby("split", sort=False):
            r = ref.get(str(split))
            if r is None:
                rows.append({"split": str(split), "status": "split missing from metrics.json"})
                worst = np.inf
                continue
            s_tr, y_tr = _view_rows(d[d["part"] == "train"], view)
            thr = {n: _threshold(s_tr[y_tr == 0], float(n.removeprefix("fpr"))) for n in r["thresholds"]}
            s_ev, y_ev = _view_rows(d[d["part"] == "eval"], view)
            m = point_estimate(s_ev, y_ev, thresholds=thr)
            gaps = {k: abs(m[k] - r[k]) for k in m if k in r and r[k] is not None}
            gaps |= {f"thr@{n}": abs(thr[n] - r["thresholds"][n]) for n in thr}
            rows.append(
                {
                    "split": str(split),
                    "pr_auc": m["pr_auc"],
                    "pr_auc_ref": r["pr_auc"],
                    "max_abs_diff": max(gaps.values()),
                }
            )
            worst = max(worst, max(gaps.values()))
        out[view] = {"status": "ok" if worst <= TOLERANCE else "mismatch", "max_abs_diff": worst, "splits": rows}
    return out


def ensemble_reproduction(scores: pd.DataFrame, base: str, evaluation: str, runs: Path = RUNS) -> dict:
    """v0.4 first-alert numbers recomputed from the table (all rules and budgets) against the versioned
    results/runs/v0_4_ensemble/<base>/<evaluation>/metrics.json (point estimates only: no bootstrap)."""
    from agentdrift.evaluation import early
    from agentdrift.models import ensemble as M

    path = runs / "v0_4_ensemble" / base / evaluation / "metrics.json"
    if not path.exists():
        return {"status": "missing", "path": str(path)}
    cfg = M.EnsembleConfig.from_yaml(CONFIGS / "models" / "v0_4_ensemble.yaml")
    ev_rows, _, outs = M.evaluate(scores, cfg)
    traj = early.trajectory_table(ev_rows)
    ref = {(r["budget"], r["rule"]): r for r in json.loads(path.read_text())["table"]}
    rows, worst = [], 0.0
    for (rule, budget), o in outs.groupby(["rule", "budget"], sort=False):
        s = early.summary(traj, o.drop(columns=["rule", "budget", "split"]))
        r = ref.get((budget, rule))
        if r is None:
            worst = np.inf
            rows.append({"rule": rule, "budget": budget, "status": "missing from metrics.json"})
            continue
        gap = max(abs(s[k] - r[k]) for k in ENSEMBLE_STATS)
        worst = max(worst, gap)
        rows.append(
            {
                "rule": rule,
                "budget": budget,
                "stopped": s["stopped"],
                "stopped_ref": r["stopped"],
                "fa_rate": s["fa_rate"],
                "fa_rate_ref": r["fa_rate"],
                "max_abs_diff": gap,
            }
        )
    return {"status": "ok" if worst <= TOLERANCE else "mismatch", "max_abs_diff": worst, "rules": rows}


def with_noisy_or(f: pd.DataFrame) -> pd.DataFrame:
    """Add the noisy-or of the two checkpoints, 1 - (1 - p_gate)(1 - p_scan); no scanner score at t = 0 counts 0."""
    return f.assign(noisy_or=1 - (1 - f["p_gate"]) * (1 - f["p_scan"].astype(float).fillna(0.0)))
