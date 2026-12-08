"""v0.4: scanner + gate ensemble (Lot C step 3, KAN-24, H2).

    python -m agentdrift.pipelines.run_ensemble        (configs/models/v0_4_ensemble.yaml)

Two base models of the same version (v0.1, then v0.3a), one per view, are fitted per outer split by the harness
(`experiment.fit_fold`, the base version's own config). Each gives, for the TRAINING rows of the split, its inner
out-of-fold scores (`threshold_source: estimator`: calibrated, one per training row) and, for the EVALUATED rows,
the scores of the model refitted on all training rows. The two views are aligned on (trajectory_id, step): the
scanner has no decision at t = 0 (p_scan = NaN, never 0). Scanner and gate inner splits hold the same
trajectories (checked per split), so a training row's two scores come from models that did not see its trajectory.

Rules (alert = score > threshold; the first alert stops the trajectory, `evaluation/early.py`):
    scanner    p_scan alone (no alert at t = 0)
    gate       p_gate alone
    max        max(p_scan, p_gate): "either alerts" with one threshold on calibrated probabilities
    noisy_or   1 - (1 - p_scan)(1 - p_gate)
    stack      logistic regression (Wolpert, 1992) on (logit p_gate, logit p_scan, logit of the running max of
               p_scan over the steps <= t of the trajectory, 1[t = 0]), target y_gate. Fitted on the inner
               out-of-fold base scores of the training rows, NEVER on the outer out-of-fold predictions; its own
               training scores (for the thresholds) are out of fold over the same inner splits.
The running max uses the trajectory and the step order only (known online), never a label.

Thresholds: per rule and per budget, on the training rows' scores, such that at most `budget` of the training
trajectories without injection raise an alert (`early.threshold_at_budget`): the systems are compared at the SAME
false-alert budget per trajectory, which is the H2 criterion.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.special import logit
from sklearn.linear_model import LogisticRegression

from agentdrift.config import CONFIGS
from agentdrift.evaluation import early
from agentdrift.models.experiment import ExperimentConfig, fit_fold, inner_cv, load_dataset, outer, score
from agentdrift.utils.seed import set_seed

log = logging.getLogger(__name__)

RULES = ("scanner", "gate", "max", "noisy_or", "stack")
SINGLES = ("scanner", "gate")
KEYS = ["trajectory_id", "step"]
EPS = 1e-6


@dataclass(frozen=True)
class EnsembleConfig:
    version: str
    bases: tuple[str, ...]
    rules: tuple[str, ...] = RULES
    budgets: tuple[float, ...] = (0.05, 0.01)
    headline_budget: float = 0.05
    evaluations: tuple[str, ...] = ("cv", "lodo")
    stacker: dict = field(default_factory=lambda: {"C": 1.0})
    bootstrap: dict = field(default_factory=lambda: {"n_resamples": 2000, "seed": 42})
    seed: int = 42

    def __post_init__(self) -> None:
        unknown = sorted(set(self.rules) - set(RULES))
        if unknown:
            raise ValueError(f"unknown rules {unknown}: expected some of {RULES}")
        if not set(SINGLES) <= set(self.rules):
            raise ValueError("the rules must include both single systems (scanner, gate): H2 compares against them")
        if self.headline_budget not in self.budgets:
            raise ValueError("headline_budget must be one of the budgets")
        if not all(0 < b < 1 for b in self.budgets):
            raise ValueError("budgets are shares of trajectories, in (0, 1)")

    @classmethod
    def from_yaml(cls, path: str | Path) -> "EnsembleConfig":
        raw = yaml.safe_load(Path(path).read_text())
        for k in ("bases", "rules", "budgets", "evaluations"):
            if k in raw:
                raw[k] = tuple(raw[k])
        return cls(**raw)


def base_config(name: str) -> ExperimentConfig:
    return ExperimentConfig.from_yaml(CONFIGS / "models" / f"{name}.yaml")


# ----------------------------------------------------------------------------- base scores


def _frame(
    meta: pd.DataFrame, pos: np.ndarray, y: np.ndarray, s: np.ndarray, label: str, prob: str, cols: list[str]
) -> pd.DataFrame:
    return meta.iloc[pos][cols].reset_index(drop=True).assign(**{label: y[pos], prob: s})


def base_scores(cfg: ExperimentConfig, evaluation: str) -> pd.DataFrame:
    """Scanner and gate scores of one base version, per outer split: inner out-of-fold scores of the training rows
    (part = "train", with their inner fold) and scores of the evaluated rows (part = "eval")."""
    if cfg.threshold_source not in ("estimator", "inner_oof"):
        raise ValueError(
            f"{cfg.version}: the ensemble needs one inner out-of-fold score per training row "
            f"(threshold_source estimator or inner_oof), got {cfg.threshold_source!r}"
        )
    c = replace(cfg, evaluation=evaluation)
    gate, scan = load_dataset("gate", c), load_dataset("scanner", c)
    set_seed(c.seed)
    parts = []
    splits = zip(outer(gate.meta, evaluation), outer(scan.meta, evaluation))
    for (split, tr_g, ev_g), (split_s, tr_s, ev_s) in splits:
        if split != split_s:
            raise RuntimeError(f"{split}: scanner and gate outer splits differ")
        parts.append(split_scores(c, gate, scan, split, tr_g, ev_g, tr_s, ev_s))
        log.info("%s %s %s: base scores done", cfg.version, evaluation, split)
    return pd.concat(parts, ignore_index=True)


def split_scores(
    c: ExperimentConfig,
    gate,
    scan,
    split: str,
    tr_g: np.ndarray,
    ev_g: np.ndarray,
    tr_s: np.ndarray,
    ev_s: np.ndarray,
    models: dict | None = None,
) -> pd.DataFrame:
    """Score table of ONE split (both parts): both base models fitted on the training positions only. Shared by
    `base_scores` and the final model v1.0 (pipelines/run_v1.py), so that v1.0 runs exactly this code. A `models`
    dict receives the two fitted estimators ("gate", "scanner"), e.g. to score an external dataset (D.6)."""
    gcols = [*KEYS, "domain", "template_id", "source_category"]
    mg, ms = gate.meta.iloc[tr_g], scan.meta.iloc[tr_s]
    if set(gate.meta["trajectory_id"].iloc[ev_g]) != set(scan.meta["trajectory_id"].iloc[ev_s]):
        raise RuntimeError(f"{split}: scanner and gate evaluated rows hold different trajectories")
    inner_g, inner_s = inner_cv(mg, c.seed, by=c.inner), inner_cv(ms, c.seed, by=c.inner)
    fold_of = {}
    for k, ((_, va_g), (_, va_s)) in enumerate(zip(inner_g, inner_s)):
        ids = set(mg["trajectory_id"].iloc[va_g])
        if ids != set(ms["trajectory_id"].iloc[va_s]):
            raise RuntimeError(f"{split}: scanner and gate inner splits hold different trajectories")
        fold_of.update(dict.fromkeys(ids, k))
    est_g, ref_g, _ = fit_fold(c, gate, tr_g, c.seed)
    est_s, ref_s, _ = fit_fold(c, scan, tr_s, c.seed)
    if models is not None:
        models.update(gate=est_g, scanner=est_s)
    parts = []
    t0 = time.perf_counter()
    # an empty evaluated part is allowed: fit on ALL rows of a dataset (Lot E, models for external sets only)
    sc_g = score(est_g, gate.X.iloc[ev_g]) if len(ev_g) else np.empty(0)
    sc_s = score(est_s, scan.X.iloc[ev_s]) if len(ev_s) else np.empty(0)
    batch_s = time.perf_counter() - t0
    for part, pg, sg, ps, ss in (("train", tr_g, ref_g, tr_s, ref_s), ("eval", ev_g, sc_g, ev_s, sc_s)):
        fg = _frame(gate.meta, pg, gate.y, sg, "y_gate", "p_gate", gcols)
        fs = _frame(scan.meta, ps, scan.y, ss, "y_scan", "p_scan", KEYS)
        f = fg.merge(fs, on=KEYS, how="left", validate="one_to_one")
        if f["p_scan"].notna().sum() != len(fs):
            raise RuntimeError(f"{split}: scanner rows without a gate row")
        f["y_scan"] = f["y_scan"].astype("Float64")
        f["inner_fold"] = f["trajectory_id"].map(fold_of).astype("Int64") if part == "train" else pd.NA
        parts.append(f.assign(split=split, part=part))
    out = pd.concat(parts, ignore_index=True)
    out.attrs["latency"] = _latency(est_g, gate, ev_g, est_s, scan, ev_s, batch_s)
    return out


def _latency(est_g, gate, ev_g, est_s, scan, ev_s, batch_s: float, n_single: int = 200) -> dict:
    """CPU cost of the complete guard per decision (features + both models; the noisy-or is negligible): the
    average of a batch over every evaluated row, and the cost of ONE decision (one row of each view at a time, the
    deployed case) on `n_single` evaluated rows. Measurement only: no score is changed."""
    pg, ps = np.asarray(ev_g), np.asarray(ev_s)
    k = min(n_single, len(pg), len(ps))
    t0 = time.perf_counter()
    for i in range(k):
        score(est_g, gate.X.iloc[pg[i : i + 1]])
        score(est_s, scan.X.iloc[ps[i : i + 1]])
    single = (time.perf_counter() - t0) / max(k, 1)
    return {
        "decisions": int(len(pg)),
        "batch_ms_per_decision": 1000 * batch_s / max(len(pg), 1),
        "single_ms_per_decision": 1000 * single,
        "single_sample": int(k),
        "device": "cpu",
    }


# ----------------------------------------------------------------------------- rules


def _sorted(f: pd.DataFrame) -> pd.DataFrame:
    return f.sort_values(KEYS, kind="stable").reset_index(drop=True)


def stack_features(f: pd.DataFrame) -> np.ndarray:
    """(logit p_gate, logit p_scan, logit running max of p_scan over steps <= t, 1[t = 0]); rows sorted by
    (trajectory_id, step). Missing scanner terms (t = 0) are 0 with the indicator set."""
    lg = logit(np.clip(f["p_gate"].to_numpy(float), EPS, 1 - EPS))
    ps = f["p_scan"].astype(float)
    past = ps.groupby(f["trajectory_id"].to_numpy()).cummax()
    ls = np.nan_to_num(logit(np.clip(ps.to_numpy(), EPS, 1 - EPS)), nan=0.0)
    lp = np.nan_to_num(logit(np.clip(past.to_numpy(), EPS, 1 - EPS)), nan=0.0)
    return np.column_stack([lg, ls, lp, ps.isna().to_numpy(float)])


STACK_FEATURES = ("logit_p_gate", "logit_p_scan", "logit_past_max_scan", "t0")


def rule_score(f: pd.DataFrame, rule: str, stacker: LogisticRegression | None = None) -> np.ndarray:
    pg, ps = f["p_gate"].to_numpy(float), f["p_scan"].to_numpy(float)
    if rule == "scanner":
        return ps
    if rule == "gate":
        return pg
    if rule == "max":
        return np.fmax(pg, ps)
    if rule == "noisy_or":
        return 1 - (1 - pg) * (1 - np.nan_to_num(ps, nan=0.0))
    if rule == "stack":
        if stacker is None:
            raise ValueError("the stack rule needs a fitted stacker")
        return stacker.predict_proba(stack_features(f))[:, 1]
    raise ValueError(f"unknown rule {rule!r}")


def fit_stacker(train: pd.DataFrame, C: float = 1.0, seed: int = 42) -> tuple[LogisticRegression, np.ndarray]:
    """Stacker fitted on all training rows, and its out-of-fold scores over the inner splits (for thresholds)."""
    F, y = stack_features(train), train["y_gate"].to_numpy(int)
    folds = train["inner_fold"].to_numpy()
    if pd.isna(folds).any():
        raise ValueError("every training row needs its inner fold")

    def stacker() -> LogisticRegression:
        return LogisticRegression(C=C, max_iter=1000, random_state=seed)

    oof = np.full(len(train), np.nan)
    for k in np.unique(folds):
        va = folds == k
        oof[va] = stacker().fit(F[~va], y[~va]).predict_proba(F[va])[:, 1]
    return stacker().fit(F, y), oof


def apply_rules(train: pd.DataFrame, ev: pd.DataFrame, cfg: EnsembleConfig) -> tuple[pd.DataFrame, dict]:
    """Scores of every rule on the evaluated rows of ONE split, thresholds set on its training rows."""
    train, ev = _sorted(train), _sorted(ev)
    out, info = ev.copy(), {"thresholds": {}, "train_fa_rate": {}}
    stacker = None
    traj = early.trajectory_table(train)
    for rule in cfg.rules:
        if rule == "stack":
            stacker, s_tr = fit_stacker(train, cfg.stacker.get("C", 1.0), cfg.seed)
            info["stacker"] = dict(
                zip(("intercept", *STACK_FEATURES), [float(stacker.intercept_[0]), *map(float, stacker.coef_[0])])
            )
        else:
            s_tr = rule_score(train, rule)
        out[f"score_{rule}"] = rule_score(ev, rule, stacker)
        info["thresholds"][rule], info["train_fa_rate"][rule] = {}, {}
        for b in cfg.budgets:
            thr = early.threshold_at_budget(train, s_tr, b)
            info["thresholds"][rule][f"{b:g}"] = thr
            o = early.outcomes(traj, early.first_alert(train, s_tr, thr))
            info["train_fa_rate"][rule][f"{b:g}"] = early.summary(traj, o)["fa_rate"]
    return out, info


def evaluate(scores: pd.DataFrame, cfg: EnsembleConfig) -> tuple[pd.DataFrame, dict[str, dict], pd.DataFrame]:
    """All splits of one base version and evaluation mode: evaluated rows with every rule's score, the per-split
    info (thresholds, stacker), and the trajectory outcomes {(rule, budget): outcomes} stacked in one frame."""
    rows, infos, outs = [], {}, []
    for split, d in scores.groupby("split", sort=False):
        ev, info = apply_rules(d[d["part"] == "train"], d[d["part"] == "eval"], cfg)
        infos[str(split)] = info
        rows.append(ev)
        traj = early.trajectory_table(ev)
        for rule in cfg.rules:
            for b in cfg.budgets:
                threshold = info["thresholds"][rule][f"{b:g}"]
                o = early.outcomes(traj, early.first_alert(ev, ev[f"score_{rule}"], threshold))
                outs.append(o.assign(rule=rule, budget=b, split=split))
    return pd.concat(rows, ignore_index=True), infos, pd.concat(outs)
