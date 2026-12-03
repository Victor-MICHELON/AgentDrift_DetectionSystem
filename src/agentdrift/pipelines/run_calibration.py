"""Lot D step 3 (PLAN_DECISION, KAN-29): calibration of the guard's scores, in CV and out of domain.

    python -m agentdrift.pipelines.run_calibration [--bases v0_1_baseline v0_3a_direct]

Reads the Lot D score tables (`evaluation/scores.py`, built by `run_scores`). For each base version, evaluation mode
(CV by template, leave one domain out) and split, on the EVALUATED rows:

    systems    scanner (p_scan vs y_scan, t >= 1), gate (p_gate vs y_gate), noisy_or (1 - (1 - p_scan)(1 - p_gate)
               vs y_gate: the combined score read as "the proposed action is hijacked", the stacker's target)
    levels     step (each decision point) and trajectory (largest score of the trajectory vs y_traj)
    variants   identity (scores as the models output them), platt and isotonic RE-calibration fitted on the
               training rows of the split (inner out-of-fold scores), never on the evaluated rows

Metrics per split: Brier, ECE (10 equal-mass bins), PR-AUC, mean predicted probability against observed rate
(calibration in the large), Platt slope / intercept. In leave one domain out each split IS a domain: the per-split
rows are the out-of-domain reading.

Outputs (results/runs/d_calibration/): calibration.csv (one row per base, evaluation, split, system, level,
variant), reliability.csv (bins of the evaluated rows), summary.csv (mean and std over splits), metrics.json;
figure d_calibration (v0.3a, leave one domain out, reliability per domain).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time

import numpy as np
import pandas as pd

from agentdrift.config import ROOT, RUNS
from agentdrift.decision.calibration import METHODS, fit_calibrator, trajectory_scores
from agentdrift.evaluation.bootstrap import point_estimate
from agentdrift.evaluation.metrics import brier_score, expected_calibration_error, reliability_table
from agentdrift.evaluation.scores import BASES, EVALUATIONS, check_scores, load_scores
from agentdrift.models.experiment import _clean, run_info

log = logging.getLogger(__name__)

OUT = RUNS / "d_calibration"
SYSTEMS = {"scanner": ("p_scan", "y_scan"), "gate": ("p_gate", "y_gate"), "noisy_or": ("noisy_or", "y_gate")}
TRAJECTORY_SYSTEMS = ("gate", "noisy_or")


def with_noisy_or(f: pd.DataFrame) -> pd.DataFrame:
    return f.assign(noisy_or=1 - (1 - f["p_gate"]) * (1 - f["p_scan"].astype(float).fillna(0.0)))


def _metrics(p: np.ndarray, y: np.ndarray) -> dict:
    return {"n": int(len(y)), "prevalence": float(y.mean()), "mean_prob": float(p.mean()),
            "brier": brier_score(p, y), "ece": expected_calibration_error(p, y),
            "pr_auc": point_estimate(p, y)["pr_auc"]}


def _units(d: pd.DataFrame, system: str, level: str) -> tuple[np.ndarray, np.ndarray]:
    col, ycol = SYSTEMS[system]
    if level == "trajectory":
        t = trajectory_scores(d, d[col])
        return t["score"].to_numpy(float), t["y_traj"].to_numpy(int)
    d = d[d[ycol].notna()]
    return d[col].to_numpy(float), d[ycol].astype(float).to_numpy().astype(int)


def calibrate_split(d: pd.DataFrame, meta: dict) -> tuple[list[dict], list[pd.DataFrame]]:
    rows, rel = [], []
    tr, ev = d[d["part"] == "train"], d[d["part"] == "eval"]
    for system in SYSTEMS:
        for level in ("step", "trajectory") if system in TRAJECTORY_SYSTEMS else ("step",):
            p_tr, y_tr = _units(tr, system, level)
            p_ev, y_ev = _units(ev, system, level)
            for method in METHODS:
                cal = fit_calibrator(p_tr, y_tr, method)
                q = np.clip(cal.predict(p_ev), 0, 1)
                key = {**meta, "system": system, "level": level, "variant": method}
                rows.append({**key, **_metrics(q, y_ev), **{f"param_{k}": v for k, v in cal.params.items()}})
                rel.append(reliability_table(q, y_ev).assign(**key))
    return rows, rel


def run(bases: list[str], evaluations: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, rel = [], []
    for base in bases:
        for ev in evaluations:
            f = with_noisy_or(check_scores(load_scores(base, ev, build=False)))
            for split, d in f.groupby("split", sort=False):
                r, b = calibrate_split(d, {"base": base, "evaluation": ev, "split": str(split)})
                rows += r
                rel += b
            log.info("%s %s done", base, ev)
    return pd.DataFrame(rows), pd.concat(rel, ignore_index=True)


def summarise(t: pd.DataFrame) -> pd.DataFrame:
    keys = ["base", "evaluation", "system", "level", "variant"]
    agg = t.groupby(keys, sort=False)[["brier", "ece", "pr_auc", "mean_prob", "prevalence"]].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    worst = t.groupby(keys, sort=False)["ece"].max().rename("ece_worst_split")
    return agg.join(worst).reset_index()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Lot D step 3: calibration in CV and out of domain.")
    parser.add_argument("--bases", nargs="+", default=list(BASES))
    parser.add_argument("--evaluations", nargs="+", default=list(EVALUATIONS))
    parser.add_argument("--no-figure", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    start = time.perf_counter()
    t, rel = run(args.bases, args.evaluations)
    s = summarise(t)
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "calibration.csv", index=False)
    rel.to_csv(OUT / "reliability.csv", index=False)
    s.to_csv(OUT / "summary.csv", index=False)
    (OUT / "metrics.json").write_text(json.dumps(_clean({"summary": s.to_dict("records"),
                                                         "run": run_info(time.perf_counter() - start)}), indent=2))
    cols = ["base", "evaluation", "system", "level", "variant", "brier_mean", "ece_mean", "ece_worst_split",
            "pr_auc_mean", "mean_prob_mean", "prevalence_mean"]
    print(s[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    if not args.no_figure and "lodo" in args.evaluations:
        from agentdrift.viz import plots
        plots.setup()
        base = args.bases[-1]
        plots.save(plots.plot_calibration_by_domain(rel, t, base), "d_calibration")
    print(f"\nwritten: {OUT.relative_to(ROOT)}/" + ("" if args.no_figure else ", figure d_calibration"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
