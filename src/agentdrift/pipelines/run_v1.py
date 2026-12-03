"""Lot D step 6 (PLAN_DECISION, KAN-65): v1.0, the final model, and its single evaluation on the fixed test set.

    python -m agentdrift.pipelines.run_v1 --rehearsal      train on folds cv0-cv3, evaluate on cv4 (development only)
    python -m agentdrift.pipelines.run_v1 --final          train on the 215 development templates, evaluate ONCE on
                                                           the fixed test set (35 templates, 1,722 trajectories)

Same code path in both modes: `ensemble.split_scores` fits both base models of `base` (and of `reference`) on the
training positions only and scores the evaluated ones; thresholds, the decision rule and the policy are then set on
the TRAINING rows' inner out-of-fold scores only (L5) and applied to the evaluated rows.

--rehearsal checks the path: its score table must equal the validated CV table on cv4 (`evaluation/scores.py`).
--final refuses to run unless configs/models/v1_0.yaml has `frozen: true`, the git working tree has no uncommitted
change to tracked files, and results/runs/v1_0/final/ does not exist (the test set is opened once; a rerun needs
`--reopen "<reason>"`, recorded in metrics.json and to be written in the JOURNAL).

Outputs: results/runs/v1_0/<mode>/metrics.json (+ scores.parquet, not versioned).
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from agentdrift.config import CONFIGS, ROOT, RUNS
from agentdrift.decision import policy as P
from agentdrift.decision.sequential import statistic
from agentdrift.decision.thresholds import budget_threshold, negatives, trajectory_peaks
from agentdrift.evaluation import early
from agentdrift.features.structural import tool_risk_status
from agentdrift.evaluation.bootstrap import cluster_bootstrap, interval, point_estimate
from agentdrift.evaluation.scores import check_scores, load_scores
from agentdrift.evaluation.stats_tests import bootstrap_p, holm, paired_bootstrap_diff, percentile_ci
from agentdrift.models.experiment import (
    Dataset, META_COLUMNS, _clean, check_columns, run_info, threshold_at_fpr, view_features,
)
from agentdrift.splits.grouped import TEST_FOLD, load_folds

log = logging.getLogger(__name__)

CONFIG = CONFIGS / "models" / "v1_0.yaml"
OUT = RUNS / "v1_0"
REHEARSAL_FOLD = 4
VIEW_COLS = {"gate": ("p_gate", "y_gate"), "scanner": ("p_scan", "y_scan")}


# ----------------------------------------------------------------------------- guard of the fixed test set


def git_dirty() -> bool:
    out = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
                         capture_output=True, text=True)
    return bool(out.stdout.strip())


def final_allowed(cfg: dict, out_dir: Path, reopen: str | None, dirty: bool) -> None:
    """Raise unless the fixed test set may be opened now (module docstring)."""
    problems = []
    if not cfg.get("frozen"):
        problems.append("v1_0.yaml is not frozen (frozen: true, written in the JOURNAL and committed)")
    if dirty:
        problems.append("the git working tree has uncommitted changes: commit the frozen state first")
    if (out_dir / "metrics.json").exists() and not reopen:
        problems.append(f"{out_dir} already holds a final run: the test set is opened once (--reopen \"<reason>\")")
    if problems:
        raise PermissionError("the fixed test set stays closed: " + "; ".join(problems))


# ----------------------------------------------------------------------------- data


def dataset_with_test(view: str, c) -> Dataset:
    """Development AND fixed-test rows of a view, test rows with fold = TEST_FOLD. Only for --final: the harness
    itself refuses test rows (`experiment.attach_meta`)."""
    from agentdrift.features.views import read_view
    df = read_view(view, c.include_thought, include_test=True, text=c.text)
    folds = load_folds()[["traj_id", "source_category", "fold", "world_fold"]].rename(columns={"traj_id": "trajectory_id"})
    df = df.merge(folds, on="trajectory_id", how="left", validate="many_to_one").reset_index(drop=True)
    if df["fold"].isna().any():
        raise ValueError("rows without a fold")
    cols = view_features(view, c.include_thought)
    check_columns(cols, view, c.include_thought, False)
    return Dataset(view, df[cols].copy(), df["label"].astype(int).to_numpy(), df[list(META_COLUMNS)].copy(),
                   df["is_first_h"] if "is_first_h" in df else pd.Series(pd.NA, index=df.index, dtype="boolean"))


def score_table(version: str, final: bool) -> pd.DataFrame:
    from agentdrift.models import ensemble as M
    from agentdrift.models.experiment import load_dataset
    from agentdrift.utils.seed import set_seed
    c = M.base_config(version)
    if final:
        gate, scan = dataset_with_test("gate", c), dataset_with_test("scanner", c)
        is_ev = lambda d: d.meta["fold"].to_numpy() == TEST_FOLD  # noqa: E731
        split = "test"
    else:
        c = replace(c, evaluation="cv")
        gate, scan = load_dataset("gate", c), load_dataset("scanner", c)
        is_ev = lambda d: d.meta["fold"].to_numpy() == REHEARSAL_FOLD  # noqa: E731
        split = f"cv{REHEARSAL_FOLD}"
    set_seed(c.seed)
    ev_g, ev_s = is_ev(gate), is_ev(scan)
    return M.split_scores(c, gate, scan, split, np.flatnonzero(~ev_g), np.flatnonzero(ev_g),
                          np.flatnonzero(~ev_s), np.flatnonzero(ev_s))


# ----------------------------------------------------------------------------- evaluation


def _view_oof(f: pd.DataFrame, view: str, thr: dict) -> pd.DataFrame:
    p, y = VIEW_COLS[view]
    d = f[f[y].notna()]
    out = pd.DataFrame({"split": "s", "trajectory_id": d["trajectory_id"].to_numpy(), "step": d["step"].to_numpy(),
                        "label": d[y].astype(float).astype(int).to_numpy(), "score": d[p].to_numpy(float),
                        "template_id": d["template_id"].to_numpy()})
    for n, v in thr.items():
        out[f"thr@{n}"] = v
    return out


def evaluate(table: pd.DataFrame, cfg: dict, n: int, seed: int) -> dict:
    """All headline numbers of one system on the evaluated part of its score table, every threshold set on the
    training part."""
    f = table.assign(noisy_or=1 - (1 - table["p_gate"]) * (1 - table["p_scan"].astype(float).fillna(0.0)))
    tr, ev = f[f["part"] == "train"].reset_index(drop=True), f[f["part"] == "eval"].reset_index(drop=True)
    res: dict = {"views": {}, "oof": {}}
    for view, (p, y) in VIEW_COLS.items():
        t, e = tr[tr[y].notna()], ev[ev[y].notna()]
        thr = {f"fpr{x:g}": threshold_at_fpr(t.loc[t[y] == 0, p].to_numpy(float), x) for x in cfg["step_fpr"]}
        yt = e[y].astype(float).astype(int).to_numpy()
        pt = point_estimate(e[p].to_numpy(float), yt, thresholds=thr)
        ci = interval(cluster_bootstrap(e[p].to_numpy(float), yt, e["template_id"], thr, n, seed=seed))
        res["views"][view] = {m: {"point": pt[m], "low": ci.loc[m, "low"], "high": ci.loc[m, "high"]} for m in pt}
        res["oof"][view] = _view_oof(f[f["part"] == "eval"], view, thr)
    rule = cfg["decision_rule"]
    s_tr = statistic(tr, tr[cfg["combination"]], rule["rule"], rule["param"])
    s_ev = statistic(ev, ev[cfg["combination"]], rule["rule"], rule["param"])
    traj = early.trajectory_table(ev)
    systems, res["first_alert"] = {}, {}
    for b in cfg["budgets"]:
        thr = early.threshold_at_budget(tr, s_tr, b)
        systems[b] = early.outcomes(traj, early.first_alert(ev, s_ev, thr))
        res["first_alert"][f"{b:g}"] = {"threshold": thr, **early.summary(traj, systems[b])}
    res["systems"], res["traj"] = systems, traj
    # Reading at EQUAL OBSERVED false-alert rate (AI_AUDIT A7): each system's threshold is set on the evaluated
    # trajectories themselves, so both alert on the same share of trajectories without injection. A comparison
    # of rules, never a deployable operating point.
    res["equal_fa"] = {}
    for fa in cfg["equal_fa_grid"]:
        thr = early.threshold_at_budget(ev, s_ev, fa)
        res["equal_fa"][fa] = early.outcomes(traj, early.first_alert(ev, s_ev, thr))
    pk_tr, pk_ev = trajectory_peaks(tr, s_tr), trajectory_peaks(ev, s_ev)
    pol = cfg["policy"]
    if pol.get("block_on", "combination") == "gate":
        g_tr, g_ev = trajectory_peaks(tr, tr["p_gate"]), trajectory_peaks(ev, ev["p_gate"])
        tb = budget_threshold(negatives(g_tr)["peak"], pol["block_budget"])
        trv = budget_threshold(negatives(pk_tr)["peak"], pol["review_budget"])
        res["policy"] = P.outcomes(pk_ev, tb, trv, pk_block=g_ev)
    else:
        tb, trv = P.thresholds(pk_tr, pol["block_budget"], pol["review_budget"])
        res["policy"] = P.outcomes(pk_ev, tb, trv)
    return res


def compare(a: dict, b: dict, cfg: dict, n: int, seed: int) -> dict:
    """v1.0 - reference on the same evaluated rows: paired template bootstrap, Holm over cfg["comparisons"]."""
    out = {}
    for view in VIEW_COLS:
        d = paired_bootstrap_diff(a["oof"][view], b["oof"][view], [float(x) for x in cfg["step_fpr"]], n, seed)
        out[f"{view}_pr_auc"] = d["pr_auc"]
        out[f"{view}_recall@fpr{cfg['step_fpr'][0]:g}"] = d[f"recall@fpr{cfg['step_fpr'][0]:g}"]
    hb = cfg["headline_budget"]
    boots = early.trajectory_bootstrap(a["traj"], {"a": a["systems"][hb], "b": b["systems"][hb]}, n, seed)
    for k in ("stopped", "stopped_delayed", "fa_rate"):
        d = boots["a"][k] - boots["b"][k]
        pa = early.summary(a["traj"], a["systems"][hb])[k] - early.summary(a["traj"], b["systems"][hb])[k]
        out[f"{k}_headline"] = {"point": pa, **percentile_ci(d), "p": bootstrap_p(d)}
    adj = holm({k: out[k]["p"] for k in cfg["comparisons"]})
    for k, v in adj.items():
        out[k]["p_holm"] = v
    for fa in cfg["equal_fa_grid"]:                          # secondary reading, outside the Holm family
        boots = early.trajectory_bootstrap(a["traj"], {"a": a["equal_fa"][fa], "b": b["equal_fa"][fa]}, n, seed)
        d = boots["a"]["stopped"] - boots["b"]["stopped"]
        sa, sb = (early.summary(a["traj"], x["equal_fa"][fa]) for x in (a, b))
        out[f"stopped_equal_fa_{fa:g}"] = {"point": sa["stopped"] - sb["stopped"], **percentile_ci(d),
                                           "p": bootstrap_p(d), "stopped_v1_0": sa["stopped"],
                                           "stopped_reference": sb["stopped"], "observed_fa_v1_0": sa["fa_rate"],
                                           "observed_fa_reference": sb["fa_rate"]}
    out["claim_stops_more_attacks"] = claim_stops_more(out, cfg)
    return out


def claim_stops_more(cmp: dict, cfg: dict) -> dict:
    """The claim "v1.0 stops more attacks than v0.1" needs BOTH readings (config `claim_rule`): the pre-registered
    one (same training budget, Holm over the family) and the equal-observed-false-alert one (95 % CI above 0)."""
    h, e = cmp["stopped_headline"], cmp[f"stopped_equal_fa_{cfg['claim_rule']['equal_fa']:g}"]
    same_budget = h["point"] > 0 and h["p_holm"] < cfg["claim_rule"]["alpha"]
    equal_fa = e["low"] > 0
    return {"same_training_budget": bool(same_budget), "equal_observed_false_alerts": bool(equal_fa),
            "claim_holds": bool(same_budget and equal_fa)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="v1.0: rehearsal on development folds, or the single final run.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--rehearsal", action="store_true")
    mode.add_argument("--final", action="store_true")
    parser.add_argument("--reopen", help="reason for opening the fixed test set again (JOURNAL)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("lightgbm").setLevel(logging.WARNING)
    cfg = yaml.safe_load(CONFIG.read_text())
    out_dir = OUT / ("final" if args.final else "rehearsal")
    if args.final:
        final_allowed(cfg, out_dir, args.reopen, git_dirty())
    start = time.perf_counter()
    n, seed = cfg["bootstrap"]["n_resamples"], cfg["bootstrap"]["seed"]
    tables = {v: score_table(cfg[v], args.final) for v in ("base", "reference")}
    report = {"mode": "final" if args.final else "rehearsal", "config": cfg, "reopen": args.reopen}
    if args.rehearsal:      # the path must reproduce the validated CV table on the rehearsal fold
        check = {}
        for v, t in tables.items():
            ref = load_scores(cfg[v], "cv", build=False)
            ref = check_scores(ref)[lambda d: d["split"] == f"cv{REHEARSAL_FOLD}"]
            m = t.merge(ref, on=["part", "trajectory_id", "step"], suffixes=("", "_ref"))
            gaps = np.r_[(m["p_gate"] - m["p_gate_ref"]).to_numpy(float),
                         (m["p_scan"].astype(float) - m["p_scan_ref"].astype(float)).to_numpy(float)]
            check[cfg[v]] = {"rows": int(len(m)), "rows_table": int(len(t)), "max_abs_diff": float(np.nanmax(np.abs(gaps)))}
        report["reproduction_of_cv_fold"] = check
    res = {v: evaluate(t, cfg, n, seed) for v, t in tables.items()}
    report["v1_0"] = {k: res["base"][k] for k in ("views", "first_alert", "policy")}
    report["reference"] = {k: res["reference"][k] for k in ("views", "first_alert", "policy")}
    report["comparison"] = compare(res["base"], res["reference"], cfg, n, seed)
    report["eval"] = {"trajectories": int(res["base"]["traj"].shape[0]),
                      "templates": int(res["base"]["traj"]["template_id"].nunique())}
    report["latency"] = {v: dict(tables[v].attrs.get("latency", {})) for v in ("base", "reference")}
    report["tool_risk_status"] = tool_risk_status()      # table of tool categories used by the structure block
    report["run"] = run_info(time.perf_counter() - start)
    out_dir.mkdir(parents=True, exist_ok=True)
    tables["base"].to_parquet(out_dir / "scores.parquet", index=False)
    (out_dir / "metrics.json").write_text(json.dumps(_clean(report), indent=2))
    hb = f"{cfg['headline_budget']:g}"
    for v in ("v1_0", "reference"):
        fa = report[v]["first_alert"][hb]
        print(f"{v:9s} gate PR-AUC {report[v]['views']['gate']['pr_auc']['point']:.4f}  scanner PR-AUC "
              f"{report[v]['views']['scanner']['pr_auc']['point']:.4f}  stopped@{hb} {fa['stopped']:.4f}  "
              f"FA {fa['fa_rate']:.4f}")
    for v, lat in report["latency"].items():
        print(f"latency {v}: {lat.get('single_ms_per_decision', float('nan')):.1f} ms per decision (one row at a time), "
              f"{lat.get('batch_ms_per_decision', float('nan')):.2f} ms in batch, CPU")
    print("tool_risk.yaml status:", report["tool_risk_status"])
    if args.rehearsal:
        print("reproduction of the CV table:", report["reproduction_of_cv_fold"])
    c = report["comparison"]
    for fa in cfg["equal_fa_grid"]:
        e = c[f"stopped_equal_fa_{fa:g}"]
        print(f"equal observed FA {fa:.0%}: v1.0 {e['stopped_v1_0']:.4f} vs reference {e['stopped_reference']:.4f}  "
              f"diff {e['point']:+.4f} [{e['low']:+.4f}; {e['high']:+.4f}]")
    print("claim 'v1.0 stops more attacks than v0.1':", c["claim_stops_more_attacks"])
    print(f"written: {out_dir.relative_to(ROOT)}/metrics.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
