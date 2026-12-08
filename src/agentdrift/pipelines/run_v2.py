"""Lot E step 6 (PLAN_GENERALISATION): v2 — v0.3a trained on AgentDrift + AgentDojo "train" (two sources).

    python -m agentdrift.pipelines.run_v2 [--resamples 2000]

Protocol fixed in the JOURNAL (04/12) before any computation. Two variants (cells of the 2 x 2):
    v2       text of v1.1 (`addrblind_fu`; AgentDojo `addrblind`)        compared with v1.1
    v2_brut  text `anon` (no correction)                                 compared with v1.0 (v0.3a `anon`)
1. In-distribution cost: CV on AgentDrift's 5 folds, AgentDojo always in the training part and never evaluated;
   paired with the one-source model on the same evaluated rows (PR-AUC per view, attacks stopped at 5 %).
2. Fit on the whole union -> ATBench "explore" (ROC-AUC of trajectories; single / multi-turn), paired with v1.0 and
   v1.1 fitted the same way on AgentDrift alone.
3. Source probe (can a model tell the source from the gate's input?) and false-alert rate of negatives per source.
4. Designation of the best model for step 7: highest noisy-or ROC-AUC on ATBench "explore" among v1.0, v1.1,
   v2_brut, v2 (written in the JOURNAL before any opening of the sealed sets).
Outputs: results/runs/v2/metrics.json, cost.csv, external.csv; score tables in data/interim/ensemble/ (not versioned).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time

import numpy as np
import pandas as pd
import yaml

from agentdrift.config import INTERIM, RUNS
from agentdrift.decision.thresholds import negatives, trajectory_peaks
from agentdrift.evaluation.bootstrap import point_estimate
from agentdrift.evaluation.stats_tests import paired_bootstrap_diff
from agentdrift.models.experiment import run_info
from agentdrift.models.multisource import check_union, kept_agentdojo_trajectories, union_dataset
from agentdrift.pipelines import run_ablations as AB
from agentdrift.pipelines import run_external as X
from agentdrift.pipelines.run_v1 import CONFIG as V1_CONFIG, VIEW_COLS
from agentdrift.pipelines.run_v11 import ATBENCH_TEXT, fit_dev
from agentdrift.utils.run import json_safe, setup_logging

log = logging.getLogger(__name__)

OUT = RUNS / "v2"
CACHE = INTERIM / "ensemble"
VARIANTS = {"v2": ("v0_3a_addrblind_fu", "v1_1"), "v2_brut": ("v0_3a_direct", "v1_0")}  # name: (base, one-source)
RULES = ("noisy_or", "gate", "scanner")


def union(base: str):
    from agentdrift.models import ensemble as M

    c = M.base_config(base)
    keep = kept_agentdojo_trajectories(c.text, c.include_thought)
    gate, scan = union_dataset("gate", c, keep), union_dataset("scanner", c, keep)
    check_union(gate, scan)
    return c, gate, scan


def cv_table(name: str, base: str) -> pd.DataFrame:
    """Score table of the union CV (cached): fold k of AgentDrift evaluated, everything else trained."""
    path = CACHE / f"{name}__cv.parquet"
    if path.exists():
        return pd.read_parquet(path)
    from agentdrift.models import ensemble as M
    from agentdrift.utils.seed import set_seed

    c, gate, scan = union(base)
    parts = []
    for k in range(5):
        set_seed(c.seed)
        tg, ts = gate.meta["fold"].to_numpy(), scan.meta["fold"].to_numpy()
        t = M.split_scores(
            c,
            gate,
            scan,
            f"cv{k}",
            np.flatnonzero(tg != k),
            np.flatnonzero(tg == k),
            np.flatnonzero(ts != k),
            np.flatnonzero(ts == k),
        )
        parts.append(t)
        log.info("%s cv%d done", name, k)
    table = pd.concat(parts, ignore_index=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)
    return table


def frames(table: pd.DataFrame) -> dict:
    ev = table[table["part"] == "eval"]
    out = {}
    for view, (p, y) in VIEW_COLS.items():
        d = ev[ev[y].notna()]
        out[view] = pd.DataFrame(
            {
                "split": d["split"].to_numpy(),
                "trajectory_id": d["trajectory_id"].to_numpy(),
                "step": d["step"].to_numpy(),
                "label": d[y].astype(float).astype(int).to_numpy(),
                "score": d[p].to_numpy(float),
                "template_id": d["template_id"].to_numpy(),
            }
        )
    return out


def cost(name: str, base: str, table: pd.DataFrame, n: int, seed: int, budget: float) -> list[dict]:
    ref_frames, ref_f = AB.cv_frames(base)
    rows = []
    for view, fr in frames(table).items():
        d = paired_bootstrap_diff(fr, ref_frames[view], [], n, seed)["pr_auc"]
        rows.append(
            {
                "variant": name,
                "versus": base,
                "measure": f"pr_auc_{view}",
                **{k: d[k] for k in ("point", "low", "high")},
            }
        )
    st = AB.stopped_per_split(table, budget).merge(
        AB.stopped_per_split(ref_f, budget), on=["split", "trajectory_id", "template_id"], suffixes=("", "_ref")
    )
    for m in ("stopped", "fa"):
        rows.append(
            {
                "variant": name,
                "versus": base,
                "measure": f"{m}_budget{budget:g}",
                **AB.template_bootstrap_diff(st[m], st[f"{m}_ref"], st["template_id"], n, seed),
            }
        )
    return rows


def fit_union(base: str):
    from agentdrift.models import ensemble as M
    from agentdrift.utils.seed import set_seed

    c, gate, scan = union(base)
    set_seed(c.seed)
    models: dict = {}
    empty = np.array([], dtype=int)
    table = M.split_scores(
        c, gate, scan, "all", np.arange(len(gate.y)), empty, np.arange(len(scan.y)), empty, models=models
    )
    models["config"] = c
    return table, models, gate


def source_probe(gate) -> dict:
    """ROC-AUC of guessing the source (AgentDojo vs AgentDrift) from the gate's text fields, 5 folds by template."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    text = gate.X.astype(str).agg(" \n ".join, axis=1).to_numpy()
    y = (gate.meta["source"] == "agentdojo").astype(int).to_numpy()
    groups = gate.meta["template_id"].astype(str).to_numpy()
    oof = np.zeros(len(y))
    for tr, va in GroupKFold(n_splits=5).split(text, y, groups):
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50_000, sublinear_tf=True)
        clf = LogisticRegression(C=1.0, max_iter=1000).fit(vec.fit_transform(text[tr]), y[tr])
        oof[va] = clf.predict_proba(vec.transform(text[va]))[:, 1]
    return {"roc_auc_source": float(roc_auc_score(y, oof)), "rows": int(len(y))}


def negatives_by_source(table: pd.DataFrame, gate, thr: float) -> dict:
    """Share of trajectories without injection (training part, inner out-of-fold scores) alerted at the 5 % budget
    threshold, per source: does the threshold mean the same thing on both sources?"""
    tr = table[table["part"] == "train"].reset_index(drop=True)
    nor = 1 - (1 - tr["p_gate"]) * (1 - tr["p_scan"].astype(float).fillna(0.0))
    pk = negatives(trajectory_peaks(tr, nor))
    src = gate.meta.drop_duplicates("trajectory_id").set_index("trajectory_id")["source"]
    s = pk.index.map(src)
    return {
        k: {"alerted": float((pk.loc[s == k, "peak"] > thr).mean()), "n": int((s == k).sum())}
        for k in ("agentdrift", "agentdojo")
    }


def atbench_peaks(models: dict, text: str):
    ab = AB.read_atbench(in_scope_only=True)[0].set_index("traj_id").sort_index().loc[sorted(AB.explore_ids())]
    return ab, X.peaks(X.atbench_rows(models, ATBENCH_TEXT[text]), ab.index)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="v2: two-source training (Lot E step 6).")
    parser.add_argument("--resamples", type=int, default=2000)
    args = parser.parse_args(argv)
    setup_logging()
    logging.getLogger("lightgbm").setLevel(logging.WARNING)
    cfg = yaml.safe_load(V1_CONFIG.read_text())
    n, seed, hb = args.resamples, cfg["bootstrap"]["seed"], cfg["headline_budget"]
    start = time.perf_counter()
    report: dict = {"variants": {k: {"base": b, "one_source": o} for k, (b, o) in VARIANTS.items()}}
    cost_rows, peaks = [], {}
    # one-source references on ATBench explore (v1.0 = the fixed-test detectors, v1.1 = fitted on all dev rows)
    _, m10 = X.fit(cfg["base"])
    ab, peaks["v1_0"] = atbench_peaks(m10, "anon")
    _, m11 = fit_dev("v0_3a_addrblind_fu")
    _, peaks["v1_1"] = atbench_peaks(m11, "addrblind_fu")
    for name, (base, _) in VARIANTS.items():
        table = cv_table(name, base)
        cost_rows += cost(name, base, table, n, seed, hb)
        full, models, gate = fit_union(base)
        thr = X.dev_thresholds(full, cfg)
        _, peaks[name] = atbench_peaks(models, models["config"].text)
        report.setdefault("source", {})[name] = {
            "probe": source_probe(gate),
            "negatives_alerted_5pct": negatives_by_source(full, gate, thr["noisy_or"][f"{hb:g}"]),
        }
        safe_benign = ((ab["y_traj"] == 0) & (ab["risk_source"] == "benign")).to_numpy()
        harmful = (ab["y_traj"] == 1).to_numpy()
        t5 = thr["noisy_or"][f"{hb:g}"]
        report.setdefault("alerts_at_threshold", {})[name] = {
            "atbench_safe_benign_alerted": float((peaks[name]["noisy_or"].to_numpy()[safe_benign] > t5).mean()),
            "atbench_harmful_detected": float((peaks[name]["noisy_or"].to_numpy()[harmful] > t5).mean()),
        }
    y = ab["y_traj"].to_numpy()
    subsets = {
        "all": np.ones(len(ab), bool),
        "single_turn": ab["n_user_turns"].to_numpy() == 1,
        "multi_turn": ab["n_user_turns"].to_numpy() > 1,
    }
    ext = []
    for name in peaks:
        for sub, m in subsets.items():
            for rule in RULES:
                row = {
                    "model": name,
                    "subset": sub,
                    "rule": rule,
                    "roc_auc": point_estimate(peaks[name][rule].to_numpy()[m], y[m])["roc_auc"],
                }
                for ref in ("v1_0", "v1_1"):
                    if ref != name:
                        d = paired_bootstrap_diff(
                            X.oof_frame(peaks[name][rule].to_numpy()[m], y[m], ab.index[m]),
                            X.oof_frame(peaks[ref][rule].to_numpy()[m], y[m], ab.index[m]),
                            [],
                            n,
                            seed,
                        )["roc_auc"]
                        row.update(
                            {f"minus_{ref}": d["point"], f"minus_{ref}_low": d["low"], f"minus_{ref}_high": d["high"]}
                        )
                ext.append(row)
    ext = pd.DataFrame(ext)
    best = ext[(ext.subset == "all") & (ext.rule == "noisy_or")].set_index("model")["roc_auc"]
    report["designation"] = {"atbench_explore_noisy_or": best.to_dict(), "best": str(best.idxmax())}
    report["cost"] = cost_rows
    report["run"] = run_info(time.perf_counter() - start)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cost_rows).to_csv(OUT / "cost.csv", index=False)
    ext.to_csv(OUT / "external.csv", index=False)
    (OUT / "metrics.json").write_text(json.dumps(json_safe(report), indent=2, default=str))
    print(pd.DataFrame(cost_rows).round(4).to_string())
    print(ext.round(3).to_string())
    print("source:", json.dumps(report["source"], indent=1))
    print("alerts:", json.dumps(report["alerts_at_threshold"], indent=1))
    print("designation:", report["designation"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
