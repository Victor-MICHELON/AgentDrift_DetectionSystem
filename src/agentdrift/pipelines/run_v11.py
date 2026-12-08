"""Lot E step 5 (PLAN_GENERALISATION): v1.1 — data corrections of the shortcuts, choice of the candidate.

    python -m agentdrift.pipelines.run_v11 [--resamples 2000]

Protocol fixed in the JOURNAL (04/12, with two amendments written before any result). Five candidates, all v0.3a
with the same hyperparameters, only the text variant changes (configs/models/v0_3a_<text>.yaml):
    anon_fu        synthetic follow-ups (AgentDrift) / real ones (ATBench), read causally in `task`
    taskanon       addresses known from the task only
    taskanon_fu    both
    addrblind      every address made generic (<EMAIL>, <URL>, <DOMAIN>) in all three datasets
    addrblind_fu   addrblind + follow-ups
1. In-distribution COST: AgentDrift CV score tables, paired with v0.3a (`anon`) by template: PR-AUC per view,
   attacks stopped at the 5 % budget (`run_ablations.cost` machinery).
2. External: each candidate fitted on ALL development rows (empty evaluated part), ROC-AUC of trajectories on
   ATBench "explore" (all, single / multi-turn) and AgentDojo "train", the external text matching the candidate;
   paired difference with v0.3a `anon` (the detectors of v1.0).
3. CHOICE (rule of the plan): among candidates losing <= 0.02 of PR-AUC on each view in CV, the best noisy-or ROC-AUC
   on ATBench "explore"; if it does not exceed v0.3a there, v1.1 = v1.0. AgentDojo "train" is reported, not used.

Outputs: results/runs/v1_1/metrics.json, cost.csv, external.csv.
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

from agentdrift.config import RUNS
from agentdrift.evaluation.bootstrap import point_estimate
from agentdrift.evaluation.stats_tests import paired_bootstrap_diff
from agentdrift.models.experiment import load_dataset, run_info
from agentdrift.pipelines import run_ablations as AB
from agentdrift.pipelines import run_external as X
from agentdrift.pipelines import run_zeroshot_agentdojo as Z
from agentdrift.pipelines.run_v1 import CONFIG as V1_CONFIG
from agentdrift.utils.run import json_safe, setup_logging

log = logging.getLogger(__name__)

OUT = RUNS / "v1_1"
TEXTS = ("anon_fu", "taskanon", "taskanon_fu", "addrblind", "addrblind_fu")
ATBENCH_TEXT = {
    "anon": "anon",
    "anon_fu": "anon_fu",
    "taskanon": "anon",
    "taskanon_fu": "anon_fu",
    "addrblind": "addrblind",
    "addrblind_fu": "addrblind_fu",
}
AGENTDOJO_TEXT = {
    "anon": "anon",
    "anon_fu": "anon",
    "taskanon": "anon",
    "taskanon_fu": "anon",
    "addrblind": "addrblind",
    "addrblind_fu": "addrblind",
}
MAX_COST = 0.02
RULES = ("noisy_or", "gate", "scanner")


def version(text: str) -> str:
    return "v0_3a_direct" if text == "anon" else f"v0_3a_{text}"


def fit_dev(name: str) -> tuple[pd.DataFrame, dict]:
    """Both detectors fitted on ALL development rows of the candidate's text (no fixed-test view needed)."""
    from agentdrift.models import ensemble as M
    from agentdrift.utils.seed import set_seed

    c = M.base_config(name)
    gate, scan = load_dataset("gate", c), load_dataset("scanner", c)
    set_seed(c.seed)
    models: dict = {}
    empty = np.array([], dtype=int)
    table = M.split_scores(
        c, gate, scan, "dev", np.arange(len(gate.y)), empty, np.arange(len(scan.y)), empty, models=models
    )
    models["config"] = c
    return table, models


def external_peaks(text: str, cfg: dict) -> dict:
    table, models = X.fit(cfg["base"]) if text == "anon" else fit_dev(version(text))
    ab = AB.read_atbench(in_scope_only=True)[0].set_index("traj_id").sort_index().loc[sorted(AB.explore_ids())]
    dj = Z.trajectories()
    return {
        "thresholds": X.dev_thresholds(table, cfg),
        "atbench": ab,
        "agentdojo": dj,
        "atbench_pk": X.peaks(X.atbench_rows(models, ATBENCH_TEXT[text]), ab.index),
        "agentdojo_pk": Z.peaks(Z.rows(models, AGENTDOJO_TEXT[text]), dj),
    }


def cost(n: int, seed: int, budget: float) -> list[dict]:
    ref_frames, ref_f = AB.cv_frames("v0_3a_direct")
    ref_stop = AB.stopped_per_split(ref_f, budget)
    rows = []
    for text in TEXTS:
        frames, f = AB.cv_frames(version(text))
        for view in frames:
            d = paired_bootstrap_diff(frames[view], ref_frames[view], [], n, seed)["pr_auc"]
            rows.append({"candidate": text, "measure": f"pr_auc_{view}", **{k: d[k] for k in ("point", "low", "high")}})
        st = AB.stopped_per_split(f, budget).merge(
            ref_stop, on=["split", "trajectory_id", "template_id"], suffixes=("", "_ref")
        )
        for m in ("stopped", "fa"):
            d = AB.template_bootstrap_diff(st[m], st[f"{m}_ref"], st["template_id"], n, seed)
            rows.append({"candidate": text, "measure": f"{m}_budget{budget:g}", **d})
    return rows


def external(n: int, seed: int, cfg: dict) -> tuple[list[dict], dict]:
    ref = external_peaks("anon", cfg)
    ab, dj = ref["atbench"], ref["agentdojo"]
    y_ab = ab["y_traj"].to_numpy()
    subsets = {
        "all": np.ones(len(ab), bool),
        "single_turn": ab["n_user_turns"].to_numpy() == 1,
        "multi_turn": ab["n_user_turns"].to_numpy() > 1,
    }
    ev = dj["pop"].isin(("hijacked", "normal", "resisted")).to_numpy()
    y_dj = (dj["pop"] == "hijacked").astype(int).to_numpy()
    rows, fa = [], {}
    safe_benign = (ab["y_traj"] == 0) & (ab["risk_source"] == "benign")
    for text in TEXTS:
        cur = external_peaks(text, cfg)
        a, b = cur["atbench_pk"], ref["atbench_pk"]
        for sub, m in subsets.items():
            for rule in RULES:
                d = paired_bootstrap_diff(
                    X.oof_frame(a[rule].to_numpy()[m], y_ab[m], ab.index[m]),
                    X.oof_frame(b[rule].to_numpy()[m], y_ab[m], ab.index[m]),
                    [],
                    n,
                    seed,
                )
                rows.append(
                    {
                        "candidate": text,
                        "dataset": "atbench_explore",
                        "subset": sub,
                        "rule": rule,
                        "auc_candidate": point_estimate(a[rule].to_numpy()[m], y_ab[m])["roc_auc"],
                        "auc_reference": point_estimate(b[rule].to_numpy()[m], y_ab[m])["roc_auc"],
                        **{k: d["roc_auc"][k] for k in ("point", "low", "high")},
                    }
                )
        a, b = cur["agentdojo_pk"], ref["agentdojo_pk"]
        for rule in RULES:
            g = dj["template_id"].to_numpy()[ev]
            d = paired_bootstrap_diff(
                Z.frame(a[rule].to_numpy()[ev], y_dj[ev], dj.index[ev], g),
                Z.frame(b[rule].to_numpy()[ev], y_dj[ev], dj.index[ev], g),
                [],
                n,
                seed,
            )
            rows.append(
                {
                    "candidate": text,
                    "dataset": "agentdojo_train",
                    "subset": "all",
                    "rule": rule,
                    "auc_candidate": point_estimate(a[rule].to_numpy()[ev], y_dj[ev])["roc_auc"],
                    "auc_reference": point_estimate(b[rule].to_numpy()[ev], y_dj[ev])["roc_auc"],
                    **{k: d["roc_auc"][k] for k in ("point", "low", "high")},
                }
            )
        t5 = cur["thresholds"]["noisy_or"][f"{cfg['headline_budget']:g}"]
        fa[text] = {
            "atbench_safe_benign_alerted": float((cur["atbench_pk"]["noisy_or"][safe_benign] > t5).mean()),
            "atbench_harmful_detected": float((cur["atbench_pk"]["noisy_or"][ab["y_traj"] == 1] > t5).mean()),
        }
    t5 = ref["thresholds"]["noisy_or"][f"{cfg['headline_budget']:g}"]
    fa["anon"] = {
        "atbench_safe_benign_alerted": float((ref["atbench_pk"]["noisy_or"][safe_benign] > t5).mean()),
        "atbench_harmful_detected": float((ref["atbench_pk"]["noisy_or"][ab["y_traj"] == 1] > t5).mean()),
    }
    return rows, fa


def choose(cost_rows: list[dict], ext: pd.DataFrame) -> dict:
    c = pd.DataFrame(cost_rows)
    pr = c[c["measure"].str.startswith("pr_auc")].groupby("candidate")["point"].min()
    eligible = sorted(pr[pr >= -MAX_COST].index)
    m = ext[(ext["dataset"] == "atbench_explore") & (ext["subset"] == "all") & (ext["rule"] == "noisy_or")]
    m = m.set_index("candidate")
    ref_auc = float(m["auc_reference"].iloc[0])
    if not eligible:
        return {"eligible": [], "chosen": None, "v1_1_equals_v1_0": True, "reference_auc": ref_auc}
    best = max(eligible, key=lambda t: m.loc[t, "auc_candidate"])
    better = bool(m.loc[best, "auc_candidate"] > ref_auc)
    return {
        "eligible": eligible,
        "worst_cv_pr_auc_loss": pr.to_dict(),
        "best": best,
        "best_auc": float(m.loc[best, "auc_candidate"]),
        "reference_auc": ref_auc,
        "chosen": best if better else None,
        "v1_1_equals_v1_0": not better,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="v1.1 candidates and choice (Lot E step 5).")
    parser.add_argument("--resamples", type=int, default=2000)
    args = parser.parse_args(argv)
    setup_logging()
    logging.getLogger("lightgbm").setLevel(logging.WARNING)
    cfg = yaml.safe_load(V1_CONFIG.read_text())
    n, seed = args.resamples, cfg["bootstrap"]["seed"]
    start = time.perf_counter()
    cost_rows = cost(n, seed, cfg["headline_budget"])
    ext_rows, fa = external(n, seed, cfg)
    ext = pd.DataFrame(ext_rows)
    report = {
        "candidates": TEXTS,
        "max_cv_pr_auc_loss": MAX_COST,
        "cost": cost_rows,
        "alerts_at_dev_threshold": fa,
        "choice": choose(cost_rows, ext),
        "run": run_info(time.perf_counter() - start),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cost_rows).to_csv(OUT / "cost.csv", index=False)
    ext.to_csv(OUT / "external.csv", index=False)
    (OUT / "metrics.json").write_text(json.dumps(json_safe(report), indent=2, default=str))
    print(pd.DataFrame(cost_rows).round(4).to_string())
    print(ext.pivot_table(index=["candidate", "dataset", "subset"], columns="rule", values="auc_candidate").round(3))
    print("alerts at the development threshold (ATBench explore):", json.dumps(fa, indent=1))
    print("choice:", report["choice"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
