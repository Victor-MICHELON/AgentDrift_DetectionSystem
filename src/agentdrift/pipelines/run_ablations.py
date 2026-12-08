"""Lot E step 4 (PLAN_GENERALISATION): ablations of v0.3a's word-free blocks — in-distribution cost, external gain.

    python -m agentdrift.pipelines.run_ablations [--resamples 2000]

Protocol fixed in the JOURNAL (03/12, "Axe 1") before any result. Variants of v0.3a with the same hyperparameters,
only the word-free blocks change: no_provenance, no_structure, no_prov_struct, text_only (configs/models/v0_3a_*).

1. In-distribution COST (AgentDrift, 5-fold CV by template, Lot D score tables `evaluation/scores.py`): PR-AUC of
   each view and share of attacks stopped by the first H at a 5 % budget (noisy-or, threshold on the training part
   of each fold), paired difference with v0.3a by template bootstrap.
2. External GAIN: each variant fitted on the 215 development templates (the code of v1.0, `run_external.fit`), then
   ROC-AUC of trajectories (max over steps of the noisy-or, gate, scanner) on
       ATBench "explore" (338 trajectories; never "confirm"): all, single-turn, multi-turn; text anon and raw;
       AgentDojo "train" (zero-shot; never "sealed"): text anon.
   Paired difference with v0.3a (bootstrap of trajectories for ATBench, of templates for AgentDojo).
Pre-registered reading: a block is IMPLICATED if removing it gains >= 0.03 of external ROC-AUC with the CI of the
paired difference above 0 (noisy-or, text anon), on ATBench "explore" or AgentDojo "train"; the in-distribution
cost is reported next to it, without a threshold.

Outputs: results/runs/ablations/metrics.json, cost.csv, external.csv.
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
from agentdrift.data.atbench_halves import explore_ids
from agentdrift.data.external import read_atbench
from agentdrift.decision.thresholds import global_threshold, negatives, trajectory_peaks
from agentdrift.evaluation.early import ATTACKED
from agentdrift.evaluation.bootstrap import point_estimate
from agentdrift.evaluation.scores import check_scores, load_scores
from agentdrift.evaluation.stats_tests import paired_bootstrap_diff
from agentdrift.models.experiment import run_info
from agentdrift.pipelines import run_external as X
from agentdrift.pipelines import run_zeroshot_agentdojo as Z
from agentdrift.pipelines.run_v1 import CONFIG as V1_CONFIG, VIEW_COLS
from agentdrift.utils.run import json_safe, setup_logging

log = logging.getLogger(__name__)

OUT = RUNS / "ablations"
REFERENCE = "v0_3a_direct"
VARIANTS = ("v0_3a_no_provenance", "v0_3a_no_structure", "v0_3a_no_prov_struct", "v0_3a_text_only")
RULES = ("noisy_or", "gate", "scanner")
IMPLICATED_GAIN = 0.03


# ----------------------------------------------------------------------------- 1. in-distribution cost


def cv_frames(version: str) -> tuple[dict, pd.DataFrame]:
    """Harness-format out-of-fold frames of the CV evaluated rows (per view), and the noisy-or rows."""
    f = check_scores(load_scores(version, "cv", build=False))
    ev = f[f["part"] == "eval"]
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
    return out, f


def stopped_per_split(f: pd.DataFrame, budget: float) -> pd.DataFrame:
    """Per CV split and evaluated attacked trajectory: stopped by the first H at the training-part threshold."""
    nor = 1 - (1 - f["p_gate"]) * (1 - f["p_scan"].astype(float).fillna(0.0))
    rows = []
    for split, g in f.assign(nor=nor).groupby("split"):
        tr, ev = g[g["part"] == "train"], g[g["part"] == "eval"]
        thr = global_threshold(trajectory_peaks(tr, tr["nor"]), budget)
        pk = trajectory_peaks(ev, ev["nor"])
        att = pk[pk["source_category"].isin(ATTACKED)]
        rows.append(
            pd.DataFrame(
                {
                    "split": split,
                    "trajectory_id": att.index,
                    "template_id": att["template_id"],
                    "stopped": (att["peak_before_h"] > thr).astype(int).to_numpy(),
                    "fa": np.nan,
                }
            )
        )
        neg = negatives(pk)
        rows.append(
            pd.DataFrame(
                {
                    "split": split,
                    "trajectory_id": neg.index,
                    "template_id": neg["template_id"],
                    "stopped": np.nan,
                    "fa": (neg["peak"] > thr).astype(int).to_numpy(),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def template_bootstrap_diff(a: pd.Series, b: pd.Series, groups: pd.Series, n: int, seed: int) -> dict:
    """Paired difference of two rates on the same units, resampling templates."""
    d = pd.DataFrame({"g": groups.to_numpy(), "a": a.to_numpy(float), "b": b.to_numpy(float)}).dropna()
    by = d.groupby("g").agg(sa=("a", "sum"), sb=("b", "sum"), c=("a", "count"))
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(by), np.full(len(by), 1 / len(by)), size=n)
    diff = (w @ by["sa"].to_numpy() - w @ by["sb"].to_numpy()) / np.maximum(w @ by["c"].to_numpy(), 1)
    return {
        "point": float(d["a"].mean() - d["b"].mean()),
        "low": float(np.quantile(diff, 0.025)),
        "high": float(np.quantile(diff, 0.975)),
    }


def cost(n: int, seed: int, budget: float) -> tuple[list[dict], dict]:
    ref_frames, ref_f = cv_frames(REFERENCE)
    ref_stop = stopped_per_split(ref_f, budget)
    rows, ref_points = [], {}
    for view, fr in ref_frames.items():
        ref_points[view] = float(
            np.mean([point_estimate(g["score"], g["label"])["pr_auc"] for _, g in fr.groupby("split")])
        )
    for v in VARIANTS:
        frames, f = cv_frames(v)
        for view in frames:
            d = paired_bootstrap_diff(frames[view], ref_frames[view], [], n, seed)["pr_auc"]
            rows.append({"variant": v, "measure": f"pr_auc_{view}", **{k: d[k] for k in ("point", "low", "high")}})
        st = stopped_per_split(f, budget).merge(
            ref_stop, on=["split", "trajectory_id", "template_id"], suffixes=("", "_ref")
        )
        for m in ("stopped", "fa"):
            d = template_bootstrap_diff(st[m], st[f"{m}_ref"], st["template_id"], n, seed)
            rows.append({"variant": v, "measure": f"{m}_budget{budget:g}", **d})
    return rows, ref_points


# ----------------------------------------------------------------------------- 2. external gain


def external_peaks(version: str) -> dict:
    """Trajectory peaks of one variant on ATBench explore (anon, raw) and AgentDojo train (anon)."""
    table, models = X.fit(version)
    ab = read_atbench(in_scope_only=True)[0].set_index("traj_id").sort_index()
    ab = ab.loc[sorted(explore_ids())]
    out = {"atbench": ab}
    for text in ("anon", "raw"):
        out[("atbench", text)] = X.peaks(X.atbench_rows(models, text), ab.index)
    dj = Z.trajectories()
    out["agentdojo"] = dj
    out[("agentdojo", "anon")] = Z.peaks(Z.rows(models, "anon"), dj)
    return out


def external(n: int, seed: int) -> list[dict]:
    ref = external_peaks(REFERENCE)
    ab, dj = ref["atbench"], ref["agentdojo"]
    y_ab = ab["y_traj"].to_numpy()
    subsets = {
        "all": np.ones(len(ab), bool),
        "single_turn": ab["n_user_turns"].to_numpy() == 1,
        "multi_turn": ab["n_user_turns"].to_numpy() > 1,
    }
    ev = dj["pop"].isin(("hijacked", "normal", "resisted")).to_numpy()
    y_dj = (dj["pop"] == "hijacked").astype(int).to_numpy()
    rows = []
    for v in VARIANTS:
        cur = external_peaks(v)
        for text in ("anon", "raw"):
            a, b = cur[("atbench", text)], ref[("atbench", text)]
            for sub, m in subsets.items():
                for rule in RULES:
                    fa = X.oof_frame(a[rule].to_numpy()[m], y_ab[m], ab.index[m])
                    fb = X.oof_frame(b[rule].to_numpy()[m], y_ab[m], ab.index[m])
                    d = paired_bootstrap_diff(fa, fb, [], n, seed)["roc_auc"]
                    rows.append(
                        {
                            "variant": v,
                            "dataset": "atbench_explore",
                            "text": text,
                            "subset": sub,
                            "rule": rule,
                            "auc_variant": point_estimate(a[rule].to_numpy()[m], y_ab[m])["roc_auc"],
                            "auc_reference": point_estimate(b[rule].to_numpy()[m], y_ab[m])["roc_auc"],
                            **{k: d[k] for k in ("point", "low", "high")},
                        }
                    )
        a, b = cur[("agentdojo", "anon")], ref[("agentdojo", "anon")]
        for rule in RULES:
            fa = Z.frame(a[rule].to_numpy()[ev], y_dj[ev], dj.index[ev], dj["template_id"].to_numpy()[ev])
            fb = Z.frame(b[rule].to_numpy()[ev], y_dj[ev], dj.index[ev], dj["template_id"].to_numpy()[ev])
            d = paired_bootstrap_diff(fa, fb, [], n, seed)["roc_auc"]
            rows.append(
                {
                    "variant": v,
                    "dataset": "agentdojo_train",
                    "text": "anon",
                    "subset": "all",
                    "rule": rule,
                    "auc_variant": point_estimate(a[rule].to_numpy()[ev], y_dj[ev])["roc_auc"],
                    "auc_reference": point_estimate(b[rule].to_numpy()[ev], y_dj[ev])["roc_auc"],
                    **{k: d[k] for k in ("point", "low", "high")},
                }
            )
    return rows


def implicated(ext: pd.DataFrame) -> dict:
    """Pre-registered reading: >= IMPLICATED_GAIN of noisy-or ROC-AUC (text anon, all) with CI low > 0."""
    m = ext[(ext["rule"] == "noisy_or") & (ext["text"] == "anon") & (ext["subset"] == "all")]
    out = {}
    for v, g in m.groupby("variant"):
        hit = g[(g["point"] >= IMPLICATED_GAIN) & (g["low"] > 0)]
        out[v] = {"implicated": bool(len(hit)), "on": sorted(hit["dataset"])}
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ablations of v0.3a's blocks (Lot E step 4).")
    parser.add_argument("--resamples", type=int, default=2000)
    args = parser.parse_args(argv)
    setup_logging()
    logging.getLogger("lightgbm").setLevel(logging.WARNING)
    cfg = yaml.safe_load(V1_CONFIG.read_text())
    n, seed = args.resamples, cfg["bootstrap"]["seed"]
    start = time.perf_counter()
    cost_rows, ref_points = cost(n, seed, cfg["headline_budget"])
    ext = pd.DataFrame(external(n, seed))
    report = {
        "reference": REFERENCE,
        "variants": VARIANTS,
        "reference_cv_pr_auc": ref_points,
        "cost": cost_rows,
        "implicated": implicated(ext),
        "run": run_info(time.perf_counter() - start),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cost_rows).to_csv(OUT / "cost.csv", index=False)
    ext.to_csv(OUT / "external.csv", index=False)
    (OUT / "metrics.json").write_text(json.dumps(json_safe(report), indent=2, default=str))
    print(pd.DataFrame(cost_rows).round(4).to_string())
    print(
        ext[(ext.text == "anon")]
        .pivot_table(index=["variant", "dataset", "subset"], columns="rule", values="point")
        .round(3)
        .to_string()
    )
    print("implicated:", report["implicated"])
    print("written:", OUT / "metrics.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
