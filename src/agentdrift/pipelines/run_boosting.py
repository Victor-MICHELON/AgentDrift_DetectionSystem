"""v0.3 boosting (Lot C step 2, KAN-23, H4): run v0.3a / v0.3b in CV and leave one domain out, compare with v0.1.

    caffeinate -i python -m agentdrift.pipelines.run_boosting [--only v0_3b_stacked ...] [--masked v0_3b_stacked]
                                                              [--tables-only]

Runs each config of CONFIG_NAMES on both views and both evaluation modes (a run whose metrics.json exists is
skipped: the pipeline resumes after an interruption). `--masked <version>` also runs that version on masked text
(`<version>_masked`). Reference v0.1 from results/runs or data/interim/reference_runs (`run_sota`).

Outputs:
    results/runs/comparisons/v0_3.csv       headline metrics with 95 % CI, paired difference to v0.1
    results/runs/v0_3_study/subgroups.csv   recall by attack type / alert rate by negative class at the transferred
                                            1 % thresholds
    results/runs/v0_3_study/recall_same_fpr.csv  DIAGNOSTIC (H4): recall by attack type at 1 % FPR with the threshold
                                            set on the negatives of each evaluated split (separates ranking from
                                            threshold transfer, as in H1; not deployable)
    results/runs/v0_3_study/selected.csv    what each outer split chose (C, trees, gain share by block)
    v0.2 is read from its metrics.json only (its out-of-fold predictions are not on disk): no paired difference.
    figure c_v03_comparison
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import replace

import numpy as np
import pandas as pd

from agentdrift.config import CONFIGS, ROOT, RUNS
from agentdrift.models.experiment import ExperimentConfig, run_experiment
from agentdrift.pipelines.run_baseline import COMPARISONS, _show, comparison_rows
from agentdrift.pipelines.run_sota import EVALUATIONS, VIEWS, ensure_references, find_root, load_run, subgroup_table
from agentdrift.splits.grouped import load_folds

log = logging.getLogger(__name__)

CONFIG_NAMES = ("v0_3b_stacked", "v0_3b_stacked_domain", "v0_3a_direct")
REFERENCE = "v0_1_baseline"
OUT = RUNS / "v0_3_study"


def config(name: str, masked: bool = False) -> ExperimentConfig:
    c = ExperimentConfig.from_yaml(CONFIGS / "models" / f"{name.removesuffix('_masked')}.yaml")
    return replace(c, version=f"{c.version}_masked", text="masked") if masked or name.endswith("_masked") else c


def run_all(names: list[str]) -> None:
    for name in names:
        cfg = config(name)
        for ev in EVALUATIONS:
            c = replace(cfg, evaluation=ev)
            todo = [v for v in VIEWS if not (c.output_dir(v) / "metrics.json").exists()]
            if todo:
                log.info("running %s %s on %s", c.version, ev, todo)
                run_experiment(c, views=todo)


def recall_same_fpr(entries, fpr: float = 0.01) -> pd.DataFrame:
    """Recall at `fpr` with the threshold set on the negatives of each evaluated split, by attack type (diagnostic,
    reads the evaluated labels: never a deployable number)."""
    src = load_folds().set_index("traj_id")["source_category"]
    rows = []
    for report, oof in entries:
        o = oof.assign(cat=oof["trajectory_id"].map(src))
        acc: dict[str, list[float]] = {k: [] for k in ("all", "full", "partial", "delayed")}
        for _, d in o.groupby("split"):
            neg = np.sort(d.loc[d["label"] == 0, "score"].to_numpy())[::-1]
            thr = neg[min(int(fpr * len(neg)), len(neg) - 1)]
            pos = d[d["label"] == 1]
            acc["all"].append(float((pos["score"] > thr).mean()))
            for c in ("full", "partial", "delayed"):
                q = pos[pos["cat"] == f"attacked_{c}"]
                if len(q):
                    acc[c].append(float((q["score"] > thr).mean()))
        rows.append({"version": report["version"], "view": report["view"], "evaluation": report["evaluation"],
                     **{f"recall_same_fpr_{k}": float(np.mean(v)) if v else None for k, v in acc.items()}})
    return pd.DataFrame(rows)


def selected_table(entries) -> pd.DataFrame:
    rows = []
    for report, _ in entries:
        for f in report["folds"]:
            s = f.get("selected") or {}
            row = {"version": report["version"], "view": report["view"], "evaluation": report["evaluation"],
                   "split": f["split"], "pr_auc": f["pr_auc"], "seconds": f["seconds"]}
            for k in ("C", "n_trees", "text_inner_pr_auc", "stack_inner_pr_auc", "inner_pr_auc"):
                if k in s:
                    row[k] = s[k]
            for b, g in (s.get("gain_share_by_block") or {}).items():
                row[f"gain_{b}"] = g
            rows.append(row)
    return pd.DataFrame(rows)


def v02_rows() -> pd.DataFrame:
    rows = []
    for view in VIEWS:
        for ev in EVALUATIONS:
            p = RUNS / "v0_2_automl" / (view if ev == "cv" else f"{view}_{ev}") / "metrics.json"
            if p.exists():
                m = json.loads(p.read_text())
                rows.append({"version": "v0_2_automl", "view": view, "evaluation": ev,
                             **{k: m["estimate"][k]["point"] for k in ("pr_auc", "roc_auc", "recall@fpr0.01")},
                             "pr_auc_low": m["estimate"]["pr_auc"]["low"], "pr_auc_high": m["estimate"]["pr_auc"]["high"]})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="v0.3 boosting against v0.1 (and v0.2 read from disk).")
    parser.add_argument("--only", nargs="+", choices=CONFIG_NAMES, help="configs to run (default: all)")
    parser.add_argument("--masked", nargs="+", choices=CONFIG_NAMES, default=[], help="also run these on masked text")
    parser.add_argument("--tables-only", action="store_true", help="no run: tables and figure from disk")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("lightgbm").setLevel(logging.WARNING)

    names = list(args.only or CONFIG_NAMES) + [f"{n}_masked" for n in args.masked]
    if not args.tables_only:
        run_all(names)
    ensure_references()

    ref = ExperimentConfig.from_yaml(CONFIGS / "models" / f"{REFERENCE}.yaml")
    entries = [load_run(replace(ref, evaluation=ev), v, find_root(replace(ref, evaluation=ev), v))
               for ev in EVALUATIONS for v in VIEWS]
    done = [n for n in (*CONFIG_NAMES, *[f"{m}_masked" for m in CONFIG_NAMES])
            if all((replace(config(n), evaluation=ev).output_dir(v) / "metrics.json").exists()
                   for ev in EVALUATIONS for v in VIEWS)]
    for n in done:
        c = config(n)
        entries += [load_run(replace(c, evaluation=ev), v, RUNS) for ev in EVALUATIONS for v in VIEWS]
    reference_oof = {(r["view"], r["evaluation"]): oof for r, oof in entries if r["version"] == REFERENCE}

    table = comparison_rows(entries, REFERENCE, reference_oof)
    COMPARISONS.mkdir(parents=True, exist_ok=True)
    table.to_csv(COMPARISONS / "v0_3.csv", index=False)
    OUT.mkdir(parents=True, exist_ok=True)
    tables = {"subgroups": subgroup_table(entries), "recall_same_fpr": recall_same_fpr(entries),
              "selected": selected_table(entries), "v0_2_from_disk": v02_rows()}
    for name, t in tables.items():
        t.to_csv(OUT / f"{name}.csv", index=False)
    print(_show(table))
    print(tables["recall_same_fpr"].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(tables["v0_2_from_disk"].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    from agentdrift.viz import plots
    plots.setup()
    plots.save(plots.plot_v03_comparison(table, tables["recall_same_fpr"], tables["v0_2_from_disk"]), "c_v03_comparison")
    print(f"\nwritten: {(COMPARISONS / 'v0_3.csv').relative_to(ROOT)}, {OUT.relative_to(ROOT)}/, figure c_v03_comparison")
    return 0


if __name__ == "__main__":
    sys.exit(main())
