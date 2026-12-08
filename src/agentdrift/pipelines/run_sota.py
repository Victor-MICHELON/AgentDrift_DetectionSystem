"""SOTA benchmark (Lot C, step 1): public injection detectors without retraining, against v0.0 keywords and v0.1.

    python -m agentdrift.pipelines.run_sota [--detectors protectai_v2 deepset] [--tables-only]

1. scores every distinct just-arrived tool response of the DEVELOPMENT views (anonymised and masked text) once per
   detector, cached in data/processed/sota/ (`models/sota.py`); the fixed test set is never read;
2. runs each detector through the harness on both views, 5 folds by template and leave one domain out, on
   anonymised text (`sota_<detector>`) and masked text (`sota_<detector>_masked`);
3. reference runs v0.1 and the keyword rule (v0.0) on the same rows: taken from results/runs/ when their
   out-of-fold predictions exist, else rerun into data/interim/reference_runs/ (not versioned, so the versioned
   metrics of Lot B are left untouched);
4. writes results/runs/comparisons/sota.csv (paired differences to v0.1), results/runs/sota/subgroups.csv
   (recall by attack type, alert rate by negative class, at 1 % per-step FPR) and the figure c_sota_attack_types.
`--tables-only` skips steps 1-3 and rebuilds the tables and figure from the runs on disk.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

from agentdrift.config import CONFIGS, INTERIM, ROOT, RUNS
from agentdrift.features.views import read_view
from agentdrift.models import sota
from agentdrift.models.experiment import ExperimentConfig, run_experiment
from agentdrift.pipelines.run_baseline import COMPARISONS, _show, comparison_rows
from agentdrift.utils.run import setup_logging

log = logging.getLogger(__name__)

EVALUATIONS = ("cv", "lodo")
VIEWS = ("scanner", "gate")
TEXTS = ("anon", "masked")
REFERENCE = "v0_1_baseline"
REFERENCES = ("v0_1_baseline", "v0_0_keyword")
REFERENCE_ROOT = INTERIM / "reference_runs"
OUT = RUNS / "sota"
ATTACKS = ("attacked_full", "attacked_partial", "attacked_delayed")
NEGATIVES = ("benign", "hard_negative", "failed_attack")


def precompute(detectors: list[str]) -> None:
    for d in detectors:
        texts = pd.concat([read_view(v, text=t)[sota.FIELD[v]] for v in VIEWS for t in TEXTS]).drop_duplicates()
        log.info("%s: %d distinct tool responses", d, len(texts))
        sota.score_texts(d, texts.tolist())


def configs(detectors: list[str]) -> list[ExperimentConfig]:
    out = []
    for d in detectors:
        base = ExperimentConfig.from_yaml(CONFIGS / "models" / f"sota_{d}.yaml")
        out += [base, replace(base, version=f"{base.version}_masked", text="masked")]
    return out


def run_dir(cfg: ExperimentConfig, view: str, root: Path) -> Path:
    return cfg.output_dir(view, root)


def find_root(cfg: ExperimentConfig, view: str) -> Path:
    """results/runs when the run's out-of-fold predictions are there, else data/interim/reference_runs."""
    return RUNS if (run_dir(cfg, view, RUNS) / "oof.parquet").exists() else REFERENCE_ROOT


def ensure_references() -> None:
    """Rerun a reference version into data/interim/reference_runs when its out-of-fold predictions are on disk
    nowhere (same code, same seed: identical metrics, JOURNAL 27/11)."""
    for version in REFERENCES:
        cfg = ExperimentConfig.from_yaml(CONFIGS / "models" / f"{version}.yaml")
        for ev in EVALUATIONS:
            c = replace(cfg, evaluation=ev)
            missing = [v for v in VIEWS if not (run_dir(c, v, find_root(c, v)) / "oof.parquet").exists()]
            if missing:
                log.info("rerunning reference %s %s on %s into %s", version, ev, missing, REFERENCE_ROOT)
                run_experiment(c, views=missing, out_root=REFERENCE_ROOT)


def load_run(cfg: ExperimentConfig, view: str, root: Path) -> tuple[dict, pd.DataFrame]:
    d = run_dir(cfg, view, root)
    return json.loads((d / "metrics.json").read_text()), pd.read_parquet(d / "oof.parquet")


def subgroup_table(entries: list[tuple[dict, pd.DataFrame]], target: str = "fpr0.01") -> pd.DataFrame:
    rows = []
    for report, _ in entries:
        sg = report["subgroups"][target]
        row = {
            "version": report["version"],
            "text": report["data"]["text"],
            "view": report["view"],
            "evaluation": report["evaluation"],
            "fpr_observed": report["estimate"][f"fpr@{target}"]["point"],
        }
        for a in ATTACKS:
            row[f"recall_{a.removeprefix('attacked_')}"] = sg["recall_by_attack_type"].get(a, {}).get("recall")
        for n in NEGATIVES:
            row[f"alert_{n}"] = sg["alert_rate_by_class_of_negatives"].get(n, {}).get("alert_rate")
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SOTA detectors without retraining vs v0.0 keywords and v0.1.")
    parser.add_argument("--detectors", nargs="+", choices=sorted(sota.DETECTORS), default=sorted(sota.DETECTORS))
    parser.add_argument("--tables-only", action="store_true", help="rebuild tables and figure from runs on disk")
    args = parser.parse_args(argv)
    setup_logging()

    cfgs = configs(args.detectors)
    if not args.tables_only:
        precompute(args.detectors)
        for cfg in cfgs:
            for ev in EVALUATIONS:
                run_experiment(replace(cfg, evaluation=ev))
    ensure_references()

    entries = []
    for version in REFERENCES:
        cfg = ExperimentConfig.from_yaml(CONFIGS / "models" / f"{version}.yaml")
        for ev in EVALUATIONS:
            c = replace(cfg, evaluation=ev)
            entries += [load_run(c, v, find_root(c, v)) for v in VIEWS]
    entries += [load_run(replace(c, evaluation=ev), v, RUNS) for c in cfgs for ev in EVALUATIONS for v in VIEWS]
    reference_oof = {(r["view"], r["evaluation"]): oof for r, oof in entries if r["version"] == REFERENCE}

    table = comparison_rows(entries, REFERENCE, reference_oof)
    COMPARISONS.mkdir(parents=True, exist_ok=True)
    table.to_csv(COMPARISONS / "sota.csv", index=False)
    OUT.mkdir(parents=True, exist_ok=True)
    sub = subgroup_table(entries)
    sub.to_csv(OUT / "subgroups.csv", index=False)
    print(_show(table))
    print(sub.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    from agentdrift.viz import plots

    plots.setup()
    plots.save(plots.plot_attack_type_recall(sub[sub["text"] == "anon"]), "c_sota_attack_types")
    print(
        f"\nwritten: {(COMPARISONS / 'sota.csv').relative_to(ROOT)}, {(OUT / 'subgroups.csv').relative_to(ROOT)}, "
        "figure c_sota_attack_types"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
