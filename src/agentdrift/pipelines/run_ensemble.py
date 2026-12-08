"""v0.4 scanner + gate ensemble at the first alert (Lot C step 3, KAN-24, H2).

    caffeinate -i python -m agentdrift.pipelines.run_ensemble [--bases v0_1_baseline ...] [--tables-only]

For each base version and evaluation mode (CV by template, leave one domain out), fits both base models per outer
split (`models/ensemble.base_scores`; cached in data/interim/ensemble/<base>__<evaluation>.parquet, not versioned:
an interrupted run resumes), then applies the rules with thresholds at the same false-alert budget per trajectory.

Check: the evaluated base scores must equal those of the base version's own run (same code, same seed); the
largest gap is written in metrics.json (`reproduction`).

Outputs:
    results/runs/v0_4_ensemble/<base>/<evaluation>/metrics.json   per rule and budget: first-alert summary with
                         95 % template-bootstrap CI, per split thresholds / stacker / training false-alert rate,
                         paired differences to each single system (Holm over the combinations), McNemar
    results/runs/comparisons/v0_4.csv                             one row per (base, evaluation, budget, rule)
    results/runs/v0_4_study/overlap.csv                           scanner-only / gate-only / both, by attack type
    figure c_v04_first_alert                                      base v0.3a, headline budget
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time

import pandas as pd

from agentdrift.config import CONFIGS, INTERIM, ROOT, RUNS
from agentdrift.evaluation import early
from agentdrift.models import ensemble as M
from agentdrift.models.experiment import run_info
from agentdrift.pipelines.run_baseline import COMPARISONS
from agentdrift.pipelines.run_sota import find_root, run_dir
from agentdrift.utils.run import json_safe, setup_logging

log = logging.getLogger(__name__)

CONFIG = CONFIGS / "models" / "v0_4_ensemble.yaml"
CACHE = INTERIM / "ensemble"
STUDY = RUNS / "v0_4_study"
COMBINATIONS = ("max", "noisy_or", "stack")
DIFF_STATS = ("stopped", "stopped_full", "stopped_partial", "stopped_delayed", "fa_rate")


def cached_base_scores(base: str, evaluation: str) -> pd.DataFrame:
    """Same cache as Lot D's score tables (`evaluation/scores.load_scores`, PLAN_DECISION step 0)."""
    from agentdrift.evaluation.scores import load_scores

    return load_scores(base, evaluation, root=CACHE)


def reproduction(base: str, evaluation: str, scores: pd.DataFrame) -> dict:
    """Largest |score gap| between the evaluated base scores and the base version's own out-of-fold predictions."""
    from dataclasses import replace

    cfg = replace(M.base_config(base), evaluation=evaluation)
    ev = scores[scores["part"] == "eval"]
    out = {}
    for view, col in (("gate", "p_gate"), ("scanner", "p_scan")):
        path = run_dir(cfg, view, find_root(cfg, view)) / "oof.parquet"
        if not path.exists():
            out[view] = None
            continue
        ref = pd.read_parquet(path)[["split", *M.KEYS, "score"]]
        m = ev[["split", *M.KEYS, col]].dropna().merge(ref, on=["split", *M.KEYS], how="inner")
        out[view] = {"rows": int(len(m)), "max_abs_diff": float((m[col] - m["score"]).abs().max())}
    return out


def summarise(
    cfg: M.EnsembleConfig, ev_rows: pd.DataFrame, outs: pd.DataFrame
) -> tuple[dict, list[dict], pd.DataFrame]:
    """Per budget: summary + CI of each rule, paired differences to the singles, McNemar; table rows; overlap."""
    traj = early.trajectory_table(ev_rows)
    res, rows, overlaps = {}, [], []
    nb, seed = cfg.bootstrap["n_resamples"], cfg.bootstrap["seed"]
    for b in cfg.budgets:
        systems = {
            r: outs[(outs["rule"] == r) & (outs["budget"] == b)].drop(columns=["rule", "budget", "split"])
            for r in cfg.rules
        }
        boots = early.trajectory_bootstrap(traj, systems, nb, seed)
        per_rule = {}
        for r in cfg.rules:
            s = early.summary(traj, systems[r])
            per_rule[r] = {"point": s, "ci": {k: early.ci(boots[r][k]) for k in early.BOOT_STATS}}
        diffs, pvals = {}, {}
        combos = [r for r in COMBINATIONS if r in cfg.rules]
        for r in combos:
            for single in M.SINGLES:
                d = {
                    k: {
                        "point": per_rule[r]["point"][k] - per_rule[single]["point"][k],
                        **early.ci(boots[r][k] - boots[single][k]),
                        "p_bootstrap": early.bootstrap_p(boots[r][k] - boots[single][k]),
                    }
                    for k in DIFF_STATS
                }
                d["mcnemar_stopped"] = early.mcnemar(
                    systems[r]["stopped"].reindex(traj.index), systems[single]["stopped"].reindex(traj.index)
                )
                diffs[f"{r}-{single}"] = d
                pvals[f"{r}-{single}"] = d["stopped"]["p_bootstrap"]
        holm = early.holm({k: v for k, v in pvals.items() if k.endswith("-gate")})
        holm |= early.holm({k: v for k, v in pvals.items() if k.endswith("-scanner")})
        for k, v in holm.items():
            diffs[k]["stopped"]["p_holm"] = v
        ov = early.overlap(traj, systems["scanner"], systems["gate"])
        overlaps.append(ov.assign(budget=b))
        res[f"{b:g}"] = {"rules": per_rule, "differences": diffs, "overlap": ov.to_dict("records")}
        for r in cfg.rules:
            p, c = per_rule[r]["point"], per_rule[r]["ci"]
            row = {"budget": b, "rule": r, **p}
            for k in early.BOOT_STATS:
                row[f"{k}_low"], row[f"{k}_high"] = c[k]["low"], c[k]["high"]
            for single in M.SINGLES:
                key = f"{r}-{single}"
                if key in diffs:
                    d = diffs[key]["stopped"]
                    row |= {
                        f"diff_vs_{single}": d["point"],
                        f"diff_vs_{single}_low": d["low"],
                        f"diff_vs_{single}_high": d["high"],
                        f"p_holm_vs_{single}": d.get("p_holm"),
                        f"diff_delayed_vs_{single}": diffs[key]["stopped_delayed"]["point"],
                        f"mcnemar_p_vs_{single}": diffs[key]["mcnemar_stopped"]["p_value"],
                    }
            rows.append(row)
    return res, rows, pd.concat(overlaps, ignore_index=True)


def run(cfg: M.EnsembleConfig, bases: list[str], tables_only: bool) -> pd.DataFrame:
    table, overlaps = [], []
    for base in bases:
        for ev in cfg.evaluations:
            out_dir = RUNS / cfg.version / base / ev
            if tables_only and (out_dir / "metrics.json").exists():
                m = json.loads((out_dir / "metrics.json").read_text())
                rows, ov = m["table"], pd.DataFrame(m["overlap_table"])
            else:
                start = time.perf_counter()
                scores = cached_base_scores(base, ev)
                ev_rows, infos, outs = M.evaluate(scores, cfg)
                res, rows, ov = summarise(cfg, ev_rows, outs)
                out_dir.mkdir(parents=True, exist_ok=True)
                ev_rows.to_parquet(out_dir / "oof.parquet", index=False)
                m = {
                    "version": cfg.version,
                    "base": base,
                    "evaluation": ev,
                    "config": cfg.__dict__,
                    "reproduction": reproduction(base, ev, scores),
                    "splits": infos,
                    "budgets": res,
                    "table": rows,
                    "overlap_table": ov.to_dict("records"),
                    "run": run_info(time.perf_counter() - start),
                }
                (out_dir / "metrics.json").write_text(json.dumps(json_safe(m), indent=2))
                log.info("%s %s: reproduction %s", base, ev, m["reproduction"])
            table += [{"base": base, "evaluation": ev, **r} for r in rows]
            overlaps.append(ov.assign(base=base, evaluation=ev))
    t = pd.DataFrame(table)
    COMPARISONS.mkdir(parents=True, exist_ok=True)
    t.to_csv(COMPARISONS / "v0_4.csv", index=False)
    STUDY.mkdir(parents=True, exist_ok=True)
    pd.concat(overlaps, ignore_index=True).to_csv(STUDY / "overlap.csv", index=False)
    return t


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="v0.4 scanner + gate ensemble at the first alert (H2).")
    parser.add_argument("--bases", nargs="+", help="base versions (default: the config's)")
    parser.add_argument("--tables-only", action="store_true", help="no run: tables and figure from metrics.json")
    args = parser.parse_args(argv)
    setup_logging()
    logging.getLogger("lightgbm").setLevel(logging.WARNING)
    cfg = M.EnsembleConfig.from_yaml(CONFIG)
    bases = list(args.bases or cfg.bases)
    t = run(cfg, bases, args.tables_only)
    cols = [
        "base",
        "evaluation",
        "budget",
        "rule",
        "stopped",
        "stopped_low",
        "stopped_high",
        "stopped_full",
        "stopped_partial",
        "stopped_delayed",
        "anticipated_delayed",
        "fa_rate",
        "alert_rate_failed_attack",
        "diff_vs_gate",
        "diff_vs_gate_low",
        "diff_vs_gate_high",
        "p_holm_vs_gate",
    ]
    print(t[[c for c in cols if c in t]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    from agentdrift.viz import plots

    plots.setup()
    headline = bases[-1]
    plots.save(plots.plot_v04_first_alert(t, headline, cfg.headline_budget), "c_v04_first_alert")
    print(
        f"\nwritten: {(COMPARISONS / 'v0_4.csv').relative_to(ROOT)}, {STUDY.relative_to(ROOT)}/, "
        f"{(RUNS / cfg.version).relative_to(ROOT)}/, figure c_v04_first_alert ({headline})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
