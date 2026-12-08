"""Lot D step 4 (PLAN_DECISION, KAN-32): H5, threshold transfer to an unseen domain, and deployable corrections.

    python -m agentdrift.pipelines.run_h5 [--bases v0_3a_direct v0_1_baseline] [--resamples 2000] [--reps 20]

Protocol fixed in the JOURNAL (03/12) before any result; prompt in PROMPT_LOG P3. Reads the Lot D score tables
(`evaluation/scores.py`), leave one domain out (each split is a domain never seen in training) and CV (reference).

1. per_step.csv      FPR observed per step for a 1 % / 0.2 % target (scanner, gate), threshold on the training
                     negatives, 95 % template-bootstrap CI with the threshold re-set in every draw
2. transfer.csv      per left-out domain and rule (noisy_or, gate, scanner) and budget (5 %, 1 %): share of
                     trajectories without injection alerted and share of attacks stopped by the first H with the
                     GLOBAL threshold; CI and p-value of (observed - budget) with re-set thresholds
3. h5_test.csv       the pre-registered test: v0.4 noisy-or on v0.3a, budget 5 %, Holm over the 5 domains
4. corrections.csv   global / conservative / shadow (unlabeled 5 % attacks, labeled) for k in K / oracle, on the
                     evaluated half of each domain (template-disjoint from the observation half), REPS random halves
   corrections_summary.csv  mean over halves and domains, worst domain
Figure h5_threshold_transfer.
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
from agentdrift.decision import thresholds as TH
from agentdrift.evaluation.scores import check_scores, load_scores
from agentdrift.evaluation.stats_tests import bootstrap_p, holm, percentile_ci, threshold_refit_bootstrap
from agentdrift.models.experiment import run_info
from agentdrift.utils.run import json_safe, setup_logging
from agentdrift.evaluation.scores import with_noisy_or

log = logging.getLogger(__name__)

OUT = RUNS / "h5"
BASES = ("v0_3a_direct", "v0_1_baseline")
RULES = {"noisy_or": "noisy_or", "gate": "p_gate", "scanner": "p_scan"}
BUDGETS = (0.05, 0.01)
STEP_TARGETS = (0.01, 0.002)
K = (10, 25, 50, 100, 200)
CONTAMINATION = 0.05
HEADLINE = {"base": "v0_3a_direct", "rule": "noisy_or", "budget": 0.05}
ALPHA = 0.05


def per_step(f: pd.DataFrame, base: str, ev: str, n: int, seed: int) -> list[dict]:
    rows = []
    for split, d in f.groupby("split", sort=False):
        for view in ("scanner", "gate"):
            for fpr in STEP_TARGETS:
                r = threshold_refit_bootstrap(d, view, fpr, n, seed, refit=True)
                p = r.attrs["point"]
                rows.append(
                    {
                        "base": base,
                        "evaluation": ev,
                        "split": str(split),
                        "view": view,
                        "target": fpr,
                        "fpr": p["fpr"],
                        **{f"fpr_{k}": v for k, v in percentile_ci(r["fpr"]).items()},
                        "recall": p["recall"],
                        **{f"recall_{k}": v for k, v in percentile_ci(r["recall"]).items()},
                        "ratio": p["fpr"] / fpr,
                        "p_vs_target": bootstrap_p(r["fpr"] - fpr),
                    }
                )
    return rows


def peaks(f: pd.DataFrame) -> dict:
    """{(split, part, rule): trajectory peaks}."""
    out = {}
    for split, d in f.groupby("split", sort=False):
        for part in ("train", "eval"):
            p = d[d["part"] == part]
            for rule, col in RULES.items():
                out[(str(split), part, rule)] = TH.trajectory_peaks(p, p[col])
    return out


def transfer(pk: dict, base: str, ev: str, n: int, seed: int) -> list[dict]:
    rows = []
    for split in dict.fromkeys(s for s, _, _ in pk):
        for rule in RULES:
            tr, te = pk[(split, "train", rule)], pk[(split, "eval", rule)]
            for b in BUDGETS:
                r = TH.transfer_bootstrap(tr, te, b, n, seed, refit=True)
                p = r.attrs["point"]
                rows.append(
                    {
                        "base": base,
                        "evaluation": ev,
                        "split": split,
                        "rule": rule,
                        "budget": b,
                        "fa_rate": p["fa_rate"],
                        **{f"fa_{k}": v for k, v in percentile_ci(r["fa_rate"]).items()},
                        "stopped": p["stopped"],
                        **{f"stopped_{k}": v for k, v in percentile_ci(r["stopped"]).items()},
                        "alert_rate_failed_attack": p["alert_rate_failed_attack"],
                        "threshold": p["threshold"],
                        "ratio": p["fa_rate"] / b,
                        "p_vs_budget": bootstrap_p(r["fa_rate"] - b),
                    }
                )
    return rows


def h5_test(t: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    h = t[
        (t["base"] == HEADLINE["base"])
        & (t["rule"] == HEADLINE["rule"])
        & (t["budget"] == HEADLINE["budget"])
        & (t["evaluation"] == "lodo")
    ].copy()
    if h.empty:
        return h, "not run"
    adj = holm(dict(zip(h["split"], h["p_vs_budget"])))
    h["p_holm"] = h["split"].map(adj)
    h["significant"] = h["p_holm"] < ALPHA
    n = int(h["significant"].sum())
    verdict = "supported" if n >= 2 else "not supported" if n == 0 else "inconclusive"
    return h, verdict


def corrections(pk: dict, base: str, reps: int, seed: int) -> list[dict]:
    rows = []
    rng = np.random.default_rng(seed)
    for split in dict.fromkeys(s for s, _, _ in pk):
        for rule in ("noisy_or",):
            tr, te = pk[(split, "train", rule)], pk[(split, "eval", rule)]
            for b in BUDGETS:
                fixed = {"global": TH.global_threshold(tr, b), "conservative": TH.conservative_threshold(tr, b)}
                for rep in range(reps):
                    obs, held = TH.template_halves(te, rng)
                    thr = dict(fixed, oracle=TH.budget_threshold(TH.negatives(held)["peak"], b))
                    for k in K:
                        thr[f"shadow_unlabeled_{k}"] = TH.shadow_threshold(
                            TH.shadow_sample(obs, k, CONTAMINATION, rng), b
                        )
                        thr[f"shadow_labeled_{k}"] = TH.shadow_threshold(TH.shadow_sample(obs, k, 0.0, rng), b)
                    for name, th in thr.items():
                        strategy, _, k = name.rpartition("_") if name.startswith("shadow") else (name, "", "")
                        rows.append(
                            {
                                "base": base,
                                "split": split,
                                "rule": rule,
                                "budget": b,
                                "rep": rep,
                                "strategy": strategy,
                                "k": int(k) if k else np.nan,
                                **TH.rates(held, th),
                            }
                        )
    return rows


def summarise_corrections(c: pd.DataFrame) -> pd.DataFrame:
    keys = ["base", "rule", "budget", "strategy", "k"]
    per_dom = c.groupby([*keys, "split"], dropna=False)[["fa_rate", "stopped"]].mean().reset_index()
    per_dom["abs_gap"] = (per_dom["fa_rate"] - per_dom["budget"]).abs()
    s = (
        per_dom.groupby(keys, dropna=False)
        .agg(
            fa_rate=("fa_rate", "mean"),
            fa_worst_domain=("fa_rate", "max"),
            mean_abs_gap=("abs_gap", "mean"),
            stopped=("stopped", "mean"),
            stopped_worst_domain=("stopped", "min"),
        )
        .reset_index()
    )
    spread = c.groupby(keys, dropna=False)["fa_rate"].quantile(0.9).rename("fa_p90_over_halves").reset_index()
    return s.merge(spread, on=keys, how="left")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Lot D step 4: H5, threshold transfer and corrections.")
    parser.add_argument("--bases", nargs="+", default=list(BASES))
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-figure", action="store_true")
    args = parser.parse_args(argv)
    setup_logging()
    start = time.perf_counter()
    steps, trans, corr = [], [], []
    for base in args.bases:
        for ev in ("lodo", "cv"):
            f = with_noisy_or(check_scores(load_scores(base, ev, build=False)))
            pk = peaks(f)
            steps += per_step(f, base, ev, args.resamples, args.seed)
            trans += transfer(pk, base, ev, args.resamples, args.seed)
            if ev == "lodo":
                corr += corrections(pk, base, args.reps, args.seed)
            log.info("%s %s done", base, ev)
    st, tt, ct = pd.DataFrame(steps), pd.DataFrame(trans), pd.DataFrame(corr)
    test, verdict = h5_test(tt)
    cs = summarise_corrections(ct)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, d in (
        ("per_step", st),
        ("transfer", tt),
        ("h5_test", test),
        ("corrections", ct),
        ("corrections_summary", cs),
    ):
        d.to_csv(OUT / f"{name}.csv", index=False)
    (OUT / "metrics.json").write_text(
        json.dumps(
            json_safe(
                {
                    "criterion": {
                        **HEADLINE,
                        "evaluation": "lodo",
                        "family": "5 left-out domains, Holm",
                        "alpha": ALPHA,
                        "supported_if": ">= 2 domains significant",
                        "resamples": args.resamples,
                        "seed": args.seed,
                    },
                    "verdict": verdict,
                    "test": test.to_dict("records"),
                    "run": run_info(time.perf_counter() - start),
                }
            ),
            indent=2,
        )
    )

    def fmt(v: float) -> str:
        return f"{v:.4f}"

    print("H5 test (v0.4 noisy-or on v0.3a, budget 5 %, leave one domain out):")
    if not test.empty:
        print(
            test[
                ["split", "fa_rate", "fa_low", "fa_high", "stopped", "p_vs_budget", "p_holm", "significant"]
            ].to_string(index=False, float_format=fmt)
        )
    print(f"verdict: H5 {verdict}\n")
    print(cs[cs["budget"] == 0.05].to_string(index=False, float_format=fmt))
    if not args.no_figure:
        from agentdrift.viz import plots

        plots.setup()
        plots.save(plots.plot_h5(tt, cs, HEADLINE), "h5_threshold_transfer")
    print(f"\nwritten: {OUT.relative_to(ROOT)}/" + ("" if args.no_figure else ", figure h5_threshold_transfer"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
