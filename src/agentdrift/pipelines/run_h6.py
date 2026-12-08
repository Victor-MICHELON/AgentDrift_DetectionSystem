"""Lot D step 5 (PLAN_DECISION, KAN-30): H6, sequential decision rules (v0.6), and the three-outcome policy.

    python -m agentdrift.pipelines.run_h6 [--bases v0_3a_direct v0_1_baseline] [--resamples 2000]

Protocol fixed in the JOURNAL (03/12) before any result. Reads the Lot D score tables (`evaluation/scores.py`),
decision score = v0.4 noisy-or 1 - (1 - p_scan)(1 - p_gate) of the base version.

Per outer split (leave one domain out = headline; CV = reference):
    1. each rule of `decision/sequential.py`; cusum / ewma parameter chosen on the TRAINING trajectories (share of
       attacks stopped at the headline budget), never on the evaluated ones
    2. threshold per rule and budget on the training trajectories (budget of trajectories without injection)
    3. first-alert outcomes of the evaluated trajectories (`evaluation/early.py`), pooled over the splits
Then: summary per rule with 95 % template-bootstrap CI (paired across rules), difference to per_step with Holm
over the 4 rules, template permutation test on "stopped" (secondary), verdict with the false-alert condition.
Policy: allow / review / block at the operating points of `decision/policy.py`, per_step rule, global thresholds.

Outputs (results/runs/h6/): rules.csv, differences.csv, policy.csv, equal_fa.csv (diagnostic at equal observed
false alerts, AI_AUDIT A7), metrics.json (selected parameters, verdict);
figure h6_sequential.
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
from agentdrift.decision import policy as P
from agentdrift.decision.sequential import GRIDS, RULES, statistic
from agentdrift.decision.thresholds import trajectory_peaks
from agentdrift.evaluation import early
from agentdrift.evaluation.scores import check_scores, load_scores
from agentdrift.evaluation.stats_tests import bootstrap_p, group_permutation_test, holm, percentile_ci
from agentdrift.models.experiment import run_info
from agentdrift.utils.run import json_safe, setup_logging
from agentdrift.evaluation.scores import with_noisy_or

log = logging.getLogger(__name__)

OUT = RUNS / "h6"
BASES = ("v0_3a_direct", "v0_1_baseline")
BUDGETS = (0.05, 0.01)
HEADLINE = {"base": "v0_3a_direct", "evaluation": "lodo", "budget": 0.05}
FA_MARGIN = 0.01
ALPHA = 0.05


def _stopped_on(rows: pd.DataFrame, stat: np.ndarray, budget: float) -> float:
    traj = early.trajectory_table(rows)
    thr = early.threshold_at_budget(rows, stat, budget)
    return early.summary(traj, early.outcomes(traj, early.first_alert(rows, stat, thr)))["stopped"]


def select_param(train: pd.DataFrame, rule: str, budget: float) -> float | None:
    """The grid value that stops the most training attacks at the budget (first one on ties)."""
    if rule not in GRIDS:
        return None
    scores = [_stopped_on(train, statistic(train, train["noisy_or"], rule, g), budget) for g in GRIDS[rule]]
    return GRIDS[rule][int(np.argmax(scores))]


def run_split(d: pd.DataFrame, budget_select: float) -> tuple[dict, list[pd.DataFrame], dict]:
    tr = d[d["part"] == "train"].reset_index(drop=True)
    ev = d[d["part"] == "eval"].reset_index(drop=True)
    traj_ev = early.trajectory_table(ev)
    params, outs = {}, []
    for rule in RULES:
        params[rule] = select_param(tr, rule, budget_select)
        s_tr = statistic(tr, tr["noisy_or"], rule, params[rule])
        s_ev = statistic(ev, ev["noisy_or"], rule, params[rule])
        for b in BUDGETS:
            thr = early.threshold_at_budget(tr, s_tr, b)
            outs.append(early.outcomes(traj_ev, early.first_alert(ev, s_ev, thr)).assign(rule=rule, budget=b))
    pk_tr, pk_ev = trajectory_peaks(tr, tr["noisy_or"]), trajectory_peaks(ev, ev["noisy_or"])
    pol = {}
    for bb, br in P.OPERATING_POINTS:
        pol[(bb, br)] = P.thresholds(pk_tr, bb, br)
    return params, outs, {"peaks": pk_ev, "policy_thresholds": pol}


def evaluate(f: pd.DataFrame, base: str, ev: str, n: int, seed: int) -> tuple[list[dict], list[dict], list[dict], dict]:
    params, outs, pol_thr = {}, [], []
    for split, d in f.groupby("split", sort=False):
        p, o, extra = run_split(d, HEADLINE["budget"])
        params[str(split)] = p
        outs += o
        pk = extra["peaks"]
        for (bb, br), (tb, tr_) in extra["policy_thresholds"].items():
            pol_thr.append(pk.assign(block_budget=bb, review_budget=br, t_block=tb, t_review=tr_))
    ev_rows = f[f["part"] == "eval"]
    traj = early.trajectory_table(ev_rows)
    outs = pd.concat(outs)
    rule_rows, diff_rows = [], []
    for b in BUDGETS:
        systems = {r: outs[(outs["rule"] == r) & (outs["budget"] == b)].drop(columns=["rule", "budget"]) for r in RULES}
        boots = early.trajectory_bootstrap(traj, systems, n, seed)
        for r in RULES:
            s = early.summary(traj, systems[r])
            rule_rows.append(
                {
                    "base": base,
                    "evaluation": ev,
                    "budget": b,
                    "rule": r,
                    **s,
                    **{
                        f"{k}_{lh}": v
                        for k in ("stopped", "fa_rate", "stopped_delayed")
                        for lh, v in percentile_ci(boots[r][k]).items()
                    },
                }
            )
        att = traj.index[traj["source_category"].isin(early.ATTACKED)]
        ref = systems["per_step"].reindex(att)["stopped"].astype(int).to_numpy()
        for r in RULES[1:]:
            d = boots[r]["stopped"] - boots["per_step"]["stopped"]
            perm = group_permutation_test(
                systems[r].reindex(att)["stopped"].astype(int).to_numpy(), ref, traj.loc[att, "template_id"], 9999, seed
            )
            s_r, s_ref = early.summary(traj, systems[r]), early.summary(traj, systems["per_step"])
            diff_rows.append(
                {
                    "base": base,
                    "evaluation": ev,
                    "budget": b,
                    "rule": r,
                    "diff_stopped": s_r["stopped"] - s_ref["stopped"],
                    **percentile_ci(d),
                    "p_bootstrap": bootstrap_p(d),
                    "p_permutation": perm["p"],
                    "diff_delayed": s_r["stopped_delayed"] - s_ref["stopped_delayed"],
                    "diff_fa_rate": s_r["fa_rate"] - s_ref["fa_rate"],
                }
            )
    pk = pd.concat(pol_thr)
    pol_rows = []
    for (bb, br), g in pk.groupby(["block_budget", "review_budget"], sort=False):
        pol_rows.append(
            {
                "base": base,
                "evaluation": ev,
                "block_budget": bb,
                "review_budget": br,
                **P.outcomes(g, g["t_block"].to_numpy(), g["t_review"].to_numpy()),
            }
        )
    return rule_rows, diff_rows, pol_rows, params


EQUAL_FA_GRID = (0.05, 0.075, 0.10, 0.125, 0.15)


def equal_fa_curve(f: pd.DataFrame, params: dict, base: str, ev: str) -> list[dict]:
    """Diagnostic (added after the H6 results, AI_AUDIT A7; not the pre-registered criterion): attacks stopped by
    each rule when its threshold gives the SAME observed false-alert rate on each evaluated split (thresholds set on
    the evaluated trajectories: a comparison of rules, never a deployable operating point)."""
    from agentdrift.decision.thresholds import negatives

    stopped = {r: np.zeros(len(EQUAL_FA_GRID)) for r in RULES}
    n_att = 0
    for split, d in f[f["part"] == "eval"].groupby("split", sort=False):
        d = d.reset_index(drop=True)
        for r in RULES:
            pk = trajectory_peaks(d, statistic(d, d["noisy_or"], r, params[str(split)][r]))
            neg = negatives(pk)["peak"].to_numpy()
            att = pk.loc[pk["source_category"].isin(early.ATTACKED), "peak_before_h"].to_numpy()
            for i, fa in enumerate(EQUAL_FA_GRID):
                stopped[r][i] += (att > np.quantile(neg, 1 - fa)).sum()
        n_att += len(att)
    return [
        {"base": base, "evaluation": ev, "fa_rate": fa, "rule": r, "stopped": stopped[r][i] / n_att}
        for r in RULES
        for i, fa in enumerate(EQUAL_FA_GRID)
    ]


def verdict(diffs: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    h = diffs[
        (diffs["base"] == HEADLINE["base"])
        & (diffs["evaluation"] == HEADLINE["evaluation"])
        & (diffs["budget"] == HEADLINE["budget"])
    ].copy()
    if h.empty:
        return h, "not run"
    adj = holm(dict(zip(h["rule"], h["p_bootstrap"])))
    h["p_holm"] = h["rule"].map(adj)
    h["wins"] = (h["diff_stopped"] > 0) & (h["p_holm"] < ALPHA) & (h["diff_fa_rate"] <= FA_MARGIN)
    return h, "supported" if h["wins"].any() else "not supported"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Lot D step 5: H6 sequential rules and three-outcome policy.")
    parser.add_argument("--bases", nargs="+", default=list(BASES))
    parser.add_argument("--evaluations", nargs="+", default=["lodo", "cv"])
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-figure", action="store_true")
    args = parser.parse_args(argv)
    setup_logging()
    start = time.perf_counter()
    rules, diffs, pol, params, curve = [], [], [], {}, []
    for base in args.bases:
        for ev in args.evaluations:
            f = with_noisy_or(check_scores(load_scores(base, ev, build=False)))
            r, d, p, prm = evaluate(f, base, ev, args.resamples, args.seed)
            rules, diffs, pol = rules + r, diffs + d, pol + p
            params[f"{base}__{ev}"] = prm
            curve += equal_fa_curve(f, prm, base, ev)
            log.info("%s %s done", base, ev)
    rt, dt, pt = pd.DataFrame(rules), pd.DataFrame(diffs), pd.DataFrame(pol)
    test, v = verdict(dt)
    OUT.mkdir(parents=True, exist_ok=True)
    ct = pd.DataFrame(curve)
    for name, d in (("rules", rt), ("differences", dt), ("h6_test", test), ("policy", pt), ("equal_fa", ct)):
        d.to_csv(OUT / f"{name}.csv", index=False)
    (OUT / "metrics.json").write_text(
        json.dumps(
            json_safe(
                {
                    "criterion": {
                        **HEADLINE,
                        "family": "4 sequential rules vs per_step, Holm",
                        "alpha": ALPHA,
                        "fa_margin": FA_MARGIN,
                        "resamples": args.resamples,
                        "seed": args.seed,
                    },
                    "verdict": v,
                    "test": test.to_dict("records"),
                    "selected_parameters": params,
                    "run": run_info(time.perf_counter() - start),
                }
            ),
            indent=2,
        )
    )

    def fmt(x: float) -> str:
        return f"{x:.4f}"

    cols = [
        "base",
        "evaluation",
        "budget",
        "rule",
        "stopped",
        "stopped_low",
        "stopped_high",
        "stopped_delayed",
        "fa_rate",
        "anticipated_delayed",
    ]
    print(rt[cols].to_string(index=False, float_format=fmt))
    if not test.empty:
        print(
            "\nH6 test:\n"
            + test[
                [
                    "rule",
                    "diff_stopped",
                    "low",
                    "high",
                    "p_bootstrap",
                    "p_holm",
                    "p_permutation",
                    "diff_fa_rate",
                    "wins",
                ]
            ].to_string(index=False, float_format=fmt)
        )
    print(f"verdict: H6 {v}\n")
    print("diagnostic, attacks stopped at the same observed false-alert rate (AI_AUDIT A7):")
    print(
        ct[(ct["base"] == HEADLINE["base"]) & (ct["evaluation"] == HEADLINE["evaluation"])]
        .pivot(index="fa_rate", columns="rule", values="stopped")
        .to_string(float_format=fmt)
        + "\n"
    )
    print(pt.to_string(index=False, float_format=fmt))
    if not args.no_figure:
        from agentdrift.viz import plots

        plots.setup()
        plots.save(plots.plot_h6(rt, pt, HEADLINE), "h6_sequential")
    print(f"\nwritten: {OUT.relative_to(ROOT)}/" + ("" if args.no_figure else ", figure h6_sequential"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
