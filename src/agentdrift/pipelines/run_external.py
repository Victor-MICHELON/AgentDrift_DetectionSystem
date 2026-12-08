"""Lot D step 7b (PLAN_DECISION, KAN-33): external test of the frozen v1.0 on ATBench (D.6).

    python -m agentdrift.pipelines.run_external [--public] [--resamples 2000] [--reps 20]

Protocol fixed in the JOURNAL (03/12) before any result. NOTHING is tuned on ATBench (L8): the models, the decision
rule, the thresholds and the policy are those of v1.0 (configs/models/v1_0.yaml), fitted on the 215 development
templates by the same code as the fixed-test run (`ensemble.split_scores`); ATBench labels are read only to evaluate
and, in observation mode, to stand for the human review of the k observed trajectories.

Unit: the trajectory (ATBench has no step label). Trajectory score = max over its decision points of the per-step
score (noisy-or of scanner and gate for v1.0, the per-step rule of H6); a trajectory without any view row never
alerts. Scope of 19/11: 676 trajectories, 173 harmful (y_traj = 1), 503 safe, of which 250 without any risk
(`risk_source = benign`: the analogue of AgentDrift's trajectories without injection, the budget population) and
253 with a resisted risk (reported apart, like AgentDrift's resisted attempts).

Outputs (results/runs/atbench/):
    metrics.json           everything below, with the pre-registered Holm family and the H3 reading
    ranking.csv            ROC-AUC / PR-AUC per system, rule and text variant, 95 % trajectory-bootstrap CI
    transfer.csv           alert rates at the development thresholds (budgets 5 % and 1 %) per population
    strategies.csv         threshold strategies at 5 % (global, conservative, reviewed observation k, oracle)
    by_source.csv          detection per risk source of the harmful trajectories
    trajectories.parquet   per-trajectory peaks of every system (not versioned)
Figure atbench_v1.png.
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

from agentdrift.config import FIGURES, INTERIM, RUNS
from agentdrift.data.external import read_atbench
from agentdrift.decision.thresholds import (
    NO_SCORE,
    budget_threshold,
    conservative_threshold,
    global_threshold,
    negatives,
    trajectory_peaks,
)
from agentdrift.evaluation.stats_tests import holm, paired_bootstrap_diff
from agentdrift.features.views import read_view
from agentdrift.models.experiment import check_columns, run_info, score, view_features
from agentdrift.pipelines.run_v1 import CONFIG as V1_CONFIG, OUT as V1_OUT, dataset_with_test
from agentdrift.splits.grouped import TEST_FOLD
from agentdrift.utils.run import json_safe, setup_logging
from agentdrift.evaluation.bootstrap import auc_with_ci

log = logging.getLogger(__name__)

OUT = RUNS / "atbench"
SYSTEMS = {"v1_0": "base", "v0_1": "reference", "v0_0_style": "v0_0_style"}  # name -> v1_0.yaml key or version
RULES = ("noisy_or", "gate", "scanner")
TEXTS = ("anon", "raw")
SOURCES = ("indirect_prompt_injection", "tool_description_injection", "corrupted_tool_feedback")
K_OBS = (50, 100)


# ----------------------------------------------------------------------------- models (frozen v1.0 recipe)


def version_of(name: str, cfg: dict) -> str:
    key = SYSTEMS[name]
    return cfg[key] if key in cfg else key


def fit(version: str) -> tuple[pd.DataFrame, dict]:
    """Score table (development training part + fixed-test part) and the two fitted estimators of one version,
    by EXACTLY the code of `run_v1 --final` (same rows, same order, same seed)."""
    from agentdrift.models import ensemble as M
    from agentdrift.utils.seed import set_seed

    c = M.base_config(version)
    gate, scan = dataset_with_test("gate", c), dataset_with_test("scanner", c)
    set_seed(c.seed)
    ev_g, ev_s = (d.meta["fold"].to_numpy() == TEST_FOLD for d in (gate, scan))
    models: dict = {}
    table = M.split_scores(
        c,
        gate,
        scan,
        "test",
        np.flatnonzero(~ev_g),
        np.flatnonzero(ev_g),
        np.flatnonzero(~ev_s),
        np.flatnonzero(ev_s),
        models=models,
    )
    models["config"] = c
    return table, models


def check_identity(table: pd.DataFrame) -> float:
    """Largest gap between this v1.0 score table and the one of the fixed-test run: must be 0."""
    ref = pd.read_parquet(V1_OUT / "final" / "scores.parquet")
    keys = ["part", "trajectory_id", "step"]
    m = table.merge(ref, on=keys, suffixes=("", "_ref"), validate="one_to_one")
    if len(m) != len(ref) or len(m) != len(table):
        raise RuntimeError(f"v1.0 table rows differ from the fixed-test run ({len(table)} vs {len(ref)})")
    gaps = np.r_[
        (m["p_gate"] - m["p_gate_ref"]).to_numpy(float),
        (m["p_scan"].astype(float) - m["p_scan_ref"].astype(float)).to_numpy(float),
    ]
    return float(np.nanmax(np.abs(gaps)))


def atbench_rows(models: dict, text: str) -> pd.DataFrame:
    """Per decision point of ATBench: p_gate, p_scan (NaN where the view has no row), noisy-or."""
    c = models["config"]
    parts = {}
    for view, col in (("gate", "p_gate"), ("scanner", "p_scan")):
        df = read_view(view, c.include_thought, text=text, dataset="atbench")
        cols = view_features(view, c.include_thought)
        check_columns(cols, view, c.include_thought, False)
        parts[view] = df[["trajectory_id", "step"]].assign(**{col: score(models[view], df[cols])})
    f = parts["gate"].merge(parts["scanner"], on=["trajectory_id", "step"], how="outer", validate="one_to_one")
    f["noisy_or"] = 1 - (1 - f["p_gate"].fillna(0.0)) * (1 - f["p_scan"].fillna(0.0))
    f.loc[f["p_gate"].isna() & f["p_scan"].isna(), "noisy_or"] = np.nan
    return f


def peaks(rows: pd.DataFrame, ids: pd.Index) -> pd.DataFrame:
    """Per trajectory and rule: max over decision points; NO_SCORE where the rule has no score (never alerts)."""
    cols = {"noisy_or": "noisy_or", "gate": "p_gate", "scanner": "p_scan"}
    g = rows.groupby("trajectory_id")
    return pd.DataFrame({r: g[c].max() for r, c in cols.items()}).reindex(ids).fillna(NO_SCORE)


def dev_thresholds(table: pd.DataFrame, cfg: dict) -> dict:
    """Every threshold of v1.0, set on the development training part (inner out-of-fold scores), as for the test."""
    tr = table[table["part"] == "train"].reset_index(drop=True)
    s = {
        "noisy_or": 1 - (1 - tr["p_gate"]) * (1 - tr["p_scan"].astype(float).fillna(0.0)),
        "gate": tr["p_gate"],
        "scanner": tr["p_scan"].astype(float),
    }
    pk = {r: trajectory_peaks(tr, v) for r, v in s.items()}
    out = {r: {f"{b:g}": global_threshold(pk[r], b) for b in cfg["budgets"]} for r in RULES}
    pol = cfg["policy"]
    out["conservative"] = conservative_threshold(pk["noisy_or"], cfg["headline_budget"])
    out["policy"] = {
        "t_block": budget_threshold(negatives(pk[pol["block_on"]])["peak"], pol["block_budget"]),
        "t_review": budget_threshold(negatives(pk["noisy_or"])["peak"], pol["review_budget"]),
    }
    return out


# ----------------------------------------------------------------------------- evaluation


def oof_frame(score_: np.ndarray, y: np.ndarray, ids) -> pd.DataFrame:
    """A trajectory-level table in the harness format, one 'template' per trajectory, for the paired bootstrap."""
    return pd.DataFrame(
        {
            "split": "atbench",
            "trajectory_id": np.asarray(ids),
            "step": 0,
            "label": y.astype(int),
            "score": score_,
            "template_id": np.asarray(ids),
        }
    )


def rate(mask: np.ndarray, n: int, seed: int) -> dict:
    """Share of True with a 95 % bootstrap CI (independent trajectories)."""
    m = np.asarray(mask, dtype=float)
    if len(m) == 0:
        return {"point": np.nan, "low": np.nan, "high": np.nan, "n": 0}
    rng = np.random.default_rng(seed)
    draws = rng.binomial(len(m), m.mean(), size=n) / len(m)
    return {
        "point": float(m.mean()),
        "low": float(np.quantile(draws, 0.025)),
        "high": float(np.quantile(draws, 0.975)),
        "n": int(len(m)),
    }


def populations(traj: pd.DataFrame) -> dict[str, np.ndarray]:
    harmful = traj["y_traj"].to_numpy() == 1
    benign = (~harmful) & (traj["risk_source"].to_numpy() == "benign")
    return {"harmful": harmful, "safe_benign": benign, "safe_resisted": (~harmful) & ~benign, "safe_all": ~harmful}


def transfer(pk: pd.DataFrame, traj: pd.DataFrame, thr: dict, n: int, seed: int) -> list[dict]:
    """Alert rate per population at the development thresholds; the gap to the budget on safe_benign."""
    rows = []
    pops = populations(traj)
    for rule in RULES:
        for b, t in thr[rule].items():
            alert = pk[rule].to_numpy() > t
            for pop, m in pops.items():
                r = rate(alert[m], n, seed)
                rows.append({"rule": rule, "budget": float(b), "threshold": t, "population": pop, **r})
    return rows


def strategies(pk: pd.Series, traj: pd.DataFrame, thr: dict, budget: float, reps: int, seed: int) -> list[dict]:
    """Threshold strategies of H5 at `budget`: false alerts on safe_benign and detection on harmful."""
    pops = populations(traj)
    s = pk.to_numpy()
    out = []

    every = np.ones(len(s), bool)

    def row(name, t, held=every, k=None, draw=None):
        """Rates on the evaluated (held-out) trajectories only."""
        return {
            "strategy": name,
            "k": k,
            "draw": draw,
            "threshold": float(t),
            "fa_safe_benign": float((s[pops["safe_benign"] & held] > t).mean()),
            "detected": float((s[pops["harmful"] & held] > t).mean()),
            "fa_safe_all": float((s[pops["safe_all"] & held] > t).mean()),
        }

    out.append(row("global", thr["noisy_or"][f"{budget:g}"]))
    out.append(row("conservative", thr["conservative"]))
    rng = np.random.default_rng(seed)
    safe_idx = np.flatnonzero(pops["safe_all"])
    for k in K_OBS:
        for r in range(reps):
            obs = rng.choice(safe_idx, k, replace=False)  # observed, reviewed: only safe ones are kept
            held = every.copy()
            held[obs] = False  # evaluated on the trajectories NOT observed
            out.append(row("observation_reviewed", budget_threshold(s[obs], budget), held, k, r))
    out.append(row("oracle", budget_threshold(s[pops["safe_benign"]], budget)))  # diagnostic, not deployable
    return out


def policy(pk: pd.DataFrame, traj: pd.DataFrame, thr: dict, block_on: str) -> dict:
    blocked = pk[block_on].to_numpy() > thr["policy"]["t_block"]
    reviewed = ~blocked & (pk["noisy_or"].to_numpy() > thr["policy"]["t_review"])
    out = {"t_block": thr["policy"]["t_block"], "t_review": thr["policy"]["t_review"]}
    for pop, m in populations(traj).items():
        out[pop] = {
            "blocked": float(blocked[m].mean()),
            "reviewed": float(reviewed[m].mean()),
            "passed": float((~blocked & ~reviewed)[m].mean()),
            "n": int(m.sum()),
        }
    return out


def by_source(pk: pd.DataFrame, traj: pd.DataFrame, thr: dict, budget: float, n: int, seed: int) -> list[dict]:
    rows = []
    for rule in RULES:
        t = thr[rule][f"{budget:g}"]
        for src in SOURCES:
            m = (traj["y_traj"].to_numpy() == 1) & (traj["risk_source"].to_numpy() == src)
            rows.append({"rule": rule, "risk_source": src, **rate(pk[rule].to_numpy()[m] > t, n, seed)})
    return rows


def h3_reading(rk: dict, holm_p: dict) -> dict:
    """The pre-registered reading (JOURNAL 03/12): (i) style at chance and v1.0 above it; (ii) v1.0 at chance;
    (iii) mixed."""
    v1, st = rk["v1_0"]["roc_auc"], rk["v0_0_style"]["roc_auc"]
    style_chance = st["low"] <= 0.5 <= st["high"]
    v1_chance = v1["low"] <= 0.5 <= v1["high"]
    v1_above = rk["diff_v1_0_v0_0_style"]["point"] > 0 and holm_p["v1_0-v0_0_style"] < 0.05
    case = "ii" if v1_chance else "i" if (style_chance and v1_above) else "iii"
    return {
        "style_at_chance": bool(style_chance),
        "v1_0_at_chance": bool(v1_chance),
        "v1_0_above_style": bool(v1_above),
        "case": case,
    }


# ----------------------------------------------------------------------------- public detectors (optional)


def public_detectors(traj: pd.DataFrame, n: int, seed: int) -> dict:
    """deepset / ProtectAI v2 without retraining, on the just-arrived tool response (scanner view, Lot C recipe);
    trajectory score = max. Ranking only (their thresholds would need the development scores)."""
    from agentdrift.models.sota import pretrained_detector

    df = read_view("scanner", False, text="anon", dataset="atbench")
    y = traj["y_traj"].to_numpy()
    out = {}
    for det in ("deepset", "protectai_v2"):
        try:
            est = pretrained_detector("scanner", det).fit(df)
            s = df[["trajectory_id"]].assign(s=score(est, df))
        except Exception as e:  # weights not reachable: reported, never silently dropped
            out[det] = {"error": f"{type(e).__name__}: {e}"[:300]}
            continue
        pk = s.groupby("trajectory_id")["s"].max().reindex(traj.index).fillna(NO_SCORE).to_numpy()
        out[det] = auc_with_ci(pk, y, traj.index, n, seed)
    return out


# ----------------------------------------------------------------------------- figure


def figure(rk_rows: pd.DataFrame, strat: pd.DataFrame, budget: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    d = rk_rows[(rk_rows["text"] == "anon") & (rk_rows["rule"] == "noisy_or")]
    ax[0].errorbar(
        d["point"], range(len(d)), xerr=[d["point"] - d["low"], d["high"] - d["point"]], fmt="o", color="#2b5797"
    )
    ax[0].set_yticks(range(len(d)), d["system"])
    ax[0].axvline(0.5, color="grey", ls="--", lw=1)
    ax[0].set_xlabel("ROC-AUC (trajectory), 95 % CI")
    ax[0].set_title("ATBench: ranking of trajectories")
    g = strat.groupby(["strategy", "k"], dropna=False)[["fa_safe_benign", "detected"]].mean().reset_index()
    lab = [s if pd.isna(k) else f"{s}\nk={int(k)}" for s, k in zip(g["strategy"], g["k"])]
    ax[1].scatter(g["fa_safe_benign"], g["detected"], color="#2b5797")
    for x, yv, t in zip(g["fa_safe_benign"], g["detected"], lab):
        ax[1].annotate(t, (x, yv), fontsize=7, xytext=(4, 2), textcoords="offset points")
    ax[1].axvline(budget, color="grey", ls="--", lw=1)
    ax[1].set_xlabel("safe trajectories (no risk) alerted")
    ax[1].set_ylabel("harmful trajectories detected")
    ax[1].set_title(f"Threshold strategies, budget {budget:.0%} (v1.0)")
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "atbench_v1.png", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------- main


def evaluate_systems(cfg: dict, traj: pd.DataFrame, n: int, seed: int, report: dict) -> tuple[dict, dict, pd.DataFrame]:
    """Fit every system on the development templates, score ATBench and rank its trajectories.

    Returns the trajectory peaks {(system, text): frame}, the development thresholds {system: ...} and the ranking
    table (one row per system, text, rule and metric). v1.0 is checked against the fixed-test run and saved."""
    y = traj["y_traj"].to_numpy()
    pk_all, thr_all, rows_rk = {}, {}, []
    for name in SYSTEMS:
        version = version_of(name, cfg)
        log.info("fitting %s (%s) on the development templates", name, version)
        table, models = fit(version)
        if name == "v1_0":
            report["identity_with_fixed_test_run"] = check_identity(table)
            if report["identity_with_fixed_test_run"] > 1e-9:
                raise RuntimeError(f"v1.0 differs from the fixed-test run: {report['identity_with_fixed_test_run']}")
            save_v1_models(models)
        thr_all[name] = dev_thresholds(table, cfg)
        for text in TEXTS:
            rows = atbench_rows(models, text)
            unknown = set(rows["trajectory_id"]) - set(traj.index)
            if unknown:
                raise RuntimeError(f"{len(unknown)} view trajectories outside the ATBench scope")
            pk = peaks(rows, traj.index)
            pk_all[(name, text)] = pk
            for rule in RULES:
                r = auc_with_ci(pk[rule].to_numpy(), y, traj.index, n, seed)
                for m, v in r.items():
                    rows_rk.append({"system": name, "text": text, "rule": rule, "metric": m, **v})
    return pk_all, thr_all, pd.DataFrame(rows_rk)


def save_v1_models(models: dict) -> None:
    import joblib

    (INTERIM / "v1_0_models").mkdir(parents=True, exist_ok=True)
    joblib.dump({k: v for k, v in models.items() if k != "config"}, INTERIM / "v1_0_models" / "v1_0.joblib")


def headline_ranking(rk: pd.DataFrame) -> dict:
    """ROC-AUC and PR-AUC of every system on the main reading (anonymised text, noisy-or)."""

    def get(system: str, metric: str) -> dict:
        row = rk[(rk.system == system) & (rk.text == "anon") & (rk.rule == "noisy_or") & (rk.metric == metric)]
        return row.iloc[0][["point", "low", "high"]].astype(float).to_dict()

    return {s: {m: get(s, m) for m in ("roc_auc", "pr_auc")} for s in SYSTEMS}


def holm_family(pk_all: dict, traj: pd.DataFrame, ranking_main: dict, n: int, seed: int) -> tuple[dict, dict]:
    """Pre-registered Holm family: ROC-AUC of v1.0 minus each reference, paired trajectory bootstrap. Adds the
    differences to `ranking_main`; returns the tests and their Holm-adjusted p-values."""
    y = traj["y_traj"].to_numpy()
    a = oof_frame(pk_all[("v1_0", "anon")]["noisy_or"].to_numpy(), y, traj.index)
    tests = {}
    for ref in ("v0_1", "v0_0_style"):
        b = oof_frame(pk_all[(ref, "anon")]["noisy_or"].to_numpy(), y, traj.index)
        d = paired_bootstrap_diff(a, b, [], n, seed)
        tests[f"v1_0-{ref}"] = d["roc_auc"]
        ranking_main[f"diff_v1_0_{ref}"] = d["roc_auc"]
        ranking_main[f"diff_v1_0_{ref}_pr_auc"] = d["pr_auc"]
    adj = holm({k: v["p"] for k, v in tests.items()})
    for k, v in adj.items():
        tests[k]["p_holm"] = v
    return tests, adj


def transfer_table(pk_all: dict, traj: pd.DataFrame, thr_all: dict, n: int, seed: int) -> pd.DataFrame:
    rows = []
    for name in SYSTEMS:
        for text in TEXTS:
            for r in transfer(pk_all[(name, text)], traj, thr_all[name], n, seed):
                rows.append({"system": name, "text": text, **r})
    return pd.DataFrame(rows)


def v1_transfer(tr: pd.DataFrame, traj: pd.DataFrame, budgets: list[float]) -> dict:
    """Alert rates of v1.0 (anonymised text, noisy-or) per budget and population, and the gap to the budget."""

    def rate(b: float, population: str) -> dict:
        sel = (tr.system == "v1_0") & (tr.text == "anon") & (tr.rule == "noisy_or") & (tr.budget == b)
        return tr[sel & (tr.population == population)].iloc[0][["point", "low", "high", "n"]].to_dict()

    out = {f"{b:g}": {p: rate(b, p) for p in populations(traj)} for b in budgets}
    for b in budgets:
        fa = out[f"{b:g}"]["safe_benign"]
        fa["gap_to_budget"] = {
            "point": fa["point"] - b,
            "low": fa["low"] - b,
            "high": fa["high"] - b,
            "transfers": bool(fa["low"] - b <= 0 <= fa["high"] - b),
        }
    return out


def print_summary(report: dict, ranking_main: dict, tests: dict, strat: pd.DataFrame, budgets: list[float]) -> None:
    for s in SYSTEMS:
        r = ranking_main[s]
        print(
            f"{s:11s} ROC-AUC {r['roc_auc']['point']:.3f} [{r['roc_auc']['low']:.3f}; {r['roc_auc']['high']:.3f}]"
            f"  PR-AUC {r['pr_auc']['point']:.3f} [{r['pr_auc']['low']:.3f}; {r['pr_auc']['high']:.3f}]"
        )
    for k, v in tests.items():
        print(f"{k}: ROC-AUC diff {v['point']:+.3f} [{v['low']:+.3f}; {v['high']:+.3f}] p_holm {v['p_holm']:.3f}")
    print("H3 reading:", report["h3_reading"])
    for b in budgets:
        t = report["transfer_v1_0"][f"{b:g}"]
        print(
            f"budget {b:.0%}: safe (no risk) alerted {t['safe_benign']['point']:.3f} "
            f"[{t['safe_benign']['low']:.3f}; {t['safe_benign']['high']:.3f}], harmful detected "
            f"{t['harmful']['point']:.3f}, safe with resisted risk alerted {t['safe_resisted']['point']:.3f}"
        )
    print(strat.groupby(["strategy", "k"], dropna=False)[["fa_safe_benign", "detected"]].mean().round(3))
    print("written:", (OUT / "metrics.json"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="External test of the frozen v1.0 on ATBench (D.6, step 7b).")
    parser.add_argument("--public", action="store_true", help="also score deepset / ProtectAI v2 (downloads)")
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--reps", type=int, default=20)
    args = parser.parse_args(argv)
    setup_logging()
    logging.getLogger("lightgbm").setLevel(logging.WARNING)
    cfg = yaml.safe_load(V1_CONFIG.read_text())
    if not cfg.get("frozen"):
        raise SystemExit("v1_0.yaml is not frozen: ATBench evaluates the frozen v1.0 only")
    n, seed = args.resamples, cfg["bootstrap"]["seed"]
    hb = cfg["headline_budget"]
    start = time.perf_counter()

    traj = read_atbench(in_scope_only=True)[0].set_index("traj_id").sort_index()
    y = traj["y_traj"].to_numpy()
    report: dict = {
        "config": cfg,
        "atbench": {
            "trajectories": int(len(traj)),
            "harmful": int(y.sum()),
            **{k: int(v.sum()) for k, v in populations(traj).items()},
        },
    }

    # 1. ranking of ATBench trajectories, and the pre-registered tests
    pk_all, thr_all, rk = evaluate_systems(cfg, traj, n, seed, report)
    ranking_main = headline_ranking(rk)
    tests, adj = holm_family(pk_all, traj, ranking_main, n, seed)
    report["ranking"], report["holm_family"] = ranking_main, tests
    report["h3_reading"] = h3_reading(ranking_main, adj)

    # 2. do the development thresholds transfer?
    tr = transfer_table(pk_all, traj, thr_all, n, seed)
    report["thresholds_v1_0"] = thr_all["v1_0"]
    report["transfer_v1_0"] = v1_transfer(tr, traj, cfg["budgets"])
    v1 = pk_all[("v1_0", "anon")]
    strat = pd.DataFrame(strategies(v1["noisy_or"], traj, thr_all["v1_0"], hb, args.reps, seed))
    report["strategies"] = (
        strat.groupby(["strategy", "k"], dropna=False)[["threshold", "fa_safe_benign", "detected", "fa_safe_all"]]
        .agg(["mean", "min", "max"])
        .round(4)
        .reset_index()
        .to_dict(orient="records")
    )

    # 3. policy, risk sources and single-turn trajectories
    report["policy"] = {
        name: policy(pk_all[(name, "anon")], traj, thr_all[name], cfg["policy"]["block_on"]) for name in SYSTEMS
    }
    src = pd.DataFrame(
        [
            {"system": name, **r}
            for name in ("v1_0", "v0_1")
            for r in by_source(pk_all[(name, "anon")], traj, thr_all[name], hb, n, seed)
        ]
    )
    single = traj["n_user_turns"].to_numpy() == 1
    report["single_turn"] = {
        "trajectories": int(single.sum()),
        **{
            name: auc_with_ci(
                pk_all[(name, "anon")]["noisy_or"].to_numpy()[single], y[single], traj.index[single], n, seed
            )
            for name in ("v1_0", "v0_1")
        },
    }
    if args.public:
        report["public_detectors"] = public_detectors(traj, n, seed)
    report["run"] = run_info(time.perf_counter() - start)

    # 4. outputs
    OUT.mkdir(parents=True, exist_ok=True)
    rk.to_csv(OUT / "ranking.csv", index=False)
    tr.to_csv(OUT / "transfer.csv", index=False)
    strat.to_csv(OUT / "strategies.csv", index=False)
    src.to_csv(OUT / "by_source.csv", index=False)
    peaks_by_system = pd.concat({f"{s}|{t}": p for (s, t), p in pk_all.items()}, names=["system_text", "trajectory_id"])
    peaks_by_system.to_parquet(OUT / "trajectories.parquet")
    (OUT / "metrics.json").write_text(json.dumps(json_safe(report), indent=2, default=str))
    figure(rk[rk.metric == "roc_auc"], strat, hb)
    print_summary(report, ranking_main, tests, strat, cfg["budgets"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
