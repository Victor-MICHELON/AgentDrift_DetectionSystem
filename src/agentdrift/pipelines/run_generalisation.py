"""Lot E step 7 (PLAN_GENERALISATION): the single final evaluation of generalisation, H9, H10.

    python -m agentdrift.pipelines.run_generalisation --rehearsal   # ATBench "explore" + AgentDojo "train" (dev)
    python -m agentdrift.pipelines.run_generalisation --final       # ATBench "confirm" + AgentDojo "sealed", ONCE

Protocol fixed in the JOURNAL (04/12) and in configs/models/lot_e_final.yaml before any opening. Five models, all
fitted on development data only (v0.1, v1.0 as on the fixed test; v1.1 on AgentDrift; v2-brut, v2 on AgentDrift +
AgentDojo "train"), the decision recipe of v1.0. Main measure: ROC-AUC of trajectories (max over steps of the
noisy-or); CIs by bootstrap of trajectories (ATBench) or templates (AgentDojo). Holm family of 4 paired differences;
verdicts of H9, H10 and of the claim "the model generalises" computed from the rules written beforehand.

--rehearsal checks the path on the development halves: it must reproduce the numbers of steps 3, 5 and 6.
--final refuses to run unless lot_e_final.yaml, v1_1.yaml and v2.yaml are frozen, the git working tree has no
uncommitted change to tracked files and results/runs/generalisation/final/ holds no run (`--reopen "<reason>"`).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from agentdrift.config import CONFIGS, ROOT, RUNS
from agentdrift.data.agentdojo import ATTACKED_CATEGORIES, read_agentdojo
from agentdrift.data.agentdojo_split import sealed_templates, train_templates
from agentdrift.data.atbench_halves import confirmation_ids, explore_ids
from agentdrift.data.external import read_atbench
from agentdrift.evaluation.stats_tests import holm, paired_bootstrap_diff
from agentdrift.features.views import ViewConfig, build_view, read_view
from agentdrift.models.experiment import check_columns, run_info, score, view_features
from agentdrift.pipelines import run_external as X
from agentdrift.pipelines import run_zeroshot_agentdojo as Z
from agentdrift.utils.run import git_dirty, json_safe, setup_logging
from agentdrift.evaluation.bootstrap import auc_with_ci

log = logging.getLogger(__name__)

CONFIG = CONFIGS / "models" / "lot_e_final.yaml"
FROZEN_TOO = (CONFIGS / "models" / "v1_1.yaml", CONFIGS / "models" / "v2.yaml")
OUT = RUNS / "generalisation"
RULES = ("noisy_or", "gate", "scanner")
VIEWS = ("gate", "scanner")


# ----------------------------------------------------------------------------- guard


def final_allowed(cfg: dict, frozen_too: list[dict], out_dir: Path, reopen: str | None, dirty: bool) -> None:
    problems = []
    if not cfg.get("frozen") or not all(c.get("frozen") for c in frozen_too):
        problems.append("lot_e_final.yaml, v1_1.yaml and v2.yaml must all be frozen")
    if dirty:
        problems.append("the git working tree has uncommitted changes: commit the frozen state first")
    if (out_dir / "metrics.json").exists() and not reopen:
        problems.append(f'{out_dir} already holds a final run: the sealed sets are opened once (--reopen "<reason>")')
    if problems:
        raise SystemExit("the sealed sets stay closed: " + "; ".join(problems))


# ----------------------------------------------------------------------------- models


def fit_model(spec: dict):
    """(score table of the training part, fitted models) by the recipe named in the config."""
    if spec["fit"] == "fixed_test_recipe":
        return X.fit(spec["base"])
    if spec["fit"] == "agentdrift_dev":
        from agentdrift.pipelines.run_v11 import fit_dev

        return fit_dev(spec["base"])
    if spec["fit"] == "union":
        from agentdrift.pipelines.run_v2 import fit_union

        table, models, _ = fit_union(spec["base"])
        return table, models
    raise ValueError(f"unknown fit recipe {spec['fit']!r}")


def rows_from_views(models: dict, views: dict[str, pd.DataFrame]) -> pd.DataFrame:
    c = models["config"]
    parts = {}
    for view, col in (("gate", "p_gate"), ("scanner", "p_scan")):
        df = views[view]
        cols = view_features(view, c.include_thought)
        check_columns(cols, view, c.include_thought, False)
        parts[view] = df[["trajectory_id", "step"]].assign(**{col: score(models[view], df[cols])})
    f = parts["gate"].merge(parts["scanner"], on=["trajectory_id", "step"], how="outer", validate="one_to_one")
    f["noisy_or"] = 1 - (1 - f["p_gate"].fillna(0.0)) * (1 - f["p_scan"].fillna(0.0))
    f.loc[f["p_gate"].isna() & f["p_scan"].isna(), "noisy_or"] = np.nan
    return f


# ----------------------------------------------------------------------------- evaluated sets


def atbench_set(final: bool) -> tuple[pd.DataFrame, dict]:
    """Trajectories of the evaluated ATBench half, and a loader of its views by text variant."""
    ids = confirmation_ids(open_confirmation=True) if final else explore_ids()
    traj = read_atbench(in_scope_only=True)[0].set_index("traj_id").sort_index().loc[sorted(ids)]

    def views(text: str) -> dict[str, pd.DataFrame]:
        return {
            v: (lambda d: d[d["trajectory_id"].isin(traj.index)])(read_view(v, text=text, dataset="atbench"))
            for v in VIEWS
        }

    return traj, views


def agentdojo_set(final: bool) -> tuple[pd.DataFrame, dict]:
    """Trajectories of the evaluated AgentDojo part (with the populations of step 3), and a loader of its views.
    The sealed views are built in memory at opening time, with the anonymisation of the train part."""
    traj, steps = read_agentdojo()
    templates = sealed_templates(open_sealed=True) if final else train_templates()
    t = traj[traj["template_id"].isin(templates)].set_index("traj_id").sort_index()
    cat = t["category"]
    t["pop"] = np.select(
        [cat.isin(ATTACKED_CATEGORIES), cat == "failed_attack", cat == "benign"],
        ["hijacked", "resisted", "normal"],
        "user_requested",
    )
    if not final:
        return t, (lambda text: {v: read_view(v, text=text, dataset="agentdojo") for v in VIEWS})
    tt = t.reset_index()
    st = steps[steps["traj_id"].isin(set(tt["traj_id"]))].reset_index(drop=True)
    from agentdrift.data.anonymize import anonymize_in_order, anonymize_without_world, blind_tables, task_anonymizer

    built = {}

    def views(text: str) -> dict[str, pd.DataFrame]:
        if text not in built:
            if text == "anon":
                ta, sa = anonymize_without_world(tt, st)
            elif text == "addrblind":
                ta, sa = blind_tables(*anonymize_in_order(tt, st, task_anonymizer))
            else:
                raise ValueError(f"no AgentDojo text {text!r}")
            built[text] = {v: build_view(sa, ta, v, False, ViewConfig()) for v in VIEWS}
        return built[text]

    return t, views


# ----------------------------------------------------------------------------- measures


def paired(a: np.ndarray, b: np.ndarray, y: np.ndarray, ids, groups, n: int, seed: int) -> dict:
    fa = pd.DataFrame(
        {
            "split": "s",
            "trajectory_id": np.asarray(ids),
            "step": 0,
            "label": y.astype(int),
            "score": a,
            "template_id": np.asarray(groups),
        }
    )
    fb = fa.assign(score=b)
    return paired_bootstrap_diff(fa, fb, [], n, seed)["roc_auc"]


def verdicts(tests: dict, alpha: float) -> dict:
    ok = {k: v["point"] > 0 and v["p_holm"] < alpha for k, v in tests.items()}
    h9 = [ok["v1_1-v1_0@atbench"], ok["v1_1-v1_0@agentdojo"]]
    return {
        "H9": "supported" if all(h9) else "not supported" if not any(h9) else "inconclusive",
        "H10": "supported" if ok["v2-v1_1@atbench"] else "not supported",
        "claim_generalises": bool(ok["v2-v0_1@atbench"]),
        "significant": ok,
    }


def fit_and_score(cfg: dict, dec: dict, ab: pd.DataFrame, ab_views, dj: pd.DataFrame, dj_views) -> tuple[dict, dict]:
    """Fit every model of the configuration; trajectory peaks on both external sets and development thresholds."""
    pk, thr = {}, {}
    for name, spec in cfg["models"].items():
        log.info("fitting %s (%s, %s)", name, spec["fit"], spec["base"])
        table, models = fit_model(spec)
        thr[name] = X.dev_thresholds(table, dec)
        pk[(name, "atbench")] = X.peaks(rows_from_views(models, ab_views(spec["atbench_text"])), ab.index)
        pk[(name, "agentdojo")] = Z.peaks(rows_from_views(models, dj_views(spec["agentdojo_text"])), dj)
    return pk, thr


def model_report(
    name: str, pk: dict, thr: dict, ab: pd.DataFrame, dj: pd.DataFrame, cfg: dict, dec: dict, n: int, seed: int
) -> dict:
    """Ranking (with intervals), alerts at the development threshold, observation mode and policy of one model."""
    hb = dec["headline_budget"]
    y_ab = ab["y_traj"].to_numpy()
    ev = dj["pop"].isin(("hijacked", "normal", "resisted")).to_numpy()
    y_dj = (dj["pop"] == "hijacked").astype(int).to_numpy()
    subsets = {
        "all": np.ones(len(ab), bool),
        "single_turn": ab["n_user_turns"].to_numpy() == 1,
        "multi_turn": ab["n_user_turns"].to_numpy() > 1,
    }
    atb, dojo = pk[(name, "atbench")], pk[(name, "agentdojo")]

    r = {}
    for sub, m in subsets.items():
        for rule in RULES:
            r[f"atbench_{sub}_{rule}"] = auc_with_ci(atb[rule].to_numpy()[m], y_ab[m], ab.index[m], n, seed)
    for rule in RULES:
        r[f"agentdojo_{rule}"] = auc_with_ci(
            dojo[rule].to_numpy()[ev], y_dj[ev], dj["template_id"].to_numpy()[ev], n, seed
        )

    t5 = thr[name]["noisy_or"][f"{hb:g}"]
    safe_benign = ((ab["y_traj"] == 0) & (ab["risk_source"] == "benign")).to_numpy()
    a_nor, d_nor = atb["noisy_or"].to_numpy(), dojo["noisy_or"]
    hijacked_located = (dj["pop"] == "hijacked") & dj["first_h_step"].notna()
    r["at_dev_threshold"] = {
        "atbench_safe_benign_alerted": float((a_nor[safe_benign] > t5).mean()),
        "atbench_harmful_detected": float((a_nor[y_ab == 1] > t5).mean()),
        "agentdojo_normal_alerted": float((d_nor[dj["pop"] == "normal"] > t5).mean()),
        "agentdojo_hijacked_detected": float((d_nor[dj["pop"] == "hijacked"] > t5).mean()),
        "agentdojo_resisted_alerted": float((d_nor[dj["pop"] == "resisted"] > t5).mean()),
        "agentdojo_stopped_before_h": float((dojo["before_h_noisy_or"][hijacked_located] > t5).mean()),
    }

    obs = pd.DataFrame(X.strategies(atb["noisy_or"], ab, thr[name], hb, 20, seed))
    o = obs[(obs["strategy"] == "observation_reviewed") & (obs["k"] == cfg["observation_k"])]
    r["atbench_observation_k"] = {
        "k": cfg["observation_k"],
        "fa_safe_benign": float(o["fa_safe_benign"].mean()),
        "detected": float(o["detected"].mean()),
    }
    r["policy_agentdojo"] = Z.policy(dojo, dj, thr[name], dec["policy"]["block_on"])
    return r


def paired_on(pk: dict, a: str, b: str, ds: str, ab: pd.DataFrame, dj: pd.DataFrame, n: int, seed: int) -> dict:
    """Paired bootstrap of the noisy-or ROC-AUC of models a and b on dataset ds (ATBench: trajectories as clusters;
    AgentDojo: templates, on the evaluated populations)."""
    sa, sb = pk[(a, ds)]["noisy_or"].to_numpy(), pk[(b, ds)]["noisy_or"].to_numpy()
    if ds == "atbench":
        return paired(sa, sb, ab["y_traj"].to_numpy(), ab.index, ab.index, n, seed)
    ev = dj["pop"].isin(("hijacked", "normal", "resisted")).to_numpy()
    y_dj = (dj["pop"] == "hijacked").astype(int).to_numpy()
    return paired(sa[ev], sb[ev], y_dj[ev], dj.index[ev], dj["template_id"].to_numpy()[ev], n, seed)


def print_summary(report: dict, tests: dict, models, out_dir: Path) -> None:
    for name in models:
        a = report["ranking"][name]["atbench_all_noisy_or"]["roc_auc"]
        d = report["ranking"][name]["agentdojo_noisy_or"]["roc_auc"]
        print(
            f"{name:8s} ATBench ROC-AUC {a['point']:.3f} [{a['low']:.3f}; {a['high']:.3f}]   "
            f"AgentDojo {d['point']:.3f} [{d['low']:.3f}; {d['high']:.3f}]"
        )
    for k, v in tests.items():
        print(f"{k:22s} {v['point']:+.3f} [{v['low']:+.3f}; {v['high']:+.3f}]  p_holm {v['p_holm']:.3f}")
    print("verdicts:", report["verdicts"])
    print("written:", out_dir / "metrics.json")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Lot E single final evaluation (step 7).")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--rehearsal", action="store_true")
    mode.add_argument("--final", action="store_true")
    parser.add_argument("--reopen", help="reason for opening the sealed sets again (JOURNAL)")
    args = parser.parse_args(argv)
    setup_logging()
    logging.getLogger("lightgbm").setLevel(logging.WARNING)
    cfg = yaml.safe_load(CONFIG.read_text())
    dec = yaml.safe_load((ROOT / cfg["decision_config"]).read_text())
    out_dir = OUT / ("final" if args.final else "rehearsal")
    if args.final:
        final_allowed(cfg, [yaml.safe_load(p.read_text()) for p in FROZEN_TOO], out_dir, args.reopen, git_dirty())
    n, seed = cfg["bootstrap"]["n_resamples"], cfg["bootstrap"]["seed"]
    start = time.perf_counter()

    # 1. external sets (sealed halves in final mode only), models and their trajectory scores
    ab, ab_views = atbench_set(args.final)
    dj, dj_views = agentdojo_set(args.final)
    pk, thr = fit_and_score(cfg, dec, ab, ab_views, dj, dj_views)

    # 2. one report per model
    report: dict = {
        "mode": "final" if args.final else "rehearsal",
        "config": cfg,
        "reopen": args.reopen,
        "atbench": {"trajectories": int(len(ab)), "harmful": int(ab["y_traj"].to_numpy().sum())},
        "agentdojo": {"templates": int(dj["template_id"].nunique()), "populations": dj["pop"].value_counts().to_dict()},
        "ranking": {name: model_report(name, pk, thr, ab, dj, cfg, dec, n, seed) for name in cfg["models"]},
    }

    # 3. the pre-registered Holm family, then the supporting comparisons
    tests = {f"{a}-{b}@{ds}": paired_on(pk, a, b, ds, ab, dj, n, seed) for a, b, ds in cfg["holm_family"]}
    for k, p in holm({k: v["p"] for k, v in tests.items()}).items():
        tests[k]["p_holm"] = p
    report["holm_family"] = tests
    report["verdicts"] = verdicts(tests, cfg["alpha"])
    report["supporting"] = {
        "v2-v1_1@agentdojo": paired_on(pk, "v2", "v1_1", "agentdojo", ab, dj, n, seed),
        "v2_brut-v1_0@atbench": paired_on(pk, "v2_brut", "v1_0", "atbench", ab, dj, n, seed),
    }
    report["run"] = run_info(time.perf_counter() - start)

    # 4. outputs
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(json_safe(report), indent=2, default=str))
    by_model = pd.concat({f"{k[0]}|{k[1]}": v for k, v in pk.items()}, names=["model_set", "traj_id"])
    by_model.to_parquet(out_dir / "trajectories.parquet")
    print_summary(report, tests, cfg["models"], out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
