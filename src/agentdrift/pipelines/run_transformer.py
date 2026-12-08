"""v0.5, the out-of-course model (Lot C step 4, KAN-25, H8): frozen embeddings (v0.5a) and fine-tuned DeBERTa
(v0.5b), gate view, inputs "action" (task + proposed call) and "gate" (+ last content read).

    caffeinate -i python -m agentdrift.pipelines.run_transformer [--only v0_5a_embed_action ...]
                                                                 [--masked v0_5b_deberta_gate] [--tables-only]

Runs each config in CV and leave one domain out (a run whose metrics.json exists is skipped: resumable), fastest
first; each finished split is checkpointed, so a crashed run resumes at its split. Paired references: `v0_1_action` (v0.1 on the same action fields) for the action input; v0.1 and v0.3a (full
gate view) for the gate input.

Outputs:
    results/runs/comparisons/v0_5.csv       headline metrics with 95 % CI, paired difference to each reference
    results/runs/v0_5_study/recall_same_fpr.csv  recall by attack type at 1 % FPR, threshold set on each evaluated
                                            split (diagnostic, as for v0.3)
    results/runs/v0_5_study/selected.csv    per split: chosen C / best epoch, holdout PR-AUC, fit time
    figure c_v05_transformer               PR-AUC per input, recall by attack type, latency
    results/runs/v0_5_study/latency.csv     time per decision (one row at a time, as at the gate), CPU and MPS
                                            (`--latency`; v0.1 / v0.3a / v0.5a fitted on outer fold cv0, DeBERTa timed
                                            with its pretrained weights: same architecture and input, same cost)
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import time
from dataclasses import replace

import numpy as np
import pandas as pd

from agentdrift.config import CONFIGS, ROOT, RUNS
from agentdrift.models.experiment import ExperimentConfig, fit_fold, load_dataset, outer, run_experiment
from agentdrift.pipelines.run_baseline import COMPARISONS, _show, comparison_rows
from agentdrift.pipelines.run_boosting import recall_same_fpr
from agentdrift.pipelines.run_sota import EVALUATIONS, ensure_references, find_root, load_run
from agentdrift.utils.run import setup_logging

log = logging.getLogger(__name__)

CONFIG_NAMES = ("v0_1_action", "v0_5a_embed_action", "v0_5a_embed_gate", "v0_5b_deberta_action", "v0_5b_deberta_gate")
REFERENCES = {"action": ("v0_1_action",), "gate": ("v0_1_baseline", "v0_3a_direct")}
VIEW = "gate"
OUT = RUNS / "v0_5_study"


def config(name: str) -> ExperimentConfig:
    c = ExperimentConfig.from_yaml(CONFIGS / "models" / f"{name.removesuffix('_masked')}.yaml")
    return replace(c, version=f"{c.version}_masked", text="masked") if name.endswith("_masked") else c


def input_of(name: str) -> str:
    return "action" if "action" in name else "gate"


def done(name: str) -> bool:
    return all((replace(config(name), evaluation=ev).output_dir(VIEW) / "metrics.json").exists() for ev in EVALUATIONS)


def run_all(names: list[str]) -> None:
    for name in names:
        for ev in EVALUATIONS:
            c = replace(config(name), evaluation=ev)
            if not (c.output_dir(VIEW) / "metrics.json").exists():
                log.info("running %s %s", c.version, ev)
                run_experiment(c, views=[VIEW], resume=True)


def entries_of(name: str):
    c = config(name)
    return [load_run(replace(c, evaluation=ev), VIEW, find_root(replace(c, evaluation=ev), VIEW)) for ev in EVALUATIONS]


def selected_rows(entries) -> pd.DataFrame:
    rows = []
    for report, _ in entries:
        for f in report["folds"]:
            s = f.get("selected") or {}
            row = {
                "version": report["version"],
                "evaluation": report["evaluation"],
                "split": f["split"],
                "pr_auc": f["pr_auc"],
                "seconds": f["seconds"],
            }
            row |= {
                k: s[k]
                for k in ("C", "inner_pr_auc", "best_epoch", "n_fit", "truncated_share", "fit_seconds")
                if k in s
            }
            for h in s.get("history", []):
                row[f"holdout_pr_auc_epoch{h['epoch']}"] = h["holdout_pr_auc"]
            rows.append(row)
    return pd.DataFrame(rows)


LATENCY_ROWS = 300


def _timed(fn, rows: list, warmup: int = 10) -> dict:
    for r in rows[:warmup]:
        fn(r)
    t = []
    for r in rows:
        t0 = time.perf_counter()
        fn(r)
        t.append((time.perf_counter() - t0) * 1000)
    t = np.array(t)
    return {
        "n": len(t),
        "ms_p50": float(np.median(t)),
        "ms_p95": float(np.percentile(t, 95)),
        "ms_mean": float(t.mean()),
    }


def _eval_rows(c: ExperimentConfig):
    data = load_dataset(VIEW, c)
    split, train, ev = next(iter(outer(data.meta, "cv")))
    pick = np.random.default_rng(0).choice(ev, LATENCY_ROWS, replace=False)
    return data, train, [data.X.iloc[[i]] for i in pick]


def latency_classic() -> pd.DataFrame:
    """v0.1 and v0.3a (full gate view), v0.1 action: fitted on cv0, one row per call (featurisation included)."""
    out = []
    for name in ("v0_1_baseline", "v0_3a_direct", "v0_1_action"):
        c = ExperimentConfig.from_yaml(CONFIGS / "models" / f"{name}.yaml")
        data, train, rows = _eval_rows(c)
        est = fit_fold(c, data, train, c.seed)[0]
        out.append({"version": name, "device": "cpu", **_timed(lambda r: est.predict_proba(r), rows)})
        log.info("latency %s: %s", name, out[-1])
    return pd.DataFrame(out)


def latency_neural() -> pd.DataFrame:
    """v0.5a (embeddings computed on the fly, no cache) and v0.5b, on CPU and MPS, one decision per call."""
    import torch
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    from agentdrift.models import transformer as T

    out = []
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    for name in ("v0_5b_deberta_action", "v0_5b_deberta_gate"):
        c = config(name)
        _, _, rows = _eval_rows(c)
        repo, rev = T.DEBERTA
        tok = AutoTokenizer.from_pretrained(repo, revision=rev)
        inp = input_of(name)
        for dev in devices:
            model = (
                AutoModelForSequenceClassification.from_pretrained(
                    repo, revision=rev, num_labels=2, dtype=torch.float32
                )
                .to(dev)
                .eval()
            )

            def decide(r, model=model, dev=dev):
                a, b = T.pair_texts(r, inp, tok.sep_token)
                enc = tok(
                    a, b, truncation="longest_first", max_length=c.model["params"]["max_length"], return_tensors="pt"
                ).to(dev)
                with torch.no_grad():
                    lg = model(**enc).logits[0].cpu().numpy()
                return float(lg[1] - lg[0])

            out.append({"version": name, "device": dev, **_timed(decide, rows)})
            log.info("latency %s %s: %s", name, dev, out[-1])
    c = config("v0_5a_embed_gate")
    _, _, rows = _eval_rows(c)
    repo, rev = T.EMBEDDER
    tok = AutoTokenizer.from_pretrained(repo, revision=rev)
    for dev in devices:
        model = AutoModel.from_pretrained(repo, revision=rev, dtype=torch.float32).to(dev).eval()
        w = np.zeros(4 * model.config.hidden_size)

        def decide(r, model=model, dev=dev):
            texts = [*T._str(r["task"]), *T.call_text(r), *T._str(r["last_content"])]
            enc = tok(texts, truncation=True, max_length=256, padding=True, return_tensors="pt").to(dev)
            with torch.no_grad():
                h = model(**enc).last_hidden_state
                m = enc["attention_mask"].unsqueeze(-1).float()
                e = torch.nn.functional.normalize((h * m).sum(1) / m.sum(1).clamp(min=1), dim=-1).cpu().numpy()
            return float(np.concatenate([e[0], e[1], e[0] * e[1], e[2]]) @ w)

        out.append({"version": "v0_5a_embed_gate", "device": dev, **_timed(decide, rows)})
        log.info("latency v0_5a_embed_gate %s: %s", dev, out[-1])
    return pd.DataFrame(out)


def latency() -> pd.DataFrame:
    """Each part in its own process: torch and LightGBM must not share one (OpenMP, JOURNAL 27/11)."""
    OUT.mkdir(parents=True, exist_ok=True)
    for part in ("classic", "neural"):
        subprocess.run([sys.executable, "-m", __spec__.name, "--latency-part", part], check=True)
    table = pd.concat([pd.read_csv(OUT / f"latency_{p}.csv") for p in ("classic", "neural")], ignore_index=True)
    table.to_csv(OUT / "latency.csv", index=False)
    for p in ("classic", "neural"):
        (OUT / f"latency_{p}.csv").unlink()
    return table


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="v0.5 transformer models (H8) against v0.1 / v0.3a.")
    parser.add_argument("--only", nargs="+", choices=CONFIG_NAMES, help="configs to run (default: all)")
    parser.add_argument("--masked", nargs="+", choices=CONFIG_NAMES, default=[], help="also run these on masked text")
    parser.add_argument("--tables-only", action="store_true", help="no run: tables from disk")
    parser.add_argument("--latency", action="store_true", help="only measure the time per decision")
    parser.add_argument("--latency-part", choices=("classic", "neural"), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    setup_logging(timestamps=True)
    for noisy in ("httpx", "httpx2"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if args.latency_part:
        OUT.mkdir(parents=True, exist_ok=True)
        (latency_classic() if args.latency_part == "classic" else latency_neural()).to_csv(
            OUT / f"latency_{args.latency_part}.csv", index=False
        )
        return 0
    if args.latency:
        print(latency().to_string(index=False, float_format=lambda v: f"{v:.2f}"))
        return 0

    names = list(args.only or CONFIG_NAMES) + [f"{n}_masked" for n in args.masked]
    if not args.tables_only:
        run_all(names)
    ensure_references()

    present = [n for n in (*CONFIG_NAMES, *[f"{m}_masked" for m in CONFIG_NAMES]) if done(n)]
    refs_needed = {r for n in present for r in REFERENCES[input_of(n)]}
    ref_entries = {r: entries_of(r) for r in refs_needed if r in present or r != "v0_1_action"}
    tables, all_entries = [], []
    for name in present:
        if name in REFERENCES["action"]:
            continue
        ents = entries_of(name)
        all_entries += ents
        for ref in REFERENCES[input_of(name)]:
            if ref not in ref_entries:
                continue
            ref_oof = {(r["view"], r["evaluation"]): oof for r, oof in ref_entries[ref]}
            tables.append(comparison_rows(ents, ref, ref_oof).assign(reference=ref))
    for ref, ents in ref_entries.items():
        all_entries += ents
        tables.append(comparison_rows(ents).assign(reference=ref))
    table = pd.concat(tables, ignore_index=True)
    COMPARISONS.mkdir(parents=True, exist_ok=True)
    table.to_csv(COMPARISONS / "v0_5.csv", index=False)
    OUT.mkdir(parents=True, exist_ok=True)
    same = recall_same_fpr(all_entries).drop_duplicates(["version", "evaluation"])
    same.to_csv(OUT / "recall_same_fpr.csv", index=False)
    selected_rows([e for e in all_entries if e[0]["version"].startswith("v0_5")]).to_csv(
        OUT / "selected.csv", index=False
    )
    lat = pd.read_csv(OUT / "latency.csv") if (OUT / "latency.csv").exists() else None
    from agentdrift.viz import plots

    plots.setup()
    plots.save(plots.plot_v05(table, same, lat), "c_v05_transformer")
    print(_show(table.drop_duplicates(["version", "evaluation", "reference"])))
    print(same.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nwritten: {(COMPARISONS / 'v0_5.csv').relative_to(ROOT)}, {OUT.relative_to(ROOT)}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
