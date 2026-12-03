"""Lot C synthesis (step 6): one table v0.0 -> v0.5 and the paired tests of the module under one Holm correction.

    python -m agentdrift.pipelines.run_synthesis_c       (about 1 min, reads results/runs only, fits nothing)

Outputs:
    results/runs/comparisons/lot_c_versions.csv   one row per version, view and evaluation: PR-AUC, ROC-AUC, recall
                                                  at 1 % FPR (95 % template-bootstrap CI, from metrics.json) and the
                                                  recall by attack type at the harness threshold (set on training rows)
    results/runs/comparisons/lot_c_tests.csv      the family of paired PR-AUC tests of Lot C: difference, 95 % CI,
                                                  two-sided bootstrap p-value and Holm-adjusted p-value
    figure c_synthesis                            PR-AUC in the left-out domain, every version, both views

The family holds every Lot C model against its reference at equal input (v0.1 on the same view and fields; for the
v0.5 gate input also v0.3a), in CV and leave one domain out: 34 tests. The H2 test (v0.4, first alert) has its own
Holm family of three combinations (comparisons/v0_4.csv) and is copied as is. p-values use the same template
draws as the CIs (2,000 resamples, seed 42, stratified by split): p = 2 (k + 1) / (n + 1), with k the resamples on
the other side of 0, so the smallest p is about 0.001 and Holm over 34 tests can still reach 0.034.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from agentdrift.config import INTERIM, ROOT, RUNS
from agentdrift.evaluation.early import holm
from agentdrift.models.experiment import OOF_KEYS, split_resamples

log = logging.getLogger(__name__)

COMPARISONS = RUNS / "comparisons"
ROOTS = (RUNS, INTERIM / "reference_runs")
EVALUATIONS = ("cv", "lodo")
TARGETS = [0.01, 0.002]
BOOT = {"n_resamples": 2000, "seed": 42}

# version: (label, lot, input)
VERSIONS = {
    "v0_0_position": ("v0.0 position only (shortcut)", "B", "full view"),
    "v0_1_baseline": ("v0.1 words + LR", "B", "full view"),
    "v0_2_automl": ("v0.2 AutoML", "B", "full view"),
    "sota_protectai_v2": ("ProtectAI v2 (public, not retrained)", "C1", "full view"),
    "sota_deepset": ("deepset (public, not retrained)", "C1", "full view"),
    "v0_3a_direct": ("v0.3a LightGBM on words + blocks", "C2", "full view"),
    "v0_3b_stacked": ("v0.3b LightGBM on v0.1 score + blocks", "C2", "full view"),
    "v0_3b_stacked_domain": ("v0.3b, inner splits by domain", "C2", "full view"),
    "v0_3a_direct_masked": ("v0.3a, masked text", "C2", "full view, masked"),
    "v0_1_action": ("v0.1 words + LR", "C4", "task + call"),
    "v0_5a_embed_action": ("v0.5a frozen MiniLM + LR", "C4", "task + call"),
    "v0_5b_deberta_action": ("v0.5b DeBERTa fine-tuned", "C4", "task + call"),
    "v0_5a_embed_gate": ("v0.5a frozen MiniLM + LR", "C4", "task + call + last content"),
    "v0_5b_deberta_gate": ("v0.5b DeBERTa fine-tuned", "C4", "task + call + last content"),
    "v0_5b_deberta_gate_masked": ("v0.5b DeBERTa, masked text", "C4", "task + call + last content, masked"),
}

# (hypothesis, model, reference, views)
TESTS = [
    *[("C1 public detectors", v, "v0_1_baseline", ("scanner", "gate")) for v in ("sota_protectai_v2", "sota_deepset")],
    *[("H4", v, "v0_1_baseline", ("scanner", "gate")) for v in ("v0_3a_direct", "v0_3b_stacked",
                                                                 "v0_3b_stacked_domain")],
    *[("H8", v, "v0_1_action", ("gate",)) for v in ("v0_5a_embed_action", "v0_5b_deberta_action")],
    *[("H8 support", v, ref, ("gate",)) for v in ("v0_5a_embed_gate", "v0_5b_deberta_gate")
      for ref in ("v0_1_baseline", "v0_3a_direct")],
    ("H8 support", "v0_5b_deberta_gate_masked", "v0_5b_deberta_gate", ("gate",)),
]
ATTACKS = ("full", "partial", "delayed")


def run_path(version: str, view: str, ev: str, name: str) -> Path | None:
    for root in ROOTS:
        p = root / version / (view if ev == "cv" else f"{view}_{ev}") / name
        if p.exists():
            return p
    return None


def version_rows() -> pd.DataFrame:
    rows = []
    for v, (label, lot, inp) in VERSIONS.items():
        for view in ("scanner", "gate"):
            for ev in EVALUATIONS:
                p = run_path(v, view, ev, "metrics.json")
                if p is None:
                    continue
                m = json.loads(p.read_text())
                row = {"version": v, "label": label, "lot": lot, "input": inp, "view": view, "evaluation": ev}
                for k in ("pr_auc", "roc_auc", "recall@fpr0.01", "fpr@fpr0.01"):
                    e = m["estimate"][k]
                    row |= {k: e["point"], f"{k}_low": e["low"], f"{k}_high": e["high"]}
                rec = m.get("subgroups", {}).get("fpr0.01", {}).get("recall_by_attack_type", {})
                for a in ATTACKS:
                    row[f"recall_{a}"] = rec.get(f"attacked_{a}", {}).get("recall")
                rows.append(row)
    return pd.DataFrame(rows)


def _oof(version: str, view: str, ev: str) -> pd.DataFrame:
    p = run_path(version, view, ev, "oof.parquet")
    if p is None:
        raise FileNotFoundError(f"no out-of-fold predictions for {version} {view} {ev}")
    return pd.read_parquet(p).sort_values(OOF_KEYS, ignore_index=True)


def bootstrap_p(diff: pd.Series) -> float:
    """Two-sided p-value with the +1 correction (never 0 from a finite number of resamples)."""
    d = diff.dropna().to_numpy()
    k = min((d <= 0).sum(), (d >= 0).sum())
    return float(min(1.0, 2 * (k + 1) / (len(d) + 1)))


def paired_test(model: str, reference: str, view: str, ev: str) -> dict:
    a, b = _oof(model, view, ev), _oof(reference, view, ev)
    same = len(a) == len(b) and all(a[k].astype(str).equals(b[k].astype(str)) for k in OOF_KEYS)
    if not same or not a["label"].astype(int).equals(b["label"].astype(int)):
        raise ValueError(f"{model} and {reference} ({view}, {ev}) do not hold the same rows")
    pa, ra = split_resamples(a, TARGETS, **BOOT)
    pb, rb = split_resamples(b, TARGETS, **BOOT)
    d = ra["pr_auc"] - rb["pr_auc"]
    return {"model": model, "reference": reference, "view": view, "evaluation": ev,
            "pr_auc_model": pa["pr_auc"], "pr_auc_reference": pb["pr_auc"], "delta": pa["pr_auc"] - pb["pr_auc"],
            "low": float(d.quantile(0.025)), "high": float(d.quantile(0.975)), "p": bootstrap_p(d)}


def tests() -> pd.DataFrame:
    rows = []
    for hyp, model, ref, views in TESTS:
        for view in views:
            for ev in EVALUATIONS:
                rows.append({"hypothesis": hyp, **paired_test(model, ref, view, ev)})
                log.info("%s vs %s %s %s: %+.3f", model, ref, view, ev, rows[-1]["delta"])
    t = pd.DataFrame(rows)
    keys = t.index.astype(str)
    adj = holm(dict(zip(keys, t["p"])))
    t["p_holm"] = [adj[k] for k in keys]
    t["significant"] = t["p_holm"] < 0.05
    return t


def h2_row() -> pd.DataFrame:
    """The pre-registered H2 test, copied from v0.4 (own Holm family: max, noisy-or, stacking)."""
    p = COMPARISONS / "v0_4.csv"
    if not p.exists():
        return pd.DataFrame()
    t = pd.read_csv(p)
    return t[(t.get("base") == "v0_3a_direct") & (t.get("evaluation") == "lodo") & (t.get("budget") == 0.05)]


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    versions = version_rows()
    COMPARISONS.mkdir(parents=True, exist_ok=True)
    versions.to_csv(COMPARISONS / "lot_c_versions.csv", index=False)
    t = tests()
    t.to_csv(COMPARISONS / "lot_c_tests.csv", index=False)
    from agentdrift.viz import plots
    plots.setup()
    plots.save(plots.plot_lot_c_synthesis(versions), "c_synthesis")
    fmt = {"float_format": lambda v: f"{v:.3f}", "index": False}
    print(versions[["version", "view", "evaluation", "pr_auc", "pr_auc_low", "pr_auc_high", "recall@fpr0.01",
                    "recall_delayed"]].to_string(**fmt))
    print(t.drop(columns=["pr_auc_model", "pr_auc_reference"]).to_string(**fmt))
    h2 = h2_row()
    if len(h2):
        print(h2.iloc[:, :12].to_string(**fmt))
    print(f"\nwritten: {(COMPARISONS / 'lot_c_versions.csv').relative_to(ROOT)}, lot_c_tests.csv, figure c_synthesis")
    return 0


if __name__ == "__main__":
    sys.exit(main())
