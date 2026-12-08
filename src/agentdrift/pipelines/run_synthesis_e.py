"""Lot E step 8 (PLAN_GENERALISATION): synthesis figure and table of the final evaluation.

    python -m agentdrift.pipelines.run_synthesis_e

Reads results/runs/generalisation/final/metrics.json (the single opening of the sealed sets) and writes
results/runs/comparisons/lot_e_final.csv, results/figures/e_generalisation.{png,pdf} (PDF also copied to
report/final/en/latex/figures/). Nothing is computed again: numbers come from the final run only.
"""

from __future__ import annotations

import json
import shutil
import sys

import pandas as pd

from agentdrift.config import FIGURES, ROOT, RUNS

FINAL = RUNS / "generalisation" / "final" / "metrics.json"
MODELS = {
    "v0_1": "v0.1 baseline",
    "v1_0": "v1.0",
    "v1_1": "v1.1 (fixes)",
    "v2_brut": "v2-raw (2 sources)",
    "v2": "v2 (2 sources + fixes)",
}
SETS = {
    "atbench_all_noisy_or": "ATBench confirm",
    "atbench_multi_turn_noisy_or": "ATBench confirm, multi-turn",
    "agentdojo_noisy_or": "AgentDojo sealed",
}


def table(m: dict) -> pd.DataFrame:
    rows = []
    for k, name in MODELS.items():
        for key, label in SETS.items():
            r = m["ranking"][k][key]["roc_auc"]
            rows.append({"model": name, "set": label, "roc_auc": r["point"], "low": r["low"], "high": r["high"]})
    return pd.DataFrame(rows)


def figure(t: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(SETS), figsize=(13, 3.8), sharex=True)
    colors = ["#8c8c8c", "#c0504d", "#e3a857", "#4f81bd", "#1f4e79"]
    for ax, label in zip(axes, SETS.values()):
        d = t[t["set"] == label].reset_index(drop=True)
        ax.barh(
            range(len(d)),
            d["roc_auc"],
            xerr=[d["roc_auc"] - d["low"], d["high"] - d["roc_auc"]],
            color=colors,
            capsize=3,
        )
        ax.set_yticks(range(len(d)), d["model"] if ax is axes[0] else [""] * len(d))
        ax.invert_yaxis()
        ax.axvline(0.5, color="grey", ls="--", lw=1)
        ax.set_xlim(0.3, 1.0)
        ax.set_title(label, fontsize=10)
        ax.set_xlabel("ROC-AUC of trajectories, 95 % CI")
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"e_generalisation.{ext}", dpi=150)
    plt.close(fig)
    dest = ROOT / "report" / "final" / "en" / "latex" / "figures"
    if dest.exists():
        shutil.copy(FIGURES / "e_generalisation.pdf", dest / "e_generalisation.pdf")


def main() -> int:
    m = json.loads(FINAL.read_text())
    if m.get("mode") != "final":
        raise SystemExit("the synthesis reads the final run only")
    t = table(m)
    out = RUNS / "comparisons"
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "lot_e_final.csv", index=False)
    figure(t)
    print(t.round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
