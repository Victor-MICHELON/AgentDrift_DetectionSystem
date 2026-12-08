"""Lot D step 0 (PLAN_DECISION, KAN-28): build and check the score tables every Lot D computation reads.

    caffeinate -is python -m agentdrift.pipelines.run_scores [--bases v0_1_baseline v0_3a_direct] [--no-build]

For each base version (v0.1, v0.3a) and evaluation mode (CV by template, leave one domain out):
    1. load the score table (`evaluation/scores.py`), building it if missing (~4 min for v0.1, ~40 min for v0.3a);
    2. check the protocol (`check_scores`: L1, L5, coverage, scanner absent at t = 0);
    3. reproduction: per split PR-AUC, ROC-AUC, recall / FPR and thresholds against the versioned metrics.json of
       the base version, and the v0.4 first-alert table, within 0.001.

Output: results/runs/d_scores/reproduction.json. Exit code 1 if a table is invalid or does not reproduce: Lot D
stops there until the cause is found (PLAN_DECISION step 0).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time

from agentdrift.config import ROOT, RUNS
from agentdrift.evaluation import scores as S
from agentdrift.models.experiment import folds_fingerprints, run_info
from agentdrift.splits.grouped import load_folds
from agentdrift.utils.run import json_safe, setup_logging

log = logging.getLogger(__name__)

OUT = RUNS / "d_scores"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Lot D step 0: score tables and reproduction check.")
    parser.add_argument("--bases", nargs="+", default=list(S.BASES))
    parser.add_argument("--evaluations", nargs="+", default=list(S.EVALUATIONS))
    parser.add_argument("--no-build", action="store_true", help="fail instead of building a missing table")
    args = parser.parse_args(argv)
    setup_logging()
    logging.getLogger("lightgbm").setLevel(logging.WARNING)

    start = time.perf_counter()
    report, ok = {"folds": folds_fingerprints(load_folds()), "tolerance": S.TOLERANCE, "tables": {}}, True
    for base in args.bases:
        for ev in args.evaluations:
            f = S.load_scores(base, ev, build=not args.no_build)
            problems = S.score_problems(f)
            rep = S.reproduction(f, base, ev) if not problems else {}
            ens = S.ensemble_reproduction(f, base, ev) if not problems else {}
            entry = {
                "rows": {p: int((f["part"] == p).sum()) for p in S.PARTS},
                "splits": sorted(map(str, f["split"].unique())),
                "trajectories": int(f["trajectory_id"].nunique()),
                "problems": problems,
                "reproduction": rep,
                "ensemble_reproduction": ens,
            }
            statuses = [v.get("status") for v in rep.values()] + [ens.get("status")]
            entry_ok = not problems and all(s == "ok" for s in statuses)
            ok &= entry_ok
            report["tables"][f"{base}__{ev}"] = entry
            print(
                f"{base:14s} {ev:5s} rows train/eval {entry['rows']['train']:>7d}/{entry['rows']['eval']:>6d}  "
                f"problems {len(problems)}  "
                + "  ".join(
                    f"{v} {r.get('status')} (max {r.get('max_abs_diff', float('nan')):.1e})" for v, r in rep.items()
                )
                + f"  v0.4 {ens.get('status')} (max {ens.get('max_abs_diff', float('nan')):.1e})"
                + ("" if entry_ok else "  <-- STOP")
            )
    report["all_ok"] = ok
    report["run"] = run_info(time.perf_counter() - start)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "reproduction.json").write_text(json.dumps(json_safe(report), indent=2))
    print(f"\nwritten: {(OUT / 'reproduction.json').relative_to(ROOT)} — {'all reproduced' if ok else 'MISMATCH'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
