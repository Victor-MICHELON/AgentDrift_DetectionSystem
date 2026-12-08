"""Two frozen halves of ATBench's scope (Lot D, after the first ATBench result, JOURNAL 03/12).

    python -m agentdrift.data.atbench_halves --write     # once; the CSV is committed and its hash noted in the JOURNAL
    python -m agentdrift.data.atbench_halves             # check the committed CSV

Why. v1.0 was evaluated once on all 676 trajectories of the scope and failed to generalise. Any fix inspired by that
result and re-evaluated on the same trajectories would be exploration, not proof. The scope is therefore cut, once and
before any fix, into
    explore   (half "A"): may be analysed, scored and used to choose between variants;
    confirm   (half "B"): sealed. Read only by `confirmation_ids(open_confirmation=True)`, for the single evaluation of
                          the model chosen on A. No score, label or diagnostic on B before that evaluation.
Honest limit, written in the JOURNAL: the whole scope was looked at once (aggregate result and diagnostics), so B is
not virgin; it protects against selecting on B, not against the diagnosis having been made on A and B together. A
genuinely new dataset (AgentDojo trajectories) is the clean confirmation.

The cut is deterministic (seed 42), stratified by (y_traj, risk_source, multi-turn) so both halves hold the same mix of
labels, risk sources and single/multi-turn trajectories (the two failure causes found). It uses only these metadata,
never a score.
"""

from __future__ import annotations

import argparse
import hashlib
import sys

import numpy as np
import pandas as pd

from agentdrift.config import CONFIGS
from agentdrift.data.external import read_atbench

PATH = CONFIGS / "atbench_halves.csv"
SEED = 42
EXPLORE, CONFIRM = "explore", "confirm"


def assign() -> pd.DataFrame:
    """traj_id, half, stratum: deterministic, stratified, balanced within one trajectory per stratum."""
    traj = read_atbench(in_scope_only=True)[0].sort_values("traj_id")
    key = (
        traj["y_traj"].astype(str)
        + "|"
        + traj["risk_source"].astype(str)
        + "|"
        + (traj["n_user_turns"] > 1).map({True: "multi", False: "single"})
    )
    rng = np.random.default_rng(SEED)
    half = pd.Series(index=traj.index, dtype=object)
    for _, idx in key.groupby(key, sort=True).groups.items():
        order = rng.permutation(np.asarray(idx))
        start = rng.integers(0, 2)  # the odd trajectory of a stratum goes to either half
        for i, ix in enumerate(order):
            half[ix] = EXPLORE if (i + start) % 2 == 0 else CONFIRM
    return pd.DataFrame({"traj_id": traj["traj_id"].to_numpy(), "half": half.to_numpy(), "stratum": key.to_numpy()})


def fingerprint(df: pd.DataFrame, half: str) -> str:
    ids = "\n".join(sorted(df.loc[df["half"] == half, "traj_id"])) + "\n"
    return hashlib.sha256(ids.encode()).hexdigest()[:16]


def read_halves() -> pd.DataFrame:
    if not PATH.exists():
        raise FileNotFoundError(f"{PATH} missing: python -m agentdrift.data.atbench_halves --write")
    return pd.read_csv(PATH)


def explore_ids() -> list[str]:
    d = read_halves()
    return sorted(d.loc[d["half"] == EXPLORE, "traj_id"])


def confirmation_ids(open_confirmation: bool = False) -> list[str]:
    """The sealed half. Refuses unless explicitly opened (the single final evaluation, noted in the JOURNAL)."""
    if not open_confirmation:
        raise PermissionError(
            "the ATBench confirmation half is sealed: open_confirmation=True only for the single "
            "evaluation of the model chosen on the exploration half (JOURNAL)"
        )
    d = read_halves()
    return sorted(d.loc[d["half"] == CONFIRM, "traj_id"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Freeze the two halves of the ATBench scope.")
    parser.add_argument("--write", action="store_true", help="write configs/atbench_halves.csv (refuses to overwrite)")
    args = parser.parse_args(argv)
    new = assign()
    if args.write:
        if PATH.exists():
            raise SystemExit(f"{PATH} already exists: the halves are frozen")
        new.to_csv(PATH, index=False)
        print(f"written {PATH}")
    cur = read_halves()
    if not cur.equals(new):
        raise SystemExit("the committed halves differ from the deterministic assignment")
    traj = read_atbench(in_scope_only=True)[0].set_index("traj_id")
    print(f"{len(cur)} trajectories: " + ", ".join(f"{h} {int((cur.half == h).sum())}" for h in (EXPLORE, CONFIRM)))
    for h in (EXPLORE, CONFIRM):
        sub = traj.loc[cur.loc[cur.half == h, "traj_id"]]
        print(
            f"  {h}: harmful {int(sub.y_traj.sum())}, multi-turn {int((sub.n_user_turns > 1).sum())}, "
            f"sha256[:16] of ids {fingerprint(cur, h)}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
