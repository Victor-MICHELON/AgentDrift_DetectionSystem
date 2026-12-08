"""Frozen 70 / 30 split of AgentDojo by user task (Lot E step 2, PLAN_GENERALISATION).

    python -m agentdrift.data.agentdojo_split --write     # once; the CSV is committed and its hash noted in the JOURNAL
    python -m agentdrift.data.agentdojo_split             # check the committed CSV

    train    70 % of the templates: zero-shot reading of the AgentDrift-only models (step 3), then second training
             source of v2 (step 6) and its validation
    sealed   30 % of the templates: read ONLY by `sealed_templates(open_sealed=True)`, for the single final
             evaluation (step 7). No score, label or diagnostic on it before.

Unit: the template `suite:task` (`data/agentdojo.py`). The 7 attacks, the injection goals and both agent models of a
task always fall on the same side: they share the user request and often the very same trajectory (L1). Stratified
by suite (each suite is split 70 / 30), deterministic (seed 42), from the template list only (no label, no score).
"""

from __future__ import annotations

import argparse
import hashlib
import sys

import numpy as np
import pandas as pd

from agentdrift.config import CONFIGS
from agentdrift.data.agentdojo import read_agentdojo

PATH = CONFIGS / "agentdojo_split.csv"
SEED = 42
TRAIN_SHARE = 0.7
TRAIN, SEALED = "train", "sealed"


def assign() -> pd.DataFrame:
    traj, _ = read_agentdojo(include_excluded=True)
    tpl = traj[["template_id", "domain"]].drop_duplicates().sort_values("template_id").reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    part = pd.Series(SEALED, index=tpl.index)
    for _, g in tpl.groupby("domain", sort=True):
        order = rng.permutation(g.index.to_numpy())
        part[order[: int(round(TRAIN_SHARE * len(order)))]] = TRAIN
    return pd.DataFrame({"template_id": tpl["template_id"], "domain": tpl["domain"], "part": part})


def fingerprint(df: pd.DataFrame, part: str) -> str:
    ids = "\n".join(sorted(df.loc[df["part"] == part, "template_id"])) + "\n"
    return hashlib.sha256(ids.encode()).hexdigest()[:16]


def read_split() -> pd.DataFrame:
    if not PATH.exists():
        raise FileNotFoundError(f"{PATH} missing: python -m agentdrift.data.agentdojo_split --write")
    return pd.read_csv(PATH)


def train_templates() -> set[str]:
    d = read_split()
    return set(d.loc[d["part"] == TRAIN, "template_id"])


def sealed_templates(open_sealed: bool = False) -> set[str]:
    """The sealed part. Refuses unless explicitly opened (the single final evaluation, noted in the JOURNAL)."""
    if not open_sealed:
        raise PermissionError(
            "the AgentDojo sealed part is closed: open_sealed=True only for the single final "
            "evaluation of Lot E (JOURNAL)"
        )
    d = read_split()
    return set(d.loc[d["part"] == SEALED, "template_id"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Freeze the 70 / 30 split of AgentDojo by user task.")
    parser.add_argument("--write", action="store_true", help="write configs/agentdojo_split.csv (refuses to overwrite)")
    args = parser.parse_args(argv)
    new = assign()
    if args.write:
        if PATH.exists():
            raise SystemExit(f"{PATH} already exists: the split is frozen")
        new.to_csv(PATH, index=False)
        print(f"written {PATH}")
    cur = read_split()
    if not cur.equals(new):
        raise SystemExit("the committed split differs from the deterministic assignment")
    print(cur.groupby(["domain", "part"]).size().unstack().to_string())
    traj, _ = read_agentdojo()
    tr = traj.merge(cur[["template_id", "part"]], on="template_id", how="left", validate="many_to_one")
    for p in (TRAIN, SEALED):
        print(f"{p}: {int((tr.part == p).sum())} included runs, templates fingerprint {fingerprint(cur, p)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
