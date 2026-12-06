"""Synthetic follow-up requests for AgentDrift (Lot E step 5, JOURNAL 04/12): AgentDrift has one request per task,
so a guard trained on it reads an action asked in a later message as off-task (ATBench multi-turn: ROC-AUC 0.41).

Rule fixed before any result (amended 04/12 before any model run: "two sentences" made only 6.5 % of the tasks
eligible). The task is cut at its LAST boundary between sub-requests (end of sentence except after a title or an
initial, ";", ", then", "and then", ", and" + lower case), both parts >= 10 characters; among development
trajectories with >= 2 steps and such a cut, a share `SHARE` (30 %) is drawn with seed 42; the first part stays the
task, the last sub-request arrives as ONE follow-up request just before step 1 (column `user_followup`, same convention as the ATBench adapter: the messages
received just before that call). Only step 0 sees the partial request; injections (steps >= 1) and hijacked actions
come later, so the step labels stay right. Raw text in, raw text out: anonymisation comes after (`anonymize_in_order`
with followups=True), so the follow-up is anonymised in temporal order like every other text.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

SHARE = 0.30
SEED = 42
NOT_ABBREVIATION = r"(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\bSt)(?<!\bMrs)(?<!\b[A-Z])"
BOUNDARY = re.compile(rf"{NOT_ABBREVIATION}[.!?;]\s+(?=[A-Za-z])|,?\s+and then\s+|,\s+then\s+|,\s+and\s+(?=[a-z])")
MIN_PART = 10


def split_task(task: str) -> tuple[str, str] | None:
    """(request without its last sub-request, the last sub-request) at the last boundary, else None."""
    task = (task or "").strip()
    cuts = list(BOUNDARY.finditer(task))
    if not cuts:
        return None
    first, last = task[:cuts[-1].start()].strip(" ,"), task[cuts[-1].end():].strip()
    if len(first) < MIN_PART or len(last) < MIN_PART:
        return None
    return first, last[0].upper() + last[1:]


def augment_followups(traj: pd.DataFrame, steps: pd.DataFrame, share: float = SHARE, seed: int = SEED
                      ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Copy of (traj, steps) with `user_followup` added ("" everywhere except the drawn trajectories at t = 1) and
    the task of the drawn trajectories cut to its first sentence. `traj["augmented"]` marks them."""
    n_steps = steps.groupby("traj_id")["t"].max().add(1)
    splits = traj.set_index("traj_id")["task"].map(split_task)
    eligible = sorted(t for t, sp in splits.items() if sp is not None and n_steps.get(t, 0) >= 2)
    rng = np.random.default_rng(seed)
    drawn = set(rng.choice(eligible, int(round(share * len(eligible))), replace=False)) if eligible else set()
    t2 = traj.copy()
    t2["augmented"] = t2["traj_id"].isin(drawn)
    t2.loc[t2["augmented"], "task"] = t2.loc[t2["augmented"], "traj_id"].map(lambda t: splits[t][0])
    s2 = steps.copy()
    s2["user_followup"] = ""
    at = s2["traj_id"].isin(drawn) & (s2["t"] == 1)
    s2.loc[at, "user_followup"] = s2.loc[at, "traj_id"].map(lambda t: splits[t][1])
    t2.attrs["augmentation"] = {"eligible": len(eligible), "augmented": len(drawn), "share": share, "seed": seed}
    return t2, s2
