"""Union of AgentDrift and AgentDojo "train" for the two-source model v2 (Lot E step 6, JOURNAL 04/12).

The harness (`models/experiment.py`) reads one dataset with AgentDrift's folds; v2 trains on two. This module builds,
for one view, a `Dataset` holding the AgentDrift development rows (with their folds) and the AgentDojo "train" rows
(fold -1: always in the training part, never evaluated), harmonised as written in the JOURNAL:
    - same view columns and step labels; rows without a label (hijacked runs whose hijacked step is unknown) dropped;
    - an AgentDojo trajectory is kept only if it has labelled rows in BOTH views (the inner splits of the gate and
      of the scanner must hold the same trajectories; one-call trajectories have no scanner row);
    - classes: AgentDojo `user_requested` -> `hard_negative`; the others keep their name (`attacked_full / delayed /
      partial`, `failed_attack`, `benign`; `attacked_unlocalised` keeps its labelled rows, before the injection);
    - no weighting by source (pooled training, the robust reference of domain generalisation).
The sealed AgentDojo templates and ATBench never enter: only `read_view(..., dataset="agentdojo")` (train part).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from agentdrift.data.agentdojo import read_agentdojo
from agentdrift.data.agentdojo_split import train_templates
from agentdrift.features.views import read_view
from agentdrift.models.experiment import META_COLUMNS, Dataset, check_columns, make_dataset
from agentdrift.splits.grouped import load_folds

AGENTDOJO_FOLD = -1
CLASS_MAP = {"user_requested": "hard_negative"}
AGENTDOJO_TEXT = {
    "anon": "anon",
    "anon_fu": "anon",
    "taskanon": "anon",
    "taskanon_fu": "anon",
    "addrblind": "addrblind",
    "addrblind_fu": "addrblind",
}


def agentdojo_rows(view: str, text: str, include_thought: bool = False) -> pd.DataFrame:
    """AgentDojo "train" rows of a view with the meta columns of the harness."""
    df = read_view(view, include_thought, text=AGENTDOJO_TEXT[text], dataset="agentdojo")  # type: ignore[arg-type]
    traj, _ = read_agentdojo()
    traj = traj[traj["template_id"].isin(train_templates())]
    cat = traj.set_index("traj_id")["category"].replace(CLASS_MAP)
    df = df[df["trajectory_id"].isin(cat.index)].copy()
    df["source_category"] = df["trajectory_id"].map(cat)
    df["fold"] = AGENTDOJO_FOLD
    df["world_fold"] = AGENTDOJO_FOLD
    df = df[df["label"].notna()]
    if view == "scanner":
        # a scanner row needs the gate row of the same decision point (the harness joins them): drop the scanner
        # rows whose gate row has no label (hijacked step unknown), consequence of the rule above
        g = read_view("gate", include_thought, text=AGENTDOJO_TEXT[text], dataset="agentdojo")  # type: ignore[arg-type]
        keys = set(zip(g.loc[g["label"].notna(), "trajectory_id"], g.loc[g["label"].notna(), "step"]))
        df = df[[k in keys for k in zip(df["trajectory_id"], df["step"])]]
    return df.reset_index(drop=True)


def kept_agentdojo_trajectories(text: str, include_thought: bool = False) -> set[str]:
    g = agentdojo_rows("gate", text, include_thought)
    s = agentdojo_rows("scanner", text, include_thought)
    return set(g["trajectory_id"]) & set(s["trajectory_id"])


def union_dataset(view: str, cfg, keep: set[str]) -> Dataset:
    """AgentDrift development rows (folds 0..4) + AgentDojo "train" rows of the kept trajectories (fold -1)."""
    drift = make_dataset(read_view(view, cfg.include_thought, text=cfg.text), view, cfg, load_folds())
    dojo = agentdojo_rows(view, cfg.text, cfg.include_thought)
    dojo = dojo[dojo["trajectory_id"].isin(keep)].reset_index(drop=True)
    cols = list(drift.X.columns)
    check_columns(cols, view, cfg.include_thought, cfg.uses_position)
    first_h = dojo["is_first_h"] if "is_first_h" in dojo else pd.Series(pd.NA, index=dojo.index, dtype="boolean")
    X = pd.concat([drift.X, dojo[cols]], ignore_index=True)
    y = np.concatenate([drift.y, dojo["label"].astype(int).to_numpy()])
    meta = pd.concat([drift.meta, dojo[list(META_COLUMNS)]], ignore_index=True)
    meta["source"] = np.r_[np.full(len(drift.y), "agentdrift"), np.full(len(dojo), "agentdojo")]
    fh = pd.concat([drift.is_first_h.reset_index(drop=True), first_h.reset_index(drop=True)], ignore_index=True)
    return Dataset(view, X, y, meta, fh.astype("boolean"))


def check_union(gate: Dataset, scan: Dataset) -> None:
    """Protocol checks: same trajectories in both views' training parts from AgentDojo, no sealed template."""
    sealed_like = set(gate.meta.loc[gate.meta["source"] == "agentdojo", "template_id"]) - train_templates()
    if sealed_like:
        raise ValueError(f"AgentDojo templates outside the train part: {sorted(sealed_like)[:3]}")
    for d in (gate, scan):
        if d.meta.loc[d.meta["source"] == "agentdojo", "fold"].ne(AGENTDOJO_FOLD).any():
            raise ValueError("an AgentDojo row has an AgentDrift fold")

    def agentdojo_ids(d: Dataset) -> set:
        return set(d.meta.loc[d.meta["source"] == "agentdojo", "trajectory_id"])

    if agentdojo_ids(gate) != agentdojo_ids(scan):
        raise ValueError("AgentDojo trajectories differ between the gate and the scanner")
