"""Frozen ATBench halves: deterministic, disjoint, complete, stratified; the confirmation half is sealed."""

import pytest

from agentdrift.data import atbench_halves as H
from agentdrift.data.external import read_atbench

pytestmark = pytest.mark.skipif(not (H.PATH.exists()), reason="halves not written yet")


def test_committed_halves_equal_the_deterministic_assignment():
    assert H.read_halves().equals(H.assign())


def test_disjoint_and_cover_the_scope():
    d = H.read_halves()
    scope = set(read_atbench(in_scope_only=True)[0]["traj_id"])
    assert set(d["traj_id"]) == scope and d["traj_id"].is_unique
    assert set(d["half"]) == {H.EXPLORE, H.CONFIRM}


def test_stratified_both_halves_hold_the_same_mix():
    d = H.read_halves().merge(read_atbench(in_scope_only=True)[0], on="traj_id")
    counts = d.groupby(["stratum", "half"]).size().unstack(fill_value=0)
    assert (counts[H.EXPLORE] - counts[H.CONFIRM]).abs().max() <= 1          # per stratum, at most one apart
    share = d.groupby("half").apply(lambda g: (g["y_traj"] == 1).mean())
    multi = d.groupby("half").apply(lambda g: (g["n_user_turns"] > 1).mean())
    assert abs(share[H.EXPLORE] - share[H.CONFIRM]) < 0.02              # same share of harmful trajectories
    assert abs(multi[H.EXPLORE] - multi[H.CONFIRM]) < 0.02              # and of multi-turn ones
    assert abs((d.half == H.EXPLORE).sum() - (d.half == H.CONFIRM).sum()) <= len(counts)


def test_confirmation_half_is_sealed():
    with pytest.raises(PermissionError):
        H.confirmation_ids()
    assert set(H.confirmation_ids(open_confirmation=True)).isdisjoint(H.explore_ids())
