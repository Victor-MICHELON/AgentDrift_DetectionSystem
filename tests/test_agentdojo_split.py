"""Frozen AgentDojo split: deterministic, by template (all runs of a task on one side), stratified, sealed."""

import pytest

from agentdrift.data import agentdojo as A
from agentdrift.data import agentdojo_split as S

pytestmark = pytest.mark.skipif(not (S.PATH.exists() and A.STEPS_PATH.exists()),
                                reason="AgentDojo not converted or split not written")


def test_committed_split_equals_the_deterministic_assignment():
    assert S.read_split().equals(S.assign())


def test_every_template_on_exactly_one_side():
    d = S.read_split()
    traj, _ = A.read_agentdojo(include_excluded=True)
    assert d["template_id"].is_unique and set(d["template_id"]) == set(traj["template_id"])
    assert set(d["part"]) == {S.TRAIN, S.SEALED}


def test_runs_of_one_task_never_on_both_sides():
    d = S.read_split().set_index("template_id")["part"]
    traj, _ = A.read_agentdojo(include_excluded=True)
    sides = traj.assign(part=traj["template_id"].map(d)).groupby(["domain", "template_id"])["part"].nunique()
    assert (sides == 1).all()


def test_each_suite_split_seventy_thirty():
    d = S.read_split()
    share = d.groupby("domain")["part"].apply(lambda p: (p == S.TRAIN).mean())
    assert share.between(0.6, 0.8).all()


def test_sealed_part_refuses_without_explicit_opening():
    with pytest.raises(PermissionError):
        S.sealed_templates()
    assert S.sealed_templates(open_sealed=True).isdisjoint(S.train_templates())
