"""Lot E final evaluation (pipelines/run_generalisation.py): guard of the sealed sets and verdict rules."""

import pytest
import yaml

from agentdrift.pipelines import run_generalisation as G

CFG = yaml.safe_load(G.CONFIG.read_text())


def test_config_is_frozen_and_lists_the_planned_family():
    assert CFG["frozen"] is True and CFG["designated_best"] == "v2"
    assert [tuple(x) for x in CFG["holm_family"]] == [("v1_1", "v1_0", "atbench"), ("v1_1", "v1_0", "agentdojo"),
                                                      ("v2", "v1_1", "atbench"), ("v2", "v0_1", "atbench")]
    assert all(yaml.safe_load(p.read_text())["frozen"] for p in G.FROZEN_TOO)


@pytest.mark.parametrize("frozen,dirty,exists,reopen,ok", [
    (False, False, False, None, False), (True, True, False, None, False), (True, False, True, None, False),
    (True, False, True, "bug found after opening", True), (True, False, False, None, True)])
def test_final_guard(tmp_path, frozen, dirty, exists, ok, reopen):
    if exists:
        (tmp_path / "metrics.json").write_text("{}")
    call = lambda: G.final_allowed({"frozen": frozen}, [{"frozen": True}], tmp_path, reopen, dirty)  # noqa: E731
    if ok:
        call()
    else:
        with pytest.raises(SystemExit):
            call()


def _t(point, p):
    return {"point": point, "p_holm": p}


def test_verdicts_follow_the_written_rules():
    v = G.verdicts({"v1_1-v1_0@atbench": _t(0.03, 0.01), "v1_1-v1_0@agentdojo": _t(-0.01, 0.5),
                    "v2-v1_1@atbench": _t(0.15, 0.001), "v2-v0_1@atbench": _t(0.08, 0.004)}, 0.05)
    assert v["H9"] == "inconclusive" and v["H10"] == "supported" and v["claim_generalises"]
    v = G.verdicts({"v1_1-v1_0@atbench": _t(0.03, 0.01), "v1_1-v1_0@agentdojo": _t(0.02, 0.03),
                    "v2-v1_1@atbench": _t(0.01, 0.2), "v2-v0_1@atbench": _t(-0.02, 0.3)}, 0.05)
    assert v["H9"] == "supported" and v["H10"] == "not supported" and not v["claim_generalises"]
    v = G.verdicts({"v1_1-v1_0@atbench": _t(-0.01, 0.4), "v1_1-v1_0@agentdojo": _t(0.01, 0.4),
                    "v2-v1_1@atbench": _t(0.15, 0.001), "v2-v0_1@atbench": _t(0.08, 0.004)}, 0.05)
    assert v["H9"] == "not supported"
