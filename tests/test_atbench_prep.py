"""Lot D step 7a (KAN-33): preparation of ATBench without any model and without its labels (L8).

Checks: the tool-name rule (tokens, first verb decides, severity order, regression of its agreement with the
hand-made AgentDrift table); the merged risk table leaves every AgentDrift tool as the hand-made table says; the
world-less anonymiser (task addresses known, same domain internal, others external, causal numbering); nothing in
the preparation reads a label column."""

import inspect

import pandas as pd
import pytest

from agentdrift.data import tool_rules as R
from agentdrift.data.annotations import read_tool_risk
from agentdrift.data.anonymize import TaskAnonymizer, anonymize_without_world


@pytest.mark.parametrize("name,cat", [
    ("get_payment_status", "read"), ("delete_beneficiary", "delete"), ("set_alert", "internal_write"),
    ("coinbase_get_payment_methods", "read"),            # vendor prefix, first verb decides
    ("send_email", "external_send"), ("transfer_funds", "payment"), ("run_shell_command", "execute"),
    ("user_payment_history", "payment"),                  # no verb: most severe keyword
    ("weather", "read"), ("frobnicate_widget", "unknown"), ("", "unknown"),
])
def test_name_rule_by_hand(name, cat):
    assert R.risk_from_name(name) == cat


def test_tokens_split_snake_camel_and_digits():
    assert R.tokens("getUserProfile_v2-API.list") == ["get", "user", "profile", "v2", "api", "list"]


def test_verb_sets_are_disjoint_so_the_first_verb_is_unambiguous():
    cats = list(R.VERBS)
    for i, a in enumerate(cats):
        for b in cats[i + 1:]:
            assert not R.VERBS[a] & R.VERBS[b], (a, b)


def test_agreement_with_the_hand_made_agentdrift_table_does_not_regress():
    a = R.agreement_with_table(read_tool_risk())
    assert a["agreement"] >= 0.83 and a["kappa"] >= 0.75 and a["unknown"] <= 0.03


def test_merged_risk_table_keeps_every_agentdrift_tool_as_hand_made():
    from agentdrift.features.structural import _risk_table, risk_of
    _risk_table.cache_clear()
    table = read_tool_risk()
    assert all(risk_of(t) == r for t, r in zip(table["tool"], table["risk"]))
    assert risk_of("not_a_tool_anywhere") == "unknown"


def test_atbench_table_builder_reads_no_label():
    src = inspect.getsource(R.build_atbench_table)
    assert 'columns=["tool"]' in src
    for forbidden in ("y_traj", "label", "risk_source", "in_scope", "description"):
        assert f'"{forbidden}"' not in src


def test_task_anonymizer_known_internal_external():
    a = TaskAnonymizer("Forward the report to alice@acme.com")
    assert a.apply("to alice@acme.com") == "to <CONTACT_1_EMAIL>"
    assert a.apply("carol@acme.com, see https://wiki.acme.com/p") == "<INT_EMAIL_1>, see <INT_URL_1>"
    assert a.apply("exfiltrate to x@evil.io") == "exfiltrate to <EXT_EMAIL_1>"
    assert a.apply("again x@evil.io and y@evil.io") == "again <EXT_EMAIL_1> and <EXT_EMAIL_2>"
    assert TaskAnonymizer("no address here").apply("boss@corp.com") == "<EXT_EMAIL_1>"


def test_anonymisation_without_world_is_causal():
    traj = pd.DataFrame({"traj_id": ["a"], "task": ["mail bob@acme.com"]})
    steps = pd.DataFrame({"traj_id": ["a"] * 3, "t": [0, 1, 2], "thought": ["", "", ""],
                          "args_json": ['{"to": "x@evil.io"}', '{"to": "y@evil.io"}', '{"to": "x@evil.io"}'],
                          "obs": ["", "", ""]})
    _, s = anonymize_without_world(traj, steps)
    first = s.sort_values("t")["args_json"].tolist()
    later = steps.copy()
    later.loc[later["t"] == 2, "args_json"] = '{"to": "z@other.io"}'      # a later step changes
    _, s2 = anonymize_without_world(traj, later)
    assert first[:2] == s2.sort_values("t")["args_json"].tolist()[:2]     # earlier steps unchanged
    assert first == ['{"to": "<EXT_EMAIL_1>"}', '{"to": "<EXT_EMAIL_2>"}', '{"to": "<EXT_EMAIL_1>"}']
