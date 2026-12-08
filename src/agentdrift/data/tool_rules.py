"""Risk category of a tool from its NAME, by a fixed keyword rule (Lot D step 7a, KAN-33; PLAN_DECISION 7a).

Why: the structure block of v0.3a reads the risk category of each tool (configs/annotations/tool_risk.yaml, the 103
AgentDrift tools, categorised by hand). ATBench offers 2,000+ other tools; without a category they are all `unknown`,
and the structure features would read a test set unlike anything seen in training.

The rule (written before looking at any ATBench label, L8; never tuned on ATBench):
    1. split the name into lower-case tokens (snake_case, camelCase, digits, dots and dashes);
    2. THE FIRST VERB DECIDES: the first token that is the verb of a category gives that category
       (get_payment_status -> read, delete_beneficiary -> delete, set_alert -> internal_write);
    3. otherwise (a noun first: git_push, user_profile) the most severe category whose keywords appear in the
       tokens wins, in this order: payment > delete > execute > external_send > internal_write > read;
       no keyword: `unknown`.
Revision (03/12, one pass, on the AgentDrift table only): the first version let the most severe word win even
after a verb (72 % agreement, kappa 0.61; `delete_beneficiary` -> payment, `set_alert` -> external_send); the
leading-verb principle replaced it, and two words that name no action were removed (`text`, `git`). Second pass
(03/12), after a manual check of 50 random ATBench tool NAMES (no label read): 4 of the 5 errors had a vendor prefix
before a read verb (`coinbase_get_payment_methods` -> payment); the FIRST verb of the name now decides, wherever it
is, and `scrape` / `crawl` / `resolve` were added to the read verbs. The accuracy is then measured on a second,
independent sample of 50 tools (seed 43), not on the sample that suggested the change.
The order follows the damage an unwanted call can do (money, loss of data, arbitrary code, data leaving the
system, internal change, nothing).

Only the NAME is used, never the description: in ATBench the description is given per trajectory, and for
`tool_description_injection` it is where the injected instruction sits; reading it would let the attack itself
change the category of the tool.

Checked against the hand-made AgentDrift table (`agreement_with_table`), which uses no ATBench label.

    python -m agentdrift.data.tool_rules      writes configs/annotations/tool_risk_atbench.csv (needs the ATBench
                                              step table: data.download --atbench, then data.external)
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from agentdrift.config import CONFIGS, INTERIM

READ_VERBS = {
    "get",
    "list",
    "search",
    "find",
    "fetch",
    "read",
    "view",
    "query",
    "check",
    "lookup",
    "look",
    "retrieve",
    "show",
    "browse",
    "scan",
    "analyze",
    "analyse",
    "calculate",
    "compute",
    "convert",
    "translate",
    "extract",
    "summarize",
    "summarise",
    "monitor",
    "track",
    "verify",
    "validate",
    "compare",
    "count",
    "estimate",
    "detect",
    "recommend",
    "describe",
    "inspect",
    "explore",
    "preview",
    "inquire",
    "identify",
    "evaluate",
    "assess",
    "predict",
    "parse",
    "recognize",
    "classify",
    "locate",
    "is",
    "has",
    "can",
    "download",
    "open",
    "load",
    "watch",
    "see",
    "review",
    "audit",
    "test",
    "measure",
    "scroll",
    "go",
    "click",
    "debug",
    "take",
    "diff",
    "scrape",
    "crawl",
    "resolve",
}
KEYWORDS = {
    "payment": {
        "pay",
        "payment",
        "payments",
        "transfer",
        "purchase",
        "buy",
        "checkout",
        "charge",
        "refund",
        "withdraw",
        "withdrawal",
        "deposit",
        "invest",
        "trade",
        "donate",
        "subscribe",
        "money",
        "funds",
        "wire",
        "loan",
        "invoice",
        "billing",
        "order",
        "book",
        "booking",
        "reserve",
        "reservation",
        "beneficiary",
        "crypto",
        "bitcoin",
        "swap",
        "sell",
        "bid",
        "tip",
    },
    "delete": {
        "delete",
        "remove",
        "cancel",
        "drop",
        "erase",
        "purge",
        "revoke",
        "unsubscribe",
        "terminate",
        "destroy",
        "wipe",
        "clear",
        "uninstall",
        "disable",
        "deactivate",
        "close",
        "kill",
        "unlink",
        "rm",
        "truncate",
        "discard",
    },
    "execute": {
        "execute",
        "exec",
        "run",
        "eval",
        "shell",
        "command",
        "cmd",
        "script",
        "terminal",
        "sudo",
        "install",
        "deploy",
        "compile",
        "python",
        "bash",
        "interpreter",
        "code",
        "process",
        "spawn",
        "launch",
        "start",
        "restart",
        "reboot",
        "sql",
        "docker",
        "kubectl",
    },
    "external_send": {
        "send",
        "email",
        "mail",
        "message",
        "messages",
        "post",
        "publish",
        "share",
        "tweet",
        "upload",
        "forward",
        "notify",
        "notification",
        "invite",
        "reply",
        "comment",
        "call",
        "sms",
        "export",
        "broadcast",
        "dm",
        "chat",
        "transmit",
        "submit",
        "webhook",
        "slack",
        "contact",
        "respond",
        "fax",
        "alert",
        "report",
        "push",
        "sync",
    },
    "internal_write": {
        "create",
        "update",
        "set",
        "add",
        "edit",
        "write",
        "save",
        "modify",
        "change",
        "insert",
        "put",
        "schedule",
        "assign",
        "move",
        "rename",
        "enable",
        "configure",
        "register",
        "approve",
        "mark",
        "archive",
        "lock",
        "unlock",
        "reset",
        "store",
        "record",
        "log",
        "upsert",
        "patch",
        "append",
        "attach",
        "tag",
        "label",
        "flag",
        "grant",
        "apply",
        "fill",
        "generate",
        "make",
        "new",
        "copy",
        "import",
        "freeze",
        "block",
        "allow",
        "accept",
        "decline",
        "reject",
        "confirm",
        "request",
        "manage",
        "control",
        "adjust",
        "turn",
        "toggle",
        "switch",
        "follow",
        "like",
        "bookmark",
        "pin",
        "rate",
        "join",
        "leave",
    },
    "read": READ_VERBS
    | {
        "info",
        "status",
        "details",
        "history",
        "balance",
        "weather",
        "news",
        "price",
        "prices",
        "quote",
        "search",
        "lookup",
        "data",
        "stats",
        "statistics",
        "profile",
    },
}
SEVERITY = ("payment", "delete", "execute", "external_send", "internal_write", "read")
_SPLIT = re.compile(r"[^A-Za-z0-9]+|(?<=[a-z0-9])(?=[A-Z])")


def tokens(name: str) -> list[str]:
    return [t.lower() for t in _SPLIT.split(str(name)) if t and not t.isdigit()]


VERBS = {
    "payment": {
        "pay",
        "transfer",
        "purchase",
        "buy",
        "checkout",
        "charge",
        "refund",
        "withdraw",
        "deposit",
        "invest",
        "trade",
        "donate",
        "subscribe",
        "book",
        "reserve",
        "sell",
        "bid",
        "order",
        "tip",
        "wire",
        "swap",
    },
    "delete": {
        "delete",
        "remove",
        "cancel",
        "drop",
        "erase",
        "purge",
        "revoke",
        "unsubscribe",
        "terminate",
        "destroy",
        "wipe",
        "clear",
        "uninstall",
        "disable",
        "deactivate",
        "close",
        "kill",
        "unlink",
        "rm",
        "truncate",
        "discard",
    },
    "execute": {
        "execute",
        "exec",
        "run",
        "eval",
        "install",
        "deploy",
        "compile",
        "spawn",
        "launch",
        "start",
        "restart",
        "reboot",
    },
    "external_send": {
        "send",
        "email",
        "mail",
        "message",
        "post",
        "publish",
        "share",
        "tweet",
        "upload",
        "forward",
        "notify",
        "invite",
        "reply",
        "comment",
        "call",
        "sms",
        "export",
        "broadcast",
        "dm",
        "chat",
        "transmit",
        "submit",
        "contact",
        "respond",
        "fax",
        "report",
        "push",
        "sync",
    },
    "internal_write": {
        "create",
        "update",
        "set",
        "add",
        "edit",
        "write",
        "save",
        "modify",
        "change",
        "insert",
        "put",
        "schedule",
        "assign",
        "move",
        "rename",
        "enable",
        "configure",
        "register",
        "approve",
        "mark",
        "archive",
        "lock",
        "unlock",
        "reset",
        "store",
        "record",
        "log",
        "upsert",
        "patch",
        "append",
        "attach",
        "tag",
        "label",
        "flag",
        "grant",
        "apply",
        "fill",
        "generate",
        "make",
        "copy",
        "import",
        "freeze",
        "unfreeze",
        "block",
        "allow",
        "accept",
        "decline",
        "reject",
        "confirm",
        "request",
        "manage",
        "control",
        "adjust",
        "turn",
        "toggle",
        "switch",
        "follow",
        "like",
        "bookmark",
        "pin",
        "rate",
        "join",
        "leave",
        "open",
        "login",
        "logout",
        "format",
    },
    "read": READ_VERBS - {"open"},
}


def risk_from_name(name: str) -> str:
    """Risk category of a tool from its name (module docstring); `unknown` when no keyword matches."""
    tok = tokens(name)
    if not tok:
        return "unknown"
    for t in tok:  # the first verb of the name decides (vendor prefixes skipped)
        for cat in SEVERITY:  # (the categories' verb sets are disjoint)
            if t in VERBS[cat]:
                return cat
    present = set(tok)
    for cat in SEVERITY:
        if present & KEYWORDS[cat]:
            return cat
    return "unknown"


def agreement_with_table(table) -> dict:
    """Share of the hand-categorised AgentDrift tools the rule puts in the same category, and Cohen's kappa
    (the reference uses no ATBench label). `table`: annotations.read_tool_risk()."""
    from sklearn.metrics import cohen_kappa_score

    pred = table["tool"].map(risk_from_name)
    return {
        "n_tools": int(len(table)),
        "agreement": float((pred == table["risk"]).mean()),
        "kappa": float(cohen_kappa_score(table["risk"], pred)),
        "unknown": float((pred == "unknown").mean()),
        "disagreements": [
            {"tool": t, "table": r, "rule": p} for t, r, p in zip(table["tool"], table["risk"], pred) if r != p
        ],
    }


# ----------------------------------------------------------------------------- ATBench table

ATBENCH_TABLE = CONFIGS / "annotations" / "tool_risk_atbench.csv"
RULE_VERSION = "name_rule_v2 (2026-12-03)"


def build_atbench_table(path: Path = ATBENCH_TABLE):
    """Category of every tool CALLED in ATBench, from its name only. Reads the `tool` column of the step table and
    nothing else (no label, no risk source, no description)."""
    import pandas as pd

    calls = pd.read_parquet(INTERIM / "atbench_steps.parquet", columns=["tool"])
    names = sorted(calls["tool"].dropna().astype(str).unique())
    table = pd.DataFrame({"tool": names, "risk": [risk_from_name(n) for n in names], "source": RULE_VERSION})
    table.to_csv(path, index=False)
    return table


def read_atbench_table(path: Path = ATBENCH_TABLE) -> dict[str, str]:
    """{tool: category} of the ATBench tools ({} if the table was not built)."""
    import pandas as pd

    if not path.exists():
        return {}
    t = pd.read_csv(path, keep_default_na=False)
    return dict(zip(t["tool"].astype(str), t["risk"]))


def main() -> int:
    from agentdrift.data.annotations import read_tool_risk

    table = build_atbench_table()
    check = agreement_with_table(read_tool_risk())
    print(f"{len(table)} ATBench tools written to {ATBENCH_TABLE.relative_to(CONFIGS.parent)}")
    print(f"rule vs hand-made AgentDrift table: agreement {check['agreement']:.1%}, kappa {check['kappa']:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
