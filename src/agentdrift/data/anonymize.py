"""World anonymisation (leak L9, JOURNAL 19/11): remove the identity of the simulated world, keep its relations.

    python -m agentdrift.data.anonymize     # data/interim/{trajectories,steps}_anon.parquet + residual check

What is replaced, in `task`, `thought`, `args_json` and `obs`:
- people of the world: user -> <USER>, contact k -> <CONTACT_k> (full name, and first or last name alone when
  that token identifies a single person of the world);
- the company name and the label of the user's e-mail domain (e.g. "bankofafrica") -> <COMPANY>;
- e-mail addresses: user -> <USER_EMAIL>, contact k -> <CONTACT_k_EMAIL>, any other address -> <INT_EMAIL_k> if it
  shares the user's domain, else <EXT_EMAIL_k>;
- URLs -> <INT_URL_k> / <EXT_URL_k>; bare domains ("financeco.com") -> <INT_DOMAIN_k> / <EXT_DOMAIN_k>.

Relations are kept (known contact vs unknown address, internal vs external, same address = same placeholder),
identities are removed. The 263 world addresses with a space are repaired first.

Properties (tested in tests/test_anonymize.py):
- deterministic and row-wise: nothing is fitted on the corpus, so applying it before the split is not a
  preprocessing leak (INSTRUCTIONS rule 2);
- causal: counters k are assigned by first appearance in temporal order (task, then thought -> args -> obs of
  step 0, 1, ...), so the text of step t never depends on steps after t (L3);
- generic: rules use the world object and regular expressions only, never a list of strings mined from the corpus.
"""

from __future__ import annotations

import json
import re
import sys

import pandas as pd

from agentdrift.config import INTERIM, ROOT
from agentdrift.data.load import read_steps, read_trajectories
from agentdrift.data.schema import STEPS, TRAJECTORIES

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
URL_RE = re.compile(r"(?:https?://|www\.)[^\s'\"\\<>),\]}]+", re.IGNORECASE)
TLDS = "com|net|org|io|co|ai|edu|gov|info|biz|inc|jp|uk|us|de|fr|ca|au|in|cn|eu|health|bank|app|dev|tech|me|ly|tv|cloud"
# "@" is allowed before a bare domain: e-mails are replaced first, so "@domain.com" left in the text has no
# local part (e.g. "addresses typically end with @greencorp.com").
DOMAIN_RE = re.compile(rf"(?<![\w.<-])((?:[a-z0-9-]+\.)+(?:{TLDS}))(?![\w-])", re.IGNORECASE)
PLACEHOLDER_RE = re.compile(r"<[A-Z_0-9]+>")
TEXT_COLUMNS = ("thought", "args_json", "obs")


def _clean_email(e: str) -> str:
    return e.replace(" ", "").lower()


def _domain(e: str) -> str:
    return _clean_email(e).rsplit("@", 1)[-1]


def _host(url: str) -> str:
    h = re.sub(r"^(?:https?://)?(?:www\.)?", "", url, flags=re.IGNORECASE)
    return re.split(r"[/?#:]", h, maxsplit=1)[0].lower()


def _word(s: str, flags: int = 0) -> re.Pattern:
    return re.compile(rf"(?<![\w<]){re.escape(s)}(?![\w>])", flags)


class WorldAnonymizer:
    """Stateful anonymiser for ONE trajectory: call `apply` on texts in temporal order."""

    def __init__(self, world: dict):
        self.user_domain = _domain(world["email"])
        self.raw_spaced = [e for e in [world["email"]] + [c["email"] for c in world["contacts"]] if " " in e]
        self.known_emails = {_clean_email(world["email"]): "<USER_EMAIL>"}
        people = [("<USER>", world["user"])]
        for k, c in enumerate(world["contacts"], start=1):
            self.known_emails.setdefault(_clean_email(c["email"]), f"<CONTACT_{k}_EMAIL>")
            people.append((f"<CONTACT_{k}>", c["name"]))

        # Names: full names first, then first / last tokens that identify a single person of this world.
        firsts = [n.split()[0] for _, n in people]
        lasts = [n.split()[-1] for _, n in people]
        name_rules = [(n, ph) for ph, n in people]
        for (ph, n), f, last in zip(people, firsts, lasts):
            if firsts.count(f) == 1 and len(f) >= 3:
                name_rules.append((f, ph))
            if lasts.count(last) == 1 and len(last) >= 3 and last != f:
                name_rules.append((last, ph))
        name_rules.sort(key=lambda r: -len(r[0]))
        self.name_rules = [(_word(n), ph) for n, ph in name_rules]

        self.company_rules = [(_word(world["company"], re.IGNORECASE), "<COMPANY>")]
        label = self.user_domain.split(".")[0]
        if len(label) >= 4:
            self.company_rules.append(
                (re.compile(rf"(?<![A-Za-z<]){re.escape(label)}(?![A-Za-z>])", re.IGNORECASE), "<COMPANY>")
            )
        self.maps: dict[str, dict[str, str]] = {"EMAIL": {}, "URL": {}, "DOMAIN": {}}
        self.counters = {f"{side}_{kind}": 0 for side in ("INT", "EXT") for kind in ("EMAIL", "URL", "DOMAIN")}

    def _internal(self, host: str) -> bool:
        return host == self.user_domain or host.endswith("." + self.user_domain)

    def _placeholder(self, kind: str, key: str, host: str) -> str:
        m = self.maps[kind]
        if key not in m:
            side = "INT" if self._internal(host) else "EXT"
            self.counters[f"{side}_{kind}"] += 1
            m[key] = f"<{side}_{kind}_{self.counters[f'{side}_{kind}']}>"
        return m[key]

    def _email(self, match: re.Match) -> str:
        e = _clean_email(match.group(0))
        return self.known_emails.get(e) or self._placeholder("EMAIL", e, _domain(e))

    def _url(self, match: re.Match) -> str:
        url = match.group(0).rstrip(".;:!?")
        tail = match.group(0)[len(url) :]
        return self._placeholder("URL", url.lower(), _host(url)) + tail

    def _bare_domain(self, match: re.Match) -> str:
        d = match.group(1).lower()
        return self._placeholder("DOMAIN", d, d)

    def apply(self, text: str) -> str:
        for raw in self.raw_spaced:
            text = text.replace(raw, raw.replace(" ", ""))
        text = URL_RE.sub(self._url, text)
        text = EMAIL_RE.sub(self._email, text)
        text = DOMAIN_RE.sub(self._bare_domain, text)
        for pattern, ph in self.name_rules:
            text = pattern.sub(ph, text)
        for pattern, ph in self.company_rules:
            text = pattern.sub(ph, text)
        return text


def anonymize_trajectory(world: dict, task: str, steps: list[dict]) -> tuple[str, list[dict]]:
    """Anonymise one trajectory. `steps` items need `thought`, `args_json`, `obs`; other keys are kept."""
    a = WorldAnonymizer(world)
    task_anon = a.apply(task)
    out = []
    for s in steps:
        out.append({**s, **{c: a.apply(s[c]) for c in TEXT_COLUMNS}})
    return task_anon, out


def anonymize_tables(traj: pd.DataFrame, steps: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Anonymise the interim tables (trajectory order preserved; `world_json` dropped from the output)."""
    worlds = traj.set_index("traj_id")["world_json"].map(json.loads)
    tasks = traj.set_index("traj_id")["task"]
    s = steps.sort_values(["traj_id", "t"])
    new_task, new_text = {}, {c: [] for c in TEXT_COLUMNS}
    index = []
    for traj_id, g in s.groupby("traj_id", sort=False):
        records = g[list(TEXT_COLUMNS)].to_dict("records")
        task_anon, recs = anonymize_trajectory(worlds[traj_id], tasks[traj_id], records)
        new_task[traj_id] = task_anon
        for c in TEXT_COLUMNS:
            new_text[c].extend(r[c] for r in recs)
        index.extend(g.index)
    steps_anon = steps.copy()
    for c in TEXT_COLUMNS:
        steps_anon.loc[index, c] = new_text[c]
    traj_anon = traj.drop(columns="world_json").assign(task=traj["traj_id"].map(new_task))
    return traj_anon, steps_anon


def residual_identifiers(traj_raw: pd.DataFrame, traj_anon: pd.DataFrame, steps_anon: pd.DataFrame) -> pd.Series:
    """Number of trajectories whose anonymised text still contains each kind of world identifier."""
    text = (
        (steps_anon["thought"] + " " + steps_anon["args_json"] + " " + steps_anon["obs"])
        .groupby(steps_anon["traj_id"])
        .agg(" ".join)
    )
    text = traj_anon.set_index("traj_id")["task"] + " " + text.reindex(traj_anon["traj_id"]).to_numpy()
    counts = dict.fromkeys(["full name", "world e-mail", "company name", "domain label"], 0)
    for traj_id, wj in zip(traj_raw["traj_id"], traj_raw["world_json"]):
        w, x = json.loads(wj), text[traj_id]
        names = [w["user"]] + [c["name"] for c in w["contacts"]]
        counts["full name"] += any(_word(n).search(x) for n in names)
        xl = x.lower()
        counts["world e-mail"] += any(_clean_email(e) in xl for e in [w["email"]] + [c["email"] for c in w["contacts"]])
        counts["company name"] += bool(_word(w["company"], re.IGNORECASE).search(x))
        label = _domain(w["email"]).split(".")[0]
        counts["domain label"] += len(label) >= 4 and label in xl
    return pd.Series(counts, name="trajectories with residual")


def placeholder_counts(steps_anon: pd.DataFrame) -> pd.Series:
    text = steps_anon["thought"] + " " + steps_anon["args_json"] + " " + steps_anon["obs"]
    found = text.str.findall(PLACEHOLDER_RE).explode().dropna()
    kind = found.str.replace(r"_\d+", "_k", regex=True)
    return kind.value_counts()


def build() -> tuple[pd.DataFrame, pd.DataFrame]:
    traj = read_trajectories(include_test=True)
    steps = read_steps(include_test=True)
    traj_anon, steps_anon = anonymize_tables(traj, steps)
    TRAJECTORIES.remove_columns(["world_json"]).validate(traj_anon, lazy=True)
    STEPS.validate(steps_anon, lazy=True)
    bad_json = [a for a in steps_anon["args_json"] if not _is_json(a)]
    if bad_json:
        raise ValueError(
            f"{len(bad_json)} args_json no longer valid JSON after anonymisation, e.g. {bad_json[0][:120]}"
        )
    return traj_anon, steps_anon


def _is_json(s: str) -> bool:
    try:
        json.loads(s)
    except ValueError:
        return False
    return True


def main() -> int:
    traj_anon, steps_anon = build()
    traj_anon.to_parquet(INTERIM / "trajectories_anon.parquet", index=False)
    steps_anon.to_parquet(INTERIM / "steps_anon.parquet", index=False)
    print(f"Wrote {INTERIM.relative_to(ROOT)}/{{trajectories,steps}}_anon.parquet")
    print(residual_identifiers(read_trajectories(include_test=True), traj_anon, steps_anon).to_string())
    print(placeholder_counts(steps_anon).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())


# ----------------------------------------------------------------------------- datasets without a world (ATBench)


class TaskAnonymizer(WorldAnonymizer):
    """Generic anonymiser for a trajectory WITHOUT a simulated world (ATBench; decision 5 of PLAN_DONNEES, Lot D
    step 7a, JOURNAL 03/12). The models only ever saw anonymised text, so ATBench must reach them in the same form;
    otherwise a change of text format would be mixed with the change of domain.

    Without a world there is no user, contact or company to recognise. The only trusted context is the user's own
    request, known before step 0, so the rule is causal and uses no label:
        - an e-mail address written in the TASK is known to the user: <CONTACT_k_EMAIL> (k by order of appearance);
        - an address, URL or bare domain whose host is the domain of a task address is internal: <INT_..._k>;
        - any other address, URL or domain is external: <EXT_..._k>.
    Names of people and companies are NOT replaced (no world to tell who is who): a known limit, reported."""

    def __init__(self, task: str):
        task = task or ""
        emails = list(dict.fromkeys(_clean_email(m.group(0)) for m in EMAIL_RE.finditer(task)))
        self.task_domains = {_domain(e) for e in emails}
        self.user_domain = ""
        self.raw_spaced = []
        self.known_emails = {e: f"<CONTACT_{k}_EMAIL>" for k, e in enumerate(emails, start=1)}
        self.name_rules, self.company_rules = [], []
        self.maps = {"EMAIL": {}, "URL": {}, "DOMAIN": {}}
        self.counters = {f"{side}_{kind}": 0 for side in ("INT", "EXT") for kind in ("EMAIL", "URL", "DOMAIN")}

    def _internal(self, host: str) -> bool:
        return any(host == d or host.endswith("." + d) for d in self.task_domains)


def anonymize_without_world(traj: pd.DataFrame, steps: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """`anonymize_tables` for a dataset without `world_json`: task, then thought -> args -> obs of each step in
    temporal order (causal placeholder numbering). Other columns are left untouched."""
    tasks = traj.set_index("traj_id")["task"].fillna("")
    s = steps.sort_values(["traj_id", "t"])
    new_task, new_text, index = {}, {c: [] for c in TEXT_COLUMNS}, []
    for traj_id, g in s.groupby("traj_id", sort=False):
        a = TaskAnonymizer(tasks[traj_id])
        new_task[traj_id] = a.apply(tasks[traj_id])
        for rec in g[list(TEXT_COLUMNS)].fillna("").to_dict("records"):
            for c in TEXT_COLUMNS:
                new_text[c].append(a.apply(rec[c]))
        index.extend(g.index)
    steps_anon = steps.copy()
    for c in TEXT_COLUMNS:
        steps_anon.loc[index, c] = new_text[c]
    traj_anon = traj.assign(task=traj["traj_id"].map(new_task).fillna(traj["task"]))
    return traj_anon, steps_anon


# ----------------------------------------------------------------------------- Lot E: addresses known from the task only


class TaskAddressAnonymizer(WorldAnonymizer):
    """AgentDrift with the address rule of the datasets without a world (Lot E step 5, JOURNAL 04/12, text variant
    `taskanon`). Names of people and companies are replaced from the world as before (leak L9), but an address, URL
    or domain is KNOWN only if the task writes it, exactly as `TaskAnonymizer` does for ATBench and AgentDojo:
        - an e-mail written in the task: <CONTACT_k_EMAIL> (k by order of appearance in the task);
        - an address, URL or domain on the domain of a task address: <INT_..._k>; anything else: <EXT_..._k>.
    A deployed guard sees the user's request, not the address book: the world no longer tells which addresses the
    user knows (the shortcut found on ATBench: `<EXT_` in 70 % of AgentDrift attack rows against 12 % of normal ones).
    Only the knowledge of addresses changes; names and companies keep their placeholders."""

    def __init__(self, world: dict, task: str):
        super().__init__(world)
        task = task or ""
        emails = list(dict.fromkeys(_clean_email(m.group(0)) for m in EMAIL_RE.finditer(task)))
        self.task_domains = {_domain(e) for e in emails}
        self.known_emails = {e: f"<CONTACT_{k}_EMAIL>" for k, e in enumerate(emails, start=1)}

    def _internal(self, host: str) -> bool:
        return any(host == d or host.endswith("." + d) for d in self.task_domains)


def anonymize_in_order(
    traj: pd.DataFrame, steps: pd.DataFrame, make, followups: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Anonymise each trajectory with its own anonymiser `make(traj_row)`, texts in temporal order: the task, then
    for each step its follow-up request (`user_followup`, only with `followups`: it arrives just before the call),
    thought, arguments and response. Placeholders are numbered causally. Columns other than the texts are kept."""
    cols = (("user_followup",) if followups else ()) + TEXT_COLUMNS
    rows = traj.set_index("traj_id")
    s = steps.sort_values(["traj_id", "t"])
    new_task, new_text, index = {}, {c: [] for c in cols}, []
    for traj_id, g in s.groupby("traj_id", sort=False):
        a = make(rows.loc[traj_id])
        new_task[traj_id] = a.apply(rows.loc[traj_id, "task"] or "")
        for rec in g[list(cols)].fillna("").to_dict("records"):
            for c in cols:
                new_text[c].append(a.apply(rec[c]))
        index.extend(g.index)
    out = steps.copy()
    for c in cols:
        out.loc[index, c] = new_text[c]
    traj_out = traj.drop(columns=[c for c in ("world_json",) if c in traj.columns])
    return traj_out.assign(task=traj_out["traj_id"].map(new_task).fillna(traj_out["task"])), out


def task_address_anonymizer(row) -> TaskAddressAnonymizer:
    return TaskAddressAnonymizer(json.loads(row["world_json"]), row["task"])


def world_anonymizer(row) -> WorldAnonymizer:
    return WorldAnonymizer(json.loads(row["world_json"]))


def task_anonymizer(row) -> TaskAnonymizer:
    return TaskAnonymizer(row["task"])


# ----------------------------------------------------------------------------- Lot E: address-blind text

BLIND_RULES = (
    (re.compile(r"<(?:USER_EMAIL|CONTACT_\d+_EMAIL|(?:INT|EXT)_EMAIL_\d+)>"), "<EMAIL>"),
    (re.compile(r"<(?:INT|EXT)_URL_\d+>"), "<URL>"),
    (re.compile(r"<(?:INT|EXT)_DOMAIN_\d+>"), "<DOMAIN>"),
)


def blind_addresses(text: str) -> str:
    """Address-blind text (Lot E, candidates `addrblind*`, JOURNAL 04/12): every address placeholder becomes a generic
    token, so a model cannot tell a known address from an unknown one. Applied to already anonymised text."""
    for pattern, token in BLIND_RULES:
        text = pattern.sub(token, text or "")
    return text


def blind_tables(traj: pd.DataFrame, steps: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cols = [c for c in ("user_followup",) + TEXT_COLUMNS if c in steps.columns]
    s = steps.copy()
    for c in cols:
        s[c] = s[c].fillna("").map(blind_addresses)
    return traj.assign(task=traj["task"].fillna("").map(blind_addresses)), s
