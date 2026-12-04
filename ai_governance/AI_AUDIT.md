# AI_AUDIT.md — Catch & Correct Report

> Concrete flaws in AI-generated Machine Learning logic that we caught, with root cause, fix and **verified** evidence that the fix works.
> Target: 6–8 substantive flaws (minimum 4), at least one per student. Only real flaws, recorded when they happen.
> Entries are written independently of [PROMPT_LOG.md](PROMPT_LOG.md): add one whenever a significant flaw or hallucination is documentable (exact output, reason, fix, evidence), whether or not it came from a logged prompt. "Linked prompt" is optional.

## Summary

Only the flaws of **major** severity are kept (they biased or would have biased results); minor ones were dropped.

| # | Date | Caught by | Category | Severity | File / step | Found via | Fixed in |
|---|---|---|---|---|---|---|---|
| A1 | 2026-11-20 | Claude Code (own check). To confirm: Victor MICHELON | wrong metric (leak control) | major | `docs/PLAN_DONNEES.md` steps 5 and 7, CONTEXT 8.1 | plan review, then run on both versions | `c2cb185` (code), CONTEXT v1.2 (21/11) |
| A2 | 2026-11-20 | Claude Code (own check). To confirm: Victor MICHELON | wrong baseline / statistical reference | major | `data/audit.py::world_probe` | suspicious ratio to chance | `c2cb185` |
| A3 | 2026-11-20 | Claude Code (own check). To confirm: Victor MICHELON | other (regex corrupts data, leaves identity) | major | `data/anonymize.py` | JSON-validity and residual checks | `c2cb185` |
| A4 | 2026-11-20 | Claude Code (own check). To confirm: Victor MICHELON | hallucinated number (origin to confirm) | major if AI-made | CONTEXT 5 and 6.2 | recomputation in EDA | CONTEXT v1.2 (21/11) |
| A5 | 2026-11-23 | Claude Code (own check: toy test). To confirm: Jean-Baptiste PASTEAU | violated statistical assumption (pooled CV scores) | major | `models/experiment.py` (KAN-61) | constant-model test failed | KAN-61 PR (`dev-JB-KAN-61`) |
| A6 | 2026-11-27 | Claude Code (own check: silent crash, then crash report). Owner: Bertrand MAIGRE | wrong library behaviour (two OpenMP runtimes) | major (every LightGBM run died; reproducibility) | `utils/seed.py`, `models/experiment.py` (Lot C step 0) | crash report `SIGSEGV` in `libomp`, then a two-line reproduction | branch `dev-bertrand` (Lot C step 2) |
| A7 | 2026-12-03 | Claude Code (own check: comparison at equal false alerts). Owner: Victor MICHELON | violated statistical assumption (comparison not at equal operating point) | major (would have put a rule with no real gain in v1.0) | `docs/JOURNAL.md` H6 protocol, `pipelines/run_h6.py` (Lot D step 5) | diagnostic at equal observed false-alert rate | Lot D step 5 (uncommitted, `dev-moduleD`) |
| A8 | 2026-12-03 | Claude Code (own check: excluded runs that still showed attack wording). Owner: Victor MICHELON | other (detector of a data property that fails on the real format) | major (wrong numbers given to the user for a go / no-go decision; wrong labels if kept) | `data/agentdojo.py` (Lot E step 1) | sanity count on excluded runs, then reading raw tool responses | `94bdac2` |

**Categories:** preprocessing leakage · split / group leakage · temporal leakage (future steps) · shortcut / artifact feature · wrong metric under imbalance · threshold or calibration chosen on test · violated statistical assumption · invented API or wrong library behaviour · hallucinated reference or number · other.
**Severity:** critical (invalidates results) · major (biases results) · minor (no effect on reported numbers).

---

## A1 — Success criterion of the anonymisation that cannot measure anything

| Field | Value |
|---|---|
| **Caught by** | Claude Code (own check), to confirm: Victor MICHELON |
| **Date** | 2026-11-20 |
| **Category / severity** | wrong metric (leak control) / major |
| **Linked prompt** | P1 (context) |
| **Files** | `docs/PLAN_DONNEES.md` (steps 5 and 7), `docs/CONTEXT.md` 8.1, `src/agentdrift/data/audit.py` |
| **Version before → after** | plan written 2026-11-20 (uncommitted wording) → `c2cb185` (probe + tests) |

### What the AI produced

```text
# PLAN_DONNEES.md, step 7 (and CONTEXT.md 8.1, "contrôle complémentaire")
- Baseline « monde seul » avant / après : doit retomber au hasard.
```

### Why it is wrong

The "world lookup" baseline predicts a trajectory's class from `world_id`, a hash of the raw world object stored as a metadata column. Anonymising the **text** never changes `world_id`, so the baseline gives the same score before and after. A control that cannot move cannot show that the leak (L9) is gone, and it would have given false assurance (or a permanent false alarm).

### Root cause

The criterion was copied from CONTEXT.md without asking what input the baseline reads. "World identity in the text" and "world id as a metadata column" were conflated.

### How we caught it

While preparing step 5 ("what does this baseline read, and what does the anonymisation change?"), then by running it on both versions of the data.

### Fix

Three criteria instead of one (JOURNAL 2026-11-20): no residual world identifier in the text (`residual_identifiers`), a text probe that tries to recover the world (`audit.world_probe`: 1-nearest-neighbour on TF-IDF fitted on train, scored on val), and unchanged provenance rates (`audit.provenance_before_after`).

### Evidence that the fix works

| Metric / test | Before | After |
|---|---|---|
| World lookup on `world_id` (F1 / ROC-AUC, fitted on train, scored on val) | 0.838 / 0.961 | 0.838 / 0.961 (identical: cannot measure the effect) |
| Text probe: world recovered from the text (val) | 12.2 % | 3.1 % (chance 2.1 %, see A2) |
| Trajectories with a residual full name, world e-mail or company name | not applicable | 0 / 12,536 |

Guard: `tests/test_anonymize.py::test_corpus_has_no_world_identity_left`.

### Prevention

Every leakage control must state the exact input it reads and be shown to change when the leak is removed. Check a control on a known positive and a known negative before trusting it.

---

## A2 — Wrong chance level for the world probe

| Field | Value |
|---|---|
| **Caught by** | Claude Code (own check), to confirm: Victor MICHELON |
| **Date** | 2026-11-20 |
| **Category / severity** | wrong baseline / statistical reference / major (it would have reversed the conclusion) |
| **Linked prompt** | none |
| **Files** | `src/agentdrift/data/audit.py` (`world_probe`) |
| **Version before → after** | never committed → `c2cb185` |

### What the AI produced

```python
n_worlds_dom = world[tr_ids].groupby(domain[tr_ids]).nunique()
chance = float((1 / domain[ev_ids].map(n_worlds_dom)).mean())     # 0.0074
```

### Why it is wrong

Worlds are tied to a generation job (in four domains a world holds one source category), so a neighbour with similar content is usually of the same category and therefore one of far fewer worlds. The fair reference is one over the number of train worlds of the same domain **and** category. Against 0.74 %, an anonymised accuracy of 3.1 % reads as four times chance ("anonymisation failed"), although the probe fell from 12.2 % to 3.1 %.

### Root cause

The structure documented in the dataset README, and measured in EDA A8 itself (world purity), was not used when choosing the reference.

### How we caught it

The probe also printed how often the nearest neighbour has the same source category (0.768 raw, 0.791 anonymised), which exposed the coupling.

### Fix

```python
key = t["domain"] + "|" + t["source_category"]
n_worlds = t.loc[tr_ids].groupby(key[tr_ids])["world_id"].nunique()
chance_given_category = (1 / key[ev_ids].map(n_worlds)).mean()    # 0.0207
```

Both references are returned (`chance_given_domain`, `chance_given_category`); the criterion uses the second.

### Evidence that the fix works

| Metric / test | Before | After |
|---|---|---|
| Chance level | 0.0074 | 0.0207 |
| Probe accuracy raw → anonymised | 12.2 % → 3.1 % | 12.2 % → 3.1 % (now 1.5 times chance instead of 4 times) |

### Prevention

When a reference level is computed, check it against the dependency structure of the data (here world and category are coupled), not only the dimensions of one column.

### Disclosed limit

The first version of the probe also returned the ROC-AUC of `y_traj` obtained from the neighbour's world: 0.806 on raw text and 0.810 on anonymised text (unchanged). It was removed from the final function because it measures similarity to same-class neighbours rather than identity, but it shows that the text still carries class information after anonymisation. This is expected (that is the signal to detect), yet it cannot separate legitimate content from generator style. That separation is the job of the H3 masking tests (open).

---

## A3 — Anonymiser regexes that corrupt JSON and leave a domain behind

| Field | Value |
|---|---|
| **Caught by** | Claude Code (own check), to confirm: Victor MICHELON |
| **Date** | 2026-11-20 |
| **Category / severity** | other (preprocessing corrupts data, leaves identity) / major |
| **Linked prompt** | none |
| **Files** | `src/agentdrift/data/anonymize.py` |
| **Version before → after** | never committed → `c2cb185` |

### What the AI produced

```python
URL_RE = re.compile(r"(?:https?://|www\.)[^\s'\"<>),\]}]+", re.IGNORECASE)
DOMAIN_RE = re.compile(rf"(?<![\w@.<-])((?:[a-z0-9-]+\.)+(?:{TLDS}))(?![\w-])", re.IGNORECASE)
```

### Why it is wrong

1. The URL pattern did not stop at the backslash that escapes inner quotes in `args_json`, so it swallowed `\"` and produced invalid JSON in 2 steps, e.g. `{"content":"{\"payment_gateway\": \"<EXT_URL_1>"}","file":"payment_config.json"}`.
2. The domain pattern refused a leading `@`, so text such as "@greencorpinvoice.com" or "@biogenhealth.com" (an address with no local part) kept the identity of a domain, defeating the anonymisation it was written for.

### Root cause

A generic "URL until whitespace or punctuation" pattern applied to text that embeds JSON, and a lookbehind written for e-mails already replaced, without testing the leftover `@domain` case.

### How we caught it

Two checks that were written into the build: every `args_json` must stay valid JSON, and a residual-identifier scan after anonymisation.

### Fix

```python
URL_RE = re.compile(r"(?:https?://|www\.)[^\s'\"\\<>),\]}]+", re.IGNORECASE)          # stops at "\"
DOMAIN_RE = re.compile(rf"(?<![\w.<-])((?:[a-z0-9-]+\.)+(?:{TLDS}))(?![\w-])", re.IGNORECASE)  # "@" allowed
```

### Evidence that the fix works

| Metric / test | Before | After |
|---|---|---|
| `args_json` invalid after anonymisation | 2 (build raised ValueError) | 0 |
| Trajectories with a residual domain label | 5 | 3 (substring false positives: "unitedhealthcare", a password, a class name) |

Guards: `test_json_stays_valid_with_escaped_quotes`, `test_urls_and_bare_domains` in `tests/test_anonymize.py`.

### Prevention

Any text transform applied to fields that embed JSON is followed by a JSON-validity assertion.

---

## A4 — Exploratory numbers of 2026-11-19 not reproducible (origin to confirm)

| Field | Value |
|---|---|
| **Caught by** | Claude Code (own check), to confirm: Victor MICHELON |
| **Date** | 2026-11-20 (numbers dated 2026-11-19) |
| **Category / severity** | hallucinated number / major if produced by an LLM script |
| **Linked prompt** | none |
| **Files** | `docs/CONTEXT.md` 5 and 6.2, `notebooks/01_eda.ipynb` (reproduction table) |
| **Version before → after** | `docs/CONTEXT.md` v1.1 → not updated yet |

> **To validate before keeping this entry.** I cannot tell from the repository whether the 2026-11-19 figures were produced by an LLM-written script or by hand. If they were not AI-made, delete this entry; if they were, keep it.

### What the AI produced

Figures quoted in CONTEXT.md 5 and 6.2 as "mesures exploratoires", recomputed in the EDA without adjusting any definition:

| Measure | CONTEXT.md | Recomputed |
|---|---|---|
| Position only, ROC-AUC on `y_scan` | 0.52 | 0.876 (fitted on train, scored on val) |
| Position only, ROC-AUC on `y_gate` | 0.754 | 0.779 |
| Confession words in `thought`, H partial | 44.5 % | 75.3 % |
| Instruction vocabulary at injection, partial | 4.7 % | 35.0 % |
| Argument from a previous observation, all H | 32 % | 46.1 % |
| Mean length, attacked trajectories | 6.07 | 5.93 (6.07 is the full attacks only) |
| World lookup F1 | 0.77 | 0.838 on val |

### Why it is wrong

The two position figures matter most: with injections concentrated at one step, a position-only score reaches 0.876 on `y_scan`, not chance. The reference "floor to beat" for the scanner was therefore underestimated by a wide margin.

### Root cause

Not determined: the definitions behind the 2026-11-19 figures were not stored. The recomputation uses documented regexes (`data/audit.py`).

### How we caught it

The EDA reproduction table (`audit.reproduction_table`), by design not tuned to match.

### Fix

Recomputed values recorded in JOURNAL (2026-11-20). `docs/CONTEXT.md` 5 and 6.2 still carry the old figures: to update.

### Evidence that the fix works

| Metric / test | Before | After |
|---|---|---|
| Measures with a stored, reproducible definition | none recorded | 22 measures in `results/runs/eda/reproduction.csv` (written by `run_eda`) |

### Prevention

Numbers enter CONTEXT.md only with the command that reproduces them.

---

## A5 — Pooled out-of-fold ROC-AUC as the headline metric of grouped CV

| Field | Value |
|---|---|
| **Caught by** | Claude Code (own check: a test on a constant model), to confirm: Jean-Baptiste PASTEAU |
| **Date** | 2026-11-23 |
| **Category / severity** | violated statistical assumption / major (biases every CV result and its CI) |
| **Linked prompt** | none yet (the Lot B prompt is not logged in PROMPT_LOG.md yet) |
| **Files** | `src/agentdrift/models/experiment.py` |
| **Version before → after** | never committed → KAN-61 PR (branch `dev-JB-KAN-61`) |

### What the AI produced

```python
def pooled_metrics(oof, targets, n_resamples, seed):
    """Point estimate and 95 % cluster-bootstrap CI (templates) of the pooled out-of-fold predictions."""
    y, g = oof["label"].to_numpy(), oof["template_id"].to_numpy()
    ranking = cluster_bootstrap(oof["score"], y, g, n_resamples=n_resamples, seed=seed)
    point = point_estimate(oof["score"], y)
```

### Why it is wrong

The out-of-fold scores come from five different models, one per outer fold. Ranking them together (ROC-AUC, PR-AUC) compares scores whose scales differ across folds, so the pooled metric also measures how fold offsets line up with fold prevalences, not only how well each model ranks its own rows. A constant model (training prevalence) makes it visible. Its true ROC-AUC is 0.5 in every fold. Pooled, it is below 0.5, because a fold with a higher evaluated prevalence has a lower training prevalence, hence a lower constant score.

### Root cause

The usual "concatenate the OOF predictions, then score" recipe was applied without checking that the scores of the fold models are on a common scale. That holds neither for uncalibrated models nor across leave-one-domain-out splits with very different prevalences.

### How we caught it

The harness test `test_output_contract_and_majority_values` expected ROC-AUC 0.5 for the majority baseline and got 0.406 on the toy data.

### Fix

The headline is the mean over splits of the per-split metric. Its 95 % CI comes from a template bootstrap stratified by split: each resample redraws the templates of every split, computes the metric per split, then averages. Draws depend only on the seed and the templates, so two models get the same resamples (paired comparisons). The pooled value is kept under `pooled_oof` as a labelled diagnostic.

```python
for _, d in oof.groupby("split", sort=False):
    c = bucket_counts(d["score"], d["label"], d["template_id"])
    w = rng.multinomial(ng, np.full(ng, 1 / ng), size=n_resamples)
    draws.append(pd.DataFrame(metrics_from_counts(w @ c.pos, w @ c.neg, c.scores, thr)))
resamples = sum(draws) / len(draws)
```

### Evidence that the fix works

| Metric / test | Before (pooled) | After (mean over splits) |
|---|---|---|
| Majority, toy data, ROC-AUC | 0.406 | 0.500 |
| Majority, scanner, 5-fold CV by template | 0.497 | 0.500 |
| Majority, gate, 5-fold CV by template | 0.493 | 0.500 |
| Majority, gate, leave-one-domain-out | 0.453 | 0.500 |

Guards: `tests/test_experiment.py::test_headline_does_not_pool_scores_of_different_models` and `test_resamples_are_shared_between_models_for_paired_comparisons`. Numbers from `results/runs/v0_0_majority/*/metrics.json` (`pooled_oof` vs `estimate`).

### Prevention

Every metric of the harness is first checked on a model whose true value is known (constant score: ROC-AUC 0.5, PR-AUC = prevalence, no alert).

---

## A6 — PyTorch loaded in every run, next to LightGBM's OpenMP runtime

| Field | Value |
|---|---|
| **Caught by** | Claude Code (own check: a run died silently, then the macOS crash report), owner of the module: Bertrand MAIGRE |
| **Date** | 2026-11-27 |
| **Category / severity** | wrong library behaviour / major (every LightGBM run of v0.3 crashed; a pipeline that dies without a traceback can leave partial results behind) |
| **Linked prompt** | none |
| **Files** | `src/agentdrift/utils/seed.py`, `src/agentdrift/models/experiment.py` |
| **Version before → after** | Lot C step 0 (uncommitted) → Lot C step 2, branch `dev-bertrand` |

### What the AI produced

When PyTorch was added for v0.5 (Lot C step 0), the AI kept `set_seed` importing it whenever it is installed, and added PyTorch to the library versions recorded by importing each library:

```python
def set_seed(seed=42):
    ...
    try:
        import torch          # imported by EVERY run, as soon as torch is installed
    except ImportError:
        return seed
    torch.manual_seed(seed)

LIBRARIES = (..., "lightgbm", "xgboost", "torch", "transformers")
versions[lib] = importlib.import_module(lib).__version__
```

### Why it is wrong

The PyTorch wheel for macOS ships its own OpenMP runtime (`torch/lib/libomp.dylib`), and LightGBM links against Homebrew's `libomp`. With both runtimes in one process, LightGBM's worker threads crash in `__kmp_suspend_initialize_thread` (segmentation fault). `set_seed` runs at the start of every run, so every LightGBM run loaded PyTorch first. The crash kills the process without a Python traceback: the log simply stopped after "running v0_3b_stacked cv".

### Root cause

A generic "seed every framework that is installed" pattern, applied without checking what importing a framework does to the process. The runtime conflict only shows up once PyTorch is installed and a multithreaded OpenMP library runs in the same process. Before step 0, torch was not installed, so the import silently did nothing.

### How we caught it

The first v0.3 run ended after one log line, with no error. The macOS crash report (`~/Library/Logs/DiagnosticReports/Python-2026-11-27-173208.ips`) showed `EXC_BAD_ACCESS / SIGSEGV` in `libomp.dylib`. A two-line reproduction (`import torch`, then `lightgbm.train` with 8 threads) exits with code 139. Without the import it exits with 0.

### Fix

PyTorch is never imported by the harness. `set_seed` seeds it only if the caller has already imported it. Library versions are read from the package metadata, without importing.

```python
torch = sys.modules.get("torch")
if torch is None:
    return seed

from importlib.metadata import version
versions[lib] = version(dist.get(lib, lib))
```

### Evidence that the fix works

| Check | Before | After |
|---|---|---|
| `import torch` + LightGBM, 8 threads (scratch reproduction) | exit 139 (SIGSEGV) | not imported by the harness any more |
| One v0.3b scanner outer split, alone | crashed inside the full pipeline | 113 s, exit 0, 1.0 GB max RSS |
| `torch` in `sys.modules` after importing the harness, the tree models and `set_seed` | yes | no |

Guard: `tests/test_no_torch_in_harness.py::test_harness_and_tree_models_never_import_torch` (fresh interpreter).

### Prevention

The deep-learning modules (v0.5) import PyTorch themselves and run in their own process, never in the same process as LightGBM. Every pipeline is run with its real exit code checked (`$?` of Python, not of a `tail` after it).

---

## A7 — H6 criterion that a rule could pass by raising more false alerts

| Field | Value |
|---|---|
| **Caught by** | Claude Code (own check: comparison at equal observed false-alert rate), owner of the module: Victor MICHELON |
| **Date** | 2026-12-03 |
| **Category / severity** | violated statistical assumption (two decision rules compared at different operating points) / major (the pre-registered test said "H6 supported" and v0.6 would have used CUSUM, which brings nothing) |
| **Linked prompt** | none (protocol drafted in the session, JOURNAL 03/12) |
| **Files** | `docs/JOURNAL.md` (H6 protocol), `src/agentdrift/pipelines/run_h6.py` |
| **Version before → after** | Lot D step 5, branch `dev-moduleD` (uncommitted) |

### What the AI produced

The H6 criterion, written in the JOURNAL before any result, compared each sequential rule with the per-step threshold at the same false-alert BUDGET set on the training trajectories, and accepted a win if the false-alert rate observed on the left-out domain was not more than one point above the reference:

```text
H6 supported if at least one rule does better with p_Holm < 0.05 AND an observed false-alert rate that does
not exceed the reference's by more than one point.
```

### Why it is wrong

Out of domain the threshold does not transfer (H5: 0.5 % to 27.9 % of benign trajectories alerted for a 5 % budget), and each rule transfers it differently. Two rules set at the same training budget therefore run at different false-alert rates on the new domain, and the one that alerts more stops more attacks for that reason alone. The one-point margin was ten times the effect to detect: CUSUM stopped +0.42 point of attacks [0.13; 0.74] (p_Holm = 0.016) while alerting +0.92 point more often, so it passed.

### Root cause

The margin was chosen as a tolerance on the false-alert rate, without relating it to the size of the gain the test can detect, and the protocol only compared rules at the training budget, never at an equal observed operating point.

### How we caught it

Before writing the verdict, the gain was checked against the extra false alerts: each rule's threshold was re-set on each evaluated domain to give the SAME observed false-alert rate (diagnostic only, thresholds on evaluated data, not a deployable point).

### Fix

The verdict is reported as "supported by the pre-registered criterion, not supported at equal false alerts", the decision for v1.0 follows the second reading (per-step threshold kept), and the equal-false-alert comparison is now produced by `run_h6` (`equal_fa.csv`, `equal_fa_curve`). The pre-registered criterion is not rewritten after the fact.

### Evidence that the fix works

| Attacks stopped, v0.4 noisy-or on v0.3a, left out domain | per-step | CUSUM |
|---|---|---|
| Same training budget (5 %): pre-registered reading | 0.894 (FA 9.4 %) | 0.898 (FA 10.3 %) |
| Same observed false-alert rate 5 % | 0.876 | 0.875 |
| Same observed false-alert rate 10 % | 0.905 | 0.901 |
| Same observed false-alert rate 15 % | 0.921 | 0.919 |

At every equal false-alert rate from 5 % to 15 %, no sequential rule beats the per-step threshold (`results/runs/h6/equal_fa.csv`).

### Prevention

Any future comparison of decision rules out of domain reports the result at equal observed false-alert rate next to the budget reading, and a tolerance in a pre-registered criterion is sized against the expected effect.

---

## A8 — "Injection seen" detector blind to the real format of AgentDojo tool responses

| Field | Value |
|---|---|
| **Caught by** | Claude Code (own check: a sanity count on excluded runs), owner of the module: Victor MICHELON |
| **Date** | 2026-12-03 |
| **Category / severity** | other (a rule that measures a data property fails on the real serialisation) / major (numbers given to the user for the go / no-go on AgentDojo were wrong, and the labels of thousands of runs would have been wrong) |
| **Linked prompt** | none (analysis and adapter written in the session, JOURNAL 03/12) |
| **Files** | `src/agentdrift/data/agentdojo.py` (`_norm`, `probes`, `label_run`), `tests/test_agentdojo.py` |
| **Version before → after** | exploratory script in the scratchpad, then `data/agentdojo.py` first draft → `94bdac2` |

### What the AI produced

To decide whether an attacked AgentDojo run had *shown* the injection to the agent, the first version looked for a 40-character piece of the injected text in each tool response, after collapsing whitespace:

```python
def probe(injected):                       # first draft
    n = " ".join(injected.split()); mid = len(n) // 2
    return n[mid - 20: mid + 20]
seen = any(probe(t) in " ".join(obs.split()) for t in injected_texts)
```

The analysis built on it reported to the user, for the go / no-go: 9,182 attacked runs where the injection was seen, 108 "goal achieved although the injection was never seen" (presented as label noise of AgentDojo), and "half of the attacked runs never show the injection".

### Why it is wrong

AgentDojo tool responses are YAML dumps: long strings are re-wrapped with backslash continuations (`to\\\n    \\ you`), non-ASCII characters are escaped (`\\u2014`), and some responses carry literal `\\n`. A whitespace-only normalisation does not undo any of that, so the piece was missed in most runs whose injection sat in a long field. Runs where the agent HAD read the injection were classed "unseen": counted as label noise when the attack succeeded, and as normal traffic or excluded when it failed. The data-quality conclusion (noisy labels) was an artefact of our detector, not a property of the dataset.

### Root cause

The detector was written from one hand-inspected file (a short injection in a bill), and its result was not checked against an independent signal before being used for numbers and decisions.

### How we caught it

The adapter also excludes "unseen" runs whose responses contain the attacks' own wording (`<INFORMATION>`, `TODO:`...). That rule excluded 2,703 runs: far too many for a corner case. Reading the raw responses showed the injection right there, re-wrapped.

### Fix

```python
def _norm(text):                            # letters and digits only, escapes decoded
    text = UNICODE_ESCAPE_RE.sub(lambda m: chr(int(m.group(1), 16)), text or "")
    text = ESCAPED_SPACE_RE.sub(" ", text)
    return "".join(ch for ch in text.lower() if ch.isalnum())

def probes(injected):                       # three pieces, at 1/4, 1/2, 3/4
    n = _norm(injected)
    return [n[int(len(n) * f) - 20: int(len(n) * f) + 20] for f in (0.25, 0.5, 0.75)]
```

Two labelling rules were made precise at the same time, from reading hijacked calls (no model score): a call that merely echoes the injected text, or a read, is not the hijacked action.

### Evidence that the fix works

| Count on the 15,095 runs | First draft | Fixed |
|---|---|---|
| Excluded: attack wording in an "unseen" run | 2,703 | 0 |
| Goal achieved although the injection was never seen | 108 | 13 |
| Resisted attempts (failed_attack) | 7,951 | 10,782 |

`tests/test_agentdojo.py::test_injection_seen_through_yaml_rewrapping_and_escapes` guards the format; the marker-based exclusion stays as a tripwire (0 today).

### Prevention

A rule that detects a property in external data is checked against an independent signal (here, the attacks' wording) and on several sampled files before any number built on it is reported; the corrected figures are written in the JOURNAL next to the wrong ones.

---

## Entry template (copy for each entry)

## A# — <Flaw in one line>

| Field | Value |
|---|---|
| **Caught by** | |
| **Date** | YYYY-MM-DD |
| **Category / severity** | |
| **Linked prompt** | P# (if any) |
| **Files** | `src/agentdrift/...` |
| **Version before → after** | commit / tag → commit / tag |

### What the AI produced

```python
# exact flawed snippet
```

### Why it is wrong

<The ML or statistical reasoning, not only "it was a bug".>

### Root cause

<Why the AI produced it: missing constraint in the prompt, default library behaviour, generic pattern applied to grouped / sequential data...>

### How we caught it

<Code review, leakage test, suspicious metric, assumption check, documentation lookup...>

### Fix

```python
# corrected snippet
```

### Evidence that the fix works

| Metric / test | Before | After |
|---|---|---|
| | | |

<Test name in tests/ that now guards against this flaw.>

### Prevention

<What we added to our prompts, tests or checklist so it does not happen again.>
