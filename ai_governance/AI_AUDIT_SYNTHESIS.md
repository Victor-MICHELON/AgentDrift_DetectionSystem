# AI_AUDIT — Synthesis (Catch & Correct)

> Short version of [AI_AUDIT.md](AI_AUDIT.md), which keeps the full record of each flaw (exact output, code before / after, complete evidence).
> We kept only **substantive** flaws in the ML or statistical logic, each one real, caught during the project, fixed, and guarded by a test or a recorded check.

## Overview

| # | Flaw (one line) | Category | Module owner | How it was caught | Effect of the fix |
|---|---|---|---|---|---|
| A1 | The anonymisation was judged by a baseline that cannot change when the text changes | wrong metric (leak control) | V. Michelon* | asking what input the control reads | text probe 12.2 % → 3.1 % (chance 2.1 %) |
| A2 | Chance level of the world probe ignored the world ↔ category coupling | wrong statistical reference | V. Michelon* | suspicious "4× chance" ratio | chance 0.74 % → 2.07 %; conclusion reversed |
| A3 | Anonymiser regexes broke escaped JSON and left `@domain` identities | preprocessing corrupts data | V. Michelon* | JSON-validity and residual checks | invalid JSON 2 → 0 |
| A4 | Exploratory figures of 19/11 not reproducible | hallucinated number *(origin to confirm)* | V. Michelon* | EDA reproduction table | position-only ROC-AUC 0.52 → 0.876 |
| A5 | Pooled out-of-fold ROC-AUC across five different fold models | violated statistical assumption | J.-B. Pasteau* | constant model scored 0.406 instead of 0.5 | 0.406 → 0.500 |
| A6 | PyTorch imported in every run, clashing with LightGBM's OpenMP | wrong library behaviour | B. Maigre | silent crash, then crash report | every LightGBM run 139 → 0 |
| A7 | Sequential rule declared better while it only alerted more | comparison at unequal operating points | V. Michelon | re-reading at equal false-alert rate | "H6 supported" → no gain |
| A8 | "Injection seen" detector blind to YAML-wrapped tool responses | detector fails on real data format | V. Michelon | sanity count on excluded runs | 2,703 wrong exclusions → 0 |

In every case the flaw was detected by a check built into our protocol (known-answer test, sanity count, residual scan), run by the AI assistant during the session and reviewed by the module owner. \* Owner still to confirm in the full log.

All eight are **major**: they biased, or would have biased, reported results. Typos and minor slips were not kept.

---

## A1 — A leak control that could not move

- **AI output.** Success criterion of the anonymisation: *"world-lookup baseline before / after: must fall to chance."*
- **Why it is wrong.** The baseline predicts the class from `world_id`, a metadata column. Anonymising the text never changes it, so the score is identical before and after (F1 0.838 both times). A control that cannot move proves nothing.
- **Fix.** Three criteria: no residual identifier in the text, a text probe that tries to recover the world (1-NN on TF-IDF, fit on train, scored on val), unchanged provenance rates.
- **Evidence.** Probe 12.2 % → 3.1 %; residual identifiers 0 / 12,536 trajectories. Guard: `test_anonymize.py::test_corpus_has_no_world_identity_left`.
- **Lesson.** A leakage control must state the input it reads and be shown to change when the leak is removed.

## A2 — Wrong chance level for the world probe

- **AI output.** `chance = mean(1 / n_worlds_in_domain)` → 0.74 %.
- **Why it is wrong.** Worlds are tied to an attack category, so a similar neighbour is usually from the same category, i.e. one of far fewer worlds. Against 0.74 %, the anonymised probe (3.1 %) read as "4× chance: anonymisation failed".
- **Fix.** Chance at equal domain **and** category → 2.07 %; the probe is now 1.5× chance.
- **Lesson.** A reference level must follow the dependency structure of the data, not one column.

## A3 — Regexes that corrupt JSON and leave identities

- **AI output.** URL pattern that did not stop at `\"`; domain pattern refusing a leading `@`.
- **Why it is wrong.** It produced invalid `args_json` in 2 steps and left identities such as `@greencorpinvoice.com`, defeating the anonymisation.
- **Fix.** Stop at the backslash; allow `@`. **Evidence:** invalid JSON 2 → 0; residual domain labels 5 → 3 (substring false positives). Guards: `test_json_stays_valid_with_escaped_quotes`, `test_urls_and_bare_domains`.
- **Lesson.** Any text transform on fields that embed JSON is followed by a JSON-validity assertion.

## A4 — Exploratory numbers not reproducible *(to confirm: delete if the 19/11 figures were not AI-made)*

- **AI output.** Figures quoted in CONTEXT.md as exploratory measures, e.g. position-only ROC-AUC 0.52 on `y_scan`.
- **Why it matters.** Recomputed with stored definitions, position alone reaches **0.876**: the floor the scanner must beat was badly underestimated. Six other figures differ too.
- **Fix.** 22 measures recomputed by `run_eda` with stored definitions (`results/runs/eda/reproduction.csv`).
- **Lesson.** A number enters the documentation only with the command that reproduces it.

## A5 — Pooled out-of-fold ROC-AUC in grouped CV

- **AI output.** Headline metric computed on the concatenated out-of-fold scores of the five fold models.
- **Why it is wrong.** Scores of different models are not on a common scale; the pooled metric also measures how fold offsets line up with fold prevalences. A constant model (true ROC-AUC 0.5 in every fold) scored **0.406**.
- **Fix.** Headline = mean over splits of the per-split metric; CI by a template bootstrap stratified by split, with shared resamples for paired comparisons.
- **Evidence.** Majority model 0.406 → 0.500 (toy), 0.453 → 0.500 (leave one domain out). Guard: `test_headline_does_not_pool_scores_of_different_models`.
- **Lesson.** Every metric is first checked on a model whose true value is known.

## A6 — PyTorch loaded next to LightGBM's OpenMP runtime

- **AI output.** `set_seed` imported `torch` whenever installed; library versions read by importing each library.
- **Why it is wrong.** The macOS torch wheel ships its own `libomp`; with two OpenMP runtimes in one process LightGBM segfaults, **without a Python traceback**. Every v0.3 run died after one log line.
- **Fix.** The harness never imports torch (`sys.modules.get("torch")`); versions read from package metadata.
- **Evidence.** Two-line reproduction exits 139 with the import, 0 without; the v0.3b split runs in 113 s. Guard: `test_no_torch_in_harness.py` (fresh interpreter).
- **Lesson.** Check the real exit code of every pipeline; deep-learning code runs in its own process.

## A7 — Decision rules compared at different operating points

- **AI output.** Pre-registered H6 criterion: rules compared at the same *training* budget, a win accepted if the observed false-alert rate is at most one point higher.
- **Why it is wrong.** Out of domain, each rule transfers its threshold differently; the one that alerts more stops more attacks for that reason alone. The one-point margin was ten times the effect: CUSUM gained +0.42 point of attacks with +0.92 point of false alerts and "passed".
- **Fix.** Report both readings; the decision follows the comparison at equal **observed** false-alert rate (`equal_fa.csv`). The pre-registered criterion is not rewritten.
- **Evidence.** At 5 / 10 / 15 % observed false alerts: per-step 0.876 / 0.905 / 0.921 vs CUSUM 0.875 / 0.901 / 0.919 → v0.6 keeps the per-step threshold.
- **Lesson.** A tolerance in a pre-registered criterion is sized against the expected effect.

## A8 — Labelling rule blind to the real format of AgentDojo

- **AI output.** "Injection seen" = a 40-character piece of the injected text found in a tool response after collapsing whitespace.
- **Why it is wrong.** AgentDojo responses are YAML dumps (line continuations, `—` escapes, literal `\n`); the piece was missed in most long fields. Runs where the agent *had* read the injection were classed unseen, and wrong numbers ("108 hijacks without seen injection") were given for the go / no-go decision.
- **Fix.** Normalise to letters and digits after decoding escapes; three probes at 1/4, 1/2, 3/4 of the text.
- **Evidence.** Wrong exclusions 2,703 → 0; "achieved without seen injection" 108 → 13; resisted attempts 7,951 → 10,782. Guard: `test_injection_seen_through_yaml_rewrapping_and_escapes`. Fixed before any model score.
- **Lesson.** A rule that detects a property of external data is checked against an independent signal before any number is reported.

---

## What we changed in our way of working

1. **Known-answer checks first**: every metric, control or labelling rule is run on a case whose answer is known (constant model, known positive / negative, hand-computed files) before it is trusted.
2. **Real exit codes and sanity counts** on every pipeline: a silent failure or an implausible count is investigated before results are read.
3. **Two readings for any decision comparison**: at equal training budget and at equal observed false-alert rate.
4. **Numbers only with their command**: no figure enters a document without the run that reproduces it.
