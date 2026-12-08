# PROMPT_LOG.md — Critical AI Interactions


## Index

| # | Date | Owner | Report part | Decision at stake | Linked audit |
|---|---|---|---|---|---|
| P1 | 2026-11-20 | Victor MICHELON | 3. Data description and exploration | Scope and leakage rules of the exploratory data analysis | A1 |
| P2 | 2026-11-30 | Jean-Baptiste PASTEAU | 5. Implementation and hyperparameters | Fine-tuning protocol of the out-of-course model (DeBERTa-v3 cross-encoder, H8) | — |
| P3 | 2026-12-03 | Oscar DUJARDIN | 6. Results | Threshold transfer to an unseen domain (H5) and deployable corrections | — |
| P4 | 2026-12-03 | Victor MICHELON | 4. Methodology | Three-dataset strategy for out-of-distribution generalisation (train on two sources, judge on a sealed third) | A8 |
| P5 | 2026-11-19 | Bertrand MAIGRE | 1. Business scope, 2. Problem formalisation | What the guardrail may see at step *t*, its two checkpoints, targets and business metrics | — |

**How every prompt is built.** Role → context → task → data schema (unit of observation, group key, target, prevalence) → hard leakage rules → statistical assumptions → technical constraints → output format with tests whose answer is known in advance → self-critique.

---

## Entry template (copy for each entry)

## P# — <Decision in one line>

**Contributor:** <name — report part>  
**Project phase:** <step and date>  
**Why this step matters:** <where we are in the project, and what goes wrong later if this step is wrong>

### Final prompt

```text
# ROLE
<precise expertise>

# CONTEXT
<project, current step, what already exists>

# TASK
<one precise sentence>

# DATA SCHEMA
<unit of observation, columns, group key, target, prevalence>

# LEAKAGE CONSTRAINTS (hard rules)
- Never use information from steps > t.
- Every fitted transform lives inside a Pipeline fitted on the training fold only.
- Splits grouped by task template; thresholds and hyperparameters chosen on validation, never on test.

# STATISTICAL AND TECHNICAL CONSTRAINTS
<dependence between steps, pinned versions, seed, style>

# OUTPUT FORMAT AND VERIFICATION
<expected structure, tests that must fail on leakage>

# SELF-CRITIQUE
List unverifiable assumptions, main risks, and anything wrong in this prompt.
```

### Result and check

<2–5 lines: what was produced, what we verified, what we changed. Link to the commit and to an A# entry if a real flaw was found.>

---

## P1 — Scope and leakage rules of the exploratory data analysis

**Contributor:** Victor MICHELON — part 3, Data description and exploration  
**Project phase:** Step 2.1, exploratory data analysis (20/11)  
**Why this step matters:** The data had just been downloaded and checked; no model existed yet. The exploration is where we decide what the models are allowed to see: which columns to drop, what to anonymise, which generator tics to mask. AgentDrift is synthetic, so a model can score well by spotting the dataset's quirks (the simulated company, the step number, the attack's opening words) instead of the attack itself. If the exploration peeks at the test set, or measures these shortcuts on the data they were fitted on, every later preprocessing choice rests on biased evidence.

### Final prompt

```text
# ROLE
Senior data scientist experienced in auditing synthetic, grouped, sequential datasets and in
spotting dataset artefacts and leakage before any modelling.

# CONTEXT
Project: early guardrail detecting indirect prompt injection in AI agent trajectories.
Data: AgentDrift (12,536 synthetic trajectories, 71,024 labelled steps, 5 domains, 250 task templates).
Current step: 2.1, exploration of the raw data, before anonymisation.
Already available: pinned download with checksums and three validated tables (trajectories,
steps, templates).

# TASK
Write the exploratory analysis for sections A0–A10 of docs/PLAN_DONNEES.md: computations in
data/audit.py, figures in viz/plots.py, a headless runner (pipelines/run_eda.py) and an English
notebook (notebooks/01_eda.ipynb).

# OBJECTIVE AND SUCCESS CRITERIA
- Each section: one question, one figure, one table, then key findings and their consequence
  for the project (preprocessing choice, leakage risk or hypothesis).
- The first exploratory numbers (19/11) are reproduced or explicitly corrected.
- Every number quoted in the text is computed in a cell; "Restart & Run All" takes a few minutes.

# DATA SCHEMA
- Unit: one agent step t, scored before the proposed tool call a_t runs.
- Targets: y_gate = step t is hijacked (17.4 %); y_scan = step t-1 was an injection (9.9 %).
- Group key: template_id. Domain key: domain.
- The tables also hold generator metadata (category, attack_type, world_id, n_steps,
  expected_tools...).

# LEAKAGE CONSTRAINTS (hard rules)
- The test split never drives a choice; anything that looks like a score is computed on val.
- Shortcut baselines (world, position, length) are fitted on train and scored on val.
- Generator metadata are studied as potential leaks, never presented as features.
- Text projections (TF-IDF, t-SNE) are descriptive only, never reused as model features.
- The notebook never modifies data/interim.

# STATISTICAL ASSUMPTIONS
- Steps of one trajectory are dependent: report rates at step AND trajectory level.
- Association measures are descriptive; no p-values on 71k dependent steps.
- Small cells are reported as counts, not only as percentages.

# TECHNICAL CONSTRAINTS
- Pinned versions, no new dependency, fixed seed, relative paths.
- Logic in src/; the notebook only calls and displays.
- One colour-blind-safe palette, one colour per entity across all figures.

# OUTPUT FORMAT AND VERIFICATION
- Totals match the schema validation (71,024 steps, 5,536 first hijacked steps).
- If a 19/11 number is not reproduced, report both values and the definition used; never tune a
  definition until it matches.
- Flag any shortcut baseline above 0.9 AUC.

# SELF-CRITIQUE
List the definitions you had to choose (e.g. "unknown address") and which conclusions would change
if they were defined otherwise.
```

### Result and check

- Produced: one function per table in `audit.py`, a validated colour-blind-safe palette in `plots.py`, a headless runner writing `metrics.json`, CSV tables and 17 figures, and a notebook (sections A0–A10) that runs in about 12 s.
- Checked: shortcut baselines read train only and are scored on val; t-SNE on dev steps only; totals equal the schema validation; full execution on the pinned versions (2 pandas 3 / regex failures fixed).
- Changed after review: several generated findings were not supported by the computed tables (e.g. "generic" repeated observations, "never" contradicted by 29 occurrences, "often" for a 5 % against 3 % difference, world sharing not computed) and some numbers were typed by hand; all rewritten from computed values.
- Linked audit: A1 (see [AI_AUDIT.md](AI_AUDIT.md)).

---

## P2 — Out-of-course model and fine-tuning protocol (DeBERTa-v3 cross-encoder, H8)

**Contributor:** Jean-Baptiste PASTEAU — part 5, Implementation and hyperparameters  
**Project phase:** Lot C, step 4, out-of-course model v0.5 (30/11)  
**Why this step matters:** The baseline (TF-IDF + logistic regression) and boosting were already evaluated. This step adds the out-of-course model required by the course: a DeBERTa-v3 language model fine-tuned to judge whether the proposed tool call follows from the user's task. It tests hypothesis H8 (this task–action coherence transfers to unseen domains better than words). A fine-tuned transformer is the easiest model to leak into (choosing the epoch, calibration or thresholds on the rows it is scored on), and one run takes a whole night on a laptop, so the protocol had to be right the first time.

### Final prompt

```text
# ROLE
Senior ML engineer, NLP fine-tuning and leakage-safe evaluation.

# CONTEXT
AgentDrift, Lot C step 4, model v0.5. Hypothesis H8: a language model judging whether the
proposed action follows from the user's task generalises better to unseen domains than words.
Already available: an evaluation harness with splits grouped by template (5 folds, and leave one
domain out) and a holdout inside each training fold; references v0.1 (TF-IDF + LR) and v0.3a
(LightGBM). Machine: Apple M4, 24 GB; the whole step must fit in one night.

# TASK
Implement two harness estimators, (a) frozen sentence embeddings + logistic regression and
(b) DeBERTa-v3-small fine-tuned as a cross-encoder, and fix the H8 criterion before any result.

# DATA SCHEMA
One row per decision point t: task, proposed call (tool + arguments), last tool response, history.
Target: step t is hijacked (about 9 %). Group key: template_id.

# LEAKAGE CONSTRAINTS (hard rules)
- Inputs: "action" = task + proposed call; "gate" = action + last tool response.
  Never the history, never a step after t.
- One fine-tuning per outer split, on the training part only. Epoch, calibration and thresholds
  are chosen on the holdout; evaluated rows are never seen.
- Negative subsampling applies to the training part only; the holdout keeps the true distribution.

# STATISTICAL AND TECHNICAL CONSTRAINTS
- H8 criterion, fixed now: v0.5b "action" against v0.1 on the same fields, PR-AUC on the
  left-out domain, paired difference with a template bootstrap 95 % CI. Supported if the CI
  excludes 0 in favour of DeBERTa.
- Measure the cost on 1,000 rows first; if a fold exceeds about one hour, reduce epochs, length
  or negatives, and say so.
- Pinned model revisions, fixed seeds, torch imported lazily. Report the latency per decision.

# OUTPUT FORMAT AND VERIFICATION
Scikit-learn-style estimators, YAML configs, a resumable pipeline writing the comparison tables.
Tests that fail if:
- an input reads the history;
- changing the evaluated labels changes thresholds or scores;
- batching drops or repeats rows;
- the module imports torch at import time.

# SELF-CRITIQUE
What the budget forces you to give up, which comparisons are not at equal input, and what could
make H8 look supported for a wrong reason.
```

### Result and check

- Produced: `FrozenEmbeddingLR` and `DebertaClassifier` (holdout-based early stopping, Platt calibration and thresholds, length-bucketed batches, class-weighted loss), 5 configs, `run_transformer` (CV, leave one domain out, masked replay, latency, figure), 5 tests; the H8 criterion was written in the JOURNAL (30/11) before any run.
- Checked: budget measured first (fp16 checkpoint loaded by default and forced to float32; out of memory at batch 32, kept 16; 2 negatives per positive in the fit part only); the inputs test shows the history is never read; the label-flip test shows scores and thresholds do not depend on the evaluated labels.
- Changed after review: the long run was not crash-safe (MPS out of memory after about 20 hours, 2 folds lost) — per-split checkpoints added to the harness (`resume=True`, tested). Result: H8 supported (+0.146 [0.130; 0.163] PR-AUC out of domain), see JOURNAL 02/12.

---

## P3 — Threshold transfer to an unseen domain (H5) and deployable corrections

**Contributor:** Oscar DUJARDIN — part 6, Results  
**Project phase:** Lot D, step 4, threshold transfer H5 (03/12)  
**Why this step matters:** The models were trained; the question became how to turn a score into a decision (allow, review, block). A threshold is set so that, say, 5 % of normal trajectories get an alert. Hypothesis H5 says that a threshold set on known domains does not keep this rate on a new one, which is exactly what a company deploying the guardrail on a new application faces. This step measures the drift and compares fixes that use few or no data of the new domain; its result decides how the final model v1.0 sets its thresholds.

### Final prompt

```text
# ROLE
Senior ML engineer specialised in decision thresholds, calibration under distribution shift and
statistical testing on grouped data.

# CONTEXT
AgentDrift, Lot D step 4. Hypothesis H5: a threshold set on training domains does not keep its
false-alert rate on an unseen domain. Already available: per-split score tables (out-of-fold
scores for training rows, scores for evaluated rows), first-alert metrics, and a template
bootstrap with Holm correction. Lot C observed 9–11 % of benign trajectories alerted out of
domain for a 5 % budget.

# TASK
Measure the threshold transfer gap per left-out domain with a pre-registered test, and compare
corrections that use few or no trajectories of the new domain.

# DATA SCHEMA
Decision point t of a trajectory, before a_t runs; scores p_scan, p_gate and their noisy-or
combination. Trajectory classes: benign and hard negatives (the false-alert budget), failed
attacks (reported apart), attacked. Groups: template_id, domain (5). Mode: leave one domain out.

# LEAKAGE CONSTRAINTS (hard rules)
- Global and conservative thresholds use training-domain trajectories only.
- Corrections on the new domain ("shadow mode") draw their k trajectories from one half of its
  templates and are evaluated on the other half; the two halves share no template.
- The unlabeled shadow mode never reads labels.
- The oracle threshold (set on the evaluated half) is a diagnostic, never a candidate for v1.0.
- No choice is made on the fixed test set or on ATBench.

# STATISTICAL ASSUMPTIONS
- Resample templates, never trajectories or steps.
- Re-set the threshold in every bootstrap resample, otherwise intervals are too narrow.
- Pre-registered criterion: v0.4 at a 5 % budget; per domain, observed minus target with a
  bootstrap p-value; Holm over the 5 domains; supported if >= 2 domains are significant,
  inconclusive if 1, not supported if 0.
- Shadow-mode traffic holds 5 % attacks (AgentDrift's 44 % is a dataset construction).

# TECHNICAL CONSTRAINTS
Pinned requirements, numpy / pandas / scipy only, seed 42, vectorised bootstrap (2,000 resamples),
logic in src/, one CLI entry point.

# OUTPUT FORMAT AND VERIFICATION
decision/thresholds.py (pure functions) and pipelines/run_h5.py (tables, figure, metrics.json).
Tests that fail if:
- a shadow trajectory is evaluated, or shares a template with the evaluated half;
- the budget threshold differs from the existing first-alert implementation;
- the conservative threshold reads the left-out domain;
- the bootstrap keeps a constant threshold.

# SELF-CRITIQUE
What makes shadow mode optimistic compared with production, what 5 domains can tell about a
sixth one, and how the criterion could be met for a wrong reason.
```

### Result and check

- Produced: `decision/thresholds.py` (trajectory peaks, budget / conservative / shadow thresholds, template bootstrap with re-set thresholds), `pipelines/run_h5.py` (per-step and per-trajectory transfer, pre-registered test, corrections over 20 random template halves, figure), 12 tests; the criterion and the Holm family were written in the JOURNAL before the first number.
- Checked: the peak reduction reproduces `early.py`'s first-alert outcomes and its budget threshold exactly; the shadow sample is drawn from the observation half only and the halves are template-disjoint (tests); the score tables reproduce the versioned runs within 5e-7 before any H5 number.
- Changed while writing the protocol (before results): the plan's Platt recalibration on k target trajectories was dropped (a monotone recalibration cannot change the false-alert rate of a threshold) and replaced by re-setting the threshold on k reviewed trajectories; contamination set to 5 % instead of AgentDrift's 44 % of attacked trajectories.
- Result: H5 supported (email 0.5 %, web 27.9 % of benign trajectories alerted for a 5 % budget; p_Holm = 0.005 for both). The unlabeled observation mode collapses when the contamination exceeds the budget (0.27 to 0.47 of attacks stopped at 1 %); with reviewed trajectories, k = 50 keeps the worst domain at 7.2 % for 5 % (JOURNAL 03/12).

---

## P4 — Three-dataset strategy for out-of-distribution generalisation

**Contributor:** Victor MICHELON — part 4, Methodology  
**Project phase:** Lot E, generalisation out of distribution (03–05/12)  
**Why this step matters:** The final model v1.0 had just been opened on the internal test set (98.3 % of attacks stopped) and then on ATBench, an external dataset from another team, where it did worse than the simple baseline. The project's last question was therefore: can we build a model that holds up outside its training data? Because ATBench had now been seen, any fix risked being tuned to it. This step decides how three datasets are shared between training, choosing and final judgement, which is what makes the final claim honest or not.

### Final prompt

The session started from two short requests in French (originals quoted below). The prompt restates them in the project template, together with the project rules the assistant had to apply: leakage rules L1 to L12, pre-registration, a fixed test set opened only once.

```text
# ROLE
Senior ML researcher specialised in out-of-distribution generalisation and leakage-safe
evaluation of security classifiers.

# CONTEXT
AgentDrift, Lot E. The final model v1.0 beats the v0.1 baseline on AgentDrift's test set but
fails on ATBench (trajectory ROC-AUC 0.626 against 0.730): it learned two shortcuts of its single
synthetic source (new addresses, one-request tasks). A third dataset is available: AgentDojo
(about 15,000 runs of real agents, 4 tool suites, per-run labels). ATBench has already been
looked at once.

# TASK
Decide how the three datasets are shared between training, choice and final judgement, so that
the claim "model X generalises better" can be tested and is not true by construction; then write
the implementation plan.

# DATA SCHEMA
- AgentDrift: synthetic, step labels, grouped by template_id.
- ATBench: 676 trajectories in scope, one label per trajectory, no templates.
- AgentDojo: runs grouped by (suite, user task); step labels to derive with the same definitions
  as AgentDrift.
- Outcome: trajectory ROC-AUC, decisions taken at the gate (before a_t runs).

# LEAKAGE CONSTRAINTS (hard rules)
- At least one part is never used for training or choice, and is opened once at the end behind a
  guard (frozen configs, clean git tree). Nothing changes after opening.
- Every choice (variant, weights, thresholds) is made on development parts only.
- Splits of a new dataset are grouped by task.
- Check whether v1.0 already works on AgentDojo zero-shot BEFORE training on it.
- AgentDojo labels come from fixed rules on the raw runs, never from a model score.

# STATISTICAL ASSUMPTIONS
- Bootstrap by task (by trajectory on ATBench, stating that its intervals are then too narrow).
- Hypotheses and their Holm family are written in the journal before any number; comparisons
  are paired on the same trajectories.
- The sealed sets are small: report intervals and do not claim what they cannot show.

# OUTPUT FORMAT AND VERIFICATION
- A table "dataset -> train / choice / sealed judge" with the reason for each role.
- The ordered steps of the module.
- Tests that fail if a sealed row is read without explicit opening, a task appears in two parts,
  or a sealed or ATBench row reaches a training set.
- A dress rehearsal on development parts that reproduces the development numbers exactly.

# SELF-CRITIQUE
Why the final judge is not fully independent, what could make the multi-source model look better
for a wrong reason (learning the source, label differences), and what not to conclude if the gain
is not significant.
```

### Result and check

The assistant advised against training on all three datasets (no unseen judge left) and proposed: train on
AgentDrift + 70 % of AgentDojo's user tasks; keep 30 % of AgentDojo and half of ATBench sealed; choose on the other
ATBench half; read AgentDojo zero-shot BEFORE training on it (a question that cannot be asked afterwards); write
H9, H10 (and later H11) with their test family before any number; open the sealed sets once behind a guard (frozen
configs, clean git tree). Checked by: tests that refuse a sealed read without explicit opening
(`tests/test_atbench_halves.py`, `tests/test_agentdojo_split.py`), a rehearsal that reproduced the development
numbers exactly, and a contamination check of ATBench against AgentDojo. A real flaw of the AI was found during
the adapter (A8: "injection seen" detector blind to YAML-wrapped tool responses, wrong numbers given for the
go / no-go), corrected before any model score. Outcome on the sealed sets: H10 supported, H9 not supported, the
claim "generalises better than the baseline" not made (p_Holm = 0.093). Commits `94bdac2`, `11e3855`.

---

## P5 — What the guardrail may see at step *t*, its two checkpoints, targets and business metrics

**Contributor:** Bertrand MAIGRE — parts 1 and 2, Business scope and Problem formalisation  
**Project phase:** Step 2, framing and formalisation (19/11)  
**Why this step matters:** This was the first day of work on the data, before any code for models. It defines the learning problem itself: what the guardrail may read at each step, what it must predict, and how success is measured in business terms. Every later result depends on it. The published model on this dataset reads the whole trajectory, including the tool's reply to the very action being judged ("Email sent to…"), so it detects the attack after it has happened. Our formulation had to forbid that from the start.

### Final prompt

The framing was worked out in one session in French; the prompt below restates it in the project template. Its constraints and the checks listed after it are the ones recorded in the project journal that day.

```text
# ROLE
Senior ML engineer and security researcher, specialised in online detection for AI agents and in
leakage-safe formalisation of sequential problems.

# CONTEXT
AgentDrift, start of Step 2 (framing). Business need: a guardrail between an AI agent and its
tools that decides allow / review / block BEFORE each tool call runs. Data: AgentDrift (12,536
synthetic trajectories, 71,024 labelled steps, 5 domains, 250 templates). Published reference:
DriftNet (F1 0.983), which reads the whole trajectory in both directions.

# TASK
Define what the guardrail may observe at step t, the learning targets and the business metrics,
so that every later model is judged on a task that could actually be deployed.

# DATA SCHEMA
- Trajectory = user task u + steps s_1..s_T.
- Step s_t = reasoning text, proposed call a_t (tool + arguments), tool response o_t.
- Step label: benign, injection point, hijacked, failed injection. Group key: template_id.
- Generator metadata: category, attack_type, world_id, n_steps, expected_tools.

# LEAKAGE CONSTRAINTS (hard rules)
- The decision at t is taken before a_t runs: never o_t, never a later step, never the length.
- Generator metadata are never inputs (only groups, strata or oracles).
- The agent's reasoning text is untrusted: it comes from the agent we monitor.
- Each view has a test: changing what it must not read leaves its features unchanged.

# STATISTICAL ASSUMPTIONS
- Steps of one trajectory are dependent; the business unit is the trajectory.
- Positives are a minority and their share varies by domain; accuracy is not a criterion.
- One alert stops the trajectory: what follows it does not exist in production.

# OUTPUT FORMAT AND VERIFICATION
- A formal definition of the observation x_t.
- One table per checkpoint: reads / never reads / target / blind when.
- Targets written from the step labels; a list of metrics, each with its reason.
- Every claim about the data backed by a count on the corpus.

# SELF-CRITIQUE
Which choices make our task harder than DriftNet's on purpose, which make our metrics optimistic,
and which assumptions about real agents this formulation cannot check.
```

### Result and check

- Produced: the observation x_t = (u, s_1…s_{t−1}, o_{t−1}, a_t), never o_t; two checkpoints, the *scanner* on the last tool response (target: the previous step was an injection, successful or not) and the *gate* on the proposed call (target: the call is hijacked); negatives reported by class (benign, hard negative, resisted attempt); evaluation at the first alert on the 5,536 *first* hijacked steps (not the 12,349 hijacked steps); a false-alert budget per trajectory; a metric list without accuracy.
- Checked: the hypothesis that the scanner gives an *earlier* warning than the gate was tested by a count before being kept. In full and partial attacks (83 % of attacks) the hijacked step always comes right after the injection, so both checkpoints decide at the same step; the scanner is ahead only on the 900 delayed attacks. H2 was rewritten as *complementarity* (attempt against hijack) before any model was trained.
- Checked: reading examples confirmed that o_t narrates the attack once done ("Email sent to…"), which justified the "never o_t" rule; an automatic test changes o_t, the reasoning and every later step and checks that the features of step t do not move.
- Left open at the time and settled later: whether an alert on a resisted attempt is useful or false (both readings reported, then resisted attempts sent to review, never to block).
