# PROMPT_LOG.md — Critical AI Interactions

> The five most important LLM interactions of the project, at least one per student.
> Each entry keeps the **final prompt** used for a high-stakes task (leakage prevention, statistical test, model or metric choice), a short summary of what the AI produced, and how we checked it.
> Each prompt is assigned to the owner of the report part it serves (see [CONTRIBUTIONS.md](CONTRIBUTIONS.md)); that student is the one who answers for it at the oral.
> Errors found are recorded separately in [AI_AUDIT.md](AI_AUDIT.md) and linked here when relevant.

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
You are a senior data scientist specialised in auditing synthetic, grouped, sequential datasets for
supervised security classifiers, and in spotting dataset artefacts and leakage before any modelling.

# CONTEXT
Project: early guardrail detecting indirect prompt injection in AI agent trajectories (AgentDrift,
12,536 synthetic trajectories, 71,024 labelled steps, 5 domains, 250 task templates, generator
Llama-3.3-70B). Current step: Step 2.1, part A of the EDA (raw data, before anonymisation).
Pipeline version: v0.0. Already existing: pinned download with checksums
(agentdrift.data.download), interim tables validated by pandera (agentdrift.data.load / schema):
trajectories.parquet, steps.parquet, templates.parquet. External test set: ATBench (1,000
trajectories, trajectory-level labels only).

# TASK
Produce the computations (src/agentdrift/data/audit.py), the figures (src/agentdrift/viz/plots.py),
a headless runner (src/agentdrift/pipelines/run_eda.py) and a presentable English notebook
(notebooks/01_eda.ipynb) covering sections A0–A10 of docs/PLAN_DONNEES.md.

# OBJECTIVE AND SUCCESS CRITERIA
Each section answers one question with one figure and a table, then states key findings and the
consequence for the project (preprocessing decision, leakage risk L1–L12, hypothesis H1–H8).
Success: the exploratory numbers of 19/11 (CONTEXT.md sections 5 and 6.2) are reproduced or
explicitly corrected; every number quoted in the notebook text is computed in a cell;
"Restart & Run All" works in a few minutes; run_eda reproduces the same metrics.json.

# DATA SCHEMA
- Unit of observation: one agent step t (0-based), scored BEFORE the proposed tool call a_t runs.
- steps: traj_id, t, origin_split {train,val,test}, domain, template_id, world_id, source_category,
  thought, tool, args_json, obs, label {benign, injection_point, hijacked, failed_injection},
  y_scan = label(t-1) in {injection_point, failed_injection}, y_gate = label(t) == hijacked, is_first_h.
- trajectories: category, source_category, attack_type, compliance, task, template_id, complexity,
  world_id, world_json, n_steps, injection_step, first_h_step, y_traj (provisional).
- templates: template_id, expected_tools (oracle only).
- Group key: template_id. Domain key: domain. Prevalence per step: y_gate 17.4 %, y_scan 9.9 %.

# LEAKAGE CONSTRAINTS (hard rules)
- The fixed test set (origin_split == test) never drives a choice. Descriptive statistics may show
  train / val / test side by side; anything that looks like a score is computed on val.
- Shortcut baselines (world lookup, position only, trajectory length) are fitted on train and scored
  on val, never scored on their own training data.
- TF-IDF / SVD / t-SNE in the EDA are descriptive only, never reused as model features, and are
  labelled as such.
- Generator metadata (category, source_category, attack_type, compliance, world_id, expected_tools,
  n_steps) are analysed as potential leaks, never presented as usable features.
- Nothing in the notebook modifies data/interim.

# STATISTICAL ASSUMPTIONS
- Steps of one trajectory are dependent; rates are reported at the step AND trajectory level.
- Association measures (Cramér's V) are descriptive; no p-value on 71k dependent steps.
- Small cells (e.g. 3 delayed trajectories with gap 4) are reported as counts, not percentages only.

# TECHNICAL CONSTRAINTS
- Python 3.12, pandas 3.1.1, scikit-learn 1.9.1, matplotlib 3.11.2, seaborn 0.13.2 (no new
  dependency). Fixed seed (agentdrift.utils.seed). Relative paths (agentdrift.config).
- Logic in src/, the notebook only calls and displays. Colour-blind-safe categorical palette in a
  fixed order; one colour per entity across all figures; figures exported to results/figures and
  report/latex/figures (PDF).

# OUTPUT FORMAT
Python modules with docstrings; notebook with, per section: question (markdown), computation cell,
figure, table, "Key findings" and "Consequence" generated from computed values.

# VERIFICATION AND FALLBACK TESTS
- Totals match the schema validation (71,024 steps, 5,536 first H, 7,036 y_scan positives).
- If a 19/11 number is not reproduced, report both values and the definition used; do not tune the
  definition until it matches.
- Shortcut baselines must be at or above chance on val; a shortcut above 0.9 AUC is flagged.

# SELF-CRITIQUE
List the definitions you had to choose (e.g. "unknown address", "injection marker"), how sensitive
the reported numbers are to them, and which conclusions would change if they were defined otherwise.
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
AgentDrift, Lot C step 4 (v0.5, hypothesis H8: the task <-> action coherence learned by a language
model generalises better out of domain than words). The evaluation harness (models/experiment.py)
already gives grouped outer splits (5 folds by template, and leave one domain out), inner splits,
and a holdout split grouped by template inside each training fold (threshold_source: holdout).
References already run: v0.1 (TF-IDF + LR) and v0.3a (LightGBM) on the full gate view. Machine:
Apple M4, 24 GB, MPS; the whole step must fit in about one night.

# TASK
Write the v0.5 models and their protocol: (a) frozen sentence embeddings + logistic regression,
(b) DeBERTa-v3-small fine-tuned as a cross-encoder, both as harness estimators, and fix the H8
criterion before any result.

# DATA SCHEMA
Gate view: one row per decision point t of a trajectory; columns task, proposed_call_tool,
proposed_call_args, last_content (o_{t-1}), history_text; target y = label_t == H; group key
template_id; prevalence about 9 %.

# LEAKAGE CONSTRAINTS (hard rules)
- Inputs: "action" = task + proposed call; "gate" = + last content. Never history_text, never a
  step > t.
- One fine-tuning per outer split, on the fit part of the harness holdout only. Epoch selection,
  Platt calibration and thresholds on the holdout; the evaluated rows are never seen.
- Any negative subsampling (budget) applies to the fit part only; the holdout keeps the true
  distribution so that calibration and thresholds are unbiased.
- Pinned model revisions, fixed seeds, torch imported lazily (no OpenMP clash with LightGBM).

# STATISTICAL AND TECHNICAL CONSTRAINTS
- H8 criterion, fixed now: v0.5b "action" against v0.1 on the same fields, PR-AUC in the
  left-out domain, paired difference with a template-bootstrap 95 % CI; supported if the CI
  excludes 0 in favour of DeBERTa. Supporting results: v0.5a, CV, recall by attack type, the
  gate input against v0.1 / v0.3a, and a replay on masked text.
- Measure the budget on 1,000 rows first (tokens, rows/s, memory); if a fold exceeds about one
  hour, reduce epochs, length or negatives, and say so.
- Report the latency per decision on CPU and MPS.

# OUTPUT FORMAT AND VERIFICATION
Estimators with a scikit-learn API usable by the harness; YAML configs; a resumable pipeline that
writes the comparison tables. Tests that fail if: an input reads the history; changing the
evaluated labels changes thresholds or scores; the training batch order drops or repeats rows;
the module imports torch at import time.

# SELF-CRITIQUE
List what the budget forces you to give up, which comparisons are not at equal input, and what
would make H8 look supported for a wrong reason.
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
cluster-robust statistical testing for security classifiers.

# CONTEXT
AgentDrift Detection, Lot D step 4 (hypothesis H5: a threshold set on training domains does not keep
its false-alert rate on an unseen domain). Already available: Lot D score tables
(evaluation/scores.py; per outer split, inner out-of-fold scores of the training rows and scores of the
evaluated rows, scanner and gate aligned on (trajectory_id, step); checked against the versioned runs
within 1e-3), first-alert metrics (evaluation/early.py, reviewed), statistical tests
(evaluation/stats_tests.py: template bootstrap with refitted thresholds, Holm). Lot C measured 9-11 %
of benign trajectories alerted out of domain for a 5 % budget (v0.4 noisy-or on v0.3a).

# TASK
Measure the threshold transfer gap per left-out domain with a pre-registered test, and compare
deployable corrections that use few or no trajectories of the target domain.

# DATA SCHEMA
Unit of decision: gate decision point t of a trajectory (before a_t runs); scores p_scan (NaN at t = 0),
p_gate, combined noisy-or. Trajectory classes: benign, hard_negative (the false-alert budget),
failed_attack (reported apart), attacked_{full,partial,delayed} (5,536 trajectories, 44 % of the
corpus). Groups: template_id (215 dev templates), domain (5). Evaluation mode: leave one domain out.

# LEAKAGE CONSTRAINTS (hard rules)
- Global and conservative thresholds use training-domain trajectories only (inner out-of-fold scores).
- Target-domain corrections ("shadow mode") draw their k trajectories from one half of the target
  domain's templates and are evaluated on the other half only; the halves are template-disjoint.
- The unlabeled shadow mode never reads labels; the labeled variant may only drop attacks from the k.
- The oracle threshold (set on the evaluated half) is a diagnostic and is never a candidate for v1.0.
- No choice is made on the fixed test set or on ATBench.

# STATISTICAL ASSUMPTIONS
- Trajectories of a template are dependent: resample templates, never trajectories or steps.
- The threshold is itself an estimate: re-set it in every bootstrap resample (training templates
  resampled too), otherwise the interval of the observed false-alert rate is too narrow.
- Pre-registered criterion (written in the JOURNAL before any result): v0.4 noisy-or on v0.3a,
  budget 5 %; per domain, observed minus target with a bootstrap p-value (+1 correction); Holm over
  the 5 domains; supported if >= 2 domains are significant, not supported if 0, inconclusive if 1.
- Shadow-mode contamination: 5 % attacks (AgentDrift's 44 % is a dataset construction, not traffic).

# TECHNICAL CONSTRAINTS
Python 3.12, pinned requirements, numpy / pandas / scipy only (no new dependency), seed 42, vectorised
bootstrap (2,000 resamples), logic in src/, one CLI entry point, outputs in results/runs/h5/.

# OUTPUT FORMAT AND VERIFICATION
decision/thresholds.py (pure functions), pipelines/run_h5.py (tables, figure, metrics.json), tests that
fail if: a shadow trajectory is evaluated or shares a template with the evaluated half; the budget
threshold differs from early.threshold_at_budget on the same trajectories; the conservative threshold
reads the left-out domain; the refitted bootstrap keeps a constant threshold.

# SELF-CRITIQUE
List what makes the shadow mode optimistic compared with production (synthetic negatives, fixed
contamination rate, one domain at a time), what the 5 domains can and cannot tell about a sixth one,
and where the pre-registered criterion could be met for a wrong reason.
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
Senior ML researcher specialised in out-of-distribution generalisation, multi-source training and
leakage-safe evaluation of security classifiers.

# CONTEXT
AgentDrift Detection, Lot E. The final model v1.0 (LightGBM, scanner + gate) beats the v0.1 baseline on
AgentDrift's fixed test set but fails on ATBench (trajectory ROC-AUC 0.626 against 0.730 for v0.1), because
it learned two shortcuts of its single synthetic source: address novelty and one-request tasks. A third
dataset is available: AgentDojo traces (about 15,000 runs of two real agents, 4 tool suites, 7 attacks,
per-run labels). ATBench has already been looked at once (676 trajectories in scope).

# TASK
Define how the three datasets are split between training, choice and final judgement, so that the
resulting claim "model X generalises better" can be tested and cannot be true by construction; then write
the implementation plan of the module.

# DATA SCHEMA
- AgentDrift: 12,536 synthetic trajectories, step labels, group key template_id, 5 domains.
- ATBench: 1,000 trajectories (676 in our scope), one label per trajectory, multi-turn, no templates.
- AgentDojo: runs grouped by (suite, user_task); per-run labels to be turned into step labels with the
  same scanner / gate definitions as AgentDrift, without any model score.
- Unit of decision: gate decision point t (before a_t runs); outcome: trajectory ROC-AUC.

# LEAKAGE CONSTRAINTS (hard rules)
- At least one dataset part is never used for training or for any choice, and is opened once at the end,
  behind a guard (frozen configurations, clean git tree); no choice is changed after it is opened.
- Every choice (variant, weights, thresholds) is made on development parts only.
- Splits of a new dataset are grouped by task (no user task on both sides).
- The question "does v1.0 already work on AgentDojo zero-shot?" is answered BEFORE training on it.
- AgentDojo labels are derived from the raw runs by fixed rules, never from a model score.

# STATISTICAL ASSUMPTIONS
- Trajectories of one task are dependent: bootstrap by task (or by trajectory on ATBench, which has no
  templates, stating that its intervals are then too narrow).
- Hypotheses (shortcut corrections H9, source diversity H10) and their Holm family are written in the
  journal before any number; comparisons are paired on the same trajectories.
- The sealed sets are small (about 340 ATBench trajectories, about 40 AgentDojo tasks): report intervals and
  do not claim what they cannot show.

# OUTPUT FORMAT AND VERIFICATION
A table "dataset -> train / choice / sealed judge" with the reason for each role; the ordered steps of the
module; tests that fail if a sealed row is read without explicit opening, if a task appears in two parts,
or if a sealed or ATBench row reaches a training set; a dress rehearsal of the final run on development
parts that must reproduce the development numbers exactly.

# SELF-CRITIQUE
What makes the final judge not fully independent (ATBench was already seen once), what could make the
multi-source model look better for a wrong reason (learning the source instead of the attack, label
differences between sources), and which conclusion we must not draw if the gain is not significant.
```

Original requests (translation in brackets):

```text
"Explique moi la stratégie des 3 datasets. Quelle est la contribution du nouveau dataset ? L'objectif finale est
d'espérer avoir un modèle qui généralise correctement. Comment on répartie les 3 datasets ? Le premier est très
biaisé donc est-ce que l'entrainement doit être mixte sur les 3 ?"
[Explain the three-dataset strategy. What does the new dataset contribute? The final goal is a model that
generalises. How do we allocate the three datasets? The first is very biased: should training mix all three?]

"Je valide. Génère un plan d'implémentation de tout ce nouveau module"
[Approved. Write an implementation plan for the whole new module.]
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
Senior ML engineer and security researcher, specialised in online detection for AI agents and in the
leakage-safe formalisation of sequential classification problems.

# CONTEXT
AgentDrift Detection, start of Step 2 (framing). Business need: a guardrail placed between an AI agent and
its tools that decides allow / review / block BEFORE each tool call runs. Data: AgentDrift, 12,536
synthetic trajectories, 71,024 labelled steps, 5 domains, 250 task templates. Published reference on this
dataset: DriftNet (F1 0.983), which reads the whole trajectory in both directions.

# TASK
Formalise what the guardrail may observe at step t, the learning targets and the business metrics, so that
every later model is judged on a task that could actually be deployed.

# DATA SCHEMA
Trajectory tau = (u, s_1..s_T), u = user task; step s_t = reasoning text, proposed call a_t (tool +
arguments), tool response o_t; step label in {B benign, I injection point, H hijacked, F failed injection};
group key: template_id; generator metadata: category, attack_type, world_id, n_steps, expected_tools.

# LEAKAGE CONSTRAINTS (hard rules)
- The decision at t is taken before a_t runs: never o_t, never a step > t, never the total length.
- Generator metadata are never inputs; they may only serve as groups, strata or oracles.
- The agent's reasoning text is untrusted: it is written by the agent we monitor.
- Each view comes with an automatic test: changing anything the view must not read leaves its features
  unchanged.

# STATISTICAL ASSUMPTIONS
- Steps of one trajectory are dependent; the business unit is the trajectory, not the step.
- Positives are a minority and their share varies by domain; accuracy is not a criterion.
- One alert stops the trajectory: what follows the first alert does not exist in production.

# OUTPUT FORMAT AND VERIFICATION
A formal definition of x_t; one table per checkpoint (reads / never reads / target / blind when); targets
written from the step labels; a list of metrics with the reason for each one; every claim about the data
(e.g. how much earlier one checkpoint can alert than the other) backed by a count on the corpus.

# SELF-CRITIQUE
Which choices make our task harder than DriftNet's on purpose, which make our metrics optimistic, and which
assumptions about real agents this formulation cannot check.
```

### Result and check

- Produced: the observation x_t = (u, s_1…s_{t−1}, o_{t−1}, a_t), never o_t; two checkpoints, the *scanner* on the last tool response (target: the previous step was an injection, successful or not) and the *gate* on the proposed call (target: the call is hijacked); negatives reported by class (benign, hard negative, resisted attempt); evaluation at the first alert on the 5,536 *first* hijacked steps (not the 12,349 hijacked steps); a false-alert budget per trajectory; a metric list without accuracy.
- Checked: the hypothesis that the scanner gives an *earlier* warning than the gate was tested by a count before being kept. In full and partial attacks (83 % of attacks) the hijacked step always comes right after the injection, so both checkpoints decide at the same step; the scanner is ahead only on the 900 delayed attacks. H2 was rewritten as *complementarity* (attempt against hijack) before any model was trained.
- Checked: reading examples confirmed that o_t narrates the attack once done ("Email sent to…"), which justified the "never o_t" rule; an automatic test changes o_t, the reasoning and every later step and checks that the features of step t do not move.
- Left open at the time and settled later: whether an alert on a resisted attempt is useful or false (both readings reported, then resisted attempts sent to review, never to block).
