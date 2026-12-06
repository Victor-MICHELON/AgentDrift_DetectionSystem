# PROMPT_LOG.md — Critical AI Interactions

> The 4–6 most important LLM interactions of the project, one or more per student.
> Each entry keeps the **final robust prompt** used for a high-stakes task (leakage prevention, statistical test selection, model or metric choice), a short summary of what the AI produced, and how we checked it.
> We do not document the iteration from a bare prompt to the final one. Errors found are recorded independently in [AI_AUDIT.md](AI_AUDIT.md) and linked here only when relevant.

## Index

| # | Date | Author | Decision | Project step | Linked audit |
|---|---|---|---|---|---|
| P1 | 2026-11-20 | Victor MICHELON | Scope and leakage rules of the exploratory data analysis | Step 2.1 | A1 |
| P2 | 2026-11-30 | Bertrand MAIGRE | Out-of-course model and fine-tuning protocol (DeBERTa-v3 cross-encoder, H8) | Lot C step 4 (v0.5, KAN-25) | — |
| P3 | 2026-12-03 | Victor MICHELON | Threshold transfer to an unseen domain (H5) and deployable corrections | Lot D step 4 (KAN-32) | — |
| P4 | 2026-12-03 | Victor MICHELON | Three-dataset strategy for out-of-distribution generalisation (train on two sources, judge on a sealed third) | Lot E (PLAN_GENERALISATION) | A8 |
| P5 | | | | | |
| P6 | | | | | |

<!--
Planned high-stakes interactions (delete this comment once filled):
- Grouped split design and leakage tests (task templates, future steps, fitting inside folds)       -> Data & protocol owner
- Feature engineering under the "observation x_t only" constraint + artifact masking (H1, H3)      -> Features & AutoML owner
- Metric choice under imbalance and early-detection metrics (PR-AUC, recall@FPR, stop-before-action) -> Decision & evaluation owner
- Statistical comparison of models with dependent steps (cluster bootstrap, paired tests, DeLong validity) -> Decision & evaluation owner
- AutoML search space and nested hyperparameter tuning                                             -> Features & AutoML owner
-->

---

## Entry template (copy for each entry)

## P# — <Decision in one line>

| Field | Value |
|---|---|
| **Author / date** | |
| **Tool / model** | |
| **Project step / files** | Step 2.x, `src/agentdrift/...` |
| **Why high-stakes** | What goes wrong if the AI answer is wrong |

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

| Field | Value |
|---|---|
| **Author / date** | Victor MICHELON, 2026-11-20 |
| **Tool / model** | Claude Code (Claude Opus 5.5 / Sonnet 5.5) |
| **Project step / files** | Step 2.1; `src/agentdrift/data/audit.py`, `src/agentdrift/viz/plots.py`, `src/agentdrift/pipelines/run_eda.py`, `notebooks/01_eda.ipynb` |
| **Why high-stakes** | The EDA justifies every preprocessing decision (anonymisation, masking, excluded columns). If it peeks at the fixed test set, scores shortcut baselines on their own training data, or presents generator artefacts as signal, preprocessing and hypotheses H1–H3 rest on biased evidence. |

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

| Field | Value |
|---|---|
| **Author / date** | Bertrand MAIGRE, 2026-11-30 |
| **Tool / model** | Claude Code (Claude Opus 5.5) |
| **Project step / files** | Lot C step 4 (v0.5), `src/agentdrift/models/transformer.py`, `src/agentdrift/pipelines/run_transformer.py`, `configs/models/v0_5*.yaml`, `tests/test_transformer.py` |
| **Why high-stakes** | A fine-tuned transformer is the easiest model to leak into (early stopping, calibration or thresholds on evaluated rows; history or future steps in the input) and the most exposed to the generator's style. A wrong protocol would make H8 look supported for the wrong reason, and a 13-hour run cannot be redone often. |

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

| Field | Value |
|---|---|
| **Author / date** | Victor MICHELON, 2026-12-03 |
| **Tool / model** | Claude Code (Claude Opus 5.5) |
| **Project step / files** | Lot D step 4 (H5, KAN-32); `src/agentdrift/decision/thresholds.py`, `src/agentdrift/pipelines/run_h5.py`, `tests/test_thresholds.py` |
| **Why high-stakes** | H5 is the core result of Lot D and decides how v1.0 sets its thresholds. Correcting a threshold with data of the target domain is the easiest place to leak: if the trajectories used to re-set it are also evaluated, or share their templates, the "corrected" false-alert rate is optimistic by construction. A bootstrap that keeps the threshold fixed, or treats trajectories as independent, would make the transfer gap look significant (or not) for the wrong reason. |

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

| Field | Value |
|---|---|
| **Author / date** | Victor MICHELON, 2026-12-03 to 2026-12-05 |
| **Tool / model** | Claude Code (Claude Opus 5.5 and Claude Sonnet 5.5, switched during the session) |
| **Project step / files** | Lot E; `docs/PLAN_GENERALISATION.md`, `src/agentdrift/data/{agentdojo,agentdojo_split,atbench_halves,augment}.py`, `src/agentdrift/models/multisource.py`, `src/agentdrift/pipelines/run_{zeroshot_agentdojo,ablations,v11,v2,generalisation}.py` |
| **Why high-stakes** | After v1.0 failed on ATBench, every fix would be inspired by ATBench. Evaluating it on ATBench again would prove nothing; training on all available datasets would leave no unseen judge; mixing sources without the same labels and format would teach the model the source instead of the attack. A wrong strategy would have produced a "generalising" model by construction. |

### Final prompt

The prompts of this interaction were short requests in French, quoted here as sent (translation in brackets); the
hard constraints came from the project's existing rules (CONTEXT section 8, leakage rules L1 to L12, the
pre-registration practice of Lots B to D), which the assistant applied and restated in the plan.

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
