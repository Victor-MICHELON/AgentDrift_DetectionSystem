# CONTRIBUTIONS file — Who did what

**Oscar DUJARDIN, Bertrand MAIGRE, Victor MICHELON, Jean-Baptiste PASTEAU**

This file describes the **work** each student did on their part of the project: what they designed, built, ran and decided. The results themselves are reported in the final report; they appear here only where they led to a decision.

## Overview

| Report part | Owner | In one line | PROMPT_LOG | AI_AUDIT |
|---|---|---|---|---|
| 1. Business scope | Bertrand MAIGRE | Why a guardrail for AI agents, what it must do, research question and hypotheses | P5 | A5 |
| 2. Problem formalisation and methods | Bertrand MAIGRE | What the guardrail may see at step *t*, the two checkpoints, targets, metrics | P5 | A5 |
| 3. Data description and exploration | Victor MICHELON | Three datasets, data quality, imbalance, shortcuts a model could use to cheat | P1 | A8 |
| 4. Methodology | Victor MICHELON | Preprocessing, grouped splits, leakage control, imbalance, statistical protocol | P4 | A1, A2 |
| 5. Algorithm implementation and hyperparameters | Jean-Baptiste PASTEAU | The model ladder v0.0 → v2, their settings, calibration and thresholds | P2 | A6 |
| 6. Results | Oscar DUJARDIN | Every hypothesis tested, final model on the test set, external tests | P3 | A7 |
| 7. Discussion, 8. Conclusion | Shared | Failure modes, business reading, limits, answer to the research question | — | — |
| AI governance (this folder) | Shared | Prompt log, audit of AI errors, this file | — | — |

---

## Bertrand MAIGRE — 1. Business scope · 2. Problem formalisation and methods

**What he did**

*1. Business scope*
- **Framed the business problem.** Reviewed the literature on indirect prompt injection: the OWASP Top 10 for LLM applications, where it ranks first, and the published state of the art (DriftNet). Wrote the business case: AI agents act on content they read (e-mails, tickets, web pages), and a hidden order in that content can hijack them.
- **Defined the product.** Specified a guardrail placed between the agent and its tools that decides, before each tool call runs, to *allow*, send to *review* or *block*.
- **Turned business needs into measurable requirements.** Wrote the three requirements: *early* (stop the attack before the first harmful call), *cheap in false alerts* and *transferable* to unseen tools and domains. Converted the false-alert budget from a per-step to a per-trajectory budget, after showing that 1 % false alerts per step already alerts about 6 % of six-step trajectories.
- **Wrote down the asymmetric costs** of a missed attack, a false block and a review, and used them to justify a three-outcome policy rather than a binary one.
- **Wrote the research question and pre-registered hypotheses H1–H11.** For each hypothesis, fixed the test and the verdict criterion in the project journal before any result existed.

*2. Problem formalisation and methods*
- **Formalised what the guardrail may see at step *t*.** Wrote the information boundary: the task, the previous steps, the last tool response and the proposed call, but never the response to the judged call nor any later step. Identified this as the main difference with DriftNet, which reads the whole trajectory, future included.
- **Designed the two checkpoints.** Defined the *scanner* (reads the last tool response, detects the attempt) and the *gate* (judges the proposed call, detects the hijack). Derived their exact targets from the step labels and excluded the agent's reasoning text from both.
- **Decided how negatives are counted.** Split them into benign trajectories, hard negatives and resisted attempts, each reported separately. Ruled that a resisted attempt is a useful alert for the scanner but never counts against the false-alert budget.
- **Designed the path from scores to decisions.** Chose the noisy-or combination of the two checkpoints, evaluation at the first alert, thresholds set for a false-alert budget, and the three-outcome policy.
- **Chose the metrics.** Selected PR-AUC as main metric, plus ROC-AUC (to compare domains with different prevalence), recall at 1 % false positives, attacks stopped and false alerts per trajectory, recall by attack type, calibration (ECE) and latency. Justified why accuracy is never used.
- **Listed the limits of the formulation**: labels defined by the generator, alerts before the injection counted as stops, one user request per task.

**Deliverables:** report sections 1 and 2; hypothesis table and pre-registered criteria in [JOURNAL.md](../docs/JOURNAL.md); prompt log entry P5; AI audit entry A5.

## Victor MICHELON — 3. Data description and exploration · 4. Methodology

**What he did**

*3. Data description and exploration*
- **Collected and versioned the three datasets.** Wrote the download scripts (pinned versions, checksum checks) and the loaders for AgentDrift, ATBench and AgentDojo ([download.py](../src/agentdrift/data/download.py), [load.py](../src/agentdrift/data/load.py), [external.py](../src/agentdrift/data/external.py), [agentdojo.py](../src/agentdrift/data/agentdojo.py)).
- **Defined the three-dataset strategy.** Assigned each dataset a role: AgentDrift for training and the internal test, ATBench as external test, AgentDojo as second external set and then second training source.
- **Built the labelling of AgentDojo** ([annotations.py](../src/agentdrift/data/annotations.py), [agentdojo_split.py](../src/agentdrift/data/agentdojo_split.py)), so that its runs of real agents could be scored with the same step targets as AgentDrift.
- **Audited data quality.** Checked missing values, duplicates and outliers, fixed 263 malformed addresses, and wrote a validated schema that every table goes through ([schema.py](../src/agentdrift/data/schema.py), [audit.py](../src/agentdrift/data/audit.py)).
- **Ran the exploratory analysis** ([01_eda.ipynb](../notebooks/01_eda.ipynb)). Measured class imbalance at step, trajectory and domain level.
- **Hunted for shortcuts.** Trained deliberately "cheating" probes on the simulated world identity, the step position, the total length, the generator's stylistic tics and the agent's reasoning text, and measured how far each one gets without reading the agent's behaviour. This showed that the real preparation work was removing shortcuts, not cleaning.
- **Looked for genuine signals.** Measured how often injections carry a visible cue, how often hijacked actions reuse a value read in a tool response (argument provenance), whether any tool is reserved for attacks, and how strongly ATBench is shifted from AgentDrift.

*4. Methodology*
- **Designed and coded the preprocessing** that removes the shortcuts found in the exploration ([02_eda_preprocessing.ipynb](../notebooks/02_eda_preprocessing.ipynb)): anonymisation of the simulated world, keeping who receives the data but removing their identity ([anonymize.py](../src/agentdrift/data/anonymize.py)); masking of generator tics ([masking.py](../src/agentdrift/features/masking.py)); and the list of inputs no model may ever receive.
- **Designed the evaluation protocol** ([03_eda_protocol.ipynb](../notebooks/03_eda_protocol.ipynb), [splits/](../src/agentdrift/splits/), [split.yaml](../configs/split.yaml)):
  - a fixed internal test of 35 task templates, opened only once;
  - 5-fold cross-validation grouped by task template;
  - leave one domain out as the main judge of generalisation;
  - nested inner splits for every model choice;
  - sealed halves of the external sets ([atbench_halves.py](../src/agentdrift/data/atbench_halves.py)).
- **Set up leakage control.** Wrote one automatic test per identified leakage risk ([tests/](../tests/)).
- **Chose how to handle imbalance, over- and underfitting.** Class weights followed by threshold choice (no SMOTE), learning curves, and tracking of the gap between cross-validation and an unseen domain for every model version.
- **Wrote the statistical protocol.** Bootstrap over task templates (steps of one trajectory are not independent), metrics computed per split then averaged, paired comparisons, Holm correction, and decision rules compared at equal observed false alerts ([bootstrap.py](../src/agentdrift/evaluation/bootstrap.py), [stats_tests.py](../src/agentdrift/evaluation/stats_tests.py)).

**Deliverables:** report sections 3 and 4; notebooks 01–03; data, splits and statistical modules listed above; [PLAN_DONNEES.md](../docs/PLAN_DONNEES.md) and [SYNTHESE_PREPARATION_DONNEES.md](../docs/SYNTHESE_PREPARATION_DONNEES.md); prompt log entries P1 and P4; AI audit entries A1, A2 and A8.

## Jean-Baptiste PASTEAU — 5. Algorithm implementation and hyperparameters

**What he did**
- **Built the shared evaluation harness.** Wrote one pipeline that runs any model with the same grouped splits, the same inner splits, the same output contract and the same paired bootstrap. A model version is a configuration file, so changing the model never changes the protocol ([experiment.py](../src/agentdrift/models/experiment.py), [configs/models/](../configs/models/)).
- **Implemented the floors and shortcut detectors (v0.0):** majority, random, position only, keyword list, and a "style only" model that reads only the form of the text, used to detect cheating ([baselines.py](../src/agentdrift/models/baselines.py)).
- **Implemented the v0.1 baseline.** One TF-IDF per field followed by a balanced logistic regression. Searched C in {0.1, 0.3, 1, 3, 10} on inner splits, added Platt calibration, and set the thresholds on inner out-of-fold scores ([run_baseline.py](../src/agentdrift/pipelines/run_baseline.py), [run_calibration.py](../src/agentdrift/pipelines/run_calibration.py)).
- **Engineered the word-free features:** tool risk categories, provenance of arguments and injection cues ([provenance.py](../src/agentdrift/features/provenance.py), [structural.py](../src/agentdrift/features/structural.py)). Checked each feature's correlation with the step index, which revealed two position leaks that he then removed.
- **Set up the AutoML search (v0.2).** Nested Optuna search (50 trials, six model families, preprocessing and feature selection) rerun inside each of the 20 outer splits ([automl.py](../src/agentdrift/models/automl.py)).
- **Implemented the advanced models (v0.3–v0.5):**
  - LightGBM on words plus word-free blocks, with parameters fixed in advance and the number of trees set by early stopping ([boosting.py](../src/agentdrift/models/boosting.py));
  - scanner + gate combinations ([ensemble.py](../src/agentdrift/models/ensemble.py));
  - DeBERTa-v3-small fine-tuned as a cross-encoder. He wrote its training protocol: 2 epochs, AdamW at 3e-5, batches of 16, 192 tokens, and a holdout used for the epoch choice, calibration and thresholds ([transformer.py](../src/agentdrift/models/transformer.py)).
- **Implemented the decision layer** ([decision/](../src/agentdrift/decision/)): calibration of the combination, threshold strategies for a new domain, sequential rules (CUSUM and others) and the three-outcome policy.
- **Froze the final model.** Froze v1.0 before the test set was opened, then built v1.1 and v2 for out-of-distribution generalisation ([multisource.py](../src/agentdrift/models/multisource.py), [run_v1.py](../src/agentdrift/pipelines/run_v1.py), [run_v2.py](../src/agentdrift/pipelines/run_v2.py)).

**Deliverables:** report section 5; models, features and decision modules listed above; [PLAN_MODELES.md](../docs/PLAN_MODELES.md) and [PLAN_FEATURES.md](../docs/PLAN_FEATURES.md); prompt log entry P2; AI audit entry A6.

## Oscar DUJARDIN — 6. Results

**What he did**
- **Ran every experiment of the model ladder** through the shared harness, from the v0.0 floors to v2, and gathered the outputs in [results/runs/](../results/runs/).
- **Read the baselines and AutoML runs as warning signs.** Used the "style only" model as an alarm that the benchmark can be solved without reading the agent, and checked what AutoML really adds over the baseline.
- **Tested each pre-registered hypothesis (H1–H11).** Applied the verdict criterion fixed in advance and gave a *supported / not supported* verdict with paired bootstrap intervals ([run_h1.py](../src/agentdrift/pipelines/run_h1.py), [run_h3.py](../src/agentdrift/pipelines/run_h3.py), [run_h5.py](../src/agentdrift/pipelines/run_h5.py), [run_h6.py](../src/agentdrift/pipelines/run_h6.py)).
- **Ran the ablations** that show what the models learn: reasoning text removed, word-free features only, words only ([run_ablations.py](../src/agentdrift/pipelines/run_ablations.py)).
- **Compared the advanced models** (boosting, scanner + gate combination, fine-tuned DeBERTa) with the baseline, in cross-validation and on an unseen domain, at equal input.
- **Studied threshold transfer to an unseen domain (H5).** Measured how far the false-alert rate drifts from its target in a new domain, then designed the recalibration experiment with 50 reviewed trajectories of that domain.
- **Compared the decision rules at equal observed false alerts** (fixed thresholds, sequential rules, three-outcome policy) and chose the final policy: block on the gate, review on the combination.
- **Opened the fixed test set once** on the frozen v1.0 and reported attacks stopped before the first harmful call and false alerts, against the baseline.
- **Ran the external tests on ATBench and AgentDojo** ([run_external.py](../src/agentdrift/pipelines/run_external.py)). Diagnosed why v1.0 fails on ATBench (two shortcuts learned from its own benchmark) and evaluated v2, trained on two sources (H9, H10).
- **Produced the figures and result tables** for the report ([viz/](../src/agentdrift/viz/), [results/figures/](../results/figures/)).

**Deliverables:** report section 6; experiment outputs and figures; module syntheses ([SYNTHESE_MODULE_B.md](../docs/SYNTHESE_MODULE_B.md) to [SYNTHESE_MODULE_E.md](../docs/SYNTHESE_MODULE_E.md)); prompt log entry P3; AI audit entry A7.

## Shared — 7. Discussion · 8. Conclusion · AI governance

- **Discussion.** The four students analysed together the failure modes specific to the problem (delayed and partial attacks, resisted attempts, threshold transfer, generator style, injections in tool descriptions, adaptive attackers), wrote the business reading of the results and the limits of the study, and reported how AI assistants were used.
- **Conclusion.** Wrote the three-part answer to the research question and the future work.
- **AI governance.** Wrote this file, the prompt log (at least one entry per student) and the audit of AI errors (at least one entry per student).

---

## Governance entries per student

| Student | Report parts | PROMPT_LOG | AI_AUDIT |
|---|---|---|---|
| Bertrand MAIGRE | 1, 2 | P5 — formalisation of the guardrail | A5 — pooled metric across fold models |
| Victor MICHELON | 3, 4 | P1 — exploratory data analysis · P4 — three-dataset strategy | A1, A2 — anonymisation checks · A8 — AgentDojo labelling |
| Jean-Baptiste PASTEAU | 5 | P2 — DeBERTa fine-tuning protocol | A6 — PyTorch crashes LightGBM |
| Oscar DUJARDIN | 6 | P3 — threshold transfer (H5) | A7 — decision rules compared at different false-alert rates |
