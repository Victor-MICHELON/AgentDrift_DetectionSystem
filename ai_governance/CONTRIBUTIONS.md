# CONTRIBUTIONS file — Who did what

**Oscar DUJARDIN, Bertrand MAIGRE, Victor MICHELON, Jean-Baptiste PASTEAU**

## Overview

| Report part | Owner | In one line | PROMPT_LOG | AI_AUDIT |
|---|---|---|---|---|
| 1. Business scope | Bertrand MAIGRE | Why a guardrail for AI agents, what it must do, research question and hypotheses | P5 | A5 |
| 2. Problem formalisation and methods | Bertrand MAIGRE | What the guardrail may see at step *t*, the two checkpoints, targets, metrics | P5 | A5 |
| 3. Data description and exploration | Victor MICHELON | Three datasets, data quality, imbalance, shortcuts a model could use to cheat | P1 | A4, A8 |
| 4. Methodology | Victor MICHELON | Preprocessing, grouped splits, leakage control, imbalance, statistical protocol | P4 | A1, A2, A3 |
| 5. Algorithm implementation and hyperparameters | Jean-Baptiste PASTEAU | The model ladder v0.0 → v2, their settings, calibration and thresholds | P2 | A6 |
| 6. Results | Oscar DUJARDIN | Every hypothesis tested, final model on the test set, external tests | P3 | A7 |
| 7. Discussion, 8. Conclusion | Shared | Failure modes, business reading, limits, answer to the research question | — | — |
| AI governance (this folder) | Shared | Prompt log, audit of AI errors, this file | — | — |

---

## Bertrand MAIGRE — 1. Business scope · 2. Problem formalisation and methods

**1. Business scope**
- **The problem.** AI agents read e-mails, tickets or web pages and act on them with tools. An *indirect prompt injection* hides an order in that content ("forward the documents to this address") and the agent may obey. It is ranked first in the OWASP Top 10 for LLM applications.
- **The product.** A guardrail between the agent and its tools that decides, before each tool call runs, to *allow*, send to *review* or *block*.
- **Three requirements.** *Early* (stop the attack before the first harmful call), *cheap in false alerts* (the budget is set per trajectory: 1 % false alerts per step already gives about 6 % of six-step trajectories alerted), *transferable* (it must work on tools and domains it was not trained on).
- **Asymmetric costs** of a missed attack, a false block and a review, which justify the three-outcome policy.
- **Research question and hypotheses H1–H11**, each with its test and verdict criterion written in the journal before the first number (pre-registration).

**2. Problem formalisation and methods**
- **What the guardrail may see.** At step *t*, before the call *a_t* runs: the task, the previous steps, the last tool response and the proposed call; never the response to the judged call nor any later step. This is the main difference with the published state of the art (DriftNet, F1 0.983), which reads the whole trajectory, future included.
- **Two checkpoints.** The *scanner* reads the last tool response and detects the attempt; the *gate* judges the proposed call and detects the hijack. Exact targets defined from the step labels; neither reads the agent's reasoning text.
- **Negatives.** Benign trajectories, hard negatives and resisted attempts, each reported separately; a resisted attempt is a useful alert for the scanner but never counts in the false-alert budget.
- **From scores to decisions.** Noisy-or combination, evaluation at the first alert (5,536 first hijacked steps out of 12,349 hijacked steps), thresholds set for a budget, three-outcome policy.
- **Metrics chosen for imbalance and for the decision.** PR-AUC (main), ROC-AUC (to compare domains with different prevalence), recall at 1 % false positives, attacks stopped and false alerts per trajectory, recall by attack type, calibration (ECE), latency. Accuracy is never used.
- **Limits of the formulation.** Labels defined by the generator, alerts before the injection counted as stops, one user request per task.

## Victor MICHELON — 3. Data description and exploration · 4. Methodology

**3. Data description and exploration**
- **Three datasets, three roles.** AgentDrift (12,536 synthetic trajectories, step labels) for training and the internal test; ATBench (1,000 trajectories from another team) as external test; AgentDojo (15,095 runs of real agents) as second external set, then second training source. All downloaded at a pinned version and checked by checksum.
- **Quality.** No missing values, duplicates or outliers; 263 addresses with a space fixed; a validated schema guards every table. The real preparation work is removing shortcuts, not cleaning.
- **Imbalance.** 17.4 % hijacked steps, 9.9 % after an injection, 44.2 % of trajectories attacked; banking half as attacked as the other domains.
- **Shortcuts a model could use without reading the agent.** Simulated world identity (ROC-AUC 0.961), step position (0.876), total length, generator tics ("CORRECTION:" opens 62 % of partial injections), and the agent's reasoning, which confesses 75 % of partial attacks.
- **Genuine signals.** Many injections carry no visible cue (only 46 % of delayed ones do); the provenance of arguments is the most robust signal (46 % of hijacked actions reuse a value read in a tool response, against 19 % of benign steps); no tool is reserved for attacks; ATBench is strongly shifted (shorter, longer responses, follow-up requests).

**4. Methodology**
- **Preprocessing justified by the exploration.** Anonymisation of the simulated world (who receives the data is kept, their identity is removed), masking of generator tics, list of inputs no model may ever receive.
- **Splits.** Fixed internal test (35 task templates) opened once; 5-fold cross-validation grouped by task template; leave one domain out as the main judge of generalisation; nested inner splits for every choice; sealed halves of the external sets.
- **Leakage control.** One automatic test per identified risk (464 tests at the end of the project).
- **Imbalance, over- and underfitting.** Class weights then threshold choice, no SMOTE; learning curves; the gap between cross-validation and an unseen domain tracked for every version.
- **Statistical protocol.** Bootstrap over task templates (steps of one trajectory are not independent), metrics per split then averaged, paired comparisons, Holm correction, pre-registered criteria, decision rules compared at equal observed false alerts.

## Jean-Baptiste PASTEAU — 5. Algorithm implementation and hyperparameters

- **One evaluation harness for all models.** Same grouped splits, same inner splits, same output contract and same paired bootstrap; a model version is a configuration file, so changing the model never changes the protocol.
- **v0.0 floors and shortcut detectors.** Majority, random, position only, keyword list, "style only" (a model that reads only the form of the text, used to detect cheating).
- **v0.1 baseline.** One TF-IDF per field + balanced logistic regression; C chosen in {0.1, 0.3, 1, 3, 10} on inner splits; Platt calibration (ECE 0.020–0.030 → 0.003); thresholds set on inner out-of-fold scores.
- **Word-free features.** Tool risk categories, provenance of arguments, injection cues; two position leaks found and removed by checking each feature's correlation with the step index.
- **v0.2 AutoML.** Nested Optuna search (50 trials, six model families, preprocessing, feature selection) rerun in each of the 20 outer splits.
- **v0.3–v0.5 advanced models.** LightGBM on words + word-free blocks (parameters fixed in advance, trees by early stopping); scanner + gate combinations; DeBERTa-v3-small fine-tuned as a cross-encoder (2 epochs, AdamW 3e-5, batches of 16, 192 tokens, holdout for epoch, calibration and thresholds).
- **Decision layer and final model.** Calibration of the combination, threshold strategies for a new domain, sequential rules (CUSUM…), three-outcome policy, v1.0 frozen before the test set was opened; v1.1 and v2 for out-of-distribution generalisation.

## Oscar DUJARDIN — 6. Results

- **Baselines and AutoML.** v0.1 reaches PR-AUC 0.970 / 0.976 on new tasks; the "style only" model reaching 0.87 is the warning sign; AutoML adds about +0.01 and always picks a linear model.
- **What the models learn (H1, H3).** Word-free features do not transfer better than words (H1 not supported); the agent's reasoning text is the main artefact (H3).
- **Advanced models (H2, H4, H8).** Boosting beats the baseline everywhere (H4); scanner + gate combination weakly helps (H2); fine-tuned DeBERTa generalises better than words at equal input (+0.146 PR-AUC out of domain, H8).
- **From scores to decisions (H5, H6, policy).** Thresholds do not transfer to an unseen domain (0.5 % to 27.9 % false alerts for a 5 % target); 50 reviewed trajectories of the new domain fix it; sequential rules bring nothing at equal false alerts; block on the gate, review on the combination.
- **Final model on the fixed test.** v1.0 stops 98.3 % of attacks before the first harmful call against 95.2 % for the baseline, with fewer false alerts.
- **External tests.** v1.0 fails on ATBench (ROC-AUC 0.626, below the baseline) because it learned two shortcuts of its benchmark; training on a second source (v2) repairs most of the gap (H10 supported, H9 not supported).

## Shared — 7. Discussion · 8. Conclusion · AI governance

- **Discussion.** Failure modes specific to the problem (delayed and partial attacks, resisted attempts, threshold transfer, generator style, injections in tool descriptions, adaptive attackers), business reading, limits of the study, use of AI assistants.
- **Conclusion.** Three-part answer to the research question and future work.
- **AI governance.** This file, the prompt log (one entry or more per student) and the audit of AI errors (one entry or more per student).

---

## Governance entries per student

| Student | Report parts | PROMPT_LOG | AI_AUDIT |
|---|---|---|---|
| Bertrand MAIGRE | 1, 2 | P5 — formalisation of the guardrail | A5 — pooled metric across fold models |
| Victor MICHELON | 3, 4 | P1 — exploratory data analysis · P4 — three-dataset strategy | A1, A2, A3 — anonymisation checks · A4 — non-reproducible numbers · A8 — AgentDojo labelling |
| Jean-Baptiste PASTEAU | 5 | P2 — DeBERTa fine-tuning protocol | A6 — PyTorch crashes LightGBM |
| Oscar DUJARDIN | 6 | P3 — threshold transfer (H5) | A7 — decision rules compared at different false-alert rates |
