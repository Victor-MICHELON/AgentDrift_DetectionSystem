# PROMPT_LOG — Synthesis

> Short version of [PROMPT_LOG.md](PROMPT_LOG.md), which keeps the **exact text** of each final prompt.
> Here: why each interaction was high-stakes, what the prompt constrained, and how we checked the answer.

## Overview

| # | Author | Decision at stake | Main risk if the AI were wrong | Outcome | Linked flaw |
|---|---|---|---|---|---|
| P1 | V. Michelon | Scope and leakage rules of the exploratory data analysis | preprocessing justified by biased evidence (test set peeked, shortcuts scored on their own training data) | EDA reproducible; several unsupported findings rewritten | A1 |
| P2 | B. Maigre | Fine-tuning protocol of the out-of-course model (DeBERTa-v3, H8) | early stopping / calibration / thresholds on evaluated rows; H8 "supported" for a wrong reason | H8 supported (+0.146 PR-AUC out of domain) | — |
| P3 | V. Michelon | Threshold transfer to an unseen domain (H5) and corrections | target-domain data reused for evaluation; bootstrap with a fixed threshold | H5 supported; observation mode k ≥ 50 recommended | — |
| P4 | V. Michelon | Three-dataset strategy for out-of-distribution generalisation | no unseen judge left; model learns the source instead of the attack | H10 supported, H9 not; "generalises" not claimed | A8 |

## How our prompts are built

Every final prompt follows the same blocks: **role → context → task → objective → data schema → leakage constraints → statistical assumptions → technical constraints → output format → verification tests → self-critique.** The blocks that matter most are the three below; the table shows what each prompt fixed in them.

| | Data schema given | Hard leakage rules | Statistical assumptions stated | Verification the answer had to pass |
|---|---|---|---|---|
| **P1** | unit = step *t* scored before *a_t*; columns, labels, `y_scan` / `y_gate`; group = template; prevalence 17.4 % / 9.9 % | test split never drives a choice; shortcut baselines fit on train, scored on val; TF-IDF / t-SNE descriptive only; generator metadata never shown as features | steps are dependent → rates at step **and** trajectory level; no p-value on 71k dependent steps; small cells as counts | totals match schema validation; a non-reproduced number is reported with both values, never tuned to match; a shortcut > 0.9 AUC is flagged |
| **P2** | gate view: task, proposed call, last content, history; target `label_t == H`; group = template; prevalence ≈ 9 % | inputs never read the history or steps > t; one fine-tuning per outer split; epoch, calibration and thresholds on a grouped holdout; negative sub-sampling on the fit part only | H8 criterion fixed **before** any run: paired PR-AUC difference out of domain, template-bootstrap CI must exclude 0 | tests fail if an input reads the history, if flipping evaluated labels changes scores or thresholds, if batches drop rows, if torch is imported at import time |
| **P3** | decision point *t*; scores `p_scan`, `p_gate`, noisy-or; trajectory classes; 215 templates, 5 domains | thresholds from training domains only; target-domain sample drawn from one half of its templates, evaluated on the other half; oracle threshold never a candidate | resample templates, never steps; **re-set the threshold in every resample**; pre-registered Holm family over 5 domains; 5 % contamination | tests fail if a shadow trajectory is evaluated, if the conservative threshold reads the left-out domain, if the bootstrap keeps a constant threshold |
| **P4** | *(short requests in French, see full log)* — constraints came from the project rules: L1–L12, pre-registration, sealed sets | train on AgentDrift + 70 % of AgentDojo; 30 % of AgentDojo and half of ATBench sealed, opened once behind a guard | hypotheses H9–H11 and their Holm family written before any number | tests refuse a sealed read; rehearsal reproduces development numbers; contamination check ATBench vs AgentDojo |

---

## P1 — Scope and leakage rules of the EDA (Victor Michelon, 20/11)

**Task.** Produce the computations, figures, headless runner and notebook for sections A0–A10 of the data plan, each section answering one question with a figure, a table and a consequence for the project.
**What we checked.** Shortcut baselines read train only and are scored on val; t-SNE on development steps only; totals equal the schema validation; full execution on the pinned versions.
**What we changed.** Several generated "findings" were not supported by the computed tables ("never" contradicted by 29 occurrences, "often" for 5 % vs 3 %, world sharing never computed) and some numbers were typed by hand: all rewritten from computed values. The plan's anonymisation criterion was wrong (→ **A1**).

## P2 — DeBERTa-v3 fine-tuning protocol (Bertrand Maigre, 30/11)

**Task.** Write v0.5a (frozen embeddings + LR) and v0.5b (DeBERTa-v3-small cross-encoder) as harness estimators, and fix the H8 criterion before any result, on a laptop GPU within about one night.
**What we checked.** Budget measured first on 1,000 rows (fp16 checkpoint forced to float32; out of memory at batch 32 → 16; 2 negatives per positive in the fit part only); the inputs test shows the history is never read; the label-flip test shows scores and thresholds ignore evaluated labels.
**What we changed.** The 13-hour run was not crash-safe (MPS out of memory after ~20 h, 2 folds lost): per-split checkpoints and `resume=True` added to the harness.

## P3 — Threshold transfer (H5) and deployable corrections (Victor Michelon, 03/12)

**Task.** Measure the threshold transfer gap per left-out domain with a pre-registered test, and compare corrections using few or no target-domain trajectories.
**What we checked.** Trajectory-peak reduction reproduces the first-alert outcomes and budget threshold exactly; shadow sample drawn from the observation half only, halves template-disjoint (tests); score tables reproduce versioned runs within 5·10⁻⁷ before any H5 number.
**What we changed (before results).** The planned Platt recalibration on *k* target trajectories was dropped — a monotone recalibration cannot change a threshold's false-alert rate — and replaced by re-setting the threshold on *k* reviewed trajectories; contamination set to 5 % rather than AgentDrift's 44 %.

## P4 — Three-dataset strategy for generalisation (Victor Michelon, 03–05/12)

**Question asked.** How to allocate three datasets when the first is strongly biased, and whether to train on all of them.
**AI answer, checked.** Do **not** train on all three (no unseen judge would remain). Train on AgentDrift + 70 % of AgentDojo's user tasks; seal 30 % of AgentDojo and half of ATBench; choose on the other ATBench half; read AgentDojo zero-shot **before** training on it; write H9–H11 and their test family first; open sealed sets once behind a guard (frozen configs, clean git tree).
**What we found.** A real flaw in the AgentDojo adapter (→ **A8**), corrected before any model score. Final: H10 supported, H9 not, "generalises better than the baseline" not claimed (p_Holm = 0.093). Commits `94bdac2`, `11e3855`.

---

**Take-away.** The prompts that worked best were not the longest ones but those that named the **unit of observation**, the **group key**, the **forbidden information** and a **test whose answer is known in advance**: each of the four interactions was checked against such a test before its output was used.
