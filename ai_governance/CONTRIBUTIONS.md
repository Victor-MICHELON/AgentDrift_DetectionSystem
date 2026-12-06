# CONTRIBUTIONS.md — Ownership Matrix

> Group DIA 7 — Oscar DUJARDIN · Bertrand MAIGRE · Victor MICHELON · Jean-Baptiste PASTEAU
> Each module has one **owner** (defends it at the oral, explains every function and hyperparameter) and one **reviewer**.

## Module ownership

| Work package | Scope | Modules | Owner | Reviewer |
|---|---|---|---|---|
| **A — Data & protocol** | Data audit, EDA, schema, splits, external dataset adapters | `src/agentdrift/data/`, `src/agentdrift/splits/`, `src/agentdrift/pipelines/run_audit.py`, `run_eda.py`, `run_external.py` | | |
| **B — Features & AutoML** | Scanner / gate views, text, structural and provenance features, artifact masking, baselines, AutoML | `src/agentdrift/features/`, `models/baselines.py`, `models/automl.py`, `pipelines/run_baseline.py`, `run_automl.py` | Jean-Baptiste PASTEAU | |
| **C — Advanced models** | Boosting, ensembles, transformer, SOTA benchmarks, first-alert metrics, Lot C synthesis; harness extensions E1–E3 (inner splits by domain, holdout thresholds, joint view) and per-split resume (sequence model and anomaly detection, optional step 5: not done) | `models/boosting.py`, `ensemble.py`, `transformer.py`, `sota.py`; `evaluation/early.py` (written in Lot C, **to be reviewed by Lot D**); `pipelines/run_sota.py`, `run_boosting.py`, `run_ensemble.py`, `run_transformer.py`, `run_synthesis_c.py`; extensions in `models/experiment.py` (`tests/test_harness_lot_c.py`); `docs/SYNTHESE_MODULE_C.md`; report `sections/lot_c/` | Bertrand MAIGRE | |
| **D — Decision & evaluation** | Score tables and reproduction check, calibration, thresholds and their transfer (H5), three-outcome policy, sequential decision (H6), statistical tests, review of the first-alert and calibration metrics, final model v1.0 (fixed test set, ATBench), Lot D synthesis | `src/agentdrift/decision/`, `src/agentdrift/evaluation/` (`scores.py`; review of `early.py`, `metrics.py`), `pipelines/run_scores.py` (later `run_h5.py`, `run_h6.py`, `run_v1.py`, `run_external.py`); `docs/PLAN_DECISION.md` | Victor MICHELON | |
| **E — Generalisation** | Second external dataset (AgentDojo adapter), shortcut ablations, corrected data (v1.1), multi-source training (v2), single opening of the sealed sets, Lot E synthesis | `data/agentdojo.py`, `agentdojo_split.py`, `atbench_halves.py`, `augment.py`, `models/multisource.py`, `pipelines/run_zeroshot_agentdojo.py`, `run_ablations.py`, `run_v11.py`, `run_v2.py`, `run_generalisation.py`, `run_synthesis_e.py`; `docs/PLAN_GENERALISATION.md`; report `sections/lot_e/` | Victor MICHELON | |
| **Shared** | Config, seeding, tests, figures | `config.py`, `utils/`, `viz/`, `tests/` | | |

## Report sections

| Section | Author | Reviewer |
|---|---|---|
| Business scope & problem formalisation | | |
| Data description & exploration | | |
| Methodology (splits, leakage, imbalance) | | |
| Models & hyperparameters | Bertrand MAIGRE (advanced models, `sections/lot_c/models.tex`) | |
| Results, statistics & comparison | Bertrand MAIGRE (advanced models, `sections/lot_c/results.tex`) | |
| Generalisation out of distribution (results and discussion) | Victor MICHELON (`sections/lot_e/`) | |
| Discussion, limitations, conclusion | Bertrand MAIGRE (advanced models, merged into `sections/07_discussion.tex`) | |

## Governance entries

| Student | PROMPT_LOG entries | AI_AUDIT entries |
|---|---|---|
| Oscar DUJARDIN | | |
| Bertrand MAIGRE | P2 | A6 |
| Victor MICHELON | P1, P3, P4 | A1, A2, A3, A4, A7, A8 |
| Jean-Baptiste PASTEAU | | A5 |

## Model versions

| Version | Content | Owner |
|---|---|---|
| v0.0 | Trivial and shortcut baselines | Jean-Baptiste PASTEAU |
| v0.1 | TF-IDF + logistic regression | Jean-Baptiste PASTEAU |
| v0.2 | AutoML | Jean-Baptiste PASTEAU |
| v0.3 | Structural / provenance features, masking, boosting | Bertrand MAIGRE |
| v0.4 | Ensemble | Bertrand MAIGRE |
| v0.5 | Out-of-course model (DeBERTa-v3 / sequence) | Bertrand MAIGRE |
| v0.6 | Sequential decision (H6) | Victor MICHELON |
| v1.0 | Final calibrated model, external evaluation | Victor MICHELON |
| v1.1, v2 | Corrected data, multi-source training (generalisation) | Victor MICHELON |
