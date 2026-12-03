# AgentDrift Detection — Early guardrail against AI agent hijacking

ESILV 2026 Machine Learning project — Group DIA 7 (Oscar Dujardin, Bertrand Maigre, Victor Michelon, Jean-Baptiste Pasteau).

A step-level detector that scores each proposed tool call of an AI agent **before it is executed** and decides to allow, send to human review, or block, in order to stop indirect prompt injection attacks before the first dangerous action.

- Project foundation: [docs/CONTEXT.md](docs/CONTEXT.md)
- Course requirements: [docs/INSTRUCTIONS.md](docs/INSTRUCTIONS.md)
- Decision log: [docs/JOURNAL.md](docs/JOURNAL.md) · References: [docs/REFERENCE.md](docs/REFERENCE.md)
- AI governance: [ai_governance/](ai_governance/)

## Setup

Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # fish: source .venv/bin/activate.fish
pip install -r requirements.txt
pip install -e . --no-deps         # makes `import agentdrift` work everywhere
pytest
```

macOS: LightGBM and XGBoost need OpenMP → `brew install libomp`.

Notebooks: open `notebooks/*.ipynb` in VS Code and select the `.venv` interpreter (no Jupyter command line needed).

## Layout

| Path | Content |
|---|---|
| `docs/` | `CONTEXT.md`, `INSTRUCTIONS.md`, `REFERENCE.md`, `JOURNAL.md` |
| `src/agentdrift/` | Package: `data`, `splits`, `features`, `models`, `decision`, `evaluation`, `pipelines` (modules are added as the project advances) |
| `configs/` | YAML configs (data sources, split protocol, one file per model version) |
| `data/` | Raw / interim / processed / external data (not committed) |
| `notebooks/` | Exploration and figures; logic stays in `src/` |
| `tests/` | Leakage, split and metric tests |
| `results/runs/<version>/` | Metrics, config, seed and git hash of each run |
| `report/` | LaTeX sources and `Report_Group_XX.pdf` |
| `ai_governance/` | `CONTRIBUTIONS.md`, `PROMPT_LOG.md`, `AI_AUDIT.md` |

## Reproducing results

| Result | Command |
|---|---|
| Data download + checksums | `python -m agentdrift.data.download --atbench` |
| Interim tables (parse + validate) | `python -m agentdrift.data.load` |
| World anonymisation (mandatory before any model) | `python -m agentdrift.data.anonymize` |
| Cross-validation folds (fixed) | `python -m agentdrift.splits.grouped` |
| EDA part A (tables, metrics, figures) | `python -m agentdrift.pipelines.run_eda` · notebook `notebooks/01_eda.ipynb` |
| Scanner / gate views (B.1, KAN-60): anonymised (default) + masked text, both `thought` variants | `python -m agentdrift.pipelines.build_views [--raw] [--atbench] [--include-test]` (≈ 4 min with `--raw --atbench`) → `data/processed/views/`, checks in `results/runs/views/summary.json`. `--raw`: raw-text views for the H3 ablation only; `--atbench`: ATBench views (raw text, team decision pending). Read with `features.views.read_view(view, include_thought=False, text="anon")` |
| Any model version (harness, KAN-61): grouped CV, out-of-fold predictions, metrics with cluster-bootstrap CIs | `python -m agentdrift.pipelines.run_experiment --config configs/models/<version>.yaml [--views gate] [--evaluation cv\|lodo\|world_fold]` → `results/runs/<version>/<view>[_<evaluation>]/{metrics.json, oof.parquet}`. Contract in `src/agentdrift/models/experiment.py` |
| Lot C harness options (PLAN_MODELES step 0): inner splits by domain, holdout thresholds, joint scanner + gate view | in a model YAML: `inner: domain` (tuning for an unseen domain), `threshold_source: holdout` + `holdout_folds: 5` (one grouped holdout, for fine-tuned transformers), `views: [joint]` (gate rows + `scan__*` scanner features; factories may declare `aux_y` to get y_scan). Contract and tests: `models/experiment.py`, `tests/test_harness_lot_c.py` |
| SOTA benchmark (Lot C step 1): public injection detectors (ProtectAI v2, deepset) without retraining, anonymised and masked text, CV and leave one domain out, against v0.0 keywords and v0.1 | `python -m agentdrift.pipelines.run_sota [--tables-only]` (≈ 30 min on Apple M4 / MPS; downloads ≈ 1.4 GB of models; scores cached in `data/processed/sota/`) → `results/runs/comparisons/sota.csv`, `results/runs/sota/subgroups.csv`, figure `c_sota_attack_types` |
| v0.3 boosting (Lot C step 2, KAN-23, H4): v0.3a LightGBM on TF-IDF + word-free blocks; v0.3b LightGBM on the v0.1 text score + word-free blocks, tuned on inner splits by template or by domain; CV and leave one domain out, paired with v0.1 | `caffeinate -i python -m agentdrift.pipelines.run_boosting [--only ...] [--masked v0_3b_stacked] [--tables-only]` (≈ 3 h on Apple M4; resumes after an interruption) → `results/runs/comparisons/v0_3.csv`, `results/runs/v0_3_study/`, figure `c_v03_comparison` |
| v0.4 scanner + gate ensemble at the first alert (Lot C step 3, KAN-24, H2): scanner, gate, max, noisy-or and stacking on v0.1 and v0.3a base models, thresholds at the same false-alert budget per trajectory (`evaluation/early.py`) | `caffeinate -i python -m agentdrift.pipelines.run_ensemble [--bases v0_3a_direct] [--tables-only]` (≈ 45 min on Apple M4; base scores cached in `data/interim/ensemble/`) → `results/runs/comparisons/v0_4.csv`, `results/runs/v0_4_study/overlap.csv`, `results/runs/v0_4_ensemble/`, figure `c_v04_first_alert` |
| v0.5 transformer (Lot C step 4, KAN-25, H8): v0.5a frozen MiniLM embeddings + LR, v0.5b DeBERTa-v3-small fine-tuned as a cross-encoder (task [SEP] proposed call [SEP] last content, no history), inputs "action" and "gate", CV and leave one domain out, masked replay, latency per decision | `caffeinate -is python -m agentdrift.pipelines.run_transformer [--only ...] [--masked v0_5b_deberta_gate] [--latency] [--tables-only]` (≈ 13 h on Apple M4 / MPS, about 30 min per DeBERTa fold; each finished fold is checkpointed, a rerun resumes) → `results/runs/comparisons/v0_5.csv`, `results/runs/v0_5_study/{recall_same_fpr,selected,latency}.csv`, `results/runs/v0_5*/`, figure `c_v05_transformer` |
| Lot C synthesis (step 6): one table v0.0 → v0.5, the 34 paired PR-AUC tests of Lot C under one Holm correction | `python -m agentdrift.pipelines.run_synthesis_c` (≈ 1 min, reads `results/runs/` only) → `results/runs/comparisons/lot_c_versions.csv`, `lot_c_tests.csv`, figure `c_synthesis`; report in `docs/SYNTHESE_MODULE_C.md` |
| v0.0 baselines and v0.1 (B.5, KAN-20) | `python -m agentdrift.pipelines.run_baseline --name v0_0_v0_1 --evaluations cv lodo --reference v0_0_position --configs configs/models/v0_0_majority.yaml configs/models/v0_0_random.yaml configs/models/v0_0_position.yaml configs/models/v0_0_keyword.yaml configs/models/v0_0_style.yaml configs/models/v0_1_baseline.yaml` (≈ 12 min) |
| Non-text blocks check (B.3, KAN-18): provenance against the EDA, correlation of every feature with the step index | `python -m agentdrift.pipelines.run_blocks_check` (≈ 10 s) → `results/runs/blocks_check/` |
| H1 test (B.7, KAN-62): text vs word-free structure vs both, in distribution and leave one domain out | `python -m agentdrift.pipelines.run_h1 [--only struct ...] [--tables-only]` (≈ 35 min) → `results/runs/h1/{runs,losses,complementarity,recall_same_fpr}.csv`, figure `b_h1_generalisation` |
| v0.2 AutoML (B.6, KAN-21): nested Optuna search (blocks, TF-IDF, chi2, 6 families), both views, CV and leave one domain out | `caffeinate -i python -m agentdrift.pipelines.run_automl [--tables-only]` (≈ 80 min of compute; on a laptop keep the machine awake: the run pauses while it sleeps) → `results/runs/v0_2_automl/`, `results/runs/v0_2_study/`, figure `b_v02_comparison` |
| H3 ablation ladder (B.4, KAN-19): raw + thought → raw → anonymised → masked, v0.1 estimator, CV and leave one domain out, gate action only, attack-type probe | `python -m agentdrift.pipelines.build_views --raw` once, then `python -m agentdrift.pipelines.run_h3 [--tables-only]` (≈ 40 min) → `results/runs/h3/`, figure `b_h3_ladder` |
| v0.1 study: calibration, threshold source, fields, gate action only, learning curves, coefficients | `python -m agentdrift.pipelines.run_v01_study [--only cal thr fields action lc] [--tables-only]` (≈ 45 min) → `results/runs/v0_1_study/*.csv`, figures `b_v0*` |
| Several versions side by side, with paired differences to a reference (B.5) | `python -m agentdrift.pipelines.run_baseline --name <table> --configs configs/models/<a>.yaml <b>.yaml --evaluations cv lodo [--reference <version>]` → `results/runs/comparisons/<table>.csv` (one row per version × view × evaluation, 95 % CI, paired difference to the reference) |

More commands are added with each new pipeline.

All runs use a fixed seed (`agentdrift.utils.seed.set_seed`) and relative paths (`agentdrift.config`).
