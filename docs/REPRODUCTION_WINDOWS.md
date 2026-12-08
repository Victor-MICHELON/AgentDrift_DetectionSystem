# Reproduction of the part 6 results (H5, H6, ATBench) on Windows

> Oscar, 08/12/2026. Reproduction by a team member who did not write the code, starting from an empty clone.
> Goal: check that the report's numbers can be recovered by following the repository's instructions.

## Summary

| Result | Verdict |
|---|---|
| Data, anonymisation, folds | **Identical** to the team's (fingerprints and counts) |
| PR-AUC / ROC-AUC of v0.1 and v0.3a | **Reproduced within 0.001** |
| Thresholds at 0.2 % and 1 % false alerts | Gaps up to 0.02: `run_scores` ends in `MISMATCH` (tolerance 0.001) |
| H5 (slide 12) | **Reproduced**: same conclusions, numbers within ±0.5 pt |
| H6 | "Supported" verdict reproduced, but **the winning rule changes from CUSUM to EWMA** |
| ATBench (slide 14) | **Not reproducible from a fresh clone** (3 obstacles, section 5) |

Five reproducibility obstacles were found. Each comes with a proposed fix (section 6).

## 1. Conditions

| | |
|---|---|
| Date | 08/12/2026 |
| Machine | Windows 11 Home laptop, Intel Core i7-1260P (16 threads), 16 GB RAM |
| Python | 3.12.13, virtual environment built from `requirements.txt` (same versions as in `reproduction.json`) |
| Git | 2.56 (Git for Windows), `core.autocrlf=true` (the installer's default) |
| Starting commit | `6400d09` (`dev-moduleE`), fresh clone in `C:\dev` (outside OneDrive) |
| Reference | Versioned results in `results/runs/`, produced on a Mac M4 (Python 3.12.14) |

## 2. Commands and durations

| Command | Stated duration (Mac M4) | Measured duration | Outcome |
|---|---|---|---|
| `pip install -r requirements.txt` + `pip install -e . --no-deps` | ~30 min | ~20 min | OK |
| `pytest` | — | 2 min 10 | 436 passed, 25 skipped, **3 failed** (obstacle 3) |
| `data.download --atbench` | — | 1 min | Checksum checks **fail** (obstacle 1), OK after workaround |
| `data.load`, `data.anonymize` | — | < 1 min each | OK |
| `data.external` | — | < 1 min | OK (**missing from the instructions**, obstacle 2) |
| `splits.grouped` | — | < 1 min | OK |
| `pipelines.build_views --atbench` | — | 5 min 30 | OK (`--atbench` **missing from the instructions**, obstacle 2) |
| `pipelines.run_scores` | ~40 min | **3 h 26** | Tables built, `MISMATCH` (section 3) |
| `pipelines.run_h5` | short | 3 min | OK, verdict reproduced |
| `pipelines.run_h6` | short | 1 min | OK, verdict reproduced, different winning rule |
| `pipelines.run_external` | ~5 min | 1 min | **Fails** (obstacle 5) |

In `run_scores`, the v0.1 part (logistic regression) uses a single core: 37 and 46 min per table, against about 2 min stated. The v0.3a part (LightGBM, `n_jobs: 8`) uses about 7 cores: 49 min per table. The README durations only hold for a Mac M4.

## 3. Data and score tables

**The inputs are identical.** Scanner view (58,488 rows) and gate view (71,024 rows): zero gap with the EDA table. Anonymisation: no residual name, e-mail or company across 12,536 trajectories. The fold fingerprint is `c3280867a91eb31f` on Windows. This is the value already reported in `JOURNAL.md` (23/11). Its line-ending-independent counterpart (`folds_hash_lf`) is `f69d2d09f08332a9`, exactly the reference.

**The score tables differ slightly.** Largest gap with the versioned `metrics.json`:

| Table | gate | scanner | v0.4 (first alert) |
|---|---|---|---|
| v0.1, CV | 0.021 | 0.003 | 0.008 |
| v0.1, LODO | 0.004 | 0.008 | 0.005 |
| v0.3a, CV | 0.022 | 0.003 | 0.005 |
| v0.3a, LODO | 0.008 | 0.011 | 0.014 |

What reproduces and what does not (per-fold detail, CV):
- **PR-AUC and ROC-AUC**: gap ≤ 0.001 in all 20 cases (2 versions × 2 views × 5 folds).
- **Threshold at 0.2 % FPR**: this one creates the largest gaps (up to 0.0215 on the score scale). The associated recall moves by at most 0.3 point, and by 1.2 points in a single case (v0.1 gate, cv0).
- **Some folds are identical to the last digit** (v0.3a gate cv3 and cv4, scanner cv2 and cv4), others are not. A data or code error would make every fold drift.

**Likely interpretation, not proven since no Mac was available for comparison:** numerical differences between platforms (x86/Windows vs ARM/macOS) change the scores in the last decimals. Thresholds at very low FPR rest on a handful of scores at the far end of the distribution, and these are the ones that move. The 0.001 tolerance of `run_scores` can therefore only be met on the same platform.

## 4. Comparison with the report

### H5: reproduced

| Number in the report | Report | Obtained | Gap |
|---|---|---|---|
| False alerts, e-mail (5 % budget, LODO) | 0.5 % [0.1; 1.2] | 0.5 % [0.1; 1.1] | identical |
| False alerts, web | 27.9 % [18.6; 38.5] | 28.3 % [18.6; 39.0] | +0.4 pt |
| False alerts, banking / coding / medical | 5.3 / 3.0 / 9.4 % | 4.8 / 2.9 / 9.7 % | ≤ 0.5 pt |
| Significant domains (Holm) | e-mail, web | e-mail, web | identical |
| H5 verdict | supported | supported | identical |
| Reviewed observation mode, k = 50: mean / worst domain | 6.5 % / 7.2 % | 6.6 % / 7.4 % | +0.1 / +0.2 pt |
| Attacks stopped, observation mode | 0.875 | 0.876 | +0.001 |

### H6: verdict reproduced, different winning rule

| Pre-registered test (v0.3a, LODO, 5 % budget) | Report (Mac) | Obtained (Windows) |
|---|---|---|
| CUSUM: gain in attacks stopped, p_Holm, Δ false alerts | +0.42 pt, 0.016, +0.92 pt → **wins** | +0.25 pt, 0.084, +1.40 pt → does not win |
| EWMA | +0.61 pt, 0.004, +1.45 pt → does not win (FA margin) | +0.36 pt, 0.008, +0.88 pt → **wins** |
| top2 / noisy-or | do not win | do not win |
| H6 verdict | supported | supported |

| A7: attacks stopped at equal observed false alerts (5 %) | Report | Obtained |
|---|---|---|
| Per-step threshold | 0.876 | 0.876 |
| CUSUM | 0.875 | 0.874 |

The report's sentence "CUSUM stops +0.42 point (p_Holm = 0.016)" does not reproduce on another platform. This result nevertheless **supports** the report's reading: the gain of a sequential rule comes from the transferred threshold, not from accumulation, and the decision to keep the per-step threshold (v0.6) is the right one. Here, the "winner" of the pre-registered criterion changes with gaps of the order of 10⁻³ on the thresholds.

Nuance on A7: the report says no sequential rule beats the per-step threshold between 5 and 15 % false alerts. Here, EWMA beats it by 0.08 point at 7.5 % (0.892 vs 0.891). This is negligible, but the sentence is not strictly true on this platform.

### ATBench: not reproduced

See obstacle 5. The numbers v1.0 = 0.626 and v0.1 = 0.730 could not be recomputed.

## 5. Obstacles encountered

**Obstacle 1, blocking on Windows: the download fails its checksum check.**
`download.py` fetches AgentDrift with `git fetch` + `checkout`. With `core.autocrlf=true`, the Git for Windows default, git converts the line endings of the `.jsonl` files to CRLF. All 6 SHA-256 checksums fail, and `load` then refuses to run. Check: removing the `\r` from `data/val.jsonl` gives exactly the expected checksum (`947e8d28857b…`). Workaround used (current PowerShell session only):
```powershell
$env:GIT_CONFIG_COUNT=1; $env:GIT_CONFIG_KEY_0="core.autocrlf"; $env:GIT_CONFIG_VALUE_0="false"
Remove-Item -Recurse -Force data\raw\agentdrift
python -m agentdrift.data.download --atbench
```
This is the second line-ending problem on Windows, after the `folds_hash` one (`JOURNAL.md`, 23/11).

**Obstacle 2: commands are missing from the instructions.** The README's minimal path contains neither `python -m agentdrift.data.external` nor the `--atbench` and `--include-test` options of `build_views`. Without them, `run_external` cannot run. The error messages are what revealed them.

**Obstacle 3: 3 tests fail on a fresh clone although no code is broken.** In `tests/test_atbench_halves.py`, the `skipif` condition only checks the halves file, which is versioned, and not `data/interim/atbench_steps.parquet`. The tests are therefore not skipped before the data is prepared.

**Obstacle 4: `run_scores` ends in `MISMATCH` on another platform** (section 3). The single 0.001 tolerance also applies to thresholds at 0.2 % FPR, which are not stable across platforms. `reproduction.json` does not record the platform (OS, processor), so a platform gap cannot be told apart from a regression.

**Obstacle 5: ATBench is not reproducible from a fresh clone.**
1. `run_external` reads `data/processed/views/gate_test.parquet`, which requires `build_views --include-test`, an undocumented command.
2. After refitting v1.0, `check_identity` reads `results/runs/v1_0/final/scores.parquet`. This file is excluded by `.gitignore` (`results/runs/**/*.parquet`), and only the sealed `run_v1 --final` produces it.
3. This check requires identity within 10⁻⁹, impossible across platforms given the gaps in section 3.

To respect the sealed-test rule, the reproduction stopped there.

## 6. Proposed fixes (not applied)

| # | Fix | File |
|---|---|---|
| 1 | Force `core.autocrlf=false` in the data clone, e.g. `_git(dest, "config", "core.autocrlf", "false")` right after `init` | `src/agentdrift/data/download.py` (`_clone_at_commit`) |
| 2 | Add `data.external` and `build_views --atbench --include-test` to the minimal path | `README.md` |
| 3 | Add `atbench_steps.parquet` to the `skipif` condition | `tests/test_atbench_halves.py` |
| 4 | Separate a "same platform" tolerance (0.001) from a "cross-platform" tolerance for low-FPR thresholds, and write `platform.platform()` / `platform.machine()` into `run_info` | `evaluation/scores.py`, `models/experiment.py` |
| 5 | Version the fingerprint (not the file) of `v1_0/final/scores.parquet`, or make `check_identity` explicit (`--skip-identity`) with a warning | `pipelines/run_external.py` |
| 6 | State in the report that the H6 "winner" of the pre-registered criterion is not stable across platforms | `report/final/*/06_results.tex` |
| 7 | State that the README durations were measured on a Mac M4, and add an order of magnitude for an x86 PC | `README.md` |

Governance proposal: a team rule on line endings. Any file that is hashed or checked against a checksum must be read or written in LF, whatever the platform. This rule would have prevented obstacle 1 and the `folds_hash` issue.

## 7. What was not done

- `run_v1 --final` and `run_generalisation --final` were not rerun (sealed tests).
- No comparison on a Mac: the "platform difference" explanation remains the most likely hypothesis, not a certainty.
- The files in `results/` and the `report/final/` figures rewritten by the scripts were not committed. Only this note is meant for the repository.
