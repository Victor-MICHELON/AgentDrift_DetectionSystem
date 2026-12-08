# Reproduction des résultats de la partie 6 (H5, H6, ATBench) sur Windows

> Oscar, 08/12/2026. Reproduction faite par un membre qui n'a pas écrit le code, depuis un clone vide.
> Objectif : vérifier qu'on retrouve les chiffres du rapport en suivant les instructions du dépôt.

## En bref

| Résultat | Verdict |
|---|---|
| Données, anonymisation, plis | **Identiques** à ceux de l'équipe (empreintes et comptages) |
| PR-AUC / ROC-AUC de v0.1 et v0.3a | **Reproduites à 0,001 près** |
| Seuils à 0,2 % et 1 % de fausses alertes | Écarts jusqu'à 0,02 : `run_scores` finit en `MISMATCH` (tolérance 0,001) |
| H5 (slide 12) | **Reproduite** : mêmes conclusions, chiffres à ±0,5 pt |
| H6 | Verdict « soutenue » reproduit, mais **la règle gagnante passe de CUSUM à EWMA** |
| ATBench (slide 14) | **Non reproductible depuis un clone neuf** (3 obstacles, section 5) |

Cinq obstacles à la reproductibilité ont été trouvés. Chacun a un correctif proposé (section 6).

## 1. Conditions

| | |
|---|---|
| Date | 08/12/2026 |
| Machine | PC portable Windows 11 Home, Intel Core i7-1260P (16 threads), 16 Go de RAM |
| Python | 3.12.13, environnement virtuel créé depuis `requirements.txt` (versions identiques à celles de `reproduction.json`) |
| Git | 2.56 (Git for Windows), `core.autocrlf=true` (réglage par défaut de l'installateur) |
| Commit de départ | `6400d09` (`dev-moduleE`), clone neuf dans `C:\dev` (hors OneDrive) |
| Référence | Résultats versionnés dans `results/runs/`, produits sur Mac M4 (Python 3.12.14) |

## 2. Commandes et durées

| Commande | Durée annoncée (Mac M4) | Durée mesurée | Résultat |
|---|---|---|---|
| `pip install -r requirements.txt` + `pip install -e . --no-deps` | ~30 min | ~20 min | OK |
| `pytest` | — | 2 min 10 | 436 passed, 25 skipped, **3 failed** (obstacle 3) |
| `data.download --atbench` | — | 1 min | **Échec** des contrôles d'empreinte (obstacle 1), OK après contournement |
| `data.load`, `data.anonymize` | — | < 1 min chacune | OK |
| `data.external` | — | < 1 min | OK (**absente des instructions**, obstacle 2) |
| `splits.grouped` | — | < 1 min | OK |
| `pipelines.build_views --atbench` | — | 5 min 30 | OK (`--atbench` **absent des instructions**, obstacle 2) |
| `pipelines.run_scores` | ~40 min | **3 h 26** | Tables construites, `MISMATCH` (section 3) |
| `pipelines.run_h5` | courte | 3 min | OK, verdict reproduit |
| `pipelines.run_h6` | courte | 1 min | OK, verdict reproduit, règle gagnante différente |
| `pipelines.run_external` | ~5 min | 1 min | **Échec** (obstacle 5) |

Dans `run_scores`, la partie v0.1 (régression logistique) n'utilise qu'un cœur : 37 et 46 min par table, contre environ 2 min annoncées. La partie v0.3a (LightGBM, `n_jobs: 8`) utilise environ 7 cœurs : 49 min par table. Les durées du README ne valent que pour un Mac M4.

## 3. Données et tables de scores

**Les entrées sont identiques.** Vues scanner (58 488 lignes) et gate (71 024 lignes) : écart nul avec la table de l'EDA. Anonymisation : 0 nom, e-mail ou entreprise résiduel sur 12 536 trajectoires. L'empreinte des plis vaut `c3280867a91eb31f` sous Windows. C'est la valeur déjà signalée dans `JOURNAL.md` (23/11). Son équivalent indépendant des fins de ligne (`folds_hash_lf`) vaut `f69d2d09f08332a9`, exactement la référence.

**Les tables de scores diffèrent légèrement.** Écart maximal avec les `metrics.json` versionnés :

| Table | gate | scanner | v0.4 (première alerte) |
|---|---|---|---|
| v0.1, CV | 0,021 | 0,003 | 0,008 |
| v0.1, LODO | 0,004 | 0,008 | 0,005 |
| v0.3a, CV | 0,022 | 0,003 | 0,005 |
| v0.3a, LODO | 0,008 | 0,011 | 0,014 |

Ce qui reproduit et ce qui ne reproduit pas (détail par pli, CV) :
- **PR-AUC et ROC-AUC** : écart ≤ 0,001 sur les 20 cas (2 versions × 2 vues × 5 plis).
- **Seuil à 0,2 % de FPR** : c'est lui qui crée les plus gros écarts (jusqu'à 0,0215 sur l'échelle des scores). Le rappel associé varie de 0,3 point au plus, et de 1,2 point dans un seul cas (v0.1 gate, cv0).
- **Certains plis sont identiques au chiffre près** (v0.3a gate cv3 et cv4, scanner cv2 et cv4), d'autres non. Une erreur de données ou de code ferait dériver tous les plis.

**Interprétation probable, non démontrée faute de Mac pour comparer :** des différences numériques entre plateformes (x86/Windows contre ARM/macOS) modifient les scores dans les dernières décimales. Les seuils à très faible FPR reposent sur une poignée de scores tout au bout de la distribution, et ce sont eux qui bougent. La tolérance de 0,001 de `run_scores` n'est donc atteignable que sur la même plateforme.

## 4. Comparaison avec le rapport

### H5 : reproduite

| Chiffre du rapport | Rapport | Obtenu | Écart |
|---|---|---|---|
| Fausses alertes, e-mail (budget 5 %, LODO) | 0,5 % [0,1 ; 1,2] | 0,5 % [0,1 ; 1,1] | identique |
| Fausses alertes, web | 27,9 % [18,6 ; 38,5] | 28,3 % [18,6 ; 39,0] | +0,4 pt |
| Fausses alertes, banking / coding / medical | 5,3 / 3,0 / 9,4 % | 4,8 / 2,9 / 9,7 % | ≤ 0,5 pt |
| Domaines significatifs (Holm) | e-mail, web | e-mail, web | identique |
| Verdict H5 | soutenue | soutenue | identique |
| Mode observation revu, k = 50 : moyenne / pire domaine | 6,5 % / 7,2 % | 6,6 % / 7,4 % | +0,1 / +0,2 pt |
| Attaques stoppées, mode observation | 0,875 | 0,876 | +0,001 |

### H6 : verdict reproduit, règle gagnante différente

| Test pré-enregistré (v0.3a, LODO, budget 5 %) | Rapport (Mac) | Obtenu (Windows) |
|---|---|---|
| CUSUM : gain d'attaques stoppées, p_Holm, Δ fausses alertes | +0,42 pt, 0,016, +0,92 pt → **gagne** | +0,25 pt, 0,084, +1,40 pt → ne gagne pas |
| EWMA | +0,61 pt, 0,004, +1,45 pt → ne gagne pas (marge FA) | +0,36 pt, 0,008, +0,88 pt → **gagne** |
| top2 / noisy-or | ne gagnent pas | ne gagnent pas |
| Verdict H6 | soutenue | soutenue |

| A7 : attaques stoppées à fausses alertes observées égales (5 %) | Rapport | Obtenu |
|---|---|---|
| Seuil par étape | 0,876 | 0,876 |
| CUSUM | 0,875 | 0,874 |

La phrase du rapport « CUSUM stoppe +0,42 point (p_Holm = 0,016) » ne se reproduit pas sur une autre plateforme. Ce résultat **conforte** pourtant la lecture du rapport : le gain d'une règle séquentielle vient du seuil transféré, pas de l'accumulation, et la décision de garder le seuil par étape (v0.6) est la bonne. Ici, le « gagnant » du critère pré-enregistré change avec des écarts de l'ordre de 10⁻³ sur les seuils.

Nuance sur A7 : le rapport dit qu'aucune règle séquentielle ne bat le seuil par étape entre 5 et 15 % de fausses alertes. Ici, EWMA le dépasse de 0,08 point à 7,5 % (0,892 contre 0,891). C'est négligeable, mais la phrase n'est pas strictement vraie sur cette plateforme.

### ATBench : non reproduit

Voir l'obstacle 5. Les chiffres v1.0 = 0,626 et v0.1 = 0,730 n'ont pas pu être recalculés.

## 5. Obstacles rencontrés

**Obstacle 1, bloquant sous Windows : le téléchargement échoue au contrôle d'empreinte.**
`download.py` récupère AgentDrift par `git fetch` + `checkout`. Avec `core.autocrlf=true`, le réglage par défaut de Git for Windows, git convertit les fins de ligne des `.jsonl` en CRLF. Les 6 empreintes SHA-256 échouent, et `load` refuse alors de tourner. Vérification : en retirant les `\r` de `data/val.jsonl`, on retrouve exactement l'empreinte attendue (`947e8d28857b…`). Contournement utilisé (session PowerShell uniquement) :
```powershell
$env:GIT_CONFIG_COUNT=1; $env:GIT_CONFIG_KEY_0="core.autocrlf"; $env:GIT_CONFIG_VALUE_0="false"
Remove-Item -Recurse -Force data\raw\agentdrift
python -m agentdrift.data.download --atbench
```
C'est le deuxième problème de fins de ligne sous Windows, après celui de `folds_hash` (`JOURNAL.md`, 23/11).

**Obstacle 2 : des commandes manquent dans les instructions.** Le parcours minimal du README ne contient ni `python -m agentdrift.data.external`, ni les options `--atbench` et `--include-test` de `build_views`. Sans elles, `run_external` ne peut pas tourner. Ce sont les messages d'erreur qui les ont fait découvrir.

**Obstacle 3 : 3 tests échouent sur un clone neuf sans qu'aucun code ne soit cassé.** Dans `tests/test_atbench_halves.py`, la condition `skipif` ne vérifie que le fichier des moitiés, qui est versionné, et pas `data/interim/atbench_steps.parquet`. Les tests ne sont donc pas ignorés avant la préparation des données.

**Obstacle 4 : `run_scores` échoue en `MISMATCH` sur une autre plateforme** (section 3). La tolérance unique de 0,001 s'applique aussi aux seuils à 0,2 % de FPR, qui ne sont pas stables d'une plateforme à l'autre. `reproduction.json` n'enregistre pas la plateforme (OS, processeur), ce qui empêche de distinguer un écart de plateforme d'une régression.

**Obstacle 5 : ATBench n'est pas reproductible depuis un clone neuf.**
1. `run_external` lit `data/processed/views/gate_test.parquet`, qui demande `build_views --include-test`, une commande non documentée.
2. Après avoir réentraîné v1.0, `check_identity` lit `results/runs/v1_0/final/scores.parquet`. Ce fichier est exclu par `.gitignore` (`results/runs/**/*.parquet`), et seul `run_v1 --final`, scellé, le produit.
3. Cette vérification exige une identité à 10⁻⁹ près, impossible d'une plateforme à l'autre vu les écarts de la section 3.

Pour ne pas toucher à la règle du test scellé, la reproduction s'est arrêtée là.

## 6. Correctifs proposés (non appliqués)

| # | Correctif | Fichier |
|---|---|---|
| 1 | Forcer `core.autocrlf=false` dans le clone de données, par exemple `_git(dest, "config", "core.autocrlf", "false")` juste après `init` | `src/agentdrift/data/download.py` (`_clone_at_commit`) |
| 2 | Ajouter `data.external` et `build_views --atbench --include-test` au parcours minimal | `README.md` |
| 3 | Ajouter `atbench_steps.parquet` à la condition `skipif` | `tests/test_atbench_halves.py` |
| 4 | Séparer une tolérance « même plateforme » (0,001) d'une tolérance « autre plateforme » pour les seuils à faible FPR, et écrire `platform.platform()` / `platform.machine()` dans `run_info` | `evaluation/scores.py`, `models/experiment.py` |
| 5 | Versionner l'empreinte (et non le fichier) de `v1_0/final/scores.parquet`, ou rendre `check_identity` explicite (`--skip-identity`) avec un avertissement | `pipelines/run_external.py` |
| 6 | Signaler dans le rapport que le « gagnant » H6 du critère pré-enregistré n'est pas stable d'une plateforme à l'autre | `report/final/*/06_results.tex` |
| 7 | Préciser que les durées du README sont mesurées sur Mac M4, et ajouter un ordre de grandeur pour un PC x86 | `README.md` |

Proposition de gouvernance : une règle d'équipe sur les fins de ligne. Tout fichier haché ou vérifié par empreinte doit être lu ou écrit en LF, quelle que soit la plateforme. Cette règle aurait évité les obstacles 1 et `folds_hash`.

## 7. Ce qui n'a pas été fait

- `run_v1 --final` et `run_generalisation --final` n'ont pas été relancés (tests scellés).
- Aucune comparaison sur Mac : l'explication « différence de plateforme » reste l'hypothèse la plus probable, pas une certitude.
- Les fichiers de `results/` et les figures de `report/final/` réécrits par les scripts n'ont pas été commités. Seule cette note est destinée au dépôt.
