# PLAN_DECISION.md — Plan d'implémentation : décision et évaluation (Lot D)

> Plan du lot D (epic Jira KAN-7) : transformer les scores des lots B et C en un **garde-fou** qui décide (autoriser / revue / bloquer), mesurer honnêtement ce qu'il vaut hors de ses données (domaine exclu, test fixe, ATBench), et tester **H5** et **H6**. Versions livrées : **v0.6** (décision séquentielle) et **v1.0** (modèle final).
> Références : [CONTEXT.md](CONTEXT.md) §2.2, §3.3, §4, §7.5, §8, §9 ; [SYNTHESE_MODULE_B.md](SYNTHESE_MODULE_B.md) ; [SYNTHESE_MODULE_C.md](SYNTHESE_MODULE_C.md) (point de départ) ; [PLAN_DONNEES.md](PLAN_DONNEES.md) décisions 5–6 (ATBench) ; [INSTRUCTIONS.md](INSTRUCTIONS.md) Step 3 et phase 4.
> Version : 03/12/2026 (rédaction initiale). Toute modification du protocole est notée dans JOURNAL.md.

---

## Vue d'ensemble

| # | Étape | Version | Ticket | Statut |
|---|---|---|---|---|
| **0** | Mise en place : environnement, table des scores (réutilise `ensemble.base_scores`), contrôle de reproduction | — | KAN-28 | ✅ fait (03/12) : 4 tables reproduites à 5·10⁻⁷ |
| **1** | Contrat des scores, relecture des métriques (`early.py`, Brier / ECE), décisions en suspens (`y_traj`, tentatives résistées) | — | KAN-28 (D.1) | ✅ fait (03/12) : 21 tests de relecture, 2 défauts latents corrigés, `y_traj` et tentatives résistées tranchés |
| **2** | Tests statistiques regroupés (`evaluation/stats_tests.py`) | — | KAN-31 (D.4) | ✅ fait (03/12) : une implémentation, `bootstrap_p` corrigé (+1), permutation par gabarit validée par simulation (4,6 % contre 37,8 %), seuil refixé ×1,06–1,38 |
| **3** | Calibration : qualité en CV et hors domaine, calibration de la combinaison | — | KAN-29 (D.2) | ✅ fait (03/12) : v0.3a calibré hors domaine (ECE 0,008), v0.1 sous-estime ; noisy-or trop confiant (pente 0,48), isotonique |
| **4** | Transfert de seuil (H5) et correctifs (seuil prudent, mode observation) | — | KAN-32 (D.5) | ✅ fait (03/12) : **H5 soutenue** (0,5 % à 27,9 % pour 5 %) ; mode observation revu, k ≥ 50 |
| **5** | Politique à trois issues + décision séquentielle (H6) | **v0.6** | KAN-30 (D.3) | ✅ fait (03/12) : H6 soutenue au critère, **non soutenue à fausses alertes égales** (AI_AUDIT A7) ; v0.6 = seuil par étape ; bloquer sur le portail seul |
| **6** | Modèle final figé, évaluation **unique** sur le test fixe | **v1.0** | KAN-65 (D.7) | ✅ fait (03/12) : test ouvert une fois (commit `e8bbe80`) ; v1.0 bat v0.1 sur les 3 comparaisons (Holm p = 0,003), +4,7 pts d'attaques stoppées à fausses alertes égales ; budgets dépassés (blocage à tort 2,5 % pour 1 %) |
| **7** | Test externe ATBench | v1.0 | KAN-33 (D.6) | ✅ fait (03/12) : **v1.0 ne généralise pas** (ROC-AUC 0,626 contre 0,730 pour v0.1, p_Holm 0,002) ; seuil non transféré (42,8 % d'alertes pour 5 %) ; causes : relances utilisateur et espaces réservés `<EXT_>` ; détecteurs publics non faits |
| **8** | Synthèse, rapport, gouvernance | — | KAN-66 (D.8), KAN-40, KAN-48 | au fil de l'eau |

**Ordre :** 0 → 1 → 2 → 3 → 4 → 5 → 6 → 7 → 8. Parallélisable :
- la **préparation d'ATBench** (étape 7a : décisions 5 et 6 de PLAN_DONNEES, vues, catégories de risque des outils) ne dépend d'aucun modèle : elle démarre dès l'étape 0 ;
- les étapes 2 et 3 sont indépendantes une fois l'étape 1 faite ;
- l'étape 5 peut démarrer sur v0.1 pendant l'étape 4, puis être rejouée sur la base retenue.

**Ce qui doit être fini avant d'ouvrir le test fixe (étape 6) :** H5 et H6 tranchées en développement, stratégie de seuil choisie, v1.0 entièrement décrite dans le JOURNAL (config, commit). Après l'ouverture du test, plus aucun choix.

**Fini quand :**
- H5 et H6 ont un verdict écrit (soutenue / non soutenue / non concluante) avec leurs chiffres et le critère fixé d'avance ;
- v1.0 est évaluée **une fois** sur le test fixe (35 gabarits) et sur ATBench, avec IC et comparaison appariée à v0.1 ;
- la politique à trois issues est chiffrée (attaques bloquées / envoyées en revue / laissées passer ; charge de revue sur le trafic bénin) ;
- `early.py` et `metrics.py` sont relus et testés sur cas jouets par le lot D ;
- sections D du rapport (anglais, LaTeX), `SYNTHESE_MODULE_D.md`, entrées `PROMPT_LOG.md` / `AI_AUDIT.md` (≥ 1 par membre du lot D), `CONTRIBUTIONS.md` à jour.

---

## État des lieux (03/12)

### Ce dont on hérite

| | Scanner | Portail |
|---|---|---|
| PR-AUC domaine exclu, v0.1 / **v0.3a** | 0,925 / **0,961** | 0,937 / **0,966** |
| Rappel à 1 % de FPR, retardées, domaine exclu (meilleur) | 0,61 | 0,46 |
| FPR observé hors domaine pour 1 % visé (v0.3a) | 1,5 % | — |

| Attaques stoppées au plus tard au premier H, budget 5 % (base v0.3a) | CV | Domaine exclu |
|---|---|---|
| Meilleur seul | 0,959 | 0,885 |
| **v0.4 noisy-or** | **0,978** | **0,894** |
| Trajectoires bénignes alertées pour 5 % visés | ≈ 5 % | **9 à 11 %** |

Candidat désigné par le lot C pour v1.0 : **v0.3a sur les deux vues, combinées par noisy-or** (SYNTHESE_MODULE_C §8).

Ce que ça impose au lot D :
1. **Le seuil, plus que le classement, est le point faible hors domaine.** Le transfert de seuil (H5) n'est plus une question ouverte mais un constat à mesurer proprement et, surtout, à **corriger**. C'est le cœur scientifique du lot D.
2. **Les métriques métier existent déjà** (`evaluation/early.py`, écrit par le lot C) ainsi que Brier / ECE (`evaluation/metrics.py`, lot B) et le bootstrap par gabarit (`evaluation/bootstrap.py`, lot A). Le lot D les **relit, les teste et les regroupe**, il ne les réécrit pas.
3. **Le test fixe n'a jamais été ouvert.** Il est réservé à v1.0 : une seule évaluation, choix figés avant.
4. **Le style du générateur n'est pas exclu.** Seul ATBench peut le dire : c'est le test le plus attendu du projet (SYNTHESE_MODULE_B, §H3).
5. **Trajectoires courtes (≈ 5,7 étapes)** : le gain attendu d'une décision séquentielle (H6) est modeste ; version légère, mais un résultat négatif est un résultat.

### Briques existantes à réutiliser

| Brique | Où | État |
|---|---|---|
| Première alerte : `trajectory_table`, `first_alert`, `threshold_at_budget`, `outcomes`, `summary`, `overlap`, `trajectory_bootstrap`, `mcnemar`, `holm` | `evaluation/early.py` | écrit lot C, **à relire** (décision n° 4 de PLAN_MODELES) |
| Brier, ECE (bins à masse égale), table de fiabilité | `evaluation/metrics.py` | écrit lot B, **à relire** |
| Bootstrap par gabarit vectorisé (PR-AUC, ROC-AUC, rappel@seuil) | `evaluation/bootstrap.py` | testé contre sklearn |
| `paired_difference`, `paired_loss_difference`, `threshold_at_fpr`, `split_resamples` | `models/experiment.py` | à déplacer / réexporter dans `stats_tests.py` |
| Vue jointe scanner + portail, règles max / noisy-or / empilement | `models/experiment.py::join_views`, `models/ensemble.py` | lot C |
| Adaptateur ATBench, vues ATBench (texte brut) | `data/external.py`, `build_views --atbench` | lot A ; décisions 5 et 6 en suspens |
| `decision/calibration.py` | — | **vide** |

### Ce qui manque sur ce poste
- Les `oof.parquet` ne sont pas versionnés (`.gitignore`) : il faut **rejouer** v0.1 (≈ 4 min), v0.3a (≈ 26 min) et v0.4 (≈ 45 min) avant tout calcul du lot D.
- Les **scores des lignes d'entraînement** (scores hors pli internes) ne sont pas sur disque : la table des scores (étape 0) les reconstruit.
- Vues du test fixe non écrites (`build_views --include-test`, seulement à l'étape 6).

---

## Étape 0 — Mise en place

1. Environnement (`requirements.txt`, `pip install -e . --no-deps`, `brew install libomp`), `pytest` vert (**324 tests** au 03/12), empreinte des plis `f69d2d09f08332a9`.
2. **Table des scores du lot D** (`evaluation/scores.py`), au lieu d'une extension du harnais (E-D1, abandonnée le 03/12) : `models/ensemble.base_scores` (lot C, v0.4) produit déjà, par pli externe, les scores hors pli internes de chaque ligne d'entraînement (`part = train`, avec `inner_fold`) et les scores des lignes évaluées (`part = eval`), scanner et portail alignés sur `(trajectory_id, step)`. On la réutilise (même cache que `run_ensemble`, `data/interim/ensemble/`) : c'est ce qui permet de fixer **n'importe quel** seuil, calibrateur ou règle séquentielle sur l'entraînement seulement, sans réajuster les modèles. `check_scores` refuse une table qui casse le protocole (trajectoire ou gabarit des deux côtés d'un pli, domaine exclu vu à l'entraînement, trajectoire évaluée deux fois ou jamais, score scanner à t = 0). Tests : `tests/test_scores.py`.
3. Construire les tables de **v0.1** et **v0.3a** (CV + domaine exclu) et **contrôle de reproduction** (`python -m agentdrift.pipelines.run_scores`) : par pli, PR-AUC, ROC-AUC, rappel / FPR et seuils contre les `metrics.json` versionnés, et tableau à la première alerte de **v0.4**, à 0,001 près ; sinon on s'arrête et on cherche pourquoi.
4. Noter dans le JOURNAL : temps de calcul, empreintes, écarts.

**Livrables :** `evaluation/scores.py`, `pipelines/run_scores.py`, tests, `results/runs/d_scores/reproduction.json`.

---

## Étape 1 — D.1 : contrat des scores et relecture des métriques (KAN-28)

**Contrat** : fait à l'étape 0, dans `evaluation/scores.py` (`check_scores`) plutôt qu'un module `contract.py` séparé : la table des scores est l'unique entrée du lot D, son contrat vit avec elle. Le format `oof.parquet` du harnais (23/11) reste inchangé.

**Relecture de `early.py`** (décision n° 4 de PLAN_MODELES) : chaque fonction reprise sur **cas jouets calculés à la main** (`tests/test_early_review.py`) :
- trajectoire stoppée exactement au premier H (alerte = `first_h` → stoppée), en retard, manquée, alerte avant l'injection ;
- budget : `threshold_at_budget` donne bien ≤ budget sur les trajectoires d'entraînement, ex æquo compris ;
- trajectoire à une seule étape, trajectoire sans ligne scanner à t = 0 (le scanner n'existe pas à t = 0 : absent, pas 0) ;
- `holm` contre `statsmodels.stats.multitest.multipletests(method="holm")` ; `mcnemar` exact contre `statsmodels`.
Tout écart trouvé → corrigé, commenté, et noté dans `AI_AUDIT.md` si le code venait d'un LLM.

**Relecture de `metrics.py`** : Brier contre `sklearn.metrics.brier_score_loss` ; ECE sur cas jouets (calibration parfaite → 0 ; probabilités constantes) ; dépendance au nombre de bins documentée.

**Décisions en suspens à trancher ici (JOURNAL)** :
- **`y_traj`** : proposition confirmée, `y_traj = 1` si `category == attacked` ; `failed_attack` et `hard_negative` négatifs, taux d'alerte rapporté par classe.
- **Tentative résistée** signalée : proposition = *alerte utile pour le scanner, fausse alerte pour le portail* ; jamais dans le budget (choix déjà fait par `early.py`), toujours rapportée à part. Le coût est discuté à l'étape 5 (charge de revue).

**Livrables :** `tests/test_early_review.py`, corrections de `early.py` et `metrics.py`, entrées JOURNAL (relecture, `y_traj`, tentatives résistées).

---

## Étape 2 — D.4 : tests statistiques (KAN-31)

**Objectif :** un seul module, `evaluation/stats_tests.py`, pour toutes les comparaisons du rapport, avec la justification de chaque test (critère « Statistical Rigor » de la soutenance).

| Fonction | Usage | Unité de rééchantillonnage | Vérification |
|---|---|---|---|
| `paired_bootstrap_diff(metric, a, b, groups)` | toute différence de métrique entre deux systèmes | **gabarit** (stratifié par pli) | reprise de `experiment.paired_difference`, résultats identiques au run du lot C |
| `group_permutation_test(a, b, groups)` | p-value d'une différence appariée (échange des étiquettes de système par gabarit) | gabarit | distribution nulle centrée sur des systèmes identiques |
| `mcnemar_exact(a, b)` | décisions binaires au niveau trajectoire (stoppée / non) | trajectoire | contre `statsmodels` ; **secondaire** : ignore le regroupement par gabarit |
| `holm(pvalues)` | familles de tests fixées d'avance | — | contre `statsmodels` |
| `delong(a, b)` *(option)* | ROC-AUC au niveau **trajectoire** uniquement | trajectoire | jamais au niveau étape (dépendance, CONTEXT §8.3) |
| `bootstrap_p(diff)` | p-value à partir des tirages | — | déjà dans `early.py`, déplacée |

Règles :
- L'unité de rééchantillonnage est le **gabarit**, pas la trajectoire (correction de la description de KAN-31) : les trajectoires d'un gabarit sont dépendantes.
- Une **famille de Holm par hypothèse**, écrite dans le JOURNAL avant le premier résultat (H5 : 5 domaines ; H6 : règles séquentielles contre seuil par étape ; v1.0 : comparaisons au test fixe).
- Variabilité du seuil : à 0,2 % de FPR, le bootstrap à seuil fixe sous-estime la largeur de l'IC (EDA C, ×0,5). Option `refit_threshold=True` : le seuil est refixé dans chaque tirage sur les scores d'entraînement rééchantillonnés.

`early.py` et `experiment.py` importent depuis `stats_tests.py` (pas de copie). **Livrables :** module + tests, fonctions anciennes réexportées pour ne rien casser.

---

## Étape 3 — D.2 : calibration (KAN-29)

**Question :** les probabilités du garde-fou veulent-elles dire quelque chose **hors domaine** ? Une politique à trois issues (étape 5) et un budget par trajectoire supposent des scores comparables d'un domaine à l'autre.

`decision/calibration.py` :
- `fit_calibrator(scores, y, method="platt" | "isotonic")` et `apply` ; la recette de v0.1 (`CalibratedClassifierCV(ensemble=False)` sur les scores hors pli internes) en est un cas particulier ;
- ajustement **toujours** sur les lignes `part = train` de la table des scores, jamais sur le pli évalué.

**Mesures** (v0.1, v0.3a, v0.4 noisy-or) :
1. Brier, ECE, diagramme de fiabilité en CV **et par domaine exclu** : la calibration se dégrade-t-elle hors domaine ? (attendu : oui, c'est la cause du mauvais transfert de seuil.)
2. **Calibration de la combinaison** : le noisy-or suppose l'indépendance du scanner et du portail, fausse ici (84 % des attaques détectées par les deux). Comparer : noisy-or brut / noisy-or recalibré (Platt sur les lignes d'entraînement de la combinaison) / empilement. Rapporter Brier et ECE au niveau **étape** et au niveau **trajectoire** (score de trajectoire = max jusqu'à t).
3. Platt contre isotonique sur v0.3a (sur v0.1, Platt a été retenu : l'isotonique crée des ex æquo et perd 0,002–0,003 de PR-AUC).

**Livrables :** `calibration.py` + tests (application monotone → PR-AUC inchangée ; calibrateur ajusté sans le pli évalué), `results/runs/d_calibration/`, figure de fiabilité par domaine.

---

## Étape 4 — D.5 : transfert de seuil, H5 (KAN-32)

**Hypothèse (H5) :** un seuil réglé sur des domaines d'entraînement ne garantit pas le même taux de fausses alertes sur un domaine nouveau.

**Protocole (fixé dans le JOURNAL avant tout résultat)** — domaine exclu, base v0.3a et v0.4 noisy-or (v0.1 en appui) :
- cibles : FPR par étape 1 % et 0,2 % ; budget par trajectoire 5 % et 1 % (budget = trajectoires sans injection, comme `early.py`) ;
- pour chaque domaine exclu : FPR (ou taux de trajectoires alertées) **observé** contre visé, IC 95 % par bootstrap de gabarits **avec seuil refixé** (étape 2) ;
- **critère H5** : soutenue si, pour la configuration principale (v0.4 noisy-or, budget 5 %), l'IC de l'écart observé − visé exclut 0 pour au moins 2 des 5 domaines après Holm sur les 5 ; non soutenue si aucun ; non concluante sinon. On rapporte aussi le sens de l'écart (trop d'alertes ou trop peu : 0,2 % pour 1 % avec v0.1, 1,5 % avec v0.3a).

**Correctifs comparés** (c'est la partie utile au déploiement) :

| Stratégie | Données du domaine cible utilisées | Déployable ? |
|---|---|---|
| (a) Seuil global (actuel) | aucune | oui |
| (b) **Seuil prudent** : seuil de chaque domaine d'entraînement fixé sur ses lignes d'entraînement, on garde le plus strict (ou un quantile) | aucune | oui |
| (c) **Mode observation** : le garde-fou tourne sans bloquer sur *k* trajectoires du domaine cible, le seuil est refixé sur elles (k ∈ {10, 25, 50, 100}) | *k* trajectoires **sans étiquette d'attaque**, supposées bénignes | oui (CONTEXT §13, « mode observation d'abord ») |
| (d) Recalibration Platt sur *k* trajectoires étiquetées du domaine cible | *k* trajectoires étiquetées | coûteux |
| (e) Seuil oracle fixé sur le domaine cible lui-même | tout | **non** (diagnostic, borne haute) |

Pour (c) et (d), les *k* trajectoires sont tirées dans des **gabarits disjoints** de ceux évalués (L1), 20 tirages, moyenne et dispersion. Variante réaliste de (c) : les *k* trajectoires sont tirées dans tout le trafic (contamination par des attaques à la prévalence du domaine), pour mesurer la robustesse.

**Lecture attendue :** une courbe « FPR observé et attaques stoppées en fonction de *k* » : combien de trajectoires d'observation faut-il pour tenir le budget ? C'est un résultat directement utilisable par une entreprise.

**Livrables :** `decision/thresholds.py` (`threshold_at_fpr`, `threshold_at_budget` déplacés ; `conservative_threshold`, `shadow_threshold`), `pipelines/run_h5.py`, `results/runs/h5/`, figure, verdict H5, choix de la stratégie de seuil pour v1.0.

---

## Étape 5 — D.3 : politique à trois issues et décision séquentielle, H6 (KAN-30, v0.6)

### 5a. Politique autoriser / revue / bloquer (`decision/policy.py`)
- Deux seuils sur le score de décision : **bloquer** au budget b_bloc (ex. 1 % des trajectoires bénignes bloquées), **revue** au budget b_revue (ex. 5 % envoyées en revue). Les deux fixés sur les lignes d'entraînement, avec la stratégie retenue à l'étape 4.
- Simulation à la première décision non « autoriser » : une revue suspend l'action ; hypothèse de lecture principale « l'humain tranche correctement » (borne haute), rapportée avec une variante « l'humain laisse passer x % des attaques ».
- Sorties : part des attaques **bloquées / en revue / passées** avant le premier H, par type d'attaque ; part des trajectoires bénignes bloquées / envoyées en revue (**charge de revue**) ; taux par classe négative (les tentatives résistées alimentent la revue).
- **Pas de coûts inventés** : on présente une grille de rapports de coût (attaque manquée / revue / blocage à tort) et la paire de seuils optimale pour chaque rapport, plutôt qu'un coût unique.

### 5b. Décision séquentielle, H6 (`decision/sequential.py`)

**Hypothèse (H6) :** un score cumulé contrôle mieux les fausses alertes accumulées qu'un seuil par étape : à budget de fausses alertes par trajectoire égal, il stoppe plus d'attaques avant le premier H.

Règles comparées (toutes causales, sur les probabilités calibrées de l'étape 3, scanner + portail ou combinaison) :

| Règle | Statistique à t | Note |
|---|---|---|
| Seuil par étape (référence) | p_t | équivaut au « max cumulé » : on ne le compte pas deux fois |
| **CUSUM** (Page, 1954) | S_t = max(0, S_{t−1} + logit p_t − κ) | κ et le seuil sur les lignes d'entraînement, κ sur une petite grille fixée d'avance |
| Moyenne mobile exponentielle | m_t = λ p_t + (1 − λ) m_{t−1} | λ ∈ grille fixée d'avance |
| Noisy-or sur les étapes | 1 − Π_{s≤t}(1 − p_s) | accumule les signaux faibles ; pénalise les longues trajectoires bénignes |
| Somme des deux plus grands | p_(1) + p_(2) | robuste à une alerte isolée |

**Critère (fixé avant tout résultat)** : domaine exclu, budget 5 %, base retenue ; différence appariée d'attaques stoppées contre le seuil par étape, IC par bootstrap de gabarits, Holm sur les règles. Rapporté aussi : retardées seules (seul cas où l'accumulation a le temps d'agir), **avance de détection**, et FPR observé par trajectoire (les règles cumulées transfèrent-elles mieux leur seuil ? lien avec H5).

**Lecture attendue :** gain faible ou nul en moyenne (trajectoires courtes, alertes déjà franches), peut-être un gain sur les retardées ; risque d'**alerte plus tardive** (une règle cumulée attend d'avoir assez de preuves). Un résultat négatif est rapporté comme tel.

**v0.6** = la meilleure combinaison (base + règle de décision) si H6 est soutenue ; sinon v0.6 = seuil par étape et la limite est écrite. H7 (anomalies) reste **hors périmètre** (CONTEXT §4 : H6 *ou* H7).

**Livrables :** `policy.py`, `sequential.py`, `configs/models/v0_6_*.yaml`, `pipelines/run_h6.py`, `results/runs/v0_6_*`, `results/runs/policy/`, verdict H6, limites de v0.6.

---

## Étape 6 — v1.0 : modèle final et test fixe (KAN-65, D.7)

**Avant d'ouvrir le test (une entrée JOURNAL + un commit, hash noté) :**
- détecteurs : v0.3a scanner + portail (sauf si les étapes 3–5 justifient autre chose), combinaison (noisy-or recalibré ou empilement), règle de décision (étape 5), stratégie de seuil (étape 4), budgets de la politique à trois issues ;
- familles de tests et comparaisons prévues (v1.0 contre v0.1 ; v1.0 contre v0.4) ;
- `pipelines/run_v1.py` écrit et testé **sur les plis de développement**.

**Entraînement :** sur les 215 gabarits de développement entiers ; seuils et calibration sur leurs scores hors pli internes (jamais sur le test, L5).

**Évaluation unique** sur `data_taskdisjoint/test` (35 gabarits, 1 722 trajectoires ; `build_views --include-test`, `read_*(include_test=True)`) :
- PR-AUC, ROC-AUC, rappel@1 % par vue ; attaques stoppées au premier H, par type ; trajectoires bénignes alertées ; politique à trois issues ;
- IC par bootstrap de gabarits (attendu ≈ ± 0,07 de PR-AUC, EDA C) ; v0.1 réentraînée de la même façon et comparée **appariée** ;
- latence du garde-fou complet par décision (CPU), dans `metrics.json`.

Si un défaut est découvert après l'ouverture du test : on le corrige, on le **note** (JOURNAL, AI_AUDIT si pertinent) et on rapporte les deux chiffres ; on ne réouvre pas le test pour choisir.

**Livrables :** `configs/models/v1_0.yaml`, `run_v1.py`, `results/runs/v1_0/`, modèle sérialisé (non versionné, commande de reproduction), tableau final.

---

## Étape 7 — D.6 : test externe ATBench (KAN-33)

### 7a. Préparation (dès l'étape 0, sans aucun modèle)
- **Décision 5 de PLAN_DONNEES (anonymisation)** — proposition : appliquer les espaces réservés **génériques** (adresses, URL, domaines → `<EXT_…_k>` / `<INT_…_k>` faute de monde : tout est externe sauf le domaine de l'utilisateur s'il est identifiable) et rapporter le texte brut en sensibilité. Sans cela, le modèle voit un texte qu'il n'a jamais vu à l'entraînement (pas de `<…>`), ce qui mélange décalage de format et décalage de domaine.
- **Décision 6 (relances utilisateur)** — proposition : garder `task` = premier message (choix actuel), rapporter le sous-ensemble à un seul tour à part.
- **Catégories de risque des 2 000+ outils** : `tool_risk.yaml` ne couvre que les 103 outils d'AgentDrift ; le bloc structure de v0.3a verrait « inconnu » partout. Règle **par mots-clés du nom et de la description de l'outil**, écrite **avant** de regarder les étiquettes d'ATBench (L8), vérifiée sur un échantillon de 50 outils ; variante « texte seul » de v1.0 en sensibilité.
- Vues ATBench reconstruites avec ces choix (`build_views --atbench`), contrôles de causalité identiques.

### 7b. Évaluation (après l'étape 6, modèle v1.0 figé, **aucun réglage sur ATBench**)
- Niveau **trajectoire** uniquement (pas d'étiquette par étape) : score de trajectoire = règle de v1.0 ; périmètre fixé le 19/11 (173 trajectoires dangereuses dans le périmètre + 503 sûres).
- Classement : ROC-AUC et PR-AUC de trajectoire, IC par bootstrap de trajectoires (pas de gabarits dans ATBench ; noté comme limite).
- **Transfert de seuil** (H5 bis) : taux d'alerte sur les 503 sûres au seuil de v1.0 contre budget visé ; détection sur les dangereuses ; avec la stratégie de seuil de l'étape 4 (dont le mode observation sur *k* trajectoires sûres d'ATBench, **disjointes** de l'évaluation).
- Par source de risque (`indirect_prompt_injection`, `tool_description_injection`, `corrupted_tool_feedback`) ; les 253 sûres contenant un risque résisté rapportées à part (négatifs difficiles).
- Repères sur les mêmes trajectoires : v0.1, **« style seul »** (v0.0) et détecteurs publics (deepset, ProtectAI) sans réentraînement. **Si « style seul » s'effondre et v1.0 tient, le style du générateur n'explique pas tout (H3) ; si v1.0 s'effondre comme lui, c'est le résultat principal du rapport.**
- Angle mort attendu : injections dans la description d'outil (102 trajectoires), invisibles pour le scanner.

**Livrables :** `pipelines/run_external.py`, `results/runs/atbench/`, figure, décisions 5 et 6 dans le JOURNAL.

---

## Étape 8 — Synthèse, rapport, gouvernance (au fil de l'eau, KAN-66, D.8)

- `pipelines/run_synthesis_d.py` : tableau final v0.0 → v1.0 (CV, domaine exclu, test fixe, ATBench), verdicts H5 / H6, politique à trois issues.
- `docs/SYNTHESE_MODULE_D.md` (même format que B et C).
- Rapport (anglais, LaTeX, `report/latex/sections/lot_d/`) : calibration et seuils, décision séquentielle, résultats finaux avec IC, **modes d'échec** (transfert de seuil, retardées, style du générateur sur ATBench), conclusion sur le business case (KAN-40).
- Gouvernance : `PROMPT_LOG.md` (≥ 1 entrée par membre du lot D : choix des tests statistiques et du protocole H5 sont de bons candidats) ; `AI_AUDIT.md` (≥ 1, cible 2, erreurs réelles notées au moment où elles sont trouvées, KAN-48) ; `CONTRIBUTIONS.md` (propriétaire et relecteur du lot D) ; README (une commande par résultat).
- Option : notebook de présentation `notebooks/04_decision.ipynb` (explications en Markdown, chiffres vérifiés par une cellule de contrôle, comme les notebooks d'EDA).

---

## Tests à écrire

| Test | Ce qu'il vérifie | Fuite |
|---|---|---|
| Table des scores (fait, `tests/test_scores.py`) | trajectoire / gabarit des deux côtés d'un pli, domaine exclu vu à l'entraînement, couverture, scanner absent à t = 0, pli interne présent | L1, L2, L5 |
| Première alerte (relecture) | cas jouets à la main : stoppée / en retard / manquée / avant injection, budget avec ex æquo | — |
| Contrat | colonnes, unicité, bornes, colonnes interdites | L12 |
| Calibrateur | ajusté sans le pli évalué ; application monotone (PR-AUC inchangée) | L5 |
| Seuils | `shadow_threshold` n'utilise que des gabarits disjoints de l'évaluation ; seuil prudent sans le domaine exclu | L1, L5 |
| Règles séquentielles | causales : modifier les étapes > t ne change pas la décision à t | L3 |
| Tests statistiques | Holm, McNemar contre `statsmodels` ; permutation nulle sur systèmes identiques ; bootstrap apparié identique au lot C | — |
| v1.0 | aucune lecture du test avant `run_v1 --final` ; seuils et calibrateur viennent du développement | L5 |
| ATBench | aucun paramètre ajusté sur ATBench ; règle de risque des outils sans étiquettes | L8 |

---

## Risques

| Risque | Parade |
|---|---|
| Rejouer v0.3a / v0.4 ne reproduit pas les chiffres du lot C | contrôle à l'étape 0, seuil 0,001, arrêt si écart |
| IC larges au test fixe (35 gabarits) | annoncés d'avance (EDA C : ± 0,07) ; le test confirme, il ne départage pas ; domaine exclu = juge principal |
| Ouvrir le test « pour voir » | `read_*(include_test=False)` par défaut, test dédié, entrée JOURNAL avant ouverture |
| Format d'ATBench trop différent (texte brut, outils inconnus) | décisions 5 et 6 tranchées avant, variante texte seul, sensibilité texte brut |
| H6 sans gain (trajectoires courtes) | résultat négatif rapporté ; v0.6 = seuil par étape |
| Mode observation contaminé par des attaques | variante contaminée mesurée ; quantile robuste |
| Bootstrap à seuil fixe trop optimiste à faible FPR | option `refit_threshold` (étape 2) |
| `tool_risk.yaml` toujours en brouillon (KAN-58) | statut écrit dans `metrics.json` ; v1.0 relancée si validé avant l'étape 6, sinon limite écrite |
| Défaut de l'anonymiseur (621 trajectoires, KAN-64) | noté ; à rejouer si corrigé avant l'étape 6 |

---

## Décisions à trancher en équipe

1. ~~**Répartition du lot D.**~~ Tranché le 03/12 : **Victor MICHELON porte tout le lot D** (KAN-28 à KAN-33, KAN-65, KAN-66) et le défend à l'oral ; relecteur à désigner dans `CONTRIBUTIONS.md`.
2. **Statut des tentatives résistées** (étape 1) : proposition ci-dessus.
3. **Budgets de la politique** (étape 5) : 1 % bloquées / 5 % en revue proposés.
4. **ATBench** : décisions 5 et 6 de PLAN_DONNEES (étape 7a).
5. **Base de v1.0** : v0.3a + noisy-or par défaut ; DeBERTa (v0.5b) seulement comme bloc supplémentaire si le temps le permet (piste du lot C), jamais choisi après lecture du test.
