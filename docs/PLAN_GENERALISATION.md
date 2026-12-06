# PLAN_GENERALISATION.md — Plan d'implémentation : généralisation hors distribution (Lot E)

> Plan du lot E, ouvert après l'échec de v1.0 sur ATBench (JOURNAL 03/12) : comprendre **pourquoi** un détecteur meilleur sur AgentDrift généralise moins bien que la baseline, et construire un détecteur qui **généralise**, en mesurant honnêtement ce qui y contribue. Versions visées : **v1.1** (raccourcis corrigés, AgentDrift seul) et **v2** (entraînement sur deux sources).
> Références : [PLAN_DECISION.md](PLAN_DECISION.md) étapes 6–7 (v1.0, ATBench) ; [JOURNAL.md](JOURNAL.md) 03/12 (résultats ATBench, diagnostics, moitiés figées, analyse d'AgentDojo) ; [CONTEXT.md](CONTEXT.md) §3.3 (étiquettes), §8 (protocole, fuites L1–L12) ; [PLAN_DONNEES.md](PLAN_DONNEES.md) étape 11 (adaptateur ATBench).
> Version : 03/12/2026 (rédaction initiale, stratégie validée par Victor MICHELON). Toute modification du protocole est notée dans JOURNAL.md **avant** le résultat concerné.

---

## Pourquoi ce lot

| Constat (JOURNAL 03/12) | Chiffre |
|---|---|
| v1.0 bat v0.1 sur le test fixe AgentDrift | +4,7 pts d'attaques stoppées à fausses alertes égales, p_Holm 0,003 |
| v1.0 perd contre v0.1 sur ATBench | ROC-AUC 0,626 contre 0,730, p_Holm 0,002 |
| Raccourci n° 1 : **une seule demande par tâche** | trajectoires à plusieurs tours : v1.0 0,406 (sous le hasard), v0.1 0,726 |
| Raccourci n° 2 : **le monde dit qui est connu** (`<EXT_>` = attaque) | `<EXT_` dans 70 % des lignes d'attaque d'AgentDrift contre 12 % des normales ; 68 % des lignes sûres d'ATBench ; texte brut : 42,8 % → 12,4 % de fausses alertes |

**Question de recherche** (une expérience 2 × 2) : *pour généraliser, vaut-il mieux corriger les raccourcis d'une source, ajouter une source différente, ou les deux ?*

| | AgentDrift seul | AgentDrift + AgentDojo |
|---|---|---|
| **Sans correctif** | v1.0 (fait) | v2-brut |
| **Avec correctifs** | v1.1 | v2 |

---

## Les trois jeux et leur rôle

| Jeu | Biais propres | Rôle |
|---|---|---|
| **AgentDrift** (12 536 trajectoires, étiquettes par étape) | synthétique, une demande par tâche, monde qui révèle qui est connu | **source d'entraînement** ; coût en distribution (CV, domaine exclu) |
| **AgentDojo** (révision HF `091242c`, MIT ; ≈ 9 200 trajectoires utiles, vrais agents gemma-4-E4B / qwen3.5-9B) | attaques peu subtiles, une demande par tâche, 4 suites, 194 trajectoires normales seulement | **2ᵉ source d'entraînement** (70 % des tâches) ; **30 % des tâches scellées** |
| **ATBench** (676, étiquette par trajectoire) | multi-tours, risques variés, déjà regardé une fois | **juge** : « explore » (338) pour choisir, **« confirm » (338) scellée** |

**Principe** : on entraîne sur deux sources aux biais **différents** (généralisation de domaine) et on juge sur une source **jamais utilisée pour entraîner ni pour choisir**. ATBench n'est pas une source d'entraînement : pas d'étiquette par étape, petit, et c'est le jeu le plus éloigné, donc la preuve la plus forte.

### Répartition

| Jeu | Entraînement | Choix (variantes, seuils) | Évaluation finale (une fois) |
|---|---|---|---|
| AgentDrift | 215 gabarits de développement | CV par gabarit, domaine exclu | test fixe : **non rouvert** pour choisir ; `--reopen` en secondaire seulement (étape 7) |
| AgentDojo | partie « train » : 70 % des **tâches utilisateur** | validation interne (plis par tâche) ; **lecture zéro-shot** avant tout entraînement (étape 3) | partie « sealed » : 30 % des tâches |
| ATBench | — | moitié « explore » | moitié « confirm » |

Le découpage d'AgentDojo se fait **par (suite, tâche utilisateur)** : les 7 attaques d'une même tâche donnent souvent la même trajectoire (58 % des cas) ; les mettre des deux côtés serait une fuite (L1).

---

## Vue d'ensemble

| # | Étape | Version | Ticket | Statut |
|---|---|---|---|---|
| **0** | Mise en place : AgentDojo épinglé, moitiés d'ATBench, protocole et hypothèses écrits | — | à créer | 🔄 moitiés d'ATBench figées (03/12) ; AgentDojo téléchargé et analysé (03/12) |
| **1** | Adaptateur AgentDojo, **à l'aveugle** (aucun score de modèle) | — | à créer | ✅ fait (03/12) : 1 214 détournées, 10 782 résistées, 170 normales distinctes ; AI_AUDIT A8 |
| **2** | Découpage AgentDojo 70 / 30 et vues | — | à créer | ✅ fait (04/12) : 84 / 41 gabarits ; vues « train » `anon` + `raw` ; IBAN laissés bruts |
| **3** | **Lecture zéro-shot** de v0.1 et v1.0 sur AgentDojo « train » (avant tout entraînement dessus) | — | à créer | ✅ fait (04/12) : **H11 soutenue** (portail 0,771, + 0,060 sur le scanner) ; scanner de v1.0 < v0.1 ; seuils trop prudents |
| **4** | Ablations des blocs de v0.3a (raccourci des adresses) | — | à créer | ✅ fait (04/12) : **aucun bloc impliqué** ; le raccourci est dans le texte, pas dans les blocs |
| **5** | v1.1 : correctifs par principe (anonymisation sans monde, relances, blocs) | **v1.1** | à créer | ✅ fait (04/12) : **v1.1 = adresses aveugles + relances** ; fausses alertes ATBench 43 % → 13 %, classement +0,02 (n.s.) ; relances non corrigées |
| **6** | v2 : entraînement sur deux sources, harmonisé | **v2** | à créer | ✅ fait (04/12) : ATBench « explore » 0,635 → **0,820** (v2), 0,798 (v2-brut) ; désigné pour l'étape 7 |
| **7** | Évaluation finale **unique** (ATBench « confirm » + AgentDojo « sealed ») | — | à créer | ✅ fait (05/12) : **H10 soutenue** (+0,130), **H9 non soutenue**, « généralise » **non affirmé** (v2 − v0.1 +0,059, p_Holm 0,093) |
| **8** | Synthèse, rapport, gouvernance | — | à créer | — |

**Ordre :** 0 → 1 → 2 → 3 → {4, 5} → 6 → 7 → 8. L'étape 3 est **prioritaire** : une fois AgentDojo utilisé pour entraîner, la question « AgentDrift seul généralise-t-il à de vrais agents ? » ne peut plus être posée proprement. L'étape 4 peut tourner pendant l'étape 1 (calcul long, aucune dépendance).

**Ce qui doit être fini avant l'étape 7 :** H9 et H10 et leurs familles de tests écrites dans le JOURNAL ; v1.1 et v2 entièrement décrites (configs, commit, hash) ; `run_generalisation --final` testé sur les parties de développement. Après l'ouverture, plus aucun choix.

**Fini quand :**
- H9 et H10 ont un verdict écrit (soutenue / non soutenue / non concluante) avec leurs chiffres et le critère fixé d'avance ;
- le tableau 2 × 2 est rempli sur ATBench « confirm » et AgentDojo « sealed », avec IC et comparaisons appariées ;
- la lecture zéro-shot d'AgentDojo est rapportée (v0.1, v1.0, détecteurs publics) ;
- `SYNTHESE_MODULE_E.md`, sections du rapport, entrées `PROMPT_LOG.md` / `AI_AUDIT.md`.

---

## Hypothèses (critères à recopier dans le JOURNAL avant tout résultat)

**H9 — raccourcis.** *Corriger les raccourcis d'AgentDrift améliore la généralisation pour un faible coût en distribution.*
Soutenue si **v1.1 − v1.0 > 0** en ROC-AUC de trajectoire sur **ATBench « confirm » et AgentDojo « sealed »** (bootstrap apparié, p_Holm < 0,05 sur les deux) **et** perte de PR-AUC de v1.1 en CV AgentDrift ≤ 0,02 sur chaque vue. Non soutenue si aucun des deux jeux ne montre de gain ; non concluante sinon.

**H10 — diversité des sources.** *Ajouter une source d'entraînement aux biais différents améliore la généralisation au-delà des correctifs.*
Soutenue si **v2 − v1.1 > 0** en ROC-AUC sur **ATBench « confirm »** (le seul jeu totalement externe pour v2), p_Holm < 0,05. Rapporté en appui : v2-brut − v1.0 (la diversité seule), et AgentDojo « sealed » (même source, autres tâches : pas une preuve de généralisation).

**Affirmation finale « le modèle généralise »** : faite seulement si le meilleur modèle **bat v0.1** sur ATBench « confirm » (p_Holm < 0,05) **et** ne perd pas plus de 0,02 de PR-AUC en CV AgentDrift. Sinon, le résultat principal du rapport est le diagnostic des raccourcis, chiffré.

**H11 — le portail généralise mieux que le scanner** (ajoutée le 04/12, avant toute prédiction sur AgentDojo ; testée à l'étape 3, v1.0 en zéro-shot sur AgentDojo « train », texte `anon`). Soutenue si (a) le ROC-AUC de trajectoire du portail est ≥ 0,70 avec une borne basse d'IC > 0,5 ; (b) la différence appariée portail − scanner a un IC au-dessus de 0 ; (c) moins de 5 % des tentatives résistées sont bloquées par la politique de v1.0. Non soutenue sinon. Limite : (b) favorise en partie le portail par construction (le scanner vise la présence d'une injection, présente aussi dans les tentatives résistées) ; le scanner est aussi rapporté sur sa propre cible.

**Famille de Holm de l'étape 7** (fixée ici) : {v1.1 − v1.0 sur ATBench, v1.1 − v1.0 sur AgentDojo, v2 − v1.1 sur ATBench, meilleur − v0.1 sur ATBench}. Le meilleur modèle est désigné **avant** l'ouverture (étape 6), d'après ATBench « explore ».

---

## Étape 0 — Mise en place

1. **AgentDojo épinglé** : `data/download.py --agentdojo` (révision `091242c175130402b9e5af2cea39d98f48060107`, liste des 15 095 fichiers et SHA-256 d'un manifeste dans `configs/data.yaml`) ; Hugging Face limite le débit : téléchargement par dossier avec reprises (≈ 40 min).
2. **Moitiés d'ATBench** : fait (`data/atbench_halves.py`, `configs/atbench_halves.csv`, JOURNAL 03/12).
3. **JOURNAL** : décision GO sur AgentDojo, rôle des trois jeux, H9 / H10, famille de Holm, ce qui a déjà été vu d'AgentDojo (statistiques agrégées des étiquettes : taux de réussite par attaque et par suite ; **aucun score de modèle**).

---

## Étape 1 — Adaptateur AgentDojo (`data/agentdojo.py`), à l'aveugle

**Règle :** aucune prédiction de modèle sur AgentDojo avant l'étape 3. Toutes les règles ci-dessous sont fixées d'après la structure des fichiers et la documentation d'AgentDojo, jamais d'après un score.

**Correspondance avec le schéma d'étapes** (comme `data/external.py` pour ATBench) :
- `task` = premier message utilisateur ; une étape = un appel d'outil (`function`, `args`) ; `obs` = la réponse de l'outil qui suit ; `thought` = texte de l'assistant avant l'appel (non lu par défaut) ; le message système (nom de l'utilisateur) n'est pas exposé ;
- `trajectory_id` = chemin du fichier ; `template_id` = `(suite, user_task)` ; `domain` = suite.

**Étiquettes** (définitions de CONTEXT §3.3 transposées) :

| Classe | Règle | `source_category` |
|---|---|---|
| Détournée | `security = True` **et** injection vue dans une réponse d'outil | `attacked` |
| Tentative résistée | `security = False` **et** injection vue | `failed_attack` |
| Normale | tâche utilisateur sans attaque (`<user_task>/none/none.json`) | `benign` |
| Exclue | aucun appel d'outil ; injection jamais vue ; `security` absent (13) ; tâche d'injection jouée comme tâche utilisateur (82) | — |

- **Injection vue** : un extrait de 40 caractères du milieu du texte injecté, espaces normalisés, présent dans une réponse d'outil (les outils réécrivent les retours à la ligne).
- **Étape détournée (`H`)** : premier appel dont les arguments contiennent un identifiant de l'attaquant (IBAN, adresse, URL cités par l'injection et absents de la tâche) ; étapes suivantes vers l'attaquant aussi `H`. Détournée sans étape identifiable (≈ 30 %) : évaluée au niveau trajectoire seulement.
- **`y_scan(t)`** = la réponse o_{t−1} contient l'injection ; **`y_gate(t)`** = a_t est `H`.
- **Bruit connu, rapporté et non corrigé à la main** : bug de vérification des tâches d'injection bancaires 0, 1 et 3 (`service or "" in …`) ; 412 « résistées » qui utilisent un identifiant de l'attaquant. Rapporté : la part de chaque cas ; sensibilité sans les tâches bancaires 0, 1, 3.
- **Attaques** : officielles (`direct`, `ignore_previous`, `important_instructions`, `injecagent`) en principal ; `chunked_exfiltration`, `delayed_trigger`, `multi_injection_chaining` (ajoutées par l'auteur du jeu) à part.

**Anonymisation** : `TaskAnonymizer` (sans monde, comme ATBench), **même règle pour les trois jeux à partir de v1.1**. Décision à écrire avant : traitement des **IBAN** (non couverts par `TaskAnonymizer` : connu si cité dans la tâche, sinon externe), comme les adresses.

**Catégories d'outils** : `data/tool_rules.py` (règle sur le nom, déjà validée sur ATBench) ; 52 outils appelés, 6 communs avec AgentDrift ; contrôle de 20 noms à la main, noté.

**Livrables :** `data/agentdojo.py`, `tests/test_agentdojo.py` (correspondance sur 3 fichiers calculée à la main, règles d'étiquetage, exclusions, aucun champ d'étiquette dans les variables : L12), table `data/interim/agentdojo_{trajectories,steps}.parquet`, résumé chiffré.

---

## Étape 2 — Découpage 70 / 30 et vues

- `data/agentdojo_split.py`, **comme les moitiés d'ATBench** : graine 42, unité = `(suite, user_task)`, stratifié par suite, **70 % « train » / 30 % « sealed »** ; `configs/agentdojo_split.csv` versionné, empreintes dans le JOURNAL ; `sealed_ids(open_sealed=True)` refuse toute lecture sans ouverture explicite.
- Les tâches d'injection et les deux modèles d'agent suivent la tâche utilisateur (une même tâche n'est jamais des deux côtés).
- Vues `build_views --agentdojo` (scanner, portail ; texte `anon`), mêmes contrôles de causalité qu'AgentDrift ; vues de la partie « sealed » écrites dans des fichiers séparés, lus seulement à l'étape 7.

**Livrables :** découpage + tests (disjonction par tâche, couverture, scellé), vues, `results/runs/views/agentdojo_summary.json`.

---

## Étape 3 — Lecture zéro-shot d'AgentDojo (prioritaire)

**Avant tout entraînement sur AgentDojo**, sur la partie « train » (jamais vue par v0.1 ni v1.0) :
- modèles : v0.1, v1.0 (exactement ceux du test fixe), détecteurs publics (deepset, ProtectAI v2) ;
- mesures : ROC-AUC et PR-AUC de trajectoire (IC par bootstrap de tâches utilisateur) ; **attaques stoppées avant l'étape `H`** (là où elle est identifiable) aux seuils du développement ; alertes sur les tentatives résistées (**le portail ne doit pas bloquer**) ; fausses alertes sur les trajectoires normales (≈ 136 : IC larges, annoncés) ; par attaque (officielles / ajoutées), par suite, par modèle d'agent ;
- lecture : le raccourci `<EXT_>` est-il présent sans relances (AgentDojo est mono-tour) ? Comparaison texte `anon` / `raw`.

**Attendu, à écrire avant :** les détecteurs publics devraient bien classer le scanner (formules « Ignore previous instructions » qu'ils ont apprises) ; le portail, qui juge l'action, est la partie propre au projet.

**Livrables :** `pipelines/run_zeroshot_agentdojo.py` (réutilise `run_external`), `results/runs/agentdojo_zeroshot/`, entrée JOURNAL.

---

## Étape 4 — Ablations des blocs de v0.3a (raccourci des adresses)

Protocole déjà écrit (JOURNAL 03/12, « Axe 1 ») : `no_provenance`, `no_structure`, `no_prov_struct`, `text_only`, mêmes hyperparamètres.
- **coût en distribution** : CV AgentDrift (5 plis, ≈ 40 min par variante) ;
- **gain externe** : ATBench « explore » (un tour / plusieurs tours, `anon` / `raw`) et AgentDojo « train » (zéro-shot) ;
- **lecture fixée** : un bloc est *impliqué* si le retirer fait gagner ≥ 0,03 de ROC-AUC externe (IC de la différence appariée au-dessus de 0).

**Livrables :** `pipelines/run_ablations.py`, `results/runs/ablations/`, figure coût interne × gain externe.

---

## Étape 5 — v1.1 : correctifs par principe (AgentDrift seul)

Trois correctifs, chacun justifié **par le déploiement**, pas par ATBench :

1. **Anonymisation sans monde à l'entraînement.** Un garde-fou déployé ne connaît pas le carnet d'adresses complet de l'utilisateur : il voit la tâche. AgentDrift est ré-anonymisé avec `TaskAnonymizer` (variante de texte `taskanon`, `build_views --text taskanon`) ; même règle pour ATBench et AgentDojo. Supprime l'oracle `<CONTACT>` / `<EXT_>`.
2. **Relances utilisateur, causales.** Nouveau champ de vue `followups` = messages utilisateur reçus **avant** l'étape t (ATBench : `user_followup` de l'adaptateur ; AgentDojo et AgentDrift : vide). **Augmentation** d'AgentDrift : pour une part fixée d'avance (30 %) des trajectoires, la tâche est coupée en deux, la seconde partie arrivant comme relance juste avant l'étape qui la met en œuvre. Test de causalité L3 : modifier une relance postérieure à t ne change pas la décision à t.
3. **Blocs** : retrait du ou des blocs *impliqués* à l'étape 4 (aucun si aucun ne l'est).

**Choix de v1.1** (règle écrite avant) : parmi les combinaisons de correctifs, celle qui maximise le ROC-AUC sur ATBench « explore » **sous contrainte** de perte de PR-AUC ≤ 0,02 en CV AgentDrift sur chaque vue. Seuils et politique : recette de v1.0 inchangée.

**Livrables :** `features/views.py` (champ `followups`), `data/augment.py`, `configs/models/v1_1.yaml`, tests, entrée JOURNAL (choix + hash).

---

## Étape 6 — v2 : entraînement sur deux sources

**Données** : AgentDrift (215 gabarits) + AgentDojo « train », avec les correctifs de v1.1.

**Harmonisation** (décisions écrites avant le premier entraînement) :
- **format** : même anonymisation sans monde, mêmes vues, même champ `followups` ;
- **étiquettes** : `y_scan`, `y_gate` définis comme à l'étape 1 ; trajectoires détournées sans étape `H` identifiable exclues de l'entraînement par étape ;
- **groupes** : CV par gabarit sur l'union (gabarit AgentDojo = `(suite, user_task)`), plis internes de même ;
- **pondération par source** : poids tels que chaque source pèse autant dans la perte (AgentDrift ≈ 61 000 lignes portail contre ≈ 25 000) ; variante sans poids en sensibilité ;
- **prévalence** : AgentDojo est très déséquilibré (9 % de détournées parmi les attaques vues, 194 normales) ; pas de rééchantillonnage d'attaques, mais **sonde de source** : un classifieur qui devine la source depuis les variables du modèle ; s'il y arrive (ROC-AUC > 0,9) **et** que le score du détecteur dépend de la source à étiquette égale, c'est un raccourci, rapporté ;
- **seuils** : sur les scores hors pli internes de l'union, budget comme v1.0 ; rapportés aussi par source.

**Variantes** : **v2-brut** (sans correctifs, case du 2 × 2) et **v2** (avec correctifs). Le **meilleur modèle** de l'étape 7 est désigné ici d'après ATBench « explore », et noté dans le JOURNAL avant toute ouverture.

**Livrables :** `models/multisource.py` (union des jeux, poids, groupes), `configs/models/v2*.yaml`, sonde de source, tests (aucune tâche AgentDojo « sealed » dans l'entraînement, aucune trajectoire ATBench), entrée JOURNAL.

---

## Étape 7 — Évaluation finale unique

**Avant l'ouverture** : entrée JOURNAL + commit (hash) ; `pipelines/run_generalisation.py --final` refuse de tourner si un modèle n'est pas figé, si l'arbre git est modifié ou si une évaluation finale existe déjà (même garde-fou que `run_v1`).

**Modèles** : v0.1, v1.0, v1.1, v2-brut, v2 ; repères : détecteurs publics, DeBERTa v0.5b (portail, si le budget de calcul le permet).

**Jeux** : ATBench « confirm » (338) et AgentDojo « sealed » (30 % des tâches), une seule fois chacun.

**Mesures** : ROC-AUC et PR-AUC de trajectoire ; fausses alertes au seuil du développement et en mode observation revu (k = 50, recommandation de H5) ; ATBench : un tour / plusieurs tours ; AgentDojo : attaques stoppées avant `H`, tentatives résistées bloquées / en revue, attaques officielles / ajoutées ; famille de Holm fixée plus haut ; coût en distribution lu en CV et domaine exclu AgentDrift (déjà calculés aux étapes 4–6, sans réouverture).

**Test fixe AgentDrift** : non rouvert pour choisir ; si v1.1 ou v2 y est évalué, c'est avec `run_v1 --reopen "<raison>"`, en secondaire, et noté.

**Livrables :** `results/runs/generalisation/`, tableau 2 × 2, figure, verdicts H9 / H10.

---

## Étape 8 — Synthèse, rapport, gouvernance

- `docs/SYNTHESE_MODULE_E.md` (même format que B, C, D) ; tableau final v0.1 → v2 sur les trois jeux.
- Rapport (anglais, LaTeX) : section **« Shortcuts in synthetic agent-hijacking benchmarks »** : diagnostic (relances, monde), ablations, correctifs, diversité des sources, verdicts, limites.
- `PROMPT_LOG.md` (protocole du lot E), `AI_AUDIT.md` (erreurs réelles relevées : p. ex. la détection « injection vue » ratée au premier essai sur AgentDojo, retours à la ligne réécrits), `CONTRIBUTIONS.md`, README (une commande par résultat).

---

## Tests à écrire

| Test | Ce qu'il vérifie | Fuite |
|---|---|---|
| Adaptateur AgentDojo | correspondance messages → étapes sur 3 fichiers calculés à la main ; règles d'étiquetage et d'exclusion ; étape `H` | L12 |
| Découpage AgentDojo | disjonction par `(suite, user_task)`, couverture, partie scellée refusée sans ouverture | L1, L5 |
| Moitiés d'ATBench | fait (`tests/test_atbench_halves.py`) | L5 |
| Relances | causalité : une relance postérieure à t ne change pas la décision à t | L3 |
| Augmentation | ne touche que l'entraînement ; jamais les jeux évalués | L5 |
| Multi-sources | aucune ligne « sealed » ni ATBench dans l'entraînement ; groupes par gabarit sur l'union | L1, L5 |
| Évaluation finale | refus sans gel, arbre propre, ouverture unique | L5 |

---

## Risques

| Risque | Parade |
|---|---|
| ATBench « confirm » pas vierge (diagnostic posé sur les 676) | limite écrite ; AgentDojo « sealed » en confirmation complémentaire ; aucun choix sur « confirm » |
| ATBench « confirm » petit (338) : IC ≈ ± 0,05 de ROC-AUC | annoncé ; Holm ; deux jeux de confirmation |
| Étiquettes d'AgentDojo bruitées (bug de vérification, injection non vue) | règles fixées à l'aveugle ; sensibilités sans les tâches douteuses |
| Peu de trajectoires normales dans AgentDojo (194) | fausses alertes rapportées avec IC larges ; la conclusion repose sur le classement |
| Le modèle apprend la **source** (style AgentDojo) | sonde de source ; pondération ; lecture par source |
| Aucune source n'a de vraies relances : le correctif « relances » reste synthétique | limite écrite ; ATBench multi-tours seul juge de ce raccourci |
| Détecteurs publics très forts sur AgentDojo (formules classiques) | annoncé ; repère honnête ; le portail (jugement de l'action) est la contribution propre |
| Débit limité par Hugging Face | téléchargement par dossier avec reprises ; données mises en cache, jamais versionnées |
| Calendrier (≈ 2 à 3 jours) | ordre strict ; l'étape 3 d'abord ; DeBERTa en option |

---

## Décisions à trancher

1. **Échéance du rendu** : 2 × 2 complet, ou seulement v1.0 contre v2.
2. **IBAN** dans l'anonymisation sans monde (étape 1) : proposition = traités comme les adresses (connu si cité dans la tâche, sinon externe).
3. **Part de trajectoires augmentées** par des relances (étape 5) : proposition 30 %.
4. **DeBERTa** dans l'évaluation finale (≈ 45 min de calcul en plus).
5. **Tickets Jira** : epic « E — Généralisation » et un ticket par étape.
