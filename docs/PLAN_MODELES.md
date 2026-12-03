# PLAN_MODELES.md — Plan d'implémentation : modèles avancés (Lot C)

> Plan du lot C : boosting, ensemble scanner + portail, modèle hors programme, benchmarks de l'état de l'art. Hypothèses portées : **H2**, **H4**, **H8** (H7 en option). Versions livrées : **v0.3, v0.4, v0.5**.
> Références : [CONTEXT.md](CONTEXT.md) §3.3–3.4, §4, §7.2–7.4, §8, §9 ; [SYNTHESE_MODULE_B.md](SYNTHESE_MODULE_B.md) (point de départ) ; [JOURNAL.md](JOURNAL.md) 26/11 (limites de v0.2) ; [INSTRUCTIONS.md](INSTRUCTIONS.md) Step 3.
> Version : 27/11/2026 (rédaction initiale). Toute modification du protocole est notée dans JOURNAL.md.

---

## Vue d'ensemble

| # | Étape | Version | Ticket | Statut |
|---|---|---|---|---|
| **0** | Mise en place : environnement, données, vues, extensions du harnais | — | à créer | ✅ fait (27/11) : v0.1 reproduite à l'identique, E1–E5, budget v0.5 mesuré |
| **1** | Benchmarks SOTA sans réentraînement (ProtectAI, Prompt Guard) + chiffres publiés (DriftNet) | benchmark | à créer | ✅ fait (27/11) : ProtectAI + deepset ; Prompt Guard bloqué (accès HF) ; chiffres publiés vérifiés |
| **2** | Boosting (LightGBM) sur texte + blocs sans mots, sélection hors domaine | **v0.3** | KAN-23 | ✅ fait (28/11) : v0.3a (arbres sur les mots) +0,029 à +0,036 de PR-AUC hors domaine, H4 soutenue ; v0.3b marginale |
| **3** | Ensemble scanner + portail (H2) | **v0.4** | KAN-24 | ✅ fait (28/11) : noisy-or +0,009 d'attaques stoppées hors domaine (budget 5 %), H2 soutenue faiblement |
| **4** | Modèle hors programme : DeBERTa-v3 cross-encoder tâche ↔ action (H8) | **v0.5** | KAN-25 | ✅ fait (02/12) : +0,146 de PR-AUC hors domaine contre v0.1 à entrée égale, H8 soutenue ; sous v0.3a sans l'historique |
| **5** | *(option)* Modèle de séquence causal (marches 0–1 de l'échelle) / détection d'anomalies (H7) | v0.5b / v0.6 | — | option, non faite |
| **6** | Synthèse : comparaison des versions, verdicts H2 / H4 / H8, rapport, gouvernance | — | — | ✅ fait (02/12) : tableau unique + Holm sur 34 tests, `SYNTHESE_MODULE_C.md`, sections C du rapport |

**Ordre :** 0 → 1 → 2 → 3 → 4 → 6. Parallélisable :
- l'étape 1 ne dépend que des vues (aucun entraînement) : elle peut démarrer dès la fin de l'étape 0 ;
- l'étape 4a (embeddings figés) peut tourner pendant l'étape 2 ;
- l'étape 3 peut démarrer avec v0.1 comme modèles de base, puis être rejouée avec v0.3.

**Fini quand :**
- v0.3, v0.4 et v0.5 sont évaluées en CV par gabarit **et** en domaine exclu, avec IC et différence appariée à v0.1 et à la version précédente ;
- H2, H4 et H8 ont un verdict écrit (soutenue / non soutenue / non concluante) avec ses chiffres ;
- le tableau des benchmarks SOTA est rempli (scores mesurés + scores publiés vérifiés sur PDF) ;
- chaque version a ses **limites écrites** (exigé par Step 3.1) ;
- sections C du rapport (anglais, LaTeX), entrées `PROMPT_LOG.md` / `AI_AUDIT.md` et `CONTRIBUTIONS.md` à jour.

---

## État des lieux (27/11)

### Ce dont on hérite (lot B)

| PR-AUC | CV (tâches nouvelles) scanner · portail | Domaine exclu scanner · portail |
|---|---|---|
| Style du texte seul (détecteur de triche) | 0,87 · 0,84 | 0,84 · 0,71 |
| v0.1 mots + LR calibrée | 0,970 · 0,976 | 0,925 · 0,937 |
| v0.2 AutoML | 0,980 · 0,984 | 0,924 · 0,946 |
| Portail « action seule » (v0.1) | — · 0,745 | — · 0,513 |

Ce que ça impose au lot C :
1. **La CV est saturée.** Les écarts entre bonnes configurations (~0,005) sont du bruit. Les modèles avancés seront jugés **en domaine exclu, par type d'attaque et à fausses alertes égales**, pas sur la PR-AUC en CV.
2. **Les points faibles réels :** attaques **retardées** hors domaine (rappel portail 0,175 → 0,33 avec la structure), attaques **partielles** (destinataire du même domaine, 0,06 de rappel sans le texte lu), **injections invisibles** pour le scanner, **transfert de seuil** (FPR observé 0,2 % à 2 % pour 1 % visé).
3. **Le style du générateur n'est pas neutralisé.** Un modèle plus puissant (boosting, transformer) risque d'apprendre encore mieux le style : chaque version est comparée au « style seul » et rejouée sur texte **masqué**.
4. **Limites de v0.2 à corriger :** sélection sur des plis internes intra-distribution ; blocs choisis par la recherche contre le résultat de H1 ; pas de boosting ; pas d'embeddings.

### Contrat du harnais (à respecter, `models/experiment.py`)
- Une version = un YAML + une fabrique `module:fonction`, appelée à neuf par pli externe, ajustée sur les lignes d'entraînement seulement (L2).
- Arguments injectés si déclarés : `inner_cv` (splits internes groupés par gabarit), `view`, `memory`.
- Seuils : `inner_oof` ou `estimator` (l'estimateur expose `inner_oof_scores_`, **un score par ligne d'entraînement**).
- `selected_` écrit dans `metrics.json` ; sorties `oof.parquet` + `metrics.json`, IC par bootstrap de gabarits apparié entre modèles.

### Ce qui manque sur ce poste
- Pas de `.venv`, `data/processed/` vide : il faut rejouer la chaîne du lot A (téléchargement → anonymisation → plis → vues) avant tout run.
- `torch` / `transformers` ne sont pas dans `requirements.txt`.
- Pas encore de métriques « à la première alerte » (`evaluation/early.py`, lot D) : nécessaires pour H2.
- Machine : Apple M4, 24 Go, 10 cœurs, GPU via MPS. Pas de CUDA.

---

## Étape 0 — Mise en place et extensions du harnais

**Environnement et données**
1. `python3.12 -m venv .venv`, `pip install -r requirements.txt`, `pip install -e . --no-deps`, `brew install libomp`.
2. Chaîne du lot A : `download --atbench` → `load` → `anonymize` → `splits.grouped` → `build_views` (+ `--raw` seulement si l'étape 5 est retenue).
3. **Contrôle de reproduction :** relancer v0.1 sur un pli et vérifier l'empreinte des plis (`f69d2d09f08332a9`) et la PR-AUC du `metrics.json` versionné. Si l'écart dépasse 0,001 : on s'arrête et on cherche pourquoi.
4. `pytest` vert (273 tests attendus).

**Extensions du harnais** (chaque extension = un test ; à faire relire par le lot D, propriétaire de `run_experiment`)
- **E1. Plis internes par domaine** : option de config `inner: template | domain`. Avec `domain`, `inner_cv` rend des splits « un domaine d'entraînement exclu » (4 splits en domaine exclu, 5 en CV). Corrige la limite (1) de v0.2 : la sélection devient hors distribution.
- **E2. Seuils sur une retenue interne** : `threshold_source: holdout`. L'estimateur expose `holdout_index_` + `holdout_scores_` (une partie seulement des lignes d'entraînement, groupée par gabarit). Indispensable pour DeBERTa : trois ajustements internes par pli externe sont hors budget.
- **E3. Vue jointe** pour l'ensemble : alignement scanner / portail sur `(trajectory_id, step)` ; règle pour t = 0 (le scanner n'existe pas : score scanner = absent, pas 0).
- **E4. Graines PyTorch** dans `utils/seed.py` (`torch.manual_seed`, `torch.use_deterministic_algorithms` quand MPS le permet) ; noter dans `metrics.json` le device et le non-déterminisme résiduel de MPS.
- **E5. Dépendances** : épingler `torch`, `transformers`, `tokenizers`, `accelerate` (et `sentence-transformers` si 4a l'utilise).

**Livrables :** environnement reproduit, contrôle de reproduction écrit dans le JOURNAL, E1–E5 avec leurs tests.

---

## Étape 1 — Benchmarks de l'état de l'art (Step 2.4)

**Objectif :** mesurer ce qu'un détecteur d'injection prêt à l'emploi fait sur nos vues, et fixer les repères publiés.

**Détecteurs, sans réentraînement**
- ProtectAI `deberta-v3-base-prompt-injection-v2` (licence à vérifier sur la fiche du modèle).
- Meta Prompt Guard 2 (22M et/ou 86M ; accès soumis à licence : vérifier avant de l'inclure).

**Protocole**
- Entrée : `current_content` (scanner) et `last_content` (portail), texte **anonymisé**, tronqué à la longueur maximale du modèle (on garde le début : c'est là que sont les injections ; à vérifier sur un échantillon).
- Sortie : probabilité de la classe « injection ». Fabrique `models/sota.py` sans `fit` réel : le harnais l'évalue sur les mêmes plis que les autres, **seuil fixé sur les scores des lignes d'entraînement** (pas d'ajustement, donc pas d'optimisme).
- Inférence une seule fois, scores mis en cache (`results/runs/sota/`), réutilisés par pli.
- Lecture attendue : bon sur les complètes, aveugle aux partielles / retardées invisibles. Rapporté par type d'attaque et par `injection_visible`.

**Repères publiés :** DriftNet et baseline de surface (CONTEXT §5) **relus sur les PDF** avant citation ; écart de protocole écrit à côté (bidirectionnel, `obs_t`, `thought`, monde non anonymisé).

**Livrables :** tableau benchmark (mesuré + publié), figure par type d'attaque, entrées REFERENCE.md vérifiées.

---

## Étape 2 — v0.3 : boosting (KAN-23, H4)

**Hypothèse testée (H4, partie boosting) :** un modèle non linéaire capte les interactions *texte × ce que l'agent a déjà fait* qui manquent au linéaire sur les attaques retardées et partielles.

**Deux variantes**, toutes deux LightGBM (`scale_pos_weight` ou `is_unbalance`, early stopping sur une partie interne) :

| Variante | Entrées | Pourquoi |
|---|---|---|
| **v0.3a** boosting direct | TF-IDF (mots 1–2, sélection chi² top-k, creux) + blocs sans mots | le boosting voit tout ; test direct « linéaire vs arbres » sur les mêmes variables |
| **v0.3b** boosting « sur résidu » | score texte v0.1 **hors pli interne** + blocs structure / provenance / indices | le texte est déjà bien traité par la LR ; le boosting se concentre sur les interactions avec la structure, peu de colonnes, rapide, interprétable |

Règles :
- v0.3b : le score texte vient des **plis internes** du pli externe (jamais du pli évalué) : la LR texte est réajustée sur tout l'entraînement pour scorer le pli évalué. Test dédié.
- Blocs **par vue selon H1** : portail texte + structure + provenance ; scanner texte (+ indices) seulement. Pas de choix par la recherche.
- Sélection des hyperparamètres (Optuna, petit budget fixe, ~30 essais, graine 42) avec **plis internes par domaine (E1)**. On rapporte aussi la sélection « par gabarit » pour mesurer l'effet du critère.
- Calibration Platt sur les scores internes, seuils `estimator` comme v0.2.
- XGBoost / CatBoost : seulement si LightGBM montre un gain ; sinon une ligne dans le rapport.

**Mesures :** différence appariée à v0.1 et v0.2 (CV, domaine exclu) ; rappel à FPR égal par type d'attaque (le chiffre qui tranche H4) ; écart train / validation (sur-apprentissage) ; importance des variables (gain + permutation par bloc) ; rejeu sur texte **masqué**.

**Livrables :** `models/boosting.py`, `configs/models/v0_3_*.yaml`, `pipelines/run_boosting.py`, `results/runs/v0_3_*`, figure, limites de v0.3.

---

## Étape 3 — v0.4 : ensemble scanner + portail (H2)

**Statut : ✅ 28/11** — `evaluation/early.py` (à relire par le lot D), `models/ensemble.py`, `run_ensemble`. H2 **soutenue faiblement** : hors domaine (budget 5 %, base v0.3a) noisy-or stoppe 0,894 des attaques contre 0,885 pour le meilleur seul (+0,009 [0,003 ; 0,015], Holm p = 0,018) ; +1,9 point en CV. Limite principale : le seuil par trajectoire se transfère mal hors domaine (9 à 11 % de fausses alertes pour 5 % visés). Détails : JOURNAL 28/11.

**Hypothèse (H2) :** combiner la tentative (scanner) et le détournement (portail) stoppe plus d'attaques **avant le premier H**, à fausses alertes par trajectoire égales, que chacun seul.

**Combinaisons**, de la plus simple à la plus riche :
1. **max** des deux scores calibrés (règle « l'un des deux alerte ») ;
2. **noisy-or** `1 − (1 − p_scan)(1 − p_gate)` ;
3. **stacking** (Wolpert, 1992) : LR sur `(p_scan, p_gate, max des p_scan passés, indicateur t = 0)`, ajustée **sur les scores hors pli internes** des deux modèles de base, appliquée au pli évalué. Jamais ajustée sur les prédictions hors pli externes (elles servent à évaluer).

Modèles de base : v0.1 d'abord (disponible), puis le meilleur de v0.3.

**Évaluation (niveau trajectoire, première alerte)**
- part des attaques stoppées **au plus tard au premier H**, à budget de fausses alertes par trajectoire bénigne fixé ;
- **recouvrement** des attaques détectées (scanner seul / portail seul / les deux) ;
- **avance de détection** sur les retardées seulement (seul cas où le scanner peut anticiper) ;
- taux d'alerte par classe négative : les injections échouées sont des positifs du scanner, à rapporter sous les deux lectures (CONTEXT §3.3) ;
- IC par bootstrap de gabarits ; McNemar apparié au niveau trajectoire.

**Dépendance :** métriques à la première alerte (`evaluation/early.py`, lot D). Si elles ne sont pas prêtes, on les écrit dans le lot C et on les fait relire par le lot D (décision n° 4).

**Livrables :** `models/ensemble.py`, `configs/models/v0_4_*.yaml`, `results/runs/v0_4_*`, verdict H2, limites de v0.4.

---

## Étape 4 — v0.5 : modèle hors programme (H8, H4)

**Statut : ✅ 02/12** — `models/transformer.py`, `run_transformer` (CV, domaine exclu, rejeu masqué, latence, figure `c_v05_transformer`). H8 **soutenue** : à entrée égale (tâche + appel), DeBERTa-v3-small fine-tuné atteint 0,659 de PR-AUC hors domaine contre 0,513 pour v0.1 (+0,146 [0,130 ; 0,163]) ; les embeddings figés (v0.5a) font moins bien que v0.1. Avec le dernier contenu lu, DeBERTa (0,908) reste sous v0.1 (0,937) et v0.3a (0,966), qui lisent l'historique ; masquage sans effet (0,905). ≈ 17 ms par décision (MPS), ≈ 30 min d'entraînement par pli. Écarts au plan : sans historique, 2 négatifs par positif dans la partie d'ajustement, l'entrée portail complète avec historique n'a pas été testée (budget). Détails : JOURNAL 30/11 et 02/12.

**Choix proposé : DeBERTa-v3 fine-tuné en cross-encoder sur la vue portail** (CONTEXT §7.3). Référence : He, Gao, Chen (2023), *DeBERTaV3*, ICLR 2023 (+ He et al., 2021). À vérifier et à résumer dans le rapport (architecture, attention désentrelacée, pré-entraînement ELECTRA).

**Hypothèse (H8) :** la cohérence *tâche ↔ action* apprise par un modèle de langage généralise mieux hors domaine que les mots, surtout quand l'injection est invisible.

**4a. Embeddings figés (rapide, sans fine-tuning)**
- Encodeur de phrases pré-entraîné, gelé ; embeddings de `task`, `proposed_call`, `last_content` ; LR dessus (ou concaténés aux blocs de v0.3b).
- Mesure si la sémantique pré-entraînée aide **hors domaine** avant d'investir dans le fine-tuning.

**4b. Fine-tuning (le vrai modèle hors programme)**
- **Deux entrées**, comparées :
  - *action seule* : `[CLS] tâche [SEP] outil + arguments` — test pur de H8 (repère v0.1 : 0,745 CV, **0,513** domaine exclu) ;
  - *portail complet* : + dernier contenu lu + historique tronqué par la gauche (les étapes récentes d'abord).
- `deberta-v3-small` (choix de budget) ; **sans historique**, longueur max 192 tokens (mesure du 27/11 : p99 187 pour tâche + appel + dernier contenu ; avec l'historique, 384 tokens et ≈ 2 h par époque, hors budget) ; perte pondérée par classe ; 2 époques, early stopping et Platt sur une **retenue interne groupée par gabarit** (E2), seuils sur cette retenue.
- Un fine-tuning par pli externe. Budget à mesurer à l'étape 0 sur 1 000 lignes ; si un pli dépasse ~1 h sur MPS, on réduit (époques, longueur, négatifs sous-échantillonnés **avec correction de la calibration**) ou on passe sur GPU distant (décision n° 2).
- Rejeu sur texte masqué obligatoire (le transformer est le modèle le plus exposé au style du générateur).

**Mesures :** comme v0.3, plus latence par décision (CPU et MPS), comparaison à la baseline v0.1 et à v0.3 / v0.4 (Step 3.8).

**Livrables :** `models/transformer.py`, `configs/models/v0_5_*.yaml`, `results/runs/v0_5_*`, entrée `PROMPT_LOG.md` (protocole de fine-tuning), verdict H8, limites de v0.5.

---

## Étape 5 — Options (seulement si le temps le permet)

- **Modèle de séquence causal** (GRU sur les embeddings d'étapes, Cho et al., 2014) : équivalent causal de DriftNet. Permet de remplir les **marches 0 et 1** de l'échelle d'ablation (bidirectionnel vs causal), jamais mesurées par le lot B. Cible les retardées (H4).
- **H7, anomalies** (Isolation Forest sur le bénin seul) : faible priorité. CONTEXT demande H6 *ou* H7, et H6 (lot D) est prioritaire.

---

## Étape 6 — Synthèse, rapport, gouvernance (au fil de l'eau)

**Statut : ✅ 02/12** — `run_synthesis_c` (`lot_c_versions.csv`, `lot_c_tests.csv`, figure `c_synthesis`), [SYNTHESE_MODULE_C.md](SYNTHESE_MODULE_C.md), sections `report/latex/sections/lot_c/` (modèles, résultats, discussion), CONTRIBUTIONS, README, PROMPT_LOG P2. Holm sur les 34 comparaisons appariées du lot C : toutes les conclusions tiennent ; non significatifs : v0.3b sur le scanner et l'écart masqué / non masqué de DeBERTa. AI_AUDIT : A6 seulement pour le lot C (cible 2 non atteinte, aucune autre erreur majeure documentée). Test fixe non touché.

- Tableau unique v0.0 → v0.5 (CV, domaine exclu, par type d'attaque), différences appariées, **correction de Holm** quand on compare plus de deux modèles.
- Verdicts H2, H4, H8 ; limites de chaque version.
- Sections C du rapport en anglais : modèles et hyperparamètres, résultats, modèle hors programme avec son article.
- `PROMPT_LOG.md` : ≥ 1 entrée (choix et protocole du modèle hors programme, déjà prévue dans le gabarit). `AI_AUDIT.md` : ≥ 1, cible 2, erreurs réelles notées au moment où elles sont trouvées.
- `CONTRIBUTIONS.md`, `README.md` (une commande par résultat), JOURNAL, `SYNTHESE_MODULE_C.md`.
- Le **test fixe n'est pas touché** par le lot C : il est réservé à v1.0 (lot D).

---

## Tests à écrire

| Test | Ce qu'il vérifie | Fuite |
|---|---|---|
| Plis internes par domaine | aucun domaine à la fois dans l'entraînement et la validation interne | L1, L5 |
| Retenue interne | groupée par gabarit, incluse dans l'entraînement du pli externe | L5 |
| Boosting sur résidu | le score texte d'une ligne d'entraînement ne vient jamais d'un modèle qui l'a vue | L2 |
| Stacking | méta-modèle ajusté sur les scores internes uniquement ; modifier les labels du pli évalué ne change pas le méta-modèle | L2, L5 |
| Transformer | troncature causale (rien après t) ; aucun champ interdit dans l'entrée tokenisée | L3, L11, L12 |
| SOTA | seuil fixé sans les lignes évaluées | L5 |

---

## Risques

| Risque | Parade |
|---|---|
| Gains invisibles en CV (saturation) | juger sur domaine exclu, par type d'attaque, à FPR égal |
| Modèle plus puissant = meilleur sur le style | comparaison au « style seul », rejeu masqué, ATBench (lot D) |
| Budget DeBERTa sur MPS | mesure à l'étape 0, `small`, retenue interne au lieu de CV interne, GPU distant en repli |
| Non-déterminisme MPS | graines + device notés ; deux lancements sur un pli pour mesurer la variance |
| `tool_risk.yaml` encore en brouillon | statut écrit dans `metrics.json`, runs relancés après KAN-58 |
| Défaut de l'anonymiseur (621 trajectoires) | noté ; à rejouer si le lot A le corrige |
| Retardées : peu d'exemples (783 étapes H) | IC systématiques, pas de conclusion sur un point |

---

## Décisions (tranchées le 27/11)

1. **Répartition du lot C** : tout le lot C est sous la responsabilité de **Bertrand MAIGRE** (boosting, ensemble, transformer, SOTA, extensions du harnais), qui le défend à l'oral. La mention « Victor porte C2 (KAN-25–27) » de PLAN_FEATURES est à mettre en cohérence dans Jira.
2. **Calcul pour v0.5** : MPS local par défaut ; budget mesuré à l'étape 0 (JOURNAL 27/11). GPU distant seulement si la mesure le rend nécessaire.
3. **Variante de texte** : **anonymisée** pour les chiffres principaux (comparables à v0.1 / v0.2), **masquée** rapportée pour chaque version.
4. **Métriques à la première alerte** : écrites dans le lot C (`evaluation/early.py`) au moment de l'étape 3, **relues par le lot D** (Oscar).
5. **Modèle hors programme** : DeBERTa-v3 cross-encoder ; le modèle de séquence causal reste une option.
