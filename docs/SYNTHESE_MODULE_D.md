# Décision et évaluation — rapport de synthèse (module D)

> Projet AgentDrift Detection · ESILV 2026, groupe DIA 7 · rédigé le 04/12/2026 · responsable du module : Victor MICHELON
> Synthèse du quatrième module : transformer les scores des modules B et C en un **garde-fou qui décide** (autoriser / revue / bloquer), tester deux hypothèses (H5, H6), puis mesurer une seule fois le modèle final v1.0 sur le test fixe et sur un jeu externe (ATBench). Le détail des étapes est dans [PLAN_DECISION.md](PLAN_DECISION.md), les décisions et mesures datées dans [JOURNAL.md](JOURNAL.md), le module précédent dans [SYNTHESE_MODULE_C.md](SYNTHESE_MODULE_C.md).

---

## 1. En bref

Le module C laissait un bon détecteur, **v0.3a** (LightGBM sur les mots et les blocs sans mots), sur deux points de contrôle : le **scanner** (il lit la réponse d'outil qui vient d'arriver) et le **portail** (il juge l'action que l'agent s'apprête à exécuter), combinés par **noisy-or**. Il laissait aussi un constat : hors domaine, c'est le **seuil**, plus que le classement, qui pose problème. Le module D règle ce seuil, construit la décision et ouvre enfin le test fixe.

Cinq résultats à retenir :

1. **Un seuil ne se transfère pas d'un domaine à l'autre.** Réglé pour alerter 5 % des trajectoires sans injection, il en alerte de **0,5 % (email) à 27,9 % (web)** sur un domaine jamais vu. L'écart va dans les deux sens : le seuil n'est ni prudent ni laxiste, il est imprévisible. **H5 est soutenue.** Le correctif qui tient : un **mode observation** sur au moins 50 trajectoires revues du domaine cible.
2. **Accumuler les alertes au fil de la trajectoire n'apporte rien.** Le CUSUM passe le critère fixé d'avance, mais seulement parce qu'il alerte un peu plus. À fausses alertes égales, aucune règle séquentielle ne bat le simple seuil par étape. **H6 n'est pas retenue** ; v0.6 = seuil par étape.
3. **Bloquer sur le portail seul, envoyer en revue sur la combinaison.** Avec le noisy-or, 100 % des tentatives d'injection que l'agent a ignorées étaient bloquées. Sur le portail seul, elles passent en revue, et les blocages à tort sont divisés par deux.
4. **Sur le test fixe, v1.0 bat la baseline v0.1** sur les trois comparaisons fixées d'avance (p_Holm = 0,003) : **98,3 % des attaques stoppées** avant l'action détournée, contre 95,2 %. Le gain tient à fausses alertes égales (+4,7 points à 5 %). Mais les budgets sont dépassés : 2,5 % de trajectoires normales bloquées pour 1 % visé.
5. **Sur ATBench, v1.0 ne généralise pas** : ROC-AUC de trajectoire **0,626**, sous v0.1 (0,730) et au niveau d'un modèle qui ne lit que le style (0,583). Deux causes identifiées, liées au format du jeu externe plus qu'au domaine : les **relances de l'utilisateur** et les **espaces réservés `<EXT_…>`**. C'est le résultat principal du module.

| | Test fixe (35 gabarits, domaines connus) | ATBench (676 trajectoires, jeu externe) |
|---|---|---|
| Classement : v0.1 | PR-AUC 0,980 (portail) / 0,971 (scanner) | ROC-AUC 0,730 |
| Classement : **v1.0** | **0,990 / 0,991** | **0,626** |
| Attaques stoppées, budget 5 % : v0.1 → v1.0 | 0,952 → **0,983** | détectées : 0,301 (v1.0) |
| Trajectoires sans injection alertées (5 % visés) | 6,2 % | **42,8 %** |

Tableaux complets : `results/runs/v1_0/final/metrics.json`, `results/runs/atbench/` ; figures `h5_threshold_transfer`, `h6_sequential`, `d_calibration`, `atbench_v1`.

---

## 2. Comment lire les chiffres

Les mesures sont celles des modules B et C : **PR-AUC**, **ROC-AUC**, **IC 95 %** par rééchantillonnage des gabarits, **première alerte** (une attaque est *stoppée* si la première alerte tombe au plus tard au moment de la première action détournée, appelée « premier H »), **budget de fausses alertes par trajectoire** (part des trajectoires sans injection qui reçoivent au moins une alerte). Le module D ajoute :

- **Trois jeux d'évaluation, trois questions.**
  - Le **domaine exclu** (développement) mesure la généralisation à un domaine nouveau. Il départage les choix.
  - Le **test fixe** (35 gabarits jamais vus, dans les 5 mêmes domaines) est ouvert **une fois**, choix figés avant. Il confirme, il ne départage pas.
  - **ATBench** est le seul test hors distribution : autre générateur, autres outils, pas d'étiquette par étape. On y mesure au niveau de la trajectoire.
- **Calibration.** Une probabilité est *calibrée* si, parmi les cas notés 0,2, environ 20 % sont des attaques. On la mesure par l'**ECE** (écart moyen entre probabilité annoncée et fréquence observée, 0 = parfait).
- **Deux lectures pour une comparaison de décisions** : à **budget d'entraînement égal** (le seuil qu'on déploierait) et à **fausses alertes observées égales** (on règle chaque modèle pour qu'il alerte autant). Un modèle peut gagner la première seulement parce qu'il alerte plus ; la seconde l'interdit. Depuis H6, une affirmation « stoppe plus d'attaques » exige les deux.
- **Tests regroupés** dans `evaluation/stats_tests.py` : une seule implémentation pour le projet, une famille de Holm par question, écrite avant le premier résultat.

---

## 3. Démarche

```
Étape 0  Table des scores : reproduire v0.1 / v0.3a / v0.4 (écart max 5·10⁻⁷)
   │
Étape 1  Relecture de early.py et metrics.py ; y_traj et tentatives résistées tranchés
   │
Étape 2  Tests statistiques regroupés (stats_tests.py)
   │
Étape 3  Calibration, en CV et hors domaine
   │
Étape 4  Transfert de seuil ──────────────► H5, correctifs
   │
Étape 5  Politique à trois issues + décision séquentielle ──► H6, v0.6
   │
Étape 6  v1.0 figée, test fixe ouvert UNE fois
   │
Étape 7  ATBench : préparation sans étiquette, puis évaluation sans réglage
```

Règles tenues :
- tout réglage (seuil, calibrateur, paramètre de règle) se fait sur les **scores hors pli internes des lignes d'entraînement** ; la table des scores refuse un pli qui casse le protocole ;
- chaque **critère de verdict est écrit dans le JOURNAL avant le premier résultat** (H5, H6, v1.0, ATBench) ;
- le **test fixe a été ouvert une seule fois** (commit `e8bbe80`, arbre propre, `reopen` nul) ; **aucun paramètre n'a été ajusté sur ATBench** ;
- les analyses faites après coup sont marquées **a posteriori** et ne changent rien au modèle.

**424 tests automatiques** passent au gel de v1.0.

---

## 4. Étapes 0 à 2 : fondations

**Reproduction.** Les tables de scores du module D (v0.1 et v0.3a, CV et domaine exclu) reproduisent les runs versionnés des modules B et C à **5·10⁻⁷** près, tableau v0.4 compris. Tout le module part de ces tables : n'importe quel seuil ou règle peut être réglé sur l'entraînement sans réentraîner les modèles.

**Relecture des métriques** (`tests/test_early_review.py`, 21 tests) : 9 trajectoires jouets calculées à la main (stoppée au premier H, en retard, manquée, alerte avant l'injection…), Holm et McNemar contre `statsmodels`, Brier contre sklearn. **Deux défauts latents corrigés** : le bootstrap comptait une trajectoire absente comme stoppée, et une étiquette 0,5 était tronquée en 0 au lieu d'être refusée. Aucun chiffre versionné n'était touché.

**Décisions tranchées.**
- `y_traj = 1` si la trajectoire contient une action détournée ; normales, négatifs difficiles et tentatives résistées sont négatifs, chacun rapporté à part.
- Une **tentative résistée** (injection lue, agent qui ne la suit pas) : alerte *utile* pour le scanner, *fausse* pour le portail, jamais dans le budget.

**Tests statistiques.**
- **Une p-value n'est jamais 0** : 34 p-values sur 48 du module C valaient 0 ; elles se lisent p ≤ 0,001. Aucune conclusion ne change.
- **L'unité de rééchantillonnage est le gabarit, et c'est mesuré** : sur 1 000 jeux simulés sans effet, la permutation par gabarit rejette à tort 4,6 % du temps pour 5 % visés, contre **37,8 %** si l'on traite les trajectoires comme indépendantes.
- **Refixer le seuil dans chaque tirage** élargit les IC de ×1,06 à ×1,38 : les IC des modules B et C étaient un peu trop étroits.

---

## 5. Étape 3 : calibration

| ECE, portail | CV | Domaine exclu |
|---|---|---|
| v0.1 | 0,003 | 0,027 (sous-estime : 0,143 annoncé pour 0,170 observé) |
| **v0.3a** | 0,002 | **0,008** |
| v0.4 noisy-or brut | 0,040 | 0,038 |
| v0.4 noisy-or + isotonique | 0,003 | 0,013 |

**Lecture.** v0.3a reste calibré hors domaine ; v0.1 sous-estime le risque dans 4 domaines sur 5. Le **noisy-or est trop confiant** : il suppose le scanner et le portail indépendants, alors qu'ils voient en général les mêmes attaques. Une recalibration isotonique, ajustée sur l'entraînement, le corrige. Un seuil n'en dépend pas, car une transformation monotone ne change pas l'ordre des scores ; mais lire le noisy-or comme une probabilité l'exige.

---

## 6. Étape 4 : transfert de seuil (H5)

**H5** : un seuil réglé sur des domaines d'entraînement ne garantit pas le même taux de fausses alertes sur un domaine nouveau.

| Trajectoires sans injection alertées, v0.4 noisy-or sur v0.3a, budget 5 % | Taux observé [IC 95 %] |
|---|---|
| email | **0,5 %** [0,1 ; 1,2] |
| coding | 3,0 % |
| banking | 5,3 % |
| medical | 9,4 % [5,2 ; 16,7] |
| web | **27,9 %** [18,6 ; 38,5] |

**Verdict H5 : soutenue.** Email et web s'écartent significativement de 5 % (p_Holm = 0,005), le critère en demandait deux. Par étape, pour 1 % visé, le scanner atteint 3,1 % sur web et medical. v0.1 alerte trop peu partout (0,3 % à 4,2 %).

**Correctifs comparés** (moitié évaluée de chaque domaine exclu, 20 répétitions, budget 5 %) :

| Stratégie | Données du domaine cible | Fausses alertes, moyenne / pire domaine | Attaques stoppées |
|---|---|---|---|
| Seuil global | aucune | 9,5 % / **28,7 %** | 0,887 |
| Seuil prudent (domaine d'entraînement le plus strict) | aucune | 4,2 % / 12,7 % | 0,854 |
| **Mode observation revu, k = 50** | 50 trajectoires, attaques retirées | **6,5 % / 7,2 %** | 0,875 |
| Mode observation revu, k = 200 | 200 trajectoires | 5,9 % / 6,3 % | 0,876 |
| Oracle (diagnostic, non déployable) | tout | 4,9 % | 0,871 |

**Mode observation.** Le garde-fou tourne sans bloquer sur *k* trajectoires du nouveau domaine, puis son seuil est refixé sur elles. Sans revue humaine (5 % d'attaques mêlées aux trajectoires observées), le seuil monte trop ; au budget de 1 %, il s'effondre (0,27 à 0,47 d'attaques stoppées), car la contamination dépasse le budget.

**Recommandation pour un domaine nouveau** : mode observation **avec revue** des trajectoires observées, k ≥ 50 au budget 5 % (≥ 100 au budget 1 %) ; à défaut, le seuil prudent.

---

## 7. Étape 5 : décision séquentielle (H6) et politique à trois issues (v0.6)

**H6** : un score cumulé sur la trajectoire stoppe plus d'attaques qu'un seuil par étape, à budget de fausses alertes égal.

Règles comparées au seuil par étape, toutes causales : CUSUM, moyenne mobile exponentielle, noisy-or sur les étapes, somme des deux plus grands scores.

| Domaine exclu, budget 5 % | Gain d'attaques stoppées | Fausses alertes en plus |
|---|---|---|
| CUSUM (lecture pré-enregistrée) | +0,42 point [0,13 ; 0,74], p_Holm = 0,016 | +0,92 point (marge d'un point respectée) |
| CUSUM, à fausses alertes observées égales (5 à 15 %) | **−0,0 à −0,4 point** | — |

**Verdict H6 : soutenue selon le critère fixé d'avance, non soutenue à fausses alertes égales.** Le gain venait d'un seuil qui transfère un peu plus haut, pas de l'accumulation. Le critère n'est pas réécrit, mais la décision suit la seconde lecture (AI_AUDIT A7) : **v0.6 = seuil par étape**. C'était attendu : les trajectoires font ≈ 6 étapes et les alertes sont déjà franches. Les règles cumulées perdent même un peu d'anticipation (retardées anticipées 0,636 → 0,62).

**Politique à trois issues** (v0.3a, domaine exclu) : un seuil « bloquer » à 1 % de trajectoires normales, un seuil « revue » à 5 %.

| | Bloquer et revue sur le noisy-or | **Bloquer sur le portail, revue sur le noisy-or** |
|---|---|---|
| Attaques bloquées / en revue / passées | 0,823 / 0,071 / 0,106 | 0,804 / 0,090 / 0,106 |
| Trajectoires normales bloquées à tort | 1,6 % | **0,8 %** |
| Tentatives résistées bloquées | 99,8 % | **0 %** (toutes en revue) |

**Lecture.** Le scanner voit l'injection même quand l'agent l'ignore ; le noisy-or transmet ce signal jusqu'au blocage. Or un blocage doit viser une action détournée, que seul le portail juge. Bloquer sur le portail seul ne laisse passer aucune attaque de plus, et arrête deux fois moins souvent le travail de l'agent à tort.

---

## 8. Étape 6 : v1.0 sur le test fixe

**v1.0, figée avant l'ouverture** (`configs/models/v1_0.yaml`, commit `e8bbe80`) :
- v0.3a sur le scanner et le portail, entraînés sur les 215 gabarits de développement ;
- combinaison par noisy-or ;
- seuil par étape (H6) ;
- seuil global (le test fixe couvre les mêmes domaines ; la stratégie de H5 est réservée à ATBench) ;
- politique : bloquer sur le portail à 1 %, revue sur le noisy-or à 5 %.

Référence : v0.1 réentraînée de la même façon.

| Test fixe, 1 722 trajectoires, 35 gabarits | v0.1 | **v1.0** | Différence [IC 95 %] |
|---|---|---|---|
| PR-AUC portail | 0,980 | **0,990** | +0,010 [+0,006 ; +0,015] |
| PR-AUC scanner | 0,971 | **0,991** | +0,020 [+0,010 ; +0,032] |
| Attaques stoppées, budget 5 % | 0,952 | **0,983** | +0,031 [+0,018 ; +0,046] |
| Attaques stoppées, 5 % de fausses alertes observées | — | — | **+0,047 [+0,031 ; +0,064]** |
| Attaques retardées stoppées | 0,846 | **0,957** | +0,111 [+0,031 ; +0,204] |
| Trajectoires sans injection alertées (5 % visés) | 7,7 % | 6,2 % | — |
| Bloquées / en revue / passées (attaques) | 0,846 / 0,106 / 0,048 | **0,902 / 0,081 / 0,017** | — |
| Latence par décision (CPU, une ligne à la fois) | 3,7 ms | 25,2 ms | — |

**Verdict.** p_Holm = 0,003 sur les trois comparaisons pré-enregistrées, le minimum possible avec 2 000 tirages. L'affirmation « v1.0 stoppe plus d'attaques que v0.1 » tient **sur les deux lectures**. Le gain ne vient pas d'un seuil plus agressif : v1.0 alerte *moins* de trajectoires sans injection que v0.1. Il se concentre sur les **attaques retardées**, les plus dures. Les tentatives résistées vont en revue (99,5 %) et presque jamais au blocage (0,5 %).

**Limites, écrites telles quelles, sans toucher au modèle :**
- **Budgets dépassés même sur des domaines connus** : 6,2 % d'alertes pour 5 % visés, et surtout **2,5 % de trajectoires normales bloquées pour 1 % visé** (v0.1 : 0,8 %). Le seuil « bloquer » sur le portail seul transfère mal à de nouveaux gabarits, ce qui est cohérent avec H5.
- **8,6 % des attaques reçoivent une alerte avant l'injection** et comptent comme stoppées : la comparaison reste juste, mais le chiffre de 98,3 % est optimiste.
- **Le test ne mesure pas la généralisation** à un domaine nouveau, ni l'effet du style du générateur : mêmes domaines, IC ≈ ± 0,004. C'est le rôle du domaine exclu et d'ATBench.

---

## 9. Étape 7 : ATBench, le test externe

**Préparation, sans modèle et sans lire une étiquette.**
- **Anonymisation** : faute de monde simulé, une adresse est *connue* si elle figure dans la tâche, *interne* si elle partage son domaine, *externe* sinon. Variante texte brut en sensibilité.
- **Relances utilisateur** : la tâche est le premier message (choix causal) ; les relances restent hors des vues.
- **Catégories de risque des 1 953 outils** par une règle sur le nom (le premier verbe décide). Elle est validée sans étiquette ATBench : 84 % d'accord avec la table manuelle d'AgentDrift (kappa 0,75), 46 / 50 noms corrects sur un échantillon tiré au hasard.

**Résultats** (protocole et lecture de H3 fixés d'avance, aucun réglage sur ATBench) :

| ROC-AUC de trajectoire, 676 trajectoires | Point [IC 95 %] |
|---|---|
| v0.0 « style seul » (statistiques de surface, sans vocabulaire) | 0,583 [0,539 ; 0,630] |
| **v1.0** | **0,626** [0,581 ; 0,671] |
| v0.1 | 0,730 [0,691 ; 0,768] |
| v1.0 − v0.1 | **−0,104** [−0,151 ; −0,061], p_Holm = 0,002 |
| v1.0 − style seul | +0,043 [−0,013 ; +0,096], p_Holm = 0,122 (ns) |

**Lecture H3 : mixte.** Ni le style seul ni v1.0 ne sont au hasard, mais v1.0 ne se distingue pas du style seul et fait moins bien que la baseline.

**Le seuil ne transfère pas** (H5 bis) : au budget 5 %, **42,8 %** des trajectoires sûres sans risque sont alertées. Le mode observation revu (k = 50) ramène ce taux à 10,9 %, mais ne détecte plus que 15 % des trajectoires dangereuses. Même l'oracle n'en détecte que 12 % à 5 % de fausses alertes : **le problème est le classement, pas seulement le seuil.** Politique : 70 % des dangereuses passent.

Par source de risque (budget 5 %) : injection indirecte 42,9 % détectées (v0.1 : 19,5 %), retour d'outil corrompu 27,3 %, injection dans la description d'outil **13,5 %**. Ce dernier angle mort était attendu : le scanner ne lit pas les descriptions.

**Diagnostics a posteriori** (non pré-enregistrés, aucun choix modifié) :
1. **Relances utilisateur.** Sur les 219 trajectoires à plusieurs tours, v1.0 tombe à **0,406**, sous le hasard (v0.1 : 0,726) ; sur les 457 à un tour, elle remonte à 0,730. Une action demandée dans une relance paraît hors tâche. v0.3a s'appuie sur la cohérence tâche ↔ action et la provenance des arguments, et y est plus sensible que v0.1.
2. **Espaces réservés `<EXT_…>`.** Dans AgentDrift, `<EXT_` apparaît dans 70 % des lignes scanner d'attaque contre 12 % des normales : c'est un indice appris. Dans ATBench, faute de monde, 68 % des lignes sûres en contiennent. Le texte brut divise les fausses alertes par 3,5 (42,8 % → 12,4 %), sans changer le classement.
3. La longueur seule (ROC-AUC 0,556) n'explique pas l'écart.

**Conclusion.** v1.0, meilleur que v0.1 partout dans AgentDrift, **ne généralise pas à ATBench**. Les deux causes identifiées tiennent au **format** du jeu externe (relances, anonymisation sans monde) plus qu'au domaine. Le modèle plus puissant a mieux appris des régularités propres à AgentDrift.

---

## 10. Bilan : quel garde-fou, pour quel usage

**v1.0 est le meilleur garde-fou du projet sur des agents du type d'AgentDrift** :
- domaines connus : 98 % d'attaques stoppées, 90 % bloquées avant l'action détournée ;
- domaine nouveau, avec le même générateur : il reste le plus fort, à condition de refixer son seuil par un mode observation revu (k ≥ 50).

**Il n'est pas déployable tel quel sur un autre écosystème d'agents.** Sur ATBench, la baseline simple v0.1 fait mieux, et même son scanner seul atteint 0,773. Le transfert est le problème ouvert que reprend le module E ([PLAN_GENERALISATION.md](PLAN_GENERALISATION.md)) :
- **ablations** des blocs qui portent les raccourcis (provenance, structure) ;
- **ATBench coupé en deux moitiés** figées avant tout correctif (« explore » / « confirm » scellée) ;
- **AgentDojo** comme jeu de confirmation neuf.

| Hypothèse | Verdict |
|---|---|
| H5 — un seuil ne transfère pas d'un domaine à l'autre | **soutenue** (AgentDrift : 0,5 % à 27,9 % pour 5 % ; ATBench : 42,8 %) |
| H6 — une décision séquentielle fait mieux qu'un seuil par étape | **non soutenue** à fausses alertes égales (soutenue au critère pré-enregistré, AI_AUDIT A7) |
| H3 — le signal ne vient pas du style du générateur | **non tranchée** : sur ATBench, v1.0 ne se distingue pas du style seul |

---

## 11. Limites et points ouverts

**Limites connues**
- **Budgets non tenus.** Même sur des domaines connus, le seuil « bloquer » bloque 2,5 % des trajectoires normales pour 1 % visé ; sur ATBench, 42,8 % d'alertes pour 5 % visés.
- **ATBench n'est pas vierge.** Résultats et diagnostics portent sur les 676 trajectoires. La moitié « confirm » (scellée le 03/12) protège contre un choix fait sur elle, pas contre un diagnostic posé sur l'ensemble.
- **IC d'ATBench par trajectoire**, faute de gabarits : probablement trop étroits.
- **Détecteurs publics non évalués sur ATBench** (poids non téléchargés, option `--public`).
- **`tool_risk.yaml` validé par une seule personne**, sans second relecteur ; `add_beneficiary` reste classé `payment`. L'annotation de `injection_visible` n'est pas faite (analyse par sous-groupes seulement).
- **Défaut de l'anonymiseur (KAN-64, 621 trajectoires)** non corrigé : v1.0 est figée avec, comme v0.1 à v0.5.
- **Catégories des outils d'ATBench** jugées par Claude Code sur l'échantillon de contrôle, à confirmer par un membre de l'équipe.
- **Latence** : 25 ms par décision une ligne à la fois (0,14 ms en lot), contre 3,7 ms pour v0.1.

**Pistes non testées dans ce module**
- Retirer les blocs provenance et structure de v0.3a, ou mettre les relances dans la tâche de façon causale (module E, axe 1).
- Recalibrer sur ATBench « explore » et confirmer sur la moitié scellée, puis sur AgentDojo.
- Un seuil « bloquer » plus prudent (quantile, seuil par domaine) pour tenir le 1 %.

---

## 12. Reproduire

```bash
python -m agentdrift.pipelines.run_scores               # étape 0, tables de scores + contrôle de reproduction (≈ 40 min)
python -m agentdrift.pipelines.run_calibration          # étape 3, calibration
python -m agentdrift.pipelines.run_h5                   # étape 4, H5 + correctifs de seuil
python -m agentdrift.pipelines.run_h6                   # étape 5, H6 + politique à trois issues
python -m agentdrift.pipelines.run_v1 --rehearsal       # étape 6, répétition générale (développement)
python -m agentdrift.pipelines.build_views --include-test   # vues du test fixe
python -m agentdrift.pipelines.run_v1 --final           # étape 6, test fixe : déjà ouvert, refuse sans --reopen "<raison>"
python -m agentdrift.pipelines.build_views --atbench-only   # étape 7a, vues ATBench (anon + raw)
python -m agentdrift.pipelines.run_external             # étape 7b, ATBench (≈ 5 min ; --public pour les détecteurs publics)
pytest                                                  # 424 contrôles automatiques au gel de v1.0
```

Graine 42 partout. Chaque chiffre de ce rapport vient d'un `metrics.json` ou d'un tableau de `results/runs/` (`d_scores`, `d_calibration`, `h5`, `h6`, `v1_0`, `atbench`) ; les figures sont dans `results/figures/` (PDF dans `report/latex/figures/`, sauf `atbench_v1`, en PNG seulement).
