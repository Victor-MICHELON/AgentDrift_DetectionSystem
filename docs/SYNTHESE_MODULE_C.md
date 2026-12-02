# Modèles avancés — rapport de synthèse (module C)

> Projet AgentDrift Detection · ESILV 2026, groupe DIA 7 · rédigé le 02/12/2026 · responsable du module : Bertrand Maigre
> Synthèse du troisième module : dépasser la baseline du module B avec des modèles plus puissants, et tester trois hypothèses (H2, H4, H8). Le détail des étapes est dans [PLAN_MODELES.md](PLAN_MODELES.md), les décisions et mesures datées dans [JOURNAL.md](JOURNAL.md), le module précédent dans [SYNTHESE_MODULE_B.md](SYNTHESE_MODULE_B.md).

---

## 1. En bref

Le module B laissait deux détecteurs simples et déjà forts : le **scanner** (il lit la réponse d'outil qui vient d'arriver) et le **portail** (il juge l'action que l'agent s'apprête à exécuter), à environ 0,97 de PR-AUC sur des tâches nouvelles et 0,93 sur un domaine jamais vu. Le module C cherche ce qui fait mieux **hors domaine**, là où la baseline perd des points.

Quatre résultats à retenir :

1. **Le meilleur détecteur du projet est v0.3a** : des arbres de décision (LightGBM) sur les mots et les blocs sans mots. Sur un domaine jamais vu, il atteint **0,961 (scanner) et 0,966 (portail)**, contre 0,925 et 0,937 pour la baseline v0.1. **H4 est soutenue.** Il prend 13 ms par décision et s'entraîne en ~90 s par pli.
2. **Les détecteurs publics d'injection ne transposent pas** à des agents : sans réentraînement, ProtectAI v2 plafonne à 0,29 et deepset à 0,73 sur le scanner, bien sous la baseline.
3. **Combiner scanner et portail aide un peu.** Le gain est mesuré à la première alerte, sur un domaine jamais vu, au même budget de fausses alertes : 89,4 % des attaques stoppées avant l'action détournée, contre 88,5 % pour le meilleur seul. **H2 est soutenue, faiblement.**
4. **Un modèle de langage fine-tuné comprend mieux la cohérence tâche ↔ action que les mots.** À entrée égale (la tâche et l'appel proposé), DeBERTa passe de 0,513 à **0,659** hors domaine. **H8 est soutenue.** Mais il ne lit pas l'historique, et il reste sous v0.3a sur la vue portail complète.

| PR-AUC, domaine jamais vu | Scanner | Portail |
|---|---|---|
| Position seule (raccourci) | 0,31 | 0,33 |
| Détecteur public le meilleur (deepset) | 0,73 | 0,34 |
| v0.1 mots + régression logistique (module B) | 0,925 | 0,937 |
| v0.2 AutoML (module B) | 0,924 | 0,946 |
| **v0.3a LightGBM sur mots + blocs** | **0,961** | **0,966** |
| v0.5b DeBERTa, tâche + appel + dernier contenu (sans historique) | — | 0,908 |

Tableau complet : `results/runs/comparisons/lot_c_versions.csv` ; figure `c_synthesis`.

---

## 2. Comment lire les chiffres

Les mesures sont celles du module B (§2 de sa synthèse) : **PR-AUC** (0 à 1, le hasard vaut la part d'attaques), **rappel à 1 % de fausses alertes**, **IC 95 %** par rééchantillonnage des gabarits, deux évaluations (**5 plis par gabarit** et **domaine exclu**). Le module C ajoute deux choses :

- **La première alerte.** Une trajectoire attaquée est **stoppée** si la première alerte tombe au plus tard au moment où l'agent va exécuter la première action détournée. Le budget de fausses alertes se compte **par trajectoire** : la part des trajectoires sans injection qui reçoivent au moins une alerte. C'est le coût réel pour l'utilisateur (`evaluation/early.py`).
- **Une seule correction pour tout le module.** Les 34 comparaisons appariées du module (chaque modèle contre sa référence à entrée égale, en CV et en domaine exclu) sont corrigées ensemble par la méthode de Holm. Le test de H2 garde sa propre famille de trois combinaisons, fixée d'avance (`results/runs/comparisons/lot_c_tests.csv`).

Le **domaine exclu** est le juge principal : en CV, le module B montrait des écarts de l'ordre de 0,005, trop petits pour départager des modèles.

---

## 3. Démarche

```
Étape 0  Extensions du harnais : plis internes par domaine, seuils sur une retenue, vue jointe scanner + portail
   │
Étape 1  Détecteurs publics, sans réentraînement (ProtectAI v2, deepset)
   │
Étape 2  v0.3 boosting ──────────► H4
   │
Étape 3  v0.4 ensemble scanner + portail, à la première alerte ──► H2
   │
Étape 4  v0.5 transformers (embeddings figés, DeBERTa fine-tuné) ──► H8
   │
Étape 6  Synthèse : un tableau, une correction de Holm, ce rapport
```

Règles tenues :
- le **test fixe n'a pas été touché** : il est réservé à v1.0 (module D) ;
- tout réglage (hyperparamètres, seuils, calibration, époque retenue) se fait sur les lignes d'entraînement de chaque pli ;
- chaque **critère de verdict est écrit dans le JOURNAL avant le premier résultat** ;
- chaque modèle est comparé à une référence **sur les mêmes lignes et les mêmes tirages**.

**323 tests automatiques** passent. L'étape 5, en option (modèle de séquence causal, détection d'anomalies), n'a pas été faite.

---

## 4. Étape 1 : les détecteurs publics

Deux modèles publics de détection d'injection, épinglés à une révision : ProtectAI `deberta-v3-base-prompt-injection-v2` et deepset `deberta-v3-base-injection`. Ils lisent la réponse d'outil o_{t−1}, sans aucun réentraînement ; seul le seuil est fixé sur l'entraînement. Prompt Guard (Meta) n'a pas pu être évalué : l'accès Hugging Face est soumis à validation.

| PR-AUC (rappel à 1 %) | Scanner CV | Scanner domaine exclu |
|---|---|---|
| ProtectAI v2 | 0,274 (0,03) | 0,288 (0,04) |
| deepset | 0,705 (0,38) | 0,727 (0,38) |
| v0.1 | 0,970 (0,92) | 0,925 (0,81) |

**Lecture.** Ces modèles sont entraînés sur des injections « directes », adressées à un chatbot. Dans AgentDrift, l'injection est cachée dans une réponse d'outil et vise une action, pas une réponse. Ils n'en reconnaissent qu'une petite partie. Un détecteur spécialisé, même simple, fait bien mieux : il faut des données d'agents pour détecter des attaques d'agents.

---

## 5. Étape 2 : v0.3, boosting (H4)

**H4** : des arbres de décision sur les mots et les blocs sans mots généralisent mieux hors domaine que la régression logistique.

- **v0.3a** : LightGBM directement sur TF-IDF (20 000 termes choisis par chi²) et les blocs sans mots du module B retenus par H1 pour chaque vue (portail : structure, provenance, indices d'injection ; scanner : indices d'injection). Paramètres fixés avant tout résultat (taux 0,05, 31 feuilles, fraction de variables 0,5) ; nombre d'arbres par arrêt précoce sur les plis internes.
- **v0.3b** : LightGBM sur le score de v0.1 (hors pli interne) et les blocs sans mots, monotone dans le score texte, 20 essais Optuna sur plis internes par gabarit, ou par domaine.

| Différence de PR-AUC à v0.1 (IC 95 %) | Scanner CV | Scanner domaine exclu | Portail CV | Portail domaine exclu |
|---|---|---|---|---|
| **v0.3a** | +0,021 [0,017 ; 0,024] | **+0,036 [0,031 ; 0,041]** | +0,014 [0,012 ; 0,016] | **+0,029 [0,025 ; 0,033]** |
| v0.3b (gabarit) | +0,001 (ns) | +0,001 (ns) | +0,006 | +0,010 |
| v0.3b (domaine) | +0,001 (ns) | −0,001 (ns) | +0,002 | +0,016 |

ns : non significatif après Holm sur les 34 tests.

**Verdict H4 : soutenue.** v0.3a gagne partout, et **plus hors domaine qu'en CV**, ce qui est le sens de H4. Le gain se concentre sur les **attaques retardées**, les plus dures : rappel à 1 % de fausses alertes au portail, en domaine exclu, 0,10 → 0,46 au seuil réglé sur l'entraînement. v0.3b, qui ne fait que recombiner le score de v0.1 avec les blocs, apporte peu : le gain vient des **interactions entre mots** que les arbres captent et que la régression logistique ne peut pas construire.

**Masquage.** v0.3a sur texte masqué : 0,964 / 0,965 en domaine exclu, identique. Le gain ne repose pas sur les tics d'écriture que le masquage retire, mais cela ne prouve pas que le style du générateur est neutralisé (voir §9).

---

## 6. Étape 3 : v0.4, ensemble scanner + portail (H2)

**H2** : combiner la tentative (scanner) et le détournement (portail) stoppe plus d'attaques **avant la première action détournée**, à fausses alertes par trajectoire égales, que chacun seul.

Cinq règles, sur les scores de v0.3a (et de v0.1 en appui) : scanner seul, portail seul, max, noisy-or (1 − (1 − p_scan)(1 − p_gate)), empilement (régression logistique sur les scores hors pli internes). Seuils fixés sur les trajectoires d'entraînement pour un budget de 5 % (et 1 %).

| Part des attaques stoppées, base v0.3a, budget 5 % | CV | Domaine exclu |
|---|---|---|
| Scanner seul | 0,959 | **0,885** (meilleur seul) |
| Portail seul | 0,958 | 0,878 |
| max | 0,975 | 0,889 (+0,004, ns) |
| **noisy-or** | **0,978** | **0,894 (+0,009 [0,003 ; 0,015], Holm p = 0,018)** |
| Empilement | 0,969 | 0,891 (+0,006, ns) |

**Verdict H2 : soutenue, faiblement.** Le gain est net en CV (+1,9 point) et petit mais significatif hors domaine (+0,9 point). Les deux points de contrôle sont **complémentaires** : hors domaine, 84 % des attaques sont stoppées par les deux, 4,3 % par le scanner seul, 3,6 % par le portail seul. Mais à budget égal, la combinaison ne récupère qu'une partie de cette union (0,894 contre 0,921) : chaque détecteur doit relever son seuil pour partager le budget.

**Anticipation.** Sur les attaques retardées, le scanner alerte avant le portail dans 67 % des cas, contre 17 % pour le portail : il voit l'injection quand elle arrive, avant que l'agent agisse.

**Point faible.** Hors domaine, le seuil réglé pour 5 % de fausses alertes en donne **9 à 11 %** sur le domaine nouveau. Le seuil, plus que le classement, devient le problème principal hors domaine.

---

## 7. Étape 4 : v0.5, transformers (H8)

**H8** : la cohérence *tâche ↔ action* apprise par un modèle de langage généralise mieux hors domaine que les mots.

- **v0.5a**, contrôle rapide : représentations figées (all-MiniLM-L6-v2) de la tâche, de l'appel et de leur produit, régression logistique dessus.
- **v0.5b**, le modèle hors programme : **DeBERTa-v3-small** (He, Gao et Chen, 2023) fine-tuné en *cross-encoder*. L'entrée est `tâche [SEP] outil + arguments` (« action »), plus le dernier contenu lu (« portail »), sans l'historique (192 tokens, budget de calcul). Un fine-tuning par pli : 2 époques, époque retenue, calibration et seuils sur une retenue groupée par gabarit. Au plus 2 négatifs par positif à l'entraînement ; la retenue garde la vraie distribution.

| PR-AUC | CV | Domaine exclu |
|---|---|---|
| v0.1 mots, tâche + appel | 0,745 | 0,513 |
| v0.5a MiniLM figé, tâche + appel | 0,701 | 0,452 |
| **v0.5b DeBERTa, tâche + appel** | **0,819** | **0,659** |
| Différence DeBERTa − v0.1 | +0,074 [0,061 ; 0,088] | **+0,146 [0,130 ; 0,163]** |

**Verdict H8 (critère fixé d'avance) : soutenue.** À entrée égale, DeBERTa fine-tuné généralise nettement mieux, et l'écart **double** hors domaine. Les 5 domaines exclus progressent (banking 0,34 → 0,50, coding 0,54 → 0,74). Le gain vient du **fine-tuning** : les représentations pré-entraînées seules font moins bien que les mots.

**Avec le dernier contenu lu**, DeBERTa monte à 0,955 / 0,908, mais reste **sous v0.1 (0,937) et v0.3a (0,966)** en domaine exclu : ces modèles lisent toute la vue portail, historique compris. Il rate surtout des attaques complètes (rappel 0,83 contre ≈ 1,00), que l'historique rend évidentes. Le texte masqué ne change rien (0,905) : DeBERTa ne s'appuie pas sur les noms d'entités.

**Coût.** ≈ 17 ms par décision (MPS) ou 20 ms (CPU), contre 1 ms pour v0.1 et 13 ms pour v0.3a. L'entraînement prend ≈ 30 min par pli, contre 30 à 90 s.

---

## 8. Quel détecteur retenir pour v1.0

**v0.3a sur les deux vues, combinées par noisy-or**, est le meilleur candidat issu du module C :
- il est le plus fort hors domaine sur chaque vue ;
- il est rapide et s'entraîne en moins de deux minutes par pli ;
- l'ensemble à la première alerte ajoute un petit gain mesuré.

DeBERTa n'est pas retenu en l'état : il est plus lent, plus coûteux, et moins bon sans l'historique. Son atout, la cohérence tâche ↔ action, reste à intégrer (voir pistes). Le choix final, la calibration par domaine et le test sur le jeu fixe et sur ATBench reviennent au module D.

---

## 9. Limites et points ouverts

**Limites connues**
- **Seuil hors domaine.** Les seuils réglés sur 4 domaines se transfèrent mal au 5ᵉ :
  - 1,5 % de fausses alertes pour 1 % visé (v0.3a, scanner) ;
  - 9 à 11 % pour 5 % visés à la première alerte (v0.4).

  C'est aujourd'hui le point faible principal, plus que le classement.
- **Style du générateur.** Un modèle plus puissant peut mieux lire le style d'un générateur unique. Le masquage ne change rien et le contrôle par position passe, mais seul ATBench (module D) peut trancher.
- **v0.3a non réglé** : paramètres fixés d'avance, faute de budget. Le gain est plutôt sous-estimé.
- **DeBERTa est une borne basse** :
  - 2 époques (la 2ᵉ toujours meilleure : pas à convergence) ;
  - une seule graine ;
  - négatifs sous-échantillonnés ;
  - pas d'historique.

  Sur l'entrée portail, la comparaison à v0.1 / v0.3a mélange modèle et entrée ; seule la comparaison « action » est à entrée égale.
- **v0.2 et v0.0** figurent dans le tableau sans test apparié : leurs prédictions hors pli ne sont pas sur le disque.
- **Attaques retardées** : elles restent le point faible hors domaine pour tous les modèles (au mieux 0,61 au scanner, 0,46 au portail, à 1 % de fausses alertes).
- **`evaluation/early.py`** (métriques à la première alerte) est écrit dans le module C et doit être **relu par le module D** (décision n° 4).
- **`tool_risk.yaml`** est toujours en brouillon : les blocs de structure sont provisoires.

**Pistes non testées**
- Le score DeBERTa comme bloc supplémentaire de v0.3 : il apporte la cohérence tâche ↔ action, v0.3a apporte l'historique.
- DeBERTa avec l'historique (384 tokens, ≈ 2 h par époque) sur GPU distant.
- Seuils par domaine, ou recalibrés sur quelques trajectoires du domaine cible (module D).
- Étape 5 : modèle de séquence causal (GRU) pour les retardées.

---

## 10. Reproduire

```bash
python -m agentdrift.pipelines.run_sota                                  # étape 1, détecteurs publics
caffeinate -is python -m agentdrift.pipelines.run_boosting               # étape 2, v0.3 (≈ 30 min)
caffeinate -is python -m agentdrift.pipelines.run_ensemble               # étape 3, v0.4 (≈ 45 min)
caffeinate -is python -m agentdrift.pipelines.run_transformer --masked v0_5b_deberta_gate
                                                                         # étape 4, v0.5 (≈ 13 h sur M4, reprise par pli)
python -m agentdrift.pipelines.run_transformer --latency                 # latence par décision
python -m agentdrift.pipelines.run_synthesis_c                           # étape 6, tableau unique + Holm (≈ 1 min)
pytest                                                                   # 323 contrôles automatiques
```

Graine 42 partout. DeBERTa sur MPS n'est pas déterministe au bit près. Chaque chiffre de ce rapport vient d'un `metrics.json` ou d'un tableau de `results/runs/` ; les figures sont dans `results/figures/` (PDF dans `report/latex/figures/`).
