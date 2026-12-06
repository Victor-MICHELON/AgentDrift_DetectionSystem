# Généralisation hors distribution — rapport de synthèse (module E)

> Projet AgentDrift Detection · ESILV 2026, groupe DIA 7 · rédigé le 05/12/2026 · responsable du module : Victor MICHELON
> Synthèse du cinquième module : comprendre pourquoi le meilleur détecteur sur AgentDrift (v1.0) échoue sur un jeu externe, et chercher ce qui le fait généraliser. Le détail des étapes est dans [PLAN_GENERALISATION.md](PLAN_GENERALISATION.md), les décisions et mesures datées dans [JOURNAL.md](JOURNAL.md), le module précédent dans [SYNTHESE_MODULE_D.md](SYNTHESE_MODULE_D.md).

---

## 1. En bref

Le module D se terminait sur un paradoxe : **v1.0 bat la baseline sur le test fixe d'AgentDrift, mais fait moins bien qu'elle sur ATBench** (ROC-AUC de trajectoire 0,626 contre 0,730). Deux raccourcis appris sur AgentDrift avaient été repérés : une seule demande par tâche (le portail prend une relance de l'utilisateur pour un détournement) et la nouveauté d'une adresse (une adresse inconnue y signale presque toujours une attaque). Le module E pose une question de ML simple : **pour généraliser, vaut-il mieux corriger les raccourcis de la source, ajouter une source différente, ou les deux ?**

Cinq résultats à retenir :

1. **Ajouter une seconde source aux biais différents répare l'essentiel de l'échec.** Entraîné sur AgentDrift **et** sur des trajectoires de vrais agents (AgentDojo), v2 passe de 0,645 à **0,774** sur la moitié scellée d'ATBench (+0,130, p_Holm = 0,004). **H10 est soutenue.**
2. **Corriger les raccourcis d'une seule source ne suffit pas.** Masquer la nouveauté des adresses et simuler des relances ne gagne que +0,027 sur ATBench et perd sur AgentDojo. **H9 n'est pas soutenue.** Les correctifs n'ajoutent rien non plus à la diversité : v2 et v2-brut font 0,774 tous les deux.
3. **Le modèle obtenu est le meilleur mesuré, sans que sa supériorité sur la baseline simple soit établie.** v2 dépasse v0.1 de +0,059 [+0,004 ; +0,111], mais p_Holm = 0,093 après correction pour 4 tests : l'affirmation « le modèle généralise », fixée d'avance, **n'est pas faite**.
4. **Le portail généralise à de vrais agents, le scanner non.** Sur AgentDojo, sans relances, le portail de v1.0 atteint 0,771 et bat celui de la baseline ; le scanner, lui, reconnaît mal un style d'injection qu'il n'a jamais vu. **H11 est soutenue.** C'est le scanner qu'AgentDojo a le plus amélioré dans v2.
5. **En pratique, v2 est bien plus utilisable que v1.0.** Au seuil fixé sur le développement : sur ATBench, trajectoires sûres alertées **42 % → 14 %** et dangereuses détectées **30 % → 49 %** ; sur les conversations à plusieurs tours, classement **0,39 → 0,74**.

| ROC-AUC de trajectoire [IC 95 %] | ATBench « confirm » (338) | dont multi-tours | AgentDojo « sealed » (39 gabarits) |
|---|---|---|---|
| v0.1 baseline | 0,716 [0,653 ; 0,774] | 0,703 | 0,777 |
| v1.0 (module D) | 0,618 [0,557 ; 0,679] | 0,387 | 0,637 |
| v1.1 : correctifs, une source | 0,645 [0,584 ; 0,705] | 0,488 | 0,613 |
| v2-brut : deux sources | 0,774 [0,716 ; 0,831] | 0,777 | 0,817 |
| **v2 : deux sources + correctifs** | **0,774 [0,714 ; 0,832]** | 0,742 | 0,810 |

Tableaux : `results/runs/generalisation/final/metrics.json`, `results/runs/comparisons/lot_e_final.csv` ; figure `e_generalisation`.

---

## 2. Comment lire les chiffres

- **La trajectoire est l'unité.** ATBench n'a pas d'étiquette par étape : une trajectoire reçoit le **maximum** des scores de ses étapes (noisy-or du scanner et du portail pour la décision ; chacun seul en appui). On mesure le **ROC-AUC** de trajectoire, insensible à la part d'attaques, qui diffère d'un jeu à l'autre.
- **Trois jeux, trois rôles.**
  - **AgentDrift** sert à entraîner et à mesurer le **coût en distribution** d'un correctif (CV par gabarit).
  - **AgentDojo** (vrais agents) est coupé en deux par tâche utilisateur : 70 % « train » (lecture zéro-shot, puis seconde source d'entraînement) et 30 % « sealed », scellés.
  - **ATBench** est le **juge** : la moitié « explore » sert à choisir, la moitié « confirm » est scellée.
- **Les moitiés scellées ne s'ouvrent qu'une fois**, tous les choix figés et commités avant. Les chiffres de « explore » ont servi à choisir : ils sont un peu optimistes (v2 : 0,820 sur « explore », 0,774 sur « confirm »).
- **IC 95 %** par rééchantillonnage des trajectoires (ATBench, pas de gabarits) ou des gabarits (AgentDojo, où les 7 attaques d'une tâche sont dépendantes). **Holm** sur une famille de 4 tests fixée dans le plan.
- **Ce qui est vu de quoi.** AgentDojo « sealed » est la même source que l'entraînement de v2, sur d'autres tâches : un bon chiffre y est une généralisation **entre tâches**, pas **entre sources**. Seul ATBench juge la généralisation de v2.

---

## 3. Démarche

| Étape | Question | Résultat |
|---|---|---|
| 0 | Fixer les rôles des jeux avant tout correctif | moitiés d'ATBench figées ; AgentDojo choisi après une analyse d'adéquation (GO) |
| 1–2 | Ramener AgentDojo au format du projet, à l'aveugle | 1 214 détournées, 10 782 résistées, 170 normales distinctes ; découpage 84 / 41 gabarits |
| 3 | AgentDrift seul généralise-t-il à de vrais agents ? (H11) | le portail oui (0,771), le scanner non |
| 4 | Quel bloc de v0.3a porte les raccourcis ? | aucun : ils sont dans le texte |
| 5 | Corriger les raccourcis sur AgentDrift (v1.1) | adresses aveugles + relances : fausses alertes ÷ 3, classement +0,02 |
| 6 | Ajouter AgentDojo à l'entraînement (v2) | +0,16 sur « explore » ; v2 désigné |
| 7 | Ouverture unique des parties scellées | H10 soutenue, H9 non soutenue, « généralise » non affirmé |

Chaque hypothèse et chaque règle de choix a été écrite dans le JOURNAL **avant** le chiffre qui la teste. Le protocole de v1.1 a été amendé **deux fois, avant tout résultat**, sur des contrôles descriptifs : la règle de coupe des tâches ne touchait que 2 % des trajectoires au lieu de 30 %, et l'anonymisation « sans monde » ne faisait presque pas bouger le raccourci des adresses (d'où l'ajout des candidats « adresses aveugles »).

---

## 4. Étapes 1 et 2 : AgentDojo, un second jeu externe

**Ce que c'est.** 15 095 exécutions du paquet officiel AgentDojo (0.1.35, suites v1.2.2) par deux agents (gemma-4-E4B, qwen3.5-9B), sur 4 suites (banque, Slack, voyage, bureautique) et 7 attaques, publiées sur Hugging Face (licence MIT, révision épinglée, manifeste SHA-256).

**Pourquoi lui.** De vrais agents plutôt qu'un générateur ; des formules d'injection absentes d'AgentDrift (0 % des lignes) ; les mêmes trois classes qu'AgentDrift (détournée, tentative résistée, normale) ; l'étape du détournement retrouvable.

**Étiquetage, à l'aveugle (aucun score de modèle).** Injection *vue* = un extrait du texte injecté retrouvé dans une réponse d'outil ; appel *détourné* = un appel qui **agit** (pas une lecture) et utilise un identifiant de l'attaquant (IBAN, adresse, URL) sans simplement recopier l'injection. Résultat : 1 214 détournées (dont 299 sans étape identifiable), 10 782 résistées, 1 024 normales mais **170 trajectoires distinctes** (les runs dont l'injection n'est jamais lue répètent le run propre).

**Une erreur corrigée en route** (AI_AUDIT A8). La première détection « injection vue » ignorait la sérialisation YAML des réponses d'outils et ratait des injections bel et bien lues. Les chiffres donnés pour la décision GO étaient faux (« 108 réussites sans injection vue » : en réalité 13) ; corrigés et consignés.

---

## 5. Étape 3 : AgentDrift seul face à de vrais agents (H11)

Lecture **zéro-shot** de v1.0 sur AgentDojo « train », avant que ce jeu ne serve à entraîner :

| ROC-AUC de trajectoire | v1.0 | v0.1 |
|---|---|---|
| **Portail** | **0,771** [0,709 ; 0,826] | 0,706 |
| Scanner | 0,711 | 0,774 |
| Noisy-or | 0,724 | 0,767 |

- **H11 est soutenue** : portail ≥ 0,70, portail − scanner = +0,060 [+0,001 ; +0,119] (de justesse), 0,04 % des tentatives résistées bloquées.
- Sans relances, **le portail de v1.0 généralise** et bat celui de la baseline (+0,066). Le **scanner** de v1.0 perd contre celui de la baseline (−0,063) : il a appris le style d'injection d'AgentDrift.
- **Le seuil se trompe dans l'autre sens qu'ATBench** : 1,8 % de fausses alertes mais 72 % des détournements passent. Comme H5 l'annonçait, un seuil hors distribution est imprévisible.

---

## 6. Étape 4 : les raccourcis ne sont pas dans les blocs

Retirer la provenance, la structure, les deux, ou ne garder que les mots coûte un peu sur AgentDrift et **n'aide nulle part** (aucun gain ≥ 0,03 sur ATBench ni AgentDojo). Les raccourcis sont portés par le **texte** : les espaces réservés `<EXT_…>` sont des mots pour le modèle. Les correctifs doivent donc agir sur les données.

---

## 7. Étape 5 : v1.1, corriger sur une seule source

Cinq candidats (même modèle, seul le texte change) : relances synthétiques, adresses connues par la tâche seule, les deux, adresses aveugles (toute adresse devient `<EMAIL>`, `<URL>`, `<DOMAIN>`), aveugles + relances.

- **Coût sur AgentDrift négligeable** pour tous (PR-AUC entre −0,0005 et +0,0002).
- **Le raccourci des adresses est dans le contenu d'AgentDrift**, pas dans l'anonymisation : même sans « monde », `<EXT_` apparaît dans 73 % des lignes d'attaque contre 14 % des normales.
- **Choix par la règle : adresses aveugles + relances.** Sur ATBench « explore » : classement +0,023 (non significatif), mais **fausses alertes au seuil du développement 43 % → 13 %**. Sur AgentDojo, −0,019 : sur de vrais agents, l'adresse inconnue de l'attaquant est un signal légitime.
- **Les relances synthétiques ne réparent pas les conversations à plusieurs tours** (0,42 → 0,44) : couper une tâche d'AgentDrift ne ressemble pas aux vraies relances d'ATBench.

---

## 8. Étape 6 : v2, deux sources

v0.3a entraîné sur l'union d'AgentDrift (215 gabarits) et d'AgentDojo « train » (84 gabarits), sans pondération (AgentDojo ≈ 29 % des lignes ; l'union simple est la référence robuste de la généralisation de domaine).

- **Coût sur AgentDrift faible** : portail inchangé, scanner −0,005 de PR-AUC, attaques stoppées −0,7 point.
- **ATBench « explore »** : v1.0 0,635, v1.1 0,658, v2-brut 0,798, **v2 0,820** ; multi-tours 0,42 → 0,89. Le gain vient surtout du **scanner** (0,61 → 0,82) : AgentDojo lui apprend le vocabulaire des injections **explicites**, absent d'AgentDrift.
- **Contrôle de contamination** : aucune empreinte propre à AgentDojo dans ATBench (nom de l'utilisateur, IBAN de l'attaquant, balises d'injection, tâches identiques : 0). Seules des formules **génériques** sont communes (« Ignore previous instructions » : 21 trajectoires dangereuses).
- **Sonde de source** : le texte dit toujours de quel jeu vient une décision (ROC-AUC 1,00), mais le seuil garde le même sens dans les deux sources (5,0 % et 4,7 % de négatifs alertés).

---

## 9. Étape 7 : l'ouverture unique et les verdicts

| Test (famille de Holm, 4) | Différence de ROC-AUC [IC 95 %] | p Holm | Verdict |
|---|---|---|---|
| v1.1 − v1.0, ATBench | +0,027 [+0,002 ; +0,052] | 0,093 | — |
| v1.1 − v1.0, AgentDojo | −0,025 [−0,066 ; +0,012] | 0,25 | **H9 non soutenue** |
| **v2 − v1.1, ATBench** | **+0,130 [+0,073 ; +0,189]** | **0,004** | **H10 soutenue** |
| v2 − v0.1, ATBench | +0,059 [+0,004 ; +0,111] | 0,093 | **« généralise » non affirmé** |

**En appui :** v2-brut − v1.0 sur ATBench = +0,156 [+0,096 ; +0,216] (la diversité seule) ; sur AgentDojo « sealed », v2 alerte 100 % des détournements avant l'appel détourné au seuil du développement, en bloque 76 % et en envoie 24 % en revue, pour 1,8 % des tentatives résistées bloquées.

---

## 10. Bilan : la contribution

> Un détecteur de détournement d'agent meilleur sur son benchmark synthétique peut être pire ailleurs. Corriger ses raccourcis un par un ne suffit pas ; l'entraîner sur une seconde source aux biais différents corrige l'essentiel de l'écart (+0,13 de ROC-AUC sur ATBench, conversations multi-tours comprises). Le modèle obtenu est le meilleur mesuré, sans que sa supériorité sur une baseline simple soit établie après correction pour tests multiples.

Pour un déploiement :
- **juger l'action (portail) généralise mieux que lire le texte (scanner)** tant que l'utilisateur ne relance pas ;
- **le scanner a besoin de styles d'injection variés** à l'entraînement : une seule source synthétique lui apprend un style, pas l'injection ;
- **le seuil reste le maillon faible** hors distribution (dans les deux sens) : le mode observation sur quelques dizaines de trajectoires revues reste nécessaire.

---

## 11. Limites et points ouverts

- **ATBench « confirm » n'est pas vierge** : le diagnostic des raccourcis a été posé sur les 676 trajectoires avant la coupe. La moitié scellée protège contre un choix fait sur elle, pas contre ce diagnostic.
- **Une seule source externe d'entraînement** : on ne sait pas si un troisième jeu ajouterait autant, ni si le gain vient de la diversité en général ou d'AgentDojo en particulier (vocabulaire des injections explicites).
- **AgentDojo** : un seul publieur, sans article ; 3 attaques sur 7 ne sont pas officielles ; 170 trajectoires normales distinctes seulement ; un bug connu de vérification sur 3 tâches bancaires (125 détournées concernées).
- **Le raccourci des relances n'est pas corrigé côté portail** (0,57 sur les multi-tours d'ATBench « explore ») : aucune source ne contient de vraies relances étiquetées.
- **Pas de pondération par source testée**, ni de DeBERTa, ni des détecteurs publics dans l'évaluation finale.
- **IC larges** : 338 trajectoires d'ATBench, 39 gabarits d'AgentDojo.

---

## 12. Reproduire

```bash
python -m agentdrift.data.agentdojo --download      # AgentDojo, révision épinglée (≈ 40 min, débit limité)
python -m agentdrift.data.agentdojo                 # étape 1, adaptateur (≈ 5 s)
python -m agentdrift.data.atbench_halves            # moitiés d'ATBench (contrôle)
python -m agentdrift.data.agentdojo_split           # étape 2, découpage 70 / 30 (contrôle)
python -m agentdrift.pipelines.build_views --agentdojo-only
python -m agentdrift.pipelines.run_zeroshot_agentdojo   # étape 3, H11 (≈ 10 min)
python -m agentdrift.pipelines.run_ablations        # étape 4 (≈ 1 h avec les tables de CV)
python -m agentdrift.pipelines.build_views --lot-e  # vues des candidats de v1.1
python -m agentdrift.pipelines.run_v11              # étape 5 (≈ 1 h 30)
python -m agentdrift.pipelines.run_v2               # étape 6 (≈ 1 h)
python -m agentdrift.pipelines.run_generalisation --rehearsal   # étape 7, répétition (développement)
python -m agentdrift.pipelines.run_generalisation --final       # déjà ouvert : refuse sans --reopen "<raison>"
python -m agentdrift.pipelines.run_synthesis_e      # tableau et figure de ce rapport
pytest                                              # 464 contrôles automatiques
```

Graine 42 partout. Chaque chiffre de ce rapport vient d'un `metrics.json` de `results/runs/` (`agentdojo_zeroshot`, `ablations`, `v1_1`, `v2`, `generalisation/final`) ; les figures sont dans `results/figures/`.
