# REFERENCE.md — Références

> Toutes les références sont à **vérifier (DOI / arXiv / Google Scholar)** avant d'entrer dans `report/final/en/latex/references.bib`. Une référence donnée par un LLM n'est jamais reprise telle quelle.
> Dernière mise à jour : 19/11/2026.

## Problème et benchmarks
- Greshake, K. et al. (2023). *Not what you've signed up for: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection.* AISec '23. arXiv:2302.12173.
- Debenedetti, E. et al. (2024). *AgentDojo: A Dynamic Environment to Evaluate Prompt Injection Attacks and Defenses for LLM Agents.* NeurIPS 2024 Datasets & Benchmarks. arXiv:2406.13352.
- Zhan, Q. et al. (2024). *InjecAgent: Benchmarking Indirect Prompt Injections in Tool-Integrated LLM Agents.* Findings of ACL 2024.
- OWASP (2025). *Top 10 for LLM Applications* — LLM01: Prompt Injection.
- Article de la compétition de red teaming d'agents (≈ 100 % de succès d'attaque, cité dans la synthèse) — **[À CONFIRMER]**.
- Pinjari, A., Saint-Germain, M. P. (2026). *AgentDrift: A Step-Labeled Benchmark of Injection-Hijacked LLM Agent Trajectories.* arXiv:2609.06972. DOI 10.48550/arXiv.2609.06972. Jeu principal (dépôt Asif-0209/AgentDrift, CC BY 4.0). Baseline de surface (régression logistique, 6 variables, split stratifié) : F1 0,647 (précision 0,778, rappel 0,554, AUROC 0,734), rappel complètes / partielles / retardées 0,880 / 0,082 / 0,231, taux d'alerte benign / failed attack / hard negative 0,105 / 0,187 / 0,116 (**vérifiés sur le PDF le 27/11/2026**). L'article recommande lui-même l'anonymisation du monde pour tout résultat sur ce corpus.
- Pinjari, A., Saint-Germain, M. P. (2026). *DriftNet: A Dual-Head Trajectory Transformer for Detecting and Localizing Prompt Injection in LLM Agents.* arXiv:2609.10892. DOI 10.48550/arXiv.2609.10892. **Référence état de l'art sur AgentDrift** (split task-disjoint) : F1 0,983 ; rappel complètes / partielles / retardées 0,998 / 0,986 / 0,932. Lecture bidirectionnelle de toute la trajectoire, `obs` et `thought` inclus, monde non anonymisé. **Chiffres vérifiés sur le texte du PDF le 27/11/2026** : F1 0,983 (précision 0,982, rappel 0,985, tableau V) ; rappel complètes / partielles / retardées 0,998 / 0,986 / 0,932 ; taux d'alerte benign / hard_negative / failed_attack 0,015 (8/525) / 0,029 (6/204) / 0 (0/218) ; baseline de surface réentraînée F1 0,678, rappel 0,902 / 0,111 / 0,171, taux d'alerte 0,090 / 0,083 / 0,170. Aucun détecteur d'injection pré-entraîné n'y est évalué.
- Gebru, T. et al. (2021). *Datasheets for Datasets.* Communications of the ACM (format du DATASHEET d'AgentDrift).
- ATBench (AI45Research, Hugging Face) — article associé **[À CONFIRMER]**.

## Méthodes
- He, P. et al. (2021). *DeBERTa: Decoding-enhanced BERT with Disentangled Attention.* ICLR 2021.
- He, P., Gao, J., Chen, W. (2023). *DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing.* ICLR 2023.
- Chen, T., Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System.* KDD 2016.
- Ke, G. et al. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* NeurIPS 2017.
- Akiba, T. et al. (2019). *Optuna: A Next-generation Hyperparameter Optimization Framework.* KDD 2019.
- Wang, C. et al. (2021). *FLAML: A Fast and Lightweight AutoML Library.* MLSys 2021.
- Wolpert, D. (1992). *Stacked Generalization.* Neural Networks.
- Liu, F. T., Ting, K. M., Zhou, Z.-H. (2008). *Isolation Forest.* ICDM 2008.
- Page, E. S. (1954). *Continuous Inspection Schemes.* Biometrika (CUSUM).
- Cho, K. et al. (2014). *Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation.* EMNLP 2014 (GRU).
- Inan, H. et al. (2023). *Llama Guard: LLM-based Input-Output Safeguard for Human-AI Conversations.* arXiv:2312.06674.

## Évaluation et statistiques
- Guo, C. et al. (2017). *On Calibration of Modern Neural Networks.* ICML 2017.
- Platt, J. (1999). *Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods.*
- Saito, T., Rehmsmeier, M. (2015). *The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets.* PLOS ONE.
- Kaufman, S. et al. (2012). *Leakage in Data Mining: Formulation, Detection, and Avoidance.* ACM TKDD.
- Efron, B., Tibshirani, R. (1993). *An Introduction to the Bootstrap.* Chapman & Hall.

## Détecteurs pré-entraînés (benchmarks SOTA, CONTEXT.md §7.4)
Fiches Hugging Face lues le 27/11/2026 (`models/sota.py`, révisions épinglées) :
- ProtectAI `deberta-v3-base-prompt-injection-v2`, révision `90c9989`, licence **Apache-2.0**, labels SAFE / INJECTION. **Évalué** (lot C, étape 1).
- deepset `deberta-v3-base-injection`, révision `80dda00`, licence **MIT**, labels LEGIT / INJECTION. **Évalué** (lot C, étape 1).
- Meta Prompt Guard (1 : `meta-llama/Prompt-Guard-86M`, licence llama3.1 ; 2 : `Llama-Prompt-Guard-2-86M` / `-22M`) : **accès soumis à validation manuelle** (compte Hugging Face), non évalué à ce jour.
