# NB02 — RL résiduel

## Question scientifique source

> Une correction résiduelle informée par prédiction peut-elle améliorer le PID sans dégrader sa stabilité ?

Source : Notebook synthétique NB02. Question reprise de la trajectoire synthétique (formulation adaptée si nécessaire).

## Adaptation à Room D et critère

Comparer TD3, SAC, PPO réactifs/prédictifs et gains adaptatifs. Aucune preuve de stabilité.

# Residual PID–TD3

## Question et approche
$v_k=u_{PID,k}+30a_k$, $a_k\in[-1,1]$. L'agent réactif reçoit des zéros pour les 20 composantes futures ; le prédictif reçoit moyenne et tendance des 10 exogènes. Variante adaptative : gains bornés par transformation exponentielle des trois actions. Les deux agents résiduels et l'agent gains proviennent de la campagne PID entraînée précédemment, pas des poids de la branche de référence historique. SAC apprend une politique gaussienne tanh avec entropie et deux critiques ; PPO optimise le ratio tronqué avec GAE. Huit agents supplémentaires, entraînés depuis zéro, 1800 mises à jour par agent, nombres de transitions enregistrés (pas nécessairement identiques).



## Résultats historiques (REV2)

| display                     |    D_min |     IAE |   Energy_proxy |   Energy_proxy_full |   J_PID |
|:----------------------------|---------:|--------:|---------------:|--------------------:|--------:|
| PID normal                  | 12.7357  | 1.2777  |        0.42077 |             0.42077 | 3.5     |
| Residual PID–TD3 reactive   |  9.57496 | 1.15243 |        0.40874 |             0.72022 | 3.24957 |
| Residual PID–TD3 predictive |  9.47073 | 1.1487  |        0.45201 |             0.78253 | 3.26928 |
| Adaptive PID–TD3 gains      |  8.80372 | 1.12102 |        0.58858 |             0.99332 | 3.35626 |
| Residual PID–SAC reactive   |  8.9546  | 1.12736 |        0.52128 |             0.92676 | 3.33533 |
| Residual PID–SAC predictive |  9.02147 | 1.13086 |        0.51812 |             0.90532 | 3.32322 |
| Residual PID–PPO reactive   |  9.25365 | 1.1399  |        0.48858 |             0.83592 | 3.30646 |
| Residual PID–PPO predictive |  9.2667  | 1.1408  |        0.48073 |             0.82573 | 3.30131 |

## Interprétation et limites

D et J doivent être lus conjointement ; J_PID est relatif au PID normal (3,5), le proxy n’est pas en kWh. La préparation active diffère entre PID normal et agents : voir `audit/preparation_control.csv`. TEST fermé. Simulation calibrée et non contrôle réel. Les questions non testées intégralement restent ouvertes.

Sources de reproduction : `notebooks/02_PID_Residual_PID-TD3.ipynb`, `results/02_chapter_evaluation.csv`, `architectures/NB02_architecture.svg`.


---

## Lecture scientifique — position dans le fil rouge

**Question scientifique.** Une correction résiduelle RL améliore-t-elle le PID et la prévision apporte-t-elle un gain marginal ?

**Gap hérité.** NB01 montre que réduire J sans préserver le confort ne suffit pas.

**Hypothèse testée.** Un résidu borné autour du PID conserve la structure physique ; une information future pertinente pourrait améliorer le réactif.

**Contribution de ce notebook.** Résidu ±30 points de vanne ; TD3, SAC et PPO réactifs/prédictifs ; réglage adaptatif des gains TD3.

**Source de la problématique.** `02_residual_TD3.ipynb ; 00b_compact_research_synthesis.ipynb`. La formulation est adaptée au protocole PID de Room D ; les performances synthétiques ne sont pas transférées. Voir le dossier de référence PI `fullpapercode/notebooks_synthetiques` pour les sources synthétiques et son extension NB11bis pour le cas Room D.

**Critère de lecture.** Examiner D et J conjointement, puis IAE, proxy énergétique (session et total) et IAVU. Un gain sur un seul axe ne démontre pas une domination.

## Lecture scientifique des résultats — référence historique

**Cadre de lecture commun.** Les chiffres cités ci-dessous sont ceux de l’archive REV3 (partition EVALUATION historique ; 226 épisodes, 27 jours, deux graines d’entraînement et trois graines de bruit). Ils sont des repères, non des résultats garantis d’un futur mode `TRAIN`. Le tableau exécuté dans le notebook fait foi pour un nouveau run. D = minutes hors de la bande 20–24 °C ; IAE = erreur absolue intégrée ; E = proxy de vanne (pas des kWh) ; IAVU = mobilité pondérée ; J_PID = coût relatif composite, 3,5 pour le PID normal. D n’est pas un terme direct de J. Simulation calibrée sur mesures Room D, non essai physique ; TEST indépendant fermé. L’audit de préparation est conservé, sans réintroduire le PID matched dans les méthodes principales. Les « gaps » ci-dessous sont des lacunes expérimentales de cette trajectoire, pas des affirmations de nouveauté bibliographique.

**Constat et interprétation.** TD3 réactif : 9,5750 min / J=3,2496 ; TD3 prédictif : 9,4707 / 3,2693. SAC réactif : 8,9546 / 3,3353 ; réglage adaptatif : 8,8037 / 3,3563. Le prédictif TD3 réduit légèrement D par rapport au réactif, mais accroît J. Les gains face au PID normal incluent la préparation active.

**Limites et portée de la réponse.** Le résidu borné n’est pas une preuve de stabilité. Les comparaisons entre algorithmes restent conditionnelles aux budgets, graines et réglages ; aucune domination générale TD3/SAC/PPO.

### Gap restant → notebook suivant

Une prévision brute n’est pas toujours utile : faut-il moduler l’autorité de sa correction ?

**Suite :** [ NB03 — Autorité prédictive adaptative ](../notebooks/03_PID_Adaptive_predictive_authority.ipynb) . Le notebook suivant traite ce gap, sans présumer qu’il est entièrement résolu.
