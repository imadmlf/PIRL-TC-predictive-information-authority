# NB05 — Forecaster sémantique

## Question scientifique source

> Un prédicteur sémantique appris peut-il approcher l’oracle et dépasser les prévisions brutes ?

Source : Notebook synthétique NB05. Question reprise de la trajectoire synthétique (formulation adaptée si nécessaire).

## Adaptation à Room D et critère

Comparer MLP sémantique, oracle et forecast brut ; benchmark hard distinct non reproduit.

# Learnable semantic forecaster

## Question et approche
Le prédicteur causal reçoit l'état et les prévisions puis estime six descripteurs de trajectoire : moyenne, minimum, maximum, distance maximale à la bande, fraction hors bande et variation finale. Deux MLP (37→64→64→6) apprennent par MSE à partir des exemples TRAIN, avec acteurs résiduels TD3 entraînés autour du PID. L'oracle sert uniquement de diagnostic.



## Résultats historiques (REV2)

| display                          |    D_min |     IAE |   Energy_proxy |   Energy_proxy_full |   J_PID |
|:---------------------------------|---------:|--------:|---------------:|--------------------:|--------:|
| PID normal                       | 12.7357  | 1.2777  |        0.42077 |             0.42077 | 3.5     |
| Residual PID–TD3 predictive      |  9.47073 | 1.1487  |        0.45201 |             0.78253 | 3.26928 |
| Oracle semantic TD3 (privileged) |  9.37202 | 1.1446  |        0.45833 |             0.79129 | 3.29145 |
| Learned semantic TD3             |  9.35375 | 1.14274 |        0.47649 |             0.82011 | 3.27937 |

## Interprétation et limites

D et J doivent être lus conjointement ; J_PID est relatif au PID normal (3,5), le proxy n’est pas en kWh. La préparation active diffère entre PID normal et agents : voir `audit/preparation_control.csv`. TEST fermé. Simulation calibrée et non contrôle réel. Les questions non testées intégralement restent ouvertes.

Sources de reproduction : `notebooks/05_PID_Learnable_semantic_forecaster.ipynb`, `results/05_chapter_evaluation.csv`, `architectures/NB05_architecture.svg`.


---

## Lecture scientifique — position dans le fil rouge

**Question scientifique.** Un prédicteur sémantique appris peut-il approcher l’oracle et dépasser les prévisions brutes ?

**Gap hérité.** NB04 emploie des futurs enregistrés auxquels un contrôleur opérationnel n’a pas accès.

**Hypothèse testée.** Un modèle supervisé peut estimer des conséquences thermiques utiles à un acteur résiduel à partir de l’état et des prévisions disponibles.

**Contribution de ce notebook.** Deux MLP (37→64→64→6) et TD3 sémantique ; six descripteurs de trajectoire et apprentissage sur TRAIN.

**Source de la problématique.** `05_PAPER1_NB05_learnable_semantic_forecaster_residual_TD3(3).ipynb`. La formulation est adaptée au protocole PID de Room D ; les performances synthétiques ne sont pas transférées. Voir le dossier de référence PI `fullpapercode/notebooks_synthetiques` pour les sources synthétiques et son extension NB11bis pour le cas Room D.

**Critère de lecture.** Examiner D et J conjointement, puis IAE, proxy énergétique (session et total) et IAVU. Un gain sur un seul axe ne démontre pas une domination.

## Lecture scientifique des résultats — référence historique

**Cadre de lecture commun.** Les chiffres cités ci-dessous sont ceux de l’archive REV3 (partition EVALUATION historique ; 226 épisodes, 27 jours, deux graines d’entraînement et trois graines de bruit). Ils sont des repères, non des résultats garantis d’un futur mode `TRAIN`. Le tableau exécuté dans le notebook fait foi pour un nouveau run. D = minutes hors de la bande 20–24 °C ; IAE = erreur absolue intégrée ; E = proxy de vanne (pas des kWh) ; IAVU = mobilité pondérée ; J_PID = coût relatif composite, 3,5 pour le PID normal. D n’est pas un terme direct de J. Simulation calibrée sur mesures Room D, non essai physique ; TEST indépendant fermé. L’audit de préparation est conservé, sans réintroduire le PID matched dans les méthodes principales. Les « gaps » ci-dessous sont des lacunes expérimentales de cette trajectoire, pas des affirmations de nouveauté bibliographique.

**Constat et interprétation.** Learned semantic : 9,3538 min / J=3,2794 ; oracle : 9,3720 / 3,2914 ; brut : 9,4707 / 3,2693. Le sémantique appris améliore ici D et J par rapport à cet oracle, mais ne bat pas le brut sur J. Ce résultat ne prouve pas qu’une prévision moins précise serait intrinsèquement meilleure.

**Limites et portée de la réponse.** La précision supervisée et l’utilité de contrôle sont distinctes ; les variantes standard/hard et le PID+FF de la source ne sont pas reproduits.

### Gap restant → notebook suivant

Introduire la fiabilité du signal futur dans la décision, plutôt que supposer chaque prédiction fiable.

**Suite :** [ NB06 — Incertitude et décision ](../notebooks/06_PID_Uncertainty-aware_semantic_forecasting.ipynb) . Le notebook suivant traite ce gap, sans présumer qu’il est entièrement résolu.
