# NB04 — Oracle et sémantique

## Question scientifique source

> Pourquoi la prédiction n’apporte-t-elle pas encore un avantage massif ?

Source : Notebook synthétique NB04. Question reprise de la trajectoire synthétique (formulation adaptée si nécessaire).

## Adaptation à Room D et critère

Oracle privilégié, grille et prévision brute ; durcissement synthétique et hiérarchie intégrale non reproduits.

# Information value — oracle semantic benchmark

## Question et approche
L'oracle sémantique emploie des futurs exogènes enregistrés du même segment et split ; sa trajectoire thermique reste simulée. Le diagnostic grille minimise $L(a)$ parmi $\{-1,-0.5,0,0.5,1\}$. Notre adaptation retient le coût thermique commun augmenté, pas les trois variantes exactes de coût de l'original. Aucune performance oracle ne peut être interprétée comme déployable.



## Résultats historiques (REV2)

| display                          |    D_min |     IAE |   Energy_proxy |   Energy_proxy_full |   J_PID |
|:---------------------------------|---------:|--------:|---------------:|--------------------:|--------:|
| PID normal                       | 12.7357  | 1.2777  |        0.42077 |             0.42077 | 3.5     |
| Residual PID–TD3 predictive      |  9.47073 | 1.1487  |        0.45201 |             0.78253 | 3.26928 |
| Oracle semantic TD3 (privileged) |  9.37202 | 1.1446  |        0.45833 |             0.79129 | 3.29145 |
| Oracle grid (privileged)         |  9.50875 | 1.16117 |        0.39362 |             0.65696 | 3.22688 |

## Interprétation et limites

D et J doivent être lus conjointement ; J_PID est relatif au PID normal (3,5), le proxy n’est pas en kWh. La préparation active diffère entre PID normal et agents : voir `audit/preparation_control.csv`. TEST fermé. Simulation calibrée et non contrôle réel. Les questions non testées intégralement restent ouvertes.

Sources de reproduction : `notebooks/04_PID_Information_value_-_oracle_semantic_benchmark.ipynb`, `results/04_chapter_evaluation.csv`, `architectures/NB04_architecture.svg`.


---

## Lecture scientifique — position dans le fil rouge

**Question scientifique.** Pourquoi la prédiction n’apporte-t-elle pas un avantage massif ?

**Gap hérité.** NB03 montre que moduler l’autorité ne résout pas à lui seul le compromis.

**Hypothèse testée.** Des descripteurs des conséquences thermiques, et une information privilégiée, peuvent être plus pertinents que des perturbations brutes.

**Contribution de ce notebook.** Oracle utilisant les futures exogènes enregistrées ; diagnostic grille physique ; comparaison au TD3 prédictif brut.

**Source de la problématique.** `04_PAPER1_NB04_information_value_oracle_semantic_benchmark(3).ipynb`. La formulation est adaptée au protocole PID de Room D ; les performances synthétiques ne sont pas transférées. Voir le dossier de référence PI `fullpapercode/notebooks_synthetiques` pour les sources synthétiques et son extension NB11bis pour le cas Room D.

**Critère de lecture.** Examiner D et J conjointement, puis IAE, proxy énergétique (session et total) et IAVU. Un gain sur un seul axe ne démontre pas une domination.

## Lecture scientifique des résultats — référence historique

**Cadre de lecture commun.** Les chiffres cités ci-dessous sont ceux de l’archive REV3 (partition EVALUATION historique ; 226 épisodes, 27 jours, deux graines d’entraînement et trois graines de bruit). Ils sont des repères, non des résultats garantis d’un futur mode `TRAIN`. Le tableau exécuté dans le notebook fait foi pour un nouveau run. D = minutes hors de la bande 20–24 °C ; IAE = erreur absolue intégrée ; E = proxy de vanne (pas des kWh) ; IAVU = mobilité pondérée ; J_PID = coût relatif composite, 3,5 pour le PID normal. D n’est pas un terme direct de J. Simulation calibrée sur mesures Room D, non essai physique ; TEST indépendant fermé. L’audit de préparation est conservé, sans réintroduire le PID matched dans les méthodes principales. Les « gaps » ci-dessous sont des lacunes expérimentales de cette trajectoire, pas des affirmations de nouveauté bibliographique.

**Constat et interprétation.** Oracle sémantique : 9,3720 min / J=3,2914 contre 9,4707 / 3,2693 pour le brut ; oracle grille : 9,5087 / 3,2269. Les résultats n’établissent pas une supériorité simultanée de l’oracle sur les deux critères. Un oracle associé à un acteur appris n’est pas une borne optimale garantie.

**Limites et portée de la réponse.** L’oracle n’est pas déployable ; pas de benchmark hard distinct ni de hiérarchie exhaustive des informations comme dans la source synthétique.

### Gap restant → notebook suivant

Comment obtenir des descripteurs utiles à partir d’informations disponibles causalement ?

**Suite :** [ NB05 — Prédicteur sémantique appris ](../notebooks/05_PID_Learnable_semantic_forecaster.ipynb) . Le notebook suivant traite ce gap, sans présumer qu’il est entièrement résolu.
