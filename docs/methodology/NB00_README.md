# NB00 — Référence et protocole

## Question scientifique source

> Quelle est la référence physique permettant de mesurer les gains ?

Source : Notebook synthétique NB00b (synthèse). Question reprise de la trajectoire synthétique (formulation adaptée si nécessaire).

## Adaptation à Room D et critère

PID normal seul ; J_PID=3,5. Préparation enregistrée vs contrôle actif : audit séparé.

# Protocol and PID reference

## Question et approche
Le régulateur classique PID, $K_p=800$, $K_i=5$, $K_d=0.5$ (filtre 30 min), est la seule référence principale. Le score est normalisé à ce PID, donc $J_{PID}(PID)=3.5$. L'audit séparé documente l'effet du protocole de préparation propre à Room D.



## Résultats historiques (REV2)

| display    |   D_min |    IAE |   Energy_proxy |   Energy_proxy_full |   J_PID |
|:-----------|--------:|-------:|---------------:|--------------------:|--------:|
| PID normal | 12.7357 | 1.2777 |        0.42077 |             0.42077 |     3.5 |

## Interprétation et limites

D et J doivent être lus conjointement ; J_PID est relatif au PID normal (3,5), le proxy n’est pas en kWh. La préparation active diffère entre PID normal et agents : voir `audit/preparation_control.csv`. TEST fermé. Simulation calibrée et non contrôle réel. Les questions non testées intégralement restent ouvertes.

Sources de reproduction : `notebooks/00_PID_Protocol_and_PID_reference.ipynb`, `results/00_chapter_evaluation.csv`, `architectures/NB00_architecture.svg`.


---

## Lecture scientifique — position dans le fil rouge

**Question scientifique.** Quelle référence physique et quel protocole rendent les gains comparables ?

**Gap hérité.** Avant de juger une méthode, définir le contrôleur de référence et les contraintes du système.

**Hypothèse testée.** Une référence PID fixe, des partitions temporelles et un score commun permettent de comparer les contrôleurs sur les mêmes épisodes.

**Contribution de ce notebook.** PID avec Kp=800, Ki=5, Kd=0,5 ; filtre dérivé 30 min ; bande 20–24 °C, consigne 22 °C. J_PID=3,5 par construction.

**Source de la problématique.** `00b_compact_research_synthesis.ipynb (synthétique ; section PID et synthèse)`. La formulation est adaptée au protocole PID de Room D ; les performances synthétiques ne sont pas transférées. Voir le dossier de référence PI `fullpapercode/notebooks_synthetiques` pour les sources synthétiques et son extension NB11bis pour le cas Room D.

**Critère de lecture.** Examiner D et J conjointement, puis IAE, proxy énergétique (session et total) et IAVU. Un gain sur un seul axe ne démontre pas une domination.

## Lecture scientifique des résultats — référence historique

**Cadre de lecture commun.** Les chiffres cités ci-dessous sont ceux de l’archive REV3 (partition EVALUATION historique ; 226 épisodes, 27 jours, deux graines d’entraînement et trois graines de bruit). Ils sont des repères, non des résultats garantis d’un futur mode `TRAIN`. Le tableau exécuté dans le notebook fait foi pour un nouveau run. D = minutes hors de la bande 20–24 °C ; IAE = erreur absolue intégrée ; E = proxy de vanne (pas des kWh) ; IAVU = mobilité pondérée ; J_PID = coût relatif composite, 3,5 pour le PID normal. D n’est pas un terme direct de J. Simulation calibrée sur mesures Room D, non essai physique ; TEST indépendant fermé. L’audit de préparation est conservé, sans réintroduire le PID matched dans les méthodes principales. Les « gaps » ci-dessous sont des lacunes expérimentales de cette trajectoire, pas des affirmations de nouveauté bibliographique.

**Constat et interprétation.** Le PID normal donne 12,7357 min hors confort et J=3,5000. Le témoin de préparation de l’audit donne 8,8037 min, ce qui signale un effet de protocole majeur, pas un gain attribuable au RL.

**Limites et portée de la réponse.** La préparation active des agents et celle du PID normal diffèrent ; les comparaisons à la référence ne sont donc pas des ablations causales. Les données sont mesurées mais le contrôle est simulé. Le PID+FF synthétique n’est pas reproduit.

### Gap restant → notebook suivant

Le PID présente des violations de confort ; faut-il confier directement la commande à un agent ou préserver la régulation physique ?

**Suite :** [ NB01 — RL direct — diagnostic négatif ](../notebooks/01_PID_Negative_baseline_-_direct_TD3.ipynb) . Le notebook suivant traite ce gap, sans présumer qu’il est entièrement résolu.
