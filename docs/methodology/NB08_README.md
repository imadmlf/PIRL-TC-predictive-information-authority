# NB08 — VoI

## Question scientifique source

> Comment un contrôleur RL résiduel peut-il apprendre à reconnaître les moments où l’information future possède une valeur décisionnelle positive ?

Source : Notebook synthétique NB08. Question reprise de la trajectoire synthétique (formulation adaptée si nécessaire).

## Adaptation à Room D et critère

VoI physique locale entre deux propositions, pas apprentissage exact de la VoI de la source.

# VoI-guided residual reinforcement learning

## Question et approche
$a=a_r+\mathbf1_{V>0}(a_f-a_r)$ avec $V=\frac15\sum_m[L_m(a_r)-L_m(a_f)]$. Le coût local évalue une correction au premier pas puis une continuation PID sur six pas. Le filtre exploite seulement les prévisions disponibles à l'instant $k$.



## Résultats historiques (REV2)

| display                     |    D_min |     IAE |   Energy_proxy |   Energy_proxy_full |   J_PID |
|:----------------------------|---------:|--------:|---------------:|--------------------:|--------:|
| PID normal                  | 12.7357  | 1.2777  |        0.42077 |             0.42077 | 3.5     |
| Residual PID–TD3 reactive   |  9.57496 | 1.15243 |        0.40874 |             0.72022 | 3.24957 |
| Residual PID–TD3 predictive |  9.47073 | 1.1487  |        0.45201 |             0.78253 | 3.26928 |
| VoI-guided residual TD3     |  9.52212 | 1.15887 |        0.40356 |             0.6738  | 3.2419  |

## Interprétation et limites

D et J doivent être lus conjointement ; J_PID est relatif au PID normal (3,5), le proxy n’est pas en kWh. La préparation active diffère entre PID normal et agents : voir `audit/preparation_control.csv`. TEST fermé. Simulation calibrée et non contrôle réel. Les questions non testées intégralement restent ouvertes.

Sources de reproduction : `notebooks/08_PID_VoI-guided_residual_reinforcement_learning.ipynb`, `results/08_chapter_evaluation.csv`, `architectures/NB08_architecture.svg`.


---

## Lecture scientifique — position dans le fil rouge

**Question scientifique.** Quand l’information future mérite-t-elle de modifier l’action réactive ?

**Gap hérité.** NB07 distingue valeur locale estimée et gain réalisé ; l’accès à une prévision ne garantit pas son utilité.

**Hypothèse testée.** Choisir la proposition prédictive uniquement lorsque son coût prospectif est inférieur à celui de la proposition réactive peut améliorer le compromis.

**Contribution de ce notebook.** VoI locale physique sur six pas, correction initiale suivie du PID, moyenne des scénarios ; commutation entre deux acteurs. Il ne s’agit pas de l’estimateur VoI appris exact de la source.

**Source de la problématique.** `08_PAPER1_NB08_VoI_guided_semantic_residual_RL_main_run(3).ipynb`. La formulation est adaptée au protocole PID de Room D ; les performances synthétiques ne sont pas transférées. Voir le dossier de référence PI `fullpapercode/notebooks_synthetiques` pour les sources synthétiques et son extension NB11bis pour le cas Room D.

**Critère de lecture.** Examiner D et J conjointement, puis IAE, proxy énergétique (session et total) et IAVU. Un gain sur un seul axe ne démontre pas une domination.

## Lecture scientifique des résultats — référence historique

**Cadre de lecture commun.** Les chiffres cités ci-dessous sont ceux de l’archive REV3 (partition EVALUATION historique ; 226 épisodes, 27 jours, deux graines d’entraînement et trois graines de bruit). Ils sont des repères, non des résultats garantis d’un futur mode `TRAIN`. Le tableau exécuté dans le notebook fait foi pour un nouveau run. D = minutes hors de la bande 20–24 °C ; IAE = erreur absolue intégrée ; E = proxy de vanne (pas des kWh) ; IAVU = mobilité pondérée ; J_PID = coût relatif composite, 3,5 pour le PID normal. D n’est pas un terme direct de J. Simulation calibrée sur mesures Room D, non essai physique ; TEST indépendant fermé. L’audit de préparation est conservé, sans réintroduire le PID matched dans les méthodes principales. Les « gaps » ci-dessous sont des lacunes expérimentales de cette trajectoire, pas des affirmations de nouveauté bibliographique.

**Constat et interprétation.** VoI : 9,5221 min / J=3,2419 contre 9,5750 / 3,2496 (réactif) et 9,4707 / 3,2693 (prédictif). Le coût est inférieur aux deux ; le confort est intermédiaire. La moyenne de VoI locale rapportée est négative (-0,00197) et le taux d’activation enregistré est 1 : ne pas confondre ces agrégats avec le taux d’opportunités positives, ni affirmer une sélectivité prouvée.

**Limites et portée de la réponse.** La valeur dépend de deux politiques et du modèle local ; la petite différence de confort vs réactif n’est pas robuste dans le bootstrap historique. La représentation du futur reste prescrite.

### Gap restant → notebook suivant

Apprendre non seulement quand utiliser le futur, mais quelle information du futur préserver.

**Suite :** [ NB09 — Représentation du futur suffisante pour le contrôle ](../notebooks/09_PID_Control-sufficient_future_representation.ipynb) . Le notebook suivant traite ce gap, sans présumer qu’il est entièrement résolu.
