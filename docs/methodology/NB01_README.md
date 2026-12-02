# NB01 — Commande directe

## Question scientifique source

> Peut-on utiliser un agent de reinforcement learning informé par la prédiction pour améliorer le contrôle thermique ?

Source : Notebook synthétique NB00b (question générale) et NB01. Question reprise de la trajectoire synthétique (formulation adaptée si nécessaire).

## Adaptation à Room D et critère

TD3 direct réactif/prédictif : diagnostic sans PID, confort et coût à comparer à la référence.

# Negative baseline — direct TD3

## Question et approche
Diagnostic négatif de l'architecture directe : $v_k=u_{k-1}+15 a_k$, sans correction PID. Ces deux acteurs sont des témoins diagnostiques, jamais des méthodes PID candidates. Le reste de la branche repose sur PID. Les deux acteurs sont entraînés sur TRAIN pour chaque graine, avec le futur masqué ou disponible.



## Résultats historiques (REV2)

| display                            |   D_min |     IAE |   Energy_proxy |   Energy_proxy_full |   J_PID |
|:-----------------------------------|--------:|--------:|---------------:|--------------------:|--------:|
| PID normal                         | 12.7357 | 1.2777  |        0.42077 |             0.42077 | 3.5     |
| Direct TD3 reactive (diagnostic)   | 14.2092 | 1.34016 |        0       |             0       | 3.0491  |
| Direct TD3 predictive (diagnostic) | 14.2208 | 1.34033 |        0.00879 |             0.00932 | 3.08042 |

## Interprétation et limites

D et J doivent être lus conjointement ; J_PID est relatif au PID normal (3,5), le proxy n’est pas en kWh. La préparation active diffère entre PID normal et agents : voir `audit/preparation_control.csv`. TEST fermé. Simulation calibrée et non contrôle réel. Les questions non testées intégralement restent ouvertes.

Sources de reproduction : `notebooks/01_PID_Negative_baseline_-_direct_TD3.ipynb`, `results/01_chapter_evaluation.csv`, `architectures/NB01_architecture.svg`.


---

## Lecture scientifique — position dans le fil rouge

**Question scientifique.** Un agent RL informé par la prédiction peut-il améliorer la commande thermique sans loi PID ?

**Gap hérité.** NB00 fixe la référence mais ne résout pas le choix de l’architecture de contrôle.

**Hypothèse testée.** Si un acteur apprend seul une commande adaptée, il doit réduire les violations sans sacrifier le suivi ni la sécurité.

**Contribution de ce notebook.** Comparer TD3 direct réactif et prédictif ; commande incrémentale v=u_prev+15a, sans résidu autour du PID.

**Source de la problématique.** `01_negative_baseline.ipynb ; 00b_compact_research_synthesis.ipynb`. La formulation est adaptée au protocole PID de Room D ; les performances synthétiques ne sont pas transférées. Voir le dossier de référence PI `fullpapercode/notebooks_synthetiques` pour les sources synthétiques et son extension NB11bis pour le cas Room D.

**Critère de lecture.** Examiner D et J conjointement, puis IAE, proxy énergétique (session et total) et IAVU. Un gain sur un seul axe ne démontre pas une domination.

## Lecture scientifique des résultats — référence historique

**Cadre de lecture commun.** Les chiffres cités ci-dessous sont ceux de l’archive REV3 (partition EVALUATION historique ; 226 épisodes, 27 jours, deux graines d’entraînement et trois graines de bruit). Ils sont des repères, non des résultats garantis d’un futur mode `TRAIN`. Le tableau exécuté dans le notebook fait foi pour un nouveau run. D = minutes hors de la bande 20–24 °C ; IAE = erreur absolue intégrée ; E = proxy de vanne (pas des kWh) ; IAVU = mobilité pondérée ; J_PID = coût relatif composite, 3,5 pour le PID normal. D n’est pas un terme direct de J. Simulation calibrée sur mesures Room D, non essai physique ; TEST indépendant fermé. L’audit de préparation est conservé, sans réintroduire le PID matched dans les méthodes principales. Les « gaps » ci-dessous sont des lacunes expérimentales de cette trajectoire, pas des affirmations de nouveauté bibliographique.

**Constat et interprétation.** Direct réactif : 14,2092 min / J=3,0491 ; direct prédictif : 14,2208 min / J=3,0804. Tous deux dégradent le confort par rapport au PID (12,7357 min), malgré un coût inférieur. Le proxy de vanne presque nul du direct réactif explique une partie de ce compromis. J ne pénalise pas directement D.

**Limites et portée de la réponse.** Le résultat négatif concerne ces acteurs, ce budget et ce simulateur ; il ne démontre pas une impossibilité générale du RL direct ni une instabilité formelle.

### Gap restant → notebook suivant

Conserver l’expertise du PID et ne laisser au RL que la correction qu’il sait apprendre.

**Suite :** [ NB02 — RL résiduel autour du PID ](../notebooks/02_PID_Residual_PID-TD3.ipynb) . Le notebook suivant traite ce gap, sans présumer qu’il est entièrement résolu.
