# NB06 — Incertitude

## Question scientifique source

> L’incertitude prédictive permet-elle de récupérer une partie de l’écart entre learned semantic et oracle semantic, surtout en benchmark hard ?

Source : Notebook synthétique NB06. Question reprise de la trajectoire synthétique (formulation adaptée si nécessaire).

## Adaptation à Room D et critère

Stress tests paramétriques et porte de décision ; incertitude probabiliste calibrée non démontrée.

# Uncertainty-aware semantic forecasting

## Question et approche
$\Delta_m=L_m(0)-L_m(a_f)$ ; $\alpha=\mathbf1_{Q_{0.1}(\Delta)>0,\ \max\Delta-\min\Delta\le0.4}$. Les cinq scénarios sont des stress tests paramétriques, pas des intervalles probabilistes calibrés. Le filtre s'applique à la proposition prédictive brute ; le forecaster sémantique est comparé séparément.



## Résultats historiques (REV2)

| display                     |    D_min |     IAE |   Energy_proxy |   Energy_proxy_full |   J_PID |
|:----------------------------|---------:|--------:|---------------:|--------------------:|--------:|
| PID normal                  | 12.7357  | 1.2777  |        0.42077 |             0.42077 | 3.5     |
| Residual PID–TD3 predictive |  9.47073 | 1.1487  |        0.45201 |             0.78253 | 3.26928 |
| Learned semantic TD3        |  9.35375 | 1.14274 |        0.47649 |             0.82011 | 3.27937 |
| Uncertainty-aware authority |  9.0459  | 1.1381  |        0.50945 |             0.85992 | 3.29204 |

## Interprétation et limites

D et J doivent être lus conjointement ; J_PID est relatif au PID normal (3,5), le proxy n’est pas en kWh. La préparation active diffère entre PID normal et agents : voir `audit/preparation_control.csv`. TEST fermé. Simulation calibrée et non contrôle réel. Les questions non testées intégralement restent ouvertes.

Sources de reproduction : `notebooks/06_PID_Uncertainty-aware_semantic_forecasting.ipynb`, `results/06_chapter_evaluation.csv`, `architectures/NB06_architecture.svg`.


---

## Lecture scientifique — position dans le fil rouge

**Question scientifique.** L’incertitude prédictive permet-elle d’améliorer le contrôle et de rapprocher le learned semantic de l’oracle ?

**Gap hérité.** NB05 : un signal sémantique appris n’améliore pas systématiquement tous les critères.

**Hypothèse testée.** Filtrer une action dont le gain est peu robuste à la variation du modèle peut réduire les décisions nuisibles.

**Contribution de ce notebook.** Porte sur le quantile bas du gain et l’amplitude de variation entre cinq facteurs d’efficacité. Dans cette adaptation, elle filtre la proposition brute, non directement la sortie du MLP sémantique.

**Source de la problématique.** `06_PAPER1_NB06_uncertainty_aware_semantic_forecasting_diagnostic(3).ipynb`. La formulation est adaptée au protocole PID de Room D ; les performances synthétiques ne sont pas transférées. Voir le dossier de référence PI `fullpapercode/notebooks_synthetiques` pour les sources synthétiques et son extension NB11bis pour le cas Room D.

**Critère de lecture.** Examiner D et J conjointement, puis IAE, proxy énergétique (session et total) et IAVU. Un gain sur un seul axe ne démontre pas une domination.

## Lecture scientifique des résultats — référence historique

**Cadre de lecture commun.** Les chiffres cités ci-dessous sont ceux de l’archive REV3 (partition EVALUATION historique ; 226 épisodes, 27 jours, deux graines d’entraînement et trois graines de bruit). Ils sont des repères, non des résultats garantis d’un futur mode `TRAIN`. Le tableau exécuté dans le notebook fait foi pour un nouveau run. D = minutes hors de la bande 20–24 °C ; IAE = erreur absolue intégrée ; E = proxy de vanne (pas des kWh) ; IAVU = mobilité pondérée ; J_PID = coût relatif composite, 3,5 pour le PID normal. D n’est pas un terme direct de J. Simulation calibrée sur mesures Room D, non essai physique ; TEST indépendant fermé. L’audit de préparation est conservé, sans réintroduire le PID matched dans les méthodes principales. Les « gaps » ci-dessous sont des lacunes expérimentales de cette trajectoire, pas des affirmations de nouveauté bibliographique.

**Constat et interprétation.** Uncertainty-aware : 9,0459 min / J=3,2920, contre 9,3538 / 3,2794 pour le sémantique et 9,4707 / 3,2693 pour le brut. Confort meilleur mais coût plus élevé. Taux d’activation 18,87 % : la porte est effectivement sélective dans cette évaluation.

**Limites et portée de la réponse.** Les scénarios sont des stress tests, pas une distribution d’incertitude calibrée ; la question stricte learned semantic vs oracle sous incertitude reste partiellement traitée.

### Gap restant → notebook suivant

Mesurer les effets réalisés de l’information en boucle fermée, au-delà de sa confiance estimée.

**Suite :** [ NB07 — Diagnostic de l’information en boucle fermée ](../notebooks/07_PID_Closed-loop_information_value_diagnostics.ipynb) . Le notebook suivant traite ce gap, sans présumer qu’il est entièrement résolu.
