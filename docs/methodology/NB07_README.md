# NB07 — Valeur en boucle fermée

## Question scientifique source

> Quand, où, pourquoi et comment la prédiction aide-t-elle réellement un contrôleur RL résiduel déjà fort ?

Source : Notebook synthétique NB07. Question reprise de la trajectoire synthétique (formulation adaptée si nécessaire).

## Adaptation à Room D et critère

Comparer effets par jour et bootstrap apparié ; diagnostic complet des scénarios événementiels non établi.

# Closed-loop information value diagnostics

## Question et approche
La valeur locale $L(a_r)-L(a_f)$ ne garantit pas un meilleur coût réalisé. On compare les différences journalières appariées $D_{r,d}-D_{f,d}$, et rééchantillonne les 27 jours (5000 tirages), conditionnellement aux deux graines entraînées. Les épisodes et pas ne sont pas des répétitions indépendantes.



## Résultats historiques (REV2)

| display                     |    D_min |     IAE |   Energy_proxy |   Energy_proxy_full |   J_PID |
|:----------------------------|---------:|--------:|---------------:|--------------------:|--------:|
| PID normal                  | 12.7357  | 1.2777  |        0.42077 |             0.42077 | 3.5     |
| Residual PID–TD3 reactive   |  9.57496 | 1.15243 |        0.40874 |             0.72022 | 3.24957 |
| Residual PID–TD3 predictive |  9.47073 | 1.1487  |        0.45201 |             0.78253 | 3.26928 |
| VoI-guided residual TD3     |  9.52212 | 1.15887 |        0.40356 |             0.6738  | 3.2419  |

## Interprétation et limites

D et J doivent être lus conjointement ; J_PID est relatif au PID normal (3,5), le proxy n’est pas en kWh. La préparation active diffère entre PID normal et agents : voir `audit/preparation_control.csv`. TEST fermé. Simulation calibrée et non contrôle réel. Les questions non testées intégralement restent ouvertes.

Sources de reproduction : `notebooks/07_PID_Closed-loop_information_value_diagnostics.ipynb`, `results/07_chapter_evaluation.csv`, `architectures/NB07_architecture.svg`.


---

## Lecture scientifique — position dans le fil rouge

**Question scientifique.** Quand, où, pourquoi et comment la prédiction aide-t-elle réellement un RL résiduel déjà fort ?

**Gap hérité.** NB06 confirme qu’une règle de confiance ne suffit pas à prouver un bénéfice fermé.

**Hypothèse testée.** Une comparaison appariée par jour et une lecture conjointe de D, IAE, IAVU et J distinguent le bénéfice marginal du futur.

**Contribution de ce notebook.** Diagnostic, pas nouvelle architecture : comparaison réactif/prédictif/VoI, bootstrap sur jours. La variante VoI est aussi montrée ici rétrospectivement pour préparer NB08.

**Source de la problématique.** `07_PAPER1_NB07_closed_loop_information_value_diagnostics(3).ipynb`. La formulation est adaptée au protocole PID de Room D ; les performances synthétiques ne sont pas transférées. Voir le dossier de référence PI `fullpapercode/notebooks_synthetiques` pour les sources synthétiques et son extension NB11bis pour le cas Room D.

**Critère de lecture.** Examiner D et J conjointement, puis IAE, proxy énergétique (session et total) et IAVU. Un gain sur un seul axe ne démontre pas une domination.

## Lecture scientifique des résultats — référence historique

**Cadre de lecture commun.** Les chiffres cités ci-dessous sont ceux de l’archive REV3 (partition EVALUATION historique ; 226 épisodes, 27 jours, deux graines d’entraînement et trois graines de bruit). Ils sont des repères, non des résultats garantis d’un futur mode `TRAIN`. Le tableau exécuté dans le notebook fait foi pour un nouveau run. D = minutes hors de la bande 20–24 °C ; IAE = erreur absolue intégrée ; E = proxy de vanne (pas des kWh) ; IAVU = mobilité pondérée ; J_PID = coût relatif composite, 3,5 pour le PID normal. D n’est pas un terme direct de J. Simulation calibrée sur mesures Room D, non essai physique ; TEST indépendant fermé. L’audit de préparation est conservé, sans réintroduire le PID matched dans les méthodes principales. Les « gaps » ci-dessous sont des lacunes expérimentales de cette trajectoire, pas des affirmations de nouveauté bibliographique.

**Constat et interprétation.** Réactif : 9,5750 min / J=3,2496 ; prédictif : 9,4707 / 3,2693. Gain D apparié moyen de 0,1042 min (intervalle bootstrap exploratoire 95 % [0,0270 ; 0,1894] vs réactif), mais J se dégrade. VoI : 9,5221 / 3,2419 ; son gain D contre réactif est 0,0528 min, intervalle [-0,0883 ; 0,2098].

**Limites et portée de la réponse.** Bootstrap conditionnel aux politiques et 27 jours historiques ; deux graines ne suffisent pas à établir une robustesse générale. Les diagnostics événementiels exhaustifs de la source restent à réaliser.

### Gap restant → notebook suivant

Transformer le diagnostic d’utilité en règle d’autorité de l’information future.

**Suite :** [ NB08 — Value of Information — gouverner le futur ](../notebooks/08_PID_VoI-guided_residual_reinforcement_learning.ipynb) . Le notebook suivant traite ce gap, sans présumer qu’il est entièrement résolu.
