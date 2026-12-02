# NB10 — Hybride et actionnabilité

## Question scientifique source

> Le futur contient-il une opportunité d’action réelle ?

Source : Notebook synthétique NB10. Question reprise de la trajectoire synthétique (formulation adaptée si nécessaire).

## Adaptation à Room D et critère

Représentation hybride, gain par rapport à la correction nulle, grille ; faisabilité sur modèle seulement.

# Hybrid representation and actionability

## Question et approche
Le latent hybride concatène 4 coordonnées CSFR et 6 descripteurs sémantiques. L'acteur TD3 hybride est nouvellement entraîné. Le filtre $a=a_f\mathbf1_{L(0)-L(a_f)>0}$ teste le bénéfice contre la correction nulle, et non seulement contre le réactif. La grille physique est un témoin non neuronal.



## Résultats historiques (REV2)

| display                     |    D_min |     IAE |   Energy_proxy |   Energy_proxy_full |   J_PID |
|:----------------------------|---------:|--------:|---------------:|--------------------:|--------:|
| PID normal                  | 12.7357  | 1.2777  |        0.42077 |             0.42077 | 3.5     |
| Residual PID–TD3 predictive |  9.47073 | 1.1487  |        0.45201 |             0.78253 | 3.26928 |
| Hybrid semantic–CSFR TD3    |  9.04255 | 1.13381 |        0.52604 |             0.90619 | 3.31208 |
| Future actionability        |  9.13815 | 1.14006 |        0.50525 |             0.84714 | 3.29057 |
| Hybrid actionability        |  8.88953 | 1.12759 |        0.5643  |             0.95038 | 3.32428 |
| Model-based action grid     |  9.51989 | 1.1607  |        0.39797 |             0.66111 | 3.2298  |

## Interprétation et limites

D et J doivent être lus conjointement ; J_PID est relatif au PID normal (3,5), le proxy n’est pas en kWh. La préparation active diffère entre PID normal et agents : voir `audit/preparation_control.csv`. TEST fermé. Simulation calibrée et non contrôle réel. Les questions non testées intégralement restent ouvertes.

Sources de reproduction : `notebooks/10_PID_Hybrid_representation_and_actionability.ipynb`, `results/10_chapter_evaluation.csv`, `architectures/NB10_architecture.svg`.


---

## Lecture scientifique — position dans le fil rouge

**Question scientifique.** Comment préserver et sélectionner l’information future, et existe-t-il une action utile réalisable maintenant ?

**Gap hérité.** NB09 révèle un compromis entre reconstruction, valeur décisionnelle et confort ; la VoI dépend de la politique évaluée.

**Hypothèse testée.** Combiner descripteurs sémantiques et latent CSFR, puis tester les gains de corrections réalisables, peut exploiter des opportunités négligées par la prévision brute.

**Contribution de ce notebook.** Concaténation de 4 latents et 6 descripteurs ; acteur hybride ; porte de gain contre correction nulle et grille physique. L’adaptation n’est pas le FAI appris exact de la source (qui compare à la politique réactive).

**Source de la problématique.** `10_PAPER1_NB10_hybrid_representation_and_actionability_final_diagnostic(3).ipynb`. La formulation est adaptée au protocole PID de Room D ; les performances synthétiques ne sont pas transférées. Voir le dossier de référence PI `fullpapercode/notebooks_synthetiques` pour les sources synthétiques et son extension NB11bis pour le cas Room D.

**Critère de lecture.** Examiner D et J conjointement, puis IAE, proxy énergétique (session et total) et IAVU. Un gain sur un seul axe ne démontre pas une domination.

## Lecture scientifique des résultats — référence historique

**Cadre de lecture commun.** Les chiffres cités ci-dessous sont ceux de l’archive REV3 (partition EVALUATION historique ; 226 épisodes, 27 jours, deux graines d’entraînement et trois graines de bruit). Ils sont des repères, non des résultats garantis d’un futur mode `TRAIN`. Le tableau exécuté dans le notebook fait foi pour un nouveau run. D = minutes hors de la bande 20–24 °C ; IAE = erreur absolue intégrée ; E = proxy de vanne (pas des kWh) ; IAVU = mobilité pondérée ; J_PID = coût relatif composite, 3,5 pour le PID normal. D n’est pas un terme direct de J. Simulation calibrée sur mesures Room D, non essai physique ; TEST indépendant fermé. L’audit de préparation est conservé, sans réintroduire le PID matched dans les méthodes principales. Les « gaps » ci-dessous sont des lacunes expérimentales de cette trajectoire, pas des affirmations de nouveauté bibliographique.

**Constat et interprétation.** Hybride : 9,0426 min / J=3,3121 ; hybrid actionability : 8,8895 / 3,3243 ; future actionability : 9,1381 / 3,2906 ; grille physique : 9,5199 / 3,2298. L’hybride filtré améliore D par rapport à l’hybride non filtré, mais pas J ; une grille non neuronale obtient un coût plus bas avec un confort moindre.

**Limites et portée de la réponse.** Une opportunité sous modèle n’est pas une faisabilité réelle garantie ; seuil binaire et grille discrète peuvent induire des variations brusques, sans démontrer qu’elles le font dans chaque épisode.

### Gap restant → notebook suivant

Rendre l’actionnabilité progressive et conservatrice, et vérifier son impact réel sur la mobilité de vanne.

**Suite :** [ NB11 — Smooth Future Actionability ](../notebooks/11_PID_Smooth_future_actionability.ipynb) . Le notebook suivant traite ce gap, sans présumer qu’il est entièrement résolu.
