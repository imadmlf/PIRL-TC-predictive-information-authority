# NB11bis — Refined Hybrid Hold

## Question scientifique source

> Le maintien prédictif permet-il de réduire le coût à confort comparable, et l’acteur RL est-il nécessaire ?

Source : Extension Room D NB11bis, question formulée à partir de son ablation (non synthétique).. Question reprise de la trajectoire synthétique (formulation adaptée si nécessaire).

## Adaptation à Room D et critère

Extension Room D, pas question issue du notebook synthétique : ablation avec/sans acteur.

# Refined hybrid predictive hold

## Question et approche
Extension PID : 12 demandes candidates, dont 9 sur l'intervalle admissible, demande PID plus résidu, demande PID et maintien. Sur six pas, coût $|T-22|+0.7(u/100)^2+5\,w_k|\Delta u|/15$ ; agrégation moyenne + 0.2 écart-type et pénalité 500 de violation relative au corridor PID. Softmax température .03 ; protection basse .8 °C ; marge .6 °C. Préparation ciblée $22+q$ avec risque thermique. Ablation en retirant l'acteur ; pas de garantie de sécurité.



## Résultats historiques (REV2)

| display                               |    D_min |     IAE |   Energy_proxy |   Energy_proxy_full |   J_PID |
|:--------------------------------------|---------:|--------:|---------------:|--------------------:|--------:|
| PID normal                            | 12.7357  | 1.2777  |        0.42077 |             0.42077 | 3.5     |
| Smooth future actionability           |  9.03639 | 1.13186 |        0.5373  |             0.9165  | 3.33151 |
| Learned smooth actionability          |  9.57496 | 1.15216 |        0.41028 |             0.72227 | 3.25112 |
| Refined predictive hold + TD3         |  8.80372 | 1.13241 |        0.5101  |             0.94384 | 3.2127  |
| Refined predictive hold without actor |  8.80372 | 1.1324  |        0.51003 |             0.94377 | 3.21262 |

## Interprétation et limites

D et J doivent être lus conjointement ; J_PID est relatif au PID normal (3,5), le proxy n’est pas en kWh. La préparation active diffère entre PID normal et agents : voir `audit/preparation_control.csv`. TEST fermé. Simulation calibrée et non contrôle réel. Les questions non testées intégralement restent ouvertes.

Sources de reproduction : `notebooks/11bis_PID_Refined_hybrid_predictive_hold.ipynb`, `results/11bis_chapter_evaluation.csv`, `architectures/NB11bis_architecture.svg`.


---

## Lecture scientifique — position dans le fil rouge

**Question scientifique.** Un maintien prédictif physique peut-il réduire le coût à confort comparable, et quelle valeur propre apporte l’acteur TD3 ?

**Gap hérité.** NB11 ne confirme pas la réduction de mobilité attendue du simple lissage.

**Hypothèse testée.** Optimiser une demande maintenue sur un horizon avec pénalité de mobilité, marge thermique et protection peut réduire J ; l’acteur peut éventuellement enrichir les candidats.

**Contribution de ce notebook.** 12 demandes candidates, horizon six pas, agrégation robuste et softmax ; protection thermique, préparation ciblée ; ablation avec/sans acteur.

**Source de la problématique.** `NB11bis.ipynb (extension Room D, hors série synthétique)`. La formulation est adaptée au protocole PID de Room D ; les performances synthétiques ne sont pas transférées. Voir le dossier de référence PI `fullpapercode/notebooks_synthetiques` pour les sources synthétiques et son extension NB11bis pour le cas Room D.

**Critère de lecture.** Examiner D et J conjointement, puis IAE, proxy énergétique (session et total) et IAVU. Un gain sur un seul axe ne démontre pas une domination.

## Lecture scientifique des résultats — référence historique

**Cadre de lecture commun.** Les chiffres cités ci-dessous sont ceux de l’archive REV3 (partition EVALUATION historique ; 226 épisodes, 27 jours, deux graines d’entraînement et trois graines de bruit). Ils sont des repères, non des résultats garantis d’un futur mode `TRAIN`. Le tableau exécuté dans le notebook fait foi pour un nouveau run. D = minutes hors de la bande 20–24 °C ; IAE = erreur absolue intégrée ; E = proxy de vanne (pas des kWh) ; IAVU = mobilité pondérée ; J_PID = coût relatif composite, 3,5 pour le PID normal. D n’est pas un terme direct de J. Simulation calibrée sur mesures Room D, non essai physique ; TEST indépendant fermé. L’audit de préparation est conservé, sans réintroduire le PID matched dans les méthodes principales. Les « gaps » ci-dessous sont des lacunes expérimentales de cette trajectoire, pas des affirmations de nouveauté bibliographique.

**Constat et interprétation.** Hold avec acteur : 8,8037 min / J=3,212699 / IAVU=1,9851 ; sans acteur : 8,8037 / 3,212619 / IAVU=1,9822. Le maintien réduit fortement la mobilité face au smooth (10,7521). L’acteur n’apporte pas de gain détectable ici. Le témoin de préparation atteint aussi 8,8037 min ; il faut distinguer amélioration de J et gain de confort attribuable à l’architecture.

**Limites et portée de la réponse.** Le minimum de confort observé n’est pas une borne théorique ; pas de garantie formelle. Proxy énergétique session et préparation totale doivent être lus ensemble ; validation indépendante et physique non réalisées.

### Gap restant → notebook suivant

Isoler l’effet de D, du protocole et du maintien par ablations à gains P/I identiques, fenêtres de contrôle identiques, et évaluation indépendante après gel.

**Suite :** [ Comparaison PI/PID et perspectives ](../comparison/PI_PID_comparison.ipynb) . Cette suite est un diagnostic comparatif, pas une validation physique ni une ablation causale complète.
