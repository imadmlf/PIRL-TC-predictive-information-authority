# NB03 — Autorité adaptative

## Question scientifique source

> La branche prédictive à autorité adaptative peut-elle enfin battre basic tout en restant nettement plus stable que utility raw ?

Source : Notebook synthétique NB03. Question reprise de la trajectoire synthétique (formulation adaptée si nécessaire).

## Adaptation à Room D et critère

Comparer autorité adaptative et TD3 prédictif ; stabilité formelle et variantes calibrated/utility raw non reproduites.

# Adaptive predictive authority

## Question et approche
Le bénéfice local moyen $A=\frac15\sum_m[L_m(0)-L_m(a_f)]$ module le résidu par $\alpha=(0.25+0.75q)\sigma(5A)$, avec $q=\mathrm{clip}[0.7(20-\min\widehat T)_+,0,1]$. Cinq facteurs d'efficacité de la vanne : 0.5, 0.75, 1, 1.25, 1.5. Ici le minimum prédit remplace la température finale de l'implémentation source ; le coût prospectif inclut de faibles pénalités d'effort et mobilité.



## Résultats historiques (REV2)

| display                       |    D_min |     IAE |   Energy_proxy |   Energy_proxy_full |   J_PID |
|:------------------------------|---------:|--------:|---------------:|--------------------:|--------:|
| PID normal                    | 12.7357  | 1.2777  |        0.42077 |             0.42077 | 3.5     |
| Residual PID–TD3 predictive   |  9.47073 | 1.1487  |        0.45201 |             0.78253 | 3.26928 |
| Adaptive predictive authority |  8.87591 | 1.12388 |        0.58832 |             0.99516 | 3.34588 |
| Adaptive PID–TD3 gains        |  8.80372 | 1.12102 |        0.58858 |             0.99332 | 3.35626 |

## Interprétation et limites

D et J doivent être lus conjointement ; J_PID est relatif au PID normal (3,5), le proxy n’est pas en kWh. La préparation active diffère entre PID normal et agents : voir `audit/preparation_control.csv`. TEST fermé. Simulation calibrée et non contrôle réel. Les questions non testées intégralement restent ouvertes.

Sources de reproduction : `notebooks/03_PID_Adaptive_predictive_authority.ipynb`, `results/03_chapter_evaluation.csv`, `architectures/NB03_architecture.svg`.


---

## Lecture scientifique — position dans le fil rouge

**Question scientifique.** Peut-on rendre la correction prédictive sélective en fonction du risque et de son bénéfice local ?

**Gap hérité.** NB02 obtient des compromis différents entre confort et coût, sans gain systématique de la prévision brute.

**Hypothèse testée.** Une autorité variable, calculée sur des scénarios thermiques, peut éviter les corrections inadaptées.

**Contribution de ce notebook.** Combiner bénéfice prospectif et risque de froid dans un coefficient alpha borné ; cinq scénarios d’efficacité de vanne.

**Source de la problématique.** `03_adaptive_authority.ipynb ; 00b_compact_research_synthesis.ipynb`. La formulation est adaptée au protocole PID de Room D ; les performances synthétiques ne sont pas transférées. Voir le dossier de référence PI `fullpapercode/notebooks_synthetiques` pour les sources synthétiques et son extension NB11bis pour le cas Room D.

**Critère de lecture.** Examiner D et J conjointement, puis IAE, proxy énergétique (session et total) et IAVU. Un gain sur un seul axe ne démontre pas une domination.

## Lecture scientifique des résultats — référence historique

**Cadre de lecture commun.** Les chiffres cités ci-dessous sont ceux de l’archive REV3 (partition EVALUATION historique ; 226 épisodes, 27 jours, deux graines d’entraînement et trois graines de bruit). Ils sont des repères, non des résultats garantis d’un futur mode `TRAIN`. Le tableau exécuté dans le notebook fait foi pour un nouveau run. D = minutes hors de la bande 20–24 °C ; IAE = erreur absolue intégrée ; E = proxy de vanne (pas des kWh) ; IAVU = mobilité pondérée ; J_PID = coût relatif composite, 3,5 pour le PID normal. D n’est pas un terme direct de J. Simulation calibrée sur mesures Room D, non essai physique ; TEST indépendant fermé. L’audit de préparation est conservé, sans réintroduire le PID matched dans les méthodes principales. Les « gaps » ci-dessous sont des lacunes expérimentales de cette trajectoire, pas des affirmations de nouveauté bibliographique.

**Constat et interprétation.** Autorité adaptative : 8,8759 min / J=3,3459, contre 9,4707 / 3,2693 pour TD3 prédictif. Le confort s’améliore mais J augmente ; la mobilité passe de 8,6488 à 9,9281. L’activation rapportée est proche de 100 %, ce qui n’établit pas une vraie sélectivité.

**Limites et portée de la réponse.** Le mécanisme Room D adapte la version synthétique ; les variantes utility raw/calibrated et la stabilité formelle ne sont pas reproduites.

### Gap restant → notebook suivant

Le problème vient-il du contrôleur ou de la nature de l’information fournie ? Comparer prévision brute et oracle.

**Suite :** [ NB04 — Valeur de l’information et oracle sémantique ](../notebooks/04_PID_Information_value_-_oracle_semantic_benchmark.ipynb) . Le notebook suivant traite ce gap, sans présumer qu’il est entièrement résolu.
