# NB11 — Smooth Actionability

## Question scientifique source

> Une actionnabilité future lissée et conservatrice permet-elle d’exploiter les opportunités futures sans rendre la commande agressive ?

Source : Notebook synthétique NB11. Question reprise de la trajectoire synthétique (formulation adaptée si nécessaire).

## Adaptation à Room D et critère

Porte sigmoïde et tête apprise ; variante 65/35 historique non reproduite exactement.

# Smooth future actionability

## Question et approche
Le lissage $a=a_f\sigma(5A)$ remplace un seuil binaire. La variante apprise réutilise la tête PID de la campagne neuve : $a=a_r+p\,g\,\mathrm{clip}(\tanh(a_c)-a_r,-0.35,0.35)$. Elle n'est pas une reproduction exacte de la tête discrète/continue 65/35 du notebook historique ; le lissage hybride utilise le nouvel acteur hybride.



## Résultats historiques (REV2)

| display                      |    D_min |     IAE |   Energy_proxy |   Energy_proxy_full |   J_PID |
|:-----------------------------|---------:|--------:|---------------:|--------------------:|--------:|
| PID normal                   | 12.7357  | 1.2777  |        0.42077 |             0.42077 | 3.5     |
| Residual PID–TD3 predictive  |  9.47073 | 1.1487  |        0.45201 |             0.78253 | 3.26928 |
| Future actionability         |  9.13815 | 1.14006 |        0.50525 |             0.84714 | 3.29057 |
| Smooth future actionability  |  9.03639 | 1.13186 |        0.5373  |             0.9165  | 3.33151 |
| Hybrid smooth actionability  |  8.90942 | 1.1264  |        0.56997 |             0.97059 | 3.33652 |
| Learned smooth actionability |  9.57496 | 1.15216 |        0.41028 |             0.72227 | 3.25112 |

## Interprétation et limites

D et J doivent être lus conjointement ; J_PID est relatif au PID normal (3,5), le proxy n’est pas en kWh. La préparation active diffère entre PID normal et agents : voir `audit/preparation_control.csv`. TEST fermé. Simulation calibrée et non contrôle réel. Les questions non testées intégralement restent ouvertes.

Sources de reproduction : `notebooks/11_PID_Smooth_future_actionability.ipynb`, `results/11_chapter_evaluation.csv`, `architectures/NB11_architecture.svg`.


---

## Lecture scientifique — position dans le fil rouge

**Question scientifique.** Une actionnabilité future lissée et conservatrice peut-elle exploiter les opportunités sans rendre la commande agressive ?

**Gap hérité.** NB10 montre que détecter une opportunité n’établit ni son utilité globale ni la douceur de la commande.

**Hypothèse testée.** Une autorité continue plutôt qu’un seuil dur pourrait réduire les changements brusques tout en préservant le confort.

**Contribution de ce notebook.** Porte sigmoïde, lissage hybride et tête apprise ; la version Room D ne reproduit pas exactement le softmin normalisé et la tête 65/35 synthétiques.

**Source de la problématique.** `11_PAPER1_NB11_smooth_future_actionability_limit_diagnostic(3).ipynb`. La formulation est adaptée au protocole PID de Room D ; les performances synthétiques ne sont pas transférées. Voir le dossier de référence PI `fullpapercode/notebooks_synthetiques` pour les sources synthétiques et son extension NB11bis pour le cas Room D.

**Critère de lecture.** Examiner D et J conjointement, puis IAE, proxy énergétique (session et total) et IAVU. Un gain sur un seul axe ne démontre pas une domination.

## Lecture scientifique des résultats — référence historique

**Cadre de lecture commun.** Les chiffres cités ci-dessous sont ceux de l’archive REV3 (partition EVALUATION historique ; 226 épisodes, 27 jours, deux graines d’entraînement et trois graines de bruit). Ils sont des repères, non des résultats garantis d’un futur mode `TRAIN`. Le tableau exécuté dans le notebook fait foi pour un nouveau run. D = minutes hors de la bande 20–24 °C ; IAE = erreur absolue intégrée ; E = proxy de vanne (pas des kWh) ; IAVU = mobilité pondérée ; J_PID = coût relatif composite, 3,5 pour le PID normal. D n’est pas un terme direct de J. Simulation calibrée sur mesures Room D, non essai physique ; TEST indépendant fermé. L’audit de préparation est conservé, sans réintroduire le PID matched dans les méthodes principales. Les « gaps » ci-dessous sont des lacunes expérimentales de cette trajectoire, pas des affirmations de nouveauté bibliographique.

**Constat et interprétation.** Future actionability : 9,1381 min / J=3,2906 / IAVU=8,3444 ; smooth : 9,0364 / 3,3315 / IAVU=10,7521. Le lissage améliore légèrement D mais accroît coût et mobilité. Learned smooth : 9,5750 / 3,2511 ; hybrid smooth : 8,9094 / 3,3365. Le bénéfice attendu du lissage sur la mobilité n’est pas confirmé dans cette adaptation.

**Limites et portée de la réponse.** Une sigmoïde lisse l’autorité, pas nécessairement la trajectoire de vanne en boucle fermée ; le résultat ne rejette pas la méthode synthétique complète.

### Gap restant → notebook suivant

Intégrer explicitement la mobilité, le maintien des demandes et les contraintes dans une optimisation prospective, puis ablater le RL.

**Suite :** [ NB11bis — Refined Hybrid Predictive Hold ](../notebooks/11bis_PID_Refined_hybrid_predictive_hold.ipynb) . Le notebook suivant traite ce gap, sans présumer qu’il est entièrement résolu.
