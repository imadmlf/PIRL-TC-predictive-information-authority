# NB09 — CSFR

## Question scientifique source

> Un agent peut-il apprendre une représentation compacte du futur, suffisante pour le contrôle, au lieu de dépendre de variables sémantiques définies à la main ?

Source : Notebook synthétique NB09. Question reprise de la trajectoire synthétique (formulation adaptée si nécessaire).

## Adaptation à Room D et critère

Comparaison AE, CSFR, sémantique, forecast brut ; pas preuve de suffisance mathématique.

# Control-sufficient future representation

## Question et approche
Nouveau diagnostic Room D : autoencodeur de dimension latente 4, et CSFR supervisé sur gain VoI et classification $V>0$. AE : $\|F-\widehat F\|^2+10^{-4}\|z\|^2$. CSFR : $0.55\,\mathrm{Huber}(\widehat V,V_{std})+0.40\,\mathrm{BCE}(\widehat p,\mathbf1_{V>0})+0.05\|z\|^2$. La cible est issue des propositions des acteurs PID réactif et prédictif. Les latents sont gelés avant le nouvel entraînement TD3. Adaptation réelle simulée de la logique source, pas copie des performances synthétiques.



## Résultats historiques (REV2)

| display                     |    D_min |     IAE |   Energy_proxy |   Energy_proxy_full |   J_PID |
|:----------------------------|---------:|--------:|---------------:|--------------------:|--------:|
| PID normal                  | 12.7357  | 1.2777  |        0.42077 |             0.42077 | 3.5     |
| Residual PID–TD3 reactive   |  9.57496 | 1.15243 |        0.40874 |             0.72022 | 3.24957 |
| Residual PID–TD3 predictive |  9.47073 | 1.1487  |        0.45201 |             0.78253 | 3.26928 |
| Learned semantic TD3        |  9.35375 | 1.14274 |        0.47649 |             0.82011 | 3.27937 |
| AE latent residual TD3      |  9.7437  | 1.15937 |        0.35839 |             0.65265 | 3.23301 |
| CSFR latent residual TD3    |  8.8249  | 1.12115 |        0.60719 |             1.0242  | 3.35008 |
| CSFR–VoI                    |  9.16711 | 1.14108 |        0.49996 |             0.83273 | 3.29174 |

## Interprétation et limites

D et J doivent être lus conjointement ; J_PID est relatif au PID normal (3,5), le proxy n’est pas en kWh. La préparation active diffère entre PID normal et agents : voir `audit/preparation_control.csv`. TEST fermé. Simulation calibrée et non contrôle réel. Les questions non testées intégralement restent ouvertes.

Sources de reproduction : `notebooks/09_PID_Control-sufficient_future_representation.ipynb`, `results/09_chapter_evaluation.csv`, `architectures/NB09_architecture.svg`.


---

## Lecture scientifique — position dans le fil rouge

**Question scientifique.** Que faut-il apprendre du futur pour décider, plutôt que définir toutes les variables à la main ?

**Gap hérité.** NB08 suppose une représentation choisie à l’avance ; le signal VoI dépend des acteurs.

**Hypothèse testée.** Un latent orienté contrôle pourrait mieux conserver l’information décisionnelle qu’un latent reconstructif ou qu’une sémantique manuelle.

**Contribution de ce notebook.** AE reconstructif et CSFR supervisé par gain VoI et signe du gain ; latent de dimension 4 gelé puis TD3 ; CSFR–VoI.

**Source de la problématique.** `09_PAPER1_NB09_control_sufficient_future_representation_negative_diagnostic(3).ipynb`. La formulation est adaptée au protocole PID de Room D ; les performances synthétiques ne sont pas transférées. Voir le dossier de référence PI `fullpapercode/notebooks_synthetiques` pour les sources synthétiques et son extension NB11bis pour le cas Room D.

**Critère de lecture.** Examiner D et J conjointement, puis IAE, proxy énergétique (session et total) et IAVU. Un gain sur un seul axe ne démontre pas une domination.

## Lecture scientifique des résultats — référence historique

**Cadre de lecture commun.** Les chiffres cités ci-dessous sont ceux de l’archive REV3 (partition EVALUATION historique ; 226 épisodes, 27 jours, deux graines d’entraînement et trois graines de bruit). Ils sont des repères, non des résultats garantis d’un futur mode `TRAIN`. Le tableau exécuté dans le notebook fait foi pour un nouveau run. D = minutes hors de la bande 20–24 °C ; IAE = erreur absolue intégrée ; E = proxy de vanne (pas des kWh) ; IAVU = mobilité pondérée ; J_PID = coût relatif composite, 3,5 pour le PID normal. D n’est pas un terme direct de J. Simulation calibrée sur mesures Room D, non essai physique ; TEST indépendant fermé. L’audit de préparation est conservé, sans réintroduire le PID matched dans les méthodes principales. Les « gaps » ci-dessous sont des lacunes expérimentales de cette trajectoire, pas des affirmations de nouveauté bibliographique.

**Constat et interprétation.** AE : 9,7437 min / J=3,2330 ; CSFR : 8,8249 / 3,3501 ; CSFR–VoI : 9,1671 / 3,2917. CSFR améliore le confort par rapport à AE, mais coûte plus ; AE est meilleur sur J. La supervision VoI seule ne domine donc pas tous les axes.

**Limites et portée de la réponse.** La « suffisance » est une hypothèse empirique, non une preuve mathématique ; les cibles dépendent des acteurs, du modèle et du coût local. L’adaptation Room D ne reproduit pas la fonction de perte synthétique au détail près.

### Gap restant → notebook suivant

Conserver davantage de structure du futur tout en évaluant si une action physiquement utile existe.

**Suite :** [ NB10 — Représentation hybride et actionnabilité ](../notebooks/10_PID_Hybrid_representation_and_actionability.ipynb) . Le notebook suivant traite ce gap, sans présumer qu’il est entièrement résolu.
