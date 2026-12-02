# Fil rouge scientifique — PIRL-TC Paper 1 with PID (REV4)

**Problématique centrale :** sous quelles conditions une information future mérite-t-elle de changer la commande d’un PID, et comment exploiter une opportunité réalisable sans détériorer le confort ou le coût ?

**Cadre de lecture commun.** Les chiffres cités ci-dessous sont ceux de l’archive REV3 (partition EVALUATION historique ; 226 épisodes, 27 jours, deux graines d’entraînement et trois graines de bruit). Ils sont des repères, non des résultats garantis d’un futur mode `TRAIN`. Le tableau exécuté dans le notebook fait foi pour un nouveau run. D = minutes hors de la bande 20–24 °C ; IAE = erreur absolue intégrée ; E = proxy de vanne (pas des kWh) ; IAVU = mobilité pondérée ; J_PID = coût relatif composite, 3,5 pour le PID normal. D n’est pas un terme direct de J. Simulation calibrée sur mesures Room D, non essai physique ; TEST indépendant fermé. L’audit de préparation est conservé, sans réintroduire le PID matched dans les méthodes principales. Les « gaps » ci-dessous sont des lacunes expérimentales de cette trajectoire, pas des affirmations de nouveauté bibliographique.

La progression ci-dessous est une chaîne d’hypothèses et de diagnostics, non une suite de victoires garanties. NB07 et NB08 partagent des variantes ; NB11bis est une extension Room D.

| Étape | Question | Gap transmis | Suite |
|---|---|---|---|
| [NB00](notebooks/00_PID_Protocol_and_PID_reference.ipynb) | Quelle référence physique et quel protocole rendent les gains comparables ? | Le PID présente des violations de confort ; faut-il confier directement la commande à un agent ou préserver la régulation physique ? | NB01 |
| [NB01](notebooks/01_PID_Negative_baseline_-_direct_TD3.ipynb) | Un agent RL informé par la prédiction peut-il améliorer la commande thermique sans loi PID ? | Conserver l’expertise du PID et ne laisser au RL que la correction qu’il sait apprendre. | NB02 |
| [NB02](notebooks/02_PID_Residual_PID-TD3.ipynb) | Une correction résiduelle RL améliore-t-elle le PID et la prévision apporte-t-elle un gain marginal ? | Une prévision brute n’est pas toujours utile : faut-il moduler l’autorité de sa correction ? | NB03 |
| [NB03](notebooks/03_PID_Adaptive_predictive_authority.ipynb) | Peut-on rendre la correction prédictive sélective en fonction du risque et de son bénéfice local ? | Le problème vient-il du contrôleur ou de la nature de l’information fournie ? Comparer prévision brute et oracle. | NB04 |
| [NB04](notebooks/04_PID_Information_value_-_oracle_semantic_benchmark.ipynb) | Pourquoi la prédiction n’apporte-t-elle pas un avantage massif ? | Comment obtenir des descripteurs utiles à partir d’informations disponibles causalement ? | NB05 |
| [NB05](notebooks/05_PID_Learnable_semantic_forecaster.ipynb) | Un prédicteur sémantique appris peut-il approcher l’oracle et dépasser les prévisions brutes ? | Introduire la fiabilité du signal futur dans la décision, plutôt que supposer chaque prédiction fiable. | NB06 |
| [NB06](notebooks/06_PID_Uncertainty-aware_semantic_forecasting.ipynb) | L’incertitude prédictive permet-elle d’améliorer le contrôle et de rapprocher le learned semantic de l’oracle ? | Mesurer les effets réalisés de l’information en boucle fermée, au-delà de sa confiance estimée. | NB07 |
| [NB07](notebooks/07_PID_Closed-loop_information_value_diagnostics.ipynb) | Quand, où, pourquoi et comment la prédiction aide-t-elle réellement un RL résiduel déjà fort ? | Transformer le diagnostic d’utilité en règle d’autorité de l’information future. | NB08 |
| [NB08](notebooks/08_PID_VoI-guided_residual_reinforcement_learning.ipynb) | Quand l’information future mérite-t-elle de modifier l’action réactive ? | Apprendre non seulement quand utiliser le futur, mais quelle information du futur préserver. | NB09 |
| [NB09](notebooks/09_PID_Control-sufficient_future_representation.ipynb) | Que faut-il apprendre du futur pour décider, plutôt que définir toutes les variables à la main ? | Conserver davantage de structure du futur tout en évaluant si une action physiquement utile existe. | NB10 |
| [NB10](notebooks/10_PID_Hybrid_representation_and_actionability.ipynb) | Comment préserver et sélectionner l’information future, et existe-t-il une action utile réalisable maintenant ? | Rendre l’actionnabilité progressive et conservatrice, et vérifier son impact réel sur la mobilité de vanne. | NB11 |
| [NB11](notebooks/11_PID_Smooth_future_actionability.ipynb) | Une actionnabilité future lissée et conservatrice peut-elle exploiter les opportunités sans rendre la commande agressive ? | Intégrer explicitement la mobilité, le maintien des demandes et les contraintes dans une optimisation prospective, puis ablater le RL. | NB11bis |
| [NB11bis](notebooks/11bis_PID_Refined_hybrid_predictive_hold.ipynb) | Un maintien prédictif physique peut-il réduire le coût à confort comparable, et quelle valeur propre apporte l’acteur TD3 ? | Isoler l’effet de D, du protocole et du maintien par ablations à gains P/I identiques, fenêtres de contrôle identiques, et évaluation indépendante après gel. | Comparaison |

## Synthèse critique

Le RL direct diminue J en sacrifiant le confort ; le résidu restaure un compromis, mais la prévision brute ne domine pas. La sémantique, la confiance et la VoI organisent l’usage du futur ; AE, CSFR et l’hybride révèlent des arbitrages. Le simple lissage n’abaisse pas la mobilité dans cette adaptation. Le maintien prédictif abaisse fortement J et IAVU ; l’ablation avec/sans acteur indique que le gain propre de TD3 n’est pas démontré. La préparation explique une partie importante du gain D face au PID normal.

## Priorités ouvertes

- Comparaison avec des fenêtres de commande identiques (préparation et session) ; inclure le proxy complet.
- Ablation PI/PID à gains P/I, entraînement, observations, budgets et graines identiques ; mesurer la contribution de D.
- Référence PID+feedforward ; reproduction stricte des composants synthétiques non transposés ; davantage de graines et diagnostics événementiels.
- Après gel des choix, TEST indépendant puis validation physique et modèle énergétique calibré.
