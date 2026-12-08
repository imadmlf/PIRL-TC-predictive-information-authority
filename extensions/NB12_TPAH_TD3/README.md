# NB12 — TPAH–TD3
**Transformer-based Predictive Adaptive Hold with TD3**  
Imad Maalouf · ENSAM Meknès · Paper 1 / Predictive Information Authority

## Statut et provenance
Consolidation du run Google Colab `20261208_192542_982042`, le 8 décembre 2026. Les trois fichiers source du run et les checkpoints sont conservés octet pour octet. Données et moteur de référence du ZIP NB12 Colab original. Source Drive du run : https://drive.google.com/file/d/1TfoMHohUx0PQN2NUZpTGdF37IPdqDnk1/view. Aucun nouvel entraînement dans cette consolidation : replay CPU des poids CUDA, vérification numérique dans `results/replay_verification.csv`. Les anciens logs texte CPU et les tableaux exploratoires NB12–NB14 ne sont pas mêlés aux traces GPU ; le ZIP original reste dans Drive.

**Portée :** simulation calibrée sur mesures Room D, non déploiement physique. TRAIN 951 épisodes, CALIBRATION 216, EVALUATION historique 226 (27 jours), TEST fermé. Deux graines TD3 (11,23), trois graines de bruit (1701,1702,1703). La partition EVALUATION a été consultée au fil des campagnes ; aucune conclusion indépendante de généralisation.

## Architecture et fonctions
| Fichier / symbole | Rôle |
|---|---|
| `reference/train.py: Env, req, actuator, Replay` | PID, environnement, contraintes, tampon d'expérience |
| `reference/physics_reference.py: thermal` | dynamique calibrée |
| `reference/td3.py: TD3` | acteur, deux critiques, cibles, mise à jour retardée |
| `hold_core.py: TD3` | adaptation CPU/CUDA du réseau et des batchs |
| `hold_core.py: future, context` | extension Ridge, risque sans chauffage à 60 min |
| `hold_core.py: mh_hold, prepare` | Hold robuste, préparation commune de 60 min |
| `transformer_forecast.py: TailTransformer` | projection 10→32, 4 têtes, 1 couche, sortie 3×10 |
| `transformer_forecast.py: inputs, valid_ids, target, fit, cache` | 6 historiques + 6 prévisions; prolongement causal, apprentissage TRAIN |
| `nb12_final.py: observe` | 17 états + 20 résumés futurs + 7 descripteurs thermiques = 44 |
| `nb12_final.py: stage` | deux poids, décision par phase de 30 min, replanification physique tous les 5 min |
| `nb12_final.py: fit` | préapprentissage supervisé contrefactuel TRAIN, TD3 différentiel |
| `nb12_final.py: evaluate, run_benchmark` | ablations, agrégation journalière, métriques par épisode |

## Formulation
PID : Kp=800, Ki=5, Kd=0.5, filtre dérivé 30 min, consigne 22 °C, confort 20–24 °C. La vanne est bornée à [0,100], variation habituelle ±15 points par pas, fermeture forcée en cas d'ouverture de fenêtre selon le moteur. Le Transformer ne prévoit pas directement la température intérieure : il prolonge les 10 perturbations exogènes sur 3 pas au-delà des 6 pas disponibles. L'entrée est entièrement disponible à la décision.

L'acteur TD3 produit a_E,a_M ∈ [-1,1]. L'autorité alpha=clip((T_min^Ridge60−21.2)/0.4,0,1) provient d'une simulation sans chauffage sur 60 min utilisant Ridge, commune aux ablations. w_E=0.7 exp(alpha[ln(1.5/0.7)+a_E ln(3)]), w_M=5 exp(alpha a_M ln(3)). À chaque pas, si T≥20.9 et alpha>0, horizon 9 pas; sinon horizon 6, poids 0.7 et 5. La protection reste heuristique. TD3 ne commande pas directement la vanne.

Le Hold évalue 12 demandes (9 grille, PID dupliqué deux fois, maintien), trois scénarios d'efficacité (0.75,1,1.25). Coût par scénario : somme de |T−22| + w_E(u/100)^2 + w_M w_t |Δu|/15. Agrégation moyenne + 0.2 écart-type + 500×violation maximale du corridor PID; mélange softmax (température 0.03), protection froide. Le PID dupliqué est préservé pour reproduire le benchmark.

Récompense TD3 : r=20(c_ref−c_action)−5 max(D_action−D_ref,0), coûts d'étape normalisés selon contexte froid/chaud, référence a=(0,0) dans le même état. Le warm-start est supervisé sur une grille de neuf actions TRAIN. Le checkpoint minimise d'abord le nombre de violations supplémentaires sur CALIBRATION et le diagnostic froid TRAIN, puis la somme des coûts de ces deux ensembles. Ce dernier diagnostic n'est pas indépendant.

## Reproduction et Colab
1. Télécharger le ZIP complet et le notebook `NB12_TPAH_TD3.ipynb`.
2. Ouvrir le notebook dans Colab, activer un GPU si `TRAIN_GPU`, puis exécuter toutes les cellules. Le mode par défaut `REPLAY` utilise les poids GPU archivés (CPU accepté). Le mode `TRAIN_GPU` démarre un nouvel apprentissage (40 époques Transformer, 40 par acteur, 80 updates/batch). Les poids d'origine ne sont jamais écrasés : chaque exécution extrait une copie isolée. Si l'archive est déjà dans Drive, définir ZIP_PATH.
3. Les sorties sont enregistrées dans un nouveau dossier `MyDrive/NB12_GPU_runs/TPAH_...`, avec ZIP, journaux, checkpoints et métadonnées. Pour une exécution locale, extraire le ZIP et exécuter le notebook depuis le dossier extrait. Dépendances dans `requirements.txt`.
4. `results/` : résultats figés du run GPU ; `results/replay_verification.csv` : replay CPU indépendant de la consolidation. `SHA256SUMS.txt` permet de vérifier les poids, données et sources avant exécution. Les comparaisons historiques sont effectuées sur EVALUATION, non sur TEST.

## Résultats (EVALUATION, moyennes journalières)
| method                       |    D_min |     IAE |   Energy_proxy |   Energy_proxy_full |   IAVU_timeweighted |   J_PID |
|:-----------------------------|---------:|--------:|---------------:|--------------------:|--------------------:|--------:|
| Hold45_persistence           |  8.80372 | 1.13317 |       0.474718 |            0.908453 |             2.89041 | 3.20292 |
| Hold45_ridge                 |  8.80372 | 1.13317 |       0.474719 |            0.908453 |             2.89032 | 3.20292 |
| Hold45_transformer           |  8.80372 | 1.13317 |       0.474711 |            0.908446 |             2.89059 | 3.20292 |
| NB11bis_no_actor             |  8.80372 | 1.1324  |       0.510031 |            0.943766 |             1.9822  | 3.21262 |
| PID                          | 12.7357  | 1.2777  |       0.420769 |            0.420769 |            21.2639  | 3.5     |
| TD3_future_masked_diagnostic |  8.80372 | 1.13278 |       0.501357 |            0.935092 |             2.19099 | 3.21022 |
| Transformer_TD3              |  8.80372 | 1.13289 |       0.493461 |            0.927195 |             2.29111 | 3.20679 |

### Gains et interprétation
- TPAH–TD3 vs NB11bis sans acteur : J −0.181 %, énergie session −3.249 %, confort inchangé ; mobilité +15.58 %.
- TPAH–TD3 vs même acteur futur masqué : J −0.107 %, énergie session −1.58 %, confort inchangé. Le masque met à zéro les 27 entrées futures de l'acteur, mais le Hold et le risque restent prédictifs ; ce n'est pas un acteur réactif réentraîné.
- TPAH–TD3 vs Hold Transformer sans RL : mobilité −20.74 %, IAE −0.025 %, énergie +3.95 %, J +0.121 %. Pas de domination globale.
- Transformer vs Ridge : MAE normalisée −11.51 %, mais RMSE supérieur. La précision du Transformer ne démontre pas à elle seule un bénéfice de contrôle.
- 0 dégradation de D pour les 1356 combinaisons épisode–bruit–graine, pas une garantie formelle.
- `results/paired_bootstrap.csv` : bootstrap de 27 jours, 10000 tirages, mêmes jours pour toutes les méthodes et le dénominateur PID. Incertitude conditionnelle aux deux acteurs ; dépendance temporelle et sélection exploratoire limitent l'inférence.

## Checkpoints
`results/transformer.pt` (époque 34), `results/td3_11.pt` (30560 updates, époque 24), `results/td3_23.pt` (33120 updates, époque 26). Traces CSV jusqu'à 40 époques / 51040 updates par TD3. `extension.npz` contient les paramètres Ridge nécessaires au risque commun. Les deux anciens acteurs PID du dossier `reference/checkpoints` sont des dépendances de référence, pas les nouveaux acteurs.

## Figure pour l'article
`TPAH_TD3_architecture.pdf` : schéma vectoriel anglais. Proposition de légende : “Transformer-based predictive adaptive hold with TD3. The actor adapts energy and mobility weights; a model-based risk authority limits their influence before the constrained heating valve is applied.”

## Conclusion
Candidat consolidé pour NB12 ; ne pas revendiquer une supériorité générale de TD3. L'ablation avec futur masqué soutient la valeur des entrées futures pour l'acteur entraîné ; le Hold sans acteur minimise J. Une validation indépendante, un TD3 réactif réentraîné à budget égal et une comparaison avec PID à préparation identique sont nécessaires avant une affirmation causale plus forte.


## Distribution GitHub
Le notebook source est dans [`notebooks/12_PID_TPAH_TD3.ipynb`](../../notebooks/12_PID_TPAH_TD3.ipynb). Le dossier présent conserve les trois modules, les checkpoints GPU, les traces et les résultats. Pour reproduire à l'identique (y compris le moteur et les données d'origine), télécharger le [ZIP complet NB12](https://drive.google.com/file/d/1Wf5i1YQKe0slOq8SGTzDp5j6bRO1Pnyv/view) ou l'archive légère avec dépendances hors mono_D.npz depuis le [dossier Drive](https://drive.google.com/drive/folders/1tQj0gxXNanNofwZIlg8TqYPtztMKU8RM). Le ZIP complet est recommandé pour Colab; le dossier GitHub seul n'est pas autonome. Les résultats par épisode et le manifeste intégral sont inclus dans le ZIP complet. Aucun ancien notebook n'est remplacé.
