# Full Paper 1 with PID — Aalborg Room D

**Branche indépendante, 28 novembre 2026.** Le régulateur de base est un PID avec action dérivée non nulle. Aucune politique de la branche PI n'est utilisée pour le contrôle ou l'apprentissage. Le dossier `comparison/` est isolé et contient uniquement des résultats historiques et des comparaisons descriptives. Les deux témoins TD3 directs de NB01 ne comportent aucun régulateur classique : ils sont conservés exclusivement pour mesurer l'intérêt de la structure résiduelle.

## Protocole et modèle

- Simulation calibrée Room D, données préparées `mono_D.npz`, `episodes_D.csv` ; acquisition brute et référence bibliographique du dataset non disponibles. Pas 5 min, préparation 60 min, session 60 min ; bande 20–24 °C, cible 22 °C.
- TRAIN 951 épisodes / 99 jours, CALIBRATION 216 / 26 jours, EVALUATION historique 226 / 27 jours, TEST indépendant 328 / 41 jours **non évalué**. Graines acteurs 11 et 23 ; bruits 1701, 1702, 1703. Le modèle à dix régresseurs est dans `physics_reference.py`. Ne pas assimiler à une validation sur bâtiment.
- PID fixé : Kp=800, Ki=5, Kd=0.5, filtre 30 min. Intégrale bornée ±10 °C·h, anti-windup conditionnel. Demande 0–100 %, variation ±15 points par pas, interverrouillage fenêtre. Dérivée filtrée de la mesure (pas de derivative kick lors du changement de consigne). PID normal : action de référence enregistrée durant la préparation ; PID matched : contrôle actif pendant la préparation.
- Résidu TD3 borné ±30 points avant actionneur. Récompense thermique commune : −5 indicatrice hors confort −0.55 distance bande −0.04 écart cible, avec faibles pénalités −0.025 (u/100)^2 −0.002 |Δu| et coût de préparation distinct. La sélection est lexicographique confort puis coût sur CALIBRATION (une graine de bruit), jamais sur TEST. Les checkpoints historiques PID de la précédente campagne Fresh PI-PID ont été entraînés avec une normalisation commune au PI pour sélectionner la meilleure itération ; les nouveaux checkpoints sont sélectionnés avec le PID normal. Les métriques finales sont recalculées sur toutes les méthodes.
- Coût final J_PID = IAE/IAE_PID + 0.25 E/E_PID + 0.25 M/M_PID + 2(1+S)/(1+S_PID). D en minutes, IAE en °C·h, E = Δt Σ (u/100)^2, M = Σ k Δt |Δu|, S = somme écarts à 18–32 °C. Agrégation par jour avant score. J_PID normal = 3.5. Le proxy ne représente pas des kWh. Le fichier `comparison/PI_PID_comparison.csv` recalcule les scores sur un dénominateur commun historique ; ne jamais comparer directement deux J calculés avec des dénominateurs différents.

## Organisation des notebooks

| Chapitre | Contribution et méthode |
|---|---|
| 00 | Protocole, PID classique — seule référence principale |
| 01 | Diagnostic négatif : TD3 direct réactif/prédictif, nouvel entraînement |
| 02 | RL résiduel réactif/prédictif et gains adaptatifs ; comparaison des algorithmes |
| 03 | Autorité adaptative prédictive : avantage robuste et urgence thermique |
| 04 | Oracle sémantique privilégié et grille de cinq corrections |
| 05 | Forecaster sémantique appris : deux MLP et acteur PID résiduel |
| 06 | Incertitude : quantile bas et amplitude des scénarios |
| 07 | Valeur locale vs performance réalisée ; bootstrap apparié par jour |
| 08 | VoI : acceptation de la proposition prédictive si bénéfice face au réactif |
| 09 | AE latent 4D et CSFR 4D supervisé sur gain/classe ; nouveaux encodeurs et acteurs |
| 10 | Hybride CSFR+sémantique, actionnabilité contre correction zéro, grille physique |
| 11 | Smooth Actionability sigmoïde, variante hybride, tête apprise |
| 11bis | Refined Hybrid Predictive Hold, avec et sans acteur, ablation |

Les notebooks ont des questions, équations, métriques, graphiques, résultats et liens vers les scripts. La simulation et l'apprentissage sont factorisés pour éviter de dupliquer le code. Ils affichent les résultats produits par les scripts ; ils ne déclenchent pas automatiquement les entraînements longs.

## Entraînements et reproductibilité

Python 3.11+, installer `pip install -r requirements.txt`. Exécuter depuis la racine :

```bash
python run_pid.py --seed 11 --updates 1800
python run_pid.py --seed 23 --updates 1800
python extra_rl.py --seed 11 --updates 1800
python extra_rl.py --seed 23 --updates 1800
python build.py
```

Les deux premières commandes réutilisent les dix acteurs PID de la campagne Fresh PI-PID (réactif, prédictif, oracle, sémantique, gains ; deux graines) et leurs prédicteurs/têtes exclusivement PID. Elles entraînent à neuf dix TD3 (direct réactif/prédictif, AE, CSFR et hybride) et quatre encodeurs supervisés. Pour repartir entièrement de zéro, utiliser `--fresh-core` ; cela réentraîne aussi les réseaux PID initiaux selon le nouveau dénominateur, et peut produire des résultats différents. Les journaux `train_PID_*.csv`, `representation_s*.csv` et `run_s*.log` documentent les apprentissages. Les agents sont choisis sur la calibration ; les checkpoints sélectionnés peuvent être antérieurs aux 1800 mises à jour. Les encodeurs sont entraînés sur 12288 exemples simulés TRAIN par graine et gelés avant l'apprentissage TD3. Aucun poids PI n'est chargé.

## Correspondance aux sources

Source : `PHDWORK/fullpapercode`, notebooks Room D 00–11 et extension NB11bis ; les notebooks synthétiques transmis fournissent la progression conceptuelle. Il s'agit d'une **adaptation** et non d'une reproduction bit à bit : coût prospectif commun enrichi, cinq scénarios, représentation moyenne/tendance des dix exogènes, oracle grid au coût commun, tête Smooth apprise continue (pas la tête 65/35 de la source). NB09 est nouveau sur Room D. NB11bis garde les paramètres historiques ; comparaison avec et sans acteur. Les anciens notebooks PI et résultats de `fullpapercode` restent intacts.

## Lecture scientifique et limites

Les données d'évaluation historique ont été consultées dans les travaux précédents. Les chiffres ne sont pas une généralisation indépendante. Les acteurs sont évalués avec deux graines : les intervalles bootstrap sont descriptifs, conditionnels aux acteurs. Une diminution de J peut masquer une dégradation de confort (D n'est pas un terme explicite de J). La chauffe seule ne peut refroidir lorsque la vanne est déjà fermée ; les violations peuvent être non actionnables. Les comparaisons PI/PID avec filtres différents sont descriptives, non des ablations isolées du gain D. Aucun résultat ne garantit stabilité, sécurité, économie électrique ou déploiement sur bâtiment. Le budget reste exploratoire. Les originaux historiques et la campagne d'ablation D restent dans le dossier distinct `Comparaison PI-PID`.

Huit agents SAC/PPO supplémentaires sont entraînés à neuf (2 algorithmes × 2 modes × 2 graines) ; les fichiers extra_episodes_s*.csv et les journaux documentent les 1800 mises à jour par agent. Comparaison à budget de mises à jour égal, pas à nombre d’interactions strictement égal.

## Résultats clés (évaluation historique)

| Méthode | D (min) | J_PID |
|---|---:|---:|
| PID normal | 12.735699 | 3.500000 |
| PID–SAC réactif | 8.954602 | 3.335331 |
| PID–CSFR | 8.824899 | 3.350084 |
| PID–hybride actionnabilité | 8.889530 | 3.324282 |
| PID–smooth actionability | 9.036392 | 3.331505 |
| PID–Refined Hold + TD3 | 8.803723 | 3.212699 |
| PID–Refined Hold sans acteur | 8.803723 | 3.212619 |

La comparaison interbranche (avec dénominateur commun) est documentée exclusivement dans `comparison/`. Le maintien prédictif conserve les mêmes minutes hors confort avec ou sans acteur, ce qui ne démontre pas une contribution propre de TD3. Le témoin de préparation conservé dans l'audit atteint la même durée hors confort ; le gain du maintien porte sur le coût à confort égal. Pour les deux nouvelles architectures directes, l'absence de chauffage presque totale réduit artificiellement J tout en dégradant D ; ne pas les retenir comme meilleurs contrôleurs.

**Contrôle de l'archive :** 28 variantes principales et un témoin de préparation archivé (29 variantes évaluées au total) (dont 2 témoins directs et 2 oracles privilégiés), 28 agents RL (18 nouveaux et 10 PID repris), 10 réseaux supervisés (4 nouveaux et 6 repris), 38 checkpoints. 11 notebooks NB01–NB11 + protocole NB00, synthèse NB00b, extension NB11bis et un notebook de comparaison séparé. `finalize.py` produit la comparaison historique et exécute les notebooks ; ajouter `nbclient` et `ipykernel` pour cette étape. Les nouveaux SAC/PPO sont limités aux variantes résiduelles du NB02 ; les modules ultérieurs utilisent TD3. Les variantes exactes SAC/PPO des filtres historiques, les trois coûts oracle distincts et la tête SmoothFuture 65/35 originale ne sont pas reproduits intégralement.


## Révision : alignement sur les notebooks synthétiques (28 novembre 2026)

Les notebooks synthétiques NB00b et NB04–NB11 transmis utilisent le PID classique comme référence ; NB11, fonction `relative_score`, donne explicitement les poids 1, 0.25, 0.25 et 2 et la régularisation de sécurité (1+S). Le PID normal vaut 3.5 dans chaque partition. Les notebooks principaux, le rapport, les figures et le CSV principal n’affichent plus le témoin `matched` comme méthode. Il reste dans les journaux bruts et dans `audit/preparation_control.csv` pour la traçabilité. Les scores de la branche PID sont `J_PID` ; la normalisation commune historique reste dans `comparison/` et n'est pas un score interne.

**Attention à l'interprétation :** le PID normal suit les demandes de vanne enregistrées pendant les 60 min de préparation, tandis que les agents contrôlent aussi cette période. Le témoin à disponibilité temporelle égale a D=8.803723 min et J_PID=3.351148. Le gain de confort face au PID normal ne peut donc pas être attribué uniquement au RL ou à l'actionnabilité. Pour isoler ces contributions avec le protocole synthétique, il faudrait une nouvelle campagne à fenêtre de commande identique pour tous les contrôleurs, avec sélection sur CALIBRATION et réentraînement adapté. Cette révision ne modifie ni les trajectoires, ni les poids, ni le protocole physique. Le TEST reste fermé.

## REV3 — Notebooks interactifs
Voir `README_LIVE_NOTEBOOKS.md` pour les deux modes `LOAD_CHECKPOINT` et `TRAIN`, le rejeu réel, la création dynamique des figures et la protection des références. Les anciens scripts de génération REV2 restent uniquement pour la traçabilité ; les notebooks REV3 se lancent directement. Les résultats numériques gelés de REV2 ne sont pas modifiés.

**REV3 :** [Guide des notebooks interactifs](README_LIVE_NOTEBOOKS.md). Les 15 notebooks reconstruisent les résultats depuis les modèles ; choix `MODE = "LOAD_CHECKPOINT"` ou `MODE = "TRAIN"`. Les 38 checkpoints et 59 fichiers de résultats historiques restent inchangés.


## REV4 — lecture scientifique
Chaque notebook comprend une question, une hypothèse, une contribution, une interprétation historique et un gap relié au suivant. [Fil rouge scientifique](FIL_ROUGE_SCIENTIFIQUE.md). Les cellules de code et leurs sorties, les résultats, les données et les checkpoints sont identiques à REV3 ; aucun entraînement supplémentaire.
