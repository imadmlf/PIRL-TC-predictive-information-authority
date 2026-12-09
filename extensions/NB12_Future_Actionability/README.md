# NB12 — Full Future & Actionability-Aware TD3

Consolidation locale de Paper 1 — Imad Maalouf. Deux notebooks utilisent exactement les mêmes données, modules et poids archivés. L'ancienne méthode TPAH–TD3 reste la référence et les deux extensions sont comparées au Refined Hold + TD3. Aucun changement sur GitHub, Drive ou dans les dossiers originaux. Les contrôleurs sans RL ne sont pas affichés ; les CSV historiques complets sont préservés pour la normalisation, l'audit et les analyses ultérieures.

## Démarrage

### Ordinateur (Windows, Linux, macOS)
1. Extraire **NB12_Future_Actionability_Complet.zip** dans un dossier dédié. Ne pas ouvrir seulement le notebook sans ses dépendances.
2. Dans un environnement Python (3.10–3.13 recommandé), `python -m pip install -r requirements.txt` et `python -m pip install jupyterlab`. PyTorch CPU suffit ; pour CUDA, installer la version PyTorch adaptée à la machine.
3. Lancer `jupyter lab` depuis le dossier extrait, ouvrir `NB12_Future_Actionability_Local.ipynb`, choisir le noyau de l'environnement puis Run All. Le mode par défaut REPORT affiche les résultats archivés, recalculés à partir des CSV.

### Colab
1. Ouvrir `NB12_Future_Actionability_Colab.ipynb` dans Colab. Activer un accélérateur GPU si disponible, surtout pour TRAIN.
2. Télécharger le ZIP complet dans la session Colab (via le panneau Fichiers ou l'invite d'import), puis renseigner ZIP_PATH si nécessaire. Par défaut REPLAY recharge les checkpoints et recalcule les benchmarks. REPORT est plus rapide ; TRAIN réentraîne les six acteurs supplémentaires.
3. Exécuter toutes les cellules. Les opérations se déroulent dans une copie temporaire isolée, sans montage automatique de Drive. Télécharger manuellement le ZIP de sortie pour conserver les nouveaux résultats après la fermeture de la session.

## Modes et reproductibilité

- `REPORT` : vérifie SHA-256, lit les poids et CSV archivés, reconstitue les tableaux, gains et figures. N'entraîne pas les réseaux et ne simule pas de nouvelles trajectoires.
- `REPLAY` : recharge les checkpoints originaux et des extensions, recalcule les benchmarks CAL/EVALUATION des deux campagnes, les bootstraps et résultats par graine. Compare les indicateurs numériques aux archives (atol=rtol=1e-6), et vérifie séparément le nombre de commandes modifiées. Une différence de seuil ou de matériel peut influer sur les décisions proches de la saturation. Le rapport de vérification est conservé.
- `TRAIN` : conserve le Transformer et les acteurs NB12 originaux figés ; réentraîne les 4 acteurs de la campagne 47 entrées (reward alignée et severity_priority) et les 2 de la campagne 137 entrées, avec les budgets originaux. Sélectionne les checkpoints sur CAL + sous-ensemble froid TRAIN. Recalcule ensuite les résultats. Un entraînement différent ou un autre matériel ne garantit pas les mêmes résultats. Les poids de l'archive sont intacts car l'exécution utilise une copie.
- Lors de cette consolidation, un REPLAY CPU complet des deux campagnes a été exécuté dans une copie indépendante : 22 contrôles numériques, écarts maximaux nuls, y compris J et le nombre de commandes modifiées. Preuve : `consolidated_results/validation_CPU_archive.csv` et `.log`. Pas d'ouverture du TEST de 328 épisodes. Le simulateur NumPy demeure CPU même sur Colab ; les réseaux utilisent CUDA lorsqu'elle est disponible. Les nouveaux poids archivés ont été entraînés sur CPU ; le Transformer et les deux premiers acteurs NB12 proviennent de Colab GPU. Le chemin CUDA est hérité, pas un nouvel entraînement GPU vérifié dans cette consolidation.

## Architecture et formulations

Pas physique 5 min, préparation 60 min, session évaluée 60 min. PID fixe Kp=800, Ki=5, Kd=0.5, filtre dérivé 30 min, consigne 22 °C, confort [20,24]. Vanne 0–100 %, limitation à 15 points par pas (interlock prioritaire, x8>0.5 : fermeture immédiate). Données Room D et simulateur calibré, non déploiement réel.

TPAH–TD3 original : 44 entrées (17 état, 20 résumés, 7 indicateurs thermiques), 2 actions normalisées. Le Transformer prolonge les six positions de prévision initiales de trois positions ; 9 positions nominales (45 min), première position égale à l'état exogène courant. L'autorité alpha=clip((T_min_Ridge60-21.2)/0.4,0,1). Les poids sont wE=0.7 exp(alpha*(log(1.5/0.7)+log(3)*aE)) et wM=5 exp(alpha*log(3)*aM). Lorsque T<20.9 ou alpha=0, le Hold revient à 30 min et aux poids historiques 0.7 et 5. Le Hold réoptimise la vanne toutes les 5 min, les actions d'adaptation sont réévaluées à chaque phase de 30 min. Préparation commune.

Actionability-Aware TD3 : second acteur, 47 entrées (44 + 2 actions NB12 + alpha), 2 actions. Action finale clip(a_NB12 + 0.75*a_RL,-1,1). Le second acteur n'ajoute pas une correction directe à la vanne : il module les poids de planification via l'action combinée. Le premier acteur demeure figé. Full Future TD3 utilise 137 entrées : [44, 2, 90, 1] ; les 90 valeurs sont les 9 x 10 prévisions standardisées (clip [-8,8]) et non les températures futures observées. L'architecture réseau des acteurs et critiques est MLP 96–96, TD3 (gamma=0.99, tau=0.005, policy delay 2, learning rate 3e-4, bruit cible 0.2 limité à ±0.5). Deux phases dans un épisode. Les 6 nouveaux acteurs ont chacun un checkpoint direct et un checkpoint critic-guided ; 12 fichiers, pas 12 agents indépendamment entraînés.

### Reward et replay

Le coût c d'une phase = IAE/IAE_PID,TRAIN + .25 E/E_PID,TRAIN + .25 M/M_PID,TRAIN. Les dénominateurs proviennent de TRAIN avec bruit 1701. Le simulateur exécute deux trajectoires contrefactuelles depuis le même état et les mêmes perturbations/bruits : acteur NB12 figé vs action combinée. Reward alignée = 100*(c_ref-c_RL) -20*[D_RL-D_ref]+/5 -20*[S_RL-S_ref]+. Variante severity_priority : ajoute -30*[V_RL-V_ref]+ +3*(V_ref-V_RL), V intégrale des degrés-heures hors confort. Les métriques de phase sont celles de stage() et peuvent utiliser des normalisations différentes de la métrique de session (notamment sécurité) ; elles ne sont pas une copie exacte de J. D est en minutes. Cette pénalité ne prouve pas une garantie de confort en boucle fermée.

Replay informatif : autorité >0.05 ET |reward|>1e-5 ; 128 transitions uniformes et 128 tirées du sous-ensemble informatif quand il existe, sinon 256 uniformes. C'est un proxy de l'actionnabilité, pas une mesure exacte de modification physique. L'exploration ajoute un bruit décroissant (plancher .12) et 15 % d'actions uniformes. Variante critic-guided : compare les intensités 0,.25,.5,1 de la correction, avec score min(Q1,Q2)-.25*|Q1-Q2|. Désaccord des critiques = heuristique, non incertitude calibrée. Les checkpoints direct/critic sont sélectionnés séparément. Les changements reward et replay sont combinés (pas d'identification individuelle de leur effet).

## Données et budgets

TRAIN 951 épisodes ; CAL 216 ; EVALUATION 226 sur 27 jours ; TEST fermé. Deux graines acteur (11,23) et trois bruits (1701,1702,1703), 1356 combinaisons pour chaque variante évaluée. Agrégation par jour puis moyenne des jours. Sélection lexicographique : nombre de cas D supérieur au NB12 de référence, puis J_CAL+J_TRAIN_froid. TRAIN_froid n'est pas une validation indépendante. Le benchmark est historique et consulté pendant le développement.

| Campagne | Dimension | Époques/acteur | Updates/acteur | Acteurs |
|---|---:|---:|---:|---:|
| Reward alignée | 47 | 4 | 1880 | 2 |
| Actionability-Aware | 47 | 4 | 1880 | 2 |
| Full Future | 137 | 8 | 5700 | 2 |

Total 18 920 mises à jour, 60 864 transitions de phases. Le budget différent interdit d'attribuer toute différence entre 47 et 137 entrées uniquement au futur complet. Tous les résultats principaux correspondent au mode direct. Les variantes par critiques et masquées sont conservées et présentées comme diagnostics.

## Résultats et lecture scientifique

| Méthode RL | D min | IAE | E | E totale | M | J |
|---|---:|---:|---:|---:|---:|---:|
| Refined Hold + TD3 | 8.803723 | 1.132407 | .510103 | .943837 | 1.985108 | 3.212699 |
| NB12 original | 8.803723 | 1.132894 | .493461 | .927195 | 2.291114 | 3.206790 |
| Actionability-Aware TD3 | 8.803723 | 1.133083 | .485912 | .919646 | 2.523118 | 3.205180 |
| Full Future TD3 | 8.803723 | 1.133194 | .484070 | .917805 | 2.608956 | 3.205182 |

Les deux extensions réduisent J de ~0.05 % par rapport au NB12 et ~0.234 % par rapport à Refined Hold + TD3. E session baisse respectivement de 1.53 % et 1.90 % vs NB12, mais M augmente de 10.13 % et 13.87 %. E est un proxy d'utilisation de la vanne, pas des kWh. L'IAE augmente légèrement. Aucune dégradation de D pour les 1356 cas vs NB12 dans les archives. Nombre de commandes physiquement différentes dans les comparaisons à même état initial de phase : 5043 et 4863 sur 16272 (31.0 % et 29.9 %) ; ce n'est pas un simple taux de corrections demandées. Le très faible écart J entre les deux méthodes ne permet pas de les départager pratiquement.

Bootstrap apparié descriptif sur 27 jours, 10000 tirages, conditionnel aux deux acteurs et au benchmark réutilisé. Actionability vs NB12 : [-.0033606,-.00051195]. Full Future vs NB12 : [-.00403979,+.00018117], incertain. Full Future vs ses entrées futures masquées : [-.00472572,-.00037383], favorable. Actionability vs ses entrées masquées : [+0.00016827,+0.00134503], défavorable. Le masquage ne désactive ni le premier TD3 prédictif ni le Hold et peut créer un décalage de distribution ; il n'est pas une politique réactive indépendante. Les résultats par graine sont indispensables. Aucune démonstration confirmatoire ou supérieure à l'ensemble des contrôleurs historiques.

## Arborescence

- `NB12_Future_Actionability_Local.ipynb` / `NB12_Future_Actionability_Colab.ipynb` : même analyse, méthodes d'exécution adaptées.
- `reward_td3.py`, `full_future_td3.py` : observation, reward, stage, ActiveReplay, action, fit, evaluate, benchmark.
- `hold_core.py`, `nb12_final.py`, `transformer_forecast.py`, `reference/` : référence, moteur, données Room D, contraintes et modèle physique, checkpoints historiques.
- `results/` : poids et résultats NB12 initiaux ; `reward_results/`, `full_future_results/` : checkpoints, logs, résultats par épisode/jour/graine, bootstrap ; `consolidated_results/` : tableaux comparatifs et vérifications.
- `nb12_compare.py`, `nb12_run.py`, `analyse_reward.py`, `analyse_full.py` : génération des rapports, exécution, analyse statistique.
- `MANIFEST_SHA256.txt` : intégrité des données, code et checkpoints. `README_experiment.md` : documentation d'origine préservée.

## Prochaine étape

D'abord reproduire sur Colab avec les poids existants. Puis entraîner les deux méthodes avec un budget identique et davantage de graines, réduire la mobilité avec un objectif contraint/pénalité adaptée et mesurer l'effet indépendant des prévisions complètes et du replay. Geler le protocole avant le TEST. Ne pas modifier le manuscrit ou la version officielle avant validation. Pour une publication, les comparateurs non-RL archivés devront être rapportés dans l'analyse d'attribution complète.
