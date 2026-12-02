# Historique des améliorations

1. Optimisation conjointe des gains PID et protection du sous-ensemble TRAIN froid : grilles et sélection archivées, pas de supériorité démontrée du terme D.
2. Fresh PI-PID : apprentissage neuf ; branche conservée séparément dans PHDWORK/Comparaison PI-PID.
3. Enhancement V2 : 12 configurations du Hold, sélection TRAIN/CAL ; archive originale et CSV conservés.
4. Fullpaper1withPID : 18 nouveaux agents et 10 PID repris ; 38 checkpoints. REV2 : normalisation PID=3,5, préparation isolée dans audit ; aucun nouveau rejeu dans REV2.

Les résultats historiques ont des dénominateurs différents : ne pas fusionner les J directement. Les résultats officiels de la branche sont `results/ALL_METHODS_PID.csv`. Perspectives : fenêtre de contrôle identique, PID feedforward, validation indépendante après gel, pas d'objectif déclaré atteint sans preuve.
