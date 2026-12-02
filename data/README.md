# Données préparées — Aalborg Room D

`mono_D.npz` : températures, 10 variables exogènes, demandes de vanne, prévisions causales à 6 pas, paramètres du modèle et normalisation. `episodes_D.csv` : dates, indices et partitions initiales. Pas 5 min, 12 pas de préparation + 12 pas évalués. TRAIN 951 épisodes / 99 jours ; CALIBRATION 216 / 26 jours ; EVALUATION historique 226 / 27 jours ; TEST 328 / 41 jours fermé. Les fichiers sont ceux de REV2, sans retraitement ni modification. Empreintes SHA-256 calculées sur les fichiers préparés, non les acquisitions brutes. L'acquisition brute et la citation primaire du dataset ne sont pas disponibles. Il s'agit de simulation calibrée, non d'un essai physique.

Pour exécuter le ZIP REV2 : les données sont à la racine de l'archive. Dans le dossier Drive organisé, copier les deux fichiers de `data/` à la racine locale ou utiliser le `physics_reference.py` adapté fourni à la racine Drive. Ne jamais utiliser TEST pour sélectionner les modèles.
