# REV3 — Notebooks exécutables et flexibles (Room D PID)

## Démarrage
Extraire le ZIP **entièrement**, ouvrir la racine dans VS Code/Jupyter, installer `pip install -r requirements.txt` puis choisir le kernel Python du projet. Ne télécharger que les `.ipynb` isolés ne suffit pas : ils importent les modules Python de la racine et utilisent les données préparées et les checkpoints. Le dossier Drive téléchargé intégralement est également utilisable : les modules Python sont à la racine et les données peuvent être dans `data/`. Le sous-dossier `research/` conserve les scripts historiques de REV2 ; les imports exécutables de REV3 sont à la racine.

Chaque chapitre (NB00, NB01–NB11, NB11bis), la synthèse NB00b et la comparaison PI/PID contiennent les cellules de configuration, construction/chargement des modèles, simulation réelle, calcul des métriques et graphiques Matplotlib. Le code `display(Image(...))` a été retiré. Les tableaux de la branche PID ne sont pas lus depuis les CSV de résultats : les données brutes de simulation proviennent de `Env.metrics()` et sont agrégées par jour dans `notebook_engine.summarize`.

```python
MODE = "LOAD_CHECKPOINT"  # ou "TRAIN"
UPDATES = 1800
SEEDS = (11, 23)
PARTITIONS = ("evaluation",)  # ajouter "calibration" pour les deux partitions
METHOD_LIST = METHODS[CHAPTER].copy()
experiment = ChapterExperiment(CHAPTER, mode=MODE, updates=UPDATES,
                               seeds=SEEDS, methods=METHOD_LIST)
summary = experiment.run(partitions=PARTITIONS)
```

- `LOAD_CHECKPOINT` : charge les poids sélectionnés dans `checkpoints/`, y compris les encodeurs et les têtes supervisées nécessaires. Simule les 226 épisodes historiques et 3 bruits pour chaque graine, sans entraînement. Le code compare ensuite les résultats aux valeurs gelées (option `VERIFY_REFERENCE`). La calibration peut également être rejouée. Les résultats PI historiques sont lus seulement dans le notebook de comparaison, à partir des tables archivées.
- `TRAIN` : entraîne de nouveaux modèles et leurs dépendances dans l'ordre nécessaire, sur TRAIN ; sélectionne les checkpoints RL sur CALIBRATION avec les fonctions de sélection d'origine ; évalue ensuite la demande. `UPDATES` règle le budget de mises à jour RL ; les prédicteurs et encodeurs utilisent leurs propres nombres d'époques du code d'origine. Toutes les variantes déterministes conservent leurs paramètres physiques ; le PID normal n'a aucun réseau à entraîner. NB09 construit AE/CSFR et les acteurs correspondants ; NB10/11 réentraînent les dépendances sémantiques et/ou hybrides nécessaires. Aucun ancien poids n'est écrasé.
- Chaque appel écrit dans un nouveau `runs/<chapitre>_<mode>_<timestamp>/results/` (métriques par épisode, par jour, synthèse et inventaire), et en mode TRAIN dans `runs/.../checkpoints/`. Les jeux `results/` et `checkpoints/` à la racine restent les références immuables. Pour examiner un nouvel entraînement, conserver son dossier `runs/`. Le mode TRAIN est un nouvel essai et n'est pas censé reproduire les anciens checkpoints bit à bit. N'utiliser qu'un chapitre par processus : les modules historiques partagent des variables globales.

## Sources et fonctions
| Fichier | Contenu |
|---|---|
| `physics_reference.py` | données et modèle thermique calibré |
| `train.py` | `Env`, demande PID, actionneur, `run_policy`, `train`, `train_semantic`, `train_head` |
| `td3.py` | classe TD3 |
| `extra_rl.py` | classes SAC/PPO et `fit` |
| `run_pid.py` | classes AE, CSFR, Hybrid, `representation`, `gate_run` |
| `enhancement.py` | `hold`, chargement agent TD3 |
| `notebook_engine.py` | interface `ChapterExperiment`, sélection des dépendances, agrégation, vérification et comparaison |
| `make_live_notebooks.py` | générateur des notebooks éditables (ne pas relancer si vous avez modifié vos notebooks) |

Les scripts `build.py` et `finalize.py` de REV2 sont conservés pour la traçabilité de l'ancienne archive, mais ne sont pas nécessaires à l'exécution des notebooks. Ils régénéraient auparavant des notebooks statiques ; ne pas les utiliser pour modifier REV3. Utiliser `make_live_notebooks.py` uniquement si vous souhaitez régénérer les cellules à partir du modèle.

## Contrôles de reproductibilité
Le coût interne est toujours normalisé au PID normal (J=3,5). La méthode matched reste audit uniquement. Les données préparées et les 38 checkpoints d'origine sont inchangés. Le TEST indépendant reste fermé. Le fichier `results/REV3_replay_verification.csv` compare les agrégats recalculés avec REV2 pour les 28 variantes sur CALIBRATION et EVALUATION, seuil absolu 1e-6 et relatif 1e-8 (petits écarts flottants possibles). Les scripts de vérification n'utilisent jamais les CSV gelés pour remplacer des résultats divergents. Le modèle reste une simulation calibrée et la préparation thermique différente est une limite du protocole historique. Les comparaisons avec PI restent descriptives, à dénominateur commun.

## Validation REV3
Les 15 notebooks ont été exécutés intégralement en mode LOAD_CHECKPOINT, sans erreur. Les 28 méthodes ont été rejouées sur CALIBRATION et EVALUATION. Le mode TRAIN a été testé avec un budget minimal sur TD3, SAC et PPO ; il ne s’agit pas d’une nouvelle campagne complète. Les 38 checkpoints et 59 fichiers de résultats de REV2 sont inchangés octet pour octet.


## REV4 — lecture scientifique
Chaque notebook comprend une question, une hypothèse, une contribution, une interprétation historique et un gap relié au suivant. [Fil rouge scientifique](FIL_ROUGE_SCIENTIFIQUE.md). Les cellules de code et leurs sorties, les résultats, les données et les checkpoints sont identiques à REV3 ; aucun entraînement supplémentaire.
