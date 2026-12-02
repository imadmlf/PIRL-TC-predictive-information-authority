# Contrôle de préparation (audit uniquement)
Ce témoin n'est pas une méthode de Paper 1. Il utilise le même PID et les mêmes gains que le PID normal, mais agit pendant la préparation de 60 min, comme les agents. Les données de l’audit sont extraites des journaux historiques, sans nouvelle simulation. `preparation_control.csv` donne les métriques par partition, normalisées au PID normal.

Sources de la correction : NB00b synthétique, section 1.1 ; NB11 synthétique, fonction relative_score. Le score interne du PID normal vaut 3.5. Les gains face au PID normal sont confondus avec la différence de fenêtre de commande.
