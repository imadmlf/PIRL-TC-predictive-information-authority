# Questions scientifiques — trajectoire synthétique vers Room D

## NB00 — Référence et protocole

> Quelle est la référence physique permettant de mesurer les gains ?

Adaptation / limite : PID normal seul ; J_PID=3,5. Préparation enregistrée vs contrôle actif : audit séparé.

## NB01 — Commande directe

> Peut-on utiliser un agent de reinforcement learning informé par la prédiction pour améliorer le contrôle thermique ?

Adaptation / limite : TD3 direct réactif/prédictif : diagnostic sans PID, confort et coût à comparer à la référence.

## NB02 — RL résiduel

> Une correction résiduelle informée par prédiction peut-elle améliorer le PID sans dégrader sa stabilité ?

Adaptation / limite : Comparer TD3, SAC, PPO réactifs/prédictifs et gains adaptatifs. Aucune preuve de stabilité.

## NB03 — Autorité adaptative

> La branche prédictive à autorité adaptative peut-elle enfin battre basic tout en restant nettement plus stable que utility raw ?

Adaptation / limite : Comparer autorité adaptative et TD3 prédictif ; stabilité formelle et variantes calibrated/utility raw non reproduites.

## NB04 — Oracle et sémantique

> Pourquoi la prédiction n’apporte-t-elle pas encore un avantage massif ?

Adaptation / limite : Oracle privilégié, grille et prévision brute ; durcissement synthétique et hiérarchie intégrale non reproduits.

## NB05 — Forecaster sémantique

> Un prédicteur sémantique appris peut-il approcher l’oracle et dépasser les prévisions brutes ?

Adaptation / limite : Comparer MLP sémantique, oracle et forecast brut ; benchmark hard distinct non reproduit.

## NB06 — Incertitude

> L’incertitude prédictive permet-elle de récupérer une partie de l’écart entre learned semantic et oracle semantic, surtout en benchmark hard ?

Adaptation / limite : Stress tests paramétriques et porte de décision ; incertitude probabiliste calibrée non démontrée.

## NB07 — Valeur en boucle fermée

> Quand, où, pourquoi et comment la prédiction aide-t-elle réellement un contrôleur RL résiduel déjà fort ?

Adaptation / limite : Comparer effets par jour et bootstrap apparié ; diagnostic complet des scénarios événementiels non établi.

## NB08 — VoI

> Comment un contrôleur RL résiduel peut-il apprendre à reconnaître les moments où l’information future possède une valeur décisionnelle positive ?

Adaptation / limite : VoI physique locale entre deux propositions, pas apprentissage exact de la VoI de la source.

## NB09 — CSFR

> Un agent peut-il apprendre une représentation compacte du futur, suffisante pour le contrôle, au lieu de dépendre de variables sémantiques définies à la main ?

Adaptation / limite : Comparaison AE, CSFR, sémantique, forecast brut ; pas preuve de suffisance mathématique.

## NB10 — Hybride et actionnabilité

> Le futur contient-il une opportunité d’action réelle ?

Adaptation / limite : Représentation hybride, gain par rapport à la correction nulle, grille ; faisabilité sur modèle seulement.

## NB11 — Smooth Actionability

> Une actionnabilité future lissée et conservatrice permet-elle d’exploiter les opportunités futures sans rendre la commande agressive ?

Adaptation / limite : Porte sigmoïde et tête apprise ; variante 65/35 historique non reproduite exactement.

## NB11bis — Refined Hybrid Hold

> Le maintien prédictif permet-il de réduire le coût à confort comparable, et l’acteur RL est-il nécessaire ?

Adaptation / limite : Extension Room D, pas question issue du notebook synthétique : ablation avec/sans acteur.

Les questions sont fondées sur les notebooks synthétiques NB00b et NB01–NB11 inspectés ; NB11bis est une extension Room D. Les résultats numériques synthétiques ne sont pas transférés.
