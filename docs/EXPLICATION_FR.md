# Guide : prévision de volatilité (GARCH, HAR, machine learning)

## En une phrase
Le projet compare plusieurs méthodes pour prévoir la volatilité de demain, avec un protocole d'évaluation qui interdit de « tricher » avec l'avenir.

## Le problème et son intérêt
La volatilité prévue sert à calculer la VaR, dimensionner les positions, fixer les prix d'options et gérer les risques. Il existe des dizaines de modèles ; la vraie question est : **lequel est réellement meilleur, et de manière statistiquement significative ?** Répondre rigoureusement demande une bonne méthodologie, bien plus que le choix du modèle.

## Les concepts, expliqués simplement
- **Variance réalisée (RV)** : mesure de la variance d'un jour, calculée à partir de données intrajournalières. Beaucoup plus précise que le rendement au carré.
- **GARCH(1,1)** : la variance de demain = une constante + une part du choc d'aujourd'hui + une part de la variance d'aujourd'hui.
- **HAR-RV** : régression linéaire de la variance de demain sur la variance d'hier, de la semaine et du mois. Simple, et très difficile à battre en pratique.
- **Effet de levier** : une baisse des prix augmente davantage la volatilité future qu'une hausse. Ajouté comme variable à HAR.
- **Gradient boosting** : modèle d'arbres de décision qui capte des effets non linéaires.
- **Walk-forward** : à chaque date on ré-estime le modèle uniquement avec le passé, puis on prévoit. C'est l'évaluation honnête. Un test unitaire vérifie qu'aucune information du futur n'entre.
- **QLIKE** : fonction de perte adaptée aux variances. Elle est peu sensible au bruit de la mesure de variance (Patton 2011), contrairement à l'erreur quadratique.
- **Test de Diebold-Mariano** : dit si la différence de précision entre deux modèles est statistiquement significative ou due au hasard.

## Comment lire les résultats
- HAR avec effet de levier (QLIKE 0,0517) et gradient boosting (0,0524) sont les meilleurs et significativement meilleurs que HAR simple.
- Le gradient boosting ne bat pas clairement le modèle linéaire : ici la complexité n'apporte presque rien.
- GARCH et EWMA sont bien moins bons, **mais attention** : ils n'utilisent que les rendements journaliers, alors que HAR utilise la variance réalisée, une information bien plus riche. L'écart reflète surtout cette différence d'information, pas la supériorité intrinsèque de HAR.
- Les résultats sont moyennés sur 10 marchés simulés, avec leur dispersion : un seul tirage pourrait tromper.

## Ce que ça démontre sur toi
Méthodologie d'évaluation rigoureuse (pas de fuite d'information, tests de significativité, plusieurs graines), un esprit critique sur les comparaisons, et l'usage raisonné du machine learning : il n'est pas toujours la meilleure réponse. C'est précisément ce que recherchent les postes stat/quant.

## Limites à connaître (et à dire en entretien)
Données simulées avec effet de levier et persistance fixés par le simulateur. Hyperparamètres du boosting non optimisés. Pas de données intrajournalières réelles. Pour une comparaison équitable, il faudrait donner les mêmes entrées à GARCH et à HAR.

## Questions d'entretien probables
- *Pourquoi ne pas évaluer sur un jeu de test mélangé aléatoirement ?* Les séries temporelles sont dépendantes ; mélanger fait fuiter le futur dans l'entraînement.
- *Pourquoi QLIKE plutôt que MSE ?* QLIKE est robuste à un proxy de variance bruité et ne laisse pas quelques jours extrêmes dominer.
- *Que teste Diebold-Mariano et pourquoi une variance de Newey-West ?* L'égalité de la perte moyenne ; les différences de pertes sont autocorrélées, donc l'écart-type naïf serait faux.
- *Le ML est-il utile ici ?* Il égale à peine un modèle linéaire bien conçu ; on le préfère s'il apporte un gain mesuré et significatif.

## Pour aller plus loin
Faire tourner le pipeline sur de vrais rendements, ajouter une variance réalisée calculée à partir de données intrajournalières, tester HAR et GARCH avec les mêmes entrées.
