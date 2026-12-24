# ADR 0005 : les features décrites une seconde fois, en SQL avec dbt

## Contexte
La matrice de features est construite en pandas. En production, ces calculs vivent plutôt dans l'entrepôt, près des données. Deux définitions d'une même variable finissent souvent par diverger sans que personne ne le voie.

## Options
- **Tout garder en pandas** : une seule définition, mais rien n'est réutilisable hors du modèle.
- **Tout migrer en SQL** : une seule définition aussi, mais l'API devrait interroger l'entrepôt pour scorer une réservation.
- **Les deux, avec un test d'égalité** entre la table dbt et la matrice pandas.

## Décision
La troisième option. Le projet dbt tourne sur DuckDB et lit les mêmes fichiers. Un test compare les deux tables ligne à ligne sur les deux jeux, découpage temporel compris.

La règle anti-fuite existe aussi des deux côtés : un test dbt échoue si une colonne interdite entre dans la table, et un test unitaire vérifie que seules les réservations encore actives à J-7 sont gardées.

## Conséquences
- Une différence entre SQL et pandas casse la CI.
- L'entraînement lit toujours pandas : la table dbt est une preuve d'équivalence et une base d'analyse, pas encore la source du modèle.
