# ADR 0007 : noter en masse avec Spark, héberger sur Google Cloud

## Contexte
L'API note une réservation à la fois. Chaque nuit, il faut noter toutes celles à venir, hôtel par hôtel, pour alimenter la recommandation de surréservation.

## Options
- **Appeler l'API en boucle** : rien à écrire, mais lent, et l'API devient un point de passage obligé.
- **Réécrire le modèle en SQL ou en Scala** : rapide, mais deux versions du modèle à tenir d'accord.
- **Exécuter le même code pandas dans Spark**, partition par partition, avec `mapInPandas`.

## Décision
La troisième option, plus une description Terraform de l'hébergement sur Google Cloud : Cloud Run pour l'API et le job de surveillance, Cloud Storage pour les modèles, BigQuery pour les scores.

Un test compare les scores de Spark à ceux de pandas. À sa première exécution, il a trouvé un vrai défaut : une date lue comme un horodatage changeait de fuseau et reculait d'un jour. Chaque arrivée était notée au mauvais jour de la semaine, sans aucune erreur. Le calcul exige désormais une colonne de type date et refuse le reste.

## Conséquences
- Une seule définition des features et du modèle, à l'unité comme en masse.
- Au volume de ce projet, pandas suffirait. Spark montre comment passer à l'échelle, il n'accélère rien ici.
- Terraform est validé en CI, jamais appliqué.
