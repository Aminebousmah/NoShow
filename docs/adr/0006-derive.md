# ADR 0006 : surveiller la population et la calibration séparément

## Contexte
Un modèle se dégrade en silence. L'issue d'une réservation n'est connue qu'à l'arrivée du client, donc l'erreur réelle se mesure avec des semaines de retard.

## Options
- **Attendre les issues** et suivre le Brier : fiable, mais tardif.
- **Suivre la distribution des variables** par le PSI : immédiat, mais une dérive ne dit pas si le modèle se trompe davantage.
- **Les deux**, affichés côte à côte et jamais fusionnés en une seule note.

## Décision
La troisième option. PSI par variable et sur le score, avec les seuils usuels de 0,10 et 0,25, puis écart de calibration et Brier par mois.

Le mois d'arrivée est mis à part : la période surveillée ne couvre jamais les mêmes mois que l'entraînement, il est donc toujours en « dérive ».

## Conséquences
Le jeu public montre pourquoi les deux signaux sont utiles. Le prix moyen y dérive nettement (PSI de 0,93, l'été étant plus cher), et le score aussi en août (0,34). Pourtant, l'écart de calibration reste entre 2 et 4 points. L'alerte demande de regarder, pas de réentraîner à l'aveugle.

Sur le groupe fictif, rien ne dérive. C'est attendu : le générateur garde les mêmes règles pendant toute la période.
