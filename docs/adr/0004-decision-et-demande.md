# ADR 0004 : comment la demande entre dans la décision

## Contexte
L'optimiseur a besoin de savoir combien de réservations peuvent encore arriver. HotelForecast fournit, pour chaque nuit, une prévision de chambres vendues, ses quantiles et la demande refusée attendue.

## Options testées sur la validation
Gains sur le 1er semestre 2025, délogement à 150 €. Le surbooking fixe à 5 % sert de repère à +0,65 %.

| Option | Gain | Délogés | Verdict |
|---|---|---|---|
| Toutes les chambres libérées sont revendues | +0,40 % | 5 | trop prudent |
| Aucune chambre libérée n'est revendue | +0,12 % | 867 | trop agressif |
| Part de revente de 0,7 | +0,64 % | 153 | meilleur gain |
| Part de revente de 0,8 | +0,63 % | 74 | retenu |

La prévision ponctuelle a aussi été écartée : prendre la moyenne pour une certitude donne une courbe plate, donc k = 0, et fait rater les nuits où la demande dépasse la prévision.

## Décision
- Une part de revente de 0,8, calibrée sur la validation : gain quasi identique à 0,7 pour deux fois moins de délogés.
- Quatre scénarios de demande pondérés : p10, p50, p90 et demande forte.

## Conséquences
- Sur le test, les scénarios changent très peu la limite par rapport à une demande supposée illimitée. C'est cohérent avec la théorie : une limite ne coûte quelque chose que lorsqu'elle est atteinte, donc son niveau se décide pour le cas où la demande est forte.
- La valeur de HotelForecast se situe surtout ailleurs : il repère les nuits où la décision compte (voir `reports/pressure_triage_test.csv`).
