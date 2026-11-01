# ADR 0003 : calibrer les probabilités

## Contexte
L'optimiseur additionne des probabilités individuelles pour obtenir la loi du nombre de présents. Un bon classement ne suffit pas : si les probabilités sont fausses, le niveau de surréservation l'est aussi.

## Options
- **Pas de calibration** : LightGBM peut être mal calibré, surtout après réglage.
- **Isotonique** : flexible, mais plus exposée au surapprentissage quand l'échantillon est petit.
- **Platt** : deux paramètres, plus rigide mais stable.

## Décision
Les deux méthodes sont comparées sur la fin de la période de validation, au score de Brier. La gagnante est réapprise sur toute la validation. Le test n'intervient jamais dans ce choix.

## Conséquences
- La méthode retenue est journalisée dans MLflow et dans `reports/metrics_*.json`.
- Le score de Brier et la courbe de calibration du test sont publiés à côté du ROC-AUC.
