# ADR 0001 : un split temporel, jamais aléatoire

## Contexte
Le modèle sert à décider sur des séjours futurs. Un split aléatoire entraînerait le modèle sur des réservations postérieures à celles qu'il prédit, et gonflerait ses scores.

## Options
- **Split aléatoire ou validation croisée classique** : simple, mais optimiste.
- **Split temporel sur la date d'arrivée** : entraînement, validation, puis test, dans l'ordre du temps.

## Décision
Split temporel, sur les deux jeux :

| Jeu | Entraînement | Validation | Test |
|---|---|---|---|
| Groupe fictif | jusqu'au 31/12/2024 | 1er semestre 2025 | 2e semestre 2025 |
| Jeu public | jusqu'au 31/12/2016 | jusqu'au 30/04/2017 | jusqu'au 31/08/2017 |

## Conséquences
- Le réglage Optuna, la calibration et le paramètre de revente sont choisis sur la validation.
- Aucun paramètre n'est réglé sur le test. Un premier passage a toutefois motivé la refonte de la politique de demande (voir ADR 0004 et la section « Limites » du README).
- Sur le jeu public, le test ne couvre que la fin de l'été 2017 : la saison y pèse sur le niveau moyen.
