# NoShow

**+1,02 % de revenu net contre l'absence de surbooking et 33 % de clients délogés en moins qu'un surbooking fixe à 5 %, pour un revenu équivalent, rejoué sur 2 208 nuits d'un groupe hôtelier fictif.**

Décision sous incertitude, en deux étapes : estimer pour chaque réservation la probabilité calibrée qu'elle ne se présente pas, expliquer ce score, puis choisir nuit par nuit combien de chambres survendre, coût de délogement compris.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-4-02569B)
![SHAP](https://img.shields.io/badge/SHAP-explications-8A2BE2)
![dbt](https://img.shields.io/badge/dbt-DuckDB-FF694B?logo=dbt&logoColor=white)
![PySpark](https://img.shields.io/badge/PySpark-scoring-E25A1C?logo=apachespark&logoColor=white)
![Google Cloud](https://img.shields.io/badge/Google_Cloud-Terraform-4285F4?logo=googlecloud&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-suivi-0194E2?logo=mlflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-simulateur-FF4B4B?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

> **Données fictives pour la décision.** Le groupe hôtelier et ses réservations viennent du générateur de [HotelForecast](https://github.com/Aminebousmah/HotelForecast). Le classifieur est aussi évalué sur un jeu public de vrais hôtels, pour vérifier ses scores hors du monde simulé.

**Sommaire** : [Le duo HotelForecast + NoShow](#le-duo-hotelforecast--noshow) · [Résultats de la décision](#résultats-de-la-décision) · [Résultats du classifieur](#résultats-du-classifieur) · [Le modèle de surréservation](#le-modèle-de-surréservation) · [Démarrage](#démarrage) · [Comment c'est construit](#comment-cest-construit) · [Limites](#limites)

## Le duo HotelForecast + NoShow

| | HotelForecast | NoShow |
|---|---|---|
| **Question** | Combien de chambres par nuit ? | Qui va vraiment venir, et combien survendre ? |
| **Unité** | Hôtel × nuit | Réservation |
| **Méthode** | Séries temporelles, backtesting | Classification calibrée, optimisation |
| **Sortie** | Contrat de prévision | Limite de vente par nuit |

```mermaid
flowchart LR
    A["HotelForecast<br/>p10 / p50 / p90, demande refusée, ADR"] --> C["Optimiseur<br/>loi de Poisson-binomiale"]
    B["Réservations à J-7"] --> D["LightGBM calibré<br/>+ SHAP"]
    D -- "p(ne vient pas)" --> C
    C --> E["k* : chambres à survendre"]
```

**Ce que chaque projet apporte, mesuré sur le test.** Les nuits que HotelForecast juge sous tension, avec un p90 à au moins 95 % de la capacité, représentent 33 % des nuits, 82 % du gain et 188 des 189 délogements :

| Tension prévue à J-7 | Part des nuits | Part du gain | Délogés |
|---|---:|---:|---:|
| Moins de 80 % | 39 % | 2 % | 0 |
| 80 à 95 % | 29 % | 16 % | 1 |
| 95 % et plus | 33 % | 82 % | 188 |

## Résultats de la décision

Test sur le 2e semestre 2025 : 12 hôtels, 2 208 nuits. Le générateur conserve chaque demande refusée avec son issue latente, ce qui permet de rejouer ce qui se serait réellement passé sous chaque politique. Délogement à 150 € :

| Politique | Gain vs pas de surbooking | Clients délogés | Délogés / 1 000 clients |
|---|---:|---:|---:|
| Surbooking fixe à 5 % | +1,03 % | 281 | 1,71 |
| Score ML sans prévision | +1,01 % | 193 | 1,18 |
| Score ML + prévision ponctuelle | +0,67 % | 163 | 1,00 |
| Taux moyen + scénarios de demande | +1,02 % | 267 | 1,63 |
| **Score ML + scénarios de demande** | **+1,02 %** | **189** | **1,15** |

![Gain par politique](reports/figures/policy_gain.png)

Trois enseignements, y compris ceux qui ne vont pas dans le sens espéré :

1. **Le score ML ne gagne pas plus de revenu qu'une règle fixe.** Il obtient le même gain avec un tiers de délogements en moins. Son apport se mesure en clients qui gardent leur chambre.
2. **Prendre la prévision moyenne pour une certitude coûte cher.** C'est la moins bonne politique, à +0,67 %, parce qu'elle refuse de survendre les nuits où la demande dépasse la moyenne.
3. **Les scénarios de demande changent très peu la limite.** Une limite ne coûte rien tant qu'elle n'est pas atteinte, donc son niveau se décide pour le cas où la demande est forte. La prévision sert surtout à savoir quelles nuits méritent l'attention.

Le coût du délogement déplace l'arbitrage. Résultats complets dans `reports/policy_comparison_test.csv` :

| Délogement | Fixe 5 % : gain, délogés | Score ML + scénarios : gain, délogés |
|---|---:|---:|
| 75 € | +1,14 %, 281 | +1,16 %, 367 |
| 150 € | +1,03 %, 281 | +1,02 %, 189 |
| 300 € | +0,82 %, 281 | +0,79 %, 102 |

La politique ML s'ajuste au coût, alors que la règle fixe reste identique quel que soit le prix d'un client mécontent.

## Résultats du classifieur

| Test | ROC-AUC | PR-AUC | Brier | Taux de base |
|---|---:|---:|---:|---:|
| **Jeu public** : logistique | 0,802 | 0,775 | 0,171 | 40,5 % |
| **Jeu public** : LightGBM calibré | **0,822** | **0,785** | **0,169** | 40,5 % |
| **Groupe fictif** : logistique | 0,702 | 0,306 | 0,134 | 17,4 % |
| **Groupe fictif** : LightGBM calibré | 0,702 | 0,307 | 0,134 | 17,4 % |

Sur le groupe fictif, LightGBM n'apporte presque rien à la logistique, et c'est logique : le générateur calcule le risque d'annulation par une formule additive, que la logistique peut retrouver. Une partie du risque est volontairement cachée, ce qui plafonne le score. Le jeu public, lui, contient de vraies interactions, et LightGBM y prend l'avantage.

![Courbe de calibration](reports/figures/calibration.png)

### Pourquoi ce score ?

![Top SHAP](reports/figures/shap_global.png)

La réservation jugée la plus risquée du test, à 74 % de probabilité de ne pas venir :

| Variable | Valeur | Contribution (log-odds) |
|---|---|---:|
| Annulations passées | 2 | +1,30 |
| Type de dépôt | aucun | +0,48 |
| Délai de réservation | 12 jours | +0,32 |
| Segment | OTA | +0,30 |
| Demandes spéciales | 0 | +0,17 |

### Le modèle tient-il dans le temps ?

La surveillance compare ce que le modèle score à ce qu'il a appris, puis mesure s'il se trompe davantage. Sur le jeu public, de mai à août 2017 :

| Mois | Dérive du score (PSI) | Taux prédit | Taux observé | Écart |
|---|---:|---:|---:|---:|
| Mai | 0,13 | 40,0 % | 43,8 % | −3,8 pts |
| Juin | 0,09 | 41,4 % | 43,2 % | −1,8 pt |
| Juillet | 0,21 | 34,7 % | 37,3 % | −2,7 pts |
| Août | 0,34 | 34,3 % | 36,9 % | −2,6 pts |

Le prix moyen dérive fortement (PSI de 0,93) et le score passe en alerte en août, mais la calibration se dégrade peu. Le modèle sous-estime toutefois l'absence chaque mois. Les deux signaux restent séparés : une dérive demande de regarder, pas de réentraîner à l'aveugle ([ADR 0006](docs/adr/0006-derive.md)).

## Le modèle de surréservation

Pour une nuit donnée, le nombre de présents suit une loi de Poisson-binomiale, somme de Bernoulli(1 − pᵢ), calculée exactement :

```
Revenu(k) = ADR × E[min(présents, capacité)] − coût_délogement × E[max(présents − capacité, 0)]
```

On retient le k qui maximise ce revenu, moyenné sur quatre scénarios de demande. Un paramètre empirique, la part des annulations dont la chambre est revendue, a été calibré sur la validation ([ADR 0004](docs/adr/0004-decision-et-demande.md)). L'optimiseur est testé sur des cas analytiques : à probabilités égales, il retrouve le résultat d'une recherche exhaustive sur la loi binomiale.

![Revenu attendu selon k](reports/figures/revenue_curve.png)

## Démarrage

```bash
uv sync
make data      # télécharge les données et vérifie leurs checksums
make train     # entraînement, réglage Optuna, calibration, suivi MLflow
make decide    # rejoue les politiques sur validation puis test
make report    # régénère les figures
make monitor   # dérive et calibration, mois par mois
make features  # table de features en SQL, avec dbt
make score     # scoring par lot avec PySpark, Java 17 requis
```

Prérequis : `uv` et `make`. Les commandes lancées par `make` restent utilisables directement avec `uv run`.

```bash
uv run streamlit run app/streamlit_app.py
uv run uvicorn noshow.api:app --reload
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

API : `POST /predict` score une réservation et l'explique, `POST /overbooking` recommande un niveau et renvoie la courbe de revenu.

## Comment c'est construit

- **Anti-fuite.** `reservation_status`, `reservation_status_date`, `assigned_room_type`, `country` et les colonnes modifiées pendant la vie de la réservation sont exclues. Un garde-fou lève une erreur si l'une d'elles entre dans la matrice, et un test le vérifie.
- **Split temporel.** Le réglage, la calibration et la part de revente sont choisis sur la validation, jamais sur le test.
- **Deux définitions, un test.** Les features existent en pandas pour l'API et en SQL avec dbt pour l'entrepôt. Un test compare les deux tables ligne à ligne sur les deux jeux ([ADR 0005](docs/adr/0005-features-dbt.md)).
- **Du service au lot.** Le même modèle sert à l'unité par FastAPI et en masse par PySpark. Un test vérifie que les scores sont identiques. Il a révélé une date décalée d'un jour par un fuseau horaire, corrigée depuis ([ADR 0007](docs/adr/0007-spark-et-gcp.md)).
- **Le cloud.** `infra/gcp` décrit l'API sur Cloud Run, un job de surveillance chaque nuit, un bucket versionné pour les modèles et une table BigQuery pour les scores, avec un compte de service limité à ces ressources.
- **Un seul point de décision.** Tout est décidé à J-7 : le modèle ne voit que les réservations encore actives à cette date.

```
src/noshow/
  data.py         chargement, checksums, split temporel
  leakage.py      liste noire et garde-fou
  features.py     matrice de features
  train.py        logistique, LightGBM, Optuna, MLflow
  calibrate.py    isotonique ou Platt
  explain.py      SHAP global et par réservation
  overbooking.py  Poisson-binomiale et optimisation
  policy.py       rejeu contrefactuel des politiques
  monitor.py      dérive et calibration dans le temps
  spark_score.py  scoring par lot avec PySpark
  api.py          service FastAPI
dbt/              features en SQL, tests anti-fuite
infra/gcp/        Terraform : Cloud Run, BigQuery, Cloud Storage
app/              scoring et simulateur Streamlit
docs/adr/         décisions d'architecture
```

Décisions documentées : [split temporel](docs/adr/0001-split-temporel.md), [fuites](docs/adr/0002-fuites.md), [calibration](docs/adr/0003-calibration.md), [demande dans la décision](docs/adr/0004-decision-et-demande.md), [features dbt](docs/adr/0005-features-dbt.md), [dérive](docs/adr/0006-derive.md), [Spark et Google Cloud](docs/adr/0007-spark-et-gcp.md).

## Limites

- **Le gain en euros vient d'une simulation.** Le rejeu contrefactuel est propre, mais il hérite des hypothèses du générateur. Ce n'est pas une mesure sur un hôtel réel.
- **Test pas tout à fait vierge.** Un premier passage sur le test a montré qu'une prévision ponctuelle faisait pire qu'une règle fixe. La politique par scénarios a ensuite été conçue et réglée sur la validation seule, mais cette conception a été motivée par ce premier résultat.
- **Une nuit à la fois.** Un séjour de plusieurs nuits est évalué nuit par nuit : un délogement ne coûte rien aux nuits suivantes dans ce modèle.
- **Indépendance.** Les annulations sont supposées indépendantes. Une grève ou une tempête les rendrait corrélées, et le risque serait sous-estimé.
- **Jeu public.** Deux hôtels portugais de 2015 à 2017, sans prix concurrents.
- **Google Cloud jamais déployé.** La configuration Terraform est validée en CI, mais aucun projet n'est rattaché. Rien n'écrit encore dans la table BigQuery.
- **Coût du délogement.** Il est fixé à la main. Sa valeur réelle, réputation comprise, change la conclusion.

## Sources

Jeu public *Hotel Booking Demand* : Antonio, Almeida & Nunes (2019), *Data in Brief*, vol. 22, version diffusée par [TidyTuesday](https://github.com/rfordatascience/tidytuesday/tree/master/data/2020/2020-02-11).

## Licence

MIT
