"""Train the baseline and LightGBM, tune with Optuna, calibrate, log to MLflow."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import mlflow
import numpy as np
import optuna
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from noshow.calibrate import fit_best
from noshow.data import SPLITS, load_dataset, temporal_split
from noshow.features import CATEGORICAL, NUMERIC, align_categories, build_features

SEED = 42
ARTIFACTS = Path("artifacts")
REPORTS = Path("reports")


def scores(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
    }


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> pd.DataFrame:
    frame = pd.DataFrame({"y": y, "p": p})
    frame["bin"] = pd.qcut(frame["p"], bins, duplicates="drop")
    table = frame.groupby("bin", observed=True).agg(predicted=("p", "mean"), observed=("y", "mean"))
    return table.reset_index(drop=True)


def fit_baseline(X: pd.DataFrame, y: np.ndarray) -> Pipeline:
    encoder = ColumnTransformer(
        [
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]
    )
    return make_pipeline(encoder, LogisticRegression(max_iter=500, random_state=SEED)).fit(X, y)


def tune(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_valid: pd.DataFrame,
    y_valid: np.ndarray,
    trials: int,
) -> dict[str, Any]:
    """Tune on the temporal validation set, minimising the log-loss of the raw model."""

    def objective(trial: optuna.Trial) -> float:
        params = suggest(trial)
        model = lgb.LGBMClassifier(**params).fit(
            X_train, y_train, eval_X=X_valid, eval_y=y_valid, eval_metric="binary_logloss",
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        trial.set_user_attr("n_estimators", int(model.best_iteration_))
        return float(model.best_score_["valid_0"]["binary_logloss"])

    sampler = optuna.samplers.TPESampler(seed=SEED)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=trials)
    return {
        **study.best_params,
        **FIXED_PARAMS,
        "n_estimators": study.best_trial.user_attrs["n_estimators"],
    }


FIXED_PARAMS = {"random_state": SEED, "n_jobs": -1, "verbose": -1, "subsample_freq": 1}


def suggest(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "n_estimators": 800,
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 15, 127),
        "min_child_samples": trial.suggest_int("min_child_samples", 20, 200),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
        **FIXED_PARAMS,
    }


def run(dataset: str, trials: int, sample: int | None = None) -> dict[str, Any]:
    frame = load_dataset(dataset)
    train, valid, test = temporal_split(frame, SPLITS[dataset])
    if sample and len(train) > sample:
        train = train.sample(sample, random_state=SEED).sort_values("arrival_date")

    X_train = build_features(train)
    X_valid = align_categories(build_features(valid), X_train)
    X_test = align_categories(build_features(test), X_train)
    y_train = train["not_present"].to_numpy()
    y_valid = valid["not_present"].to_numpy()
    y_test = test["not_present"].to_numpy()

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(f"noshow-{dataset}")
    with mlflow.start_run():
        baseline = fit_baseline(X_train, y_train)
        params = tune(X_train, y_train, X_valid, y_valid, trials)
        model = lgb.LGBMClassifier(**params).fit(X_train, y_train)
        calibrator = fit_best(np.asarray(model.predict_proba(X_valid))[:, 1], y_valid)

        raw_test = np.asarray(model.predict_proba(X_test))[:, 1]
        calibrated = calibrator.transform(raw_test)
        results: dict[str, Any] = {
            "dataset": dataset,
            "rows": {"train": len(train), "valid": len(valid), "test": len(test)},
            "base_rate_test": float(y_test.mean()),
            "calibration_method": calibrator.method,
            "baseline_logistic": scores(y_test, baseline.predict_proba(X_test)[:, 1]),
            "lightgbm_raw": scores(y_test, raw_test),
            "lightgbm_calibrated": scores(y_test, calibrated),
        }
        mlflow.log_params({k: v for k, v in params.items() if k not in FIXED_PARAMS})
        mlflow.log_param("calibration", calibrator.method)
        for name in ("baseline_logistic", "lightgbm_raw", "lightgbm_calibrated"):
            mlflow.log_metrics({f"{name}_{k}": v for k, v in results[name].items()})

        REPORTS.mkdir(exist_ok=True)
        ARTIFACTS.mkdir(exist_ok=True)
        (REPORTS / f"metrics_{dataset}.json").write_text(json.dumps(results, indent=2))
        calibration_table(y_test, calibrated).to_csv(
            REPORTS / f"calibration_{dataset}.csv", index=False
        )
        joblib.dump(
            {"model": model, "calibrator": calibrator, "reference": X_train.head(2000)},
            ARTIFACTS / f"model_{dataset}.joblib",
        )
        mlflow.log_artifact(str(REPORTS / f"metrics_{dataset}.json"))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=sorted(SPLITS), default="group")
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--sample", type=int, default=None, help="Cap the training rows.")
    args = parser.parse_args()
    print(json.dumps(run(args.dataset, args.trials, args.sample), indent=2))


if __name__ == "__main__":
    main()
