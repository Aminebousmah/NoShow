"""Drift monitoring: does the population the model scores still look like the one it learned from?

Two signals are kept apart on purpose. The population stability index (PSI) needs no outcome, so it
is available the same day. The calibration gap needs the outcome, so it comes weeks later, but it is
the one that says whether drift actually hurts.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

from noshow.data import RAW_DIR, SPLITS, load_dataset, temporal_split
from noshow.features import CATEGORICAL, FEATURES, align_categories, build_features

ARTIFACTS = Path("artifacts")
REPORTS = Path("reports")
WATCH, ALERT = 0.10, 0.25  # usual PSI thresholds
FLOOR = 1e-4
# The period under watch never covers the same months as the training years: this one always moves
CALENDAR = {"arrival_month"}


def _shares(values: pd.Series, edges: np.ndarray | None, levels: list[str] | None) -> np.ndarray:
    if levels is not None:
        # an unseen level is drift too: it gets its own bucket
        known = values.astype(object).where(values.isin(levels), "__other__")
        shares = known.value_counts(normalize=True).reindex([*levels, "__other__"], fill_value=0.0)
        return shares.to_numpy()
    assert edges is not None
    counts = np.histogram(np.clip(values.astype(float), edges[0], edges[-1]), bins=edges)[0]
    return counts / max(counts.sum(), 1)


def psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """Sum of (current - reference) x ln(current / reference) over the buckets."""
    if not pd.api.types.is_numeric_dtype(reference):  # booleans count as numbers
        levels = sorted(reference.dropna().astype(str).unique())
        ref, cur = reference.astype(str), current.astype(str)
        p, q = _shares(ref, None, levels), _shares(cur, None, levels)
    else:
        reference, current = reference.dropna().astype(float), current.dropna().astype(float)
        edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
        if len(edges) < 3:  # nearly constant: compare the exact values instead
            return psi(reference.astype(str), current.astype(str), bins)
        p, q = _shares(reference, edges, None), _shares(current, edges, None)
    p, q = np.clip(p, FLOOR, None), np.clip(q, FLOOR, None)
    return float(np.sum((q - p) * np.log(q / p)))


def status(value: float) -> str:
    return "alerte" if value >= ALERT else "à surveiller" if value >= WATCH else "stable"


def feature_drift(reference: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    rows = [{"feature": f, "psi": psi(reference[f], current[f])} for f in FEATURES]
    table = pd.DataFrame(rows).sort_values("psi", ascending=False, ignore_index=True)
    table["status"] = table["psi"].map(status)
    table.loc[table["feature"].isin(CALENDAR), "status"] = "calendrier"
    return table


def monthly_health(
    month: pd.Series, y: np.ndarray, p: np.ndarray, reference_scores: np.ndarray
) -> pd.DataFrame:
    """Score drift next to what the model really got wrong, month by month."""
    frame = pd.DataFrame({"month": month.to_numpy(), "y": y, "p": p})
    reference = pd.Series(reference_scores)
    rows = []
    for name, group in frame.groupby("month"):
        rows.append(
            {
                "month": name,
                "bookings": len(group),
                "score_psi": psi(reference, group["p"]),
                "predicted_rate": group["p"].mean(),
                "observed_rate": group["y"].mean(),
                "calibration_gap": group["p"].mean() - group["y"].mean(),
                "brier": brier_score_loss(group["y"], group["p"]),
            }
        )
    return pd.DataFrame(rows)


def run(dataset: str, root: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """`root` holds models/, raw/ and reports/, as in the cloud bucket. Default: this repository."""
    models = root / "models" if root else ARTIFACTS
    reports = root / "reports" if root else REPORTS
    raw = root / "raw" if root else RAW_DIR
    bundle = joblib.load(models / f"model_{dataset}.joblib")
    train, valid, test = temporal_split(load_dataset(dataset, raw), SPLITS[dataset])
    X_train = build_features(train)
    X_valid, X_test = (align_categories(build_features(f), X_train) for f in (valid, test))
    # levels unknown to the training set became missing: count them as such
    for column in CATEGORICAL:
        X_test[column] = X_test[column].cat.add_categories("__missing__").fillna("__missing__")
    drift = feature_drift(X_train, X_test)

    def score(X: pd.DataFrame) -> np.ndarray:
        aligned = align_categories(X, bundle["reference"])
        return bundle["calibrator"].transform(bundle["model"].predict_proba(aligned)[:, 1])

    health = monthly_health(
        test["arrival_date"].dt.strftime("%Y-%m"),
        test["not_present"].to_numpy(),
        score(X_test),
        score(X_valid),
    )
    reports.mkdir(exist_ok=True)
    drift.round(4).to_csv(reports / f"drift_features_{dataset}.csv", index=False)
    health.round(4).to_csv(reports / f"drift_monthly_{dataset}.csv", index=False)
    return drift, health


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=sorted(SPLITS), default="group")
    parser.add_argument("--root", type=Path, default=None, help="Folder with models/ and raw/.")
    parser.add_argument("--fail-on-alert", action="store_true", help="Exit with 1 on an alert.")
    args = parser.parse_args()
    drift, health = run(args.dataset, args.root)
    print(drift.to_string(index=False))
    print(health.to_string(index=False))
    if args.fail_on_alert and (drift["status"] == "alerte").any():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
