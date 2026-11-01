"""Backtest the overbooking policies and write the reports.

Policies are designed on `--period valid`. `--period test` is the final measure.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from noshow.data import RAW_DIR, SPLITS
from noshow.explain import explain_one, global_importance
from noshow.features import align_categories, build_features
from noshow.policy import build_nights, evaluate, summarise, tune_resale_share

REPORTS = Path("reports")
ARTIFACTS = Path("artifacts")
WALK_COSTS = (75.0, 150.0, 300.0)


def pressure_triage(results: pd.DataFrame, contract: pd.DataFrame) -> pd.DataFrame:
    """Where does the overbooking gain land, by the sell-out pressure forecast at J-7?"""
    pressure = contract.assign(stay_date=pd.to_datetime(contract["stay_date"]))[
        ["hotel_id", "stay_date", "sellout_pressure"]
    ]
    wide = results.pivot(index=["hotel_id", "stay_date"], columns="policy", values="revenue")
    walked = results[results["policy"] == "ml_with_scenarios"].set_index(["hotel_id", "stay_date"])
    frame = pressure.merge(
        (wide["ml_with_scenarios"] - wide["none"]).rename("gain").reset_index(),
        on=["hotel_id", "stay_date"],
    ).merge(walked["walked"].reset_index(), on=["hotel_id", "stay_date"])
    frame["bucket"] = pd.cut(
        frame["sellout_pressure"],
        bins=[0, 0.8, 0.95, 2],
        labels=["moins de 80 %", "80 à 95 %", "95 % et plus"],
    )
    table = frame.groupby("bucket", observed=True).agg(
        nights=("gain", "size"), gain=("gain", "sum"), walked=("walked", "sum")
    )
    table["share_of_nights_pct"] = 100 * table["nights"] / table["nights"].sum()
    table["share_of_gain_pct"] = 100 * table["gain"] / table["gain"].sum()
    return table.reset_index()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    default_contract = RAW_DIR / "demand_forecast_rolling.parquet"
    parser.add_argument("--contract", type=Path, default=default_contract)
    parser.add_argument("--period", choices=("valid", "test"), default="test")
    parser.add_argument("--tune", action="store_true", help="Calibrate the resale share.")
    args = parser.parse_args()

    bundle = joblib.load(ARTIFACTS / "model_group.joblib")
    model, calibrator, reference = bundle["model"], bundle["calibrator"], bundle["reference"]
    split = SPLITS["group"]
    start, end = (
        (split.train_end, split.valid_end)
        if args.period == "valid"
        else (split.valid_end, split.test_end)
    )

    bookings = pd.read_parquet(RAW_DIR / "bookings.parquet")
    hotels = pd.read_parquet(RAW_DIR / "hotels.parquet")
    bookings = bookings.merge(hotels[["hotel_id", "brand"]], on="hotel_id")
    bookings["hotel_type"] = bookings["brand"]
    arrival = pd.to_datetime(bookings["arrival_date"])

    # A stay can start before the period and still cover its first nights.
    margin = pd.Timestamp(start) - pd.Timedelta(days=10)
    period = bookings[(arrival > margin) & (arrival <= end)].reset_index(drop=True)
    X = align_categories(build_features(period), reference)
    p = calibrator.transform(np.asarray(model.predict_proba(X))[:, 1])

    # The average rate is what the hotel knows from the validation period.
    history = bookings[(arrival > split.train_end) & (arrival <= split.valid_end)]
    history = history[history["accepted"]]
    avg_rate = float((history["will_cancel"] | history["will_noshow"]).mean())

    contract = pd.read_parquet(args.contract)
    contract = contract[contract["hotel_id"].isin(hotels["hotel_id"])]
    stay = pd.to_datetime(contract["stay_date"])
    contract = contract[(stay > start) & (stay <= end)]
    nights = build_nights(period, hotels, contract, p)

    REPORTS.mkdir(exist_ok=True)
    if args.tune:
        if args.period != "valid":
            parser.error("--tune ne s'utilise que sur la période de validation")
        grid = tune_resale_share(nights, 150.0, avg_rate)
        grid.to_csv(REPORTS / "resale_share_tuning.csv", index=False)
        print(grid.round(3).to_string())
        return

    summaries = []
    for walk_cost in WALK_COSTS:
        results = evaluate(nights, walk_cost, avg_rate)
        summary = summarise(results)
        summary.insert(0, "walk_cost", walk_cost)
        summaries.append(summary)
        if walk_cost == 150.0:
            triage = pressure_triage(results, contract)
            triage.to_csv(REPORTS / f"pressure_triage_{args.period}.csv", index=False)
            print(triage.round(3).to_string())
    table = pd.concat(summaries, ignore_index=True)
    table.to_csv(REPORTS / f"policy_comparison_{args.period}.csv", index=False)

    if args.period == "test":
        sample = X.sample(min(5000, len(X)), random_state=42)
        global_importance(model, sample).to_csv(REPORTS / "shap_global.csv", index=False)
        risky = int(np.argmax(p))
        example = explain_one(model, X.iloc[[risky]])
        example.assign(cancel_probability=round(float(p[risky]), 3)).to_csv(
            REPORTS / "shap_example.csv", index=False
        )
    columns = ["walk_cost", "policy", "gain_vs_none_pct", "walked", "walk_rate_per_1000_guests",
               "extra_sold", "mean_k"]
    print(table[columns].round(3).to_string())


if __name__ == "__main__":
    main()
