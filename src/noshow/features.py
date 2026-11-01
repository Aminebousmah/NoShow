"""Feature matrix, computable at the decision date (J-7 before arrival)."""

from __future__ import annotations

import pandas as pd

from noshow.leakage import assert_no_leakage

NUMERIC = [
    "lead_time", "los", "adults", "children", "previous_cancellations",
    "previous_bookings_not_canceled", "total_of_special_requests", "required_car_parking_spaces",
    "adr", "is_repeated_guest", "arrival_month", "arrival_dow", "arrival_weekend",
]
CATEGORICAL = ["market_segment", "deposit_type", "customer_type", "hotel_type"]
FEATURES = NUMERIC + CATEGORICAL


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return the model matrix. Fails loudly if a forbidden column gets in."""
    arrival = pd.to_datetime(frame["arrival_date"])
    derived = frame.assign(
        arrival_month=arrival.dt.month,
        arrival_dow=arrival.dt.day_of_week,
        arrival_weekend=(arrival.dt.day_of_week >= 4).astype(int),
        is_repeated_guest=frame["is_repeated_guest"].astype(int),
    )
    matrix = derived[FEATURES].copy()
    assert_no_leakage(matrix.columns)
    for column in CATEGORICAL:
        matrix[column] = matrix[column].astype("category")
    return matrix


def align_categories(matrix: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Give scoring data the training categories, so that codes keep their meaning."""
    aligned = matrix.copy()
    for column in CATEGORICAL:
        aligned[column] = pd.Categorical(
            aligned[column], categories=reference[column].cat.categories
        )
    return aligned
