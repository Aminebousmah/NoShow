import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyspark")

import lightgbm as lgb

from noshow.calibrate import fit_best
from noshow.features import build_features
from noshow.spark_score import expected_arrivals, get_spark, score, score_pandas

SIZE = 3_000


@pytest.fixture(scope="module")
def bookings():
    rng = np.random.default_rng(1)
    return pd.DataFrame(
        {
            "reservation_id": np.arange(SIZE),
            "hotel_id": rng.choice(["H1", "H2"], SIZE),
            "arrival_date": rng.choice(pd.date_range("2025-01-01", periods=30), SIZE),
            "lead_time": rng.integers(7, 120, SIZE),
            "los": rng.integers(1, 6, SIZE),
            "adults": rng.integers(1, 4, SIZE),
            "children": rng.integers(0, 3, SIZE),
            "previous_cancellations": rng.integers(0, 3, SIZE),
            "previous_bookings_not_canceled": rng.integers(0, 3, SIZE),
            "total_of_special_requests": rng.integers(0, 3, SIZE),
            "required_car_parking_spaces": rng.integers(0, 2, SIZE),
            "adr": rng.uniform(50, 200, SIZE).round(2),
            "is_repeated_guest": rng.random(SIZE) < 0.1,
            "market_segment": rng.choice(["ota", "direct"], SIZE),
            "deposit_type": rng.choice(["none", "refundable"], SIZE),
            "customer_type": rng.choice(["transient", "group"], SIZE),
            "hotel_type": rng.choice(["economy", "upscale"], SIZE),
        }
    )  # fmt: skip


@pytest.fixture(scope="module")
def bundle(bookings):
    X = build_features(bookings)
    y = (np.random.default_rng(2).random(SIZE) < bookings["lead_time"] / 150).to_numpy().astype(int)
    model = lgb.LGBMClassifier(n_estimators=30, verbose=-1).fit(X, y)
    return {
        "model": model,
        "calibrator": fit_best(np.asarray(model.predict_proba(X))[:, 1], y),
        "reference": X,
    }


def test_spark_and_pandas_give_the_same_scores(bookings, bundle):
    spark = get_spark()
    # one hotel per partition: some partitions miss some categories, the codes must hold anyway
    days = bookings.assign(arrival_date=bookings["arrival_date"].dt.date)
    frame = spark.createDataFrame(days).repartition(4, "hotel_id", "market_segment")
    scored = score(frame, bundle).cache()
    got = scored.toPandas().set_index("reservation_id")["cancel_probability"].sort_index()
    want = score_pandas(bookings, bundle).set_index("reservation_id")["cancel_probability"]
    np.testing.assert_allclose(got, want.sort_index(), atol=1e-12)

    arrivals = expected_arrivals(scored).toPandas()
    assert arrivals["bookings"].sum() == SIZE
    assert arrivals["expected_arrivals"].sum() == pytest.approx((1 - want).sum())

    # A timestamp could be moved to the day before by a time zone: refused
    with pytest.raises(TypeError, match="must be a date"):
        score(frame.withColumn("arrival_date", frame["arrival_date"].cast("timestamp")), bundle)
    spark.stop()
