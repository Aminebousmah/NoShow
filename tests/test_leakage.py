import pandas as pd
import pytest

from noshow.data import Split, temporal_split
from noshow.features import FEATURES, build_features
from noshow.leakage import FORBIDDEN_COLUMNS, LeakageError, assert_no_leakage


def sample_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "arrival_date": pd.to_datetime(["2025-01-03", "2025-02-10"]),
            "lead_time": [10, 30],
            "los": [1, 2],
            "adults": [1, 2],
            "children": [0, 1],
            "previous_cancellations": [0, 1],
            "previous_bookings_not_canceled": [0, 0],
            "total_of_special_requests": [0, 1],
            "required_car_parking_spaces": [0, 0],
            "adr": [80.0, 120.0],
            "is_repeated_guest": [False, True],
            "market_segment": ["ota", "direct"],
            "deposit_type": ["none", "refundable"],
            "customer_type": ["transient", "transient"],
            "hotel_type": ["economy", "upscale"],
            # Columns that reveal the outcome are present in the source.
            "reservation_status": ["Canceled", "Check-Out"],
            "reservation_status_date": ["2025-01-01", "2025-02-12"],
            "assigned_room_type": ["A", "B"],
            "is_canceled": [1, 0],
            "not_present": [1, 0],
            "will_cancel": [True, False],
        }
    )


def test_no_forbidden_column_enters_the_feature_matrix():
    matrix = build_features(sample_frame())
    assert not set(matrix.columns) & FORBIDDEN_COLUMNS
    assert list(matrix.columns) == FEATURES


def test_feature_list_itself_is_clean():
    assert_no_leakage(FEATURES)


@pytest.mark.parametrize("column", ["reservation_status", "reservation_status_date", "country"])
def test_guard_rejects_leaky_columns(column):
    with pytest.raises(LeakageError):
        assert_no_leakage(["lead_time", column])


def test_temporal_split_never_mixes_periods():
    dates = pd.date_range("2016-12-01", "2017-09-30")
    frame = pd.DataFrame({"arrival_date": dates})
    train, valid, test = temporal_split(frame, Split("2016-12-31", "2017-04-30", "2017-08-31"))
    assert train["arrival_date"].max() < valid["arrival_date"].min()
    assert valid["arrival_date"].max() < test["arrival_date"].min()
    assert test["arrival_date"].max() == pd.Timestamp("2017-08-31")
