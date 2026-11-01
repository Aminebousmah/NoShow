import numpy as np
import pandas as pd

from noshow.policy import NEVER, Night, decide, realised


def make_night(n_shows=9, n_noshows=1, refused=None, capacity=10) -> Night:
    n = n_shows + n_noshows
    columns = ["booking_date", "cancel_ts", "will_cancel", "will_noshow", "adr"]
    return Night(
        hotel_id="H1",
        stay_date=pd.Timestamp("2025-08-10"),
        capacity=capacity,
        known_p=np.full(n, 0.1),
        known_adr=np.full(n, 100.0),
        booked_at=np.full(n, np.datetime64("2025-07-01")),
        cancelled_at=np.full(n, NEVER),
        shows=np.array([True] * n_shows + [False] * n_noshows),
        adr=np.full(n, 100.0),
        refused=refused if refused is not None else pd.DataFrame(columns=columns),
        forecast_rooms=10.0,
        forecast_unmet=2.0,
        forecast_adr=100.0,
    )


def refused_requests(*shows: bool) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "booking_date": pd.to_datetime(["2025-08-05"] * len(shows)),
            "cancel_ts": [pd.Timestamp(NEVER)] * len(shows),
            "will_cancel": [False] * len(shows),
            "will_noshow": [not s for s in shows],
            "adr": [100.0] * len(shows),
        }
    )


def test_refused_guest_fills_the_room_left_by_a_noshow():
    night = make_night(refused=refused_requests(True))
    assert realised(night, 0, 150.0)["revenue"] == 900.0
    outcome = realised(night, 1, 150.0)
    assert outcome["revenue"] == 1000.0
    assert outcome["walked"] == 0


def test_overbooking_too_far_walks_guests_and_pays_for_it():
    night = make_night(n_shows=10, n_noshows=0, refused=refused_requests(True))
    outcome = realised(night, 1, 150.0)
    assert outcome["walked"] == 1
    assert outcome["revenue"] == 1000.0 - 150.0


def test_limit_caps_the_extra_sales():
    night = make_night(refused=refused_requests(True, True, True))
    assert realised(night, 2, 150.0)["extra_sold"] == 2


def test_no_extra_sale_without_refused_demand():
    assert realised(make_night(), 5, 150.0)["extra_sold"] == 0


def test_decide_reference_policies():
    night = make_night(capacity=100)
    assert decide(night, "none", 150.0, 0.1) == 0
    assert decide(night, "fixed_5pct", 150.0, 0.1) == 5
