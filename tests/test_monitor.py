import numpy as np
import pandas as pd
import pytest

from noshow.features import CATEGORICAL, FEATURES
from noshow.monitor import feature_drift, monthly_health, psi, status

RNG = np.random.default_rng(0)


def test_same_population_is_stable():
    a, b = pd.Series(RNG.normal(size=20_000)), pd.Series(RNG.normal(size=20_000))
    assert psi(a, b) < 0.01


def test_shifted_population_raises_an_alert():
    a, b = pd.Series(RNG.normal(size=5_000)), pd.Series(RNG.normal(1.0, size=5_000))
    assert status(psi(a, b)) == "alerte"


def test_psi_matches_the_formula_by_hand():
    reference = pd.Series(["a"] * 50 + ["b"] * 50, dtype="category")
    current = pd.Series(["a"] * 80 + ["b"] * 20, dtype="category")
    expected = 0.3 * np.log(0.8 / 0.5) - 0.3 * np.log(0.2 / 0.5)
    assert psi(reference, current) == pytest.approx(expected)


def test_a_level_never_seen_in_training_counts_as_drift():
    reference = pd.Series(["a"] * 50 + ["b"] * 50, dtype="category")
    current = pd.Series(["a"] * 40 + ["b"] * 40 + ["new"] * 20, dtype="category")
    assert psi(reference, current) > 0.25


def test_nearly_constant_feature_does_not_crash():
    reference = pd.Series([0] * 990 + [1] * 10)
    assert psi(reference, reference) == pytest.approx(0)
    assert psi(reference, pd.Series([0] * 500 + [1] * 500)) > 0.25
    # the same values read as floats are not drift
    assert psi(reference, reference.astype(float)) == pytest.approx(0)


def test_monthly_health_separates_the_months():
    month = pd.Series(["2025-01"] * 100 + ["2025-02"] * 100)
    p = np.full(200, 0.2)
    y = np.r_[np.repeat([1, 0], [20, 80]), np.repeat([1, 0], [50, 50])]
    health = monthly_health(month, y, p, np.linspace(0, 1, 500)).set_index("month")
    assert health.loc["2025-01", "calibration_gap"] == pytest.approx(0)
    assert health.loc["2025-02", "calibration_gap"] == pytest.approx(-0.3)


def test_the_calendar_never_raises_an_alert():
    """Watching July against a full year moves the month, by construction."""
    size = 1_200
    reference = pd.DataFrame({f: np.zeros(size, dtype=int) for f in FEATURES})
    reference["arrival_month"] = np.arange(size) % 12 + 1
    for column in CATEGORICAL:
        reference[column] = pd.Categorical(["x"] * size)
    current = reference.assign(arrival_month=7)
    drift = feature_drift(reference, current).set_index("feature")
    assert drift.loc["arrival_month", "psi"] > 0.25
    assert drift.loc["arrival_month", "status"] == "calendrier"
    assert (drift["status"].drop("arrival_month") == "stable").all()
