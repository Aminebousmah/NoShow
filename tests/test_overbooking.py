from math import comb

import numpy as np
import pytest

from noshow.overbooking import expected_outcome, fixed_policy, optimise, poisson_binomial_pmf


def binomial_pmf(n: int, q: float) -> np.ndarray:
    return np.array([comb(n, i) * q**i * (1 - q) ** (n - i) for i in range(n + 1)])


def test_poisson_binomial_matches_binomial_when_probabilities_are_equal():
    assert np.allclose(poisson_binomial_pmf(np.full(30, 0.8)), binomial_pmf(30, 0.8))


def test_poisson_binomial_handles_mixed_probabilities():
    pmf = poisson_binomial_pmf(np.array([1.0, 0.0, 0.5]))
    assert np.allclose(pmf, [0.0, 0.5, 0.5, 0.0])
    assert pmf.sum() == pytest.approx(1.0)


def test_expected_outcome_on_a_known_distribution():
    filled, excess = expected_outcome(np.array([0.0, 0.5, 0.5]), capacity=1)
    assert filled == pytest.approx(1.0)
    assert excess == pytest.approx(0.5)


def test_optimum_matches_exhaustive_binomial_search():
    capacity, q, adr, cost = 50, 0.85, 100.0, 200.0
    revenue = []
    for k in range(26):
        pmf = binomial_pmf(capacity + k, q)
        filled, excess = expected_outcome(pmf, capacity)
        revenue.append(adr * filled - cost * excess)
    decision = optimise(np.array([]), capacity, adr, cost, future_show_rate=q)
    assert decision.k == int(np.argmax(revenue))
    assert np.allclose(decision.curve, revenue)
    assert decision.k > 0


def test_no_overbooking_when_guests_always_come():
    decision = optimise(np.zeros(50), 50, 100.0, 200.0, future_show_rate=1.0)
    assert decision.k == 0


def test_no_overbooking_without_demand_left():
    """The forecast's role: with no unmet demand, an authorisation to oversell sells nothing."""
    decision = optimise(np.full(50, 0.2), 50, 100.0, 200.0, future_demand=0.0)
    assert decision.k == 0
    assert np.ptp(decision.curve) == pytest.approx(0.0)


def test_scenarios_are_the_weighted_mean_of_their_curves():
    p = np.full(30, 0.2)
    low = optimise(p, 30, 100.0, 150.0, future_demand=2.0)
    high = optimise(p, 30, 100.0, 150.0, future_demand=12.0)
    mixed = optimise(p, 30, 100.0, 150.0, future_demand=[(0.25, 2.0), (0.75, 12.0)])
    assert np.allclose(mixed.curve, 0.25 * low.curve + 0.75 * high.curve)


def test_limited_demand_allows_a_higher_limit_than_unlimited_demand():
    """Walking risk only exists in the scenarios where demand fills the limit."""
    p = np.full(60, 0.2)
    unlimited = optimise(p, 60, 100.0, 150.0).k
    scenarios = optimise(p, 60, 100.0, 150.0, future_demand=[(0.9, 3.0), (0.1, 30.0)]).k
    assert scenarios >= unlimited


def test_higher_walk_cost_never_raises_overbooking():
    p = np.full(60, 0.15)
    levels = [optimise(p, 60, 100.0, cost).k for cost in (50.0, 150.0, 500.0, 2000.0)]
    assert levels == sorted(levels, reverse=True)


def test_fixed_policy_rounds_on_capacity():
    assert fixed_policy(100, 0.05) == 5
