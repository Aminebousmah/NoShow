"""Overbooking optimisation under a Poisson-binomial model of shows.

Guests present on a night = sum of Bernoulli(1 - p_i) over known reservations, plus the guests
still to be booked. How many of those exist depends on demand, which is uncertain: this is where
the forecast intervals from HotelForecast enter, as weighted demand scenarios.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

DemandScenarios = Sequence[tuple[float, float | None]]  # (weight, bookings still to come)


def poisson_binomial_pmf(show_probabilities: np.ndarray) -> np.ndarray:
    """Exact distribution of the number of shows, by dynamic programming."""
    pmf = np.zeros(len(show_probabilities) + 1)
    pmf[0] = 1.0
    for i, q in enumerate(np.asarray(show_probabilities, dtype=float), start=1):
        pmf[1 : i + 1] = pmf[1 : i + 1] * (1 - q) + pmf[: i] * q
        pmf[0] *= 1 - q
    return pmf


def expected_outcome(pmf: np.ndarray, capacity: int) -> tuple[float, float]:
    """E[min(shows, capacity)] and E[max(shows - capacity, 0)]."""
    shows = np.arange(len(pmf))
    return float(pmf @ np.minimum(shows, capacity)), float(pmf @ np.maximum(shows - capacity, 0))


@dataclass(frozen=True)
class Decision:
    k: int
    expected_revenue: float
    expected_walked: float
    curve: np.ndarray  # expected revenue for each k


def optimise(
    known_cancel_probabilities: np.ndarray,
    capacity: int,
    adr: float,
    walk_cost: float,
    future_demand: float | DemandScenarios | None = None,
    future_show_rate: float = 0.9,
    max_k: int = 25,
    resale_share: float = 0.0,
) -> Decision:
    """Find the k maximising ADR*E[min(shows, C)] - walk_cost*E[max(shows - C, 0)].

    Rooms are sold up to capacity + k, within the demand still to come. `future_demand` is one
    number, or weighted scenarios. With None, demand is assumed unlimited: every room the limit
    allows gets sold, which is the most pessimistic view of the walking risk.

    `resale_share` is the part of the expected cancellations whose room gets sold again before
    the night. It is an empirical parameter, calibrated on the validation period.
    """
    known = np.asarray(known_cancel_probabilities, dtype=float)
    base = poisson_binomial_pmf(1 - known)
    resold = resale_share * float(known.sum())
    if future_demand is None or isinstance(future_demand, int | float):
        scenarios: DemandScenarios = [(1.0, future_demand)]  # type: ignore[list-item]
    else:
        scenarios = future_demand

    curve = np.zeros(max_k + 1)
    walked = np.zeros(max_k + 1)
    for k in range(max_k + 1):
        room_left = max(int(round(capacity + k - len(known) + resold)), 0)
        for weight, demand in scenarios:
            future = room_left if demand is None else min(room_left, int(round(max(demand, 0))))
            pmf = np.convolve(base, poisson_binomial_pmf(np.full(future, future_show_rate)))
            filled, excess = expected_outcome(pmf, capacity)
            curve[k] += weight * (adr * filled - walk_cost * excess)
            walked[k] += weight * excess
    # argmax returns the first maximum: k stays low when overselling brings nothing.
    best = int(np.argmax(np.round(curve, 6)))
    return Decision(best, float(curve[best]), float(walked[best]), curve)


def fixed_policy(capacity: int, share: float) -> int:
    """Reference policy: always oversell the same share of capacity."""
    return int(round(capacity * share))
