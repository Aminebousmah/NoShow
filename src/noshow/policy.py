"""Replay overbooking policies on test nights against the true counterfactual.

The fictional group keeps every refused booking request with its latent outcome. So we can
actually accept the requests a policy would have accepted, and see who would have come.

For each (hotel, night), decided at J-7:
- `known`: reservations on the books at J-7, each with its cancellation probability;
- reality: all accepted reservations for the night, plus refused requests made from J-7 on,
  accepted in booking order while rooms sold stay under capacity + k.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

from noshow.data import DECISION_DAYS_BEFORE
from noshow.overbooking import fixed_policy, optimise

POLICIES = {
    "none": "Pas de surbooking",
    "fixed_5pct": "Surbooking fixe 5 %",
    "ml_no_forecast": "Score ML sans prévision",
    "ml_point_forecast": "Score ML + prévision ponctuelle",
    "avg_rate_with_scenarios": "Taux moyen + scénarios de demande",
    "ml_with_scenarios": "Score ML + scénarios de demande",
}
FUTURE_SHOW_RATE = 0.93
# Chosen by `noshow.decide --tune` on the validation period, never on the test period.
RESALE_SHARE = 0.8
RESALE_GRID = (0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
# Weights on the p10, p50 and p90 demand cases, with the remainder on a strong-demand case.
# A limit that is never reached costs nothing, so its level has to be set for the case where it is.
SCENARIO_WEIGHTS = (0.3, 0.35, 0.25)
STRONG_DEMAND_WEIGHT = 0.1
# Sold rooms are capped at capacity, so the forecast of refused demand extends the high cases.
UNMET_MULTIPLIERS = (0.0, 1.0, 2.0)


@dataclass
class Night:
    hotel_id: str
    stay_date: pd.Timestamp
    capacity: int
    known_p: np.ndarray
    known_adr: np.ndarray
    booked_at: np.ndarray  # accepted reservations covering the night
    cancelled_at: np.ndarray  # NaT-free: far future when never cancelled
    shows: np.ndarray
    adr: np.ndarray
    refused: pd.DataFrame  # refused requests from J-7 on, in booking order
    forecast_rooms: float
    forecast_unmet: float
    forecast_adr: float
    forecast_p10: float = 0.0
    forecast_p90: float = 0.0


NEVER = np.datetime64("2100-01-01")


def build_nights(
    bookings: pd.DataFrame, hotels: pd.DataFrame, contract: pd.DataFrame, p: np.ndarray
) -> list[Night]:
    """Index reservations by stay night, for the nights covered by the forecast contract."""
    frame = bookings.assign(p=p)
    cancels = frame["cancel_date"].where(frame["will_cancel"])
    frame["cancel_ts"] = cancels.fillna(pd.Timestamp(NEVER))
    capacity = hotels.set_index("hotel_id")["capacity"].to_dict()
    wanted = set(zip(contract["hotel_id"], pd.to_datetime(contract["stay_date"]), strict=True))

    by_night: dict[tuple[str, pd.Timestamp], list[int]] = defaultdict(list)
    hotel_ids = frame["hotel_id"].to_numpy()
    arrivals = pd.to_datetime(frame["arrival_date"]).to_numpy()
    for i, (hotel, arrival, los) in enumerate(zip(hotel_ids, arrivals, frame["los"], strict=True)):
        for offset in range(int(los)):
            key = (hotel, pd.Timestamp(arrival) + pd.Timedelta(days=offset))
            if key in wanted:
                by_night[key].append(i)

    nights = []
    for row in contract.itertuples(index=False):
        stay = pd.Timestamp(row.stay_date)
        selected = frame.iloc[by_night.get((row.hotel_id, stay), [])]
        decision_day = stay - pd.Timedelta(days=DECISION_DAYS_BEFORE)
        accepted = selected[selected["accepted"]]
        on_books = accepted[
            (accepted["booking_date"] <= decision_day) & (accepted["cancel_ts"] > decision_day)
        ]
        refused = selected[~selected["accepted"] & (selected["booking_date"] >= decision_day)]
        nights.append(
            Night(
                hotel_id=row.hotel_id,
                stay_date=stay,
                capacity=int(capacity[row.hotel_id]),
                known_p=on_books["p"].to_numpy(),
                known_adr=on_books["adr"].to_numpy(),
                booked_at=accepted["booking_date"].to_numpy(),
                cancelled_at=accepted["cancel_ts"].to_numpy(),
                shows=(~accepted["will_cancel"] & ~accepted["will_noshow"]).to_numpy(),
                adr=accepted["adr"].to_numpy(),
                refused=refused.sort_values("booking_date"),
                forecast_rooms=float(row.forecast_rooms),
                forecast_unmet=float(row.forecast_unmet_rooms),
                forecast_adr=float(row.forecast_adr),
                forecast_p10=float(row.p10_rooms),
                forecast_p90=float(row.p90_rooms),
            )
        )
    return nights


def realised(night: Night, k: int, walk_cost: float) -> dict[str, float]:
    """What really happens if the hotel sells up to capacity + k from J-7 on."""
    shows, adr = night.shows, night.adr
    extra_shows, extra_adr = [], []
    extra_cancel: list[np.datetime64] = []
    if k > 0 and len(night.refused):
        limit = night.capacity + k
        for request in night.refused.itertuples(index=False):
            now = np.datetime64(request.booking_date)
            active = np.sum((night.booked_at <= now) & (night.cancelled_at > now))
            active += sum(1 for cancel in extra_cancel if cancel > now)
            if active >= limit:
                continue
            extra_cancel.append(np.datetime64(request.cancel_ts))
            extra_shows.append(not request.will_cancel and not request.will_noshow)
            extra_adr.append(request.adr)
    all_adr = np.concatenate([adr[shows], np.array(extra_adr)[np.array(extra_shows, dtype=bool)]])
    present = len(all_adr)
    housed = min(present, night.capacity)
    mean_adr = float(all_adr.mean()) if present else 0.0
    walked = max(present - night.capacity, 0)
    return {
        "revenue": mean_adr * housed - walk_cost * walked,
        "walked": float(walked),
        "extra_sold": float(len(extra_adr)),
        "present": float(present),
    }


def decide(
    night: Night, policy: str, walk_cost: float, avg_rate: float, resale_share: float = RESALE_SHARE
) -> int:
    if policy == "none":
        return 0
    if policy == "fixed_5pct":
        return fixed_policy(night.capacity, 0.05)
    known = night.known_p
    if policy == "avg_rate_with_scenarios":
        known = np.full(len(night.known_p), avg_rate)
    kept = float((1 - known).sum())
    future: float | list[tuple[float, float | None]] | None
    if policy == "ml_no_forecast":
        future, adr = None, _mean(night.known_adr)
    elif policy == "ml_point_forecast":
        future, adr = night.forecast_rooms + night.forecast_unmet - kept, night.forecast_adr
    else:
        future, adr = demand_scenarios(night, kept), night.forecast_adr
    return optimise(
        known, night.capacity, adr, walk_cost, future,
        future_show_rate=FUTURE_SHOW_RATE, resale_share=resale_share,
    ).k


def demand_scenarios(night: Night, kept: float) -> list[tuple[float, float | None]]:
    """Bookings still to come in the low, central, high and strong demand cases."""
    rooms = (night.forecast_p10, night.forecast_rooms, night.forecast_p90)
    scenarios: list[tuple[float, float | None]] = [
        (weight, sold + multiplier * night.forecast_unmet - kept)
        for weight, sold, multiplier in zip(SCENARIO_WEIGHTS, rooms, UNMET_MULTIPLIERS, strict=True)
    ]
    return [*scenarios, (STRONG_DEMAND_WEIGHT, None)]


def _mean(values: np.ndarray) -> float:
    return float(values.mean()) if len(values) else 0.0


def evaluate(nights: list[Night], walk_cost: float, avg_rate: float) -> pd.DataFrame:
    records = []
    for night in nights:
        for policy in POLICIES:
            k = decide(night, policy, walk_cost, avg_rate)
            records.append(
                {
                    "hotel_id": night.hotel_id,
                    "stay_date": night.stay_date,
                    "policy": policy,
                    "k": k,
                    **realised(night, k, walk_cost),
                }
            )
    return pd.DataFrame(records)


def tune_resale_share(nights: list[Night], walk_cost: float, avg_rate: float) -> pd.DataFrame:
    """Net revenue of the full policy for each resale share. Run on validation nights only."""
    baseline = sum(realised(night, 0, walk_cost)["revenue"] for night in nights)
    records = []
    for share in RESALE_GRID:
        outcomes = [
            realised(
                night, decide(night, "ml_with_scenarios", walk_cost, avg_rate, share), walk_cost
            )
            for night in nights
        ]
        revenue = sum(outcome["revenue"] for outcome in outcomes)
        records.append(
            {
                "resale_share": share,
                "gain_vs_none_pct": 100 * (revenue / baseline - 1),
                "walked": sum(outcome["walked"] for outcome in outcomes),
            }
        )
    return pd.DataFrame(records)


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    table = results.groupby("policy", sort=False).agg(
        revenue=("revenue", "sum"),
        nights=("revenue", "size"),
        walked=("walked", "sum"),
        nights_with_walk=("walked", lambda s: int((s > 0).sum())),
        extra_sold=("extra_sold", "sum"),
        mean_k=("k", "mean"),
    )
    table["gain_vs_none_pct"] = 100 * (table["revenue"] / table.loc["none", "revenue"] - 1)
    table["walk_rate_per_1000_guests"] = (
        1000 * table["walked"] / results.groupby("policy", sort=False)["present"].sum()
    )
    table.insert(0, "label", [POLICIES[p] for p in table.index])
    return table.reset_index()
