"""Columns that reveal the outcome, and the guard that keeps them out of the model."""

from __future__ import annotations

from collections.abc import Iterable

FORBIDDEN_COLUMNS = frozenset(
    {
        # Directly encode the outcome.
        "is_canceled",
        "reservation_status",
        "reservation_status_date",
        "will_cancel",
        "will_noshow",
        "cancel_date",
        "accepted",
        "not_present",
        # Only known at or after arrival.
        "assigned_room_type",
        "country",  # finalised at check-in in the public dataset
        # Updated during the life of the booking, so unknown at decision time.
        "booking_changes",
        "days_in_waiting_list",
        "agent",
        "company",
    }
)


class LeakageError(ValueError):
    """Raised when a forbidden column reaches the feature matrix."""


def assert_no_leakage(columns: Iterable[str]) -> None:
    leaked = sorted(set(columns) & FORBIDDEN_COLUMNS)
    if leaked:
        raise LeakageError(f"forbidden columns in the feature matrix: {leaked}")
