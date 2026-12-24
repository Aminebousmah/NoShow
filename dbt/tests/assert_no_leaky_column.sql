-- The mart must not expose a column that gives the outcome away. Same list as noshow/leakage.py.
select column_name
from information_schema.columns
where table_name = '{{ ref("ml_booking_features").identifier }}'
    and column_name in (
        'is_canceled', 'reservation_status', 'reservation_status_date', 'will_cancel', 'will_noshow',
        'cancel_date', 'accepted', 'assigned_room_type', 'country', 'booking_changes',
        'days_in_waiting_list', 'agent', 'company'
    )
