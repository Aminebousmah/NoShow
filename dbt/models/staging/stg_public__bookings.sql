-- Public Hotel Booking Demand dataset, brought to the same schema. It has no identifier.
select
    'hbd-' || row_number() over () as booking_id,
    hotel as hotel_id,
    hotel as hotel_type,
    cast(strptime(
        arrival_date_year || '-' || arrival_date_month || '-' || arrival_date_day_of_month,
        '%Y-%B-%d'
    ) as date) as arrival_date,
    lead_time,
    stays_in_weekend_nights + stays_in_week_nights as los,
    adults,
    coalesce(children, 0) as children,
    previous_cancellations,
    previous_bookings_not_canceled,
    total_of_special_requests,
    required_car_parking_spaces,
    least(greatest(adr, 0), 1000) as adr,
    is_repeated_guest = 1 as is_repeated_guest,
    market_segment,
    deposit_type,
    customer_type,
    is_canceled = 1 as not_present
from {{ source('raw', 'public_bookings') }}
