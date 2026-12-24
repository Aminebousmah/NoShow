{#- Everything the model may see, and nothing it may not: the outcome is only in `not_present`. -#}
{%- set shared = [
    'booking_id', 'hotel_id', 'hotel_type', 'arrival_date', 'lead_time', 'los', 'adults', 'children',
    'previous_cancellations', 'previous_bookings_not_canceled', 'total_of_special_requests',
    'required_car_parking_spaces', 'adr', 'is_repeated_guest', 'market_segment', 'deposit_type',
    'customer_type', 'not_present'
] -%}

with bookings as (
    select 'group' as dataset, {{ shared | join(', ') }}
    from {{ ref('stg_group__bookings') }}
    -- still active on decision day, a week before arrival
    where accepted
        and lead_time >= {{ var('decision_days_before') }}
        and (
            cancel_date is null
            or cancel_date >= arrival_date - {{ var('decision_days_before') }}
        )

    union all

    select 'hbd' as dataset, {{ shared | join(', ') }}
    from {{ ref('stg_public__bookings') }}
)

select
    *,
    month(arrival_date) as arrival_month,
    isodow(arrival_date) - 1 as arrival_dow,
    isodow(arrival_date) >= 5 as arrival_weekend,
    case
        when dataset = 'group' and arrival_date <= date '2024-12-31' then 'train'
        when dataset = 'group' and arrival_date <= date '2025-06-30' then 'valid'
        when dataset = 'group' and arrival_date <= date '2025-12-31' then 'test'
        when dataset = 'hbd' and arrival_date <= date '2016-12-31' then 'train'
        when dataset = 'hbd' and arrival_date <= date '2017-04-30' then 'valid'
        when dataset = 'hbd' and arrival_date <= date '2017-08-31' then 'test'
        else 'unused'
    end as split
from bookings
