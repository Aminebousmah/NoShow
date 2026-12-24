-- Absence rate by month and segment, for the dashboard and for a sanity check on drift
select
    dataset,
    date_trunc('month', arrival_date) as arrival_month,
    hotel_type,
    market_segment,
    count(*) as bookings,
    avg(cast(not_present as integer)) as absence_rate,
    sum(adr * los) as booked_revenue,
    sum(case when not_present then adr * los else 0 end) as revenue_at_risk
from {{ ref('ml_booking_features') }}
group by all
