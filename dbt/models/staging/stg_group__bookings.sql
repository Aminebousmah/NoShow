-- Reservation log of the fictional group, one row per booking request
select
    cast(b.reservation_id as varchar) as booking_id,
    b.hotel_id,
    h.brand as hotel_type,
    cast(b.arrival_date as date) as arrival_date,
    cast(b.booking_date as date) as booking_date,
    cast(b.cancel_date as date) as cancel_date,
    b.accepted,
    b.lead_time,
    b.los,
    b.adults,
    b.children,
    b.previous_cancellations,
    b.previous_bookings_not_canceled,
    b.total_of_special_requests,
    b.required_car_parking_spaces,
    b.adr,
    b.is_repeated_guest,
    b.market_segment,
    b.deposit_type,
    b.customer_type,
    (b.will_cancel or b.will_noshow) as not_present
from {{ source('raw', 'bookings') }} as b
inner join {{ source('raw', 'hotels') }} as h on b.hotel_id = h.hotel_id
