"""Scoring d'une réservation et simulateur de surréservation."""

from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from noshow.explain import explain_one
from noshow.features import align_categories, build_features
from noshow.overbooking import optimise

BLUE = "#2a78d6"
st.set_page_config(page_title="NoShow", layout="wide")
st.title("NoShow")
st.caption("Probabilité d'annulation par réservation, puis niveau de surréservation par nuit.")


@st.cache_resource
def load_bundle():
    path = Path("artifacts/model_group.joblib")
    return joblib.load(path) if path.exists() else None


scoring_tab, simulator_tab = st.tabs(["Scoring", "Simulateur"])

with scoring_tab:
    bundle = load_bundle()
    if bundle is None:
        st.warning("Modèle absent : lancez `make train`.")
    else:
        left, middle, right = st.columns(3)
        lead_time = left.number_input("Délai de réservation (jours)", 0, 365, 30)
        adr = left.number_input("Prix moyen (€)", 20.0, 800.0, 110.0)
        los = left.number_input("Durée du séjour (nuits)", 1, 30, 2)
        segment = middle.selectbox("Segment", ["ota", "direct", "corporate", "group", "offline_ta"])
        deposit = middle.selectbox("Dépôt", ["none", "refundable", "non_refundable"])
        hotel_type = middle.selectbox("Gamme", ["economy", "midscale", "upscale"])
        requests = right.number_input("Demandes spéciales", 0, 5, 0)
        cancellations = right.number_input("Annulations passées", 0, 10, 0)
        repeated = right.checkbox("Client fidèle")
        frame = pd.DataFrame(
            [
                {
                    "arrival_date": date(2025, 9, 12), "lead_time": lead_time, "los": los,
                    "adults": 2, "children": 0, "previous_cancellations": cancellations,
                    "previous_bookings_not_canceled": 0,
                    "total_of_special_requests": requests, "required_car_parking_spaces": 0,
                    "adr": adr, "is_repeated_guest": repeated, "market_segment": segment,
                    "deposit_type": deposit, "customer_type": "transient",
                    "hotel_type": hotel_type,
                }
            ]
        )
        X = align_categories(build_features(frame), bundle["reference"])
        raw = np.asarray(bundle["model"].predict_proba(X))[:, 1]
        st.metric("Probabilité de ne pas venir", f"{bundle['calibrator'].transform(raw)[0]:.1%}")
        st.subheader("Pourquoi ce score")
        st.dataframe(explain_one(bundle["model"], X).round(3), hide_index=True)

with simulator_tab:
    left, right = st.columns(2)
    capacity = left.slider("Capacité (chambres)", 30, 250, 100)
    rate = left.slider("Taux moyen de non-venue", 0.02, 0.40, 0.17)
    night_adr = right.slider("Prix moyen de la nuit (€)", 50, 400, 110)
    walk_cost = right.slider("Coût d'un délogement (€)", 0, 800, 150)
    resale = st.slider("Part des annulations revendues", 0.0, 1.0, 0.8)
    decision = optimise(
        np.full(capacity, rate), capacity, float(night_adr), float(walk_cost),
        future_show_rate=0.93, resale_share=resale,
    )
    a, b, c = st.columns(3)
    a.metric("Chambres à survendre", decision.k)
    b.metric("Revenu attendu", f"{decision.expected_revenue:,.0f} €".replace(",", " "))
    c.metric("Clients délogés attendus", f"{decision.expected_walked:.2f}")
    curve = go.Figure()
    curve.add_scatter(y=decision.curve, line={"color": BLUE, "width": 2}, name="Revenu attendu")
    curve.add_scatter(x=[decision.k], y=[decision.expected_revenue], mode="markers",
                      marker={"color": BLUE, "size": 11}, name="Optimum")
    curve.update_layout(xaxis_title="Chambres survendues (k)", yaxis_title="Revenu attendu (€)",
                        hovermode="x unified", height=420)
    st.plotly_chart(curve, width="stretch")
