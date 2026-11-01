"""HTTP service: score reservations and recommend an overbooking level."""

from __future__ import annotations

import os
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from noshow.explain import explain_one
from noshow.features import align_categories, build_features
from noshow.overbooking import optimise

app = FastAPI(title="NoShow", version="0.1.0")
MODEL_PATH = Path(os.environ.get("NOSHOW_MODEL", "artifacts/model_group.joblib"))


class Reservation(BaseModel):
    arrival_date: date
    lead_time: int = Field(ge=0)
    los: int = Field(ge=1)
    adults: int = Field(ge=1)
    children: int = Field(default=0, ge=0)
    previous_cancellations: int = Field(default=0, ge=0)
    previous_bookings_not_canceled: int = Field(default=0, ge=0)
    total_of_special_requests: int = Field(default=0, ge=0)
    required_car_parking_spaces: int = Field(default=0, ge=0)
    adr: float = Field(ge=0)
    is_repeated_guest: bool = False
    market_segment: Literal["ota", "direct", "corporate", "group", "offline_ta"]
    deposit_type: Literal["none", "refundable", "non_refundable"] = "none"
    customer_type: Literal["transient", "contract", "group"] = "transient"
    hotel_type: Literal["economy", "midscale", "upscale"]


class Contribution(BaseModel):
    feature: str
    value: str
    shap: float


class Prediction(BaseModel):
    cancel_probability: float
    explanation: list[Contribution]


class OverbookingRequest(BaseModel):
    cancel_probabilities: list[float]
    capacity: int = Field(gt=0)
    adr: float = Field(gt=0)
    walk_cost: float = Field(ge=0)
    future_demand: float | None = Field(
        default=None, description="Demande restante, issue de HotelForecast. Vide : illimitée."
    )
    max_k: int = Field(default=25, ge=0, le=100)


class OverbookingResponse(BaseModel):
    recommended_k: int
    expected_revenue: float
    expected_walked: float
    revenue_curve: list[float]


@lru_cache(maxsize=1)
def load_bundle() -> dict[str, Any]:
    if not MODEL_PATH.exists():
        raise HTTPException(503, f"modèle introuvable : {MODEL_PATH}. Lancez noshow.train.")
    return joblib.load(MODEL_PATH)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict(reservation: Reservation) -> Prediction:
    bundle = load_bundle()
    frame = pd.DataFrame([reservation.model_dump()])
    X = align_categories(build_features(frame), bundle["reference"])
    raw = bundle["model"].predict_proba(X)[:, 1]
    explanation = explain_one(bundle["model"], X)
    return Prediction(
        cancel_probability=float(bundle["calibrator"].transform(raw)[0]),
        explanation=[Contribution(**row) for row in explanation.to_dict("records")],
    )


@app.post("/overbooking", response_model=OverbookingResponse)
def overbooking(request: OverbookingRequest) -> OverbookingResponse:
    if any(not 0 <= p <= 1 for p in request.cancel_probabilities):
        raise HTTPException(422, "les probabilités doivent être comprises entre 0 et 1")
    decision = optimise(
        pd.Series(request.cancel_probabilities, dtype=float).to_numpy(),
        request.capacity,
        request.adr,
        request.walk_cost,
        request.future_demand,
        max_k=request.max_k,
    )
    return OverbookingResponse(
        recommended_k=decision.k,
        expected_revenue=decision.expected_revenue,
        expected_walked=decision.expected_walked,
        revenue_curve=[round(float(v), 2) for v in decision.curve],
    )
