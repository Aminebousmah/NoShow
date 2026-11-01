from fastapi.testclient import TestClient

from noshow.api import app

client = TestClient(app)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_overbooking_endpoint_returns_a_curve():
    response = client.post(
        "/overbooking",
        json={
            "cancel_probabilities": [0.2] * 40,
            "capacity": 40,
            "adr": 100,
            "walk_cost": 20,
            "max_k": 10,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert len(body["revenue_curve"]) == 11
    assert body["recommended_k"] > 0


def test_overbooking_rejects_invalid_probabilities():
    response = client.post(
        "/overbooking",
        json={"cancel_probabilities": [1.5], "capacity": 10, "adr": 100, "walk_cost": 150},
    )
    assert response.status_code == 422
