from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def valid_trip():
    return {
        "route_km": 12.5,
        "stops": 18,
        "passengers": 60,
        "hour": 14,
        "temp_c": 28.0,
        "driver_exp_yr": 8.0,
        "weather": "clear",
        "depot_zone": "North",
    }


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_accepts_valid_trip():
    response = client.post("/predict", json=valid_trip())
    assert response.status_code == 200
    assert isinstance(response.json()["prediction"], float)


def test_predict_rejects_too_many_passengers():
    trip = valid_trip()
    trip["passengers"] = 151
    response = client.post("/predict", json=trip)
    assert response.status_code == 422


def test_predict_rejects_low_temperature():
    trip = valid_trip()
    trip["temp_c"] = 3.9
    response = client.post("/predict", json=trip)
    assert response.status_code == 422


def test_predict_rejects_extra_field():
    trip = valid_trip()
    trip["unexpected"] = "value"
    response = client.post("/predict", json=trip)
    assert response.status_code == 422
