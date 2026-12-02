
import logging
import json
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.mp156.predict import load_model, predict_single

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("mp156-api")

app = FastAPI(title="MP156 City Bus Delay API")

MODEL_PATH = Path("models/model.joblib")
model = load_model(str(MODEL_PATH))


class BusTrip(BaseModel):
    route_km: float
    stops: int
    passengers: int = Field(..., le=150)
    hour: int
    temp_c: float = Field(..., ge=4)
    driver_exp_yr: float
    weather: str
    depot_zone: str

    model_config = {"extra": "forbid"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(trip: BusTrip):
    features = trip.model_dump()

    prediction = predict_single(model, features)

    logger.info(
        json.dumps(
            {
                "event": "prediction",
                "depot_zone": trip.depot_zone,
                "prediction": prediction,
            }
        )
    )

    return {"prediction": prediction}
