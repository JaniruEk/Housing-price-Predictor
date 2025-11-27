from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .predictor import predict_price


class HouseFeatures(BaseModel):
    area: float
    bedrooms: int
    bathrooms: int
    stories: int
    mainroad: int
    basement: int
    hotwaterheating: int
    airconditioning: int
    parking: int


app = FastAPI(title="Housing Price API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def healthcheck() -> dict:
    return {"status": "ok"}


@app.post("/predict")
def predict_endpoint(features: HouseFeatures) -> dict:
    payload = features.dict()
    prediction = predict_price(payload)
    return {"prediction": prediction}
