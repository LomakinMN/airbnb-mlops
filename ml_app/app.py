import pickle
from contextlib import asynccontextmanager
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat
from ml_app.airbnb_common import FEATURES, MODEL_PATH, MODEL_VERSION, frame

@asynccontextmanager
async def lifespan(app):
    with MODEL_PATH.open("rb") as file:
        app.state.model = pickle.load(file)
    yield

app = FastAPI(title="Airbnb API", lifespan=lifespan)


class AirbnbInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    listing_id: int = Field(gt=0)
    snapshot_date: str  
    latitude: FiniteFloat = Field(ge=-90, le=90)
    longitude: FiniteFloat = Field(ge=-180, le=180)
    accommodates: int = Field(gt=0)
    bathrooms: FiniteFloat = Field(ge=0)
    bedrooms: FiniteFloat = Field(ge=0)
    beds: FiniteFloat = Field(ge=0)
    minimum_nights: FiniteFloat = Field(ge=1)
    neighbourhood_cleansed: str = Field(min_length=1)
    property_type: str = Field(min_length=1)
    room_type: str = Field(min_length=1)
    price: FiniteFloat = Field(gt=0)    

class BatchInput(BaseModel):
    rows: list[AirbnbInput] = Field(min_length=1, max_length=100)

class PredictionOutput(BaseModel):
    price: float
    model_version: str

class BatchOutput(BaseModel):
    predictions: list[float]
    count: int
    model_version: str

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": hasattr(app.state, "model")}

@app.get("/model")
def model_info():
    return {"version": MODEL_VERSION, 
            "features": FEATURES, 
}

@app.post("/predict", response_model=PredictionOutput)
def predict(data: AirbnbInput):
    result = app.state.model.predict(frame([data.model_dump()]))
    return {"price": result[0], "model_version": MODEL_VERSION}

@app.post("/predict-batch", response_model=BatchOutput)
def predict_batch(data: BatchInput):
    rows = frame([row.model_dump() for row in data.rows])
    predictions = app.state.model.predict(rows).tolist()
    return {"predictions": predictions, "count": len(rows), "model_version": MODEL_VERSION}
