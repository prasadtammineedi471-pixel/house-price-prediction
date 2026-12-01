from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel,Field
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
MODEL_PATH = Path(__file__).resolve().parent.parent / "model" / "model.pkl"
model = joblib.load(MODEL_PATH)
app = FastAPI(title="Bengaluru House Price Predictor")

class HouseInput(BaseModel):
    location: str
    total_sqft: float = Field(gt=300, lt=20000)
    bath: int = Field(ge=1, le=10)
    bhk: int = Field(ge=1, le=10)
STATIC_DIR = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def home():
    return FileResponse(STATIC_DIR / "index.html")

@app.post("/predict")
def predict(house: HouseInput):
    row = pd.DataFrame([house.model_dump()])
    price = model.predict(row)[0]
    return {"predicted_price_lakhs": round(float(price), 2)}
@app.get("/locations")
def get_locations():
    encoder = model.named_steps["preprocess"].named_transformers_["loc"]
    return {"locations": sorted(encoder.categories_[0].tolist())}