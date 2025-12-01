import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional, Dict, Any
from fastapi.middleware.cors import CORSMiddleware

ARTIFACT_PATH = "models/pipeline_artifact.joblib"

artifact = joblib.load(ARTIFACT_PATH)
MODEL = artifact["model"]
SCALER = artifact["scaler"]
FEATURE_COLS = artifact["feature_columns"]
CATEGORICAL_COLS = artifact["categorical_cols"]

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class PredictRequest(BaseModel):
    age: int
    sex: int
    cp: int
    trestbps: float
    chol: float
    fbs: int
    restecg: int
    thalach: float
    exang: int
    oldpeak: float
    slope: int
    ca: int
    thal: int
    weight_kg: Optional[float] = None
    height_cm: Optional[float] = None

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(req: PredictRequest):
    data = req.dict()

    df = pd.DataFrame([data])
    df_encoded = pd.get_dummies(df, columns=CATEGORICAL_COLS, drop_first=True)
    df_encoded = df_encoded.reindex(columns=FEATURE_COLS, fill_value=0)

    X_scaled = SCALER.transform(df_encoded)
    prob = float(MODEL.predict_proba(X_scaled)[0,1])
    pred = int(MODEL.predict(X_scaled)[0])

    return {
        "prediction": pred,
        "probability": prob,
    }
