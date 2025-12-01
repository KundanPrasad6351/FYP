# app/main.py
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional, Dict, Any
from fastapi.middleware.cors import CORSMiddleware
import os

ARTIFACT_PATH = os.environ.get("MODEL_ARTIFACT", "models/pipeline_artifact.joblib")
artifact = None
try:
    artifact = joblib.load(ARTIFACT_PATH)
    MODEL = artifact["model"]
    SCALER = artifact["scaler"]
    FEATURE_COLS = artifact["feature_columns"]
    CATEGORICAL_COLS = artifact["categorical_cols"]
except Exception as e:
    MODEL = None
    SCALER = None
    FEATURE_COLS = None
    CATEGORICAL_COLS = None
    print("Failed to load model artifact:", e)

app = FastAPI(title="Heart Health Predict API - v1")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten in production to your app domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class PredictRequest(BaseModel):
    # exact feature names as in your Streamlit app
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
    # optional metadata
    name: Optional[str] = None
    weight_kg: Optional[float] = None
    height_cm: Optional[float] = None

class PredictResponse(BaseModel):
    prediction: int
    probability: float
    risk_level: str
    bmi: Optional[float] = None
    bmi_category: Optional[str] = None
    insights: Dict[str, Any]

def compute_bmi(weight_kg, height_cm):
    if not weight_kg or not height_cm:
        return None, None
    try:
        h_m = height_cm / 100.0
        bmi = weight_kg / (h_m * h_m)
        if bmi < 18.5:
            cat = "Underweight"
        elif bmi < 25:
            cat = "Normal"
        elif bmi < 30:
            cat = "Overweight"
        else:
            cat = "Obese"
        return round(bmi, 2), cat
    except Exception:
        return None, None

def categorize_risk(prob):
    if prob < 0.33:
        return "Low"
    elif prob < 0.66:
        return "Moderate"
    else:
        return "High"

def build_sample_df(payload: dict):
    # make dataframe with single row using categorical_cols consistent with training
    sample_df = pd.DataFrame([{
        "age": payload["age"],
        "sex": payload["sex"],
        "cp": payload["cp"],
        "trestbps": payload["trestbps"],
        "chol": payload["chol"],
        "fbs": payload["fbs"],
        "restecg": payload["restecg"],
        "thalach": payload["thalach"],
        "exang": payload["exang"],
        "oldpeak": payload["oldpeak"],
        "slope": payload["slope"],
        "ca": payload["ca"],
        "thal": payload["thal"],
    }])
    sample_encoded = pd.get_dummies(sample_df, columns=CATEGORICAL_COLS, drop_first=True)
    # reindex to training columns and fill missing with 0
    sample_encoded = sample_encoded.reindex(columns=FEATURE_COLS, fill_value=0)
    return sample_encoded

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": MODEL is not None}

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if MODEL is None or SCALER is None:
        raise HTTPException(status_code=503, detail="Model not available")

    payload = req.dict()
    X_sample = build_sample_df(payload)
    X_scaled = SCALER.transform(X_sample)

    try:
        prob = float(MODEL.predict_proba(X_scaled)[0, 1])
        pred = int(MODEL.predict(X_scaled)[0])
    except Exception:
        pred = int(MODEL.predict(X_scaled)[0])
        prob = 1.0 if pred == 1 else 0.0

    bmi, bmi_cat = compute_bmi(req.weight_kg, req.height_cm)
    risk = categorize_risk(prob)

    insights = {}
    # simple rule-based hints (same logic as Streamlit)
    if req.trestbps > 140:
        insights["bp"] = "High resting BP (>140 mm Hg)"
    if req.chol > 240:
        insights["cholesterol"] = "Cholesterol > 240 mg/dL"
    if bmi is not None and bmi_cat in ["Overweight", "Obese"]:
        insights["bmi"] = f"{bmi_cat} (BMI={bmi})"
    if req.exang == 1:
        insights["exang"] = "Exercise induced angina reported"

    return PredictResponse(
        prediction=pred,
        probability=round(prob, 4),
        risk_level=risk,
        bmi=bmi,
        bmi_category=bmi_cat,
        insights=insights
    )

