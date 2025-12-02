# app/main.py
import os
from pathlib import Path
from datetime import datetime
from typing import Optional, List, Dict, Any

import joblib
import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from sklearn.exceptions import NotFittedError
from fastapi.middleware.cors import CORSMiddleware

# -----------------------
# Paths & constants
# -----------------------
# Determine repo root (two levels up from this file: Heart_app/app -> Heart_app)
THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
MODEL_PATH_CANDIDATES = [
    REPO_ROOT / "models" / "pipeline_artifact.joblib",
    THIS_DIR / "../models/pipeline_artifact.joblib",
    THIS_DIR / "models/pipeline_artifact.joblib",
    REPO_ROOT / "pipeline_artifact.joblib",
]
LOG_FILE = REPO_ROOT / "predictions_log.csv"

# -----------------------
# App init
# -----------------------
app = FastAPI(title="Heart Health Risk API (rich output)")

# Allow CORS for dev; restrict in production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------
# Load artifact (robust)
# -----------------------
artifact = None
model = None
scaler = None
FEATURE_COLUMNS: List[str] = []
CATEGORICAL_COLS: List[str] = []

def find_and_load_artifact() -> None:
    global artifact, model, scaler, FEATURE_COLUMNS, CATEGORICAL_COLS
    art_path = None
    for p in MODEL_PATH_CANDIDATES:
        try:
            p = Path(p)
            if p.exists():
                art_path = p
                break
        except Exception:
            continue

    if art_path is None:
        print("No artifact found in candidates:", MODEL_PATH_CANDIDATES)
        return

    try:
        print(f"Loading artifact from {art_path}")
        artifact_local = joblib.load(art_path)
        artifact_local = dict(artifact_local) if isinstance(artifact_local, dict) else artifact_local
        artifact = artifact_local
        model = artifact_local.get("model")
        scaler = artifact_local.get("scaler")
        FEATURE_COLUMNS = list(artifact_local.get("feature_columns", []))
        CATEGORICAL_COLS = artifact_local.get(
            "categorical_cols",
            ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"],
        )
        print("Artifact loaded. Features:", len(FEATURE_COLUMNS))
    except Exception as e:
        print("Failed to load artifact:", e)
        artifact = None
        model = None
        scaler = None
        FEATURE_COLUMNS = []
        CATEGORICAL_COLS = []

# load on startup
find_and_load_artifact()

# -----------------------
# Input schema
# -----------------------
class InputPayload(BaseModel):
    age: int = Field(..., ge=0, le=120)
    sex: int = Field(..., ge=0, le=1)
    cp: int = Field(..., ge=0, le=3)
    trestbps: int = Field(..., ge=50, le=300)
    chol: int = Field(..., ge=50, le=1000)
    fbs: int = Field(..., ge=0, le=1)
    restecg: int = Field(..., ge=0, le=2)
    thalach: int = Field(..., ge=30, le=250)
    exang: int = Field(..., ge=0, le=1)
    oldpeak: float = Field(..., ge=0.0, le=10.0)
    slope: int = Field(..., ge=0, le=2)
    ca: int = Field(..., ge=0, le=3)
    thal: int = Field(..., ge=0, le=3)

    # optional metadata
    name: Optional[str] = None
    height_cm: Optional[float] = None
    weight_kg: Optional[float] = None

# -----------------------
# Helpers (matching Streamlit logic)
# -----------------------
def categorize_risk(prob: float) -> str:
    if prob < 0.33:
        return "Low"
    elif prob < 0.66:
        return "Moderate"
    else:
        return "High"

def compute_bmi(weight_kg: float, height_cm: float) -> (Optional[float], Optional[str]):
    if (weight_kg is None) or (height_cm is None) or height_cm <= 0:
        return None, None
    height_m = height_cm / 100.0
    bmi = weight_kg / (height_m ** 2)
    if bmi < 18.5:
        category = "Underweight"
    elif bmi < 25:
        category = "Normal"
    elif bmi < 30:
        category = "Overweight"
    else:
        category = "Obese"
    return round(bmi, 1), category

def build_sample_df(raw: dict) -> pd.DataFrame:
    """
    One-hot encode categorical cols and reindex to saved feature columns.
    """
    df = pd.DataFrame([raw])
    # ensure categorical columns exist
    df_encoded = pd.get_dummies(df, columns=CATEGORICAL_COLS, drop_first=True)
    # reindex to model's expected columns
    if FEATURE_COLUMNS:
        df_encoded = df_encoded.reindex(columns=FEATURE_COLUMNS, fill_value=0)
    return df_encoded

def generate_insights(payload: dict, bmi: Optional[float], bmi_cat: Optional[str]) -> List[str]:
    insights = []
    trestbps = payload.get("trestbps")
    chol = payload.get("chol")
    exang = payload.get("exang")

    if trestbps is not None and trestbps > 140:
        insights.append("Resting blood pressure is on the higher side (> 140 mm Hg).")
    if chol is not None and chol > 240:
        insights.append("Cholesterol level is in a high range (> 240 mg/dl).")
    if bmi is not None and bmi_cat in ("Overweight", "Obese"):
        insights.append("BMI suggests overweight/obesity; regular activity and diet changes may help.")
    if exang == 1:
        insights.append("Exercise-induced angina reported; discuss with a doctor.")
    if not insights:
        insights.append("Inputs do not flag extreme ranges, but only a doctor can properly assess your health.")
    return insights

def human_readable_labels(payload: dict) -> Dict[str, Any]:
    # Map a few fields to human-readable strings (same labels used in Streamlit)
    labels = {}
    labels["sex_label"] = "Male" if payload.get("sex") == 1 else "Female"
    cp_map = {
        0: "Typical angina",
        1: "Atypical angina",
        2: "Non-anginal pain",
        3: "Asymptomatic",
    }
    labels["cp_label"] = cp_map.get(payload.get("cp"), str(payload.get("cp")))
    restecg_map = {0: "Normal", 1: "ST-T wave abnormality", 2: "Left ventricular hypertrophy"}
    labels["restecg_label"] = restecg_map.get(payload.get("restecg"), str(payload.get("restecg")))
    slope_map = {0: "Upsloping", 1: "Flat", 2: "Downsloping"}
    labels["slope_label"] = slope_map.get(payload.get("slope"), str(payload.get("slope")))
    thal_map = {0: "Unknown", 1: "Normal", 2: "Fixed defect", 3: "Reversible defect"}
    labels["thal_label"] = thal_map.get(payload.get("thal"), str(payload.get("thal")))
    return labels

def save_prediction_log(row: dict) -> None:
    # Append a row dict to the CSV at REPO_ROOT/predictions_log.csv
    df_row = pd.DataFrame([row])
    if LOG_FILE.exists():
        try:
            df_old = pd.read_csv(LOG_FILE)
            df_new = pd.concat([df_old, df_row], ignore_index=True)
        except Exception:
            # if reading fails, overwrite with new
            df_row.to_csv(LOG_FILE, index=False)
            return
    else:
        df_new = df_row
    df_new.to_csv(LOG_FILE, index=False)

# -----------------------
# Endpoints
# -----------------------
@app.get("/")
def root():
    return {"status": "ok", "time": datetime.utcnow().isoformat()}

@app.post("/predict")
def predict(payload: InputPayload):
    # Validate model loaded
    if model is None or scaler is None or not FEATURE_COLUMNS:
        raise HTTPException(status_code=500, detail="Model artifact not loaded on server. Ensure pipeline_artifact.joblib is present in models/")

    # Convert to raw dict and remove metadata for model input
    raw = payload.dict()
    meta_keys = ["name", "height_cm", "weight_kg"]
    raw_for_model = {k: v for k, v in raw.items() if k not in meta_keys}

    try:
        # Build input DataFrame and scale
        X_sample = build_sample_df(raw_for_model)
        X_scaled = scaler.transform(X_sample)

        prob = float(model.predict_proba(X_scaled)[0, 1])
        pred_class = int(model.predict(X_scaled)[0])
        risk = categorize_risk(prob)

        # BMI
        bmi, bmi_cat = compute_bmi(payload.weight_kg, payload.height_cm)

        # Insights and labels
        insights = generate_insights(raw_for_model, bmi, bmi_cat)
        labels = human_readable_labels(raw_for_model)

        # prepare saved log row
        log_row = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "name": payload.name or "Anonymous",
            "age": payload.age,
            "sex": payload.sex,
            "sex_label": labels.get("sex_label"),
            "cp": payload.cp,
            "cp_label": labels.get("cp_label"),
            "trestbps": payload.trestbps,
            "chol": payload.chol,
            "fbs": payload.fbs,
            "restecg": payload.restecg,
            "restecg_label": labels.get("restecg_label"),
            "thalach": payload.thalach,
            "exang": payload.exang,
            "oldpeak": payload.oldpeak,
            "slope": payload.slope,
            "slope_label": labels.get("slope_label"),
            "ca": payload.ca,
            "thal": payload.thal,
            "thal_label": labels.get("thal_label"),
            "height_cm": payload.height_cm,
            "weight_kg": payload.weight_kg,
            "bmi": bmi,
            "bmi_category": bmi_cat,
            "predicted_class": pred_class,
            "probability": prob,
            "risk_category": risk,
            "insights": "|".join(insights),  # stored as pipe-separated for CSV; API returns list
        }

        # Save to CSV (persist history)
        try:
            save_prediction_log(log_row)
            saved = True
        except Exception as e:
            saved = False
            print("Warning: failed to save log:", e)

        # Build response (rich)
        response = {
            "predicted_class": pred_class,
            "probability": prob,
            "probability_pct": f"{prob:.1%}",
            "risk_category": risk,
            "bmi": bmi,
            "bmi_category": bmi_cat,
            "insights": insights,
            "labels": labels,
            "timestamp": log_row["timestamp"],
            "saved": saved,
            # include raw input echo and a minimal summary
            "input": {
                "age": payload.age,
                "sex": payload.sex,
                "cp": payload.cp,
                "trestbps": payload.trestbps,
                "chol": payload.chol,
                "fbs": payload.fbs,
                "restecg": payload.restecg,
                "thalach": payload.thalach,
                "exang": payload.exang,
                "oldpeak": payload.oldpeak,
                "slope": payload.slope,
                "ca": payload.ca,
                "thal": payload.thal,
            },
        }
        return response

    except NotFittedError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/history")
def get_history(name: Optional[str] = Query(None, description="Filter by name (case-insensitive)"),
                limit: Optional[int] = Query(None, ge=1, description="Limit number of rows returned")):
    """
    Return saved prediction history as JSON. Optional 'name' filters by name (case-insensitive).
    """
    if not LOG_FILE.exists():
        return {"count": 0, "records": []}

    try:
        df = pd.read_csv(LOG_FILE)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read log file: {e}")

    if name and name.strip():
        df = df[df["name"].str.lower() == name.strip().lower()]

    df = df.sort_values("timestamp", ascending=False)

    if limit:
        df = df.head(limit)

    # Convert insights back to list
    def convert_row(r):
        insights_raw = r.get("insights", "")
        insights_list = (str(insights_raw).split("|")) if pd.notna(insights_raw) and insights_raw != "" else []
        return {
            "timestamp": r.get("timestamp"),
            "name": r.get("name"),
            "age": int(r.get("age")) if pd.notna(r.get("age")) else None,
            "sex": int(r.get("sex")) if pd.notna(r.get("sex")) else None,
            "sex_label": r.get("sex_label"),
            "predicted_class": int(r.get("predicted_class")) if pd.notna(r.get("predicted_class")) else None,
            "probability": float(r.get("probability")) if pd.notna(r.get("probability")) else None,
            "risk_category": r.get("risk_category"),
            "bmi": float(r.get("bmi")) if pd.notna(r.get("bmi")) else None,
            "bmi_category": r.get("bmi_category"),
            "insights": insights_list,
        }

    records = [convert_row(row) for _, row in df.iterrows()]
    return {"count": len(records), "records": records}

# -----------------------
# On startup print helpful info
# -----------------------
@app.on_event("startup")
def startup_event():
    print("FastAPI Heart Health Risk API starting...")
    if model is None:
        print("Warning: model artifact not loaded. Predictions will NOT work until artifact is available.")
    else:
        print("Model ready. Features count:", len(FEATURE_COLUMNS))
    print("Log file (history) at:", LOG_FILE)


