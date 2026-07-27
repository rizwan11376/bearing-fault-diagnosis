"""FastAPI backend for bearing fault classification."""
from pathlib import Path
import pandas as pd
from joblib import load
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.features import FEATURE_COLUMNS, FAULT_DESCRIPTIONS

MODEL_PATH = Path(__file__).parent / "models" / "model.joblib"
artifact = load(MODEL_PATH)
pipeline = artifact["pipeline"]
label_encoder = artifact["label_encoder"]

app = FastAPI(title="Bearing Fault Classification API")


class VibrationInput(BaseModel):
    max: float
    min: float
    mean: float
    sd: float
    rms: float
    skewness: float
    kurtosis: float
    crest: float
    form: float


@app.get("/")
def root():
    return {"message": "Bearing Fault Classification API", "status": "running"}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": pipeline is not None}


@app.post("/predict")
def predict(data: VibrationInput):
    """Classify a bearing fault from 9 vibration features."""
    row = {col: getattr(data, col) for col in FEATURE_COLUMNS}
    df_input = pd.DataFrame([row])[FEATURE_COLUMNS]

    # Predict the class (a number), then decode to the fault name.
    pred_num = pipeline.predict(df_input)[0]
    fault_code = label_encoder.inverse_transform([pred_num])[0]

    # Per-class probabilities (probability=True enabled this).
    probs = pipeline.predict_proba(df_input)[0]
    confidence = float(probs.max())

    return {
        "fault_code": fault_code,
        "fault_description": FAULT_DESCRIPTIONS.get(fault_code, fault_code),
        "confidence": round(confidence, 4),
    }