# ⚙️ Bearing Fault Diagnosis System

🔗 **[Live Demo](https://bearing-fault-diagnosis-mnbshw8hshohfrp8sqnfky.streamlit.app/)**

A machine-learning system that classifies rolling-element bearing faults from vibration signal features. A **Support Vector Machine** distinguishes 10 bearing conditions — healthy plus three fault types at three severities each — served through a **FastAPI** backend and an interactive **Streamlit** dashboard.

---

## Overview

Rolling-bearing failure is a leading cause of rotating-machinery breakdown. Detecting a fault early — and identifying its *type and severity* — lets maintenance act before catastrophic failure. This project trains a multiclass classifier on vibration data from the **Case Western Reserve University (CWRU) bearing test rig**, using hand-crafted time-domain signal features and a Support Vector Machine.

It is the third in a portfolio spanning binary classification, regression, and now **multiclass classification with a new model family (SVM)** — deliberately chosen to demonstrate breadth of technique.

## The Problem

- **Task:** Multiclass classification — identify the bearing condition
- **Dataset:** CWRU Bearing Data (48 kHz, drive-end accelerometer, motor load 1)
- **Samples:** 2,300 windows of 2,048 vibration samples each, perfectly balanced (230 per class)
- **Classes (10):**

| Condition | Severities |
|---|---|
| Normal (healthy) | — |
| Ball fault | 0.007", 0.014", 0.021" |
| Inner race fault | 0.007", 0.014", 0.021" |
| Outer race fault | 0.007", 0.014", 0.021" |

## Features — Vibration Signal Descriptors

Each 2,048-sample window is summarised by **9 time-domain statistical features**. These encode the vibration characteristics that distinguish a healthy bearing from a faulty one:

| Feature | Meaning | Fault relevance |
|---|---|---|
| **kurtosis** | "Peakedness" of the signal | The classic bearing indicator — faults create sharp impulses that spike kurtosis |
| **crest** | Crest factor (peak / RMS) | Impulsiveness; high crest signals sharp fault impacts |
| **rms** | Root mean square | Overall vibration energy; rises as faults worsen |
| **sd** | Standard deviation | Signal spread (energy) |
| **skewness** | Asymmetry | Shifts with directional fault impacts |
| max, min, mean, form | Amplitude descriptors | Basic waveform characteristics |

A healthy bearing produces near-Gaussian vibration; a spalled bearing hammers periodic impulses each time a rolling element strikes the defect, elevating kurtosis and crest factor. This physical grounding is why time-domain features are effective for bearing diagnosis.

## Key Design Decisions

**Support Vector Machine with feature scaling.** SVMs are distance-based, so features must be on comparable scales. The vibration features span enormous ranges (kurtosis 0–30, mean ~0.02), making `StandardScaler` **essential** — without it, the SVM would be dominated by high-magnitude features. This contrasts with tree ensembles, which are scale-invariant.

**Linear kernel over RBF.** Although 2D projections of the features looked non-linear, in the full 9-dimensional space the 10 classes are largely **linearly separable** — the tuned linear SVM (C=5) outperformed the RBF kernel. High-dimensional spaces are often more linearly separable than any 2D view suggests.

**Honest model comparison.** A Random Forest scored marginally higher in cross-validation (96.9% vs the SVM's 95.5%). The SVM was selected to demonstrate a different model family from the tree-based approaches used in the author's other projects; the ~1.4% difference is small and the SVM's performance is excellent.

## Results (Held-out Test Set)

| Metric | Value |
|---|---|
| Accuracy | **95.2%** |
| Macro-F1 | **0.953** |

**Per-class performance:** Perfect recall (100%) on Normal, all three Inner Race faults, and most Outer Race faults. Not a single healthy bearing was misclassified as faulty, nor any fault as healthy — the critical safety requirement in condition monitoring.

### Key Finding — Where the Model Struggles

Misclassifications concentrated almost entirely among **rolling-element (Ball) faults**, which were occasionally confused with each other and with outer-race faults. This is consistent with the well-established difficulty of ball-fault detection: a rolling-element defect contacts the races only intermittently as it spins and slips, producing a **weaker, less periodic vibration signature** than inner- or outer-race faults, which strike predictably every revolution.

In other words, the model performs excellently on the faults that are physically distinctive and struggles precisely where a human diagnostician would also find the signal ambiguous — an encouraging sign that it has learned genuine physical patterns rather than artefacts.

## Architecture

```
User enters 9 vibration features in Streamlit
            │  (model loaded directly)
            ▼
StandardScaler → Linear SVM (C=5)
            │
   Predicted fault class + per-class confidence
```

The FastAPI backend (`api.py`) exposes the same model as a REST API returning the fault code, a human-readable description, and a confidence score.

## Project Structure

```
bearing-fault-diagnosis/
├── data/
│   └── feature_time_48k_2048_load_1.csv   extracted vibration features
├── models/
│   └── model.joblib          SVM pipeline + label encoder
├── notebooks/
│   └── 01_bearing_fault_classification.ipynb
├── src/
│   └── features.py           feature list, labels, ranges, fault descriptions
├── tests/
│   └── test_api.py
├── api.py                    FastAPI backend
├── streamlit_app.py          Streamlit dashboard
├── requirements.txt
└── README.md
```

## Installation

```bash
git clone https://github.com/rizwan11376/bearing-fault-diagnosis.git
cd bearing-fault-diagnosis

python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows PowerShell
# source .venv/bin/activate       # macOS / Linux

pip install -r requirements.txt
```

## Running Locally

**Streamlit dashboard:**
```bash
python -m streamlit run streamlit_app.py
# opens http://localhost:8501
```

**FastAPI backend (optional):**
```bash
python -m uvicorn api:app --reload
# serves http://127.0.0.1:8000
```

## API Reference

**POST /predict**
```json
{
  "max": 0.704, "min": -0.694, "mean": 0.028, "sd": 0.183, "rms": 0.185,
  "skewness": -0.068, "kurtosis": 0.429, "crest": 3.806, "form": 6.676
}
```
Response:
```json
{
  "fault_code": "IR_014_1",
  "fault_description": "Inner race fault — 0.014 inch",
  "confidence": 0.97
}
```

## Limitations

- Trained on a single motor load (load 1) from one test rig; generalisation to other machines would require retraining or domain adaptation.
- Ball-fault severity is the hardest to distinguish (see Key Finding) — high-confidence ball-fault predictions are more reliable than low-confidence ones.
- Uses pre-extracted time-domain features; a future extension would extract features directly from raw vibration signals, and compare against a deep-learning approach on the raw waveforms.

## Tech Stack

Python · scikit-learn (SVM) · pandas · NumPy · FastAPI · Streamlit · joblib

---

*A multiclass classification project demonstrating support vector machines, feature scaling, per-class evaluation, and domain-grounded error analysis. Developed by Rizwan Ullah as a project for AI/ML training.*
