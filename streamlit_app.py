"""Streamlit frontend for the Bearing Fault Classification model."""
import streamlit as st
import pandas as pd
from pathlib import Path
from joblib import load

from src.features import (FEATURE_COLUMNS, FEATURE_LABELS, FEATURE_RANGES,
                          FAULT_DESCRIPTIONS)

# --- Page config ---------------------------------------------------------
st.set_page_config(
    page_title="Bearing Fault Diagnosis",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Styling (industrial dark theme) -------------------------------------
st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(160deg, #12100f 0%, #241c17 100%); }
    .stApp h1, .stApp h2, .stApp h3, .stApp h4,
    .stApp p, .stApp label, .stApp .stMarkdown { color: #f0e9e2 !important; }
    [data-testid="stSidebar"] { background: #17120f !important; }
    [data-testid="stSidebar"] * { color: #f0e9e2 !important; }
    [data-testid="stMetricValue"] { color: #e0952a !important; font-size: 1.9rem !important; }
    [data-testid="stMetricLabel"] { color: #b5a595 !important; }
    [data-testid="stNumberInput"] input {
        background-color: #2a201a !important; color: #f0e9e2 !important;
        border: 1px solid #4a3a2c !important;
    }
    .stButton > button {
        background: linear-gradient(90deg, #d97706, #b45309) !important;
        color: white !important; border: none !important;
        font-weight: 600 !important; letter-spacing: 0.3px;
    }
    [data-testid="stExpander"] summary { color: #f0e9e2 !important; }
    .result-card {
        background: #2a201a; border: 1px solid #4a3a2c; border-radius: 12px;
        padding: 20px 24px; margin: 8px 0; color: #f0e9e2;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Load model once -----------------------------------------------------
@st.cache_resource
def load_model():
    path = Path(__file__).parent / "models" / "model.joblib"
    return load(path)

artifact = load_model()
pipeline = artifact["pipeline"]
label_encoder = artifact["label_encoder"]

# --- Example presets (set defaults BEFORE widgets render) ----------------
EXAMPLES = {
    "healthy": {"max": 0.2, "min": -0.2, "mean": 0.014, "sd": 0.065, "rms": 0.065,
                "skewness": -0.1, "kurtosis": -0.2, "crest": 3.0, "form": 4.5},
    "ir_fault": {"max": 0.704, "min": -0.694, "mean": 0.028, "sd": 0.183, "rms": 0.185,
                 "skewness": -0.068, "kurtosis": 0.429, "crest": 3.806, "form": 6.676},
    "or_severe": {"max": 4.8, "min": -5.0, "mean": 0.02, "sd": 1.05, "rms": 1.05,
                  "skewness": 0.0, "kurtosis": 4.0, "crest": 4.5, "form": 55.0},
}

# Initialise session-state defaults for each feature (once).
for feat in FEATURE_COLUMNS:
    if feat not in st.session_state:
        st.session_state[feat] = float(FEATURE_RANGES[feat][2])


def load_example(name):
    for feat, val in EXAMPLES[name].items():
        st.session_state[feat] = float(val)


def bearing_icon(size: int = 80) -> str:
    return f"""
    <svg width="{size}" height="{size}" viewBox="0 0 100 100" xmlns="http://www.w3.org/2000/svg">
      <circle cx="50" cy="50" r="46" fill="none" stroke="#4a3a2c" stroke-width="5"/>
      <circle cx="50" cy="50" r="30" fill="none" stroke="#4a3a2c" stroke-width="5"/>
      <circle cx="50" cy="50" r="12" fill="#b5a595"/>
      <g fill="#e0952a">
        <circle cx="50" cy="12" r="6"/><circle cx="50" cy="88" r="6"/>
        <circle cx="12" cy="50" r="6"/><circle cx="88" cy="50" r="6"/>
        <circle cx="23" cy="23" r="6"/><circle cx="77" cy="77" r="6"/>
        <circle cx="77" cy="23" r="6"/><circle cx="23" cy="77" r="6"/>
      </g>
    </svg>
    """


# --- Sidebar -------------------------------------------------------------
with st.sidebar:
    st.markdown(bearing_icon(64), unsafe_allow_html=True)
    st.markdown("### Bearing Fault Diagnosis")
    st.markdown(
        "<p style='font-size:0.85rem;'>Vibration-based rolling-bearing fault "
        "classification using machine learning.</p>",
        unsafe_allow_html=True,
    )
    st.divider()
    st.markdown("<p style='color:#e0952a; font-weight:700; margin-bottom:0;'>MODEL</p>"
                "<p style='font-size:0.85rem; margin-top:2px;'>Linear SVM (C=5) with feature scaling</p>",
                unsafe_allow_html=True)
    st.markdown("<p style='color:#e0952a; font-weight:700; margin-bottom:0;'>ACCURACY (test)</p>"
                "<p style='font-size:0.85rem; margin-top:2px;'>95.2% &nbsp;|&nbsp; Macro-F1 0.953</p>",
                unsafe_allow_html=True)
    st.markdown("<p style='color:#e0952a; font-weight:700; margin-bottom:0;'>CLASSES</p>"
                "<p style='font-size:0.85rem; margin-top:2px;'>10 (Normal + Ball / Inner / Outer race, "
                "3 severities each)</p>",
                unsafe_allow_html=True)
    st.divider()
    st.markdown(
        "<p style='font-size:0.8rem; color:#b5a595;'>Developed by</p>"
        "<p style='font-size:1.05rem; font-weight:700; margin-top:-10px;'>Rizwan Ullah</p>"
        "<p style='font-size:0.8rem; color:#b5a595; margin-top:-8px;'>A project for AI/ML Training</p>",
        unsafe_allow_html=True,
    )
    


# --- Header --------------------------------------------------------------
h1, h2 = st.columns([1, 6])
with h1:
    st.markdown(bearing_icon(85), unsafe_allow_html=True)
with h2:
    st.title("Bearing Fault Diagnosis System")
    st.markdown(
        "Classify rolling-element bearing faults from vibration signal features. "
        "Based on the Case Western Reserve University (CWRU) bearing dataset."
    )

st.divider()

# --- Input panel ---------------------------------------------------------
st.subheader("Vibration Signal Features")

st.markdown(
    "<div style='background:#2a201a; border-left:4px solid #e0952a; "
    "border-radius:6px; padding:10px 14px; margin-bottom:10px;'>"
    "<b style='color:#e0952a;'>How to use:</b> "
    "<span style='color:#d0c3b5;'>Enter the 9 features extracted from a "
    "2048-sample vibration window, staying within the expected range shown under "
    "each field. Rising kurtosis and crest factor signal an impulsive (likely "
    "faulty) bearing. Or load an example below to test instantly.</span></div>",
    unsafe_allow_html=True,
)

# Example preset buttons
ex1, ex2, ex3 = st.columns(3)
ex1.button("📋 Load Healthy Example", use_container_width=True,
           on_click=load_example, args=("healthy",))
ex2.button("📋 Load Inner-Race Fault", use_container_width=True,
           on_click=load_example, args=("ir_fault",))
ex3.button("📋 Load Severe Outer-Race", use_container_width=True,
           on_click=load_example, args=("or_severe",))

st.markdown("<br>", unsafe_allow_html=True)

inputs = {}
cols = st.columns(3)
for i, feature in enumerate(FEATURE_COLUMNS):
    low, high, default = FEATURE_RANGES[feature]
    with cols[i % 3]:
        inputs[feature] = st.number_input(
            FEATURE_LABELS[feature],
            min_value=float(low), max_value=float(high),
            step=0.001, format="%.3f",
            key=feature,
            help=f"Valid range: {low} to {high}. Values far outside typical "
                 f"operating conditions may give unreliable predictions.",
        )
        st.markdown(
            f"<p style='color:#8a7a6a; font-size:0.72rem; margin-top:-8px;'>"
            f"Expected range: {low} to {high}</p>",
            unsafe_allow_html=True,
        )

st.divider()

# --- Model details -------------------------------------------------------
with st.expander("🔬 Model & Methodology Details"):
    st.markdown(
        """
        **Algorithm:** Linear Support Vector Machine (SVM) with StandardScaler.
        SVMs find optimal separating boundaries between classes; feature scaling
        is essential because the vibration features span very different ranges
        (kurtosis 0-30 vs mean ~0.02).

        **Why SVM:** In the full 9-feature space the 10 fault classes are largely
        linearly separable - the linear kernel outperformed the RBF kernel.

        **Features (9 time-domain):** max, min, mean, standard deviation, RMS,
        skewness, kurtosis, crest factor, form factor - extracted from 2048-sample
        vibration windows at 48 kHz.

        **Validation:** 5-fold stratified cross-validation on balanced classes
        (230 samples each), then a single held-out test evaluation.

        **Key finding:** The model achieves perfect recall on Normal, all Inner
        Race, and most Outer Race faults. Misclassifications concentrate among
        rolling-element (Ball) faults - consistent with the known difficulty of
        ball-fault detection, where intermittent contact produces weaker, less
        periodic vibration signatures than race faults.
        """
    )
    c1, c2 = st.columns(2)
    c1.metric("Test Accuracy", "95.2%")
    c2.metric("Macro-F1", "0.953")

# --- Prediction ----------------------------------------------------------
st.subheader("Diagnosis")

if st.button("🔍 Diagnose Bearing Condition", type="primary", use_container_width=True):
    df_input = pd.DataFrame([inputs])[FEATURE_COLUMNS]

    pred_num = pipeline.predict(df_input)[0]
    fault_code = label_encoder.inverse_transform([pred_num])[0]
    fault_desc = FAULT_DESCRIPTIONS.get(fault_code, fault_code)

    probs = pipeline.predict_proba(df_input)[0]
    confidence = float(probs.max())

    is_normal = fault_code.startswith("Normal")
    colour = "#4ade80" if is_normal else "#e0952a"
    st.markdown(
        f"<div class='result-card'>"
        f"<span style='color:#b5a595; font-size:0.9rem;'>PREDICTED CONDITION</span><br>"
        f"<span style='color:{colour}; font-size:1.6rem; font-weight:700;'>{fault_desc}</span><br>"
        f"<span style='color:#b5a595;'>Confidence: {confidence*100:.1f}%</span>"
        f"</div>",
        unsafe_allow_html=True,
    )

    st.markdown("<p style='color:#b5a595; margin-top:12px;'>Top predictions:</p>",
                unsafe_allow_html=True)
    class_names = label_encoder.classes_
    prob_df = pd.DataFrame({"fault": class_names, "probability": probs})
    prob_df = prob_df.sort_values("probability", ascending=False).head(3)
    for _, r in prob_df.iterrows():
        desc = FAULT_DESCRIPTIONS.get(r["fault"], r["fault"])
        st.markdown(f"**{desc}** - {r['probability']*100:.1f}%")
        st.progress(float(r["probability"]))
else:
    st.info("Enter the vibration features above (or load an example) and click Diagnose.")