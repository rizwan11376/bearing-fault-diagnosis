"""Shared definitions for the bearing fault classification model."""

# The 9 vibration features the model expects, in order.
FEATURE_COLUMNS = ["max", "min", "mean", "sd", "rms",
                   "skewness", "kurtosis", "crest", "form"]

# Human-readable labels for the GUI.
FEATURE_LABELS = {
    "max":      "Maximum amplitude",
    "min":      "Minimum amplitude",
    "mean":     "Mean",
    "sd":       "Standard deviation",
    "rms":      "RMS (vibration energy)",
    "skewness": "Skewness",
    "kurtosis": "Kurtosis (impulsiveness)",
    "crest":    "Crest factor (peak/RMS)",
    "form":     "Form factor",
}

# Input ranges for GUI widgets, from the training data.
# (min, max, default) — default is the training mean.
FEATURE_RANGES = {
    "max":      (0.1, 7.0, 1.575),
    "min":      (-6.5, -0.1, -1.551),
    "mean":     (0.002, 0.040, 0.016),
    "sd":       (0.05, 1.3, 0.342),
    "rms":      (0.05, 1.3, 0.342),
    "skewness": (-1.2, 1.2, -0.042),
    "kurtosis": (-1.0, 31.0, 2.664),
    "crest":    (2.4, 9.0, 4.173),
    "form":     (3.4, 315.0, 26.545),
}

# Readable names for the 10 fault classes (for display).
FAULT_DESCRIPTIONS = {
    "Normal_1":   "Normal (healthy bearing)",
    "Ball_007_1": "Ball fault — 0.007 inch",
    "Ball_014_1": "Ball fault — 0.014 inch",
    "Ball_021_1": "Ball fault — 0.021 inch",
    "IR_007_1":   "Inner race fault — 0.007 inch",
    "IR_014_1":   "Inner race fault — 0.014 inch",
    "IR_021_1":   "Inner race fault — 0.021 inch",
    "OR_007_6_1": "Outer race fault — 0.007 inch",
    "OR_014_6_1": "Outer race fault — 0.014 inch",
    "OR_021_6_1": "Outer race fault — 0.021 inch",
}