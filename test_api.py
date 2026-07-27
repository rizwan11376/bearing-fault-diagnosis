"""Test the bearing fault /predict endpoint."""
import requests

# A sample from the Normal class (low kurtosis, low crest = healthy).
normal_sample = {
    "max": 0.2, "min": -0.2, "mean": 0.014, "sd": 0.065, "rms": 0.065,
    "skewness": -0.1, "kurtosis": -0.2, "crest": 3.0, "form": 4.5,
}

# A sample resembling a severe outer-race fault (high kurtosis/crest).
fault_sample = {
    "max": 4.8, "min": -5.0, "mean": 0.02, "sd": 1.05, "rms": 1.05,
    "skewness": 0.0, "kurtosis": 4.0, "crest": 4.5, "form": 55.0,
}

for name, sample in [("Normal-like", normal_sample), ("Fault-like", fault_sample)]:
    r = requests.post("http://127.0.0.1:8000/predict", json=sample)
    print(f"{name}: {r.status_code} -> {r.json()}")