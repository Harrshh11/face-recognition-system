# utils.py
import os
import pickle
import joblib

# Load saved encodings
def load_encodings(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Encodings not found at {path}")
    with open(path, "rb") as f:
        return pickle.load(f)

# Load trained model
def load_model(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found at {path}")
    return joblib.load(path)

# Create directories if they don't exist
def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
