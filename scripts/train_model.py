# train_model.py
import pickle
import os
from sklearn import neighbors
import joblib
from config import ENCODING_FILE, MODEL_DIR

MODEL_PATH = os.path.join(MODEL_DIR, "knn_model.joblib")

def train_model():
    print("[INFO] Loading face encodings...")
    if not os.path.exists(ENCODING_FILE):
        raise FileNotFoundError(f"Encoding file not found: {ENCODING_FILE}")

    with open(ENCODING_FILE, "rb") as f:
        data = pickle.load(f)

    print("[INFO] Training KNN classifier...")
    knn_clf = neighbors.KNeighborsClassifier(n_neighbors=3, weights='distance')
    knn_clf.fit(data["encodings"], data["names"])

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(knn_clf, MODEL_PATH)
    print(f"[INFO] Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    train_model()
