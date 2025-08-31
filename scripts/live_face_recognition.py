# face_recognition.py
import cv2
import face_recognition
import joblib
import numpy as np
from config import CAMERA_INDEX, MODEL_DIR, ENCODING_FILE, distance_threshold
import os

MODEL_PATH = os.path.join(MODEL_DIR, "knn_model.joblib")

def recognize_faces():
    print("[INFO] Loading trained model...")
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}")

    knn_clf = joblib.load(MODEL_PATH)

    print("[INFO] Starting webcam for live face recognition...")
    cap = cv2.VideoCapture(CAMERA_INDEX)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Could not read from webcam")
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        boxes = face_recognition.face_locations(rgb_frame)
        encodings = face_recognition.face_encodings(rgb_frame, boxes)

        if encodings:
            closest_distances = knn_clf.kneighbors(encodings, n_neighbors=1)
            is_recognized = [dist[0] <= distance_threshold for dist in closest_distances[0]]
            predictions = knn_clf.predict(encodings)

            for (top, right, bottom, left), name, recog in zip(boxes, predictions, is_recognized):
                label = name if recog else "Unknown"
                color = (0, 255, 0) if recog else (0, 0, 255)
                cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                cv2.putText(frame, label, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        cv2.imshow("Face Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Webcam closed.")


if __name__ == "__main__":
    recognize_faces()