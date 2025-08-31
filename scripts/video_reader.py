# video_reader.py
import cv2
import face_recognition
import joblib
import os
import numpy as np
from config import MODEL_DIR, distance_threshold

MODEL_PATH = os.path.join(MODEL_DIR, "knn_model.joblib")


def recognize_faces_in_video(video_path):
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    print("[INFO] Loading model...")
    knn_clf = joblib.load(MODEL_PATH)

    cap = cv2.VideoCapture(video_path)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        boxes = face_recognition.face_locations(rgb)
        encodings = face_recognition.face_encodings(rgb, boxes)

        if encodings:
            closest_distances = knn_clf.kneighbors(encodings, n_neighbors=1)
            is_recognized = [dist[0] <= distance_threshold for dist in closest_distances[0]]
            predictions = knn_clf.predict(encodings)

            for (top, right, bottom, left), name, recog in zip(boxes, predictions, is_recognized):
                label = name if recog else "Unknown"
                color = (0, 255, 0) if recog else (0, 0, 255)
                cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                cv2.putText(frame, label, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        cv2.imshow("Video Face Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Video recognition ended.")


if __name__ == "__main__":
    path = input("Enter full path to video file: ").strip()
    recognize_faces_in_video(path)
