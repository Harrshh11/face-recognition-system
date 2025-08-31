# face_encoding.py
import os
import cv2
import face_recognition
import pickle
from config import FACE_DATA_DIR, ENCODING_FILE


known_encodings = []
known_names = []

def generate_encodings():
    print("[INFO] Generating face encodings...")

    for person_name in os.listdir(FACE_DATA_DIR):
        person_dir = os.path.join(FACE_DATA_DIR, person_name)

        if not os.path.isdir(person_dir):
            continue

        for image_name in os.listdir(person_dir):
            image_path = os.path.join(person_dir, image_name)
            image = cv2.imread(image_path)

            if image is None:
                print(f"[WARNING] Skipping unreadable image: {image_path}")
                continue

            try:
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                boxes = face_recognition.face_locations(rgb, model="hog")
                encodings = face_recognition.face_encodings(rgb, boxes)

                for encoding in encodings:
                    known_encodings.append(encoding)
                    known_names.append(person_name)

            except Exception as e:
                print(f"[ERROR] Failed to process {image_path}: {e}")
                continue

    # Save encodings to disk
    print(f"[INFO] Saving encodings to {ENCODING_FILE}")
    with open(ENCODING_FILE, "wb") as f:
        pickle.dump({"encodings": known_encodings, "names": known_names}, f)

    print("[INFO] Encoding generation completed.")


if __name__ == "__main__":
    generate_encodings()
