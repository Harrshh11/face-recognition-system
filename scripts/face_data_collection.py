# face_data_collection.py
import cv2
import os
from config import FACE_DATA_DIR, HAAR_CASCADE_PATH, IMAGE_WIDTH, IMAGE_HEIGHT


face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + HAAR_CASCADE_PATH)

def collect_face_data(user_name, sample_count=30):
    user_folder = os.path.join(FACE_DATA_DIR, user_name)
    os.makedirs(user_folder, exist_ok=True)

    cap = cv2.VideoCapture(0)
    count = 0

    print(f"[INFO] Collecting face data for: {user_name}")
    print("[INFO] Press 'q' to quit early")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to grab frame")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

        for (x, y, w, h) in faces:
            face = gray[y:y+h, x:x+w]
            face_resized = cv2.resize(face, (IMAGE_WIDTH, IMAGE_HEIGHT))
            img_path = os.path.join(user_folder, f"{count}.jpg")
            cv2.imwrite(img_path, face_resized)
            count += 1

            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, f"Image {count}/{sample_count}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

        cv2.imshow("Collecting Faces", frame)

        if cv2.waitKey(1) & 0xFF == ord('q') or count >= sample_count:
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"[INFO] Face data collection complete. {count} images saved.")


if __name__ == "__main__":
    name = input("Enter your name (used as folder name): ").strip()
    collect_face_data(name)
