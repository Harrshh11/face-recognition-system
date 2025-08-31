# face_detection.py
import cv2
from config import HAAR_CASCADE_PATH, CAMERA_INDEX


face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + HAAR_CASCADE_PATH)

def test_face_detection():
    print("[INFO] Starting webcam for face detection test...")
    cap = cv2.VideoCapture(CAMERA_INDEX)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Could not read from webcam")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            cv2.putText(frame, "Face", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

        cv2.imshow("Face Detection Test", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Detection test completed.")


if __name__ == "__main__":
    test_face_detection()
