# main.py
import os

print("""
============== FACE RECOGNITION SYSTEM ==============
1. Collect Face Data
2. Generate Face Encodings
3. Train Recognition Model
4. Live Face Recognition (Webcam)
5. Face Detection Test
6. Recognize Faces in a Video File
0. Exit
======================================================
""")

choice = input("Enter your choice: ")

if choice == '1':
    os.system("python scripts/face_data_collection.py")
elif choice == '2':
    os.system("python scripts/face_encoding.py")
elif choice == '3':
    os.system("python scripts/train_model.py")
elif choice == '4':
    os.system("python scripts/face_recognition.py")
elif choice == '5':
    os.system("python scripts/face_detection.py")
elif choice == '6':
    os.system("python scripts/video_reader.py")
elif choice == '0':
    print("Exiting... Goodbye!")
else:
    print("Invalid choice. Please run the program again.")
