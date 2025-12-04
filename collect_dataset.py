import cv2
import os
import numpy as np

def collect_faces():
    """Simple face collection from webcam"""
    # Create datasets folder
    if not os.path.exists('dataset'):
        os.makedirs('dataset')

    # Load Haar cascade
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    # Start webcam
    cap = cv2.VideoCapture(0)

    name = input("Enter your name: ")
    count = 0

    print("Press 'SPACE' to capture, 'ESC' to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        # Draw rectangles
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

        cv2.imshow('Face Collection', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break
        elif key == 32 and len(faces) > 0:  # SPACE
            # Save the detected face
            for (x, y, w, h) in faces:
                face_img = gray[y:y+h, x:x+w]
                face_img = cv2.resize(face_img, (100, 100))
                filename = f'dataset/{name}_{count}.jpg'
                cv2.imwrite(filename, face_img)
                count += 1
                print(f'Saved {filename}')
                break  # Save only one face per space press

    cap.release()
    cv2.destroyAllWindows()
    print(f'Collected {count} face images for {name}')

if __name__ == "__main__":
    collect_faces()