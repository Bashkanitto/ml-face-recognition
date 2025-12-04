import cv2
import os
import pickle
import numpy as np
import time

class FaceRecognitionSystem:
    def __init__(self):
        # Load the face cascade
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.model_data = None
        self.load_model()

        # Performance optimizations
        self.frame_skip = 2
        self.frame_count = 0
        self.last_recognition_time = 0
        self.recognition_interval = 0.1  # Recognize every 100ms

    def load_model(self):
        """Load the trained face recognition model"""
        if os.path.exists('recognizer.pkl'):
            with open('recognizer.pkl', 'rb') as f:
                self.model_data = pickle.load(f)
            print("✅ Model loaded successfully!")
            print(f"👤 People in database: {list(self.model_data['names'].keys())}")
            return True
        else:
            print("❌ No trained model found. Please run train_recognizer.py first")
            return False

    def recognize_faces_simple(self, face_vector, model_data):
        """Very strict face recognition using multiple distance metrics"""
        if len(model_data['samples']) == 0:
            return "Unknown", 0

        try:
            # Calculate multiple distance metrics
            euclidean_distances = []
            cosine_distances = []

            for sample in model_data['samples']:
                # Normalize both vectors
                face_norm = face_vector / (np.linalg.norm(face_vector) + 1e-8)
                sample_norm = sample / (np.linalg.norm(sample) + 1e-8)

                # Euclidean distance
                euclidean_dist = np.linalg.norm(face_norm - sample_norm)
                euclidean_distances.append(euclidean_dist)

                # Cosine similarity
                cosine_sim = np.dot(face_norm, sample_norm)
                cosine_distances.append(1 - cosine_sim)  # Convert to distance

            # Find best matches for both metrics
            euclidean_min_idx = np.argmin(euclidean_distances)
            euclidean_min_dist = euclidean_distances[euclidean_min_idx]

            cosine_min_idx = np.argmin(cosine_distances)
            cosine_min_dist = cosine_distances[cosine_min_idx]

            # Must be the same person in both metrics
            if euclidean_min_idx != cosine_min_idx:
                return "Unknown", 0

            # Very strict thresholds
            euclidean_threshold = 300  # Very strict
            cosine_threshold = 0.3     # Very strict

            if euclidean_min_dist < euclidean_threshold and cosine_min_dist < cosine_threshold:
                # Get the name
                predicted_id = model_data['labels'][euclidean_min_idx]
                predicted_name = model_data['names'][get_key_by_value(model_data['names'], predicted_id)]

                # Conservative confidence calculation
                euclidean_confidence = max(0, 100 - (euclidean_min_dist / euclidean_threshold) * 100)
                cosine_confidence = max(0, 100 - (cosine_min_dist / cosine_threshold) * 100)

                # Take the minimum confidence (most conservative)
                confidence = min(euclidean_confidence, cosine_confidence) * 0.8  # Extra penalty

                # Only recognize if confidence is very high
                if confidence > 50:  # High confidence threshold
                    return predicted_name, confidence
                else:
                    return "Unknown", 0
            else:
                return "Unknown", 0

        except Exception as e:
            print(f"Recognition error: {e}")
            return "Unknown", 0

    def detect_faces(self, image):
        """Detect faces in an image"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        # Use more lenient face detection parameters
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,  # Reduced from 1.3 for better detection
            minNeighbors=3,   # Reduced from 5 for better detection
            minSize=(50, 50)  # Minimum face size
        )
        return faces, gray

    def recognize_face(self, gray_image, x, y, w, h):
        """Recognize a face in the given region"""
        if self.model_data is None:
            return "Unknown", 0

        try:
            # Extract and preprocess face region
            face_roi = gray_image[y:y+h, x:x+w]

            # Make face square and resize
            face_size = max(w, h)
            face_square = np.zeros((face_size, face_size), dtype=np.uint8)

            # Center the face in the square
            offset_x = (face_size - w) // 2
            offset_y = (face_size - h) // 2
            face_square[offset_y:offset_y+h, offset_x:offset_x+w] = face_roi

            # Resize to standard size
            face_resized = cv2.resize(face_square, (100, 100))

            # Apply histogram equalization for better recognition
            face_equalized = cv2.equalizeHist(face_resized)

            # Apply Gaussian blur to reduce noise
            face_blurred = cv2.GaussianBlur(face_equalized, (3, 3), 0)

            # Flatten and normalize
            face_vector = face_blurred.flatten().astype(np.float32)
            face_vector = face_vector / 255.0  # Normalize to 0-1

            return self.recognize_faces_simple(face_vector, self.model_data)

        except Exception as e:
            print(f"Face processing error: {e}")
            return "Unknown", 0

    def run_webcam_recognition(self):
        """Run real-time face recognition using webcam"""
        if self.model_data is None:
            print("❌ Please train the model first by running train_recognizer.py")
            return

        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            print("❌ Error: Could not open webcam")
            return

        # Set webcam properties for better performance
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)

        print("✅ Webcam started. Press 'q' to quit")
        print("💡 Tips: Face the camera directly with good lighting")
        print("🎯 Using VERY STRICT recognition to avoid false positives")

        last_faces = []

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            self.frame_count += 1
            current_time = time.time()

            # Detect faces (do this every frame for smooth tracking)
            faces, gray = self.detect_faces(frame)

            # Process recognition less frequently for performance
            should_recognize = (self.frame_count % self.frame_skip == 0 and
                              current_time - self.last_recognition_time > self.recognition_interval)

            if should_recognize:
                self.last_recognition_time = current_time
                last_faces = []

            # Process each detected face
            for i, (x, y, w, h) in enumerate(faces):
                if should_recognize:
                    # Recognize the face
                    name, confidence = self.recognize_face(gray, x, y, w, h)
                    last_faces.append({'name': name, 'confidence': confidence})
                elif i < len(last_faces):
                    # Use last recognized name for smooth display
                    name = last_faces[i]['name']
                    confidence = last_faces[i]['confidence']
                else:
                    name = "Unknown"
                    confidence = 0

                # Draw rectangle around face with proper color coding
                if name != "Unknown" and confidence > 50:  # Very strict requirement
                    color = (0, 255, 0)  # Green for recognized faces
                    cv2.putText(frame, f"{name}: {confidence:.0f}%",
                               (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                else:
                    color = (0, 0, 255)  # Red for unrecognized faces
                    cv2.putText(frame, "Unknown",
                               (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

            # Add instructions and status
            cv2.putText(frame, "Press 'q' to quit, 's' to save", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            # Show status info
            if should_recognize and len(faces) > 0:
                cv2.putText(frame, "🔍 Strict Recognition...", (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            elif len(faces) > 0:
                cv2.putText(frame, f"✅ {len(faces)} face(s) detected", (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            # Show who is in the database
            if self.model_data and len(self.model_data['names']) > 0:
                people_text = "Database: " + ", ".join(list(self.model_data['names'].keys()))
                cv2.putText(frame, people_text, (10, frame.shape[0] - 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

            cv2.imshow('Face Recognition', frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                # Save current frame
                timestamp = int(time.time())
                filename = f'captured_frame_{timestamp}.jpg'
                cv2.imwrite(filename, frame)
                print(f"💾 Frame saved as '{filename}'")

        cap.release()
        cv2.destroyAllWindows()

def get_key_by_value(d, value):
    """Helper function to get key by value from dictionary"""
    for k, v in d.items():
        if v == value:
            return k
    return None

if __name__ == "__main__":
    # Create face recognition system
    frs = FaceRecognitionSystem()

    # Check if model exists
    if not os.path.exists('recognizer.pkl'):
        print("❌ Please train the model first by running:")
        print("   1. python collect_dataset.py  # to collect face images")
        print("   2. python train_recognizer.py  # to train the model")
        print("\n💡 If you already collected faces, just run: python train_recognizer.py")
    else:
        # Run webcam recognition
        frs.run_webcam_recognition()