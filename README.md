# Face Recognition Project

A simple face recognition system built with Python and OpenCV for detecting and recognizing faces in real-time.

## Quick Start

1. **Setup environment:**
```bash
source venv/bin/activate
pip install -r requirements.txt
```

2. **Collect face images:**
```bash
python collect_dataset.py
```

3. **Train the model:**
```bash
python train_recognizer.py
```

4. **Run face recognition:**
```bash
python face_recognition.py
```

## Project Structure

```
face_recognition_project/
├── collect_dataset.py      # Collect face images from webcam
├── train_recognizer.py     # Train the recognition model
├── face_recognition.py     # Real-time face recognition
├── README.md               # Project documentation
├── requirements.txt        # Python dependencies
├── dataset/                # Training face images
└── venv/                  # Virtual environment
```

## Files

- `collect_dataset.py` - Collect face images from webcam for training
- `train_recognizer.py` - Train the face recognition model using collected faces
- `face_recognition.py` - Real-time face detection and recognition with webcam

## Usage Tips

- Collect 20-30 images per person for best results
- Use good lighting and clear face images
- Remove glasses if possible during collection
- Face the camera directly for best recognition

## Features

- Real-time face detection and recognition
- Color-coded results (green=recognized, red=unknown)
- Confidence scoring for recognized faces
- Strict recognition to avoid false positives
- Dual-metric verification (Euclidean + Cosine similarity)

## Algorithm

Uses a simple but effective face recognition approach:
- Haar cascades for face detection
- Eigenfaces-like feature extraction
- Euclidean distance and cosine similarity for matching
- Strict thresholds to prevent false positives

## Dependencies

- OpenCV - Computer vision and face detection
- NumPy - Numerical operations and array handling