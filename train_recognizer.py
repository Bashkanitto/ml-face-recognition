import cv2
import os
import numpy as np
import pickle

def train_face_recognizer():
    """тренировка по модели Eigenfaces"""

    # создаем папку 
    dataset_path = 'dataset'
    if not os.path.exists(dataset_path):
        print("❌ Нет dataset. Запустите 'python collect_dataset.py'")
        return

    print("- Обучение модели...")

    # хранилище данных 
    face_samples = []
    face_labels = []
    names = {}

    image_files = [f for f in os.listdir(dataset_path) if f.endswith('.jpg')]

    if len(image_files) == 0:
        print("Нет изображении в базе")
        return

    current_id = 0
    id_to_name = {}

    print(f"Изображении: {len(image_files)}")

    for image_file in image_files:
        # Extract name from filename (format: name_001.jpg)
        name = image_file.split('_')[0]

        if name not in id_to_name:
            id_to_name[name] = current_id
            current_id += 1

        # Load image
        image_path = os.path.join(dataset_path, image_file)
        face_img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

        if face_img is None:
            print(f"Не удалось загрузить {image_file}")
            continue

        # Resize to standard size
        face_img = cv2.resize(face_img, (100, 100))

        # Flatten the image
        face_vector = face_img.flatten()

        # добавить в обученные данные
        face_samples.append(face_vector)
        face_labels.append(id_to_name[name])

        print(f"✅ Processed: {image_file} -> {name}")

    if len(face_samples) == 0:
        print("Нет корректных изображении для обработки")
        return

    # Convert to numpy arrays
    face_samples = np.array(face_samples, dtype=np.float32)
    face_labels = np.array(face_labels)

    print(f"📊 Training with {len(face_samples)} faces of {len(set(face_labels))} different people")

    try:
        # Сохраняем данные в npy файлы
        np.save('face_samples.npy', face_samples)
        np.save('face_labels.npy', face_labels)

        # Save the name mapping
        with open('names.pkl', 'wb') as f:
            pickle.dump(id_to_name, f)

        # создаем модельку 
        model_data = {
            'samples': face_samples,
            'labels': face_labels,
            'names': id_to_name,
            'shape': (100, 100)  
        }

        with open('recognizer.pkl', 'wb') as f:
            pickle.dump(model_data, f)

        print("Обучение завершено!")
        print(f"Распознование по лицам: {len(id_to_name)}")
        for name, id in id_to_name.items():
            print(f"   • {name}")

    except Exception as e:
        print(f"ошибка при обучении: {e}")

def recognize_faces_simple(face_vector, model_data):
    """Simple face recognition using Euclidean distance"""
    if len(model_data['samples']) == 0:
        return "Unknown", 100

    # Calculate distances to all known faces
    distances = []
    for sample in model_data['samples']:
        dist = np.linalg.norm(face_vector - sample)
        distances.append(dist)

    # Find the closest match
    min_dist_idx = np.argmin(distances)
    min_dist = distances[min_dist_idx]

    # Get the name for the closest match
    predicted_name = model_data['labels'][min_dist_idx]

    # Set a threshold for recognition
    threshold = 1000  # Adjust this value based on testing

    if min_dist < threshold:
        # Convert distance to confidence (lower distance = higher confidence)
        confidence = max(0, 100 - (min_dist / threshold) * 100)
        return predicted_name, confidence
    else:
        return "Unknown", 0

if __name__ == "__main__":
    train_face_recognizer()