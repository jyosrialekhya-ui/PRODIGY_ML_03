import os
import cv2
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# Dataset path
DATASET_PATH = "train"

images = []
labels = []

print("Loading images...")

# Load cat images
cat_folder = os.path.join(DATASET_PATH, "cats")

for file in os.listdir(cat_folder):
    img_path = os.path.join(cat_folder, file)

    img = cv2.imread(img_path)

    if img is None:
        continue

    img = cv2.resize(img, (64, 64))
    img = img.flatten()

    images.append(img)
    labels.append(0)   # Cat = 0

# Load dog images
dog_folder = os.path.join(DATASET_PATH, "dogs")

for file in os.listdir(dog_folder):
    img_path = os.path.join(dog_folder, file)

    img = cv2.imread(img_path)

    if img is None:
        continue

    img = cv2.resize(img, (64, 64))
    img = img.flatten()

    images.append(img)
    labels.append(1)   # Dog = 1

# Convert to NumPy arrays
X = np.array(images)
y = np.array(labels)

print("Total Images:", len(X))

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training SVM...")

# Train SVM
svm_model = SVC(kernel='linear')
svm_model.fit(X_train, y_train)

# Predictions
y_pred = svm_model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy * 100, "%")

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))