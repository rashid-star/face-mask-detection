import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split

from model import build_model


dataset_path = "dataset"

data = []
labels = []


# Load images
for category in ["with_mask", "without_mask"]:

    path = os.path.join(dataset_path, category)

    label = 0 if category == "with_mask" else 1

    for img in os.listdir(path):

        img_path = os.path.join(path, img)

        image = cv2.imread(img_path)

        image = cv2.resize(image, (128,128))

        data.append(image)
        labels.append(label)


# Convert to numpy arrays
data = np.array(data) / 255.0
labels = np.array(labels)


# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2, random_state=42
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# Build CNN model
model = build_model()


# Train the model
history = model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=10,
    batch_size=32
)


# Evaluate model
loss, accuracy = model.evaluate(X_test, y_test)

print("Test Accuracy:", accuracy)


# Save trained model
model.save("mask_detector_model.keras")

print("Model saved successfully")