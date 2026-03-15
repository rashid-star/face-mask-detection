import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from model import IMAGE_SIZE, build_model


DATASET_PATH = "dataset"
MODEL_PATH = "mask_detector_model.keras"
CLASS_NAMES = ["with_mask", "without_mask"]


def load_dataset(dataset_path):
    data = []
    labels = []

    for category in CLASS_NAMES:
        folder_path = os.path.join(dataset_path, category)
        label = 0 if category == "with_mask" else 1

        if not os.path.isdir(folder_path):
            raise FileNotFoundError(f"Missing dataset folder: {folder_path}")

        for image_name in os.listdir(folder_path):
            image_path = os.path.join(folder_path, image_name)
            image = cv2.imread(image_path)

            if image is None:
                print(f"Skipping unreadable image: {image_path}")
                continue

            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = cv2.resize(image, IMAGE_SIZE)
            image = image.astype("float32") / 255.0

            data.append(image)
            labels.append(label)

    return np.array(data), np.array(labels)


def plot_history(history):
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history.history["accuracy"], label="Train Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
    plt.title("Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history["loss"], label="Train Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.title("Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.tight_layout()
    plt.show()


def main():
    print("Loading dataset...")
    data, labels = load_dataset(DATASET_PATH)

    print(f"Total samples: {len(data)}")
    print(f"With mask: {np.sum(labels == 0)}")
    print(f"Without mask: {np.sum(labels == 1)}")

    X_train, X_test, y_train, y_test = train_test_split(
        data,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )

    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))

    train_datagen = ImageDataGenerator(
        rotation_range=20,
        zoom_range=0.15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        validation_split=0.1,
    )

    train_generator = train_datagen.flow(
        X_train,
        y_train,
        batch_size=32,
        subset="training",
    )

    validation_generator = train_datagen.flow(
        X_train,
        y_train,
        batch_size=32,
        subset="validation",
    )

    model = build_model(input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3))
    model.summary()

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=1),
        ModelCheckpoint(MODEL_PATH, monitor="val_loss", save_best_only=True),
    ]

    history = model.fit(
        train_generator,
        validation_data=validation_generator,
        epochs=20,
        callbacks=callbacks,
    )

    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test Loss: {loss:.4f}")
    print(f"Test Accuracy: {accuracy:.4f}")

    model.save(MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

    plot_history(history)


if __name__ == "__main__":
    main()
