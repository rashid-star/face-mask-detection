from tensorflow.keras import layers, models

IMAGE_SIZE = (128, 128)


def build_model(input_shape=(128, 128, 3)):
    model = models.Sequential(
        [
            layers.Input(shape=input_shape),

            # Block 1 learns simple edges and low-level features.
            layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(pool_size=(2, 2)),

            # Block 2 learns more detailed face and mask patterns.
            layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(pool_size=(2, 2)),

            # Block 3 learns higher-level visual features.
            layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(pool_size=(2, 2)),

            # This keeps parameters lower than Flatten.
            layers.GlobalAveragePooling2D(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.4),
            layers.Dense(1, activation="sigmoid"),
        ]
    )

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    return model
