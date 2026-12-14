
import os
import tensorflow as tf

from preprocess import load_datasets
from model import build_model

EPOCHS = 15

def calculate_class_weights():
    # Training image counts from our prepared dataset
    class_counts = {
        "bengin": 86,
        "malignant": 400,
        "normal": 297
    }

    total = sum(class_counts.values())
    number_of_classes = len(class_counts)

    weights = {}

    for index, class_name in enumerate(
        ["bengin", "malignant", "normal"]
    ):
        weights[index] = total / (
            number_of_classes * class_counts[class_name]
        )

    return weights


def train_model():
    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    print("Loading datasets...")

    train_ds, val_ds, test_ds, class_names = load_datasets()

    print("Classes:", class_names)

    print("\nBuilding EfficientNet-B0 model...")

    model = build_model()

    model.summary()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            "models/best_model.keras",
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        ),

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=2,
            min_lr=0.000001,
            verbose=1
        )
    ]

    print("\nStarting training...")

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        class_weight=calculate_class_weights(),
        callbacks=callbacks
    )

    model.save("models/final_model.keras")

    print("\nTraining completed!")

    print("Best model: models/best_model.keras")
    print("Final model: models/final_model.keras")

    return history


if __name__ == "__main__":
    train_model()
