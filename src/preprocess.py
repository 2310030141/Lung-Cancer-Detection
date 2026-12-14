
import tensorflow as tf
from tensorflow.keras.applications.efficientnet import preprocess_input

IMG_SIZE = (224, 224)
BATCH_SIZE = 8

DATA_DIR = "processed_data"

def load_datasets():
    train_ds = tf.keras.utils.image_dataset_from_directory(
        f"{DATA_DIR}/train",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
        shuffle=True,
        seed=42
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        f"{DATA_DIR}/validation",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
        shuffle=False
    )

    test_ds = tf.keras.utils.image_dataset_from_directory(
        f"{DATA_DIR}/test",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
        shuffle=False
    )

    class_names = train_ds.class_names

    def prepare(images, labels):
        images = tf.cast(images, tf.float32)
        images = preprocess_input(images)
        return images, labels

    train_ds = train_ds.map(prepare)
    val_ds = val_ds.map(prepare)
    test_ds = test_ds.map(prepare)

    return train_ds, val_ds, test_ds, class_names


if __name__ == "__main__":
    train_ds, val_ds, test_ds, class_names = load_datasets()

    print("\nClasses:", class_names)
    print("Training batches:", len(train_ds))
    print("Validation batches:", len(val_ds))
    print("Testing batches:", len(test_ds))

    for images, labels in train_ds.take(1):
        print("Image batch shape:", images.shape)
        print("Label batch shape:", labels.shape)
