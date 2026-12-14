
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from PIL import Image
from tensorflow.keras.applications.efficientnet import preprocess_input

CLASS_NAMES = ["bengin", "malignant", "normal"]
IMG_SIZE = (224, 224)

def generate_gradcam(image_path):
    print("Loading trained model...")

    model = tf.keras.models.load_model(
    "models/best_model.keras"
    )

    base_model = model.get_layer("efficientnetb0")

# Create a new input for Grad-CAM
    gradcam_input = tf.keras.Input(
        shape=(224, 224, 3)
    )

# Extract EfficientNet feature maps
    conv_outputs = base_model(
        gradcam_input,
        training=False
    )

# Connect the existing classification layers
    x = model.get_layer("global_average_pooling2d")         (conv_outputs)

    x = model.get_layer("dropout")(
        x,
        training=False
    )

    predictions = model.get_layer("dense")(x)

# Build the Grad-CAM model
    grad_model = tf.keras.Model(
        inputs=gradcam_input,
            outputs=[conv_outputs, predictions]
        )

    print("Loading CT scan...")

    original_image = Image.open(image_path).convert("RGB")
    resized_image = original_image.resize(IMG_SIZE)

    image_array = np.array(resized_image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)
    image_array = preprocess_input(image_array)

    print("Generating prediction and Grad-CAM...")

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(
            image_array,
            training=False
        )

        predicted_index = tf.argmax(
            predictions[0]
        )

        class_score = predictions[:, predicted_index]

    gradients = tape.gradient(
        class_score,
        conv_outputs
    )

    pooled_gradients = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(
        conv_outputs * pooled_gradients,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap = heatmap / (
        tf.reduce_max(heatmap) + 1e-8
    )

    heatmap = heatmap.numpy()

    # Convert heatmap into a colored image
    colored_heatmap = plt.get_cmap("jet")(
        heatmap
    )[:, :, :3]

    colored_heatmap = Image.fromarray(
        np.uint8(colored_heatmap * 255)
    )

    colored_heatmap = colored_heatmap.resize(
        IMG_SIZE
    )

    # Overlay heatmap on original CT scan
    overlay = Image.blend(
        resized_image,
        colored_heatmap,
        alpha=0.4
    )

    predicted_class = CLASS_NAMES[
        int(predicted_index.numpy())
    ]

    confidence = float(
        predictions[0][predicted_index].numpy()
    )

    # Save visualization
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    output_path = output_dir / "gradcam_result.png"

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.imshow(resized_image)
    plt.title("Original CT Scan")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(overlay)
    plt.title(
        f"Grad-CAM: {predicted_class}\n"
        f"Confidence: {confidence:.2%}"
    )
    plt.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

    print("\n========== GRAD-CAM RESULTS ==========")
    print("Predicted class:", predicted_class)
    print(f"Confidence: {confidence:.4f}")
    print("Visualization saved to:", output_path)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/gradcam.py <image_path>")
        sys.exit(1)

    generate_gradcam(sys.argv[1])
