
import streamlit as st
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Lung Cancer Detection",
    page_icon="🫁",
    layout="wide"
)

CLASS_NAMES = ["bengin", "malignant", "normal"]
IMG_SIZE = (224, 224)

# Load trained model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "models/best_model.keras"
    )

model = load_model()

# Generate Grad-CAM
def generate_gradcam(image_array, predicted_index):

    base_model = model.get_layer("efficientnetb0")

    gradcam_input = tf.keras.Input(
        shape=(224, 224, 3)
    )

    conv_outputs = base_model(
        gradcam_input,
        training=False
    )

    x = model.get_layer(
        "global_average_pooling2d"
    )(conv_outputs)

    x = model.get_layer("dropout")(
        x,
        training=False
    )

    predictions = model.get_layer("dense")(x)

    grad_model = tf.keras.Model(
        inputs=gradcam_input,
        outputs=[conv_outputs, predictions]
    )

    with tf.GradientTape() as tape:

        conv_features, predictions = grad_model(
            image_array,
            training=False
        )

        class_score = predictions[:, predicted_index]

    gradients = tape.gradient(
        class_score,
        conv_features
    )

    pooled_gradients = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    conv_features = conv_features[0]

    heatmap = tf.reduce_sum(
        conv_features * pooled_gradients,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap = heatmap / (
        tf.reduce_max(heatmap) + 1e-8
    )

    heatmap = heatmap.numpy()

    colored_heatmap = plt.get_cmap("jet")(
        heatmap
    )[:, :, :3]

    colored_heatmap = Image.fromarray(
        np.uint8(colored_heatmap * 255)
    )

    colored_heatmap = colored_heatmap.resize(
        IMG_SIZE
    )

    original = Image.fromarray(
        np.uint8(image_array[0])
    )

    overlay = Image.blend(
        original,
        colored_heatmap,
        alpha=0.4
    )

    return overlay


# Application interface
st.title("🫁 Lung Cancer Detection")
st.subheader("Deep Learning Based CT Scan Classification")

st.write(
    "Upload a CT scan image to obtain a model prediction "
    "and Grad-CAM visualization."
)


uploaded_file = st.file_uploader(
    "Upload a CT scan image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    original_image = Image.open(
        uploaded_file
    ).convert("RGB")

    resized_image = original_image.resize(
        IMG_SIZE
    )

    image_array = np.array(
        resized_image,
        dtype=np.float32
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            original_image,
            caption="Uploaded CT Scan",
            use_container_width=True
        )

    if st.button("Analyze CT Scan", type="primary"):

        with st.spinner("Analyzing CT scan..."):

            predictions = model.predict(
                image_array,
                verbose=0
            )

            predicted_index = int(
                np.argmax(predictions[0])
            )

            predicted_class = CLASS_NAMES[
                predicted_index
            ]

            confidence = float(
                predictions[0][predicted_index]
            )

            gradcam_image = generate_gradcam(
                image_array,
                predicted_index
            )

        st.success("Analysis completed")

        st.subheader("Prediction Results")

        result_col1, result_col2 = st.columns(2)

        with result_col1:
            st.metric(
                "Predicted Class",
                predicted_class.capitalize()
            )

        with result_col2:
            st.metric(
                "Model Confidence",
                f"{confidence:.2%}"
            )

        st.subheader("Class Probabilities")

        for index, class_name in enumerate(CLASS_NAMES):

            st.write(
                f"{class_name.capitalize()}: "
                f"{predictions[0][index]:.2%}"
            )

            st.progress(
                float(predictions[0][index])
            )

        with col2:
         st.image(
                gradcam_image,
                caption="Grad-CAM Heatmap Overlay",
             use_container_width=True
            )

# Model Training Performance
st.divider()

st.header("Model Training Performance")

st.write(
    "The following graphs show the training and validation "
    "accuracy and loss over 15 epochs."
)

col1, col2 = st.columns(2)

with col1:
    st.subheader("Accuracy")
    st.image(
        "outputs/training_accuracy.png",
        use_container_width=True
    )

with col2:
    st.subheader("Loss")
    st.image(
        "outputs/training_loss.png",
        use_container_width=True
    )


# Model Evaluation Visualizations
st.divider()

st.header("Model Evaluation")

st.write(
    "The following visualizations show the classification "
    "performance of the EfficientNet-B0 model on the test dataset."
)

col1, col2 = st.columns(2)

with col1:
    st.subheader("Confusion Matrix")
    st.image(
        "outputs/confusion_matrix.png",
        use_container_width=True
    )

with col2:
    st.subheader("ROC Curve")
    st.image(
        "outputs/roc_curve.png",
        use_container_width=True
    )
