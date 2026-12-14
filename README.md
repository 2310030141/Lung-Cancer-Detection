# Lung Cancer Detection Using Deep Learning and Explainable AI

## Overview

Lung cancer is one of the major health challenges worldwide. Early detection and accurate classification of lung abnormalities can support clinical assessment and further medical investigation.

This project presents a deep learning-based approach for classifying lung CT scan images into three categories: Benign, Malignant, and Normal.

The system uses the EfficientNet-B0 convolutional neural network (CNN) architecture for image classification and Grad-CAM (Gradient-weighted Class Activation Mapping) to provide visual explanations of model predictions.

A Streamlit-based web application allows users to upload CT scan images, view predictions, and explore the corresponding Grad-CAM visualizations.

**Note:** This is an academic research project and is not intended to replace professional medical diagnosis.

## Key Features

- Three-class lung CT scan image classification.
- EfficientNet-B0 deep learning architecture.
- Image preprocessing and normalization.
- Grad-CAM-based visual explainability.
- Interactive Streamlit web interface.
- Training and validation accuracy graphs.
- Training and validation loss graphs.
- Confusion matrix visualization.
- Multiclass ROC curve visualization.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.11.9 | Programming language |
| TensorFlow 2.21.0 | Deep learning framework |
| Keras | Model development |
| EfficientNet-B0 | Image classification |
| NumPy 2.3.1 | Numerical operations |
| Matplotlib 3.10.3 | Graph visualization |
| Scikit-learn 1.8.0 | Model evaluation |
| Pillow 11.3.0 | Image processing |
| Streamlit 1.54.0 | Web application |

## Dataset

The project uses the IQ-OTH/NCCD lung cancer CT scan dataset.

The images are classified into three categories:

1. Benign
2. Malignant
3. Normal

The dataset is preprocessed before being supplied to the deep learning model.

## Model Architecture

EfficientNet-B0 is used as the primary image classification model.

The architecture includes:

- Input layer
- EfficientNet-B0 feature extraction
- Global Average Pooling
- Dropout layer
- Dense classification layer

The model is configured to predict one of the three target classes.

Input image dimensions: 224 × 224 pixels.

Training duration: 15 epochs.

## Explainable AI Using Grad-CAM

Grad-CAM is used to visualize the important image regions influencing the model's prediction.

The generated heatmap is overlaid on the uploaded CT scan image to help users understand which regions contributed to the classification result.

## Model Evaluation

The model is evaluated using a separate test dataset.

Reported evaluation results:

| Metric | Result |
|---|---:|
| Test Accuracy | 90.45% |
| Macro Precision | 82.15% |
| Macro Recall | 83.51% |
| Macro F1-Score | 82.77% |
| Macro ROC-AUC | 0.9701 |

The project also includes:

- Confusion matrix
- Multiclass ROC curve
- Training accuracy graph
- Training loss graph

## Streamlit Application

The application allows users to:

1. Upload a lung CT scan image.
2. Analyze the uploaded image.
3. View the predicted class and confidence.
4. View the Grad-CAM heatmap.
5. Explore model training performance.
6. View model evaluation visualizations.

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project directory

```bash
cd Lung-Cancer-Detection
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
python -m streamlit run app.py
```

The application will open in your web browser.

## Project Structure

```text
Lung-Cancer-Detection/
│
├── app.py
├── requirements.txt
│
├── src/
│   ├── preprocess.py
│   ├── evaluate.py
│   └── plot_training_history.py
│
├── models/
│   └── best_model.keras
│
├── outputs/
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── training_accuracy.png
│   ├── training_loss.png
│   └── gradcam_result.png
│
└── README.md
```

*The directory structure should be updated to match the final repository contents.*

## Future Enhancements

- Improve classification performance, particularly for the Benign class.
- Expand the dataset with additional CT scan images.
- Explore other deep learning architectures.
- Improve the user interface.
- Investigate additional explainable AI techniques.
- Validate the system using larger and more diverse datasets.

## Disclaimer

This project is developed for educational and research purposes. Its predictions should not be considered a medical diagnosis or a substitute for evaluation by qualified healthcare professionals.
