
import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from preprocess import load_datasets

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    ConfusionMatrixDisplay,
    roc_curve,
    auc as sklearn_auc
)
from sklearn.preprocessing import label_binarize



def evaluate_model():
    os.makedirs("outputs", exist_ok=True)

    print("Loading test dataset...")

    _, _, test_ds, class_names = load_datasets()

    print("\nLoading best trained model...")

    model = tf.keras.models.load_model(
        "models/best_model.keras"
    )

    print("\nGenerating predictions...")

    y_true = np.concatenate([
        labels.numpy()
        for images, labels in test_ds
    ])

    y_true = np.argmax(y_true, axis=1)

    y_prob = model.predict(test_ds)

    y_pred = np.argmax(y_prob, axis=1)

    # Calculate metrics
    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true, y_pred, average="macro", zero_division=0
    )

    recall = recall_score(
        y_true, y_pred, average="macro", zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred, average="macro", zero_division=0
    )

    print("\n========== TEST RESULTS ==========")

    print(f"Test Accuracy:  {accuracy:.4f}")
    print(f"Macro Precision: {precision:.4f}")
    print(f"Macro Recall:    {recall:.4f}")
    print(f"Macro F1-Score:  {f1:.4f}")

    print("\n========== CLASSIFICATION REPORT ==========")

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        target_names=class_names,
        zero_division=0
    )

    print(report)

    # Calculate multiclass ROC-AUC
    try:
        auc = roc_auc_score(
            y_true,
            y_prob,
            multi_class="ovr",
            average="macro"
        )
        print(f"Macro ROC-AUC: {auc:.4f}")
    except ValueError as error:
        auc = None
        print("ROC-AUC could not be calculated:", error)

    # Confusion matrix
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1, 2]
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    display.plot(cmap="Blues", values_format="d")

    plt.title("EfficientNet-B0 Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        "outputs/confusion_matrix.png",
        dpi=300
    )

    plt.close()

    
    # Multiclass ROC Curve (One-vs-Rest)
    n_classes = len(class_names)

    y_true_binary = label_binarize(
        y_true,
        classes=list(range(n_classes))
    )

    plt.figure(figsize=(9, 7))

    for i in range(n_classes):
        fpr, tpr, thresholds = roc_curve(
            y_true_binary[:, i],
            y_prob[:, i]
        )

        class_auc = sklearn_auc(fpr, tpr)

        plt.plot(
            fpr,
            tpr,    
            label=f"{class_names[i].capitalize()} (AUC = {class_auc:.3f})"
        )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    plt.title("Multiclass ROC Curve - EfficientNet-B0")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        "outputs/roc_curve.png",
        dpi=300
    )

    plt.close()


    # Save metrics
    with open("outputs/evaluation_results.txt", "w") as file:
        file.write(f"Test Accuracy: {accuracy:.4f}\n")
        file.write(f"Macro Precision: {precision:.4f}\n")
        file.write(f"Macro Recall: {recall:.4f}\n")
        file.write(f"Macro F1-Score: {f1:.4f}\n")

        if auc is not None:
            file.write(f"Macro ROC-AUC: {auc:.4f}\n")

        file.write("\nClassification Report:\n")
        file.write(report)

    print("\nEvaluation completed!")
    print("Confusion matrix: outputs/confusion_matrix.png")
    print("Metrics: outputs/evaluation_results.txt")


if __name__ == "__main__":
    evaluate_model()
