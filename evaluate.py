"""Evaluate the report-aligned MobileNetV2 model on data/split/test."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score,
)
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

CLASS_NAMES = ["normal", "tumor"]


def main():
    parser = argparse.ArgumentParser(description="Evaluate the saved MobileNetV2 model.")
    parser.add_argument("--data", default="data/split",
                        help="Root containing the train/val/test folders")
    parser.add_argument("--checkpoint", default="artifacts/bone_tumor_model.keras")
    parser.add_argument("--output", default="artifacts")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    test_dir = Path(args.data) / "test"
    checkpoint = Path(args.checkpoint)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    if not test_dir.is_dir():
        raise FileNotFoundError(
            f"Test folder not found: {test_dir}. Expected test/normal and test/tumor."
        )
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Model not found: {checkpoint}. Run train.py first."
        )

    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        image_size=(224, 224),
        batch_size=args.batch_size,
        label_mode="binary",
        color_mode="rgb",
        class_names=CLASS_NAMES,
        shuffle=False,
    )
    if test_ds.class_names != CLASS_NAMES:
        raise ValueError(f"Expected classes {CLASS_NAMES}, found {test_ds.class_names}")

    y_true = np.concatenate(
        [labels.numpy().reshape(-1) for _, labels in test_ds]
    ).astype(int)

    def prepare(image, label):
        return preprocess_input(tf.cast(image, tf.float32)), label

    prepared_test = test_ds.map(prepare, num_parallel_calls=tf.data.AUTOTUNE).prefetch(
        tf.data.AUTOTUNE
    )
    model = tf.keras.models.load_model(checkpoint)
    scores = model.predict(prepared_test, verbose=0).reshape(-1)
    y_pred = (scores >= 0.5).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    metrics = {
        "model_architecture": "MobileNetV2",
        "checkpoint": str(checkpoint),
        "test_directory": str(test_dir),
        "image_size": [224, 224],
        "threshold": 0.5,
        "test_images": int(len(y_true)),
        "class_counts": {
            "normal": int(np.sum(y_true == 0)),
            "tumor": int(np.sum(y_true == 1)),
        },
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_tumor": float(precision_score(y_true, y_pred, zero_division=0)),
        "sensitivity_recall_tumor": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity_normal": float(tn / (tn + fp)) if (tn + fp) else None,
        "f1_tumor": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, scores)) if len(np.unique(y_true)) == 2 else None,
        "confusion_matrix_labels_order": CLASS_NAMES,
        "confusion_matrix": cm.tolist(),
        "confusion_counts": {
            "true_normal": tn, "false_tumor": fp,
            "false_normal": fn, "true_tumor": tp,
        },
        "classification_report": classification_report(
            y_true, y_pred, labels=[0, 1], target_names=CLASS_NAMES,
            zero_division=0, output_dict=True,
        ),
    }

    (output / "test_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    with (output / "test_predictions.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=["actual_label", "predicted_label", "tumor_score", "correct"]
        )
        writer.writeheader()
        for actual, predicted, score in zip(y_true, y_pred, scores):
            writer.writerow({
                "actual_label": CLASS_NAMES[int(actual)],
                "predicted_label": CLASS_NAMES[int(predicted)],
                "tumor_score": float(score),
                "correct": bool(actual == predicted),
            })

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm)
    ax.set_title("MobileNetV2 Test Confusion Matrix")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    ax.set_xticks([0, 1], ["Normal", "Tumor"])
    ax.set_yticks([0, 1], ["Normal", "Tumor"])
    for row in range(2):
        for col in range(2):
            ax.text(col, row, str(cm[row, col]), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(output / "test_confusion_matrix.png", dpi=160)
    plt.close(fig)

    print("Model architecture: MobileNetV2")
    print(f"Test images: {len(y_true)}")
    print("\nTEST METRICS")
    for key in (
        "accuracy", "precision_tumor", "sensitivity_recall_tumor",
        "specificity_normal", "f1_tumor", "roc_auc",
    ):
        value = metrics[key]
        print(f"{key}: {'N/A' if value is None else f'{value:.4f}'}")
    print("\nConfusion matrix (actual rows, predicted columns; normal, tumor):")
    print(cm)
    print(f"\nSaved metrics and predictions in: {output.resolve()}")


if __name__ == "__main__":
    main()
