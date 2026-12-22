"""Train the report-aligned MobileNetV2 bone X-ray classifier."""
import argparse
import json
from pathlib import Path

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

CLASS_NAMES = ["normal", "tumor"]


def load_split(folder: Path, batch_size: int, shuffle: bool):
    if not folder.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {folder}")
    ds = tf.keras.utils.image_dataset_from_directory(
        folder,
        image_size=(224, 224),
        batch_size=batch_size,
        label_mode="binary",
        color_mode="rgb",
        class_names=CLASS_NAMES,
        shuffle=shuffle,
        seed=42 if shuffle else None,
    )
    if ds.class_names != CLASS_NAMES:
        raise ValueError(
            f"Expected class folders {CLASS_NAMES}, found {ds.class_names} in {folder}"
        )
    if ds.cardinality().numpy() == 0:
        raise ValueError(f"No batches found in {folder}")
    return ds


def main():
    parser = argparse.ArgumentParser(
        description="Train MobileNetV2 using data/split/train and data/split/val."
    )
    parser.add_argument("--data", default="data/split",
                        help="Root containing train/normal, train/tumor, val/normal, val/tumor")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="artifacts")
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")

    tf.keras.utils.set_random_seed(args.seed)
    root = Path(args.data)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    train_ds = load_split(root / "train", args.batch_size, shuffle=True)
    val_ds = load_split(root / "val", args.batch_size, shuffle=False)

    autotune = tf.data.AUTOTUNE

    def prepare(image, label):
        return preprocess_input(tf.cast(image, tf.float32)), label

    augmentation = models.Sequential([
        layers.RandomRotation(0.03),
        layers.RandomZoom(0.05),
        layers.RandomTranslation(0.03, 0.03),
    ], name="training_augmentation")

    train_ds = (
        train_ds.map(prepare, num_parallel_calls=autotune)
        .map(lambda image, label: (augmentation(image, training=True), label),
             num_parallel_calls=autotune)
        .prefetch(autotune)
    )
    val_ds = (
        val_ds.map(prepare, num_parallel_calls=autotune)
        .prefetch(autotune)
    )

    base = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3),
    )
    base.trainable = False

    inputs = layers.Input(shape=(224, 224, 3))
    features = base(inputs, training=False)
    features = layers.GlobalAveragePooling2D()(features)
    features = layers.Dropout(0.3)(features)
    outputs = layers.Dense(1, activation="sigmoid")(features)
    model = models.Model(inputs, outputs, name="bone_tumor_mobilenetv2")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )

    checkpoint_path = output / "bone_tumor_model.keras"
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_loss",
            save_best_only=True,
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
    )

    (output / "history.json").write_text(
        json.dumps(history.history, indent=2), encoding="utf-8"
    )
    print(f"\nTraining complete. Best model saved to: {checkpoint_path.resolve()}")
    print("Architecture: MobileNetV2 | input: 224x224 RGB | class order: normal, tumor")
    print("The test split was not used during training or checkpoint selection.")


if __name__ == "__main__":
    main()
