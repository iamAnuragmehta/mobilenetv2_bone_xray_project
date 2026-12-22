# Bone X-ray classifier — MobileNetV2

This project version follows the MobileNetV2 implementation described in the report.
It uses TensorFlow/Keras rather than the earlier PyTorch/ResNet18 code.

## Dataset layout

Keep your existing folder structure:

```text
data/
  raw/
    normal/
    tumor/
  split/
    train/
      normal/
      tumor/
    val/
      normal/
      tumor/
    test/
      normal/
      tumor/
```

The scripts expect the already-created `data/split` folders. `normal` is class 0
and `tumor` is class 1. Benign and malignant images should already be combined
inside `tumor`, as described in the report.

## Install

```bash
pip install -r requirements.txt
```

## Train

```bash
python train.py
```

Optional arguments:

```bash
python train.py --data data/split --epochs 15 --batch-size 16
```

The model uses ImageNet-pretrained MobileNetV2 with its convolutional base frozen,
224x224 RGB inputs, MobileNetV2 preprocessing, Global Average Pooling, Dropout(0.3),
and a one-unit sigmoid output. It uses Adam (0.001), binary cross-entropy,
training-only rotation/zoom/translation augmentation, and early stopping with
patience 4. The best validation-loss checkpoint is saved as:

`artifacts/bone_tumor_model.keras`

## Evaluate

```bash
python evaluate.py
```

Evaluation uses only `data/split/test` and writes:
- `artifacts/test_metrics.json`
- `artifacts/test_predictions.csv`
- `artifacts/test_confusion_matrix.png`

## Run the Streamlit app

```bash
streamlit run app.py
```

The app loads `artifacts/bone_tumor_model.keras`.

## Important

The uploaded dataset is not included in this code bundle. The classifier is an
educational/research prototype, not a diagnostic device. Its output is not a
calibrated probability and must not be used for clinical decisions.
