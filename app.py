"""Streamlit interface for the report-aligned MobileNetV2 model."""
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps, UnidentifiedImageError
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

MODEL_PATH = Path("artifacts/bone_tumor_model.keras")
IMAGE_SIZE = (224, 224)

st.set_page_config(
    page_title="Bone X-ray Classifier",
    page_icon="🦴",
    layout="centered",
)

st.title("Bone X-ray Classification")
st.write(
    "Upload a bone X-ray image to demonstrate the trained MobileNetV2 "
    "research classification model."
)
st.warning(
    "Educational and research use only. This model is not a medical diagnostic "
    "device and cannot confirm or exclude cancer. Do not use this result for "
    "treatment decisions. Consult a qualified healthcare professional for concerns."
)


@st.cache_resource
def load_model(model_path: str):
    return tf.keras.models.load_model(model_path)


uploaded_file = st.file_uploader(
    "Upload an X-ray image",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file)
        image = ImageOps.exif_transpose(image).convert("RGB")
        st.image(image, caption="Uploaded X-ray", use_container_width=True)

        if st.button("Classify Image", type="primary"):
            if not MODEL_PATH.is_file():
                st.error(
                    f"Model file not found: {MODEL_PATH}. "
                    "Run `python train.py` first."
                )
            else:
                model = load_model(str(MODEL_PATH))
                resized = image.resize(IMAGE_SIZE)
                array = np.asarray(resized, dtype=np.float32)
                array = preprocess_input(array)
                array = np.expand_dims(array, axis=0)

                tumor_score = float(model.predict(array, verbose=0).reshape(-1)[0])
                predicted_label = (
                    "Tumor-labelled pattern"
                    if tumor_score >= 0.5
                    else "Normal-labelled pattern"
                )

                st.subheader("Classification Result")
                st.write(f"**Predicted category:** {predicted_label}")
                st.write(f"**Tumor-class model score:** {tumor_score:.1%}")
                st.progress(min(max(tumor_score, 0.0), 1.0))
                st.caption(
                    "The score is not a calibrated probability of cancer. "
                    "The 0.5 threshold is an experimental model threshold."
                )
                st.info(
                    "A normal-labelled output does not rule out disease. "
                    "Seek professional assessment for symptoms or clinical concerns."
                )

    except (UnidentifiedImageError, OSError, ValueError):
        st.error("The uploaded file could not be processed. Please choose a valid JPG, JPEG or PNG image.")
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")

st.divider()
st.caption(
    "Research/teaching use only. Do not upload identifiable patient data "
    "to an unapproved service."
)
