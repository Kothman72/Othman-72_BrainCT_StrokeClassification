import os

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from download_model import KERNEL, MODEL_PATH, download_model

load_dotenv()

IMG_SIZE = 128
CLASSES = ["Bleeding", "Ischemia", "Normal"]
DESCRIPTIONS = {
    "Bleeding": "Signs consistent with a hemorrhagic stroke (bleeding in the brain).",
    "Ischemia": "Signs consistent with an ischemic stroke (blocked blood flow).",
    "Normal": "No stroke pattern detected.",
}
ICONS = {
    "Bleeding": ":material/emergency:",
    "Ischemia": ":material/warning:",
    "Normal": ":material/check_circle:",
}
BADGE_COLORS = {"Bleeding": "red", "Ischemia": "orange", "Normal": "green"}

st.set_page_config(
    page_title="Brain CT stroke classifier",
    page_icon=":material/neurology:",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    # Imported here so the page renders before TensorFlow loads.
    from tensorflow.keras.models import load_model as keras_load_model

    return keras_load_model(MODEL_PATH, compile=False)


def preprocess(file_bytes: bytes) -> np.ndarray | None:
    """Same preprocessing as the training notebook: grayscale, 128x128, scaled to 0-1."""
    image = cv2.imdecode(np.frombuffer(file_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None
    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
    return image.astype("float32")[..., np.newaxis] / 255.0


def probabilities_chart(probs: np.ndarray, label: str) -> None:
    df = pd.DataFrame({"Class": CLASSES, "Probability (%)": (probs.astype(float) * 100).round(1)})
    st.echarts_chart(
        {
            "dataset": {"source": df},
            "grid": {"left": 90, "right": 40, "top": 10, "bottom": 30},
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
            "xAxis": {"type": "value", "min": 0, "max": 100, "name": "%"},
            "yAxis": {"type": "category", "inverse": True},
            "series": [
                {
                    "type": "bar",
                    "encode": {"x": "Probability (%)", "y": "Class"},
                    "label": {"show": True, "position": "right", "formatter": "{@[1]}%"},
                }
            ],
        },
        height=220,
        alt=f"Class probabilities; the model favors {label}",
    )


with st.sidebar:
    st.header("About the model")
    st.write(
        "A convolutional neural network trained on the Brain Stroke CT dataset "
        "to separate three classes."
    )
    for name in CLASSES:
        st.badge(name, icon=ICONS[name], color=BADGE_COLORS[name])
        st.caption(DESCRIPTIONS[name])
    st.divider()
    st.caption(f"Input: {IMG_SIZE}x{IMG_SIZE} grayscale CT slice")
    st.caption("Validation accuracy: 86.6% (1,775 images)")
    st.caption(f"Model source: Kaggle notebook `{KERNEL}`")

st.title("Brain CT stroke classifier", anchor=False)
st.caption("Upload a brain CT slice to classify it as bleeding, ischemia, or normal.")
st.warning(
    "This is a research demo, not a medical device. "
    "Do not use it for diagnosis or treatment decisions.",
    icon=":material/medical_services:",
)

if not MODEL_PATH.exists() and os.getenv("KAGGLE_API_TOKEN"):
    # Deployed apps (e.g. Streamlit Cloud) have no local model, so fetch it once.
    try:
        with st.spinner("Downloading the model from Kaggle..."):
            download_model()
    except Exception as exc:
        st.error(str(exc), title="Automatic model download failed")

if not MODEL_PATH.exists():
    st.error(
        "The trained model `brain_stroke_cnn.keras` is not available locally yet.",
        icon=":material/error:",
    )
    st.write(
        "Add your Kaggle API token to the `.env` file as `KAGGLE_API_TOKEN=...`, "
        "then download the model from the notebook output."
    )
    if st.button("Download model from Kaggle", icon=":material/download:", type="primary"):
        try:
            with st.spinner("Downloading from Kaggle..."):
                download_model()
            st.rerun()
        except Exception as exc:
            st.error(str(exc), title="Download failed")
    st.stop()

model = load_model()

upload_col, result_col = st.columns(2, gap="large")

with upload_col:
    with st.container(border=True):
        st.subheader("1. Upload a CT image", anchor=False)
        uploaded = st.file_uploader(
            "Brain CT image",
            type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
            help="Axial brain CT slice in PNG, JPG, BMP, or TIFF format.",
        )
        if uploaded is not None:
            st.image(
                uploaded,
                caption=uploaded.name,
                alt="Uploaded brain CT slice to classify",
                width="stretch",
            )

with result_col:
    with st.container(border=True):
        st.subheader("2. Result", anchor=False)
        if uploaded is None:
            st.info("Upload an image to see the prediction.", icon=":material/upload:")
        else:
            image = preprocess(uploaded.getvalue())
            if image is None:
                st.error("This file could not be read as an image.", icon=":material/error:")
            else:
                probs = model.predict(image[np.newaxis], verbose=0)[0]
                best = int(np.argmax(probs))
                label = CLASSES[best]

                pred_col, conf_col = st.columns(2)
                pred_col.metric("Prediction", label, border=True)
                conf_col.metric("Confidence", f"{probs[best] * 100:.1f}%", border=True)
                if label == "Normal":
                    st.success(DESCRIPTIONS[label], icon=ICONS[label])
                else:
                    st.error(DESCRIPTIONS[label], icon=ICONS[label])

                st.markdown("**Class probabilities**")
                probabilities_chart(probs, label)

                with st.expander("Model input (after preprocessing)"):
                    st.image(
                        image.squeeze(),
                        clamp=True,
                        width=256,
                        caption=f"{IMG_SIZE}x{IMG_SIZE} grayscale, scaled to 0-1",
                        alt="Preprocessed grayscale CT slice fed to the model",
                    )
