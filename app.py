from pathlib import Path
import json

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "brain_mri_model.keras"
METADATA_PATH = APP_DIR / "metadata.json"

st.set_page_config(
    page_title="Brain MRI Classifier",
    page_icon="🧠",
    layout="centered",
)

DISCLAIMER = (
    "**Educational prototype only. This tool is not a medical device and "
    "does not provide a diagnosis. Do not use its output to make medical "
    "decisions. Consult a qualified healthcare professional.**"
)


@st.cache_resource
def load_artifacts():
    with open(METADATA_PATH, "r") as file:
        metadata = json.load(file)
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    return model, metadata


def preprocess_image(image, image_size):
    image = image.convert("L")
    image = image.resize(
        (image_size[1], image_size[0]),
        resample=Image.Resampling.BILINEAR,
    )
    array = np.asarray(image, dtype=np.float32) / 255.0
    return array[np.newaxis, ..., np.newaxis]


try:
    model, metadata = load_artifacts()
except Exception as error:
    st.error(f"Could not load the model or metadata: {error}")
    st.stop()

page = st.sidebar.radio("Navigate", ["Home", "Predict", "About"])

if page == "Home":
    st.title("Brain MRI Classification Support")
    st.write(
        "An experimental image-classification project that assigns an MRI "
        "slice to one of four dataset categories: glioma, meningioma, "
        "no tumor, or pituitary."
    )
    st.info(DISCLAIMER)
    st.warning(
        "Model limitation: held-out test accuracy was "
        f"{metadata['test_accuracy']:.1%}. The evaluation showed that the "
        "model failed to predict some classes. Its predictions are not "
        "reliable for clinical use."
    )
    st.markdown(
        "Use this application only to demonstrate an ML workflow for "
        "training and screening support."
    )

elif page == "Predict":
    st.title("Predict an MRI Category")
    st.write(
        "Upload one MRI image. The model resizes it to 128×128, converts it "
        "to grayscale, and scales pixel values to [0, 1]."
    )
    st.info(DISCLAIMER)

    uploaded_file = st.file_uploader(
        "Choose an MRI image",
        type=["jpg", "jpeg", "png", "bmp"],
    )

    if uploaded_file is not None:
        try:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded image", use_container_width=True)

            input_array = preprocess_image(image, metadata["image_size"])
            probabilities = model.predict(input_array, verbose=0)[0]

            if len(probabilities) != len(metadata["class_names"]):
                st.error("Model output does not match the saved class labels.")
                st.stop()

            predicted_index = int(np.argmax(probabilities))
            predicted_class = metadata["class_names"][predicted_index]
            confidence = float(probabilities[predicted_index])

            st.subheader("Prediction result")
            st.write(f"**Predicted category:** {predicted_class}")
            st.metric("Model score for predicted category", f"{confidence:.1%}")
            st.caption(
                "This is the model's softmax score, not calibrated clinical "
                "confidence or a probability of disease."
            )

            score_table = pd.DataFrame({
                "Category": metadata["class_names"],
                "Model score": probabilities,
            }).sort_values("Model score", ascending=False)

            st.subheader("Scores across categories")
            st.bar_chart(score_table.set_index("Category"))
            st.dataframe(
                score_table.assign(
                    **{"Model score": score_table["Model score"].map(
                        lambda value: f"{value:.1%}"
                    )}
                ),
                hide_index=True,
                use_container_width=True,
            )

        except Exception as error:
            st.error(f"Could not process this image: {error}")

elif page == "About":
    st.title("About this project")
    st.write(
        "This educational project uses a custom convolutional neural "
        "network (CNN) to classify brain MRI slices into four categories."
    )

    st.subheader("Dataset and preprocessing")
    st.write(
        "- Categories: " + ", ".join(metadata["class_names"]) + "\n"
        "- Training subset: 500 images per class, split into 400 training "
        "and 100 validation images per class.\n"
        "- Held-out test set: 400 images per class from the provided "
        "Testing folder.\n"
        "- Input: 128×128 grayscale images; pixels normalized to [0, 1]."
    )

    st.subheader("Model limitations")
    st.write(metadata["model_note"])
    st.info(DISCLAIMER)
