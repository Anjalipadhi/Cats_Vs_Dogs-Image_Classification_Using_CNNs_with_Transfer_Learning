import json
import os
import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf

# Page config
st.set_page_config(
    page_title="Cats vs Dogs Classifier",
    page_icon="🐾",
    layout="centered",
)

METADATA_PATH = "model_metadata.json"
MODEL_PATH = "cats_vs_dogs_model.keras"


@st.cache_resource
def load_metadata():
    if os.path.exists(METADATA_PATH):
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "model_name": "MobileNetV2 Transfer Learning CNN",
        "framework": "TensorFlow / Keras",
        "input_size": [224, 224],
        "classes": ["Cat", "Dog"],
        "threshold": 0.5,
        "dataset": {
            "name": "Cats and Dogs image classification (Kaggle)",
            "url": "https://www.kaggle.com/datasets/samuelcortinhas/cats-and-dogs-image-classification",
            "split": "80/20 train/test",
        },
        "metrics": {"note": "Update after running train.py"},
    }


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return tf.keras.models.load_model(MODEL_PATH)


def preprocess_image(image: Image.Image, target_size=(224, 224)):
    img = image.convert("RGB").resize(target_size)
    arr = np.array(img, dtype=np.float32)
    arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)
    return np.expand_dims(arr, axis=0)


metadata = load_metadata()
model = load_model()

st.title("Cats vs. Dogs Image Classification")
st.write(
    "Upload a JPEG or PNG photo to classify it using a **MobileNetV2** "
    "Convolutional Neural Network with transfer learning."
)

# Sidebar metadata panel
with st.sidebar:
    st.header("Model Info")
    st.markdown(f"**Architecture:** {metadata.get('model_name')}")
    st.markdown(f"**Framework:** {metadata.get('framework')}")
    img_sz = metadata.get("input_size", [224, 224])
    st.markdown(f"**Input Size:** {img_sz[0]} × {img_sz[1]}")
    st.markdown(f"**Dataset:** [{metadata['dataset']['name']}]({metadata['dataset']['url']})")
    if "accuracy" in metadata.get("metrics", {}):
        st.metric("Test Accuracy", f"{metadata['metrics']['accuracy'] * 100:.2f}%")

if model is None:
    st.warning(
        f"`{MODEL_PATH}` was not found. Run `python train.py` with the Kaggle dataset "
        "to generate the trained model file, then refresh this app."
    )

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    if model is not None:
        with st.spinner("Classifying..."):
            input_size = tuple(metadata.get("input_size", [224, 224]))
            batch = preprocess_image(image, target_size=input_size)
            prob_dog = float(model.predict(batch, verbose=0)[0][0])

            threshold = float(metadata.get("threshold", 0.5))
            classes = metadata.get("classes", ["Cat", "Dog"])

            if prob_dog >= threshold:
                label = classes[1]
                confidence = prob_dog
            else:
                label = classes[0]
                confidence = 1.0 - prob_dog

        st.subheader(f"Prediction: **{label}**")
        st.progress(confidence)
        st.write(f"Confidence: **{confidence * 100:.2f}%**")
        st.caption(f"Raw sigmoid score (Dog probability): `{prob_dog:.4f}`")
