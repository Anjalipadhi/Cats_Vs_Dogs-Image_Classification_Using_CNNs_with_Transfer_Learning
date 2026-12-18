import json
from pathlib import Path

import streamlit as st
import tensorflow as tf

from inference import load_rgb, predict_dog_probability

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "cats_dogs_classifier.keras"
META_PATH = BASE_DIR / "model_metadata.json"
UNSURE_BELOW = 0.65          # confidence below this triggers a "not sure" warning

st.set_page_config(page_title="Cats vs Dogs Classifier", page_icon="🐾", layout="centered")


@st.cache_resource(show_spinner="Loading model ...")
def load_model():
    return tf.keras.models.load_model(MODEL_PATH, compile=False)


@st.cache_data
def load_metadata():
    if META_PATH.exists():
        return json.loads(META_PATH.read_text())
    return {"class_names": ["Cat", "Dog"], "image_size": [160, 160], "threshold": 0.5}


st.title("🐾 Cats vs Dogs Image Classifier")
st.write("Upload a photo and a transfer-learning CNN will predict whether it shows a **cat** or a **dog**.")

if not MODEL_PATH.exists():
    st.error(f"Model file not found: {MODEL_PATH.name}. Keep it in the same folder as app.py.")
    st.stop()

metadata = load_metadata()
model = load_model()
class_names = metadata.get("class_names", ["Cat", "Dog"])
image_size = metadata.get("image_size", [160, 160])
threshold = float(metadata.get("threshold", 0.5))

with st.sidebar:
    st.header("About the model")
    st.write(f"**Architecture:** {metadata.get('selected_model', 'transfer-learning CNN')}")
    test_metrics = metadata.get("test_metrics", {})
    if test_metrics:
        st.write(f"**Test accuracy:** {test_metrics.get('Accuracy', 0) * 100:.1f}%")
        st.write(f"**Test F1-score:** {test_metrics.get('F1', 0):.3f}")
        st.write(f"**Test ROC-AUC:** {test_metrics.get('ROC-AUC', 0):.3f}")
    st.caption("Trained on the Kaggle 'Cats and Dogs image classification' dataset (ImageNet-pretrained backbone, fine-tuned).")

uploaded = st.file_uploader("Choose a JPG, JPEG or PNG image", type=["jpg", "jpeg", "png"])

if uploaded is None:
    st.info("Upload an image to begin.")
else:
    try:
        image = load_rgb(uploaded)
    except Exception as exc:
        st.error(f"Could not read this image: {exc}")
        st.stop()

    st.image(image, caption="Uploaded image")
    with st.spinner("Classifying ..."):
        dog_probability = predict_dog_probability(model, image, image_size)

    label = class_names[1] if dog_probability >= threshold else class_names[0]
    confidence = dog_probability if label == class_names[1] else 1.0 - dog_probability

    st.subheader(f"Prediction: {label}")
    left, right = st.columns(2)
    left.metric("Confidence", f"{confidence * 100:.1f}%")
    right.metric(f"P({class_names[1]})", f"{dog_probability * 100:.1f}%")
    st.progress(min(max(confidence, 0.0), 1.0))
    if confidence < UNSURE_BELOW:
        st.warning("The model is not very sure about this image. Try a clearer photo of a single cat or dog.")
    with st.expander("Probability details"):
        st.write(f"{class_names[0]}: {(1 - dog_probability) * 100:.2f}%")
        st.write(f"{class_names[1]}: {dog_probability * 100:.2f}%")

st.divider()
st.caption("Academic demonstration only. The model knows only cats and dogs, so other subjects can give meaningless answers.")
