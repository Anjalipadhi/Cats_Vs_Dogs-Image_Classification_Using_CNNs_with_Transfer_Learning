# Shared inference helpers: used by the Streamlit app AND by the notebook's self-test,
# so the app preprocesses uploaded images exactly like the training pipeline did.
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps


def load_rgb(file_or_path):
    # Open an image, apply its EXIF rotation (phone photos) and convert it to RGB.
    image = Image.open(file_or_path)
    image = ImageOps.exif_transpose(image)
    return image.convert("RGB")


def to_model_input(image, image_size):
    # RGB PIL image -> float32 batch (1, H, W, 3) with pixel values 0..255.
    # tf.image.resize is the same operation the training pipeline used (bilinear).
    array = np.asarray(image.convert("RGB"), dtype=np.float32)
    resized = tf.image.resize(array, tuple(image_size)).numpy()
    return resized[np.newaxis, ...]


def predict_dog_probability(model, image, image_size):
    batch = to_model_input(image, image_size)
    return float(model.predict(batch, verbose=0).reshape(-1)[0])
