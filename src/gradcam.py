"""Grad-CAM: highlight the image regions that drove the model's prediction."""

import numpy as np
from PIL import Image

from config import IMG_SIZE, LAST_CONV_LAYER


def preprocess(image: Image.Image) -> np.ndarray:
    """Convert a PIL image to the model input: RGB, IMG_SIZE x IMG_SIZE, float32 0-255."""
    img = image.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    return np.asarray(img, dtype="float32")


def gradcam_heatmap(model, img_array: np.ndarray, class_index: int) -> np.ndarray:
    """Return a heatmap in [0, 1] (size of the last conv layer) for one class.

    Grad-CAM weights each feature map of the last convolutional layer by how
    much it increases the score of the chosen class, then keeps only the
    positive evidence.
    """
    import tensorflow as tf
    from tensorflow import keras

    grad_model = keras.Model(model.inputs,
                             [model.get_layer(LAST_CONV_LAYER).output, model.output])
    batch = tf.convert_to_tensor(img_array[np.newaxis, ...])
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(batch, training=False)
        score = preds[:, class_index]
    grads = tape.gradient(score, conv_out)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))            # one weight per feature map
    cam = tf.reduce_sum(conv_out[0] * weights, axis=-1)
    cam = tf.nn.relu(cam).numpy()
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam


def overlay_heatmap(image: Image.Image, heatmap: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Colour the heatmap and blend it on top of the X-ray."""
    import matplotlib

    base = image.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    heat = Image.fromarray(np.uint8(heatmap * 255)).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    colored = matplotlib.colormaps["jet"](np.asarray(heat) / 255.0)[..., :3]
    colored = Image.fromarray(np.uint8(colored * 255))
    return Image.blend(base, colored, alpha)
