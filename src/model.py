"""CNN architecture for 3-class chest X-ray classification."""

from config import CLASS_NAMES, IMG_SIZE, LAST_CONV_LAYER, LEARNING_RATE


def build_model():
    """Build and compile the CNN.

    Compared with a plain Flatten-based CNN, this version:
    - augments the images during training (small rotations, zooms, shifts)
      so the model sees more variety and overfits less;
    - uses global average pooling instead of Flatten, which cuts the number
      of parameters from millions to a few hundred thousand;
    - adds dropout before the classifier.
    The augmentation and rescaling layers are part of the model, so raw
    0-255 images can be passed in directly at prediction time.
    """
    from tensorflow import keras
    from tensorflow.keras import layers

    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="image")

    # Data augmentation: active only during training
    x = layers.RandomRotation(0.05, name="aug_rotation")(inputs)
    x = layers.RandomZoom(0.10, name="aug_zoom")(x)
    x = layers.RandomTranslation(0.05, 0.05, name="aug_shift")(x)

    x = layers.Rescaling(1.0 / 255, name="rescale")(x)

    # Block 1: low-level features (edges, textures)
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D()(x)

    # Block 2: intermediate features (shapes, patterns)
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D()(x)

    # Block 3: higher-level features
    x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D()(x)

    # Block 4: most abstract features (used for Grad-CAM)
    x = layers.Conv2D(256, 3, padding="same", activation="relu")(x)
    x = layers.Conv2D(256, 3, padding="same", activation="relu", name=LAST_CONV_LAYER)(x)

    # Classifier
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(len(CLASS_NAMES), activation="softmax", name="probabilities")(x)

    model = keras.Model(inputs, outputs, name="covid_xray_cnn")
    model.compile(
        optimizer=keras.optimizers.Adam(LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
