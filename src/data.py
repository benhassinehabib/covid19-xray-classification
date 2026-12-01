"""Find the images, split them into train/validation/test sets and build TensorFlow pipelines."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import (BATCH_SIZE, CLASS_FOLDERS, IMAGE_EXTENSIONS, IMG_SIZE, SEED,
                    TEST_SHARE, VAL_SHARE)


# ---------------------------------------------------------------------------
# Locating the dataset (no TensorFlow needed)
# ---------------------------------------------------------------------------
def find_class_root(start: Path):
    """Return the first folder under `start` that contains all class folders, or None."""
    start = Path(start)
    if not start.exists():
        return None
    candidates = [start, *(p for p in start.rglob("*") if p.is_dir())]
    for folder in candidates:
        names = {p.name.lower() for p in folder.iterdir() if p.is_dir()}
        if all(c in names for c in CLASS_FOLDERS):
            return folder
    return None


def _class_dir(root: Path, folder: str) -> Path:
    """Return the class sub-folder, ignoring upper/lower case differences."""
    for p in root.iterdir():
        if p.is_dir() and p.name.lower() == folder:
            return p
    raise FileNotFoundError(f"Folder '{folder}' not found in {root}")


def count_images(root: Path) -> dict:
    """Number of image files in each class folder."""
    return {f: sum(1 for p in _class_dir(root, f).iterdir()
                   if p.suffix.lower() in IMAGE_EXTENSIONS)
            for f in CLASS_FOLDERS}


def list_images(root: Path) -> pd.DataFrame:
    """Table with one row per image: file path and integer label."""
    rows = []
    for label, folder in enumerate(CLASS_FOLDERS):
        for p in sorted(_class_dir(root, folder).iterdir()):
            if p.suffix.lower() in IMAGE_EXTENSIONS:
                rows.append({"path": str(p), "label": label})
    if not rows:
        raise ValueError(f"No images found in {root}")
    return pd.DataFrame(rows)


def split_dataset(df: pd.DataFrame):
    """Stratified split into train / validation / test sets.

    Stratification keeps the same class proportions in every set, and the
    fixed seed makes the split identical on every run.
    """
    train_val, test = train_test_split(
        df, test_size=TEST_SHARE, stratify=df["label"], random_state=SEED)
    val_share_of_rest = VAL_SHARE / (1 - TEST_SHARE)
    train, val = train_test_split(
        train_val, test_size=val_share_of_rest, stratify=train_val["label"],
        random_state=SEED)
    return (train.reset_index(drop=True), val.reset_index(drop=True),
            test.reset_index(drop=True))


def class_weights(labels) -> dict:
    """Weights that give each class the same total influence during training."""
    labels = np.asarray(labels)
    counts = np.bincount(labels, minlength=len(CLASS_FOLDERS))
    total = counts.sum()
    return {i: float(total / (len(counts) * c)) for i, c in enumerate(counts) if c}


# ---------------------------------------------------------------------------
# TensorFlow input pipelines
# ---------------------------------------------------------------------------
def _load_image(path, label):
    import tensorflow as tf
    raw = tf.io.read_file(path)
    img = tf.io.decode_image(raw, channels=3, expand_animations=False)
    img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))   # float32 in [0, 255]
    img.set_shape((IMG_SIZE, IMG_SIZE, 3))
    return img, label


def make_dataset(df: pd.DataFrame, shuffle: bool = False):
    """tf.data pipeline that loads and resizes images on the fly."""
    import tensorflow as tf
    ds = tf.data.Dataset.from_tensor_slices((df["path"].values, df["label"].values))
    if shuffle:
        ds = ds.shuffle(len(df), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(_load_image, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
