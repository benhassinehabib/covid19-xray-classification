"""
Train and evaluate the COVID-19 chest X-ray classifier.

Usage (from the project root, after `python src/download_data.py`):

    python src/train.py

Steps:
    1. Find the images and split them (70% train, 15% validation, 15% test),
       keeping the class proportions equal in every set.
    2. Train the CNN with data augmentation, class weights, early stopping
       and learning-rate reduction.
    3. Evaluate on the untouched test set.
    4. Save the model to models/ and all results and figures to reports/.
"""

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (CLASS_NAMES, CONFUSION_PATH, DATA_DIR, FIGURES_DIR, HISTORY_PATH,  # noqa: E402
                    IMG_SIZE, MAX_EPOCHS, METRICS_PATH, MODEL_PATH, MODELS_DIR,
                    PREDICTIONS_PATH, PROJECT_ROOT, REPORTS_DIR, SEED)
from data import class_weights, find_class_root, list_images, make_dataset, split_dataset  # noqa: E402


# ---------------------------------------------------------------------------
# Reports (no TensorFlow needed, so this part can be tested on its own)
# ---------------------------------------------------------------------------
def save_reports(history: dict, test_df: pd.DataFrame, probs: np.ndarray,
                 splits: dict, epochs_trained: int) -> dict:
    """Compute test metrics and write every result file used by the dashboard."""
    from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                                 f1_score)

    REPORTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    y_true = test_df["label"].to_numpy()
    y_pred = probs.argmax(axis=1)
    labels = list(range(len(CLASS_NAMES)))

    report = classification_report(y_true, y_pred, labels=labels, target_names=CLASS_NAMES,
                                   output_dict=True, zero_division=0)
    per_class = {name: {"precision": round(report[name]["precision"], 4),
                        "recall": round(report[name]["recall"], 4),
                        "f1": round(report[name]["f1-score"], 4),
                        "support": int(report[name]["support"])}
                 for name in CLASS_NAMES}

    metrics = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "per_class": per_class,
        "test_images": int(len(y_true)),
        "epochs_trained": int(epochs_trained),
        "best_val_accuracy": round(float(max(history["val_accuracy"])), 4),
        "image_size": IMG_SIZE,
        "splits": splits,
        "trained_on": date.today().isoformat(),
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))

    pd.DataFrame(history).rename_axis("epoch").reset_index().assign(
        epoch=lambda d: d["epoch"] + 1).to_csv(HISTORY_PATH, index=False)

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(CONFUSION_PATH)

    preds = pd.DataFrame({
        "path": [Path(p).resolve().relative_to(PROJECT_ROOT).as_posix()
                 if Path(p).resolve().is_relative_to(PROJECT_ROOT) else p
                 for p in test_df["path"]],
        "true": [CLASS_NAMES[i] for i in y_true],
        "predicted": [CLASS_NAMES[i] for i in y_pred],
    })
    for i, name in enumerate(CLASS_NAMES):
        preds[f"prob_{name}"] = probs[:, i].round(4)
    preds.to_csv(PREDICTIONS_PATH, index=False)

    save_figures(pd.read_csv(HISTORY_PATH), cm)
    return metrics


def save_figures(history: pd.DataFrame, cm: np.ndarray) -> None:
    """Training curves and confusion matrix as PNG images (used in the README)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history["epoch"], history["loss"], label="Training")
    axes[0].plot(history["epoch"], history["val_loss"], label="Validation")
    axes[0].set_title("Loss")
    axes[1].plot(history["epoch"], history["accuracy"], label="Training")
    axes[1].plot(history["epoch"], history["val_accuracy"], label="Validation")
    axes[1].set_title("Accuracy")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "training_curves.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=20)
    ax.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (test set)")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def main() -> None:
    import tensorflow as tf
    from tensorflow import keras
    from model import build_model

    tf.keras.utils.set_random_seed(SEED)

    root = find_class_root(DATA_DIR)
    if root is None:
        sys.exit("Dataset not found. Run `python src/download_data.py` first.")

    df = list_images(root)
    train_df, val_df, test_df = split_dataset(df)
    splits = {
        name: {CLASS_NAMES[i]: int(n) for i, n in part["label"].value_counts().sort_index().items()}
        for name, part in (("train", train_df), ("validation", val_df), ("test", test_df))
    }
    print(f"Images: {len(train_df)} train, {len(val_df)} validation, {len(test_df)} test")

    train_ds = make_dataset(train_df, shuffle=True)
    val_ds = make_dataset(val_df)
    test_ds = make_dataset(test_df)

    model = build_model()
    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5),
    ]
    history = model.fit(train_ds, validation_data=val_ds, epochs=MAX_EPOCHS,
                        class_weight=class_weights(train_df["label"]), callbacks=callbacks)

    MODELS_DIR.mkdir(exist_ok=True)
    model.save(MODEL_PATH)

    probs = model.predict(test_ds)
    metrics = save_reports(history.history, test_df, probs, splits,
                           epochs_trained=len(history.history["loss"]))

    print("\nTest results")
    print(f"  Accuracy: {metrics['accuracy']:.4f}")
    print(f"  Macro F1: {metrics['macro_f1']:.4f}")
    for name, m in metrics["per_class"].items():
        print(f"  {name:<16} precision {m['precision']:.2f}  recall {m['recall']:.2f}  f1 {m['f1']:.2f}")
    print(f"\nSaved model to {MODEL_PATH.relative_to(PROJECT_ROOT)} "
          f"and results to {REPORTS_DIR.relative_to(PROJECT_ROOT)}/")


if __name__ == "__main__":
    main()
