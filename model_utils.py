"""Training, evaluation, and image preprocessing for DigitLens."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42


def prepare_data():
    """Return a reproducible, stratified 80/20 split of the digits dataset."""
    digits = load_digits()
    x_train, x_test, y_train, y_test = train_test_split(
        digits.data,
        digits.target,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=digits.target,
    )
    return x_train, x_test, y_train, y_test


def train_model(x_train, y_train):
    """Fit a Random Forest classifier on the training data only."""
    model = RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(x_train, y_train)
    return model


def evaluate_model(model, x_test, y_test):
    """Compute metrics on the held-out test data."""
    predictions = model.predict(x_test)
    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "macro_f1": float(f1_score(y_test, predictions, average="macro")),
        "classification_report": classification_report(y_test, predictions, output_dict=True),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "test_samples": int(len(y_test)),
    }


def preprocess_upload(image: Image.Image, dark_digit_on_light: bool = True) -> np.ndarray:
    """Convert an uploaded digit photo to the dataset's 64-pixel feature format.

    The training set has bright handwritten digits on dark backgrounds, with
    intensities from 0 to 16. External photos differ from the training set,
    so their predictions may be less reliable than test-set accuracy suggests.
    """
    gray = ImageOps.grayscale(image)
    gray = ImageOps.autocontrast(gray)
    if dark_digit_on_light:
        gray = ImageOps.invert(gray)

    pixels = np.asarray(gray, dtype=np.uint8)
    foreground = pixels > 40
    if not np.any(foreground):
        raise ValueError("The image appears blank. Please upload a clear single digit.")

    ys, xs = np.nonzero(foreground)
    crop = gray.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    # Keep the handwritten shape inside a 6x6 region with a one-pixel border.
    crop.thumbnail((6, 6), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (8, 8), color=0)
    offset = ((8 - crop.width) // 2, (8 - crop.height) // 2)
    canvas.paste(crop, offset)
    values = np.asarray(canvas, dtype=np.float64) * (16.0 / 255.0)
    return values.reshape(1, 64)
