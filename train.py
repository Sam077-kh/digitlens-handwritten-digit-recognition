"""Train DigitLens and write reproducible evaluation artifacts.

Run: python train.py
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

from model_utils import evaluate_model, prepare_data, train_model

ROOT = Path(__file__).resolve().parent


def main():
    x_train, x_test, y_train, y_test = prepare_data()
    model = train_model(x_train, y_train)
    metrics = evaluate_model(model, x_test, y_test)
    metrics["training_samples"] = int(len(y_train))
    metrics["algorithm"] = "RandomForestClassifier (200 trees)"
    metrics["random_state"] = 42
    metrics["split"] = "80% training / 20% held-out test, stratified"

    (ROOT / "artifacts").mkdir(exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    joblib.dump(model, ROOT / "artifacts" / "digit_model.joblib")
    (ROOT / "reports" / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    disp = ConfusionMatrixDisplay(confusion_matrix=np.asarray(metrics["confusion_matrix"]), display_labels=list(range(10)))
    fig, ax = plt.subplots(figsize=(7, 6))
    disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title("DigitLens — Confusion Matrix (Held-out Test Set)")
    fig.tight_layout()
    fig.savefig(ROOT / "reports" / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    print(f"Training images: {len(y_train)}")
    print(f"Test images:     {len(y_test)}")
    print(f"Test accuracy:   {metrics['accuracy']:.2%}")
    print(f"Macro F1 score:  {metrics['macro_f1']:.3f}")
    print("Saved trained model and evaluation artifacts.")


if __name__ == "__main__":
    main()
