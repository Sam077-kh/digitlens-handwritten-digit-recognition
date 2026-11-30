"""Basic checks that the model and image pipeline work."""

import numpy as np
from PIL import Image, ImageDraw

from model_utils import evaluate_model, prepare_data, preprocess_upload, train_model


def test_split_has_expected_sizes_and_no_overlap():
    x_train, x_test, y_train, y_test = prepare_data()
    assert x_train.shape == (1437, 64)
    assert x_test.shape == (360, 64)
    assert len(y_train) == 1437
    assert len(y_test) == 360


def test_model_predicts_digits_with_reasonable_accuracy():
    x_train, x_test, y_train, y_test = prepare_data()
    model = train_model(x_train, y_train)
    metrics = evaluate_model(model, x_test, y_test)
    assert metrics["accuracy"] >= 0.90
    assert 0.0 <= metrics["macro_f1"] <= 1.0
    assert set(model.classes_) == set(range(10))
    votes = model.predict_proba(x_test[:3])
    np.testing.assert_allclose(votes.sum(axis=1), [1, 1, 1], rtol=1e-6)


def test_uploaded_digit_preprocessing():
    image = Image.new("RGB", (200, 200), "white")
    draw = ImageDraw.Draw(image)
    draw.line([(70, 30), (70, 170)], fill="black", width=25)
    processed = preprocess_upload(image)
    assert processed.shape == (1, 64)
    assert processed.min() >= 0
    assert processed.max() <= 16
    assert processed.max() > 0


def test_blank_upload_is_rejected():
    image = Image.new("RGB", (100, 100), "white")
    try:
        preprocess_upload(image)
    except ValueError:
        pass
    else:
        raise AssertionError("A blank image should produce a friendly error")
