"""DigitLens: a beginner-friendly, genuinely trained AI demo.

Run: streamlit run app.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from model_utils import evaluate_model, prepare_data, preprocess_upload, train_model

st.set_page_config(page_title="DigitLens | AI Digit Recognition", page_icon="🔢", layout="wide")

st.markdown(
    """
<style>
  .block-container {max-width: 1130px; padding-top: 2rem;}
  h1 {letter-spacing: -0.04em;}
  .caption {color: #7b8794; font-size: 0.94rem;}
  .highlight {border-radius: 12px; padding: 0.75rem 1rem; background: rgba(100,120,220,.08);}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Training the digit recognition model…")
def get_model_and_data():
    x_train, x_test, y_train, y_test = prepare_data()
    model = train_model(x_train, y_train)
    metrics = evaluate_model(model, x_test, y_test)
    return model, x_train, x_test, y_train, y_test, metrics


model, x_train, x_test, y_train, y_test, metrics = get_model_and_data()

st.sidebar.title("🔢 DigitLens")
page = st.sidebar.radio("Explore", ["Try a prediction", "Model performance", "How it works"])
st.sidebar.divider()
st.sidebar.caption("Built with Python, scikit-learn, and Streamlit. Uses an included educational dataset; no API key needed.")

st.title("DigitLens")
st.caption("Handwritten Digit Recognition • Your first machine-learning model")
st.write("A real machine-learning classifier learns patterns from handwritten digits and predicts numbers from **0 to 9**.")

c1, c2, c3 = st.columns(3)
c1.metric("Dataset", "1,797 images")
c2.metric("Held-out accuracy", f"{metrics['accuracy']:.1%}")
c3.metric("Model", "Random Forest")
st.divider()


def show_digit(values, title):
    fig, ax = plt.subplots(figsize=(3.6, 3.6))
    ax.imshow(values.reshape(8, 8), cmap="gray_r", vmin=0, vmax=16, interpolation="nearest")
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


def show_prediction(values, true_label=None):
    predicted = int(model.predict(values)[0])
    probabilities = model.predict_proba(values)[0]
    col_img, col_result = st.columns([1, 1.6], gap="large")
    with col_img:
        show_digit(values, "What the model sees (8 × 8)")
    with col_result:
        st.subheader(f"Prediction: {predicted}")
        st.write(f"Model vote share: **{probabilities[predicted]:.1%}**")
        if true_label is not None:
            if predicted == true_label:
                st.success(f"Correct! Actual handwritten digit: {true_label}")
            else:
                st.warning(f"Not quite. Actual digit: {true_label}")
        st.caption("These model vote shares are not guaranteed to be calibrated probabilities.")
        chart = pd.DataFrame({"Model vote share": probabilities}, index=[str(i) for i in range(10)])
        st.bar_chart(chart, height=230)


if page == "Try a prediction":
    st.subheader("Try the AI model")
    source = st.radio("Choose an input", ["A real test-set digit", "Upload my own image"], horizontal=True)

    if source == "A real test-set digit":
        st.write("These images were **not used for training**. Select one and check if the model predicts it correctly.")
        if "digit_index" not in st.session_state:
            st.session_state["digit_index"] = 16
        if st.button("Try another random example", type="secondary"):
            st.session_state["digit_index"] = int(np.random.default_rng().integers(1, len(y_test) + 1))
        index = st.slider("Test image number", min_value=1, max_value=len(y_test), key="digit_index")
        sample = index - 1
        show_prediction(x_test[sample].reshape(1, -1), true_label=int(y_test[sample]))

    else:
        st.write("Upload a photo or drawing containing **one large, clear digit**. For best results, use a plain background.")
        polarity = st.radio(
            "Image style",
            ["Dark digit on light background", "Light digit on dark background"],
            horizontal=True,
        )
        upload = st.file_uploader("Upload a JPG or PNG", type=["jpg", "jpeg", "png"])
        if upload is not None:
            try:
                image = Image.open(upload)
                if image.width * image.height > 18_000_000:
                    st.error("Please upload a smaller image (under 18 megapixels).")
                else:
                    values = preprocess_upload(
                        image, dark_digit_on_light=(polarity == "Dark digit on light background")
                    )
                    show_prediction(values)
            except (OSError, ValueError) as err:
                st.error(f"Could not process this image: {err}")
        st.info("Important: accuracy shown above measures the built-in test set, not photos you upload. External images can be harder for this model.")

elif page == "Model performance":
    st.subheader("How do we know the AI learned something?")
    st.write(
        "We trained on 80% of the images and evaluated on a separate 20%. "
        "This avoids grading the model on pictures it already studied."
    )
    a, b, c = st.columns(3)
    a.metric("Training images", f"{len(y_train):,}")
    b.metric("Test images", f"{len(y_test):,}")
    c.metric("Macro F1", f"{metrics['macro_f1']:.3f}")
    st.markdown("**Confusion matrix** — rows are true digits, columns are predictions")
    fig, ax = plt.subplots(figsize=(7, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=confusion_matrix(y_test, model.predict(x_test)), display_labels=list(range(10)))
    disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.write("Most predictions fall along the diagonal: that is where the predicted digit equals the real digit.")
    st.caption("A random forest is a classical machine-learning model; this demo is not a deep-learning neural network.")

else:
    st.subheader("The AI process, in four steps")
    st.markdown(
        """
**1. Data** — We use the built-in scikit-learn dataset of 1,797 handwritten digit images. Each image is only 8 × 8 pixels, so it becomes 64 input numbers.

**2. Training** — A Random Forest learns patterns by combining predictions from 200 decision trees.

**3. Testing** — A separate group of images is held aside, then accuracy and a confusion matrix are calculated.

**4. Deployment** — This Streamlit web app allows a user to try predictions and see the model's behavior.
"""
    )
    st.markdown("**Skills demonstrated:** Python, NumPy, scikit-learn, supervised learning, train/test splitting, model evaluation, Streamlit, GitHub deployment.")
    st.info("This is an educational mini-project. Results on the small digits dataset do not imply it will work equally well on handwriting from real-world phone photos.")
