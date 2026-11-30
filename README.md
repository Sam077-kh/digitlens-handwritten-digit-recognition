# 🔢 DigitLens — Handwritten Digit Recognition

**An end-to-end beginner machine-learning mini-project**: train a genuine image classifier, evaluate it on unseen examples, and share an interactive web demo.

> Learning project built with AI assistance. Before describing it as your own project, run it, understand the code, and make a small improvement yourself.

## Results (reproducible)

- **96.39%** accuracy on a **held-out set of 360 images** (347 correct predictions out of 360)
- **0.963 macro F1 score**
- **1,797 handwritten images** in the scikit-learn digits dataset (each image is 8 x 8 pixels)
- **1,437 training** images / **360 test** images, stratified split, random seed 42
- Algorithm: **Random Forest with 200 trees** (classical machine learning, not a neural network)

![Confusion matrix for the held-out test set](reports/confusion_matrix.png)

## Demo features

- Predict unseen test-set digits (0–9), and see if a prediction is correct
- Upload a JPG or PNG of a single handwritten digit
- See model vote shares across all 10 classes
- Explore actual accuracy, F1, and a confusion matrix
- Read a short explanation of the full ML pipeline

*Note:* The 96.39% refers to the built-in test dataset, not arbitrary camera photos. Uploaded drawings can look quite different from the training data.

## Files

| File | Purpose |
|------|---------|
| `app.py` | Streamlit web application |
| `model_utils.py` | Data loading, training, evaluation, image preprocessing |
| `train.py` | Train model, save model file and performance chart |
| `requirements.txt` | Runtime Python dependencies |
| `requirements-dev.txt` | Includes Pytest for running tests |
| `notebooks/digit_recognition.ipynb` | Beginner notebook you can run in Jupyter or Kaggle |
| `tests/test_model.py` | Automated tests |
| `reports/metrics.json` | Real training and evaluation results |
| `LEARN_AND_EXPLAIN.md` | Plain-English walkthrough and interview preparation |
| `DEPLOY.md` | Step-by-step GitHub + Streamlit deployment |

## Run on your computer

Requires Python 3.10+.

```bash
# Run these commands from the unzipped project folder
python -m pip install -r requirements.txt
python train.py
python -m streamlit run app.py
```

The app will print a local URL such as `http://localhost:8501` in the terminal. Open it in your browser.

Run the optional tests with:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

## Publish your own project URL

See **[DEPLOY.md](DEPLOY.md)** for exact GitHub and Streamlit Community Cloud instructions. You will get:

- GitHub source code: `https://github.com/YOUR_USERNAME/digitlens-handwritten-digit-recognition`
- Live app: a `https://YOUR_APP_NAME.streamlit.app` link assigned when you deploy

These are **examples of URL formats, not live links**. Do not submit a URL until it actually opens and shows your project.

## Dataset and limitations

Dataset: `sklearn.datasets.load_digits` (a real 1,797-example educational classification dataset with 10 classes). It is packaged with scikit-learn, so the app does not download data or require secret credentials. A Random Forest classifier is trained on a fixed 80/20 train/test split. There is no user-data collection, but an uploaded image is processed inside the running app.

The upload feature converts a photo to an 8x8 image and may not generalize as well as the built-in digit dataset. The Random Forest's model vote shares should not be interpreted as calibrated probabilities.

## Future enhancements

1. Add cross-validation and compare Random Forest vs. SVM.
2. Build a freehand drawing widget.
3. Add a second model with a simple neural network and compare accuracy.

## Acknowledgement

Built as a beginner learning exercise using scikit-learn's example dataset and assistance from ChatGPT. The author should be able to explain what the code does, reproduce the training metrics, and make an independent edit before claiming hands-on skills.
