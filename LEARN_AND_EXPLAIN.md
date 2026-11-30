# Learn your own AI project in 15 minutes

**Project name:** DigitLens — Handwritten Digit Recognition

## 1. What problem does it solve?

People write numbers in different styles. This project demonstrates how a computer can classify a picture of a handwritten number from 0–9 using patterns learned from examples.

## 2. What is a machine-learning model?

A model is a mathematical program that learns patterns from training data rather than using rules like "if the top line is curved, it must be a 3." Here, the model is a **Random Forest classifier**, which combines the predictions of 200 decision trees.

It is a **machine-learning AI model**, but **not** a generative AI model or deep-learning neural network.

## 3. How does this one work?

**Input**: Each digit is an 8x8 grayscale picture, represented as 64 numbers from 0 (dark) to 16 (bright).

**Labels**: Each picture is tagged with the correct number, 0 through 9.

**Training**: We train on 1,437 labeled pictures. The Random Forest learns to split examples using their pixel values.

**Testing**: We ask it to predict 360 pictures it never used for training. We compare the predictions against the correct labels.

**Result**: In our recorded run with seed 42, the model got 347 out of 360 pictures correct = **96.39% test accuracy**.

**App**: The Streamlit interface lets a person choose a test example or upload their own image. The uploaded image is resized to 8x8 and passed to the trained classifier.

## 4. Key interview terms

- **Dataset**: A collection of examples (here: pictures and their correct digit labels).
- **Feature**: An input number; here there are 64 pixel-intensity features per image.
- **Classification**: Predicting a category, such as digit 3 rather than digit 7.
- **Training data**: Examples the model learns from.
- **Test data**: Examples reserved to check performance on unseen data.
- **Random Forest**: A machine-learning model that combines predictions from many decision trees.
- **Accuracy**: Percentage of test images classified correctly.
- **Confusion matrix**: A table that shows which true digits were predicted as which other digits.
- **Overfitting**: When a model memorizes training examples but performs poorly on new ones.
- **Deployment**: Making the model available through a web app other people can open.

## 5. Questions an interviewer might ask

**Q: What did you build?**

A: I worked on DigitLens, a beginner end-to-end handwritten digit classifier built in Python. It uses scikit-learn's digits dataset, a Random Forest model, an 80/20 train-test split, and a Streamlit interface. The held-out test accuracy was 96.39%.

**Q: Why a Random Forest?**

A: It is a strong and understandable baseline for small structured datasets. The model combines several decision trees, and scikit-learn makes it straightforward to train and evaluate.

**Q: Is this deep learning or generative AI?**

A: No. It is supervised *classical machine learning*. I chose this to first understand a complete AI pipeline.

**Q: How did you prevent training-test leakage?**

A: I split the dataset before calling `fit` and evaluated predictions only using the held-out test set.

**Q: What does 96.39% really mean?**

A: It was correct for 347 out of 360 held-out images from this particular dataset, using a fixed split and random seed. It does not guarantee 96% on external phone photos.

**Q: What did ChatGPT do?**

A: ChatGPT helped scaffold and explain the project. I ran the training, checked the results, explored predictions, deployed the project, and [describe one actual improvement you personally made]. **Only say the parts you have really done.**

**Q: What would you improve?**

A: I would compare against an SVM or a simple neural network, add cross-validation, and collect extra handwriting samples to evaluate domain shift.

## 6. Make it genuinely yours before submitting

1. Run `python train.py`; note the printed accuracy.
2. Run the web app; inspect at least three test digits, including a misclassification if possible.
3. Change `n_estimators=200` to `n_estimators=100` in `model_utils.py` and rerun the training. Record whether accuracy changes. (Then choose your preferred setting.)
4. Read the source code and understand what `fit`, `predict`, and `predict_proba` mean.
5. Publish the GitHub repo and live demo; click both links to confirm they work.

**Only after doing these steps** should you claim basic hands-on experience. It is okay to describe yourself as a beginner who completed a guided mini-project.
