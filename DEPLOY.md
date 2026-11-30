# Publish your GitHub code and live AI demo

You can use free accounts. You do not need to buy hosting or obtain API keys.

## Part 1 — Create a GitHub repository

1. Create or sign in to an account at https://github.com.
2. Open https://github.com/new.
3. **Repository name:** `digitlens-handwritten-digit-recognition`.
4. **Visibility:** Public (so recruiters can review your code).
5. Click **Create repository**.
6. Extract the project ZIP from ChatGPT to a normal folder on your computer.
7. In your empty GitHub repository, choose **uploading an existing file** (or **Add file → Upload files** if you created the repo with a README).
8. Drag the **contents of the extracted project folder** into the upload area, preserving subfolders. **Do not upload just the ZIP file.** If your browser does not accept folders, upload root files first and add the `reports`, `notebooks`, `tests`, and `.streamlit` subfolders with GitHub's file editor or Git.
9. Scroll down and choose **Commit changes**. Refresh the repo and confirm that `app.py`, `model_utils.py`, and `requirements.txt` are at its top level.

Your source-code link will be formatted like:

`https://github.com/YOUR_USERNAME/digitlens-handwritten-digit-recognition`

Use your actual GitHub username, not the placeholder text.

## Part 2 — Deploy an interactive demo (Streamlit Community Cloud)

1. Sign in at https://share.streamlit.io/ using the GitHub account you used above.
2. Start a new deployment, choosing the existing repository.
3. Select your GitHub repository.
4. Choose the main branch, normally `main`.
5. Set **Main file path** to `app.py`.
6. Click **Deploy**. Streamlit installs packages from `requirements.txt` automatically and builds a public link.
7. Open the deployed app and make a digit prediction to verify that it works.

You should now have a **real live demo URL** similar to:

`https://digitlens-demo.streamlit.app`

That is a URL **format example**. Streamlit assigns the real link when your deployment succeeds. Do not submit an example or placeholder URL.

Official Streamlit deployment guide: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy

## Part 3 — Fill in the job application

After the repo and demo are published, and after *you personally* run and understand this mini-project, you could say:

- Knowledge of AI Model Development: **Yes — beginner level**
- Working knowledge of AI models: **Yes — beginner, hands-on with a supervised learning classifier**
- Built your own AI model: **Yes — if you ran the training and did meaningful hands-on work, accurately describing it as a guided project**
- Demo / project link: Paste your real `https://...streamlit.app` URL and your GitHub repository link.

If you have not gone through the code yourself or cannot explain the model, **do not claim a skill you do not have**. The goal is to gain and show actual introductory experience.

## Common issues

- **`ModuleNotFoundError`:** Confirm `requirements.txt` is at the repository root and the deployment uses `app.py`.
- **Only a ZIP file visible in GitHub:** Extract the ZIP and upload the actual source files.
- **App shows a startup spinner:** The app trains the small model on first run; reload if a deployment error appears and check your app logs.
- **Need a Kaggle notebook link instead?** Upload `notebooks/digit_recognition.ipynb` as a new Kaggle notebook, run all cells, save a public version, and copy the URL shown by Kaggle. Only submit the link after publishing.
