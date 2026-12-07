# Brain CT stroke classification

Deep-learning classifier that labels a brain CT slice as **Bleeding**, **Ischemia** or **Normal**, with a Streamlit web app for trying the trained model.

> Research demo only. It is not a medical device and must not be used for diagnosis or treatment decisions.

## Project flow

```
Kaggle dataset ──► Kaggle notebook (train CNN) ──► brain_stroke_cnn.keras
                                                          │
                          Kaggle API token (.env) ◄───────┤  download_model.py
                                                          ▼
                                        models/brain_stroke_cnn.keras ──► Streamlit app (app.py)
```

### 1. Data

- Dataset: [Brain Stroke CT Dataset](https://www.kaggle.com/datasets/ozguraslank/brain-stroke-ct-dataset) with three class folders (`Bleeding`, `Ischemia`, `Normal`) and an `External_Test` folder with `labels.csv`.
- The notebook counts images per class, plots the class distribution, shows sample images and inspects image shapes.

### 2. Preprocessing and split

- Each image is read as **grayscale**, resized to **128 x 128** and scaled to **0-1** (`/ 255`).
- Labels: `Bleeding = 0`, `Ischemia = 1`, `Normal = 2`.
- Stratified **80 / 20** train / validation split (`random_state=42`).
- Augmentation on the training set only: rotation (10 degrees), width/height shift (5%), zoom (10%). No flips, because orientation matters in medical images.

### 3. Model and training

- Sequential **CNN** with four convolutional blocks (32 -> 64 -> 128 -> 256 filters), batch normalization, max pooling, dropout, global average pooling and dense layers ending in a 3-way **softmax**.
- Balanced class weights to handle class imbalance, Adam (learning rate 0.0002), categorical cross-entropy with label smoothing 0.05, up to 100 epochs with `EarlyStopping` (restores best weights), `ReduceLROnPlateau` and `ModelCheckpoint` callbacks.
- The model with the best validation loss is saved as `brain_stroke_cnn.keras`.

### 4. Evaluation

On the validation set (1,775 images): **accuracy 86.6%**, macro F1 0.85.

| Class    | Precision | Recall | F1     |
|----------|-----------|--------|--------|
| Bleeding | 0.8810    | 0.8467 | 0.8635 |
| Ischemia | 0.8406    | 0.7235 | 0.7776 |
| Normal   | 0.8696    | 0.9481 | 0.9071 |

The notebook also shows the confusion matrix (raw and normalized), actual-vs-predicted images and an evaluation on the external test set.

### 5. Deployment (Streamlit)

1. The notebook output on Kaggle contains `brain_stroke_cnn.keras`.
2. `download_model.py` authenticates with your **Kaggle API token** and downloads that file into `models/`.
3. `app.py` loads the model once (cached), applies the same preprocessing as training, and shows the prediction, confidence, per-class probabilities and the preprocessed model input.

## Setup

Requires Python 3.13 (tested) and a [Kaggle API token](https://www.kaggle.com/settings/api).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your token (`.env` is git-ignored):

```
KAGGLE_API_TOKEN=your_kaggle_api_token_here
```

Download the model (also available as a button in the app):

```powershell
python download_model.py
```

The notebook must have been run on Kaggle with **Save & Run All (Commit)** so that `brain_stroke_cnn.keras` exists in its output.

## Run the app

```powershell
streamlit run app.py
```

Upload a PNG, JPG, BMP or TIFF brain CT slice to get the predicted class and probabilities.

## Deploy on Streamlit Community Cloud

1. Create the app from this repository with `app.py` as the main file (Python 3.12 or 3.13 in Advanced settings).
2. In **Advanced settings > Secrets** add your token (the model is not stored in git; the app downloads it on first start):

```toml
KAGGLE_API_TOKEN = "your_kaggle_api_token_here"
```

## Project files

| File | Purpose |
|------|---------|
| `othman-72-brainct-strokeclassification.ipynb` | Data exploration, training and evaluation |
| `download_model.py` | Downloads the trained model from Kaggle using the API token |
| `app.py` | Streamlit user interface |
| `.streamlit/config.toml` | App theme |
| `requirements.txt` | App dependencies (the notebook also uses matplotlib, seaborn and scikit-learn on Kaggle) |
| `.env.example` | Template for the Kaggle token |
