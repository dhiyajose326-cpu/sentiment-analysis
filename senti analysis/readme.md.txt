# Sentiment Analysis (Twitter_Data)

## Project Overview

**Sentiment Analysis** is a project that builds a machine learning pipeline to classify tweets into three sentiment classes: **negative (-1)**, **neutral (0)**, and **positive (+1)**. The dataset used for this project is `Twitter_Data.csv` containing two columns:

* `clean_text`: cleaned tweet text (string)
* `category`: sentiment label (-1, 0, 1)

This repository contains code to preprocess text, extract TF-IDF features, train multiple models (Logistic Regression, Multinomial Naive Bayes, Linear SVM), evaluate them, and visualize results.

---

## Contents

* `Sentiment Analysis DS1 P4L1.ipynb` — Jupyter notebook with the full pipeline, experiments, visualizations and sample predictions.
* `README.md` — this file (project overview and usage).
* `requirements.txt` — Python dependencies to reproduce the environment.
* `data/` — (optional) folder to store `Twitter_Data.csv` (not included in repo for privacy/size reasons).

---

## Key Steps in the Pipeline

1. **Data loading & inspection** — load `Twitter_Data.csv`, check for missing values and label distribution.
2. **Cleaning & preprocessing** — remove URLs, punctuation, digits; lowercase; tokenize; remove stopwords; lemmatize using NLTK.
3. **Feature extraction** — use `TfidfVectorizer(max_features=5000, ngram_range=(1,2))` to produce input features.
4. **Train-test split** — use `train_test_split(..., test_size=0.2, random_state=42)` to create training and test sets.
5. **Model training** — train and compare `LogisticRegression`, `MultinomialNB`, and `LinearSVC`.
6. **Evaluation** — compute accuracy, classification report (precision, recall, F1), and confusion matrix; visualize results with matplotlib/seaborn.
7. **Prediction utility** — helper function `predict_sentiment(text)` that preprocesses input text, vectorizes and predicts using the best model.

---

## How to run

1. Clone the repository:

```bash
git clone <your-repo-url>
cd <your-repo-folder>
```

2. (Recommended) Create a virtual environment and activate it:

```bash
python -m venv venv
# macOS / Linux
source venv/bin/activate
# Windows (PowerShell)
venv\Scripts\Activate.ps1
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Place your dataset `Twitter_Data.csv` inside a `data/` folder at repo root, or update the notebook to point to your file location.

5. Open and run the notebook:

```bash
jupyter notebook "Sentiment Analysis DS1 P4L1.ipynb"
```

or convert to script and run:

```bash
python sentiment_pipeline.py
```

---

## Notes & Tips

* **Missing labels**: the notebook demonstrates how to drop rows where `category` or `clean_text` is `NaN` to avoid errors such as `ValueError: Input y contains NaN`.
* **Label sanity check**: make sure labels are exactly `-1`, `0`, and `1` (integers). Use `df['category'].unique()` and `df = df[df['category'].isin([-1,0,1])]` if needed.
* **NLTK downloads**: the notebook calls `nltk.download('stopwords')` and `nltk.download('wordnet')` — these require one-time downloads; if running headless, download them before packaging.
* **Performance**: LinearSVC is often a strong baseline for text classification. For further improvements consider class-weighting, hyperparameter tuning (GridSearchCV), or transformer-based models (BERT).

---

## Reproducibility

* Use `random_state=42` in `train_test_split` and model initializers (where applicable) to maintain reproducible splits and results.
* Save trained models using `joblib.dump()` or `pickle` if you want to reuse the best model for inference without retraining.

---

## Example: Predicting a single sentence (from the notebook)

```python
sample_text = "I love this new phone!"
print(predict_sentiment(sample_text))  # -> "Positive 😊"
```