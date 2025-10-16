# Twitter Sentiment Analysis

A clean, reproducible baseline for classifying tweet sentiment (positive/negative/neutral) using the Kaggle dataset by Abhishek Shrivastava.

- Dataset: https://www.kaggle.com/datasets/abhi8923shriv/sentiment-analysis-dataset
- Notebook: `sentiment_notebook.ipynb`
- Data files expected in repo root: `train.csv`, `test.csv`
- Artifacts output: `artifacts/model.joblib`, `artifacts/metadata.json`

## What this project shows
- Compact EDA and text cleaning
- Strong baseline: TF‑IDF + Logistic Regression with class weighting
- Proper evaluation: accuracy, F1 (macro), confusion matrix, top text features
- Exported model + minimal inference helper

## Metrics table
Model comparison (test accuracy):

| Vectorizer | Classifier           | Accuracy |
|------------|----------------------|---------:|
| Count      | Multinomial NaiveBayes |   66.3% |
| TF‑IDF     | Multinomial NaiveBayes |   65.4% |
| Count      | Logistic Regression  |   70.7% |
| TF‑IDF     | Logistic Regression  |   71.1% |

## Results at a glance

These results come from the notebook’s 80/20 stratified validation split on the Kaggle training data.

- Best model: Logistic Regression + TF‑IDF (1–2-grams), class_weight=balanced
- Validation accuracy: ~0.691
- F1‑macro: ~0.695
- Confusion matrix: neutral vs negative is the most common confusion (as is typical for short tweets)

Top indicative features by class (sample):
- Negative: sad, sorry, miss, hate, sucks, sick, bored, tired, headache
- Neutral: hows, is it, but, me too, did, then, watching, yeah
- Positive: love, good, thanks, happy, awesome, great, nice, amazing, fun, excited

## Interpreting and trusting the model
- Qualitative review of top features shows polarity‑consistent terms (e.g., love/happy vs sad/hate).
- Confusion matrix indicates neutral/negative is hardest to separate in short, context‑poor tweets.
- If you need higher performance, consider a transformer baseline (e.g., DistilBERT) as a follow‑up.

## Setup

1) Create a virtual environment (optional but recommended)

```bash
python -m venv .venv
source .venv/Scripts/activate
```

2) Install dependencies

```bash
pip install -r requirements.txt
```

## Run the notebook
Open `sentiment_notebook.ipynb` and run all cells. The notebook will:
- Load `train.csv` and `test.csv`
- Train/validate TF‑IDF + Logistic Regression
- Save `artifacts/model.joblib` and `artifacts/metadata.json`
- Provide a small `predict_sentiment()` demo

Tip: Set `SAMPLE_FRAC` in the notebook for faster iterations.

## Inference example (Python)
```python
import joblib
pipe = joblib.load('artifacts/model.joblib')
pipe.predict(['I love this!', 'This is terrible...'])
```

## License
MIT. See `LICENSE`.
