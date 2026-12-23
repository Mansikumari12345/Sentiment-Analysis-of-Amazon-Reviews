# Review Sentiment Classifier

Binary sentiment analysis on Amazon product reviews. Given the text of a review, the
model predicts **negative** or **positive** and returns a confidence score.

The model is served by a **Flask REST API** and the web page is a **Streamlit client** that
calls that API over HTTP, so the model and the interface are two separate processes.

This started as a college group project. I rebuilt it end to end so that every number
below comes from a run I can reproduce.

![App screenshot](screenshots/app_prediction.png)

## Results

Trained on **160,000 reviews** (80,000 negative,
80,000 positive) and scored on a held-out
**4,000 reviews** that the model never saw during training or model selection.

### Model comparison, same features and same split

All six models use the same TF-IDF features and the same training rows, so the only thing
that differs is the classifier.

| Model | Accuracy | Macro F1 | F1 negative | F1 positive | Fit time |
|---|---|---|---|---|---|
| **Linear SVM** | 0.9055 | 0.9055 | 0.9061 | 0.9049 | 10.6 s |
| Logistic Regression | 0.8955 | 0.8955 | 0.8954 | 0.8956 | 8.4 s |
| Multinomial Naive Bayes | 0.8778 | 0.8777 | 0.8772 | 0.8783 | 8.0 s |
| XGBoost | 0.8545 | 0.8545 | 0.8530 | 0.8560 | 26.8 s |
| Random Forest | 0.8472 | 0.8472 | 0.8449 | 0.8495 | 28.8 s |
| Decision Tree | 0.7873 | 0.7872 | 0.7878 | 0.7867 | 192.9 s |

![Model comparison](screenshots/model_comparison.png)

**Linear SVM wins** with 90.55% accuracy and 0.905 macro
F1, 1.0 accuracy points ahead of Logistic Regression. The two
linear models are close and both beat every tree model. A single decision tree reaches
0.787: it splits on one
word at a time and overfits the sparse vocabulary. Random Forest and XGBoost recover a lot
of that gap by averaging many trees, but they still trail the linear models, because a tree
can only ask "is this word here?" while a linear model adds up hundreds of small weighted
word signals at once.

### Cross-validation on the training split

The three fast models were also scored with 5-fold cross-validation on the 160,000
training reviews, so the comparison does not rest on a single split. The tree ensembles
are not cross-validated: five folds of a 150-tree forest costs far more time than it adds.

| Model | CV accuracy | CV macro F1 | Total time |
|---|---|---|---|
| Logistic Regression | 0.9059 ± 0.0019 | 0.9059 ± 0.0019 | 38 s |
| Linear SVM | 0.9054 ± 0.0009 | 0.9054 ± 0.0009 | 49 s |
| Multinomial Naive Bayes | 0.8887 ± 0.0020 | 0.8887 ± 0.0020 | 38 s |

### The final model in detail

| Metric | Value |
|---|---|
| Accuracy | **90.55%** |
| Macro F1 | **0.905** |
| Weighted F1 | 0.905 |

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| negative | 0.9007 | 0.9115 | 0.9061 | 2,000 |
| positive | 0.9104 | 0.8995 | 0.9049 | 2,000 |

![Confusion matrix](screenshots/confusion_matrix_best.png)

Of the 4,000 held-out reviews, 3,622 are classified correctly,
201 positive reviews are wrongly called negative and 177 negative reviews are wrongly
called positive. The two error types are close to balanced, which is what the equal class
sizes should give.

## Dataset

- **Source:** [`SetFit/amazon_reviews_multi_en`](https://huggingface.co/datasets/SetFit/amazon_reviews_multi_en) on Hugging Face
- **Files used:** `train.jsonl` (200,000 reviews), `test.jsonl` (5,000 reviews)
- **Rows used:** 40,000 sampled per star rating for training
  (160,000 rows), all 4,000 held-out rows for testing
- **Label rule:** 1-2 stars → negative, 4-5 stars → positive, **3 stars dropped**
- **Why 3 stars are dropped:** a 3-star review is a mixed review. Forcing it into one class
  teaches the model to guess, and it hides the real problem instead of solving it.
- **Licence:** the Hugging Face dataset card declares **Apache-2.0**. The text comes from
  Amazon's Multilingual Amazon Reviews Corpus (Keung et al., EMNLP 2020), which Amazon has
  since deprecated. Used here for a non-commercial academic project only.

`src/data.py` downloads the two files on first run and caches them in `data/`. Nothing is
committed there, and no API key is needed.

## Project structure

```
amazon-review-sentiment-analysis/
├── README.md                     # this file
├── api.py                        # Flask REST API: GET /health, POST /predict
├── app.py                        # Streamlit client, calls the API over HTTP
├── conftest.py                   # puts the project root on sys.path for pytest
├── notebooks/
│   ├── sentiment_analysis.ipynb  # exploration, model comparison, error analysis
│   └── sentiment_analysis.html   # rendered copy of the notebook
├── src/
│   ├── data.py                   # download, load, binary labelling, sampling
│   ├── preprocess.py             # clean_text(), shared by training and prediction
│   ├── models.py                 # the six classifiers + the TF-IDF pipeline
│   ├── train.py                  # trains, compares, saves everything into Models/
│   └── predict.py                # SentimentPredictor: load the saved model and predict
├── tests/
│   ├── test_predict.py           # prediction path, confidence, edge cases
│   └── test_api.py               # the API contract, using Flask's test client
├── Models/
│   ├── sentiment_model.joblib    # the saved pipeline (TF-IDF + classifier)
│   ├── metrics.json              # every number in this README
│   ├── model_comparison.csv      # the comparison table
│   ├── cv_results.csv            # the cross-validation table
│   ├── classification_report.txt
│   ├── model_comparison.png
│   ├── model_comparison_table.png
│   ├── confusion_matrices.png    # one per model
│   └── confusion_matrix_best.png
├── reports/
│   ├── class_balance.png
│   ├── review_length.png
│   └── top_words.png
├── screenshots/
│   ├── api_health.png
│   ├── app_negative.png
│   ├── app_prediction.png
│   ├── confusion_matrices.png
│   ├── confusion_matrix_best.png
│   ├── model_comparison.png
│   └── model_comparison_table.png
├── requirements.txt
├── RUN_GUIDE_WINDOWS.md          # step-by-step setup on Windows
└── .gitignore
```

## How to run it

Two terminals, both open in the project folder. The API must be running before the web app
can answer anything.

```bash
# once
pip install -r requirements.txt
python -m src.train          # downloads the data, trains, saves Models/

# terminal 1 - the API
python api.py                # http://127.0.0.1:5000

# terminal 2 - the client
python -m streamlit run app.py
```

`RUN_GUIDE_WINDOWS.md` has the same steps written out for Windows, with what you should
see after each command and a troubleshooting table.

The saved model is already in `Models/`, so the API and the app work without retraining.

## API

```bash
curl http://127.0.0.1:5000/health
```

```json
{"status": "ok", "model": "Linear SVM", "labels": ["negative", "positive"], "trained_on_rows": 160000}
```

```bash
curl -X POST http://127.0.0.1:5000/predict \
     -H "Content-Type: application/json" \
     -d '{"review": "Works great, very happy with it."}'
```

```json
{"review": "Works great, very happy with it.", "label": "positive",
 "confidence": 0.98, "probabilities": {"negative": 0.02, "positive": 0.98},
 "model": "Linear SVM"}
```

An empty or missing `review` field returns HTTP 400 with an `error` message, so a bad
request never silently returns a prediction.

## The notebook

`notebooks/sentiment_analysis.ipynb` covers the whole project: class balance, review length,
the most frequent words per class, sample rows, the cleaning step, the TF-IDF matrix, the
six-model comparison, every confusion matrix, and the mistakes the final model makes.
Figures are written to `reports/`.

## How it works

1. **Clean the text** (`src/preprocess.py`): unescape HTML entities, drop `<br />` tags,
   lowercase, replace links and emails with placeholder tokens, remove punctuation, collapse
   whitespace. Stopwords are deliberately **kept**: words like "not" and "never" carry most
   of the sentiment, and TF-IDF already down-weights the frequent ones.
2. **TF-IDF features**: word unigrams and bigrams, `min_df=3`, 50,000 features, sublinear
   term frequency. The vectoriser sits inside the scikit-learn `Pipeline`, so in every fold
   the vocabulary is learned from the training part only and no test text leaks in.
3. **Six classifiers compared** on the same rows and the same held-out set.
4. **The winner by macro F1** is refit and evaluated once on the held-out set. Every number
   in this README comes from that run, written to `Models/metrics.json`.
5. **Saved with joblib** as one bundle (pipeline + label names), so the API and the tests
   load exactly what was evaluated.

## What I would improve next

- **Handle mixed reviews instead of dropping them.** 3-star reviews are the interesting
  case; the next version should predict a third "mixed" class and report how much harder
  it gets.
- **Dense features for the trees.** The tree models are behind because TF-IDF is sparse and
  high dimensional. Truncated SVD or word embeddings would give them a fair fight.
- **Character n-grams** to catch misspellings and negation forms ("dont", "wo'nt").
- **Calibrate the confidence** so "70% sure" means 70% of such reviews really are positive.
- **Batch endpoint and caching** on the API, since every request currently scores one review
  at a time.
