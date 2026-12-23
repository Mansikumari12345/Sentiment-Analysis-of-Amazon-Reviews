"""The models that get compared, and the shared feature pipeline.

Every model is trained on exactly the same TF-IDF features and the same
training rows, so the comparison table only reflects the classifier.
"""

from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.preprocess import clean_text

# Models whose cross-validation is cheap enough to run 5 folds on.
FAST_MODELS = ["Logistic Regression", "Linear SVM", "Multinomial Naive Bayes"]


class EncodedLabelsClassifier(BaseEstimator, ClassifierMixin):
    """Wrap a classifier that only accepts integer labels (XGBoost).

    XGBoost refuses string class names, so the labels are encoded to 0/1 for
    the inner model and decoded back on predict. Wrapping it keeps the outer
    Pipeline identical for every model, which is what makes the comparison fair.
    """

    def __init__(self, estimator=None):
        self.estimator = estimator

    def fit(self, X, y):
        self.encoder_ = LabelEncoder().fit(y)
        self.classes_ = self.encoder_.classes_
        self.estimator_ = clone(self.estimator).fit(X, self.encoder_.transform(y))
        return self

    def predict(self, X):
        return self.encoder_.inverse_transform(self.estimator_.predict(X))

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)


def build_pipeline(classifier) -> Pipeline:
    """TF-IDF features plus a classifier, fitted as one object.

    Keeping the vectoriser inside the pipeline means it is fitted only on the
    training part of each fold, so no test text ever leaks into the vocabulary.
    """
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    preprocessor=clean_text,
                    ngram_range=(1, 2),
                    min_df=3,
                    max_features=50000,
                    sublinear_tf=True,
                ),
            ),
            ("clf", classifier),
        ]
    )


def model_zoo() -> dict:
    """Six classifiers: three linear/NB baselines and three tree ensembles.

    The tree models get a lower feature-sampling rate because the TF-IDF matrix
    has 50,000 columns; without it each split would be far too slow and would
    mostly sample zero-valued features. XGBoost grows leaf-wise with a small bin
    count for the same reason: 50,000 columns is a lot of histograms.
    """
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, C=4.0, random_state=42
        ),
        "Linear SVM": LinearSVC(C=0.5, random_state=42),
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.3),
        "Decision Tree": DecisionTreeClassifier(
            min_samples_leaf=3, random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            min_samples_leaf=5,
            max_depth=40,
            max_features="sqrt",
            n_jobs=1,
            random_state=42,
        ),
        "XGBoost": EncodedLabelsClassifier(XGBClassifier(
            n_estimators=150,
            max_depth=6,
            grow_policy="lossguide",
            max_leaves=31,
            learning_rate=0.15,
            subsample=0.9,
            colsample_bytree=0.2,
            max_bin=16,
            tree_method="hist",
            n_jobs=1,
            eval_metric="logloss",
            random_state=42,
        )),
    }
