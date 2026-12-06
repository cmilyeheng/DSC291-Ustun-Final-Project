"""Datasets and black-box models used in the LIME stability study."""
import os

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

DATA_DIR = os.environ.get("DATA_DIR", os.path.join(os.path.dirname(__file__), "..", "data"))
ADULT_COLS = ["age", "workclass", "fnlwgt", "education", "education-num",
              "marital-status", "occupation", "relationship", "race", "sex",
              "capital-gain", "capital-loss", "hours-per-week", "native-country", "income"]


def _pick(n_total, n, seed=0):
    return np.random.RandomState(seed).choice(n_total, size=n, replace=False)


def load_adult(n_instances):
    df = pd.read_csv(os.path.join(DATA_DIR, "adult.data"), names=ADULT_COLS,
                     skipinitialspace=True)
    df = df.drop(columns=["fnlwgt", "education"])  # education duplicates education-num
    y = (df.pop("income") == ">50K").astype(int).values
    cat_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    for c in cat_cols:  # LIME expects integer-coded categoricals
        df[c] = df[c].astype("category").cat.codes
    X = df.values.astype(float)
    cat_idx = [df.columns.get_loc(c) for c in cat_cols]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)
    model = HistGradientBoostingClassifier(
        categorical_features=cat_idx, max_iter=200, random_state=0).fit(Xtr, ytr)
    return dict(kind="tabular", X_train=Xtr, feature_names=list(df.columns),
                categorical_idx=cat_idx, class_names=["<=50K", ">50K"],
                predict_proba=model.predict_proba, test_acc=model.score(Xte, yte),
                instances=Xte[_pick(len(Xte), n_instances)], n_features=X.shape[1],
                model_name="HistGradientBoosting")


def load_cancer(n_instances):
    d = load_breast_cancer()
    Xtr, Xte, ytr, yte = train_test_split(d.data, d.target, test_size=0.25,
                                          random_state=0, stratify=d.target)
    model = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=1).fit(Xtr, ytr)
    return dict(kind="tabular", X_train=Xtr, feature_names=list(d.feature_names),
                categorical_idx=[], class_names=list(d.target_names),
                predict_proba=model.predict_proba, test_acc=model.score(Xte, yte),
                instances=Xte[_pick(len(Xte), n_instances)], n_features=Xtr.shape[1],
                model_name="RandomForest(300)")


def load_imdb(n_instances):
    with open(os.path.join(DATA_DIR, "imdb_train.txt"), encoding="utf-8") as fh:
        docs = [l.strip().replace("<br />", " ") for l in fh]
    y = np.r_[np.zeros(12500, int), np.ones(12500, int)]  # shap ordering: neg then pos
    Xtr, Xte, ytr, yte = train_test_split(docs, y, test_size=0.2, random_state=0, stratify=y)
    model = make_pipeline(TfidfVectorizer(min_df=5, max_features=20000, ngram_range=(1, 1)),
                          LogisticRegression(C=4.0, max_iter=2000)).fit(Xtr, ytr)
    # explain moderate-length reviews so runs stay tractable
    lens = np.array([len(d.split()) for d in Xte])
    pool = np.where((lens >= 80) & (lens <= 200))[0]
    idx = pool[_pick(len(pool), n_instances)]
    return dict(kind="text", class_names=["negative", "positive"],
                predict_proba=model.predict_proba, test_acc=model.score(Xte, yte),
                instances=[Xte[i] for i in idx], n_features=len(model[0].vocabulary_),
                model_name="TF-IDF + LogisticRegression")


def load_task(name, n_instances=30):
    return {"adult": load_adult, "cancer": load_cancer, "imdb": load_imdb}[name](n_instances)
