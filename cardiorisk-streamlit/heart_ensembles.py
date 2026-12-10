"""
heart_ensembles.py - helper code for the G5 project
"Ensemble Learning for Heart Disease Prediction"
(reference article: Mahajan et al., 2024, Health and Technology 14:597-613)

The notebook imports this file. It contains:
  1. load_dataset()   -> reads one of the 4 heart datasets (raw or cleaned)
  2. make_pipeline()  -> preprocessing + model in one sklearn Pipeline
  3. DaggingClassifier and LogitBoostClassifier (not available in scikit-learn)
  4. get_models()     -> the 15 ensemble variants of the article + a baseline
  5. best_count() and rpi() -> the two comparison tools of the article

The two custom classes must live in a .py file (not in the notebook) so that
the saved model can be loaded again by the Streamlit app.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, ExtraTreesClassifier,
                              GradientBoostingClassifier, RandomForestClassifier,
                              StackingClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier

DATA_DIR = Path(__file__).resolve().parent / "data" / "raw"

# --------------------------------------------------------------------------
# 1. DATA
# --------------------------------------------------------------------------
# file name, target column, numeric columns, categorical columns
CLEVELAND_COLS = (["age", "trestbps", "chol", "thalach", "oldpeak"],
                  ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"])
DATASETS = {
    "D1": ("D1_heart_comprehensive.csv", "target",
           ["age", "resting_bp", "cholesterol", "max_heart_rate", "oldpeak"],
           ["sex", "chest_pain_type", "fasting_blood_sugar", "resting_ecg",
            "exercise_angina", "st_slope"]),
    "D2": ("D2_heart_attack_possibility.csv", "target", *CLEVELAND_COLS),
    "D3": ("D3_heart_disease_johnsmith88.csv", "target", *CLEVELAND_COLS),
    "D4": ("D4_heart_failure.csv", "DEATH_EVENT",
           ["age", "creatinine_phosphokinase", "ejection_fraction", "platelets",
            "serum_creatinine", "serum_sodium", "time"],
           ["anaemia", "diabetes", "high_blood_pressure", "sex", "smoking"]),
}


def load_raw(key):
    """Read a CSV file exactly as downloaded from Kaggle (D1 columns get simple names)."""
    df = pd.read_csv(DATA_DIR / DATASETS[key][0], encoding="utf-8-sig")
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    return df.rename(columns={"resting_bp_s": "resting_bp", "death_event": "DEATH_EVENT"})


def load_dataset(key, clean=True):
    """Return X, y, numeric columns, categorical columns.

    clean=False : the data as published (what the article used).
    clean=True  : our corrected version (problems found in the data audit):
        - exact duplicate rows removed                      (D1, D2, D3)
        - impossible values (cholesterol = 0, ...) -> NaN   (D1, D2, D3)
        - D2/D3 labels flipped so that 1 = heart disease    (Kaggle labels are inverted)
        - D4 'time' removed (follow-up duration = target leakage)
    """
    _, target, num, cat = DATASETS[key]
    num, cat = list(num), list(cat)
    df = load_raw(key)

    if clean:
        df = df.drop_duplicates().reset_index(drop=True)
        if key == "D1":
            df[["resting_bp", "cholesterol"]] = df[["resting_bp", "cholesterol"]].replace(0, np.nan)
            df["st_slope"] = df["st_slope"].replace(0, np.nan)     # valid codes: 1-3
        if key in ("D2", "D3"):
            df["ca"] = df["ca"].replace(4, np.nan)                 # valid: 0-3 vessels
            df["thal"] = df["thal"].replace(0, np.nan)             # valid: 1-3
            df[target] = 1 - df[target]                            # 1 = disease
        if key == "D4":
            num.remove("time")

    return df[num + cat], df[target].astype(int), num, cat


# --------------------------------------------------------------------------
# 2. PREPROCESSING (inside a Pipeline -> learned on the training folds only)
# --------------------------------------------------------------------------
def make_pipeline(model, num_cols, cat_cols):
    numeric = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    prep = ColumnTransformer([("num", numeric, num_cols), ("cat", categorical, cat_cols)],
                             sparse_threshold=0)
    return Pipeline([("prep", prep), ("model", clone(model))])


# --------------------------------------------------------------------------
# 3. TWO ENSEMBLES THAT SCIKIT-LEARN DOES NOT PROVIDE
# --------------------------------------------------------------------------
class DaggingClassifier(ClassifierMixin, BaseEstimator):
    """Dagging (Ting & Witten, 1997): split the training set into n DISJOINT
    stratified parts (no bootstrap), train one tree per part, average them."""

    def __init__(self, n_estimators=10, max_depth=None, random_state=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        self.classes_ = np.unique(y)
        parts = StratifiedKFold(self.n_estimators, shuffle=True, random_state=self.random_state)
        tree = DecisionTreeClassifier(max_depth=self.max_depth, random_state=self.random_state)
        self.estimators_ = [clone(tree).fit(X[idx], y[idx]) for _, idx in parts.split(X, y)]
        return self

    def predict_proba(self, X):
        return np.mean([t.predict_proba(np.asarray(X)) for t in self.estimators_], axis=0)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class LogitBoostClassifier(ClassifierMixin, BaseEstimator):
    """Binary LogitBoost (Friedman, Hastie & Tibshirani, 2000).
    Each round fits a regression tree to the working response z = (y - p) / w
    with weights w = p(1 - p), then updates the score F."""

    def __init__(self, n_estimators=100, learning_rate=0.5, max_depth=2, random_state=None):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.random_state = random_state

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        self.classes_ = np.unique(y)
        y01 = (y == self.classes_[1]).astype(float)
        F, p = np.zeros(len(y)), np.full(len(y), 0.5)
        self.estimators_ = []
        for _ in range(self.n_estimators):
            w = np.clip(p * (1 - p), 1e-6, None)
            z = np.clip((y01 - p) / w, -4, 4)          # clipped for numerical stability
            tree = DecisionTreeRegressor(max_depth=self.max_depth, random_state=self.random_state)
            tree.fit(X, z, sample_weight=w)
            F += 0.5 * self.learning_rate * tree.predict(X)
            p = 1 / (1 + np.exp(-2 * F))
            self.estimators_.append(tree)
        return self

    def predict_proba(self, X):
        F = sum(0.5 * self.learning_rate * t.predict(np.asarray(X, dtype=float))
                for t in self.estimators_)
        p1 = 1 / (1 + np.exp(-2 * F))
        return np.column_stack([1 - p1, p1])

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


# --------------------------------------------------------------------------
# 4. THE MODELS: 15 variants of the article (Table 1) + 1 baseline
#    each entry: name -> (family, model, small hyper-parameter grid)
# --------------------------------------------------------------------------
def get_models(rs=42):
    tree = DecisionTreeClassifier(random_state=rs)
    lr = LogisticRegression(max_iter=2000)
    xgb = XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.1, random_state=rs, n_jobs=1)

    def stack(base_models, meta=lr):
        return StackingClassifier(base_models, final_estimator=meta,
                                  stack_method="predict_proba", cv=5)

    return {
        # baseline (NOT in the article): tells us if ensembles really help
        "Logistic Regression": ("Baseline", lr, {"C": [0.01, 0.1, 1, 10]}),

        # ---- Bagging family ----
        "Classical Bagging": ("Bagging", BaggingClassifier(tree, n_estimators=100, random_state=rs),
                              {"max_samples": [0.6, 1.0], "estimator__max_depth": [None, 5]}),
        "Decision Tree": ("Bagging", tree,
                          {"max_depth": [3, 5, None], "min_samples_leaf": [1, 5]}),
        "Dagging": ("Bagging", DaggingClassifier(random_state=rs),
                    {"n_estimators": [5, 10], "max_depth": [3, None]}),
        "Random Forest": ("Bagging", RandomForestClassifier(n_estimators=300, random_state=rs),
                          {"max_depth": [None, 6], "max_features": ["sqrt", 0.5]}),
        "Extra Trees": ("Bagging", ExtraTreesClassifier(n_estimators=300, random_state=rs),
                        {"max_depth": [None, 6], "max_features": ["sqrt", 0.5]}),
        "Random Subspace": ("Bagging",   # all rows, random subset of FEATURES per tree
                            BaggingClassifier(tree, n_estimators=100, bootstrap=False, random_state=rs),
                            {"max_features": [0.5, 0.7], "estimator__max_depth": [None, 5]}),

        # ---- Boosting family ----
        "Classical Boosting": ("Boosting", GradientBoostingClassifier(random_state=rs),
                               {"learning_rate": [0.05, 0.1], "max_depth": [2, 3]}),
        "AdaBoost": ("Boosting", AdaBoostClassifier(random_state=rs),
                     {"n_estimators": [100, 200], "learning_rate": [0.1, 0.5, 1.0]}),
        "CatBoost": ("Boosting", CatBoostClassifier(iterations=300, verbose=0, random_seed=rs,
                                                    thread_count=1, allow_writing_files=False),
                     {"depth": [4, 6], "learning_rate": [0.03, 0.1]}),
        "XGBoost": ("Boosting", XGBClassifier(n_estimators=200, random_state=rs, n_jobs=1),
                    {"max_depth": [3, 5], "learning_rate": [0.05, 0.1]}),
        "LightGBM": ("Boosting", LGBMClassifier(n_estimators=200, min_child_samples=10,
                                                random_state=rs, n_jobs=1, verbose=-1),
                     {"num_leaves": [7, 31], "learning_rate": [0.05, 0.1]}),
        "LogitBoost": ("Boosting", LogitBoostClassifier(random_state=rs),
                       {"n_estimators": [50, 150], "learning_rate": [0.1, 0.5]}),

        # ---- Stacking family (meta-learner = logistic regression on predict_proba) ----
        # classical: different SINGLE models as base learners
        "Classical Stacking": ("Stacking", stack([
            ("lr", lr), ("knn", KNeighborsClassifier(15)), ("svm", SVC(probability=True, random_state=rs)),
            ("tree", DecisionTreeClassifier(max_depth=5, random_state=rs)), ("nb", GaussianNB())]),
            {"final_estimator__C": [0.1, 1, 10]}),
        # two-level: ENSEMBLES as base learners
        "Two-Level Stacking": ("Stacking", stack([
            ("rf", RandomForestClassifier(n_estimators=200, random_state=rs)),
            ("et", ExtraTreesClassifier(n_estimators=200, random_state=rs)), ("xgb", xgb),
            ("ada", AdaBoostClassifier(n_estimators=100, random_state=rs))]),
            {"final_estimator__C": [0.1, 1, 10]}),
        # multi-level: level 0 -> level 1 (a second stack) -> final logistic regression
        "Multi-Level Stacking": ("Stacking", stack(
            [("rf", RandomForestClassifier(n_estimators=200, random_state=rs)), ("xgb", xgb),
             ("svm", SVC(probability=True, random_state=rs)), ("knn", KNeighborsClassifier(15)),
             ("lr", lr)],
            meta=stack([("lr", lr), ("et", ExtraTreesClassifier(100, max_depth=4, random_state=rs)),
                        ("nb", GaussianNB())])),
            {"final_estimator__final_estimator__C": [0.1, 1, 10]}),
    }


# --------------------------------------------------------------------------
# 5. COMPARISON TOOLS OF THE ARTICLE (section 2.2)
#    table: one row per dataset, one column per model
# --------------------------------------------------------------------------
def best_count(table, decimals=3):
    """Number of datasets on which a model reaches the best score (ties count for all)."""
    t = table.round(decimals)
    return t.eq(t.max(axis=1), axis=0).sum()


def rpi(table):
    """Relative Performance Index = mean over datasets of (score - worst score on that dataset)."""
    return table.sub(table.min(axis=1), axis=0).mean()
