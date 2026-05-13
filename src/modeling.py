from __future__ import annotations
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def get_candidate_models(random_seed: int = 42):
    candidates = {
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=random_seed),
        "random_forest": RandomForestClassifier(n_estimators=250, random_state=random_seed, class_weight="balanced"),
    }
    try:
        from xgboost import XGBClassifier
        candidates["xgboost"] = XGBClassifier(n_estimators=250, max_depth=5, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9, eval_metric="logloss", random_state=random_seed)
    except Exception:
        pass
    return candidates


def build_pipeline(model_name: str, model, cat_cols: list[str], num_cols: list[str]) -> Pipeline:
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if model_name == "logistic_regression":
        num_steps.append(("scaler", StandardScaler()))
    numeric = Pipeline(num_steps)
    categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OneHotEncoder(handle_unknown="ignore"))])
    preprocessor = ColumnTransformer([("num", numeric, num_cols), ("cat", categorical, cat_cols)])
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def save_model(model: Pipeline, path: str) -> None:
    joblib.dump(model, path)


def load_model(path: str) -> Pipeline:
    return joblib.load(path)
