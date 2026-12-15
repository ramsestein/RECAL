"""Train the XGBoost and neural-network source models of the synthetic example.

Run as a script to (re)create both:
- synthetic_data/models/xgb_model.json      XGBoost classifier (portable JSON, shipped)
- synthetic_data/models/nn_pipeline.joblib  StandardScaler + MLPClassifier pipeline
- synthetic_data/models/feature_schema.json feature order used by RECAL

The MLP is not shipped as a pickle, because pickles are tied to the scikit-learn version:
reproduce_paper.py retrains it with `train_mlp()`, from the same split and seed.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path(__file__).parent
MODELS_DIR = DATA_DIR / "models"


def _split():
    df = pd.read_csv(DATA_DIR / "synthetic_features.csv")
    cols = [c for c in df.columns if c != "target"]
    X = df[cols].values.astype(np.float32)
    y = df["target"].values.astype(int)
    return cols, train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def _report(name, y, p):
    pred = (p >= 0.5).astype(int)
    print(f"{name:8s} — AUROC {roc_auc_score(y, p):.4f}, acc {accuracy_score(y, pred):.4f}, "
          f"F1 {f1_score(y, pred):.4f}")


def train_xgb(save_to: Path | None = None):
    import xgboost as xgb
    _, (X_tr, X_te, y_tr, y_te) = _split()
    m = xgb.XGBClassifier(objective="binary:logistic", n_estimators=50, max_depth=3, learning_rate=0.1,
                          subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1,
                          eval_metric="logloss").fit(X_tr, y_tr)
    _report("XGBoost", y_te, m.predict_proba(X_te)[:, 1])
    if save_to is not None:
        m.save_model(str(save_to))
    return m


def train_mlp(save_to: Path | None = None, verbose: bool = True) -> Pipeline:
    _, (X_tr, X_te, y_tr, y_te) = _split()
    pipe = Pipeline([("scaler", StandardScaler()), ("mlp", MLPClassifier(
        hidden_layer_sizes=(128, 64, 32), activation="relu", solver="adam", alpha=1e-4,
        max_iter=1000, early_stopping=True, validation_fraction=0.1, n_iter_no_change=20,
        random_state=42))]).fit(X_tr, y_tr)
    if verbose:
        _report("MLP", y_te, pipe.predict_proba(X_te)[:, 1])
    if save_to is not None:
        joblib.dump(pipe, save_to)
    return pipe


if __name__ == "__main__":
    MODELS_DIR.mkdir(exist_ok=True)
    cols, _ = _split()
    train_xgb(MODELS_DIR / "xgb_model.json")
    train_mlp(MODELS_DIR / "nn_pipeline.joblib")
    (MODELS_DIR / "feature_schema.json").write_text(json.dumps(cols))
    print(f"Saved models and schema in {MODELS_DIR}")
