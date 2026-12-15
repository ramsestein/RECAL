"""Every model backend runs through RECAL's selection, including the designed input
transformations (which need feature importances: SHAP, booster gain or, for models without
either, permutation sensitivity — fixed in 0.4.2). Keras and PyTorch tests run only when
those frameworks are installed (CI job "backends")."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SYN = ROOT / "synthetic_data"
pytestmark = pytest.mark.skipif(not (SYN / "synthetic_features.csv").exists(), reason="synthetic data missing")


@pytest.fixture(scope="module")
def pair_and_schema():
    from recal.data.pairing import CohortPair
    from recal_cli.data_loader import GenericCohortLoader
    schema = json.loads((SYN / "models" / "feature_schema.json").read_text())
    pair = CohortPair(GenericCohortLoader(SYN / "synthetic_features.csv", schema, "target"),
                      GenericCohortLoader(SYN / "synthetic_transfer.csv", schema, "target"))
    return pair, schema


def _check(model_path, pair, schema, custom_loader=None):
    from recal_cli.adapt_select import select_adaptation
    from recal_cli.model_loader import load_model
    model = load_model(model_path, schema=schema, custom_loader=custom_loader)
    p = np.asarray(model.predict_proba(pair.X_t), float)
    assert p.shape == (len(pair.y_t),) and np.all((p >= 0) & (p <= 1))
    sel = select_adaptation(pair, model, schema, drift_fn=None, n_splits=3, seed=0, max_n_sweep=3)
    designed = [r for r in sel["table"] if r["transform"] == "designed"]
    assert designed and all(r["failed_folds"] == 0 for r in designed), sel["table"]
    return sel


def _xy(pair):
    X = np.nan_to_num(pair.X_s)
    return X, pair.y_s


def test_xgboost_json(pair_and_schema):
    pair, schema = pair_and_schema
    _check(SYN / "models" / "xgb_model.json", pair, schema)


def test_sklearn_joblib(tmp_path, pair_and_schema):
    import joblib
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    pair, schema = pair_and_schema
    X, y = _xy(pair)
    m = make_pipeline(StandardScaler(), MLPClassifier((16,), max_iter=300, random_state=0)).fit(X, y)
    joblib.dump(m, tmp_path / "m.joblib")
    _check(tmp_path / "m.joblib", pair, schema)


def test_byom_loader(tmp_path, pair_and_schema):
    import joblib
    from sklearn.linear_model import LogisticRegression
    pair, schema = pair_and_schema
    X, y = _xy(pair)
    joblib.dump(LogisticRegression(max_iter=2000).fit(X, y), tmp_path / "w.bin")
    loader = tmp_path / "loader.py"
    loader.write_text("import joblib, numpy as np\n"
                      "class M:\n"
                      "    def __init__(self, m): self.m = m\n"
                      "    def predict_proba(self, X): return self.m.predict_proba(np.nan_to_num(X))[:, 1]\n"
                      "def load_model(path): return M(joblib.load(path))\n")
    _check(tmp_path / "w.bin", pair, schema, custom_loader=loader)


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="torch not installed")
def test_pytorch_module(tmp_path, pair_and_schema):
    import torch
    pair, schema = pair_and_schema
    X, y = _xy(pair)
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 16), torch.nn.ReLU(), torch.nn.Linear(16, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    Xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    for _ in range(200):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(net(Xt).ravel(), yt)
        loss.backward()
        opt.step()
    torch.save(net, tmp_path / "m.pt")
    _check(tmp_path / "m.pt", pair, schema)


@pytest.mark.skipif(importlib.util.find_spec("keras") is None and importlib.util.find_spec("tensorflow") is None,
                    reason="keras not installed")
def test_keras_model(tmp_path, pair_and_schema):
    import keras
    pair, schema = pair_and_schema
    X, y = _xy(pair)
    keras.utils.set_random_seed(0)
    m = keras.Sequential([keras.Input((X.shape[1],)), keras.layers.Dense(16, activation="relu"),
                          keras.layers.Dense(1, activation="sigmoid")])
    m.compile(optimizer="adam", loss="binary_crossentropy")
    m.fit(X, y, epochs=20, verbose=0)
    m.save(tmp_path / "m.keras")
    _check(tmp_path / "m.keras", pair, schema)
