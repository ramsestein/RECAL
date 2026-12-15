"""RECAL 0.4.4: 1-SE rule, calibrator edge cases, outer-fold isolation and the repeated
nested estimate with its bootstrap intervals."""

import numpy as np
import pytest

from recal_cli import adapt_select as A  # noqa: N812


class _Pair:
    def __init__(self, X, y):
        self.X_t, self.y_t = X, y


class _ToyModel:
    """Frozen model on column 1; column 0 is a patient id that the model ignores."""

    def __init__(self, shift=0.0):
        self.shift = shift

    def predict_proba(self, X):
        z = X[:, 1] * 1.5 + self.shift
        return 1 / (1 + np.exp(-z))


def _data(n=400, seed=0, shift=1.0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = rng.binomial(1, 1 / (1 + np.exp(-(1.5 * x - 1.0))))
    X = np.column_stack([np.arange(n, dtype=float), x])
    return _Pair(X, y), _ToyModel(shift)


@pytest.fixture
def identity_only(monkeypatch):
    monkeypatch.setattr(A, "TRANSFORMS", ["identity"])
    monkeypatch.setattr(A, "_make_pair_with_target_subset", lambda p, idx: _Pair(p.X_t[idx], p.y_t[idx]))


# ── one-standard-error rule ──────────────────────────────────────────────────

def _row(t, c, ll, se):
    return {"transform": t, "calibration": c, "cv_logloss": ll, "se": se}


def test_one_se_picks_simplest_within_one_se():
    table = [_row("identity", "none", 0.300, 0.02), _row("identity", "intercept", 0.290, 0.02),
             _row("identity", "logistic", 0.285, 0.02)]
    best, chosen = A.one_se_choice(table)
    assert best["calibration"] == "logistic"
    assert chosen["calibration"] == "none"          # 0.300 <= 0.285 + 0.02


def test_one_se_falls_back_to_best_when_nothing_simpler_is_close():
    table = [_row("identity", "none", 0.40, 0.01), _row("identity", "intercept", 0.35, 0.01),
             _row("identity", "logistic", 0.30, 0.01)]
    best, chosen = A.one_se_choice(table)
    assert chosen is best and chosen["calibration"] == "logistic"


def test_one_se_never_chooses_a_failed_candidate():
    table = [_row("identity", "none", np.nan, np.nan), _row("identity", "intercept", 0.31, 0.02),
             _row("identity", "logistic", 0.30, 0.02)]
    _, chosen = A.one_se_choice(table)
    assert chosen["calibration"] == "intercept"
    assert A.one_se_choice([_row("identity", "none", np.nan, np.nan)]) == (None, None)


def test_simplicity_order_is_the_frozen_one():
    assert A.SIMPLICITY[:4] == [("identity", "none"), ("designed", "none"),
                                ("designed_drift", "none"), ("identity", "intercept")]
    assert A.SIMPLICITY[-1] == ("designed_drift", "isotonic")
    assert len(A.SIMPLICITY) == 12


# ── calibrator edge cases ────────────────────────────────────────────────────

@pytest.mark.parametrize("kind", A.CALIBRATORS)
def test_calibrator_single_class_falls_back_to_identity(kind):
    s = np.linspace(0.1, 0.9, 50)
    c = A.fit_calibrator(kind, np.zeros(50, int), s)
    np.testing.assert_allclose(c(s), np.clip(s, A.EPS, 1 - A.EPS))


@pytest.mark.parametrize("kind", A.CALIBRATORS)
def test_calibrator_handles_extreme_and_tied_scores(kind):
    rng = np.random.default_rng(3)
    s = np.r_[np.zeros(20), np.ones(20), np.full(60, 0.5)]
    y = rng.binomial(1, 0.4, size=100)
    p = A.fit_calibrator(kind, y, s)(s)
    assert np.all(np.isfinite(p)) and p.min() >= 0 and p.max() <= 1


def test_intercept_calibrator_matches_prevalence():
    rng = np.random.default_rng(4)
    s = rng.uniform(0.05, 0.4, 2000)
    y = rng.binomial(1, np.clip(s * 1.8, 0, 1))
    p = A.fit_calibrator("intercept", y, s)(s)
    assert abs(p.mean() - y.mean()) < 1e-6


# ── nested estimate ──────────────────────────────────────────────────────────

def test_outer_test_patients_never_reach_selection_or_fit(identity_only, monkeypatch):
    pair, model = _data()
    seen = []
    real_select, real_fit = A.select_adaptation, A.fit_selected

    def spy_select(p, *a, **k):
        seen.append(("select", set(p.X_t[:, 0].astype(int))))
        return real_select(p, *a, **k)

    def spy_fit(choice, p, *a, **k):
        seen.append(("fit", set(p.X_t[:, 0].astype(int))))
        return real_fit(choice, p, *a, **k)

    monkeypatch.setattr(A, "select_adaptation", spy_select)
    monkeypatch.setattr(A, "fit_selected", spy_fit)
    res = A._nested_once(pair, model, ["id", "x"], None, 5, 7, 5, 30)
    oof, fids, _ = res
    assert np.isfinite(oof).all()
    for k in range(5):
        test_ids = set(np.where(fids == k)[0])
        train_sets = [ids for _, ids in seen[2 * k: 2 * k + 2]]
        assert all(not (test_ids & ids) for ids in train_sets)
        assert all(len(ids) + len(test_ids) == len(pair.y_t) for ids in train_sets)


def test_repeated_estimate_and_intervals(identity_only):
    pair, model = _data(seed=1)
    res = A.adapt(pair, model, ["id", "x"], n_splits=5, seed=0, n_repeats=3, n_boot=200)
    est = res["estimate"]
    assert est["available"] and est["n_repeats"] == 3 and len(est["per_repeat"]) == 3
    assert len(est["outer_choices"]) == 15
    assert 0.0 <= est["stability"] <= 1.0
    for m in ("auroc", "brier", "logloss", "slope", "citl", "ece10"):
        lo, hi = est["ci95"][m]
        assert lo <= est["estimate"][m] <= hi
    # the point estimate is the mean of the repeats
    assert abs(est["estimate"]["auroc"] - np.mean([r["auroc"] for r in est["per_repeat"]])) < 1e-12
    # the shifted frozen model is miscalibrated; the adapter recalibrates it
    assert res["selection"]["chosen"][1] != "none"
    assert abs(est["estimate"]["citl"]) < abs(est["raw_on_cohort"]["citl"])


def test_too_few_events_reports_unavailable(identity_only):
    X = np.column_stack([np.arange(30.0), np.linspace(-1, 1, 30)])
    y = np.zeros(30, int)
    y[0] = 1
    est = A.nested_estimate(_Pair(X, y), _ToyModel(), ["id", "x"], n_repeats=2)
    assert est == {"available": False, "reason": "too few events for nested CV"}
