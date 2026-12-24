# Testing Guide

This document explains how the RECAL test suite is organised, what data it uses,
how to run it, and how to interpret the results.

---

## 1. Philosophy

RECAL ships **two categories of tests**:

| Category | Data source | Purpose | Speed |
|---|---|---|---|
| **Fast / CI** | Synthetic data generated in the tests or bundled in the repository | Verify the pipeline executes correctly on any machine | ~1 min |
| **Slow / Benchmark** | Real clinical CSVs (not in repo) | Verify exact benchmark numbers (AUROC, slope, etc.) | ~5-10 min |

The fast suite runs in GitHub Actions. The slow suite is run locally when the
real SNUH/Clínic datasets are available.

---

## 2. Test Data

### 2.1 Synthetic data (bundled)

Located in `recal_core/tests/data/`:

| File | Description |
|---|---|
| `synthetic_source.csv` | 800 rows, 114 features, prevalence ~0.48 |
| `synthetic_target.csv` | 150 rows, 114 features, prevalence ~0.19 |
| `synthetic_schema.json` | Ordered list of 114 feature names |
| `synthetic_model.json` | XGBoost model trained on `synthetic_source.csv` |

The target is deliberately injected with covariate shift (mean/variance changes)
and missing values so that `filter_target(0.5)` leaves **105 rows** with **29
events** — matching the real Clínic benchmark dimensions.

### 2.2 Real data (not in repository)

When the following files exist, tests automatically switch to **real data** and
use **exact assertions**:

```
datasets/SNUH_AKI(SNUH_AKI).csv
datasets/Clínic_AKI.csv
inputs/feature_schema.json
model/aki_external.json
```

---

## 3. Running the Tests

The package must be installed first (`pip install -r requirements-lock.txt && pip install
--no-deps -e .`, or `pip install -e ".[dev]"`); the tests import it.

### 3.1 Default suite

```bash
pytest                                   # tests/ (testpaths in pyproject.toml)
pytest -m "not slow" tests recal_core/tests   # what CI runs
```

### 3.2 Real-data regression tests

```bash
pytest recal_core/tests -m slow          # needs the SNUH/Clínic data (not distributed); skipped otherwise
```

### 3.3 Backends and end-to-end

`tests/test_backends.py` runs RECAL's selection, designed transformations included, with an
XGBoost JSON model, a scikit-learn pipeline, a BYOM loader and, when installed, PyTorch and
Keras models (CI job "backends"). CI job "smoke" runs the synthetic example through the CLI.

```bash
python reproduce_paper.py                # Table 2 and Fig. 3 (synthetic data)
```

The evaluation on public PhysioNet databases is not part of the test suite; see
`validation/`.

---

## 4. Current Results (v0.4.4)

- `pytest -m "not slow" tests recal_core/tests` with `requirements-lock.txt` on Python 3.13:
  **159 passed, 22 skipped** (PyTorch/Keras backends when not installed; the real-data
  regression tests), including
  - `test_nested_estimate.py` — the one-standard-error rule (simplest within one SE; never a
    failed candidate; the frozen simplicity order), calibrator edge cases (one class,
    extreme and tied scores, intercept matches prevalence), outer-fold isolation (outer
    test patients never reach selection or fitting), the repeated estimate and its
    intervals, and the too-few-events case;
  - `test_adapt_select.py` — calibrators survive pickling; selection recalibrates a
    miscalibrated model;
  - `test_backends.py` — every backend through selection with designed transformations;
  - `test_inductive_predict.py` — batch-independent predictions;
  - `test_verdict.py` — legacy verdict and metric helpers;
  - aligner, joint-drift, feature-selection and legacy-number tests.

---

## 5. Linting (Ruff)

All Python code is linted with **Ruff**.

```bash
ruff check .
```

Current status: `All checks passed!`

To auto-fix import sorting and trivial issues:

```bash
ruff check . --fix
```

Configuration lives in `pyproject.toml`:

```toml
[tool.ruff.lint]
select = ["E", "F", "I", "W"]
ignore = ["E501"]

[tool.ruff.lint.isort]
known-first-party = ["recal", "recal_core", "recal_cli"]
```

---

## 6. Test Architecture

```
recal_core/tests/
├── test_auto_adapter.py          # Unit tests for AutoAdapter profiler
├── test_profiler.py · test_designer_rules.py · test_dataset_shift_invariance.py
├── test_e2e_synthetic.py         # Full pipeline with random data
├── test_validation_snuh_clinic.py # SNUH→Clínic regression (skipped without the real data)
└── data/
    ├── synthetic_source.csv
    ├── synthetic_target.csv
    ├── synthetic_schema.json
    └── synthetic_model.json

tests/
├── test_adapt_select.py          # 0.4 selection, nested estimate, SelectedAdapter
├── test_nested_estimate.py       # 1-SE rule, simplicity order, calibrator edge cases,
│                                 # outer-fold isolation, repeated estimate and its CIs
├── test_backends.py              # XGBoost, sklearn, BYOM, PyTorch, Keras through selection
├── test_inductive_predict.py     # batch-independent prediction
├── test_verdict.py               # legacy verdict and metric helpers
├── test_coral.py · test_joint_drift.py · test_select.py · test_new_modules.py
└── test_reproduces_legacy.py     # Exact-number regression (synthetic fallback)
```

### Key design patterns

1. **Real-data regression tests skip** — `test_validation_snuh_clinic.py` needs the
   SNUH/Clínic data, which are not distributed; without them it is skipped, not failed.
2. **`test_reproduces_legacy.py`** uses the real data when present and the shipped
   synthetic fixtures otherwise.
3. **`@pytest.mark.slow`** — Only applied to tests that assert *improvement*
   (AUROC, slope, ECE). Pure functionality tests run fast.
4. **`XGBoostWrapper` requires `model_path`** — No hidden dummy training inside
   the wrapper. Tests train a real XGBoost, save it to disk, and load it.

---

## 7. Adding New Tests

1. If the test needs data, use the synthetic fixture or generate arrays inline.
2. If the test asserts exact benchmark numbers, mark it `@pytest.mark.slow` and
   branch on `is_synthetic` for permissive ranges.
3. Run `ruff check .` before committing.
4. Verify both fast and (if you have real data) slow suites pass.
