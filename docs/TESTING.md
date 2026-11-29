# Testing Guide

This document explains how the RECAL test suite is organised, what data it uses,
how to run it, and how to interpret the results.

---

## 1. Philosophy

RECAL ships **two categories of tests**:

| Category | Data source | Purpose | Speed |
|---|---|---|---|
| **Fast / CI** | Synthetic data generated in the tests or bundled in `recal_core/tests/data/` | Verify the pipeline executes correctly on any machine | < 1 min |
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

### 3.1 Default suite (CI)

```bash
pytest                       # runs tests/ (testpaths in pyproject.toml)
```

### 3.2 Profiler / Designer / end-to-end suite

```bash
pytest recal_core/tests -m "not slow"
pytest recal_core/tests -m slow          # needs the real SNUH/Clínic data (not distributed)
```

### 3.3 Reproducing the paper

```bash
python reproduce_paper.py               # Table 2 and Fig. 3 (synthetic data, under 10 min)
```

The evaluation on public PhysioNet databases is not part of the test suite; see
`validation/` and the Supplementary Material of the paper.

---

## 4. Current Results (v0.4.3)

- `pytest` (tests/): **90 passed**, including
  - `test_adapt_select.py` — calibrators survive pickling unchanged; the selection
    chooses a recalibration when the frozen model is clearly miscalibrated;
  - `test_inductive_predict.py` — predictions do not depend on the batch (regression test
    for the transductive-aligner bug fixed in 0.3.0);
  - `test_verdict.py` — legacy verdict rules, fold-mean AUROC, bootstrap CI and the
    calibration-intercept estimator;
  - `test_coral.py`, `test_joint_drift.py`, `test_select.py`, `test_new_modules.py`,
    `test_reproduces_legacy.py` — aligners, joint drift, feature selection and legacy
    numbers on synthetic data.
- `pytest recal_core/tests -m "not slow"`: **70 passed, 6 deselected**.

The 6 slow tests (`test_validation_snuh_clinic.py`) assert that the legacy designed
pipeline *improves* AUROC, slope and ECE on the real SNUH→Clínic data; with synthetic
fallback data the improvement is not guaranteed, so they are skipped by default.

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
├── test_e2e_synthetic.py         # Full pipeline with random data
├── test_validation_snuh_clinic.py # SNUH→Clínic regression (synthetic fallback)
└── data/
    ├── synthetic_source.csv
    ├── synthetic_target.csv
    ├── synthetic_schema.json
    └── synthetic_model.json

tests/
├── test_adapt_select.py          # 0.4 selection, nested estimate, SelectedAdapter
├── test_inductive_predict.py     # batch-independent prediction
├── test_verdict.py               # legacy verdict and metric helpers
├── test_coral.py · test_joint_drift.py · test_select.py · test_new_modules.py
└── test_reproduces_legacy.py     # Exact-number regression (synthetic fallback)
```

### Key design patterns

1. **Fallback fixtures** — `test_validation_snuh_clinic.py` detects whether real
   CSVs exist; if not, it loads synthetic data and adjusts assertions.
2. **`is_synthetic` flag** — Returned by fixtures so that assertions can branch
   between exact numbers (real) and permissive ranges (synthetic).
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
