# RECAL — Recalibration & Alignment Wrapper

[![CI](https://github.com/ramsestein/RECAL/actions/workflows/ci.yml/badge.svg)](https://github.com/ramsestein/RECAL/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10–3.13-blue.svg)](pyproject.toml)

**Audited selection of recalibration and alignment for frozen binary clinical models.**

RECAL wraps a frozen binary model (XGBoost / scikit-learn / Keras / PyTorch / BYOM) without
retraining it and answers two questions about a labelled target cohort:

1. **Which adaptation fits this population best?** RECAL compares 12 candidates — 3 input
   transformations × 4 recalibrations — by cross-validated log-loss and picks the simplest one
   within one standard error of the best.
2. **How will the adapted model perform here?** RECAL estimates AUROC, Brier score, log-loss,
   calibration slope and intercept and ECE of the *whole procedure* (selection included) by
   nested cross-validation (outer split repeated 5 times), with approximate 95% bootstrap
   intervals, next to the frozen model. The estimate describes the selection-and-fitting
   procedure; the report also shows how often the outer folds chose the final adaptation.

RECAL does **not** decide whether to deploy the model or retrain it; that decision is the
clinical team's, informed by the estimate. It reuses established algorithms (CORAL, PCA-CORAL,
quantile transform, WOE, Platt, isotonic); its contribution is the selection-and-estimation
workflow and its audit trail.

---

## Candidates

| Input transformation | Recalibration |
|---|---|
| `identity` — inputs untouched | `none` |
| `designed` — per-feature masking / quantile transform + PCA-CORAL or CORAL, decided by the Designer | `intercept` (calibration-in-the-large) |
| `designed_drift` — as above, informed by a per-feature drift decomposition (can add WOE) | `logistic` (Platt) |
| | `isotonic` |

Every candidate, including the Designer's decisions, is fitted inside the cross-validation
folds. Aligners are fitted once and applied to new patients without refitting.

## Metadata Code Table
| Code | Description | metadata |
|------|-------------|----------|
|C1 |Current code version | v0.4.4
|C2 |Permanent link to code/repository used for this code version | https://github.com/ramsestein/RECAL
|C3 |Permanent link to Reproducible Capsule (archived version) | Zenodo archive of v0.4.4 (its DOI is assigned on archiving and added to the repository afterwards; v0.4.3: https://doi.org/10.5281/zenodo.24645447)
|C4 |Legal Code License | MIT License
|C5 |Code versioning system used | git
|C6 |Software code languages, tools, and services used | Python (3.10–3.13); NumPy, SciPy, pandas, scikit-learn, XGBoost, SHAP, POT, PyYAML, Typer, matplotlib, PyArrow; optional TensorFlow/Keras and PyTorch; optional validation group: SKADA, statsmodels, DuckDB, indexed_gzip; GitHub Actions (CI)
|C7 |Compilation requirements, operating environments & dependencies | Python ≥ 3.10; cross-platform; minimum versions in pyproject.toml, exact versions in requirements-lock.txt; install via pip
|C8 |If available, link to developer documentation/manual | https://github.com/ramsestein/RECAL/tree/main/docs
|C9 |Support email for questions | rmarrero@clinic.cat

---

## Quick start

A step-by-step tutorial on the shipped open (synthetic) data is in [docs/TUTORIAL.md](docs/TUTORIAL.md).

```bash
pip install git+https://github.com/ramsestein/RECAL.git      # or, from a clone: pip install -e ".[dev]"
# exact, tested versions: pip install -r requirements-lock.txt && pip install --no-deps -e .

# Inputs: frozen model, source cohort (drift profile + alignment), labelled target cohort,
# feature schema (ordered list of feature names)
cp configs/synthetic.yaml configs/my_run.yaml                # edit paths
recal --config configs/my_run.yaml                           # or: python -m recal_cli.run --config ...
recal --config configs/my_run.yaml --override recal_core.pca_k=8
```

Inference on new patients from the same target domain:

```python
import joblib
adapter = joblib.load("outputs/recal_models/<run>.joblib")
p = adapter.predict_proba(X_new)
```

### Reproduce the paper

```bash
python reproduce_paper.py      # Table 2 and Fig. 3 (XGBoost and MLP synthetic examples); runtime → outputs/paper/runtime.json
```

The evaluation on public PhysioNet databases (MIMIC-IV, NWICU, INSPIRE, eICU-CRD) — preregistered
protocol, amendments, harmonisation, training code and seeds — is in [`validation/`](validation/).
Data, derived data and trained models are not redistributed; credentialed users regenerate them.

---

## What you get

| Output | Description |
|--------|-------------|
| `outputs/recal_models/<run>.joblib` | The chosen adapter — `.predict_proba(X)` for inference |
| `outputs/reports/<run>.html` | Self-contained report: candidate table and choice, expected performance in the target population with 95% CIs, intended use and limitations, per-feature and joint drift, Designer decision log |
| `outputs/audit/<run>.yaml` | SHA-256 hashes of every input, full configuration and dependency versions (provenance) |
| `metrics.json` (path set in the config) | All numbers in the report, machine-readable |

All target patients are used whatever their missingness; the report states the cohort size, the
number of events and how many patients have ≥ 50% missing predictors. The estimate has only been
evaluated with cohorts of 25–100 events; with fewer events, intervals are wide and unvalidated.
The 95% intervals are approximate: they resample patients and repetitions of the outer split
but do not refit the procedure on each resample (see docs/OPEN_QUESTIONS.md, OQ-8).

### Legacy verdict

The deploy-or-retrain verdict of versions ≤ 0.3 (optimism gap, oracle-based recovery ratio,
fixed thresholds) is available only with `recal_core.selection: designer`. It is not part of the
default workflow: a preregistered evaluation showed it was unreliable with small target cohorts
(see `validation/` and docs/CHANGELOG.md). docs/OVERFITTING.md and docs/DRIFT_REPORT.md describe
that legacy mode.

---

## Repository layout

```
recal_cli/            Public CLI package
  ├── model_loader.py         Loads XGB / sklearn / keras / torch / BYOM
  ├── data_loader.py          CSV/parquet → CohortPair
  ├── config_schema.py        YAML validation (all parameters documented)
  ├── pipeline_preprocessor.py  Applies *_pipeline.json before schema alignment
  ├── adapt_select.py         Candidates, CV selection (1-SE), nested estimate
  ├── drift_compute.py        Per-feature drift decomposition 
  ├── joint_drift.py          VIF / condition number / effective rank analysis
  └── run.py                  End-to-end orchestrator

recal_core/           Internals (profiler, designer, pipeline, reporter)
recal/                Public library: alignment, calibration, drift, data loaders,
                      feature selection, model wrappers, CLI entry point

configs/              YAML configurations (synthetic.yaml, synthetic_mlp.yaml)
validation/           Preregistered evaluation on PhysioNet databases
inputs/               Your models, datasets and feature schema
outputs/              Reports + serialised wrappers + drift cache
docs/                 Extended documentation
tests/                Regression tests
```

---

## Supported model formats

| Extension | Backend | Notes |
|---|---|---|
| `.json` `.ubj` `.bin` | XGBoost | Native NaN handling. Recommended. |
| `.joblib` `.pkl` | sklearn / `.predict_proba()` | |
| `.h5` `.keras` | Keras / TensorFlow | NaNs imputed to 0. |
| `.pt` `.pth` | PyTorch (`torch.save(model)`) | Full model required, not state_dict. |
| **BYOM** | Anything | Your `.py` with `def load_model(path):` |

See [docs/MODEL_FORMAT.md](docs/MODEL_FORMAT.md) for full details and examples.

---

## Supported model formats

| Extension | Backend | Notes |
|---|---|---|
| `.json` `.ubj` `.bin` | XGBoost | Native NaN handling. Recommended. |
| `.joblib` `.pkl` | sklearn / `.predict_proba()` | |
| `.h5` `.keras` | Keras / TensorFlow | NaNs imputed to 0. |
| `.pt` `.pth` | PyTorch (`torch.save(model)`) | Full model required, not state_dict. |
| **BYOM** | Anything | Your `.py` with `def load_model(path):` |

See [docs/MODEL_FORMAT.md](docs/MODEL_FORMAT.md) for full details and examples.

---

## Limitations

- Binary outcomes only (label ∈ {0, 1}); numeric features only — encode categoricals upstream.
- Needs a sample of the source population and a labelled target cohort.
- No adapter fixes structural drift (changed feature–outcome relationships); the estimate shows
  what remains.
- The estimate refers to the population represented by the target cohort; RECAL does not monitor
  drift after deployment.
- In the independent eICU-CRD evaluation the selected adaptation improved log-loss over the
  frozen model only slightly and did not beat Platt recalibration alone; the coverage of the 95%
  intervals was below nominal.

---

## Documentation

| Document | Contents |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Mental model, 3 Mermaid diagrams, anatomy of outputs, decision boundaries |
| [docs/USAGE.md](docs/USAGE.md) | End-to-end walkthrough: setup → config → run → interpret → infer → reproduce |
| [docs/MODEL_FORMAT.md](docs/MODEL_FORMAT.md) | All supported backends, saving instructions, BYOM skeleton |
| [docs/OVERFITTING.md](docs/OVERFITTING.md) | Legacy verdict mode (`selection: designer`): optimism gap |
| [docs/DRIFT_REPORT.md](docs/DRIFT_REPORT.md) | Drift metrics in the report; verdict thresholds apply to the legacy mode only |
| [docs/TESTING.md](docs/TESTING.md) | Test suite overview, running instructions, synthetic vs real data |
| [docs/CHANGELOG.md](docs/CHANGELOG.md) | Version history and notable changes |
| [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md) | Guidelines for contributors |
| [docs/OPEN_QUESTIONS.md](docs/OPEN_QUESTIONS.md) | Known issues and research questions for future versions |

---

## Citation

If you use RECAL, please cite the software and the preprint:

```bibtex
@software{marrero_garcia_recal_2026,
  author  = {Marrero García, Ramses},
  title   = {RECAL — Recalibration \& Alignment Wrapper},
  year    = {2026},
  version = {0.4.4},
  url     = {https://github.com/ramsestein/RECAL},
  license = {MIT}
}
```

Marrero García, R. (2026). RECAL: Audited recalibration and alignment of frozen clinical predictive
models [Preprint]. SSRN. https://doi.org/10.2139/ssrn.7382597

See [CITATION.cff](CITATION.cff) for the full citation metadata.
