# RECAL tutorial — from installation to an adapted model, on open data

This tutorial runs the whole workflow on the synthetic data shipped with the repository,
which anyone can use without a data-use agreement. It takes about 30–60 minutes, most of it
waiting for the run.

## Who this is for

You need to be able to:

- open a terminal, create a Python environment and install packages with `pip`;
- edit a YAML file (paths and a few options);
- read a table of AUROC, Brier score and calibration metrics.

You do not need to write code. To interpret the results for a clinical decision you need
the usual knowledge of how prediction models are validated (discrimination, calibration,
uncertainty), or someone on the team who has it. RECAL reports how the adapted model is
expected to perform; it does not tell you whether to use it.

## 1. Install

```bash
git clone https://github.com/ramsestein/RECAL.git
cd RECAL
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-lock.txt # exact, tested versions (Python 3.10–3.13)
pip install --no-deps -e .
pytest -q                            # optional: about 1 minute; all tests should pass
```

## 2. Look at the inputs

RECAL needs four things. In the example they are already in `synthetic_data/`:

| Input | File | What it is |
|---|---|---|
| Frozen model | `synthetic_data/models/xgb_model.json` | An XGBoost model trained at the "source" centre |
| Source sample | `synthetic_data/synthetic_features.csv` | 1,000 patients of the source population (the model's training data) |
| Labelled target cohort | `synthetic_data/synthetic_transfer.csv` | 150 patients of the "target" centre, 88 with the outcome |
| Feature schema | `synthetic_data/models/feature_schema.json` | The 50 feature names, in the model's order |

The target centre differs from the source: several features are shifted (covariate shift)
and the outcome depends on them slightly differently (a mild concept shift).

## 3. Configure

Open `configs/synthetic.yaml`. The parts you would change for your own data are the
paths under `model`, `source` and `target`, the name of the outcome column
(`outcome_col`) and the output paths. Leave the rest at its defaults.

## 4. Run

```bash
recal --config configs/synthetic.yaml
```

RECAL profiles the drift, compares the 12 candidate adaptations by cross-validation,
fits the chosen one on the whole cohort and estimates its performance by repeated nested
cross-validation. The terminal ends with lines like:

```
Chosen: designed + none  (lowest CV log-loss designed+intercept …; 1-SE rule → designed+none)
Expected in target (nested CV): AUROC 0.93 [0.89, 0.96]  Brier 0.11  slope 0.98  CITL −0.15  ECE 0.05
```

(Your numbers may differ slightly with other library versions.)

## 5. Read the report

Open `outputs/synthetic/recal_report.html` in a browser and read section 0:

1. **Candidate table.** Each row is one adaptation. The chosen one is in bold; "(lowest)"
   marks the candidate with the lowest cross-validated log-loss. RECAL picks the simplest
   candidate within one standard error of the lowest.
2. **Expected performance.** The adapted model against the frozen model on the same
   cohort. Here the frozen model is badly calibrated (calibration intercept about −2.7,
   ECE about 0.33) and discriminates less well (AUROC about 0.84); the adapted model is
   expected to reach AUROC about 0.93 with good calibration. The intervals are approximate
   (they tend to be too narrow), so treat them as a lower bound on the uncertainty.
3. **Stability.** How often the outer folds chose the same adaptation as the final one.
   Low stability means the choice depends on which patients are in the cohort.
4. **Intended use and limitations**, then the drift sections, which show which features
   differ between the centres.

## 6. Use the adapted model

```python
import joblib
import pandas as pd

adapter = joblib.load("outputs/synthetic/recal.joblib")
new = pd.read_csv("synthetic_data/synthetic_transfer.csv").drop(columns="target").head(5)
print(adapter.choice, adapter.predict_proba(new))
```

The adapter predicts one patient or many, always the same way; nothing is refitted. Use it
only for patients from the same target population.

## 7. Your own data

Replace the four inputs and the paths in a copy of the configuration. Checks before
running:

- the target cohort must have the outcome column, coded 0/1, and the features named as in
  the schema (missing values are allowed);
- the source sample must come from the population the model was trained on;
- with fewer than about 25 events the estimate has not been evaluated and its intervals
  will be wide.

## 8. Going further

- `python reproduce_paper.py` regenerates Table 2 and Fig. 3 of the paper, including the
  MLP example.
- `validation/` contains the preregistered evaluation on the public PhysioNet databases
  (MIMIC-IV, NWICU, INSPIRE, eICU-CRD), which credentialed users can rerun.
- [USAGE.md](USAGE.md) lists every configuration option; [ARCHITECTURE.md](ARCHITECTURE.md)
  explains the design.
