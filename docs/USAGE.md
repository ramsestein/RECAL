# RECAL — Usage walkthrough

End-to-end guide for choosing and evaluating the adaptation of a frozen model with RECAL
(default workflow, RECAL ≥ 0.4). Assumes RECAL is installed (`pip install -e ".[dev]"`).

To try it first on the shipped synthetic data:

```bash
recal --config configs/synthetic.yaml        # XGBoost example
recal --config configs/synthetic_mlp.yaml    # MLP example (run reproduce_paper.py once first,
                                             # or build synthetic_data/models/nn_pipeline.joblib)
python reproduce_paper.py                    # both, plus Table 2 and Fig. 3 of the paper
```

---

## Step 1 — Inputs

```
inputs/
  models/your_model.json     # the frozen model (see MODEL_FORMAT.md)
  source/source.csv          # sample of the source population (drift profile, alignment)
  target/target.csv          # labelled target cohort
  feature_schema.json        # ordered list of numeric feature names
configs/my_run.yaml
```

Feature schema — a JSON list (`["feature_a", "feature_b"]`) or a text file with one name
per line.

**How many target events?** The procedure was evaluated with cohorts of 25 to 100 events
(see `validation/`). With fewer events the intervals are wide and their coverage has not
been evaluated; with fewer than k events per class the nested estimate is not available
and the report says so.

---

## Step 2 — Configuration

Start from `configs/synthetic.yaml`. Main parameters:

```yaml
model:
  path: inputs/models/your_model.json   # backend auto-detected from the extension
  # pipeline: inputs/models/your_model_pipeline.json   # fixed preprocessing (optional)
  # custom_loader: path/to/loader.py                    # BYOM only

source:
  path: inputs/source/source.csv
  outcome_col: label
  schema: inputs/feature_schema.json

target:
  path: inputs/target/target.csv
  outcome_col: label
  unit_corrections: {}        # optional simple unit transforms (div10, mul2, abs, float)

recal_core:
  selection: cv               # default: 12 candidates, CV log-loss, 1-SE rule, nested estimate
                              # "designer" = legacy workflow with deploy-or-retrain verdict
  pca_k: 5                    # starting k for PCA-CORAL in the designed transformations
  max_n_sweep: 30
  apply_qt: true
  apply_woe: "auto"
  max_missing_rate: 0.5       # patients above this missing share are counted and reported
                              # (all patients are used for selection and estimation)
  nested_repeats: 5           # repetitions of the outer split of the nested estimate
  n_boot: 1000                # bootstrap resamples of the approximate 95% intervals

overfitting_check:
  n_splits: 5                 # k of the selection CV (and of the outer split of the nested estimate)
  random_state: 42            # seed of folds and bootstrap

regularization:
  shrinkage: "auto"           # covariance shrinkage for CORAL / PCA-CORAL (Ledoit-Wolf)
  woe_smoothing: 0.5

evaluation:                   # optional diagnostics; do not affect selection or estimate
  oracle_eval: false
  feature_attribution: false
  counterfactual_alternatives: 0
  brier_decompose: true

output:
  report: outputs/reports/my_run.html
  recal_model: outputs/recal_models/my_run.joblib
  metrics_json: outputs/reports/my_run.metrics.json
  source_name: "Source"
  target_name: "Target"
  timestamp: true             # append _YYYYMMDD_HHMMSS so runs never overwrite each other
```

Every parameter is validated against `recal_cli/config_schema.py`.

---

## Step 3 — Run

```bash
recal --config configs/my_run.yaml
# equivalently
python -m recal_cli.run --config configs/my_run.yaml

# override a parameter without editing the YAML
recal --config configs/my_run.yaml --override recal_core.pca_k=8

# skip the optional diagnostics
recal --config configs/my_run.yaml --skip-expensive
```

Running time depends on the number of features, the cohort size and `nested_repeats`,
because the selection is repeated inside every outer fold of every repetition (5 × 5 = 25
times by default, plus once on the whole cohort). `reproduce_paper.py` records the runtime of
the synthetic examples in `outputs/paper/runtime.json`. For a quick look,
`--override recal_core.nested_repeats=1` is about five times faster.

---

## Step 4 — Reading the report

Open the HTML report in a browser. Read section 0 first.

**Selected adaptation and expected performance.**

- *Candidate table* — cross-validated log-loss, its standard error and the simplicity rank
  of each of the 12 candidates; the best candidate and the chosen one are marked, and a
  candidate that failed in a fold is flagged as not available. The chosen candidate is the
  simplest within one standard error of the best, so it is often the untouched model or an
  intercept-only recalibration when the cohort is small.
- *Expected performance in the target population* — AUROC, Brier score, log-loss,
  calibration slope, calibration intercept and ECE, estimated by repeated nested
  cross-validation with approximate 95% intervals, next to the frozen model on the same
  folds. These values are out-of-fold: no patient contributed to choosing or fitting the
  adapter that predicted it. They describe the selection-and-fitting procedure; the line
  under the table says how often the outer folds chose the same adaptation as the final
  adapter (stability).
- *Cohort* — number of patients and events, and how many patients have high
  missingness.
- *Intended use and limitations.*

How to use these numbers: they describe how the adapted model is expected to perform in
the population the cohort represents. Whether that is good enough for a given clinical
use is a decision for the clinical team. Two cautions from the evaluation on public
databases with version 0.4.0: the intervals tended to be narrower than nominal (coverage
62–92% depending on metric and cohort size), and logistic recalibration alone was a strong
competitor. Version 0.4.4 widens the intervals with repetitions of the outer split; their
coverage is re-evaluated in `validation/` (Amendment B2).

**Drift sections.** Per-feature drift type, joint drift (VIF on the source, condition
number, effective rank) and the Designer's decisions explain *where* the populations
differ. They are an audit, not a verdict: drift in a feature does not by itself mean the
model fails.

---

## Step 5 — Inference with the adapter

```python
import joblib
import pandas as pd

adapter = joblib.load("outputs/recal_models/my_run.joblib")
X_new = pd.read_csv("inputs/target/new_batch.csv")   # same features; no labels needed
p = adapter.predict_proba(X_new)                       # columns matched by adapter.schema
print(adapter.choice, p[:5])
```

- The adapter is valid only for patients from the **same target population**. A new
  population requires a new run.
- Nothing is refitted at inference; a single patient can be predicted.

---

## Step 6 — Provenance and re-runs

Each run writes `outputs/audit/<run_id>.yaml` with SHA-256 hashes of all inputs, the full
resolved configuration and dependency versions. To re-run a result: check that the input
hashes match, use the same configuration (including `random_state`) and install the
environment from `requirements-lock.txt`.

---

*See [ARCHITECTURE.md](ARCHITECTURE.md) for the design.*
