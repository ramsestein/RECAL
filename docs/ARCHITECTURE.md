# RECAL — Architecture

> **Quick orientation:** the mental model, three diagrams and the anatomy of the outputs.
> This document describes the default workflow (`recal_core.selection: cv`, RECAL ≥ 0.4).
> The legacy deploy-or-retrain verdict (`selection: designer`) is described at the end.

---

## Mental model

**The original model is frozen and never retrained.**
Its weights and internal structure remain exactly as delivered. RECAL accesses it only
through its prediction interface and does not need its training data. A sample of the
source population is used to characterise the distribution the model expects (drift
profile) and as the reference for input alignment.

**RECAL chooses an adapter around the model, not inside it.**
An adapter is an *input transformation* (applied before the model) composed with a
*recalibration* (applied to the model output). RECAL considers 12 candidates and chooses
the one that best fits the labelled target cohort:

| Input transformation | Recalibration |
|---|---|
| `identity` — inputs untouched | `none` |
| `designed` — per-feature masking / quantile transform (QT) towards the source marginal, plus PCA-CORAL or CORAL, decided by the Designer | `intercept` — calibration-in-the-large |
| `designed_drift` — as `designed`, informed by a per-feature drift decomposition; can add WOE encoding | `logistic` — Platt scaling |
| | `isotonic` — isotonic regression |

**RECAL estimates how the chosen adapter will perform in the target population.**
The estimate covers the whole procedure, selection included (nested cross-validation),
and is reported with 95% bootstrap intervals next to the frozen model.

**RECAL does not decide whether to use the model.** No adapter can correct structural
drift (a changed feature–outcome relationship); the estimate shows what remains. The
decision to deploy rests with the clinical team.

---

## Diagram 1 — Inference (using the chosen adapter)

```mermaid
flowchart LR
    A[new patient\nraw feature values] --> T

    subgraph ADAPTER["Chosen adapter  (fitted once on the target cohort)"]
        direction LR
        T["Input transformation\nidentity | designed | designed_drift\n(aligner fitted once; never refitted)"]
        M["FROZEN MODEL\nweights unchanged"]
        C["Recalibration\nnone | intercept | logistic | isotonic"]
        T --> M --> C
    end

    C --> P["adapted probability (0..1)"]
    style M fill:#d9d9d9,stroke:#888,stroke-dasharray:4 4
```

Prediction is inductive: a patient's prediction does not depend on the other patients in
the batch, so single-patient inference is possible.

---

## Diagram 2 — Construction (choosing the adapter and estimating its performance)

```mermaid
flowchart TD
    I1[Source sample] --> DP
    I2[Labelled target cohort] --> DP
    I3[Frozen model] --> DP
    I4[YAML config] --> DP

    DP["Drift profiler (audit)\nper feature: drift type\njoint: VIF, condition number, effective rank"] --> CV

    CV["Selection by stratified k-fold CV (k = overfitting_check.n_splits, default 5)\nfor each of the 12 candidates: fit drift profile, Designer, aligner and\ncalibrator on the training folds; score log-loss on the held-out fold"] --> SE

    SE["One-standard-error rule\nsimplest candidate with mean log-loss ≤ best + 1 SE\n(identity before designed; none before intercept, logistic, isotonic)"] --> FIT

    FIT["Final fit of the chosen candidate on the whole target cohort\n→ adapter (.joblib)"] --> NE

    NE["Repeated nested CV estimate\nselection repeated inside 5 outer folds; outer split repeated 5 times\n(recal_core.nested_repeats); mean over repeats of AUROC (fold mean), Brier,\nlog-loss, calibration slope and intercept, ECE (10 bins)\napproximate 95% CIs: 1000 bootstrap resamples over repeats and patients\n(within folds and outcome classes); stability of the outer-fold choices"] --> OUT

    OUT["Outputs\n① adapter .joblib  ② HTML report  ③ audit .yaml  ④ metrics .json"]
```

All target patients are used, whatever their missingness, because the adapter will be
applied to all of them. The report states the cohort size, the number of events and how
many patients have ≥ `max_missing_rate` missing predictors.

---

## Diagram 3 — Relationship with the original model

```mermaid
flowchart TB
    TGT["Target data\n(new patient)"]

    subgraph WRAPPER["RECAL adapter"]
        direction TB
        AL["Input transformation"]
        FM["FROZEN MODEL\nnever retrained\nweights unchanged"]
        CL["Recalibration"]
        AL --> FM --> CL
    end

    TGT --> AL
    CL --> PROB["adapted probability"]
    WRAPPER -.->|"parallel output, built at fit time"| DR["Report\ncandidate table and choice\nexpected performance (nested CV, 95% CIs)\nintended use and limitations\nper-feature and joint drift\nDesigner decision log"]

    style FM fill:#d9d9d9,stroke:#888,stroke-dasharray:4 4,color:#444
    style WRAPPER fill:#f0f4ff,stroke:#5577cc
```

---

## Anatomy of the outputs

### `output.recal_model` (`.joblib`)

A serialised `SelectedAdapter` (`recal_cli/adapt_select.py`). `predict_proba(X)` accepts a
DataFrame (columns matched by name to `adapter.schema`) or an array in schema order, and
returns the adapted probability of the positive class. Nothing is refitted at inference.
Valid only for new patients from the **same target population**.

### `output.report` (`.html`)

Self-contained HTML (no external dependencies). Section 0 contains the candidate table
(cross-validated log-loss and standard error of each candidate), the chosen adaptation
and the reason, the expected performance in the target population with 95% CIs next to
the frozen model, the cohort size and events, and the intended-use and limitations
statement. The following sections contain the source-domain reference, pair diagnostics,
per-feature and joint drift, and the Designer's decisions and rationale.

### `outputs/audit/<run_id>.yaml`

SHA-256 hashes of every input file, the full resolved configuration and the versions of
critical dependencies. This supports provenance tracking; re-running a result also
requires the same environment (`requirements-lock.txt`) and seeds.

### What the estimate means

The estimate describes the selection-and-fitting *procedure* applied to a cohort like the
labelled one: inside the outer folds the selection may choose a different candidate from the
final adapter. The report states how often the outer folds chose the final candidate
(stability). The intervals resample patients and repetitions of the outer split, so they
include the variability of the procedure across training subsets, but they do not refit the
procedure on each bootstrap resample; they are approximate (OPEN_QUESTIONS.md, OQ-8).

### Simplicity order of the one-standard-error rule

Candidates that leave the model's output scale untouched come first, then those that
recalibrate it, from the fewest to the most fitted output parameters: identity+none,
designed+none, designed_drift+none, identity+intercept, designed+intercept,
designed_drift+intercept, identity+logistic, designed+logistic, designed_drift+logistic,
identity+isotonic, designed+isotonic, designed_drift+isotonic. The order was frozen with
v0.4.0 for the preregistered evaluation and is kept; `validation/analyse_selection.py`
reports how results change under an order by number of fitted parameters and without the
rule.

### `output.metrics_json`

Every number in the report in machine-readable form, including the selection table
(`selection`) and the nested estimate (`estimate`: point values, 95% CIs and the frozen
model's metrics on the same folds, `raw_on_cohort`).

### Drift cache

Per-feature drift decomposition results are memoised (directory set by
`RECAL_DRIFT_CACHE_DIR`, or `recal_core.drift_csv`) so that repeated runs on the same
data are faster.

---

## Optional diagnostics and the legacy verdict

The settings under `evaluation:` (target oracle, feature attribution, counterfactual
sweep, Brier decomposition) add diagnostic sections to the report. They do not affect
the selection or the estimate and are off in the shipped example configurations.

With `recal_core.selection: designer`, RECAL reproduces the workflow of versions ≤ 0.3:
a single designed adapter and a deploy-or-retrain verdict based on the optimism gap and
an oracle-based recovery ratio with fixed thresholds (0.02/0.05 and 0.3/0.7). A
preregistered evaluation on MIMIC-IV, NWICU and INSPIRE (`validation/PREREGISTRATION.md`)
showed that this verdict is unreliable with small target cohorts: the oracle, trained on
the same small cohort, underestimates the attainable performance and inflates the
recovery ratio. The legacy mode is kept for comparison only; see
[OVERFITTING.md](OVERFITTING.md) and [DRIFT_REPORT.md](DRIFT_REPORT.md).

---

*For the end-to-end walkthrough see [USAGE.md](USAGE.md).*
