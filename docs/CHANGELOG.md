# Changelog — RECAL

All notable changes to the RECAL project.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

---

## [0.4.4] — 2026-12-24

Second-round review release. The selection (12 candidates, CV log-loss, one-standard-error
rule and its simplicity order) is unchanged; the estimate and its intervals change.

### Changed
- **Repeated nested estimate.** The outer 5-fold split of the nested estimate is repeated
  `recal_core.nested_repeats` times (default 5); the point estimate is the mean over
  repetitions. The 95% interval is a percentile bootstrap (`recal_core.n_boot`, default
  1000) that draws a repetition at random and then patients within its folds and outcome
  classes, so it includes the variability of the procedure across training subsets. It does
  not refit the procedure on each resample and is described as approximate in the report.
- **Stability.** The estimate reports the share of outer folds that chose the same
  adaptation as the final adapter (`estimate.stability`), shown in the report.
- **Default (`selection: cv`) runs no longer execute the legacy optimism-gap
  cross-validation** and no longer write `cv` or `verdict` keys; `oracle` is written only
  when the optional diagnostic is switched on.
- **Report**: the candidate table shows each candidate's simplicity rank and flags
  candidates that failed in a fold; the estimate is described as a property of the
  procedure, with its intervals labelled approximate; the intended-use text says so.
- **Synthetic MLP** is retrained from its fixed seed by `reproduce_paper.py`
  (`synthetic_data/train_models.py::train_mlp`) instead of being shipped as a pickle, which
  failed to load with other scikit-learn versions.
- **requirements-lock.txt** regenerated for 0.4.4 as a universal lock for Python 3.10–3.13
  (`uv pip compile … --universal`); CI installs it.
- CITATION.cff: `cff-version: 1.2.0`; `repository-code` points to GitHub and `url` to the
  Zenodo record.

### Fixed
- `CohortPair.mu_s` no longer emits "Mean of empty slice" for all-missing features.
- The real-data regression tests (`recal_core/tests/test_validation_snuh_clinic.py`) are
  skipped, instead of failing, when the SNUH/Clínic data are absent.

### Added
- Tests: one-standard-error rule, calibrator edge cases, outer-fold isolation of the nested
  estimate, the repeated estimate and its intervals (`tests/test_nested_estimate.py`);
  every model backend through selection with designed transformations
  (`tests/test_backends.py`).
- CI: Python 3.10–3.13 from the lock file, core tests (`recal_core/tests`), a PyTorch/Keras
  backend job and an end-to-end CLI smoke test.
- `docs/TUTORIAL.md`: end-to-end tutorial on the shipped open data, with the minimum
  expertise required.
- Validation: Amendment B2 (post hoc confirmation of 0.4.4 on eICU-CRD; MLP source models;
  permuted-label control; development-database rerun), `--model` and `--permute-labels` in
  `validation/run_validation_v2.py`, `validation/analyse_selection.py` (choice
  frequencies, recalibration-only ablation, simplicity-order sensitivity, argmin,
  stability), `validation/REGISTRATION_LOG.md` (commit hashes of every protocol and
  amendment), `validation/RESULTS_v0.4.4.md` (aggregate results of the B2 runs).
- Zenodo DOI of this version: 10.5281/zenodo.25586612. It was added to README and CITATION.cff after archiving
  (commit after tag `v0.4.4`), so the archive does not carry the DOI of a previous version.
- `synthetic_data/generate_report.py` (v0.2.2) moved to `synthetic_data/legacy_v0.2.2/`.

## [0.4.3] — 2026-11-29

Documentation and repository-hygiene release. No change to the selection, the estimate or
any numerical result: the code paths and results of 0.4.2 are unchanged.

### Changed
- **README** rewritten for the default workflow of 0.4 (candidates, selection by
  cross-validated log-loss with the one-standard-error rule, nested estimate, intended
  use and limitations); code-metadata table and citation updated; deploy-or-retrain
  thresholds removed from the default documentation and described as legacy.
- **docs/ARCHITECTURE.md** and **docs/USAGE.md** rewritten for 0.4 (diagrams, outputs,
  configuration, reading the report, inference with `SelectedAdapter`).
- **docs/TESTING.md** updated to the current test suites and results;
  **docs/OPEN_QUESTIONS.md** gains OQ-8 (interval coverage), OQ-9 (conservativeness of the
  one-standard-error rule) and OQ-10 (cohorts with fewer than 25 events), all from the
  preregistered evaluation; **docs/OVERFITTING.md** and **docs/DRIFT_REPORT.md** marked as
  describing the legacy mode.
- Example configurations (`configs/synthetic.yaml`, `configs/synthetic_mlp.yaml`) no longer
  run the optional target oracle, which is not part of the default workflow.
- One archived DOI is used across CITATION.cff and the README.

### Moved
- The outputs of v0.2.2 shipped in `synthetic_data/recal/` and `synthetic_data/run_recal.py`
  moved to `synthetic_data/legacy_v0.2.2/`, with a note that they are superseded; they do
  not correspond to the current code or paper.
- `configs/example_snuh_to_clinic.yaml` is marked as a template that refers to private data
  that are not distributed.

### Added
- `validation/explore_argmin.py`: exploratory (not preregistered) analysis of selection
  without the one-standard-error rule, from the held-out metrics already stored per run.

## [0.4.2] — 2026-11-28

### Fixed
- **Designed transformations with models that expose neither SHAP values nor feature
  importances** (scikit-learn MLP, Keras, PyTorch, BYOM). The profiler raised an error, so
  only the identity transformation could be selected for these backends. It now uses a
  model-agnostic permutation sensitivity (mean absolute change in the predicted probability
  when one feature is permuted, on ≤ 500 source rows, fixed seed).

### Added
- `reproduce_paper.py`: regenerates Table 2 and Fig. 3 of the SoftwareX paper (XGBoost and
  MLP synthetic examples) and records the wall-clock time of each run.
- `configs/synthetic_mlp.yaml`: CLI configuration for the MLP synthetic example.

## [0.4.1] — 2026-11-28

Change made AFTER the results of protocol v2.0 (eICU) and of the development-database run
were seen; documented as such. The confirmatory eICU evaluation used 0.4.0.

### Fixed
- **Selection and estimate now use all target patients.** Up to 0.4.0, target patients
  with ≥ `max_missing_rate` (50 %) missing predictors were removed before the adaptation was
  chosen and its performance estimated, although the adapter is then applied to every
  patient. Where such patients are frequent and harder to predict (e.g. NWICU, where many
  ICU stays have no charted vital signs in the first 24 h), the estimate referred to an
  easier subpopulation (frozen-model AUROC 0.876 on the filtered cohort vs 0.816 in the
  population) and the chosen recalibration was fitted on an unrepresentative sample. The
  report now states the cohort size, events and how many patients have high missingness.
  The legacy path (`selection: designer`) keeps the filter.

## [0.4.0] — 2026-11-25

Scope refined after the extended evaluation of 0.3.0 (validation/PREREGISTRATION.md, results
on MIMIC-IV, NWICU and INSPIRE): RECAL selects the adaptation that best fits the target
cohort and estimates how the adapted model performs there. It no longer issues a
deploy-or-retrain verdict.

### Added
- `recal_cli/adapt_select.py`: candidates = input transformation (identity | designed |
  designed with drift decomposition) × recalibration (none | intercept | logistic |
  isotonic); selection by K-fold held-out log-loss with the one-standard-error rule
  towards simpler candidates; final fit on the whole cohort; nested-CV estimate of AUROC,
  Brier, log-loss, calibration slope/intercept and ECE in the target population with
  bootstrap CIs. `SelectedAdapter` is picklable and predicts new patients without refitting.
- Report section 0: candidate table, chosen adaptation, expected performance, intended use.
- `recal_core.selection` config option (`cv`, default; `designer` reproduces ≤ 0.3).

### Changed
- The deploy-or-retrain verdict (V1/V2) is computed only with `selection: designer`.
- Damped Newton step in the calibration-intercept estimator (no divergence on extreme
  predictions).

## [0.3.0] — 2026-11-24

Changes made in response to the SoftwareX review of SOFTX-D-26-01085 and required by the
pre-registered validation protocol (validation/PREREGISTRATION.md §4.5).

### Added
- `recal_cli/verdict.py`: deploy-or-retrain verdict with rules V2 (interval-aware, primary)
  and V1 (point estimates), INDETERMINATE state (E < 10 or interval crossing a threshold),
  provisional thresholds stated as such, and an intended-use/limitations statement.
- Percentile bootstrap CI of the recovery ratio that keeps the correlation between the raw,
  out-of-fold and oracle AUROCs (replaces the delta-method CI that assumed independence).
- Out-of-fold calibration slope and calibration-in-the-large intercept in the verdict.
- Verdict section (section 0) in the HTML report, with intended use and limitations.
- `configs/synthetic.yaml`: CLI configuration for the shipped synthetic example.
- `requirements-lock.txt` and the `validation` optional dependency group.

### Changed
- **Designer identity candidate**: leaving the inputs untouched is compared with the
  designed transformation by target AUROC on the design cohort (ties → identity).
- **OOF AUROCs are fold means** over one common partition (wrapper, raw model and oracle on
  the same folds); the recovery-ratio bootstrap resamples within folds.
- The gap decomposition and recovery ratio are computed from out-of-fold predictions;
  the in-sample decomposition is still reported as `drift_decomp_in_sample`.
- MMD² permutation test computes the pooled kernel once (identical statistic, ~10× faster
  end-to-end on the synthetic example).
- Version unified to 0.3.0 (package, `recal`, `recal_core`, report footer).

### Fixed
- **Inductive prediction.** `AutoAdapter.predict()` re-fitted the CORAL/PCA-CORAL aligner on
  whatever batch it was asked to predict (transductive), so predictions depended on the
  batch, single-patient inference was not possible, and each CV test fold was aligned
  with its own statistics. The aligner is now fitted once in `fit()` and only applied
  afterwards, the corrigible-feature set is fixed at fit time, and `predict_array()` /
  `AdaptedModelWrapper.predict_proba()` predict new patients without refitting (the
  wrapper previously raised `NotImplementedError`). On the synthetic example the OOF
  AUROC changes from 0.918 to 0.913.
- **Quantile-transform aligner.** `QuantileTransformAligner` fitted only the source
  transformer and applied it forward and then inverse, which is the identity up to
  clipping to the source range. It now fits one transformer per domain in `fit()` and maps
  x_t → F_t(x_t) → F_s⁻¹(·). (Not active in the synthetic example: the Designer selected
  QT for 0 features there.)
- **CV evaluated a different pipeline than the deployed one.** The in-sample fit used the
  per-feature drift decomposition (drift types, SHAP, L_base) but `cross_validate_adapt`
  received none, so the optimism gap compared two different Designer paths. The drift
  decomposition is now recomputed on each fold's training target (`drift_fn`).
- **Drift decomposition silently failed on scikit-learn ≥ 1.9** (`LassoCV(n_alphas=…)` was
  removed), labelling every continuous feature `TRAIN_ERROR_LASSO`. Version-robust now.
  The per-feature source models are memoised (optionally on disk via
  `RECAL_DRIFT_CACHE_DIR`), since they depend only on the source cohort.
- `recal` console entry point now points to `recal_cli.run:main` (was a missing module).
- Placeholder author e-mail in `pyproject.toml`.

## [0.2.0] — 2026-06-10

### Renamed / Rebranded
- Project renamed from **ADAPT** to **RECAL** (Recalibration & Alignment Wrapper)
  to differentiate from classical domain-adaptation methods.
- Packages renamed: `domain_transfer` → `recal`, `adapt` → `recal_core`,
  `adapt_cli` → `recal_cli`.
- Output paths updated: `outputs/adapted_models/` → `outputs/recal_models/`,
  `outputs/reports/adapt_report.html` → `outputs/reports/recal_report.html`.

### Added
- `recal/model/xgboost_wrapper.py` — Schema-aware XGBoost loader (requires real
  `model_path`; no hidden dummy training).
- `recal_core/tests/test_e2e_synthetic.py` — End-to-end test that generates
  synthetic source+target, trains a real XGBoost, and runs the full RECAL pipeline.
- `recal_core/tests/data/` — Bundled synthetic CSVs, schema JSON and trained
  XGBoost model for CI (no real clinical data required).
- `docs/TESTING.md` — Test-suite overview, running instructions, data philosophy.

### Changed
- `recal_core/tests/test_validation_snuh_clinic.py` — Now uses synthetic data as
  fallback when real CSVs are absent; assertions branch on `is_synthetic`.
- `tests/test_reproduces_legacy.py` — Same fallback to synthetic data;
  exact-number assertions only run with real data.
- `docs/CHANGELOG.md` and `docs/OPEN_QUESTIONS.md` — Translated to English.

### Fixed
- `pyproject.toml` — Proper `pip install` metadata (readme, license, authors,
  classifiers, project URLs).
- CI badge in `README.md` now points to the new `RECAL` repository.
- `ruff check .` passes cleanly (no unused imports, no dead code).

---

## [0.1.0] — 2026-06 (initial implementation)

### Added
- **Profiler** (`recal_core/profiler/`): global drift profile (MMD², AUROC CI,
  calibration slope, ECE) + per-feature profiles (L_base, SHAP, concept shift,
  quadrant assignment).
- **Designer** (`recal_core/designer/`): deterministic rule engine that selects
  masking, quantile transform, WOE, PCA-CORAL k, and calibration method from the
  drift profile.
- **AutoAdapter** (`recal_core/pipeline/auto_adapter.py`): orchestrates
  profile → design → fit → predict in one class.
- **Reporter** (`recal_core/reporter/`): self-contained HTML report with
  base64-embedded figures and Markdown tables.
- **CLI** (`recal_cli/run.py`): end-to-end orchestrator with YAML config,
  cross-validation, drift attribution, and counterfactual sweep.
- **Alignment algorithms** (`recal/align/`): PCA-CORAL, Quantile Transform,
  WOE encoder, selective alignment, AdaBN, Optimal Transport.
  *Note: AdaBN and Optimal Transport are present in the codebase but are not
  exposed in the documented Designer workflow or the default CLI pipeline.*
- **Calibration** (`recal/calibration/`): Stratified Platt recalibrator with
  isotonic / Platt LOO selection.
- **Validation tests** (`recal_core/tests/test_validation_snuh_clinic.py`):
  E2E regression against SNUH→Clínic benchmark.

---

## [0.2.2] — 2026-06-11

### Added
- **Alignment strategy sweep** (`recal_core/designer/rules.py`): new function
  `select_alignment_strategy()` that compares PCA-CORAL (with k around the
  heuristic optimum) against CORAL pure via mini-sweep on target, selecting
  whichever achieves the highest AUROC. This replaces the previous
  variance-explained heuristic that never considered CORAL pure.
- **`use_coral_pure` flag** (`recal_core/designer/base.py`): new boolean on
  `AdapterConfig` that signals the pipeline to use `CoralAligner` instead of
  `PCACoralAligner` when selected by the alignment sweep.
- **CoralAligner support** (`recal_core/pipeline/auto_adapter.py`): `fit()` and
  `_get_aligned_scores()` now handle both `PCACoralAligner` and `CoralAligner`
  transparently based on `config.use_coral_pure`.

### Changed
- `recal_core/designer/selector.py` — The PCA-CORAL block now calls
  `select_alignment_strategy()` when `pair` and `model` are available, enabling
  the CORAL pure vs PCA-CORAL comparison. Falls back to variance-explained k
  heuristic when no target data is available.
- `recal_core/profiler/feature_profiler.py` — LASSO logistic regression updated
  to use `l1_ratio=1` instead of the deprecated `penalty='l1'` parameter
  (sklearn 1.8+ API).

### Fixed
- `synthetic_data/run_recala.py` — Removed all manual overrides that forced
  masking, WOE, quantile transform, and calibration to `False`. The pipeline
  now delegates fully to the Designer's internal heuristics. Removed manual
  alignment sweep and handcrafted audit trail.
- `recal_core/designer/rules.py` — Added missing `import warnings` needed by
  the new `select_alignment_strategy()`.

---
