# Amendments to protocol v2.0 (eICU-CRD evaluation of RECAL 0.4)

| # | Date | Before/after results | Change |
|---|---|---|---|
| — | 2026-11-25 | — | Protocol v2.0 registered (`PREREGISTRATION_v2.md`) |
| B1 | 2026-11-25 | **Before** (no source model applied to eICU data; no RECAL run on eICU) | Data and software freeze, below |

## B1 — Data and software freeze

**Status:** in effect from tag `v0.4.0`.

### B1.1 Harmonisation (eICU-CRD 2.0)

`validation/harmonisation/spec.yaml` (`eicu` block) and `extract.py` (`cohort_eicu`,
`events_eicu`), same cohort rules, windows, aggregations and bounds as A1, and the 44
predictors frozen in A1.

- Vital signs: `vitalPeriodic` (heart rate, respiration, SpO2 `sao2`, invasive systolic and
  diastolic pressure, temperature) and `vitalAperiodic` (non-invasive systolic and diastolic
  pressure). MAP derived as in A1. Temperature also from `nurseCharting`
  ("Temperature (C)" / "Temperature (F)"), because `vitalPeriodic.temperature` is missing in
  89 % of stays; with nurse charting the missing rate is 3 %.
- Laboratory: `lab.labname` creatinine, BUN, sodium, potassium, glucose, Hgb,
  WBC x 1000, platelets x 1000, total bilirubin, bicarbonate.
- Weight: `patient.admissionweight`. Age `> 89` coded 90.
- First ICU stay: first health-system stay (discharge year, then id), first unit visit.
- Outcome: `unitdischargestatus = 'Expired'` (death in the ICU).

### B1.2 Cohort flow

ICU stays 200,859 → first ICU stay per patient 139,367 → age ≥ 18 138,852 → ICU stay ≥ 24 h
96,473 → known discharge status 96,468 (ICU deaths 5,260; 5.5 %).

### B1.3 Predictors

All 44 A1 predictors are available. Missing rates are ≤ 9.3 % except total bilirubin
(42.8 %). The predictor list is not re-selected.

### B1.4 Target hospitals

Only one hospital has ≥ 200 ICU deaths, so the pre-specified fallback (≥ 100 deaths) applies.
This gives **11 hospitals**:

| Hospital | Region | Deaths |
|---|---|---|
| 420 | Northeast | 230 |
| 458 | South | 197 |
| 252 | Midwest | 163 |
| 443 | South | 163 |
| 264 | Midwest | 153 |
| 188 | South | 140 |
| 199 | Northeast | 139 |
| 167 | West | 128 |
| 338 | Midwest | 126 |
| 122 | South | 124 |
| 300 | Midwest | 115 |

There are four S2 source models (left-out regions: Midwest, Northeast, South, West). With a
50 % Target-Pool, E = 100 is feasible only where the Pool has ≥ 100 events. Other cells are
reported as not feasible.

### B1.5 Software

- RECAL **v0.4.0** (tag `v0.4.0`).
- Experiment: `validation/run_validation_v2.py`. Its integration and timing were checked
  only on randomly generated data of the same shape.

---

## Amendment B2 — evaluation of the released version, RECAL 0.4.4 (2026-12-15)

Registered before any run of RECAL 0.4.4 on eICU-CRD or on the development databases. The
eICU-CRD data have already been analysed once with RECAL 0.4.0 (B1); the runs below are
therefore a **post hoc confirmation** of the released version, not a new blind test. Their
results will be reported in full next to the 0.4.0 results, whatever they show.

### B2.1 Why

The peer review of the manuscript pointed out that the independent evaluation used 0.4.0,
whereas the released software is later: 0.4.1 removed a row filter (patients with ≥ 50 %
missing predictors were excluded from selection and estimation), 0.4.2 enabled the designed
transformations for models without feature importances, and the reviewers asked for
intervals that reflect the variability of the procedure.

### B2.2 Software

- RECAL **v0.4.4**, code at commit `2dccb7b` (B2.6). The release tag `v0.4.4` is created
  after the analyses; any later commit before the tag may change documentation only, and
  `git diff 2dccb7b v0.4.4 -- recal recal_cli recal_core validation` will show it.
- Changes with respect to v0.4.0 that can affect results:
  1. all target patients are used for selection and estimation (0.4.1);
  2. permutation-sensitivity feature importance for models without SHAP or booster
     importances (0.4.2; affects the MLP only);
  3. the nested estimate repeats the outer 5-fold split **5 times** (point estimate = mean
     over repeats) and its 95 % interval is a percentile bootstrap (1000 resamples) that
     draws a repeat at random and then patients within its folds and outcome classes
     (0.4.4);
  4. the candidates refitted on the whole cohort for the regret analysis use all patients
     (as RECAL does since 0.4.1).
- Unchanged: the 12 candidates, the selection criterion (5-fold CV log-loss), the
  one-standard-error rule and its simplicity order (documented in
  `recal_cli/adapt_select.py`), and every other default.

### B2.3 Primary analysis (unchanged design)

Everything in protocol v2.0 and B1 is kept: cohort, predictors, the 11 hospitals, the
Target-Pool/Holdout splits, the seeds (cohort draws are identical to the 0.4.0 run), the
source models S1 and S2 (XGBoost), E ∈ {25, 50, 100}, 10 replicates, the comparators, the
claims C1–C3 with their margins and decision rules, and `validation/analyse_v2.py`.

### B2.4 Secondary analyses (pre-specified here)

1. **MLP source models.** The same design with S1 and S2 trained as
   `make_model("mlp")` of protocol v1.0 (median imputation, standardisation, MLP 64–32,
   early stopping), seeds `SeedSequence(20261125, spawn_key=(8, …))`. Same endpoints.
2. **Permuted-label control.** S1 (XGBoost), E = 50, 10 replicates × 11 hospitals; the
   labels of the labelled cohort are permuted (seed key 9) before RECAL and the comparators
   are fitted; the Holdout is untouched. Expectation if nothing leaks: the nested AUROC
   estimate is centred at 0.5 (median in [0.45, 0.55]) and its 95 % interval contains 0.5
   in at least 90 % of runs.
3. **Development databases.** `validation/run_validation_dev04.py` with 0.4.4 (design of
   protocol v1.0, E ∈ {25, 50, 100}, 10 replicates), as in the earlier 0.4.0 and 0.4.1 runs.
4. **Selection analyses** on the stored runs (`validation/analyse_selection.py`): choice
   frequencies; recalibration-only ablation; an order by number of fitted parameters; no
   one-standard-error rule (argmin); stability of the outer-fold choices. These do not
   change RECAL's default rule.

### B2.5 Commands

```
python validation/run_validation_v2.py   --derived DERIVED --out results_v3_xgb  --model xgb --n-jobs N
python validation/run_validation_v2.py   --derived DERIVED --out results_v3_mlp  --model mlp --n-jobs N
python validation/run_validation_v2.py   --derived DERIVED --out results_v3_perm --model xgb \
       --permute-labels --only S1_mimic__E050 --n-jobs N
python validation/run_validation_dev04.py --setup results --out results_dev044 --n-jobs N
python validation/analyse_v2.py        --results <each results folder>
python validation/analyse_selection.py --results <each results folder>
```

### B2.6 Software freeze

Code frozen at commit `2dccb7b` (2026-12-15), before the first run: CI passed on Python
3.10–3.13 from `requirements-lock.txt`, with the backend and end-to-end jobs. Runs install
`requirements-lock.txt` and that commit; each run file records `recal_version`.
