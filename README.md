# Exoplanet Detection from Kepler Data 🪐

A supervised machine learning project to classify Kepler Objects of Interest (KOIs) as potential exoplanets or false positives, using tabular features derived from stellar transit signals.

## Objective

Predict whether a detected signal corresponds to a **potential exoplanet** (CANDIDATE or CONFIRMED) or a **FALSE POSITIVE**, using physical measurements from the Kepler mission's transit detection pipeline.

> **Note on interpretation**: this model does not "confirm" exoplanets in the scientific sense. Confirmation requires independent verification (e.g. radial velocity measurements) that isn't part of this dataset. The model identifies signals whose transit profile is statistically similar to previously confirmed/candidate objects — in other words, it predicts *"does this look like a potential exoplanet?"*, not *"is this definitely an exoplanet?"*

## Dataset

- **Source**: [Kepler Exoplanet Search Results](https://www.kaggle.com/datasets/nasa/kepler-exoplanet-search-results) (Kaggle / NASA Exoplanet Archive), cumulative KOI table.
- Each row represents one Kepler Object of Interest, with physical measurements derived from its transit signal (already extracted by NASA's pipeline — this project works on the **tabular / pre-processed** version of the data, not raw light curves).

## Methodology

### 1. Target definition

The raw label column `koi_disposition` has 3 classes: `CONFIRMED`, `CANDIDATE`, `FALSE POSITIVE`.

After analysis, we chose **binary classification**:
- `0` → `FALSE POSITIVE`
- `1` → `CANDIDATE` + `CONFIRMED` (grouped)

**Why grouping CANDIDATE and CONFIRMED?** The features available in this dataset only describe the transit signal itself. The distinction between CANDIDATE and CONFIRMED is made through *independent verification methods* (e.g. radial velocity) that are **not present as features here**. A model trained only on transit-derived features cannot legitimately learn to separate these two classes — doing so would imply the model can "confirm" a planet from data that structurally cannot support that claim. Grouping them avoids this false pretense while still capturing what the data *can* support: "does this look like a real transit signal, or not?"

### 2. Feature selection & avoiding data leakage

Several columns were deliberately excluded from the feature set (X) because they constitute **data leakage** — they are outputs of automated pipelines that already encode (or nearly encode) the target label:

| Column | Reason for exclusion |
|---|---|
| `koi_score` | A confidence score computed by NASA's own vetting algorithm (Robovetter) — using it as a feature would mean training our model to imitate another model, not to learn from the physical signal. |
| `koi_pdisposition` | The pipeline's own preliminary disposition — near-duplicate of the target. |
| `koi_fpflag_nt`, `koi_fpflag_ss`, `koi_fpflag_co`, `koi_fpflag_ec` | Diagnostic flags that are near-tautological with `FALSE POSITIVE` (verified empirically via crosstab — near-100% correlation with the label). |
| `rowid`, `kepid`, `kepoi_name` | Identifiers, no predictive value. |
| `kepler_name` | Only populated for confirmed planets — would leak the label directly. |

### Features used (X)

**Transit characteristics** (measured directly from the signal):
`koi_period`, `koi_duration`, `koi_depth`, `koi_model_snr`

**Derived planet characteristics**:
`koi_prad`, `koi_teq`, `koi_insol`

**Host star characteristics**:
`koi_steff`, `koi_slogg`, `koi_srad`

> **Side investigation**: `koi_prad` (planet radius) is mathematically derivable from `koi_depth` and `koi_srad` (transit depth ≈ (planet radius / star radius)²). Removing it caused a measurable drop in Random Forest performance (85% → 82% accuracy) despite being "redundant" — showing that a pre-combined feature can be easier for a model to exploit than reconstructing the same relationship from its raw components across multiple splits. **Decision: kept in the final feature set.**

### 3. Pipeline

To avoid data leakage between train and test sets, every data-dependent step (imputation, scaling) is **fitted on the training set only**, then applied to both sets:

```
Load data → Select target & features → Train/test split
→ Impute missing values (mean, fit on train only)
→ Scale features (StandardScaler, fit on train only)
→ Train model → Predict → Evaluate (classification_report)
```

Missing values were low across all kept features (~3–4%), handled via mean imputation rather than row deletion (to avoid class imbalance side effects from dropping rows).

### 4. Models compared

| Model | Accuracy | Notes |
|---|---|---|
| K-Nearest Neighbors (K=3) | 77% | Baseline. Sensitive to feature scaling (distance-based) and to the curse of dimensionality with 10 features. |
| Random Forest (100 trees) | **85%** | Best result. Insensitive to feature scaling (splits are per-feature threshold comparisons, not multi-feature distances). |
| Random Forest (without `koi_prad`) | 82% | Used to empirically test feature redundancy — confirmed `koi_prad` adds practical value despite being derivable. |
| XGBoost | *(to complete)* | Sequential boosting, each tree corrects the previous ones' errors. |

*(Baseline check: predicting the majority class alone would yield ~50-55% accuracy given the class balance — all models above meaningfully outperform this baseline.)*

### 5. Feature importance (Random Forest)

```
koi_prad         0.199
koi_duration      0.122
koi_period        0.118
koi_depth         0.104
koi_model_snr     0.102
koi_insol         0.101
koi_teq           0.085
koi_steff         0.058
koi_srad          0.057
koi_slogg         0.053
```

Consistent with the physics: direct transit-signal measurements dominate, while general stellar properties (temperature, gravity) contribute less — as expected, since the transit shape itself carries the discriminating signal.

## Key learnings

- Difference between classification (discrete labels, with `predict_proba` for confidence) and regression (continuous, measured targets) — and why a pipeline-generated score (`koi_score`) cannot be used as a regression target without circularity.
- Data leakage: identifying columns that implicitly encode the label, and fitting all preprocessing (imputation, scaling) on training data only.
- Why distance-based models (KNN) require feature scaling while tree-based models (Random Forest) don't.
- Feature engineering: a mathematically redundant feature can still improve model performance by presenting information in a more directly exploitable form.
- Accuracy alone can hide class-specific weaknesses — `classification_report` (precision/recall/F1 per class) gives a fuller picture.

## Limitations

- Labels reflect a snapshot of an evolving classification process — some CANDIDATE objects may since have been reclassified.
- The model reflects statistical patterns in transit-derived features, not scientific confirmation.
- No raw signal (light curve) was used in this phase — see Future Work.

## Future work (Phase 2)

Move from pre-extracted tabular features to **raw light curves** (via the `lightkurve` library), where the sequential/temporal structure of the data makes a **1D CNN** architecturally appropriate — unlike on tabular data, where convolution has no meaningful "neighboring" structure between columns. This phase would involve:
- Per-star normalization and detrending (handling instrumental drift and stellar noise)
- Building a Conv1D-based classifier directly on the flux time series
- Handling a more severe class imbalance than in the tabular version

## Tech stack

`Python`, `pandas`, `numpy`, `scikit-learn`, `xgboost`, `matplotlib`/`seaborn` (EDA)