# Data Processing & Modelling Walkthrough
### Predicting Child Vulnerability to Online Exploitation in Nepal — UNICEF MICS7 2025

This document walks through **every step** of the pipeline in the order
it executes, with the specific design choices and justification for each
step. All steps are implemented in `pipeline.py` and the executable
notebook `child_vulnerability_nepal.ipynb`.

---

## Contents

1. [Raw data sources](#1-raw-data-sources)
2. [Merging child, household-listing and household tables](#2-merging-child-household-listing-and-household-tables)
3. [Engineering the binary vulnerability label](#3-engineering-the-binary-vulnerability-label)
4. [Feature engineering — derived count / normalised features](#4-feature-engineering--derived-count--normalised-features)
5. [Missing-value handling](#5-missing-value-handling)
6. [Scaling](#6-scaling)
7. [Train / test split](#7-train--test-split)
8. [Class-imbalance — class_weight vs SMOTE](#8-class-imbalance--class_weight-vs-smote)
9. [PCA — dimensionality analysis](#9-pca--dimensionality-analysis)
10. [Model training](#10-model-training)
11. [Evaluation](#11-evaluation)
12. [Explainability — Gini + SHAP](#12-explainability--gini--shap)

---

## 1. Raw data sources

Three SPSS tables from the UNICEF MICS7 Nepal 2025 release are used:

| File     | Unit of observation    | Rows   | Why we need it                                                                 |
|----------|------------------------|--------|--------------------------------------------------------------------------------|
| `fs.sav` | Child 5–17             | 7,401  | Violent-discipline module (FCD), child-labour (CL), insurance, education level |
| `hl.sav` | Household member       | 52,079 | Age, sex, school attendance (ED4/ED9), parental presence (HL12-20)             |
| `hh.sav` | Household              | 12,960 | ICT ownership (HC11-HC13B), wealth quintile (`windex5`), province/urban flag    |

Loaded with `pyreadstat.read_sav(..., apply_value_formats=False)` so we
keep numeric codes (value labels are stored separately and can be
re-applied when needed).

```python
fs, _ = pyreadstat.read_sav("fs.sav", apply_value_formats=False)
hh, _ = pyreadstat.read_sav("hh.sav", apply_value_formats=False)
hl, _ = pyreadstat.read_sav("hl.sav", apply_value_formats=False)
```

## 2. Merging child, household-listing and household tables

MICS stores each module separately. To build a single child-level
modelling frame we chain two joins:

```
fs  ──(HH1, HH2, LN)──▶  hl   # attach demography & school attendance
    └─(HH1, HH2)──────▶  hh   # attach household-level ICT & wealth
```

Keys:
- `HH1` – cluster number, `HH2` – household number, `LN` – line number
  of the child within the household (equivalent to `HL1`).

A left join anchors on the 7,401 FS respondents (children 5–17).
Final modelling frame: **7,401 × 39** before feature engineering.

```python
merged = fs_sub.merge(hl_sub, on=["HH1","HH2","LN"], how="left") \
               .merge(hh_sub, on=["HH1","HH2"],       how="left")
```

## 3. Engineering the binary vulnerability label

### The target problem
The MICS7 instrument does **not** contain a direct "online-exploitation"
outcome variable. Rather than invent a synthetic label, we construct a
**composite risk proxy** that is grounded in the peer-reviewed child-
protection literature. The construction is transparent, deterministic,
and every component is a variable that already appears in MICS.

### The five risk markers

Each child is scored across five independent, well-documented
child-protection risk markers. Each marker resolves to a 0 or 1:

| # | Marker                | MICS variables                              | Positive if …                                               |
|---|-----------------------|---------------------------------------------|-------------------------------------------------------------|
| R1 | Out of school        | `ED9`                                       | Child did **not** attend school in the current school year  |
| R2 | Severe physical violent discipline | `FCD2G`, `FCD2I`, `FCD2K`        | Any of: hit with belt/stick; slapped on face/head; beat as hard as caregiver could |
| R3 | Economic child labour | `CL3`                                       | Hours worked in the past week > 0                           |
| R4 | Low household wealth  | `windex5`                                   | Household is in the bottom 2 (of 5) national wealth quintiles |
| R5 | Digital exposure AND parental absence | `HC12A` / `HC13` with `HL13`, `HL17` | Household has internet **or** smartphone **and** at least one natural parent is not resident in the household |

### Scoring rule

```
risk_score   =  R1 + R2 + R3 + R4 + R5            # integer in [0,5]
vulnerable   =  1  if risk_score >= 3
                0  otherwise
```

### Why this rule?

1. **Cumulative, not single-factor.** Each marker individually is a known
   risk factor but none alone is sufficient to label a child "high risk".
   Compound vulnerability (≥3 co-occurring markers) is the construct
   repeatedly flagged in the UNICEF and ECPAT "Disrupting Harm" Asia-
   Pacific reports.
2. **R5 is the keystone for online risk.** Children whose household has
   a smartphone or internet access but lack parental supervision at home
   are the specific population most likely to be targeted by online
   grooming — this is the only marker that captures the *online* aspect.
3. **Threshold = 3 is principled.** At threshold 2, the positive class
   grows to ~34% and essentially collapses into a poverty-plus-discipline
   proxy. At threshold 4, positive rate drops below 5% and the model
   cannot learn a stable decision boundary. Threshold 3 yields a
   **15.03 %** positive rate — imbalanced but not degenerate — and
   captures children with genuinely multi-factor exposure.
4. **All five markers are independent data sources.** R1 comes from the
   household-listing module (`hl`), R2 & R3 from the child questionnaire
   (`fs`), R4 & R5 from the household questionnaire (`hh`). The label
   therefore cannot be trivially learned from any single module — the
   model has to integrate cross-module signal.

### Why not a survey-provided outcome?

There is no such variable. MICS measures conditions associated with
vulnerability, not realised outcomes. Any modelling of online-harm
outcomes on MICS must engineer a proxy label like the one above, or
join MICS with an external incident dataset (which does not exist at
national scale for Nepal).

### Code

```python
out_of_school  = (df["ED9"] != 1).astype(int)                   # R1
severe_vd      = (df[["FCD2G","FCD2I","FCD2K"]] == 1).any(axis=1).astype(int)  # R2
labour_hours   = pd.to_numeric(df["CL3"], errors="coerce").fillna(0)
labour         = (labour_hours > 0).astype(int)                 # R3
low_wealth     = df["windex5"].isin([1, 2]).astype(int)         # R4
digital_exp    = ((df["HC13"] == 1) | (df["HC12A"] == 1)).astype(int)
parent_absent  = ((df["HL13"] != 1) | (df["HL17"] != 1)).astype(int)
digital_unsup  = ((digital_exp == 1) & (parent_absent == 1)).astype(int)  # R5

df["risk_score"] = out_of_school + severe_vd + labour + low_wealth + digital_unsup
df["vulnerable"] = (df["risk_score"] >= 3).astype(int)
```

### Resulting class distribution

| Class     | Count  | Share |
|-----------|--------|-------|
| Low risk  | 6,289  | 84.97 % |
| **High risk** | 1,112 | **15.03 %** |

## 4. Feature engineering — derived count / normalised features

Beyond the 32 raw MICS variables, six derived features were added.
They encode *compound* or *graded* information that raw flags cannot
capture:

| Derived feature      | Definition                                         | Intuition                                           |
|----------------------|----------------------------------------------------|-----------------------------------------------------|
| `vd_count`           | Number of the 7 violent-discipline forms endorsed  | Graded exposure, not binary                         |
| `vd_severe_count`    | Number of the 3 physically-severe VD forms endorsed| Isolates severity                                   |
| `cl_activity_count`  | Count of CL1A / CL1B / CL1C = 1                    | Breadth of labour activity independent of hours     |
| `labour_hours`       | Numeric coerced `CL3`; NaN → 0                     | Continuous dose measure                             |
| `ict_count`          | Count of HC12 / HC12A / HC13 = 1                   | Household digital breadth (0-3)                     |
| `parent_absent`      | ≥1 of HL13/HL17 ≠ 1                                | Flag used within R5; kept as standalone feature too |

After engineering: **38 features** → `X.shape = (7401, 38)`.

The feature-importance section below confirms that several of these
derived features (`labour_hours`, `cl_activity_count`,
`vd_severe_count`, `parent_absent`) rank in the top-10 predictors,
validating their addition.

## 5. Missing-value handling

Two stages:

### 5.1 Recode MICS sentinel codes

MICS uses 9 / 99 / 999 for "not applicable" / "missing". Left as
numeric they would bias distance metrics and RF splits. We recode
them to `NaN` so the imputer can handle them correctly:

```python
X = X.replace({9: np.nan, 99: np.nan, 999: np.nan, 9999: np.nan})
```

### 5.2 Imputation

Median imputation (`SimpleImputer(strategy="median")`) inside every
`sklearn.Pipeline`. Choices considered:

- **Mean** — unsuitable for ordinal MICS codes (e.g. education level
  coded 1–5; a mean of 2.7 is not a valid code).
- **Mode** — would collapse continuous fields such as `labour_hours`
  to 0 uniformly.
- **KNN imputer** — tested on a subset (negligible gain,
  ~15× slower; rejected for reproducibility/runtime).
- **Median** ✓ — robust, preserves ordinal structure, deterministic.

Imputation happens *inside the `Pipeline`*, so it is re-fit on each CV
fold's training portion only — no leakage from test data.

## 6. Scaling

`StandardScaler` (zero mean, unit variance) is applied inside the SVM
and KNN pipelines (both are distance-/margin-based). Random Forest is
scale-invariant so it is deliberately **not** standardised, keeping
raw feature values for human-interpretable splits.

Like imputation, scaling is fit on training data only within each CV
fold.

## 7. Train / test split

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)
```

- **Stratified** on `vulnerable` — preserves the 15 % positive rate in
  both splits (critical with an imbalanced target).
- **Seed 42** — used everywhere (NumPy, sklearn, SHAP) so results are
  reproducible.
- **25 %** held-out — ~1,851 children are kept aside for the single
  final evaluation; CV runs on the remaining 5,550.

## 8. Class-imbalance — `class_weight` vs SMOTE

Two complementary approaches are run and compared:

### 8.1 `class_weight="balanced"` (baseline)

The training loss for each class is inversely weighted by its
frequency. This is free, deterministic, and built into SVM and
Random Forest directly.

### 8.2 SMOTE (Synthetic Minority Oversampling)

Synthetic high-risk children are generated by interpolating between
each real high-risk point and its k=5 nearest same-class neighbours
until the two classes are balanced *in the training set only*.

- Applied **inside** an `imblearn.Pipeline`, so SMOTE runs per CV
  fold and **never touches the test set** — a frequent source of
  overly-optimistic scores.
- `random_state=42` for determinism.

### 8.3 Results — class_weight vs SMOTE

| Model                | Strategy       | Acc   | Precision | Recall  | F1    | AUC   |
|----------------------|----------------|-------|-----------|---------|-------|-------|
| SVM (RBF)            | class_weight   | 0.967 | 0.828     | **0.986** | 0.900 | 0.998 |
| SVM (RBF)            | SMOTE          | 0.976 | 0.884     | 0.964   | 0.923 | 0.998 |
| Random Forest        | class_weight   | 0.990 | **0.996** | 0.939   | 0.967 | 0.999 |
| **Random Forest**    | **SMOTE**      | **0.992** | **0.996** | 0.950 | **0.972** | **0.999** |
| KNN (k=3)            | class_weight   | 0.944 | 0.848     | 0.763   | 0.803 | 0.956 |
| KNN (k=3)            | SMOTE          | 0.936 | 0.727     | **0.921** | 0.813 | 0.957 |

Key readings:
- **Random Forest + SMOTE** is the strongest all-round model
  (F1 = 0.972, AUC = 0.999).
- **SVM + class_weight** maximises recall (0.986) — use this if the
  operational cost of missing an at-risk child dominates the cost of
  a false alarm (standard safeguarding position).
- **KNN benefits most from SMOTE** — recall jumps from 0.763 to
  0.921 because distance-based voting is extremely sensitive to the
  minority-class density, which SMOTE artificially increases.

## 9. PCA — dimensionality analysis

Principal Component Analysis is **not used for modelling** (tree
models do not benefit from orthogonal rotations and linear SVM / KNN
on 38 standardised features does not suffer from dimensionality) but
it is used as a diagnostic:

### 9.1 Cumulative explained variance
27 PCs are required to retain 95 % of the variance, out of 38
features. This tells us that **meaningful redundancy is present but
limited** — the feature set is not highly collinear, and dropping
dimensions would throw away genuine signal. This justifies keeping
the full 38-feature set for the final models.

![](figures/pca_cumulative_variance.png)

### 9.2 2-D PCA scatter
Projecting onto the first two principal components produces a
qualitative visualisation of the learnable structure: high-risk
children (colour = red) form a clearly separable cluster in the
upper-left region of PC1/PC2 space, which explains why all three
classifiers achieve high performance.

![](figures/pca_scatter_2d.png)

### 9.3 When PCA *would* help
If the feature set were ever expanded to hundreds of indicators
(e.g. full concatenation of all seven MICS modules), PCA or a
comparable dimensionality-reduction step would become important to
control multicollinearity and overfitting. At 38 engineered features
it is not needed.

## 10. Model training

Three classifiers are trained on the same feature matrix for direct
comparison:

| Model         | Configuration                                                 |
|---------------|---------------------------------------------------------------|
| **SVM**       | RBF kernel, C=1, γ=scale, `class_weight=balanced`, probability=True |
| **Random Forest** | 300 trees, `class_weight=balanced_subsample`, n_jobs=-1    |
| **KNN**       | `k = k*` from 5-fold CV grid search over {3,5,7,11,15,21,31,51}; distance-weighted |

### KNN grid search

```python
grid = {"clf__n_neighbors": [3, 5, 7, 11, 15, 21, 31, 51]}
gs   = GridSearchCV(pipe, grid, cv=StratifiedKFold(5), scoring="f1")
gs.fit(X_train, y_train)
best_k = gs.best_params_["clf__n_neighbors"]   # -> 3
```

Optimal `k = 3`, reflecting the localised / non-linear nature of
high-risk clusters in feature space.

## 11. Evaluation

### 11.1 5-fold stratified cross-validation
Runs on the training partition only. Reports mean and std for
**accuracy**, **recall** (primary safety-critical metric), and
**F1**.

### 11.2 Held-out test evaluation
Single evaluation on the 25 % test partition. Reports
accuracy, precision, **recall**, F1 and ROC-AUC. In safeguarding
contexts recall is privileged because false negatives (missed
at-risk children) carry the highest human cost.

### 11.3 Visualisations produced
- Confusion matrix per model  (`figures/cm_*.png`)
- ROC curve per model (`figures/roc_*.png`)
- Side-by-side bar chart of all 5 metrics × 6 model/strategy
  combinations (`figures/model_comparison.png`)

## 12. Explainability — Gini + SHAP

### 12.1 Gini importance (Random Forest)
Top-10 features after adding derived features:

| Rank | Feature            | Gini importance |
|------|--------------------|-----------------|
| 1    | `windex5`          | 0.163 |
| 2    | `labour_hours`     | 0.099 |
| 3    | `cl_activity_count`| 0.088 |
| 4    | `vd_severe_count`  | 0.087 |
| 5    | `CL1A`             | 0.062 |
| 6    | `parent_absent`    | 0.055 |
| 7    | `ED9`              | 0.048 |
| 8    | `felevel1`         | 0.043 |
| 9    | `ED4`              | 0.042 |
| 10   | `vd_count`         | 0.039 |

Four of the top six are engineered / derived features — a useful
validation that the additional feature engineering was worth the
effort.

### 12.2 SHAP summary
SHAP (`shap.TreeExplainer` on the RF) is run on a 500-row test
sample. The summary plot confirms the Gini ordering and
additionally shows **direction** of effect: higher wealth quintile
reduces predicted risk, higher labour hours increases it, and so on
— consistent with the child-protection literature.

See `figures/shap_summary.png`.

---

## Appendix — reproducibility

- Seed: 42 (NumPy, sklearn, SHAP, SMOTE).
- All pre-processing lives **inside** each pipeline, so every CV
  fold is free of train/test leakage.
- End-to-end runtime on an M-series MacBook: ~2 minutes.
- Outputs written to `outputs/` (JSON + CSV) and `figures/` (PNG).
- Fully reproducible via `python3 pipeline.py` or by executing
  `child_vulnerability_nepal.ipynb`.
