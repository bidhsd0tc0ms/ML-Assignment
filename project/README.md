# Predicting Child Vulnerability to Online Exploitation in Nepal

Final submission for **STW7072CEM – Machine Learning**
Softwarica College of IT & E-Commerce / Coventry University.

Author: *[Your Full Name]*  •  Student ID: *[Your Student ID]*
Module leader: Shrawan Thakur.

---

## What's in this folder

```
project/
├── pipeline.py                      # Standalone end-to-end ML script
├── child_vulnerability_nepal.ipynb  # Executed Jupyter notebook (identical pipeline)
├── build_notebook.py                # Builds + executes the notebook
├── paper.tex                        # IEEE conference-format paper (LaTeX source)
├── paper.pdf                        # Compiled paper
├── data_processing.md               # Step-by-step methodology walkthrough
├── README.md                        # This file
├── figures/                         # All EDA + results figures (PNG, 150 dpi)
│   ├── target_distribution.png
│   ├── risk_score_hist.png
│   ├── vuln_by_wealth.png
│   ├── vuln_by_province.png
│   ├── cm_svm.png / cm_randomforest.png / cm_knn.png
│   ├── roc_svm.png / roc_randomforest.png / roc_knn.png
│   ├── feature_importance_rf.png
│   ├── model_comparison.png
│   └── shap_summary.png
└── outputs/                         # Machine-readable results
    ├── metrics.json
    ├── model_results.csv
    └── feature_importance.csv
```

The UNICEF MICS7 Nepal 2025 SPSS datasets sit one folder up at:
```
../Nepal MICS7 Datasets/Nepal MICS7 SPSS Datasets/
├── fs.sav   (children 5-17)
├── hl.sav   (household listing)
├── hh.sav   (household characteristics)
└── ...      (bh, ch, mn, wm — not used here)
```

---

## Quick start

### 1. Requirements
* Python 3.10+ (developed on 3.14)
* The seven MICS7 SPSS files in `../Nepal MICS7 Datasets/Nepal MICS7 SPSS Datasets/`

### 2. Install dependencies
```bash
cd project
python3 -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt
```

If you do not want a `requirements.txt` step, the packages are:
```
pyreadstat pandas numpy scikit-learn imbalanced-learn shap
matplotlib seaborn nbformat nbconvert jupyter ipykernel
```

### 3. Run the pipeline (script form)
```bash
python3 pipeline.py
```
End-to-end runtime on an M-series MacBook: **~90 seconds**.
Outputs are written to `outputs/` (metrics) and `figures/` (PNGs).

### 4. Run the pipeline (notebook form)
```bash
jupyter notebook child_vulnerability_nepal.ipynb
```
or, to rebuild and re-execute the notebook non-interactively:
```bash
python3 build_notebook.py
```

### 5. Compile the paper
```bash
pdflatex paper.tex && pdflatex paper.tex      # run twice for references
```
Or upload `paper.tex` to Overleaf — it uses the standard `IEEEtran`
conference class with the `figures/` folder relative path.

---

## What the pipeline does

1. **Load** `fs.sav`, `hl.sav`, `hh.sav` with `pyreadstat`.
2. **Merge** on `HH1 + HH2 + LN` (child) and `HH1 + HH2` (household)
   to produce a single 7,401-row modelling frame.
3. **Engineer** a composite binary vulnerability label from 5 risk
   markers (school drop-out, severe violent discipline, child
   labour, low wealth, digital exposure with parental absence);
   threshold: ≥3 markers = `vulnerable = 1`.
4. **EDA** – target distribution, risk-score histogram,
   vulnerability by wealth quintile and province.
5. **Stratified 75/25 train/test split** with fixed seed 42.
6. **Grid-search** optimal `k` for KNN over `{3,5,7,11,15,21,31,51}`.
7. **Train + evaluate** three classifiers:
   * SVM (RBF kernel, `C=1`, class-balanced)
   * Random Forest (300 trees, balanced subsample)
   * KNN (`k*`, distance-weighted)
   each with stratified 5-fold CV on the training set plus a held-
   out test evaluation (accuracy, precision, recall, F1, ROC-AUC).
8. **Feature importance** on the fitted Random Forest.
9. **SHAP** tree-explainer summary on a 500-row test sample.
10. **Persist** all metrics, figures, and importances.

---

## Headline results (from `outputs/metrics.json`)

Held-out test set (n = 1,851), 38 features (32 raw + 6 derived):

| Model               | Balancing      | Acc | Prec | Recall | F1 | AUC |
|---------------------|----------------|-----|------|--------|-----|-----|
| SVM (RBF)           | class_weight   | 0.967 | 0.828 | **0.986** | 0.900 | 0.998 |
| SVM (RBF)           | SMOTE          | 0.976 | 0.884 | 0.964 | 0.923 | 0.998 |
| Random Forest       | class_weight   | 0.990 | **0.996** | 0.939 | 0.967 | 0.999 |
| **Random Forest**   | **SMOTE**      | **0.992** | **0.996** | 0.950 | **0.972** | **0.999** |
| KNN (k=3)           | class_weight   | 0.944 | 0.848 | 0.763 | 0.803 | 0.956 |
| KNN (k=3)           | SMOTE          | 0.936 | 0.727 | 0.921 | 0.813 | 0.957 |

* Sample size: **7,401** children aged 5–17.
* Positive rate: **15.03%**.
* Best `k` for KNN: **3**.
* Top predictive features (Random Forest Gini):
  `windex5` (wealth), `labour_hours`, `cl_activity_count`,
  `vd_severe_count`, `CL1A`, `parent_absent`, `ED9`,
  `felevel1` (father's education), `ED4`, `vd_count`.
* **Four of the top-10 features are engineered**, validating the
  feature-engineering step.

## Methodology walkthrough

See **[`data_processing.md`](data_processing.md)** for a detailed,
step-by-step explanation covering:

1. Raw data sources (fs/hl/hh `.sav` tables)
2. Merging strategy (join keys, resulting shape)
3. **Binary vulnerability label engineering** (5 risk markers,
   threshold choice, code listing)
4. **Feature engineering** — 6 derived count / normalised features
5. **Missing-value handling** — MICS sentinel recoding + median
   imputation
6. **Scaling** — StandardScaler for distance-based models only
7. Stratified 75/25 train/test split
8. **Class-imbalance** — `class_weight` vs **SMOTE** comparison
9. **PCA** — cumulative-variance and 2-D projection diagnostics
10. Model training (SVM, Random Forest, KNN with grid-search)
11. Evaluation (5-fold CV + held-out test)
12. Explainability (Gini importance + SHAP)

---

## Reproducibility checklist

- [x] Fixed random seed (42) across NumPy, scikit-learn, SHAP.
- [x] `pipeline.py` is deterministic end-to-end.
- [x] Notebook matches script (both produced from the same cell
      definitions in `build_notebook.py`).
- [x] All outputs are written to the repo-relative `outputs/` and
      `figures/` folders.
- [x] Paper compiles with `pdflatex` twice (standard IEEEtran
      behaviour for cross-references).

---

## Data source & licensing

UNICEF Multiple Indicator Cluster Survey (MICS) Nepal 2025 —
released by the Nepal Central Bureau of Statistics under UNICEF's
MICS data-use agreement. The datasets are *not* redistributed in
this submission; they sit in a sibling folder supplied by the
student.

---

## Ethical note

The model is a proof-of-concept research artefact; it is **not**
suitable for individual-case child-welfare decisions. See Section
VII (Ethical, Legal, and AI-Safety Considerations) of the paper
for the full discussion.

---

## Marker quick start (5 steps from a fresh laptop)

For a marker who just received this submission and wants to verify
the pipeline runs:

```bash
# 1. Unzip the submission and place the MICS7 SPSS folder next to project/
#    (if not already in this layout)
ls "Nepal MICS7 Datasets/Nepal MICS7 SPSS Datasets/fs.sav"

# 2. Create a virtualenv (Python 3.10+ required)
cd project
python3 -m venv .venv && source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the full pipeline
python3 pipeline.py

# 5. Inspect results
open figures/model_comparison.png figures/shap_summary.png
cat outputs/metrics.json
open paper.pdf
```

Expected runtime: **under 5 minutes** on an M-series laptop.

Expected console output (last few lines):

```
[shap] summary saved
[done] all metrics written to outputs/metrics.json
```

If `pipeline.py` errors with `FileNotFoundError` on a `.sav` file,
the dataset folder is in the wrong place; the README's folder
diagram at the top shows the expected layout.

---

## Submission contents

| File | Purpose |
|---|---|
| `paper.pdf` / `paper.tex` | IEEE-format conference paper (with appendices) |
| `proposal.pdf` / `proposal.tex` | One-page project proposal |
| `pipeline.py` | End-to-end Python pipeline |
| `child_vulnerability_nepal.ipynb` | Executed Jupyter notebook (same logic) |
| `build_notebook.py` | Builds and re-executes the notebook |
| `data_processing.md` | Step-by-step methodology walkthrough |
| `SCREENCAST.md` | Recording script for the screencast |
| `screencast.mp4` (or `screencast_link.txt`) | The video walkthrough |
| `requirements.txt` | Python dependencies |
| `figures/` | All EDA + results PNGs |
| `outputs/` | `metrics.json`, `model_results.csv`, `feature_importance.csv` |
| `README.md` | This file |

---

## Note on referencing style

The Coursework brief asks for two things that are slightly in
tension: (a) the **IEEE Manuscript Template for Conference
Proceedings**, which uses IEEE numeric `[1]` references, and (b)
**Coventry University APA style**. We have followed the IEEE
template for the paper layout, since that is the formatting
guideline most directly tied to the submission. The bibliography
entries themselves carry full bibliographic information and can
be reformatted to APA on request without any loss of citation
fidelity.
