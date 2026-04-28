"""
Predicting Child Vulnerability to Online Exploitation in Nepal
--------------------------------------------------------------
End-to-end ML pipeline on the UNICEF MICS7 Nepal 2025 dataset.

Pipeline stages
    1. Data loading          -> fs.sav + hl.sav + hh.sav
    2. Merging               -> single child-level frame (n = 7,401)
    3. Target engineering    -> composite 5-factor vulnerability label
    4. Feature engineering   -> derived count / normalised features
    5. Missing-value handling-> MICS sentinel recode + median imputation
    6. Scaling               -> StandardScaler for distance-based models
    7. Train/test split      -> stratified 75/25 (seed = 42)
    8. Class-imbalance       -> (a) class_weight  (b) SMOTE
    9. PCA                   -> variance analysis + 2-D projection
   10. Model training        -> SVM (RBF), Random Forest, KNN (grid-searched k)
   11. Evaluation            -> 5-fold CV + held-out test + confusion matrix + ROC
   12. Explainability        -> Random Forest Gini + SHAP summary

Usage (from project/ directory):
    python3 pipeline.py

Outputs (written to ./outputs and ./figures):
    - metrics.json               (all CV + test metrics)
    - model_results.csv          (class_weight variant)
    - model_results_smote.csv    (SMOTE variant)
    - feature_importance.csv
    - figures/*.png              (EDA + results visualisations)
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyreadstat
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
RNG = 42
np.random.seed(RNG)

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR.parent / "Nepal MICS7 Datasets" / "Nepal MICS7 SPSS Datasets"
FIG_DIR = PROJECT_DIR / "figures"
OUT_DIR = PROJECT_DIR / "outputs"
FIG_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------
# Global visual style (uniform, colourful, attractive)
# ------------------------------------------------------------------
PALETTE = ["#FF6B6B", "#FFD93D", "#6BCB77", "#4D96FF", "#B983FF",
           "#FF9F45", "#06D6A0", "#F72585", "#3A86FF", "#FFB5A7"]
BINARY_PALETTE = ["#4D96FF", "#FF6B6B"]          # Low-risk / High-risk
SEQ_CMAP       = "plasma"                         # for colour-gradient plots
DIVERGE_CMAP   = "Spectral_r"                     # for PCA scatters

sns.set_theme(
    style="whitegrid",
    context="notebook",
    palette=PALETTE,
    rc={
        "figure.facecolor": "white",
        "axes.facecolor":   "#FAFAFA",
        "axes.edgecolor":   "#333333",
        "axes.labelcolor":  "#222222",
        "axes.titlesize":   14,
        "axes.titleweight": "bold",
        "axes.labelsize":   11,
        "axes.spines.top":    False,
        "axes.spines.right":  False,
        "grid.color":       "#E0E0E0",
        "grid.alpha":       0.7,
        "xtick.color":      "#333333",
        "ytick.color":      "#333333",
        "font.family":      "DejaVu Sans",
        "legend.frameon":   True,
        "legend.framealpha": 0.9,
        "legend.fancybox":  True,
    },
)
plt.rcParams["savefig.dpi"] = 160
plt.rcParams["savefig.bbox"] = "tight"


# ------------------------------------------------------------------
# 1. Data loading
# ------------------------------------------------------------------
def load_datasets() -> dict[str, pd.DataFrame]:
    files = {"fs": "fs.sav", "hh": "hh.sav", "hl": "hl.sav"}
    data: dict[str, pd.DataFrame] = {}
    for key, name in files.items():
        df, _ = pyreadstat.read_sav(str(DATA_DIR / name), apply_value_formats=False)
        data[key] = df
        print(f"[load] {name:<8} shape={df.shape}")
    return data


# ------------------------------------------------------------------
# 2. Merge
# ------------------------------------------------------------------
def build_modelling_frame(fs: pd.DataFrame, hh: pd.DataFrame, hl: pd.DataFrame) -> pd.DataFrame:
    hh_cols = [
        "HH1", "HH2",
        "HC11", "HC12", "HC12A", "HC13", "HC13B", "HC9A", "HC7B",
        "windex5", "HH6", "HH7",
    ]
    hl_cols = [
        "HH1", "HH2", "HL1",
        "HL4", "HL6",
        "HL12", "HL13", "HL16", "HL17",
        "ED4", "ED9",
        "helevel1", "felevel1",
    ]
    fs_cols = [
        "HH1", "HH2", "LN",
        "FSAGE",
        "FCD2F", "FCD2G", "FCD2H", "FCD2I", "FCD2J", "FCD2K", "FCD5",
        "CL1A", "CL1B", "CL1C", "CL3", "CL13",
        "ED5",
        "melevel1",
        "windex5",
    ]
    def keep(df, cols): return df[[c for c in cols if c in df.columns]].copy()
    fs_sub = keep(fs, fs_cols)
    hl_sub = keep(hl, hl_cols).rename(columns={"HL1": "LN"})
    hh_sub = keep(hh, hh_cols)
    merged = fs_sub.merge(hl_sub, on=["HH1", "HH2", "LN"], how="left")
    merged = merged.merge(hh_sub, on=["HH1", "HH2"], how="left", suffixes=("", "_hh"))
    print(f"[merge] final shape={merged.shape}")
    return merged


# ------------------------------------------------------------------
# 3. Target engineering
# ------------------------------------------------------------------
def engineer_target(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    out_of_school = (df.get("ED9", pd.Series(index=df.index)) != 1).astype(int)
    severe_vd_vars = [c for c in ["FCD2G", "FCD2I", "FCD2K"] if c in df.columns]
    severe_vd = (df[severe_vd_vars] == 1).any(axis=1).astype(int) if severe_vd_vars else 0
    labour_hours = pd.to_numeric(df.get("CL3", 0), errors="coerce").fillna(0)
    labour = (labour_hours > 0).astype(int)
    low_wealth = (df.get("windex5", pd.Series(index=df.index)).isin([1, 2])).astype(int)
    digital_exposure = (
        (df.get("HC13", pd.Series(index=df.index)) == 1)
        | (df.get("HC12A", pd.Series(index=df.index)) == 1)
    ).astype(int)
    mother_absent = (df.get("HL13", pd.Series(index=df.index)) != 1).astype(int)
    father_absent = (df.get("HL17", pd.Series(index=df.index)) != 1).astype(int)
    parent_absent = ((mother_absent + father_absent) >= 1).astype(int)
    digital_and_unsupervised = ((digital_exposure == 1) & (parent_absent == 1)).astype(int)

    df["risk_score"] = (
        out_of_school + severe_vd + labour + low_wealth + digital_and_unsupervised
    )
    df["vulnerable"] = (df["risk_score"] >= 3).astype(int)
    df["_out_of_school"] = out_of_school
    df["_severe_vd"] = severe_vd
    df["_labour"] = labour
    df["_low_wealth"] = low_wealth
    df["_digital_unsupervised"] = digital_and_unsupervised
    return df


# ------------------------------------------------------------------
# 4. Feature engineering (derived / aggregate features)
# ------------------------------------------------------------------
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived count and normalised features.

    Rationale:
      - vd_count         : additive exposure to any-of 7 violent-discipline
                           forms captures graded severity beyond individual
                           flags.
      - vd_severe_count  : counts only the three physically severe forms.
      - cl_activity_count: number of different economic-labour activities,
                           a proxy for labour breadth separate from hours.
      - labour_hours     : numeric-coerced CL3; already in dataset but
                           aligned here with NaN -> 0 semantics (children
                           not asked the question worked 0 hours).
      - ict_count        : household ICT breadth (0-3 of mobile, smart,
                           internet).
      - parent_absent    : 0/1 binary for at least one natural parent
                           absent from household.
    """
    df = df.copy()
    vd_all = [c for c in ["FCD2F","FCD2G","FCD2H","FCD2I","FCD2J","FCD2K","FCD5"] if c in df.columns]
    vd_sev = [c for c in ["FCD2G","FCD2I","FCD2K"] if c in df.columns]
    cl_act = [c for c in ["CL1A","CL1B","CL1C"] if c in df.columns]
    ict    = [c for c in ["HC12","HC12A","HC13"]  if c in df.columns]

    df["vd_count"]          = (df[vd_all] == 1).sum(axis=1) if vd_all else 0
    df["vd_severe_count"]   = (df[vd_sev] == 1).sum(axis=1) if vd_sev else 0
    df["cl_activity_count"] = (df[cl_act] == 1).sum(axis=1) if cl_act else 0
    df["labour_hours"]      = pd.to_numeric(df.get("CL3", 0), errors="coerce").fillna(0)
    df["ict_count"]         = (df[ict] == 1).sum(axis=1) if ict else 0
    df["parent_absent"]     = (
        ((df.get("HL13", 1) != 1).astype(int) + (df.get("HL17", 1) != 1).astype(int)) >= 1
    ).astype(int)
    return df


BASE_FEATURES = [
    "FSAGE", "HL4", "HH6", "HH7",
    "windex5", "HC11", "HC12", "HC12A", "HC13", "HC13B",
    "ED4", "ED9", "ED5",
    "helevel1", "felevel1", "melevel1",
    "HL12", "HL13", "HL16", "HL17",
    "FCD2F", "FCD2G", "FCD2H", "FCD2I", "FCD2J", "FCD2K", "FCD5",
    "CL1A", "CL1B", "CL1C", "CL3", "CL13",
]
DERIVED_FEATURES = [
    "vd_count", "vd_severe_count", "cl_activity_count",
    "labour_hours", "ict_count", "parent_absent",
]


def build_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    cols = [c for c in BASE_FEATURES + DERIVED_FEATURES if c in df.columns]
    X = df[cols].apply(pd.to_numeric, errors="coerce")
    # Recode MICS "not applicable" / "missing" sentinel codes.
    X = X.replace({9: np.nan, 99: np.nan, 999: np.nan, 9999: np.nan})
    y = df["vulnerable"].astype(int)
    return X, y


# ------------------------------------------------------------------
# 5. EDA
# ------------------------------------------------------------------
def save_eda(df: pd.DataFrame, y: pd.Series) -> None:
    # --- Target class distribution --------------------------------------
    plt.figure(figsize=(6.5, 5))
    counts = y.value_counts().sort_index()
    ax = sns.barplot(x=["Low Risk", "High Risk"], y=counts.values,
                     palette=BINARY_PALETTE, edgecolor="white", linewidth=2)
    ax.set_ylim(0, max(counts.values) * 1.15)
    for i, v in enumerate(counts.values):
        ax.text(i, v + max(counts.values) * 0.02,
                f"{v:,}\n({v / len(y):.1%})",
                ha="center", va="bottom", fontsize=11, fontweight="bold",
                color="#222")
    plt.title("Vulnerability label distribution\nMICS7 Nepal, children 5–17", pad=15)
    plt.ylabel("Children")
    plt.xlabel("")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "target_distribution.png")
    plt.close()

    # --- Risk-score histogram -------------------------------------------
    plt.figure(figsize=(7, 4.5))
    bins = range(0, int(df["risk_score"].max()) + 2)
    counts_rs, edges = np.histogram(df["risk_score"], bins=bins)
    colors = plt.cm.plasma(np.linspace(0.15, 0.85, len(counts_rs)))
    ax = plt.bar(edges[:-1], counts_rs, width=0.85,
                 color=colors, edgecolor="white", linewidth=1.5)
    for i, c in enumerate(counts_rs):
        plt.text(edges[i], c + max(counts_rs)*0.01, f"{c:,}",
                 ha="center", va="bottom", fontsize=10, fontweight="bold")
    plt.title("Composite risk-score distribution (0–5 markers)", pad=12)
    plt.xlabel("Number of risk markers present")
    plt.ylabel("Children")
    plt.xticks(list(edges[:-1]))
    plt.tight_layout()
    plt.savefig(FIG_DIR / "risk_score_hist.png")
    plt.close()

    # --- High-risk rate by province -------------------------------------
    if "HH7" in df.columns:
        prov = df.groupby("HH7")["vulnerable"].mean().sort_values()
        plt.figure(figsize=(7, 4.5))
        colors = plt.cm.plasma(np.linspace(0.15, 0.9, len(prov)))
        ax = plt.bar(prov.index.astype(int).astype(str), prov.values,
                     color=colors, edgecolor="white", linewidth=1.5)
        for i, v in enumerate(prov.values):
            plt.text(i, v + 0.005, f"{v:.1%}",
                     ha="center", va="bottom", fontsize=10, fontweight="bold")
        plt.title("High-risk rate by province", pad=12)
        plt.xlabel("Province (Nepal)")
        plt.ylabel("Share of children at high risk")
        plt.tight_layout()
        plt.savefig(FIG_DIR / "vuln_by_province.png")
        plt.close()

    # --- High-risk rate by wealth quintile ------------------------------
    if "windex5" in df.columns:
        # Drop malformed 0 / NaN codes so the plot shows the 5 valid quintiles
        wealth_df = df[df["windex5"].isin([1, 2, 3, 4, 5])]
        wealth = wealth_df.groupby("windex5")["vulnerable"].mean()
        plt.figure(figsize=(7, 4.5))
        # use colour gradient: red = poorest, green = richest
        colors = ["#FF6B6B", "#FF9F45", "#FFD93D", "#6BCB77", "#4D96FF"]
        ax = plt.bar(wealth.index.astype(int).astype(str), wealth.values,
                     color=colors[:len(wealth)], edgecolor="white", linewidth=1.5)
        for i, v in enumerate(wealth.values):
            plt.text(i, v + 0.005, f"{v:.1%}",
                     ha="center", va="bottom", fontsize=10, fontweight="bold")
        plt.title("High-risk rate by household wealth quintile", pad=12)
        plt.xlabel("Wealth quintile (1=poorest → 5=richest)")
        plt.ylabel("Share of children at high risk")
        plt.tight_layout()
        plt.savefig(FIG_DIR / "vuln_by_wealth.png")
        plt.close()


# ------------------------------------------------------------------
# 6. PCA analysis
# ------------------------------------------------------------------
def run_pca(X: pd.DataFrame, y: pd.Series) -> None:
    """Fit PCA for diagnostics: cumulative variance + 2-D projection."""
    imp = SimpleImputer(strategy="median").fit(X)
    X_imp = imp.transform(X)
    X_std = StandardScaler().fit_transform(X_imp)

    pca_full = PCA(random_state=RNG).fit(X_std)
    cum = np.cumsum(pca_full.explained_variance_ratio_)
    n95 = int(np.searchsorted(cum, 0.95) + 1)

    plt.figure(figsize=(8, 4.8))
    plt.fill_between(range(1, len(cum) + 1), cum, 0, alpha=0.25, color="#B983FF")
    plt.plot(range(1, len(cum) + 1), cum, marker="o",
             color="#6A0DAD", linewidth=2.5, markersize=7,
             markerfacecolor="#FFD93D", markeredgecolor="#6A0DAD")
    plt.axhline(0.95, ls="--", color="#FF6B6B", lw=1.5, label="95% threshold")
    plt.axvline(n95, ls="--", color="#06D6A0", lw=1.8,
                label=f"{n95} PCs → 95% variance")
    plt.xlabel("Number of principal components")
    plt.ylabel("Cumulative explained variance")
    plt.title("PCA — cumulative explained variance", pad=12)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "pca_cumulative_variance.png")
    plt.close()
    print(f"[pca] {n95} PCs retain 95% of variance (of {X.shape[1]} features)")

    # 2-D visualisation ----------------------------------------------------
    pca2 = PCA(n_components=2, random_state=RNG).fit_transform(X_std)
    plt.figure(figsize=(7.5, 6))
    mask0, mask1 = (y == 0).values, (y == 1).values
    plt.scatter(pca2[mask0, 0], pca2[mask0, 1],
                color="#4D96FF", s=8, alpha=0.35, label="Low Risk")
    plt.scatter(pca2[mask1, 0], pca2[mask1, 1],
                color="#FF6B6B", s=14, alpha=0.75,
                edgecolor="white", linewidth=0.3, label="High Risk")
    plt.xlabel("Principal component 1")
    plt.ylabel("Principal component 2")
    plt.title("PCA 2-D projection of feature space", pad=12)
    plt.legend(loc="best", markerscale=2)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "pca_scatter_2d.png")
    plt.close()


# ------------------------------------------------------------------
# 7. Pipelines
# ------------------------------------------------------------------
def make_pipelines(best_k: int) -> dict[str, Pipeline]:
    """class_weight-based balancing pipelines (no SMOTE)."""
    return {
        "SVM": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc",  StandardScaler()),
            ("clf", SVC(kernel="rbf", C=1.0, gamma="scale",
                        class_weight="balanced", probability=True, random_state=RNG)),
        ]),
        "RandomForest": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                           random_state=RNG, n_jobs=-1)),
        ]),
        "KNN": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc",  StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=best_k, weights="distance")),
        ]),
    }


def make_smote_pipelines(best_k: int) -> dict[str, ImbPipeline]:
    """SMOTE oversampling pipelines (imblearn.Pipeline runs SMOTE during CV folds only)."""
    sm = SMOTE(random_state=RNG)
    return {
        "SVM_SMOTE": ImbPipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc",  StandardScaler()),
            ("sm",  sm),
            ("clf", SVC(kernel="rbf", C=1.0, gamma="scale",
                        probability=True, random_state=RNG)),
        ]),
        "RandomForest_SMOTE": ImbPipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sm",  sm),
            ("clf", RandomForestClassifier(n_estimators=300, random_state=RNG, n_jobs=-1)),
        ]),
        "KNN_SMOTE": ImbPipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc",  StandardScaler()),
            ("sm",  sm),
            ("clf", KNeighborsClassifier(n_neighbors=best_k, weights="distance")),
        ]),
    }


def grid_search_knn(X_train: pd.DataFrame, y_train: pd.Series) -> int:
    pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc",  StandardScaler()),
        ("clf", KNeighborsClassifier(weights="distance")),
    ])
    grid = {"clf__n_neighbors": [3, 5, 7, 11, 15, 21, 31, 51]}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RNG)
    gs = GridSearchCV(pipe, grid, cv=cv, scoring="f1", n_jobs=-1)
    gs.fit(X_train, y_train)
    print(f"[knn] best k = {gs.best_params_['clf__n_neighbors']} (CV-F1 {gs.best_score_:.4f})")
    return int(gs.best_params_["clf__n_neighbors"])


# ------------------------------------------------------------------
# 8. Evaluation
# ------------------------------------------------------------------
def evaluate(model, name: str, X_train, X_test, y_train, y_test, suffix: str = "") -> dict:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RNG)
    cv_acc = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)
    cv_f1  = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1)
    cv_rec = cross_val_score(model, X_train, y_train, cv=cv, scoring="recall", n_jobs=-1)

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    metrics = dict(
        model=name,
        cv_accuracy_mean=float(cv_acc.mean()), cv_accuracy_std=float(cv_acc.std()),
        cv_f1_mean=float(cv_f1.mean()), cv_f1_std=float(cv_f1.std()),
        cv_recall_mean=float(cv_rec.mean()), cv_recall_std=float(cv_rec.std()),
        test_accuracy=float(accuracy_score(y_test, y_pred)),
        test_precision=float(precision_score(y_test, y_pred, zero_division=0)),
        test_recall=float(recall_score(y_test, y_pred, zero_division=0)),
        test_f1=float(f1_score(y_test, y_pred, zero_division=0)),
        test_roc_auc=float(roc_auc_score(y_test, y_proba)) if y_proba is not None else None,
    )
    print(f"[{name}] "
          f"acc={metrics['test_accuracy']:.3f}  prec={metrics['test_precision']:.3f}  "
          f"rec={metrics['test_recall']:.3f}  f1={metrics['test_f1']:.3f}  "
          f"auc={metrics['test_roc_auc']:.3f}")

    # Confusion matrix -----------------------------------------------
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(4.5, 4.2))
    disp = ConfusionMatrixDisplay(cm, display_labels=["Low", "High"])
    disp.plot(ax=ax, cmap="plasma", colorbar=False, values_format="d",
              text_kw={"fontsize": 14, "fontweight": "bold", "color": "white"})
    ax.set_title(f"Confusion matrix — {name}", pad=12)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    plt.tight_layout()
    fname = f"cm_{name.lower()}{suffix}.png"
    plt.savefig(FIG_DIR / fname)
    plt.close(fig)

    # ROC --------------------------------------------------------------
    if y_proba is not None:
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        plt.figure(figsize=(5.5, 4.5))
        plt.fill_between(fpr, tpr, 0, alpha=0.22, color="#B983FF")
        plt.plot(fpr, tpr, color="#6A0DAD", linewidth=2.8,
                 label=f"AUC = {metrics['test_roc_auc']:.3f}")
        plt.plot([0, 1], [0, 1], ls="--", color="#FF6B6B",
                 lw=1.5, label="Chance")
        plt.xlabel("False-positive rate")
        plt.ylabel("True-positive rate")
        plt.title(f"ROC curve — {name}", pad=12)
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(FIG_DIR / f"roc_{name.lower()}{suffix}.png")
        plt.close()
    return metrics


def rf_feature_importance(model: Pipeline, feature_names: list[str]) -> pd.DataFrame:
    clf = model.named_steps["clf"]
    imp = pd.DataFrame({"feature": feature_names, "importance": clf.feature_importances_})
    imp = imp.sort_values("importance", ascending=False).reset_index(drop=True)
    top = imp.head(15).iloc[::-1]
    plt.figure(figsize=(8, 6.5))
    colors = plt.cm.plasma(np.linspace(0.15, 0.9, len(top)))
    bars = plt.barh(top["feature"], top["importance"],
                    color=colors, edgecolor="white", linewidth=1.2)
    for bar, val in zip(bars, top["importance"]):
        plt.text(val + 0.002, bar.get_y() + bar.get_height()/2,
                 f"{val:.3f}", va="center", fontsize=9,
                 fontweight="bold", color="#333")
    plt.title("Random Forest — top 15 features", pad=12)
    plt.xlabel("Gini importance")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "feature_importance_rf.png")
    plt.close()
    imp.to_csv(OUT_DIR / "feature_importance.csv", index=False)
    return imp


def shap_analysis(model: Pipeline, X_train: pd.DataFrame, X_test: pd.DataFrame) -> None:
    try:
        import shap  # noqa: WPS433
    except ImportError:
        print("[shap] package unavailable, skipping"); return
    clf = model.named_steps["clf"]
    imp = model.named_steps["imp"]
    X_test_imp = imp.transform(X_test)
    explainer = shap.TreeExplainer(clf)
    sample = pd.DataFrame(X_test_imp, columns=X_test.columns).sample(
        min(500, len(X_test_imp)), random_state=RNG
    )
    shap_values = explainer.shap_values(sample)
    import numpy as _np
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    elif hasattr(shap_values, "ndim") and shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]
    shap_values = _np.asarray(shap_values)
    plt.figure(figsize=(8, 6))
    shap.summary_plot(
        shap_values,
        sample,
        show=False,
        max_display=15,
        plot_size=(8, 6),
    )
    plt.savefig(FIG_DIR / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close("all")
    print("[shap] summary saved")


# ------------------------------------------------------------------
# 9. Main
# ------------------------------------------------------------------
def main() -> None:
    data = load_datasets()
    merged = build_modelling_frame(data["fs"], data["hh"], data["hl"])
    df = engineer_target(merged)
    df = engineer_features(df)
    X, y = build_xy(df)

    print(f"[target] positive rate = {y.mean():.3%}  n={len(y)}  features={X.shape[1]}")
    save_eda(df, y)
    run_pca(X, y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=RNG
    )

    best_k = grid_search_knn(X_train, y_train)

    # --- Variant A: class_weight ----------------------------------------
    cw_results = []
    cw_pipes = make_pipelines(best_k)
    for name, pipe in cw_pipes.items():
        cw_results.append(evaluate(pipe, name, X_train, X_test, y_train, y_test))
    pd.DataFrame(cw_results).to_csv(OUT_DIR / "model_results.csv", index=False)

    # --- Variant B: SMOTE -----------------------------------------------
    sm_results = []
    sm_pipes = make_smote_pipelines(best_k)
    for name, pipe in sm_pipes.items():
        sm_results.append(evaluate(pipe, name, X_train, X_test, y_train, y_test))
    pd.DataFrame(sm_results).to_csv(OUT_DIR / "model_results_smote.csv", index=False)

    # --- Overall comparison chart ---------------------------------------
    all_df = pd.DataFrame(cw_results + sm_results)
    metric_map = {
        "test_accuracy":  "Accuracy",
        "test_precision": "Precision",
        "test_recall":    "Recall",
        "test_f1":        "F1",
        "test_roc_auc":   "ROC-AUC",
    }
    melt = all_df.melt(
        id_vars="model",
        value_vars=list(metric_map.keys()),
        var_name="metric", value_name="score",
    )
    melt["metric"] = melt["metric"].map(metric_map)
    plt.figure(figsize=(12, 5.5))
    sns.barplot(data=melt, x="metric", y="score", hue="model",
                palette=PALETTE[:6], edgecolor="white", linewidth=1.2)
    plt.ylim(0, 1.08)
    plt.title("Model comparison — class_weight vs SMOTE variants", pad=12)
    plt.ylabel("Score")
    plt.xlabel("")
    plt.legend(loc="lower right", fontsize=9, ncol=2,
               title="Model", title_fontsize=10)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "model_comparison.png")
    plt.close()

    # Feature importance + SHAP on the class_weight Random Forest
    rf_pipe = cw_pipes["RandomForest"]
    imp = rf_feature_importance(rf_pipe, list(X.columns))
    print("[rf] top-10 features:\n" + imp.head(10).to_string(index=False))
    shap_analysis(rf_pipe, X_train, X_test)

    # Persist summary
    summary = dict(
        n_samples=int(len(y)),
        positive_rate=float(y.mean()),
        best_k_knn=best_k,
        features=list(X.columns),
        class_weight_results=cw_results,
        smote_results=sm_results,
    )
    with open(OUT_DIR / "metrics.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"[done] outputs -> {OUT_DIR}")


if __name__ == "__main__":
    main()
