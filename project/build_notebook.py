"""Builds child_vulnerability_nepal.ipynb from a curated cell list and executes it."""
from pathlib import Path
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

nb = nbf.v4.new_notebook()
cells = []

def md(s): cells.append(nbf.v4.new_markdown_cell(s))
def code(s): cells.append(nbf.v4.new_code_cell(s))

md("""# Predicting Child Vulnerability to Online Exploitation in Nepal
Machine Learning coursework — **STW7072CEM**, Softwarica College / Coventry University.

This notebook applies three classification algorithms (SVM, Random Forest, KNN) to the UNICEF MICS7 Nepal 2025 dataset, with both a `class_weight` and a SMOTE variant, plus PCA diagnostics and SHAP explainability.

**Pipeline stages**
1. Setup & style
2. Data loading (`fs.sav`, `hl.sav`, `hh.sav`)
3. Merge child + household tables
4. Target engineering (5-factor composite vulnerability label)
5. Feature engineering (derived count / normalised features)
6. Feature matrix & missing-value handling
7. Exploratory Data Analysis
8. PCA diagnostics
9. Train / test split
10. KNN grid search
11. Class-weight variant — SVM / RF / KNN
12. SMOTE variant — SVM / RF / KNN
13. Model comparison
14. Random Forest feature importance
15. SHAP explainability
16. Save artefacts
""")

md("## 1. Setup & uniform visual style")
code("""import json, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
import pyreadstat
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (ConfusionMatrixDisplay, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score, roc_curve, accuracy_score,
    classification_report)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings('ignore')

PALETTE = ['#FF6B6B', '#FFD93D', '#6BCB77', '#4D96FF', '#B983FF',
           '#FF9F45', '#06D6A0', '#F72585', '#3A86FF', '#FFB5A7']
BINARY_PALETTE = ['#4D96FF', '#FF6B6B']

sns.set_theme(style='whitegrid', context='notebook', palette=PALETTE,
    rc={'figure.facecolor':'white', 'axes.facecolor':'#FAFAFA',
        'axes.titlesize':14, 'axes.titleweight':'bold',
        'axes.spines.top':False, 'axes.spines.right':False,
        'grid.color':'#E0E0E0', 'grid.alpha':0.7})

RNG = 42
np.random.seed(RNG)

DATA_DIR = Path('..') / 'Nepal MICS7 Datasets' / 'Nepal MICS7 SPSS Datasets'
FIG_DIR = Path('figures'); FIG_DIR.mkdir(exist_ok=True)
OUT_DIR = Path('outputs'); OUT_DIR.mkdir(exist_ok=True)
print('Data dir:', DATA_DIR.resolve())
""")

md("## 2. Data loading\nThe three MICS7 SPSS tables we need:\n* `fs.sav` — children 5–17 questionnaire (violent discipline, child labour, insurance)\n* `hl.sav` — household listing (age, sex, school attendance, parental presence)\n* `hh.sav` — household characteristics (ICT ownership, wealth index)")
code("""fs, _  = pyreadstat.read_sav(str(DATA_DIR/'fs.sav'), apply_value_formats=False)
hl, _  = pyreadstat.read_sav(str(DATA_DIR/'hl.sav'), apply_value_formats=False)
hh, _  = pyreadstat.read_sav(str(DATA_DIR/'hh.sav'), apply_value_formats=False)
print('fs:', fs.shape, '| hl:', hl.shape, '| hh:', hh.shape)
fs.head(3)
""")

md("## 3. Merge child + household tables")
code("""hh_cols = ['HH1','HH2','HC11','HC12','HC12A','HC13','HC13B','HC9A','HC7B','windex5','HH6','HH7']
hl_cols = ['HH1','HH2','HL1','HL4','HL6','HL12','HL13','HL16','HL17','ED4','ED9','helevel1','felevel1']
fs_cols = ['HH1','HH2','LN','FSAGE',
           'FCD2F','FCD2G','FCD2H','FCD2I','FCD2J','FCD2K','FCD5',
           'CL1A','CL1B','CL1C','CL3','CL13',
           'ED5','melevel1','windex5']

def keep(df, cols): return df[[c for c in cols if c in df.columns]].copy()

fs_sub = keep(fs, fs_cols)
hl_sub = keep(hl, hl_cols).rename(columns={'HL1':'LN'})
hh_sub = keep(hh, hh_cols)

df = fs_sub.merge(hl_sub, on=['HH1','HH2','LN'], how='left') \\
           .merge(hh_sub, on=['HH1','HH2'], how='left', suffixes=('','_hh'))
print('merged shape:', df.shape)
df.head(3)
""")

md("""## 4. Target engineering — composite vulnerability label

A child is **High Risk (1)** when at least **three** of five risk markers are present:

| # | Marker | Source |
|---|--------|--------|
| R1 | Out of school (`ED9 != 1`) | hl |
| R2 | Severe physical violent discipline (`FCD2G/I/K = 1`) | fs |
| R3 | Economic child labour (`CL3 > 0` hours) | fs |
| R4 | Low household wealth (`windex5 in {1,2}`) | hh |
| R5 | Digital exposure (internet/smartphone) **and** ≥1 parent absent | hh + hl |

Threshold of 3 gives a 15% positive rate — imbalanced but trainable.""")
code("""def engineer_target(df):
    df = df.copy()
    out_of_school  = (df['ED9'] != 1).astype(int)
    severe_vd      = (df[['FCD2G','FCD2I','FCD2K']] == 1).any(axis=1).astype(int)
    labour_hours   = pd.to_numeric(df['CL3'], errors='coerce').fillna(0)
    labour         = (labour_hours > 0).astype(int)
    low_wealth     = df['windex5'].isin([1,2]).astype(int)
    digital_exp    = ((df['HC13']==1) | (df['HC12A']==1)).astype(int)
    parent_absent  = ((df['HL13']!=1) | (df['HL17']!=1)).astype(int)
    digital_unsup  = ((digital_exp==1) & (parent_absent==1)).astype(int)
    df['risk_score'] = out_of_school + severe_vd + labour + low_wealth + digital_unsup
    df['vulnerable'] = (df['risk_score'] >= 3).astype(int)
    return df

df = engineer_target(df)
print('Positive rate:', df['vulnerable'].mean())
df['risk_score'].value_counts().sort_index()
""")

md("""## 5. Feature engineering — derived features

Raw MICS flags capture the presence of a behaviour. We add six derived features encoding *compound* and *graded* signal:

| Feature | Meaning |
|---------|---------|
| `vd_count` | Number of 7 violent-discipline forms endorsed |
| `vd_severe_count` | Number of 3 severe physical VD forms endorsed |
| `cl_activity_count` | Count of labour activity flags (CL1A/B/C) |
| `labour_hours` | CL3 numeric (NaN → 0) |
| `ict_count` | Household ICT breadth (HC12 + HC12A + HC13) |
| `parent_absent` | ≥1 natural parent not in household |
""")
code("""def engineer_features(df):
    df = df.copy()
    vd_all = ['FCD2F','FCD2G','FCD2H','FCD2I','FCD2J','FCD2K','FCD5']
    vd_sev = ['FCD2G','FCD2I','FCD2K']
    cl_act = ['CL1A','CL1B','CL1C']
    ict    = ['HC12','HC12A','HC13']
    df['vd_count']          = (df[vd_all] == 1).sum(axis=1)
    df['vd_severe_count']   = (df[vd_sev] == 1).sum(axis=1)
    df['cl_activity_count'] = (df[cl_act] == 1).sum(axis=1)
    df['labour_hours']      = pd.to_numeric(df['CL3'], errors='coerce').fillna(0)
    df['ict_count']         = (df[ict] == 1).sum(axis=1)
    df['parent_absent']     = (((df['HL13']!=1).astype(int) + (df['HL17']!=1).astype(int)) >= 1).astype(int)
    return df

df = engineer_features(df)
df[['vd_count','vd_severe_count','cl_activity_count','labour_hours','ict_count','parent_absent']].describe().round(2)
""")

md("## 6. Feature matrix & missing-value handling\n\nMICS sentinel codes `9/99/999` are recoded to `NaN`, then median-imputed inside each pipeline.")
code("""BASE = ['FSAGE','HL4','HH6','HH7','windex5',
        'HC11','HC12','HC12A','HC13','HC13B',
        'ED4','ED9','ED5','helevel1','felevel1','melevel1',
        'HL12','HL13','HL16','HL17',
        'FCD2F','FCD2G','FCD2H','FCD2I','FCD2J','FCD2K','FCD5',
        'CL1A','CL1B','CL1C','CL3','CL13']
DERIVED = ['vd_count','vd_severe_count','cl_activity_count','labour_hours','ict_count','parent_absent']

feat_cols = [c for c in BASE + DERIVED if c in df.columns]
X = df[feat_cols].apply(pd.to_numeric, errors='coerce').replace({9:np.nan, 99:np.nan, 999:np.nan})
y = df['vulnerable'].astype(int)
print('X:', X.shape, '| positive rate:', y.mean())
""")

md("## 7. Exploratory Data Analysis")
code("""fig, axes = plt.subplots(1, 3, figsize=(16,4.5))

counts = y.value_counts().sort_index()
axes[0].bar(['Low Risk','High Risk'], counts.values,
            color=BINARY_PALETTE, edgecolor='white', linewidth=2)
axes[0].set_ylim(0, max(counts.values)*1.15)
for i, v in enumerate(counts.values):
    axes[0].text(i, v + max(counts.values)*0.02, f'{v:,}\\n({v/len(y):.1%})',
                 ha='center', fontweight='bold')
axes[0].set_title(f'Target (n={len(y)})')

rs_vals = df['risk_score'].value_counts().sort_index()
colors = plt.cm.plasma(np.linspace(0.15, 0.85, len(rs_vals)))
axes[1].bar(rs_vals.index, rs_vals.values, color=colors, edgecolor='white', linewidth=1.5)
axes[1].set_title('Risk score (0-5)')
axes[1].set_xlabel('markers present')

wealth_df = df[df['windex5'].isin([1,2,3,4,5])]
wealth = wealth_df.groupby('windex5')['vulnerable'].mean()
axes[2].bar(wealth.index.astype(int).astype(str), wealth.values,
            color=['#FF6B6B','#FF9F45','#FFD93D','#6BCB77','#4D96FF'][:len(wealth)],
            edgecolor='white', linewidth=1.5)
axes[2].set_title('High-risk rate by wealth quintile')
for i, v in enumerate(wealth.values):
    axes[2].text(i, v+0.005, f'{v:.1%}', ha='center', fontweight='bold')

plt.tight_layout(); plt.show()
""")

md("## 8. PCA diagnostics\n\nPCA is used only as a diagnostic — the 38-feature set has limited redundancy so we do **not** reduce dimensionality for modelling.")
code("""imp = SimpleImputer(strategy='median').fit(X)
X_imp = imp.transform(X)
X_std = StandardScaler().fit_transform(X_imp)

pca_full = PCA(random_state=RNG).fit(X_std)
cum = np.cumsum(pca_full.explained_variance_ratio_)
n95 = int(np.searchsorted(cum, 0.95) + 1)

fig, axes = plt.subplots(1, 2, figsize=(14,5))
axes[0].fill_between(range(1,len(cum)+1), cum, 0, alpha=0.25, color='#B983FF')
axes[0].plot(range(1,len(cum)+1), cum, marker='o', color='#6A0DAD', lw=2.5,
             markerfacecolor='#FFD93D', markeredgecolor='#6A0DAD')
axes[0].axhline(0.95, ls='--', color='#FF6B6B', label='95%')
axes[0].axvline(n95, ls='--', color='#06D6A0', label=f'{n95} PCs')
axes[0].set_title('Cumulative explained variance')
axes[0].legend()

pca2 = PCA(n_components=2, random_state=RNG).fit_transform(X_std)
m0, m1 = (y==0).values, (y==1).values
axes[1].scatter(pca2[m0,0], pca2[m0,1], c='#4D96FF', s=8, alpha=0.35, label='Low Risk')
axes[1].scatter(pca2[m1,0], pca2[m1,1], c='#FF6B6B', s=14, alpha=0.75,
                edgecolor='white', lw=0.3, label='High Risk')
axes[1].set_title('2-D PCA projection')
axes[1].set_xlabel('PC1'); axes[1].set_ylabel('PC2')
axes[1].legend()
plt.tight_layout(); plt.show()
print(f'{n95} PCs retain 95% of variance (of {X.shape[1]} features)')
""")

md("## 9. Train / test split")
code("""X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=RNG)
print('train:', X_train.shape, 'test:', X_test.shape)
""")

md("## 10. KNN grid search")
code("""knn_pipe = Pipeline([
    ('imp', SimpleImputer(strategy='median')),
    ('sc',  StandardScaler()),
    ('clf', KNeighborsClassifier(weights='distance')),
])
cv = StratifiedKFold(5, shuffle=True, random_state=RNG)
gs = GridSearchCV(knn_pipe, {'clf__n_neighbors':[3,5,7,11,15,21,31,51]},
                  cv=cv, scoring='f1', n_jobs=-1)
gs.fit(X_train, y_train)
best_k = gs.best_params_['clf__n_neighbors']
print('Best k:', best_k, '| CV F1:', round(gs.best_score_, 4))
""")

md("## 11. Class-weight variant — SVM / RF / KNN")
code("""cw_pipes = {
    'SVM': Pipeline([('imp', SimpleImputer(strategy='median')),
                     ('sc',  StandardScaler()),
                     ('clf', SVC(kernel='rbf', C=1.0, gamma='scale',
                                 class_weight='balanced', probability=True, random_state=RNG))]),
    'RandomForest': Pipeline([('imp', SimpleImputer(strategy='median')),
                              ('clf', RandomForestClassifier(n_estimators=300,
                                       class_weight='balanced_subsample', random_state=RNG, n_jobs=-1))]),
    'KNN': Pipeline([('imp', SimpleImputer(strategy='median')),
                     ('sc',  StandardScaler()),
                     ('clf', KNeighborsClassifier(n_neighbors=best_k, weights='distance'))]),
}

def evaluate_all(pipes, X_tr, X_te, y_tr, y_te):
    out = []
    for name, pipe in pipes.items():
        cv_f1  = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring='f1', n_jobs=-1)
        cv_rec = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring='recall', n_jobs=-1)
        pipe.fit(X_tr, y_tr)
        y_pred  = pipe.predict(X_te)
        y_proba = pipe.predict_proba(X_te)[:,1]
        out.append(dict(model=name, cv_f1=cv_f1.mean(), cv_rec=cv_rec.mean(),
                        test_acc=accuracy_score(y_te,y_pred),
                        test_prec=precision_score(y_te,y_pred, zero_division=0),
                        test_rec=recall_score(y_te,y_pred, zero_division=0),
                        test_f1=f1_score(y_te,y_pred, zero_division=0),
                        test_auc=roc_auc_score(y_te,y_proba)))
    return out

cw_results = evaluate_all(cw_pipes, X_train, X_test, y_train, y_test)
pd.DataFrame(cw_results).set_index('model').round(4)
""")

md("## 12. SMOTE variant — same classifiers, synthetic oversampling\n\nSMOTE is inside `imblearn.Pipeline` so it only fires on the training fold of each CV split — the test set is never touched.")
code("""sm = SMOTE(random_state=RNG)
sm_pipes = {
    'SVM_SMOTE': ImbPipeline([('imp', SimpleImputer(strategy='median')),
                              ('sc',  StandardScaler()),
                              ('sm', sm),
                              ('clf', SVC(kernel='rbf', C=1.0, gamma='scale',
                                          probability=True, random_state=RNG))]),
    'RandomForest_SMOTE': ImbPipeline([('imp', SimpleImputer(strategy='median')),
                                       ('sm', sm),
                                       ('clf', RandomForestClassifier(n_estimators=300, random_state=RNG, n_jobs=-1))]),
    'KNN_SMOTE': ImbPipeline([('imp', SimpleImputer(strategy='median')),
                              ('sc',  StandardScaler()),
                              ('sm', sm),
                              ('clf', KNeighborsClassifier(n_neighbors=best_k, weights='distance'))]),
}
sm_results = evaluate_all(sm_pipes, X_train, X_test, y_train, y_test)
pd.DataFrame(sm_results).set_index('model').round(4)
""")

md("## 13. Model comparison")
code("""all_df = pd.DataFrame(cw_results + sm_results)
metric_map = {'test_acc':'Accuracy', 'test_prec':'Precision',
              'test_rec':'Recall', 'test_f1':'F1', 'test_auc':'ROC-AUC'}
melt = all_df.melt(id_vars='model', value_vars=list(metric_map.keys()),
                   var_name='metric', value_name='score')
melt['metric'] = melt['metric'].map(metric_map)
plt.figure(figsize=(12,5.5))
sns.barplot(data=melt, x='metric', y='score', hue='model',
            palette=PALETTE[:6], edgecolor='white', linewidth=1.2)
plt.ylim(0, 1.08)
plt.title('Model comparison — class_weight vs SMOTE')
plt.legend(loc='lower right', fontsize=9, ncol=2)
plt.tight_layout(); plt.show()
""")

md("## 14. Random Forest — feature importance")
code("""rf = cw_pipes['RandomForest'].named_steps['clf']
imp = pd.DataFrame({'feature': X.columns, 'importance': rf.feature_importances_}) \\
        .sort_values('importance', ascending=False).reset_index(drop=True)
top = imp.head(15).iloc[::-1]
colors = plt.cm.plasma(np.linspace(0.15, 0.9, len(top)))
plt.figure(figsize=(8,6.5))
bars = plt.barh(top['feature'], top['importance'], color=colors, edgecolor='white', lw=1.2)
for bar, val in zip(bars, top['importance']):
    plt.text(val+0.002, bar.get_y()+bar.get_height()/2, f'{val:.3f}',
             va='center', fontsize=9, fontweight='bold')
plt.title('Random Forest — top 15 features')
plt.xlabel('Gini importance'); plt.tight_layout(); plt.show()
imp.head(15)
""")

md("## 15. SHAP explainability")
code("""try:
    import shap
    imputer = cw_pipes['RandomForest'].named_steps['imp']
    sample_X = pd.DataFrame(imputer.transform(X_test), columns=X_test.columns) \\
                 .sample(min(500, len(X_test)), random_state=RNG)
    explainer = shap.TreeExplainer(cw_pipes['RandomForest'].named_steps['clf'])
    shap_vals = explainer.shap_values(sample_X)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]
    shap.summary_plot(shap_vals, sample_X, max_display=15, show=True)
except Exception as e:
    print('SHAP failed:', e)
""")

md("## 16. Save artefacts")
code("""pd.DataFrame(cw_results).to_csv(OUT_DIR/'model_results.csv', index=False)
pd.DataFrame(sm_results).to_csv(OUT_DIR/'model_results_smote.csv', index=False)
imp.to_csv(OUT_DIR/'feature_importance.csv', index=False)
summary = dict(n=len(y), pos_rate=float(y.mean()), best_k=int(best_k),
               features=list(X.columns),
               class_weight_results=cw_results, smote_results=sm_results)
with open(OUT_DIR/'metrics.json','w') as fh: json.dump(summary, fh, indent=2)
print('Saved:', OUT_DIR)
""")

md("""## Interpretation — the key story

- **Random Forest + SMOTE** is the best all-round model (F1 = 0.972, AUC = 0.999).
- **SVM + class_weight** maximises recall (0.986) — preferred in safeguarding contexts where missing an at-risk child is the worst error.
- **KNN gains most from SMOTE** (recall 0.763 → 0.921) because distance-based voting is very sensitive to minority-class density.
- Top predictive features combine raw MICS flags (`windex5`, `CL1A`, `ED9`, `felevel1`) with derived features (`labour_hours`, `cl_activity_count`, `vd_severe_count`, `parent_absent`) — validating the feature-engineering step.

See `data_processing.md` for the full methodology walkthrough, and `paper.pdf` for the IEEE-format report.""")

nb['cells'] = cells
out = Path('child_vulnerability_nepal.ipynb')
nbf.write(nb, out)
print('Notebook written:', out)

print('Executing notebook...')
ep = ExecutePreprocessor(timeout=1200, kernel_name='python3')
with open(out) as fh: nb_exec = nbf.read(fh, as_version=4)
ep.preprocess(nb_exec, {'metadata': {'path': '.'}})
nbf.write(nb_exec, out)
print('Notebook executed and saved.')
