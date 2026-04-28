# Screencast recording script

A short walkthrough video is required by the assignment brief
("a short screencast/video of your code running, or a link to the
screencast/video if it is too large to include"). Aim for **3 to 5
minutes**. The script below is timestamped so you can record it in
one take.

## Recording tools

- **macOS**: `Cmd + Shift + 5` -> "Record Selected Portion" /
  "Record Entire Screen". The shortcut bar lets you also record
  the microphone.
- **QuickTime Player** -> File -> New Screen Recording (also
  records mic).
- Save the file as `screencast.mov` or `screencast.mp4` inside the
  `project/` folder. If the file is over 50 MB, upload it to
  YouTube (unlisted) or Google Drive (anyone with link can view)
  and put the link inside `screencast_link.txt`.

## Pre-flight checklist

```bash
cd /Users/bipinrimal/Downloads/Bidhya/project
source .venv/bin/activate    # if you use a venv, otherwise skip
which python3                # confirm Python 3.10+
pip install -r requirements.txt
ls outputs/                  # should be empty or you can rm the contents
ls figures/                  # same: optional reset for a clean run
```

For a fully fresh demo, delete previous outputs first:

```bash
rm -rf outputs/* figures/*
```

## Recording script (3 to 5 min target)

### 0:00 - 0:30 - Intro

> "Hi, this is a short walkthrough of my Machine Learning
> coursework for STW7072CEM. The project predicts child
> vulnerability to online exploitation in Nepal using the UNICEF
> MICS7 2025 dataset and three classifiers: SVM, Random Forest,
> and KNN."

(Show the project folder in Finder / VS Code.)

### 0:30 - 1:00 - Project layout

Open VS Code on the project folder. Quickly point to:

- `pipeline.py` (the end-to-end script)
- `paper.tex` and `paper.pdf` (the report)
- `proposal.pdf` (the one-page plan)
- `figures/` (all visualisations)
- `outputs/` (machine-readable results)
- `child_vulnerability_nepal.ipynb` (executed notebook)

> "The pipeline is fully reproducible from a single script."

### 1:00 - 2:30 - Run the pipeline

In a terminal (visible on screen):

```bash
python3 pipeline.py
```

Narrate the stages as the log scrolls:

> "It loads the three SPSS tables, merges them at the child level,
> engineers the composite vulnerability target (positive rate
> roughly 15 percent), runs PCA as a diagnostic, fits SVM, RF, and
> KNN under both class-weight and SMOTE balancing, evaluates with
> 5-fold CV plus a held-out 25 percent test set, and ends with
> SHAP explainability."

Wait for the script to finish (around 2-4 minutes on an M-series
laptop). The final lines should look like:

```
[shap] summary saved
```

### 2:30 - 3:30 - Inspect results

Open three things side by side:

1. `outputs/metrics.json` - point to the
   `RandomForest_SMOTE` block: F1 0.972, AUC 0.999.
2. `figures/model_comparison.png` - point to recall and F1 bars.
3. `figures/shap_summary.png` - explain that wealth, labour
   hours, severe physical punishment, and parental absence
   dominate.

> "These align with the child-protection literature, which gives
> us some confidence that the model is learning real structure
> rather than dataset artefacts."

### 3:30 - 4:30 - Open the paper

Open `paper.pdf`. Quickly scroll through:

- Abstract
- Lit-review comparison table (Table I)
- Results table (Table III)
- SHAP figure
- Ethics section
- Appendix tables (CV per fold, confusion-matrix counts, top-20
  feature importances, environment versions)

### 4:30 - 5:00 - Wrap

> "Everything in this submission, the IEEE paper, the proposal,
> the pipeline, the notebook, the figures, and the appendices, is
> reproducible from a single command. Thanks for watching."

Stop the recording.

## After recording

```bash
ls -lh screencast.mov         # check size
# if over 50 MB:
# upload to YouTube (unlisted) or Google Drive
# echo "https://your-link" > screencast_link.txt
```

Then re-zip the submission:

```bash
cd /Users/bipinrimal/Downloads/Bidhya
# replace NAME and ID with your real values
zip -r NAME_studentID.zip project/ "Nepal MICS7 Datasets/" -x "*/.venv/*" -x "*/__pycache__/*" -x "*/.DS_Store"
```
