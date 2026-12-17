# MLNN diabetes study

## Reproducing the report

Use Python 3.12.16 in a fresh environment. From this folder, run `python -m pip install -r requirements.txt` before running the analysis. This installs the library versions used to reproduce the report, including XGBoost 3.1.2.

`run_study.py` cleans the MLNN assignment workbook, draws the exploratory figures, and compares a random forest with XGBoost on two stratified splits of the same dataset.

## Folder layout

This is the layout after a run. The `figures` folder and `results_summary.json` are created by the script. The run folder is called `claude`. If you keep a copy of the script from ChatGPT, give it its own folder called `chatgpt` next to `data`, laid out the same way.

```
project/
    README.md
    requirements.txt
    data/
        MLNN_assignment_data_2026A.xlsx
    claude/
        run_study.py
        results_summary.json
        figures/
            01_class_balance.png
            02_histograms_class_medians.png
            03_spearman_lower_triangle.png
            04_positive_rate_glucose_within_bmi.png
            05_actual_vs_predicted.png
            06_rf_tree_count_curves.png
            07_xgb_round_curves.png
            08_tuned_feature_importance.png
```

The script finds the workbook at `../data/MLNN_assignment_data_2026A.xlsx`, relative to its own folder, and writes its outputs next to itself, so it works from either run folder.

## Setup

Tested with Python 3.12.

```
pip install -r requirements.txt
```

## Run

From the `claude` folder:

```
python run_study.py
```

It runs on one thread and takes about 95 seconds.

## What it does

Part 1, data and exploration

1. Recovers 722 text cells (quoted numbers, comma decimals, unit suffixes, the word "zero", text outcome labels), keeps the 157 genuine missing entries as NaN, and removes duplicates to leave 768 rows. The script asserts all three numbers and stops if they change.
2. For plots only, treats zeros in glucose, blood pressure, skin thickness, insulin and BMI, and ages outside 18 to 100, as missing.
3. Saves four greyscale 300 DPI figures: class counts and shares with the majority line, histograms with class medians, a lower triangle Spearman matrix, and positive rates for glucose bands within BMI bands.

Part 2, forest and booster comparison

1. Draws two stratified splits from the same 768 row dataset, 76/24 and 62/38, both with seed 503. Each split is made directly from the full dataset, so the two splits are not independent of each other: their test sets can overlap. With this seed the overlap is complete, because the 185 test rows of the 76/24 split are all inside the 292 test rows of the 62/38 split. Within each split the training and test rows never overlap.
2. Inside every pipeline: mask the same zeros and ages, add one flag per masked field, impute with IterativeImputer (Ridge, max_iter=20, seed 503 on both the imputer and Ridge), then robust scale.
3. Compares default random forest and XGBoost runs with six fold stratified grid searches (refit on ROC AUC, single threaded, XGBoost with nthread=1 and logloss).
4. Records the scores, confusion counts, importances and masked error summaries in `results_summary.json`.
5. Saves greyscale 300 DPI Actual and Predicted plots, plus curves for random forest tree counts and XGBoost rounds from 1 on a fixed inner holdout.

## Outputs

Figures, all in `claude/figures`:

- `01_class_balance.png`: class counts and shares with the majority line
- `02_histograms_class_medians.png`: feature histograms by class with class medians
- `03_spearman_lower_triangle.png`: Spearman correlations, lower triangle
- `04_positive_rate_glucose_within_bmi.png`: positive rate by glucose band within BMI band
- `05_actual_vs_predicted.png`: confusion matrices for all eight runs
- `06_rf_tree_count_curves.png`: random forest curves on the inner holdout
- `07_xgb_round_curves.png`: XGBoost curves on the inner holdout
- `08_tuned_feature_importance.png`: feature importance for the tuned fits at both splits

Results, in `claude`:

- `results_summary.json`: metadata, scores, confusion counts, importances, masked error summaries and curve summaries

## Notes

- Because the two test sets overlap, treat the 76/24 and 62/38 scores as two views of the same data, not as two independent estimates.
- The inner holdout is cut once from each outer training set. The outer test set is never used for tuning or for the curves.
- Importances are the random forest impurity decrease and the XGBoost gain for the 14 model inputs.
- The masked error summaries split test set errors by whether each field was masked or missing.