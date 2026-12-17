# Diabetes study

## Reproducing the report

Use Python 3.12.16 in a fresh environment. From this folder, run `python -m pip install -r requirements.txt` before running the analysis. This installs the library versions used to reproduce the report, including XGBoost 3.1.2.

Place the workbook at `../data/MLNN_assignment_data_2026A.xlsx` relative to
this directory. Install Python dependencies from this directory:

```sh
python -m pip install -r requirements.txt
```

Run the study from this directory:

```sh
python run_study.py
```

The script checks the cleaning totals, creates 300 DPI grey-scale plots in
`figures/`, and writes `results_summary.json` next to the script. It compares
default and six-fold F1-tuned random forest and XGBoost models on stratified
76/24 and 62/38 partitions using seed 503. The model-size curves show accuracy
on a fixed validation split within each training partition. Feature means for
prediction errors use the medical masks and exclude missing values.
