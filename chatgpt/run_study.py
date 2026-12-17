from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "../data/MLNN_assignment_data_2026A.xlsx"
FIGURES = ROOT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)


# The first worksheet row is a title; row two contains the actual headers.
raw = pd.read_excel(DATA, sheet_name="Data", header=1)
raw.columns = [
    "pregnancies", "glucose", "pressure", "skin_thickness",
    "insulin", "bmi", "pedigree", "age", "outcome",
]

missing_tokens = {"", "?", "missing", "-999", "nan", "none"}
outcomes = {
    "positive": 1, "pos": 1, "yes": 1, "true": 1,
    "negative": 0, "neg": 0, "no": 0, "false": 0,
}
repairs = 0


def clean_value(value):
    global repairs
    if pd.isna(value):
        return np.nan
    if not isinstance(value, str):
        return value

    text = value.strip().lower().strip("\"'").strip()
    if text in missing_tokens:
        return np.nan

    repairs += 1
    if text in outcomes:
        return outcomes[text]

    text = text.replace(",", ".")
    text = re.sub(r"\s*(mg/dl|mmhg|kg/m2)\s*$", "", text).strip()
    if text == "zero":
        return 0
    return pd.to_numeric(text, errors="raise")


clean = (
    raw.map(clean_value)
    if hasattr(raw, "map")
    else raw.applymap(clean_value)
)
clean = clean.apply(pd.to_numeric, errors="raise")

missing = int(clean.isna().sum().sum())
repeats = int(raw.duplicated().sum())

# Drop exact original-row repeats.
clean = clean.loc[~raw.duplicated()].reset_index(drop=True)

print(f"Text repairs: {repairs}; missing values before deduplication: {missing}")
print(f"Exact repeated rows: {repeats}; rows after dropping repeats: {len(clean)}")
assert (repairs, missing, repeats, len(clean)) == (722, 157, 8, 768)

# Keep plotting-specific exclusions separate from the cleaned analytical data.
plot = clean.copy()
zero_columns = ["glucose", "pressure", "skin_thickness", "insulin", "bmi"]
plot[zero_columns] = plot[zero_columns].mask(plot[zero_columns].eq(0))
plot["age"] = plot["age"].where(plot["age"].between(18, 100))

sns.set_theme(style="whitegrid", palette="Greys")
plt.rcParams.update({
    "figure.dpi": 100,
    "savefig.dpi": 300,
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Class counts, proportions of observed outcomes, and majority-class baseline.
counts = plot["outcome"].value_counts().reindex([0, 1], fill_value=0)
total = int(counts.sum())
fig, ax = plt.subplots(figsize=(7, 3.2))
bars = ax.barh(
    ["Negative (0)", "Positive (1)"],
    counts.values,
    color=["0.35", "0.68"],
    edgecolor="0.2",
)
majority = counts.max()
ax.axvline(
    majority, color="0.15", linestyle="--", linewidth=1,
    label=f"Majority class: {majority / total:.1%}",
)
for bar, count in zip(bars, counts):
    ax.text(
        count + total * 0.012,
        bar.get_y() + bar.get_height() / 2,
        f"{count} ({count / total:.1%})",
        va="center",
    )
ax.set(
    xlabel="Number of observations",
    title="Outcome distribution",
    xlim=(0, total * 1.03),
)
ax.legend(frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(FIGURES / "class_distribution.png")
plt.close(fig)

# Comparable histograms by outcome; dashed lines show group medians.
features = [
    "pregnancies", "glucose", "pressure", "skin_thickness",
    "insulin", "bmi", "pedigree", "age",
]
fig, axes = plt.subplots(4, 2, figsize=(10, 12))
for ax, col in zip(axes.flat, features):
    values = plot[col].dropna()
    edges = np.histogram_bin_edges(values, bins="auto")
    for outcome, label, shade in [
        (0, "Negative", "0.35"),
        (1, "Positive", "0.70"),
    ]:
        series = plot.loc[plot.outcome.eq(outcome), col].dropna()
        ax.hist(series, bins=edges, color=shade, alpha=0.65, label=label)
        ax.axvline(
            series.median(), color=shade, linestyle="--", linewidth=1.6
        )
    ax.set(title=col.replace("_", " ").title(), ylabel="Count")

handles, labels = axes.flat[0].get_legend_handles_labels()
fig.legend(
    handles, labels, loc="upper center", ncol=2, frameon=False,
    title="Outcome (dashed lines = medians)",
)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(FIGURES / "outcome_histograms.png")
plt.close(fig)

# Pairwise-complete Spearman correlations, lower triangle including diagonal.
corr = plot.corr(method="spearman")
fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(
    corr,
    mask=np.triu(np.ones_like(corr, dtype=bool), k=1),
    cmap="Greys",
    vmin=-1,
    vmax=1,
    center=0,
    annot=True,
    fmt=".2f",
    square=True,
    linewidths=0.4,
    linecolor="white",
    cbar_kws={"label": "Spearman correlation"},
    ax=ax,
)
ax.set_title("Spearman correlations (pairwise complete)")
fig.tight_layout()
fig.savefig(FIGURES / "spearman_heatmap.png")
plt.close(fig)

# Diabetes prevalence within each BMI and glucose combination.
bmi_bins = [0, 18.5, 25, 30, np.inf]
glucose_bins = [0, 100, 126, np.inf]
bmi_labels = ["<18.5", "18.5-<25", "25-<30", ">=30"]
glucose_labels = ["<100", "100-<126", ">=126"]

plot["bmi_band"] = pd.cut(
    plot["bmi"], bmi_bins, labels=bmi_labels, right=False
)
plot["glucose_band"] = pd.cut(
    plot["glucose"], glucose_bins, labels=glucose_labels, right=False
)

# The mean of a 0/1 outcome is the proportion with diabetes.
# Missing outcomes are excluded from each group's denominator.
grouped = plot.groupby(
    ["bmi_band", "glucose_band"], observed=False
)["outcome"].agg(["sum", "count"])

percent = (
    (100 * grouped["sum"] / grouped["count"].replace(0, np.nan))
    .unstack("glucose_band")
    .reindex(index=bmi_labels, columns=glucose_labels)
)
denominators = (
    grouped["count"]
    .unstack("glucose_band")
    .reindex(index=bmi_labels, columns=glucose_labels, fill_value=0)
)

fig, ax = plt.subplots(figsize=(9, 5))
x = np.arange(len(bmi_labels))
width = 0.25

for i, (label, shade) in enumerate(
    zip(glucose_labels, ["0.25", "0.52", "0.78"])
):
    values = percent[label].to_numpy(dtype=float)
    bars = ax.bar(
        x + (i - 1) * width,
        values,
        width,
        color=shade,
        edgecolor="0.2",
        label=label,
    )
    for bar, value, n in zip(bars, values, denominators[label]):
        if np.isfinite(value):
            ax.annotate(
                f"{value:.1f}%\n(n={int(n)})",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

ax.set_xticks(x, bmi_labels)
ax.set(
    xlabel="BMI band (kg/m2)",
    ylabel="Diabetes prevalence (%)",
    title="Diabetes prevalence by BMI and glucose band",
    ylim=(0, 115),
)
ax.legend(title="Glucose (mg/dL)", frameon=False)
fig.tight_layout()
fig.savefig(FIGURES / "glucose_by_bmi.png", dpi=300)
plt.close(fig)

print("Figures saved to figures/")

# ---- Modelling ---------------------------------------------------------------
import json
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier

SEED = 503
PREDICTORS = features


class MedicalMasksAndFlags(BaseEstimator, TransformerMixin):
    """Apply medical masks and append a missingness flag for each predictor."""

    def fit(self, X, y=None):
        self.columns_ = list(X.columns)
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=self.columns_).copy()
        cols = ["glucose", "pressure", "skin_thickness", "insulin", "bmi"]
        X[cols] = X[cols].mask(X[cols].eq(0))
        X["age"] = X["age"].where(X["age"].between(18, 100))

        flags = X.isna().astype(float)
        flags.columns = [f"{c}_missing" for c in self.columns_]
        return pd.concat([X, flags], axis=1)


def pipeline(model):
    return Pipeline([
        ("medical_masks_and_flags", MedicalMasksAndFlags()),
        (
            "imputer",
            IterativeImputer(
                estimator=Ridge(random_state=SEED),
                max_iter=20,
                random_state=SEED,
                keep_empty_features=True,
            ),
        ),
        ("scaler", RobustScaler()),
        ("model", model),
    ])


def model_specs():
    return {
        "RF": (
            RandomForestClassifier(random_state=SEED, n_jobs=1),
            {
                "model__n_estimators": [100, 200],
                "model__max_depth": [None, 5],
            },
        ),
        "XGB": (
            XGBClassifier(
                random_state=SEED,
                n_jobs=1,
                nthread=1,
                eval_metric="logloss",
            ),
            {
                "model__n_estimators": [100, 200],
                "model__max_depth": [3, 5],
            },
        ),
    }


def score_predictions(y, pred, probability):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall_sensitivity": recall_score(y, pred, zero_division=0),
        "specificity": float(tn / (tn + fp)) if tn + fp else None,
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, probability),
        "average_precision": average_precision_score(y, probability),
        "mcc": matthews_corrcoef(y, pred),
        "log_loss": log_loss(y, probability, labels=[0, 1]),
        "confusion_counts": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def error_means(X_test, y_test, pred):
    masked = X_test.copy()
    cols = ["glucose", "pressure", "skin_thickness", "insulin", "bmi"]
    masked[cols] = masked[cols].mask(masked[cols].eq(0))
    masked["age"] = masked["age"].where(masked["age"].between(18, 100))

    result = {}
    for label, selector in {
        "false_positives": (y_test.to_numpy() == 0) & (pred == 1),
        "false_negatives": (y_test.to_numpy() == 1) & (pred == 0),
    }.items():
        subset = masked.loc[selector]
        result[label] = {
            "count": len(subset),
            "feature_means": {
                k: (None if pd.isna(v) else float(v))
                for k, v in subset.mean().items()
            },
        }
    return result


def save_model_charts(estimator, y, pred, tag):
    model = estimator.named_steps["model"]
    names = PREDICTORS + [f"{c}_missing" for c in PREDICTORS]
    importance = pd.Series(model.feature_importances_, index=names).sort_values()

    fig, ax = plt.subplots(figsize=(8, 6))
    importance.plot.barh(ax=ax, color="0.5", edgecolor="0.2")
    ax.set(xlabel="Model feature importance", title=f"{tag}: feature importance")
    fig.tight_layout()
    fig.savefig(FIGURES / f"{tag}_importance.png")
    plt.close(fig)

    matrix = confusion_matrix(y, pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.8, 4))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Greys",
        cbar=False,
        xticklabels=[0, 1],
        yticklabels=[0, 1],
        ax=ax,
    )
    ax.set(xlabel="Predicted", ylabel="Actual", title=f"{tag}: test predictions")
    fig.tight_layout()
    fig.savefig(FIGURES / f"{tag}_actual_predicted.png")
    plt.close(fig)


def save_learning_curves(X_train, y_train, selected, tag):
    # Fixed stratified split entirely within the outer training partition.
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.25,
        stratify=y_train,
        random_state=SEED,
    )
    preprocess = clone(selected[:-1])
    X_fit_p = preprocess.fit_transform(X_fit, y_fit)
    X_val_p = preprocess.transform(X_val)

    model = clone(selected.named_steps["model"])
    model.fit(X_fit_p, y_fit)
    rounds = np.arange(1, model.n_estimators + 1)
    train_scores, val_scores = [], []

    if isinstance(model, RandomForestClassifier):
        train_sum = np.zeros(len(y_fit))
        val_sum = np.zeros(len(y_val))
        for n, tree in enumerate(model.estimators_, start=1):
            train_sum += tree.predict_proba(X_fit_p)[:, 1]
            val_sum += tree.predict_proba(X_val_p)[:, 1]
            train_scores.append(accuracy_score(y_fit, train_sum / n >= 0.5))
            val_scores.append(accuracy_score(y_val, val_sum / n >= 0.5))
        axis_label = "Number of trees"
    else:
        for n in rounds:
            train_p = model.predict_proba(
                X_fit_p, iteration_range=(0, int(n))
            )[:, 1]
            val_p = model.predict_proba(
                X_val_p, iteration_range=(0, int(n))
            )[:, 1]
            train_scores.append(accuracy_score(y_fit, train_p >= 0.5))
            val_scores.append(accuracy_score(y_val, val_p >= 0.5))
        axis_label = "Boosting rounds"

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(rounds, train_scores, color="0.2", label="Inner training accuracy")
    ax.plot(
        rounds,
        val_scores,
        color="0.55",
        linestyle="--",
        label="Inner validation accuracy",
    )
    ax.set(
        xlabel=axis_label,
        ylabel="Accuracy",
        xlim=(1, len(rounds)),
        ylim=(0, 1.02),
        title=f"{tag}: accuracy by model size",
    )
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / f"{tag}_curve.png")
    plt.close(fig)


# Rows with an unknown target cannot be stratified or scored.
model_data = clean.dropna(subset=["outcome"]).copy()
X = model_data[PREDICTORS]
y = model_data["outcome"].astype(int)

summary = {
    "seed": SEED,
    "cv": "StratifiedKFold(6, shuffle=True, random_state=503)",
    "selection_metric": "f1",
    "partitions": {},
}

for test_fraction in (0.24, 0.38):
    train_fraction = 1 - test_fraction
    partition = f"{round(train_fraction * 100)}_{round(test_fraction * 100)}"
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_fraction,
        stratify=y,
        random_state=SEED,
    )
    part_result = {
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "models": {},
    }

    for name, (base_model, grid) in model_specs().items():
        default = pipeline(clone(base_model))
        default.fit(X_train, y_train)

        cv = StratifiedKFold(n_splits=6, shuffle=True, random_state=SEED)
        search = GridSearchCV(
            pipeline(clone(base_model)),
            grid,
            cv=cv,
            scoring="f1",
            n_jobs=1,
            refit=True,
            error_score="raise",
        )
        search.fit(X_train, y_train)

        for variant, fitted in [
            ("default", default),
            ("tuned", search.best_estimator_),
        ]:
            pred = fitted.predict(X_test)
            prob = fitted.predict_proba(X_test)[:, 1]
            tag = f"{partition}_{name}_{variant}"
            result = {
                "test_scores": score_predictions(y_test, pred, prob),
                "masked_error_feature_means": error_means(X_test, y_test, pred),
            }
            if variant == "tuned":
                result.update(
                    best_params=search.best_params_,
                    best_cv_f1=search.best_score_,
                )
            part_result["models"][f"{name}_{variant}"] = result
            save_model_charts(fitted, y_test, pred, tag)

        save_learning_curves(
            X_train,
            y_train,
            search.best_estimator_,
            f"{partition}_{name}_tuned",
        )
        print(f"Completed {partition} {name}", flush=True)

    summary["partitions"][partition] = part_result

with open(ROOT / "results_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, allow_nan=False)

print("Saved results_summary.json")
