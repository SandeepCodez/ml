"""run_study.py - Part 1: data recovery, de-duplication and greyscale EDA figures.

Layout assumed:  <root>/data/MLNN_assignment_data_2026A.xlsx
                 <root>/<this script's folder>/run_study.py
                 <this script's folder>/figures/   (created automatically)
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Paths and constants
# --------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / ".." / "data" / "MLNN_assignment_data_2026A.xlsx"
FIG_DIR = HERE / "figures"
DPI = 300

EXPECTED_RECOVERED = 722
EXPECTED_MISSING = 157
EXPECTED_ROWS = 768

COLUMNS = [
    "pregnancies", "glucose", "blood_pressure", "skin_thickness",
    "insulin", "bmi", "dpf", "age", "outcome",
]
FEATURES = COLUMNS[:-1]
CLINICAL_ZERO_AS_MISSING = ["glucose", "blood_pressure", "skin_thickness", "insulin", "bmi"]
AGE_RANGE = (18, 100)

LABELS = {
    "pregnancies": "Pregnancies (count)",
    "glucose": "Glucose (mg/dL)",
    "blood_pressure": "Blood pressure (mmHg)",
    "skin_thickness": "Skin thickness (mm)",
    "insulin": "Insulin (mu U/ml)",
    "bmi": "BMI (kg/m$^2$)",
    "dpf": "Diabetes pedigree function",
    "age": "Age (years)",
    "outcome": "Outcome",
}
CLASS_NAMES = {0: "Negative (0)", 1: "Positive (1)"}

# Greyscale ink: light fill for class 0, dark fill for class 1
G_LIGHT, G_MID, G_DARK, G_INK, G_GRID = "0.80", "0.55", "0.25", "0.10", "0.88"

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": DPI, "savefig.facecolor": "white",
    "font.size": 9, "axes.edgecolor": "0.35", "axes.labelcolor": G_INK,
    "axes.titlesize": 10, "axes.titleweight": "bold", "xtick.color": G_INK,
    "ytick.color": G_INK, "axes.spines.top": False, "axes.spines.right": False,
    "hatch.linewidth": 0.8,
})

# --------------------------------------------------------------------------
# 1. Cell recovery
# --------------------------------------------------------------------------
MISSING_TOKENS = {"", "?", "missing", "n/a", "na", "none", "null", "-999"}
NUMBER_RE = re.compile(r"^(-?\d+(?:[.,]\d+)?)\s*(?:mg/dl|mmhg|kg/m2|kg/m²)?$", re.I)
OUTCOME_WORDS = {
    "0": 0, "false": 0, "negative": 0, "neg": 0, "no": 0,
    "1": 1, "true": 1, "positive": 1, "pos": 1, "yes": 1,
}


def parse_cell(value, is_outcome: bool):
    """Return (parsed_value, kind) with kind in {'native', 'recovered', 'missing'}."""
    if not isinstance(value, str):
        if value == -999:                       # numeric sentinel, if any
            return np.nan, "missing"
        return float(value), "native"
    token = value.strip().strip('"').strip()
    low = token.lower()
    if low in MISSING_TOKENS:
        return np.nan, "missing"
    if is_outcome:
        if low in OUTCOME_WORDS:
            return float(OUTCOME_WORDS[low]), "recovered"
        raise ValueError(f"Unrecognised outcome label: {value!r}")
    if low == "zero":
        return 0.0, "recovered"
    match = NUMBER_RE.match(low)
    if match:
        return float(match.group(1).replace(",", ".")), "recovered"
    raise ValueError(f"Unparseable text cell: {value!r}")


def load_and_clean(path: Path) -> tuple[pd.DataFrame, dict]:
    raw = pd.read_excel(
        path, sheet_name=0, header=None, dtype=object,
        keep_default_na=False, na_filter=False,       # keep 'n/a', 'None', 'null' as text
    )
    raw = raw.loc[~raw.apply(lambda r: all(v == "" for v in r), axis=1)].reset_index(drop=True)
    raw = raw.iloc[1:].reset_index(drop=True)          # first non-empty row is the header
    raw.columns = COLUMNS

    counts = {"native": 0, "recovered": 0, "missing": 0}
    cleaned = {}
    for col in COLUMNS:
        parsed = [parse_cell(v, col == "outcome") for v in raw[col]]
        cleaned[col] = [p[0] for p in parsed]
        for _, kind in parsed:
            counts[kind] += 1
    df = pd.DataFrame(cleaned)
    counts["rows_raw"] = len(df)
    return df, counts


def recover_and_deduplicate(path: Path) -> pd.DataFrame:
    df, counts = load_and_clean(path)
    deduped = df.drop_duplicates(keep="first").reset_index(drop=True)
    print(f"Raw rows              : {counts['rows_raw']}")
    print(f"Text cells recovered  : {counts['recovered']}")
    print(f"Genuine missing cells : {counts['missing']}")
    print(f"Rows after dedup      : {len(deduped)}  ({counts['rows_raw'] - len(deduped)} copies removed)")
    assert counts["recovered"] == EXPECTED_RECOVERED, counts
    assert counts["missing"] == EXPECTED_MISSING, counts
    assert len(deduped) == EXPECTED_ROWS, len(deduped)
    deduped["outcome"] = deduped["outcome"].astype(int)
    return deduped


def plot_copy(clean: pd.DataFrame) -> pd.DataFrame:
    """Plot-only view: impossible zeros and out-of-range ages become NaN."""
    p = clean.copy()
    for col in CLINICAL_ZERO_AS_MISSING:
        p.loc[p[col] == 0, col] = np.nan
    p.loc[(p["age"] < AGE_RANGE[0]) | (p["age"] > AGE_RANGE[1]), "age"] = np.nan
    return p


# --------------------------------------------------------------------------
# 2. Figures (greyscale, 300 DPI)
# --------------------------------------------------------------------------
def save(fig, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / name, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"saved figures/{name}")


def fig_class_balance(clean: pd.DataFrame) -> None:
    counts = clean["outcome"].value_counts().reindex([0, 1])
    shares = counts / counts.sum() * 100
    maj = counts.idxmax()
    names = [CLASS_NAMES[k] for k in counts.index]
    fills, hatches = [G_LIGHT, G_DARK], ["", "////"]

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.6), sharey=True)
    for ax, vals, fmt, title, xlab in [
        (axes[0], counts, "{:,.0f}", "Counts", "Records"),
        (axes[1], shares, "{:.1f}%", "Shares", "Share of records (%)"),
    ]:
        ax.barh(names, vals.values, color=fills, edgecolor=G_INK, hatch=None, height=0.55)
        for patch, h in zip(ax.patches, hatches):
            patch.set_hatch(h)
        for y, v in enumerate(vals.values):
            ax.text(v + vals.max() * 0.015, y, fmt.format(v), va="center", fontsize=9)
        ax.axvline(vals[maj], color=G_INK, ls="--", lw=1.2)
        ax.set_title(title, loc="left")
        ax.set_xlabel(xlab)
        ax.set_xlim(0, vals.max() * 1.22)
        ax.xaxis.grid(True, color=G_GRID, lw=0.6)
        ax.set_axisbelow(True)
    for ax, v, txt in [(axes[0], counts[maj], f"majority = {counts[maj]}"),
                       (axes[1], shares[maj], f"majority-class line = {shares[maj]:.1f}%")]:
        ax.text(v, 1.02, txt, transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=8)
        ax.set_title(ax.get_title(), loc="left", pad=16)
    axes[0].invert_yaxis()          # sharey: invert once so class 0 sits on top
    fig.suptitle(f"Class balance after de-duplication (n = {len(clean)})",
                 x=0.01, ha="left", fontweight="bold", y=1.04)
    fig.tight_layout()
    save(fig, "01_class_balance.png")


def fig_histograms(plot_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(4, 2, figsize=(8.2, 10))
    styles = {0: (G_LIGHT, "", "-"), 1: (G_DARK, "////", ":")}
    for ax, col in zip(axes.ravel(), FEATURES):
        vals = plot_df[col].dropna()
        if col == "pregnancies":
            bins = np.arange(-0.5, vals.max() + 1.5, 1)
        else:
            bins = np.histogram_bin_edges(vals, bins="auto")
        for cls in (0, 1):
            sub = plot_df.loc[plot_df["outcome"] == cls, col].dropna()
            fill, hatch, ls = styles[cls]
            ax.hist(sub, bins=bins, density=True, color=fill, hatch=hatch,
                    edgecolor=G_INK, lw=0.5, alpha=0.65 if cls == 0 else 0.45,
                    label=f"{CLASS_NAMES[cls]}, n={len(sub)}")
            med = sub.median()
            ax.axvline(med, color="black" if cls else "0.35", ls="--" if cls == 0 else "-",
                       lw=2.0 if cls else 1.6, label=f"median {med:g}")
        ax.set_title(LABELS[col], loc="left", fontsize=9)
        ax.set_ylabel("Density")
        ax.yaxis.grid(True, color=G_GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.legend(fontsize=6.5, frameon=False, loc="upper right")
    fig.suptitle("Feature distributions by class (zeros / invalid ages treated as missing)",
                 x=0.01, ha="left", fontweight="bold", y=1.0)
    fig.tight_layout()
    save(fig, "02_histograms_class_medians.png")


def fig_spearman_lower(plot_df: pd.DataFrame) -> None:
    cols = FEATURES + ["outcome"]
    rho = plot_df[cols].corr(method="spearman")           # pairwise-complete
    n = len(cols)
    mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    shade = np.ma.array(rho.abs().values, mask=mask)
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    im = ax.imshow(shade, cmap="Greys", vmin=0, vmax=1)
    for i in range(n):
        for j in range(i + 1):
            v = rho.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(v) > 0.5 else "black")
    ax.set_xticks(range(n), [LABELS[c].split(" (")[0] for c in cols], rotation=40, ha="right")
    ax.set_yticks(range(n), [LABELS[c].split(" (")[0] for c in cols])
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.5)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.75)
    cb.set_label("|Spearman $\\rho$| (cell text shows signed value)")
    ax.set_title("Spearman correlations, lower triangle (pairwise complete)", loc="left")
    fig.tight_layout()
    save(fig, "03_spearman_lower_triangle.png")


def fig_glucose_within_bmi(plot_df: pd.DataFrame) -> None:
    d = plot_df[["glucose", "bmi", "outcome"]].dropna().copy()
    bmi_labels = ["<25", "25-29.9", "30-34.9", ">=35"]
    glu_labels = ["<100", "100-125", ">=126"]
    d["bmi_band"] = pd.cut(d["bmi"], [0, 25, 30, 35, np.inf], right=False, labels=bmi_labels)
    d["glu_band"] = pd.cut(d["glucose"], [0, 100, 126, np.inf], right=False, labels=glu_labels)
    g = d.groupby(["bmi_band", "glu_band"], observed=False)["outcome"].agg(["mean", "size"])
    fills = [G_LIGHT, G_MID, G_DARK]
    hatches = ["", "..", "////"]
    width = 0.26
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    for k, gl in enumerate(glu_labels):
        for i, bl in enumerate(bmi_labels):
            rate, n = g.loc[(bl, gl), "mean"] * 100, int(g.loc[(bl, gl), "size"])
            if n == 0:
                continue
            x = i + (k - 1) * width
            ax.bar(x, rate, width * 0.92, color=fills[k], hatch=hatches[k], edgecolor=G_INK,
                   lw=0.6, label=f"Glucose {gl} mg/dL" if i == 0 else None)
            ax.text(x, rate + 1.2, f"{rate:.0f}%\nn={n}", ha="center", va="bottom", fontsize=7,
                    zorder=5, bbox=dict(fc="white", ec="none", pad=0.6))
    ax.set_xticks(range(len(bmi_labels)), [f"BMI {b}" for b in bmi_labels])
    ax.set_ylabel("Positive rate (%)")
    ax.set_ylim(0, 112)
    ax.yaxis.grid(True, color=G_GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=8)
    ax.set_title("Positive rate by glucose band within BMI band", loc="left", pad=22)
    fig.tight_layout()
    save(fig, "04_positive_rate_glucose_within_bmi.png")

# --------------------------------------------------------------------------
# 3. Run part 1
# --------------------------------------------------------------------------
def run_part1() -> pd.DataFrame:
    clean = recover_and_deduplicate(DATA_PATH)   # modelling data: zeros / ages untouched
    plot_df = plot_copy(clean)                   # plotting only
    print("Plot-only missing counts:\n", plot_df[FEATURES].isna().sum().to_string())
    fig_class_balance(clean)
    fig_histograms(plot_df)
    fig_spearman_lower(plot_df)
    fig_glucose_within_bmi(plot_df)
    return clean

# ==========================================================================
# PART 2 - Forest vs booster: default runs against 6-fold stratified grids
# ==========================================================================
import json
import platform
import warnings

import sklearn
import xgboost
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (activates IterativeImputer)
from sklearn.impute import IterativeImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, log_loss, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=ConvergenceWarning)   # IterativeImputer, max_iter=20

SEED = 503
SPLITS = {"76/24": 0.24, "62/38": 0.38}          # label -> outer test fraction
INNER_HOLDOUT = 0.25                              # fixed inner holdout for the curves
N_CURVE = 300                                     # max trees / boosting rounds on the curves
JSON_PATH = HERE / "results_summary.json"

FLAG_COLS = CLINICAL_ZERO_AS_MISSING + ["age"]    # fields that get a "was masked/missing" flag
PREP_FEATURES = FEATURES + [f"{c}_flag" for c in FLAG_COLS]

CV = StratifiedKFold(n_splits=6, shuffle=True, random_state=SEED)
SCORING = {"roc_auc": "roc_auc", "balanced_accuracy": "balanced_accuracy",
           "f1": "f1", "pr_auc": "average_precision"}
REFIT = "roc_auc"

GRIDS = {
    "RF": {"model__n_estimators": [100, 300],
           "model__max_depth": [4, 8, None],
           "model__min_samples_leaf": [1, 3, 5]},
    "XGB": {"model__n_estimators": [100, 300],
            "model__max_depth": [2, 3, 4],
            "model__learning_rate": [0.03, 0.1]},
}
MODEL_TITLES = {"RF": "Random forest", "XGB": "XGBoost"}


# --- pipeline pieces ------------------------------------------------------
class MaskAndFlag(BaseEstimator, TransformerMixin):
    """Part-1 masking rules inside the pipeline, plus one flag per masked field.

    Flag = 1 where the field is NaN after masking (zero / out-of-range / genuinely missing).
    Stateless, so nothing can leak from the test fold.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        masked = plot_copy(pd.DataFrame(X, columns=FEATURES))
        flags = masked[FLAG_COLS].isna().astype(float).add_suffix("_flag")
        return pd.concat([masked, flags], axis=1).to_numpy(dtype=float)


def make_preprocessor() -> Pipeline:
    return Pipeline([
        ("mask", MaskAndFlag()),
        ("impute", IterativeImputer(estimator=Ridge(random_state=SEED), max_iter=20, random_state=SEED)),
        ("scale", RobustScaler()),
    ])


def make_model(name: str):
    if name == "RF":
        return RandomForestClassifier(random_state=SEED, n_jobs=1)
    return XGBClassifier(random_state=SEED, nthread=1, eval_metric="logloss")


def make_pipeline(name: str) -> Pipeline:
    return Pipeline(make_preprocessor().steps + [("model", make_model(name))])


# --- scoring helpers ------------------------------------------------------
def _rate(num: int, den: int):
    return float(num / den) if den else None


def test_metrics(y_true, proba, pred) -> tuple[dict, dict]:
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_true, pred, labels=[0, 1]).ravel())
    metrics = {
        "roc_auc": roc_auc_score(y_true, proba),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "specificity": _rate(tn, tn + fp),
        "recall": recall_score(y_true, pred, zero_division=0),
        "precision": precision_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "pr_auc": average_precision_score(y_true, proba),
        "mcc": matthews_corrcoef(y_true, pred),
        "accuracy": accuracy_score(y_true, pred),
        "log_loss": log_loss(y_true, proba, labels=[0, 1]),
    }
    return {k: float(v) for k, v in metrics.items()}, {"tn": tn, "fp": fp, "fn": fn, "tp": tp}


def masked_error_summary(X_te: pd.DataFrame, y_te: pd.Series, pred: np.ndarray) -> dict:
    """Test-set errors split by whether a field was masked/missing (the flag definition)."""
    flags = plot_copy(X_te)[FLAG_COLS].isna()
    y = y_te.to_numpy()

    def block(sel: np.ndarray) -> dict:
        n = int(sel.sum())
        wrong = int(((pred != y) & sel).sum())
        return {"n_rows": n, "n_errors": wrong, "error_rate": _rate(wrong, n),
                "false_negatives": int(((pred == 0) & (y == 1) & sel).sum()),
                "false_positives": int(((pred == 1) & (y == 0) & sel).sum())}

    any_masked = flags.any(axis=1).to_numpy()
    return {
        "any_masked": block(any_masked),
        "none_masked": block(~any_masked),
        "by_field": {c: {"masked": block(flags[c].to_numpy()),
                         "observed": block(~flags[c].to_numpy())} for c in FLAG_COLS},
    }


def importance_dict(pipe: Pipeline) -> dict:
    values = pipe.named_steps["model"].feature_importances_
    assert len(values) == len(PREP_FEATURES)
    pairs = sorted(zip(PREP_FEATURES, (float(v) for v in values)), key=lambda t: -t[1])
    return dict(pairs)


# --- one outer split ------------------------------------------------------
def run_split(label: str, test_size: float, clean: pd.DataFrame) -> dict:
    X, y = clean[FEATURES], clean["outcome"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=SEED)
    runs = []
    for model_name in ("RF", "XGB"):
        for mode in ("default", "grid"):
            pipe = make_pipeline(model_name)
            extra: dict = {}
            if mode == "default":
                pipe.fit(X_tr, y_tr)
            else:
                search = GridSearchCV(pipe, GRIDS[model_name], scoring=SCORING, refit=REFIT,
                                      cv=CV, n_jobs=1, error_score="raise")
                search.fit(X_tr, y_tr)
                pipe = search.best_estimator_
                i = search.best_index_
                extra = {
                    "best_params": {k.removeprefix("model__"): v
                                    for k, v in search.best_params_.items()},
                    "cv_means_at_best": {m: float(search.cv_results_[f"mean_test_{m}"][i])
                                         for m in SCORING},
                    "n_candidates": int(len(search.cv_results_["params"])),
                }
            proba = pipe.predict_proba(X_te)[:, 1]
            pred = (proba >= 0.5).astype(int)
            metrics, confusion = test_metrics(y_te, proba, pred)
            runs.append({
                "split": label, "model": model_name, "mode": mode,
                "n_train": len(X_tr), "n_test": len(X_te),
                "metrics": metrics, "confusion": confusion,
                "importance": importance_dict(pipe),
                "masked_error_summary": masked_error_summary(X_te, y_te, pred),
                **extra,
            })
            print(f"[{label}] {model_name:>3} {mode:<7} ROC-AUC {metrics['roc_auc']:.3f}  "
                  f"spec {metrics['specificity']:.3f}  F1 {metrics['f1']:.3f}")
    return {"runs": runs, "X_tr": X_tr, "y_tr": y_tr}


# --- fixed inner-holdout curves ------------------------------------------
def _curve_scores(y_true, proba_by_k) -> dict:
    auc = [roc_auc_score(y_true, p) for p in proba_by_k]
    ll = [log_loss(y_true, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1]) for p in proba_by_k]
    return {"roc_auc": auc, "log_loss": ll}


def holdout_curves(split: dict) -> dict:
    """Curves for RF tree counts (1..N) and XGB rounds (1..N) on one fixed inner holdout.

    The holdout is cut once from the outer TRAIN set; the outer test set is never touched.
    """
    X_in, X_ho, y_in, y_ho = train_test_split(
        split["X_tr"], split["y_tr"], test_size=INNER_HOLDOUT,
        stratify=split["y_tr"], random_state=SEED)
    prep = make_preprocessor().fit(X_in)
    Z_in, Z_ho = prep.transform(X_in), prep.transform(X_ho)

    tuned = {r["model"]: r for r in split["runs"] if r["mode"] == "grid"}
    out = {"n_inner_train": len(X_in), "n_inner_holdout": len(X_ho)}
    for model_name in ("RF", "XGB"):
        out[model_name] = {}
        for mode in ("default", "grid"):
            params = {} if mode == "default" else {
                k: v for k, v in tuned[model_name]["best_params"].items() if k != "n_estimators"}
            if model_name == "RF":
                rf = RandomForestClassifier(n_estimators=N_CURVE, random_state=SEED,
                                            n_jobs=1, **params).fit(Z_in, y_in)
                trees = np.vstack([t.predict_proba(Z_ho)[:, 1] for t in rf.estimators_])
                cum = np.cumsum(trees, axis=0) / np.arange(1, N_CURVE + 1)[:, None]
                curve = _curve_scores(y_ho, cum)
            else:
                xgb = XGBClassifier(n_estimators=N_CURVE, random_state=SEED, nthread=1,
                                    eval_metric="logloss", **params).fit(Z_in, y_in)
                curve = _curve_scores(y_ho, [xgb.predict_proba(Z_ho, iteration_range=(0, k))[:, 1]
                                             for k in range(1, N_CURVE + 1)])
            curve["selected_n"] = (tuned[model_name]["best_params"]["n_estimators"]
                                   if mode == "grid" else None)
            out[model_name][mode] = curve
    return out


# --- figures --------------------------------------------------------------
def fig_actual_predicted(all_runs: list[dict]) -> None:
    cols = [("RF", "default"), ("RF", "grid"), ("XGB", "default"), ("XGB", "grid")]
    fig, axes = plt.subplots(len(SPLITS), 4, figsize=(11, 5.6))
    for r, label in enumerate(SPLITS):
        for c, (model_name, mode) in enumerate(cols):
            run = next(x for x in all_runs
                       if x["split"] == label and x["model"] == model_name and x["mode"] == mode)
            cm = np.array([[run["confusion"]["tn"], run["confusion"]["fp"]],
                           [run["confusion"]["fn"], run["confusion"]["tp"]]])
            share = cm / cm.sum(axis=1, keepdims=True)
            ax = axes[r, c]
            ax.imshow(share, cmap="Greys", vmin=0, vmax=1)
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{cm[i, j]}\n{share[i, j] * 100:.0f}%", ha="center",
                            va="center", fontsize=9, color="white" if share[i, j] > 0.5 else "black")
            tick_labels = ["0\nNegative", "1\nPositive"]
            ax.set_xticks([0, 1], tick_labels)
            ax.set_yticks([0, 1], tick_labels)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.tick_params(length=0)
            for s in ax.spines.values():
                s.set_visible(False)
            tag = "default" if mode == "default" else "grid-tuned"
            ax.set_title(f"{label}  {MODEL_TITLES[model_name]}, {tag}\n"
                         f"F1 {run['metrics']['f1']:.2f} | spec {run['metrics']['specificity']:.2f}",
                         fontsize=8.5, loc="left")
    fig.suptitle("Actual vs Predicted on the outer test sets (counts; % = share of each actual class)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "05_actual_vs_predicted.png")


def fig_curves(model_name: str, curves: dict, file_name: str) -> None:
    unit = "Number of trees" if model_name == "RF" else "Boosting rounds"
    fig, axes = plt.subplots(2, len(SPLITS), figsize=(9.4, 6.4), sharex=True)
    ks = np.arange(1, N_CURVE + 1)
    for c, label in enumerate(SPLITS):
        for r, (metric, ylab) in enumerate([("roc_auc", "Inner-holdout ROC AUC"),
                                            ("log_loss", "Inner-holdout log loss")]):
            ax = axes[r, c]
            d, g = curves[label][model_name]["default"], curves[label][model_name]["grid"]
            ax.plot(ks, d[metric], color="black", lw=1.6, label="Default settings")
            ax.plot(ks, g[metric], color="0.5", lw=1.8, ls="--", label="Grid-selected settings")
            ax.axvline(g["selected_n"], color="0.35", ls=":", lw=1.2)
            if r == 0:
                ax.text(g["selected_n"], 1.0, f" grid-selected n = {g['selected_n']}",
                        transform=ax.get_xaxis_transform(), ha="right" if g["selected_n"] > 200 else "left",
                        va="bottom", fontsize=7.5)
            if model_name == "RF" and metric == "log_loss":
                ax.set_ylim(top=1.0)          # 1-5 tree values (log loss up to ~4) would hide the plateau
                ylab += "\n(y-axis clipped at 1.0)"
            ax.set_ylabel(ylab)
            ax.set_title(f"Outer split {label}" if r == 0 else "", loc="left", pad=14)
            ax.yaxis.grid(True, color=G_GRID, lw=0.6)
            ax.set_axisbelow(True)
            if r == 1:
                ax.set_xlabel(unit)
            if r == 0 and c == 0:
                ax.legend(frameon=False, fontsize=8, loc="lower right")
    n_in = curves["76/24"]["n_inner_holdout"], curves["62/38"]["n_inner_holdout"]
    fig.suptitle(f"{MODEL_TITLES[model_name]}: {unit.lower()} from 1 to {N_CURVE} on a fixed inner holdout "
                 f"(25% of outer train; n = {n_in[0]} / {n_in[1]})", x=0.01, ha="left",
                 fontweight="bold", fontsize=9.5)
    fig.tight_layout()
    save(fig, file_name)


def fig_tuned_importance(all_runs: list[dict]) -> None:
    """Feature importance of the grid-tuned fits, both models and both outer splits."""
    from matplotlib.patches import Patch

    def pretty(name: str) -> str:
        if name.endswith("_flag"):
            return LABELS[name[:-5]].split(" (")[0] + " flag"
        return LABELS[name].split(" (")[0]

    importance_label = {"RF": "Impurity decrease (share of total)", "XGB": "Gain (share of total)"}
    fig, axes = plt.subplots(len(SPLITS), 2, figsize=(10, 9))
    for r, label in enumerate(SPLITS):
        for c, model_name in enumerate(("RF", "XGB")):
            run = next(x for x in all_runs if x["split"] == label
                       and x["model"] == model_name and x["mode"] == "grid")
            items = list(run["importance"].items())            # already sorted, largest first
            vals = np.array([v for _, v in items])
            is_flag = [n.endswith("_flag") for n, _ in items]
            ax = axes[r, c]
            y = np.arange(len(items))
            bars = ax.barh(y, vals, height=0.7, edgecolor=G_INK, lw=0.6,
                           color=[G_LIGHT if f else G_DARK for f in is_flag])
            for bar, f in zip(bars, is_flag):
                if f:
                    bar.set_hatch("////")
            for yi, v in zip(y, vals):
                ax.text(v + vals.max() * 0.015, yi, f"{v:.3f}", va="center", fontsize=7)
            ax.set_yticks(y, [pretty(n) for n, _ in items], fontsize=8)
            ax.invert_yaxis()
            ax.set_xlim(0, vals.max() * 1.15)
            ax.set_xlabel(importance_label[model_name])
            ax.xaxis.grid(True, color=G_GRID, lw=0.6)
            ax.set_axisbelow(True)
            ax.set_title(f"{label}  {MODEL_TITLES[model_name]}, grid-tuned", loc="left")
    fig.legend(handles=[Patch(facecolor=G_DARK, edgecolor=G_INK, label="Measured feature"),
                        Patch(facecolor=G_LIGHT, edgecolor=G_INK, hatch="////",
                              label="Masked or missing flag")],
               loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.suptitle("Feature importance of the grid-tuned fits, fitted on each outer training set",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "08_tuned_feature_importance.png")


def curve_summary(curve: dict) -> dict:
    auc, ll = np.array(curve["roc_auc"]), np.array(curve["log_loss"])
    return {"best_roc_auc": float(auc.max()), "best_roc_auc_at": int(auc.argmax() + 1),
            "min_log_loss": float(ll.min()), "min_log_loss_at": int(ll.argmin() + 1),
            "final_roc_auc": float(auc[-1]), "final_log_loss": float(ll[-1]),
            "grid_selected_n": curve["selected_n"]}


# --- Part 2 driver --------------------------------------------------------
def run_part2(clean: pd.DataFrame) -> None:
    splits = {label: run_split(label, ts, clean) for label, ts in SPLITS.items()}
    all_runs = [r for s in splits.values() for r in s["runs"]]
    curves = {label: holdout_curves(s) for label, s in splits.items()}

    fig_actual_predicted(all_runs)
    fig_curves("RF", curves, "06_rf_tree_count_curves.png")
    fig_curves("XGB", curves, "07_xgb_round_curves.png")
    fig_tuned_importance(all_runs)

    summary = {
        "meta": {
            "seed": SEED, "outer_test_fractions": SPLITS, "threshold": 0.5,
            "rows_after_dedup": len(clean),
            "pipeline": ["mask zeros (glucose, blood_pressure, skin_thickness, insulin, bmi) and "
                         "age outside 18-100 -> NaN", "add *_flag columns (NaN after masking)",
                         "IterativeImputer(Ridge, max_iter=20)", "RobustScaler", "model"],
            "flag_columns": FLAG_COLS, "model_input_features": PREP_FEATURES,
            "grid_search": {"cv": "StratifiedKFold(6, shuffle=True, random_state=503)",
                            "n_jobs": 1, "scoring": list(SCORING), "refit": REFIT, "grids": GRIDS},
            "xgboost": {"nthread": 1, "eval_metric": "logloss"},
            "importance_type": {"RF": "impurity (mean decrease)", "XGB": "gain"},
            "inner_holdout": {"fraction_of_outer_train": INNER_HOLDOUT, "max_trees_or_rounds": N_CURVE},
            "plot_masked_cells_full_data": {k: int(v) for k, v in
                                            plot_copy(clean)[FEATURES].isna().sum().items()},
            "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                         "xgboost": xgboost.__version__, "pandas": pd.__version__,
                         "numpy": np.__version__},
        },
        "results": all_runs,
        "holdout_curve_summary": {
            label: {m: {mode: curve_summary(curves[label][m][mode]) for mode in ("default", "grid")}
                    for m in ("RF", "XGB")} for label in SPLITS},
    }
    JSON_PATH.write_text(json.dumps(summary, indent=2, default=_json_default))
    print(f"saved {JSON_PATH.name}")


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if np.isnan(o) else float(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def main() -> None:
    clean = run_part1()
    run_part2(clean)


if __name__ == "__main__":
    main()