"""Train and evaluate historical LendingClub charge-off classifiers."""

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from threadpoolctl import threadpool_limits


BASE_FEATURES = ["annual_inc", "dti", "loan_amnt"]
NUMERIC = BASE_FEATURES + [
    "employment_years", "credit_history_years", "revol_util", "inq_last_6mths",
    "delinq_2yrs", "revol_bal",
]
CATEGORICAL = ["purpose", "home_ownership", "verification_status"]
RAW_NUMERIC = [name for name in NUMERIC if name not in {"employment_years", "credit_history_years"}]
RAW_COLUMNS = RAW_NUMERIC + CATEGORICAL + [
    "issue_d", "earliest_cr_line", "emp_length", "term", "loan_status",
]
LABELS = {"Fully Paid": 0, "Charged Off": 1}
VALIDATION_YEAR = 2014
TEST_YEAR = 2015
MODEL_NAMES = {
    "baseline": "Logistic baseline",
    "l1": "L1 logistic regression",
    "l1_smotenc": "L1 logistic regression + SMOTENC",
}


def prepare_loans(path):
    """Filter to resolved, seasoned 36-month loans and retain origination features."""
    audit = Counter()
    excluded_statuses = Counter()
    parts = []
    for chunk in pd.read_csv(path, usecols=RAW_COLUMNS, chunksize=125_000, low_memory=False):
        audit["raw_rows"] += len(chunk)
        term = chunk["term"].astype("string").str.extract(r"(\d+)", expand=False)
        issued = pd.to_datetime(chunk["issue_d"], format="%b-%Y", errors="coerce")
        eligible = term.eq("36").fillna(False) & issued.dt.year.between(2007, TEST_YEAR)
        audit["eligible_term_and_vintage"] += int(eligible.sum())
        terminal = chunk["loan_status"].isin(LABELS)
        rejected = chunk.loc[eligible & ~terminal, "loan_status"].fillna("(missing)")
        excluded_statuses.update(rejected.value_counts().to_dict())

        kept = chunk.loc[eligible & terminal].copy()
        kept["issued"] = issued.loc[kept.index]
        history_start = pd.to_datetime(kept["earliest_cr_line"], format="%b-%Y", errors="coerce")
        history = (kept["issued"] - history_start).dt.days / 365.25
        kept["credit_history_years"] = history.where(history >= 0)
        employment = kept["emp_length"].astype("string")
        years = pd.to_numeric(employment.str.extract(r"(\d+)", expand=False)).astype(float)
        kept["employment_years"] = years.mask(employment.str.startswith("<", na=False), 0.5)
        for column in RAW_NUMERIC:
            values = kept[column].astype("string").str.rstrip("%")
            kept[column] = pd.to_numeric(values, errors="coerce")
        for column in CATEGORICAL:
            kept[column] = kept[column].astype(object).where(kept[column].notna(), np.nan)
        kept["target"] = kept["loan_status"].map(LABELS).astype("int8")
        parts.append(kept[["issued", "target", *NUMERIC, *CATEGORICAL]])

    if not parts:
        raise ValueError("The input contains no loan records.")
    loans = pd.concat(parts, ignore_index=True)
    audit["resolved_model_rows"] = len(loans)
    audit["excluded_status_rows"] = sum(excluded_statuses.values())
    if audit["eligible_term_and_vintage"] != audit["resolved_model_rows"] + audit["excluded_status_rows"]:
        raise ValueError("The cohort counts do not reconcile.")
    return loans, {**audit, "excluded_statuses": dict(excluded_statuses)}


def split_by_vintage(loans):
    year = loans["issued"].dt.year
    splits = {
        "train": loans[year < VALIDATION_YEAR],
        "validation": loans[year == VALIDATION_YEAR],
        "test": loans[year == TEST_YEAR],
    }
    if any(frame["target"].nunique() != 2 for frame in splits.values()):
        raise ValueError("Each dated split needs both Fully Paid and Charged Off outcomes.")
    if sum(map(len, splits.values())) != len(loans):
        raise ValueError("One or more records fall outside the three splits.")
    if not (splits["train"]["issued"].max() < splits["validation"]["issued"].min()
            <= splits["validation"]["issued"].max() < splits["test"]["issued"].min()):
        raise ValueError("Expected strictly ordered training, validation and test vintages.")
    return splits


def split_summary(frame):
    total = len(frame)
    defaults = int(frame["target"].sum())
    return {
        "first_issue_month": frame["issued"].min().strftime("%Y-%m"),
        "last_issue_month": frame["issued"].max().strftime("%Y-%m"),
        "loans": total,
        "charge_offs": defaults,
        "charge_off_rate": defaults / total,
    }


def prepare_design(splits):
    input_transform = ColumnTransformer(
        [
            ("numeric", make_pipeline(SimpleImputer(strategy="median"), RobustScaler()), NUMERIC),
            ("categorical", SimpleImputer(strategy="most_frequent"), CATEGORICAL),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    columns = NUMERIC + CATEGORICAL
    input_transform.fit(splits["train"][columns])
    frames = {key: input_transform.transform(frame[columns]) for key, frame in splits.items()}
    encoder = ColumnTransformer(
        [("category", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)],
        remainder="passthrough", sparse_threshold=1.0, verbose_feature_names_out=False,
    )
    encoder.fit(frames["train"])
    return frames, encoder


def fit_models(splits):
    frames, encoder = prepare_design(splits)
    y_train = splits["train"]["target"].to_numpy()
    baseline = LogisticRegression(solver="liblinear", max_iter=1000)
    baseline.fit(frames["train"][BASE_FEATURES], y_train)

    design = {key: encoder.transform(frame) for key, frame in frames.items()}
    full = LogisticRegression(solver="liblinear", l1_ratio=1.0, C=0.05, max_iter=1000, random_state=42)
    full.fit(design["train"], y_train)

    sampler = SMOTENC(categorical_features=CATEGORICAL, sampling_strategy=0.50, random_state=42)
    print("Resampling the training cohort with SMOTENC...", flush=True)
    oversampled, labels = sampler.fit_resample(frames["train"], y_train)
    balanced = LogisticRegression(solver="liblinear", l1_ratio=1.0, C=0.05, max_iter=1000, random_state=42)
    balanced.fit(encoder.transform(oversampled), labels)

    scores = {}
    selected_features = {}
    for name, model in [("baseline", baseline), ("l1", full), ("l1_smotenc", balanced)]:
        features = BASE_FEATURES if name == "baseline" else encoder.get_feature_names_out()
        selected_features[name] = [str(f) for f, c in zip(features, model.coef_[0]) if abs(c) > 1e-9]
        scores[name] = {
            key: model.predict_proba(frames[key][BASE_FEATURES] if name == "baseline" else design[key])[:, 1]
            for key in ("validation", "test")
        }
    return scores, selected_features, {"before": len(y_train), "after": len(labels),
                                       "charge_offs_after": int(labels.sum())}


def choose_threshold(labels, scores):
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    combined = precision[:-1] + recall[:-1]
    f1 = np.divide(2 * precision[:-1] * recall[:-1], combined, out=np.zeros_like(combined), where=combined > 0)
    return float(thresholds[np.argmax(f1)])


def ranking_metrics(labels, scores):
    return {"roc_auc": roc_auc_score(labels, scores), "average_precision": average_precision_score(labels, scores)}


def test_metrics(labels, scores, threshold):
    predicted = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    top = np.argsort(-scores, kind="stable")[: int(np.ceil(0.10 * len(scores)))]
    top_rate = float(labels[top].mean())
    return {
        **ranking_metrics(labels, scores), "precision": precision_score(labels, predicted, zero_division=0),
        "recall": recall_score(labels, predicted, zero_division=0),
        "f1": f1_score(labels, predicted, zero_division=0),
        "true_negatives": int(tn), "false_positives": int(fp), "false_negatives": int(fn), "true_positives": int(tp),
        "top_decile_charge_off_rate": top_rate, "top_decile_lift": top_rate / float(labels.mean()),
    }


def plot_curves(labels, scores, metrics, path):
    """Save comparison charts based on the untouched test cohort."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), layout="constrained")
    palette = {"baseline": "#66737f", "l1": "#166972", "l1_smotenc": "#a54d32"}
    axes[0].plot([0, 1], [0, 1], c="#9aa6ad", ls=":", lw=1)
    axes[1].axhline(labels.mean(), c="#9aa6ad", ls=":", lw=1, label="Test charge-off rate")
    for name, splits in scores.items():
        test = splits["test"]
        fpr, tpr, _ = roc_curve(labels, test)
        precision, recall, _ = precision_recall_curve(labels, test)
        roc_auc = metrics[name]["test"]["roc_auc"]
        ap = metrics[name]["test"]["average_precision"]
        axes[0].plot(fpr, tpr, c=palette[name], label=f"{MODEL_NAMES[name]} ({roc_auc:.3f})")
        axes[1].plot(recall, precision, c=palette[name], label=f"{MODEL_NAMES[name]} ({ap:.3f})")
    axes[0].set(title="ROC curve", xlabel="False positive rate", ylabel="True positive rate")
    axes[1].set(title="Precision–recall curve", xlabel="Recall", ylabel="Precision")
    for axis in axes:
        axis.set(xlim=(0, 1), ylim=(0, 1.02))
        axis.grid(alpha=0.2)
        axis.legend(loc="lower right" if axis is axes[0] else "upper right", fontsize=8, frameon=False)
    fig.suptitle("LendingClub charge-off classification on 2015 loans", fontsize=14, fontweight="bold")
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def write_metrics(out_dir, results, labels, scores):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    flat = [{"model": name, "validation_threshold": m["threshold"], **m["test"]}
            for name, m in results["models"].items()]
    pd.DataFrame(flat).to_csv(out_dir / "test_metrics.csv", index=False, float_format="%.8f")
    plot_curves(labels, scores, results["models"], out_dir / "test_curves.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Path to the LendingClub accepted-loans CSV or CSV.gz")
    parser.add_argument("--output", type=Path, default=Path("results"), help="Directory for aggregate evaluation outputs")
    args = parser.parse_args()
    print("Preparing the origination cohorts...", flush=True)
    loans, audit = prepare_loans(args.data)
    splits = split_by_vintage(loans)
    summaries = {name: split_summary(frame) for name, frame in splits.items()}
    print("Cohort sizes:", {name: row["loans"] for name, row in summaries.items()}, flush=True)
    with threadpool_limits(limits=2):
        scores, features, resampling = fit_models(splits)

    valid_y = splits["validation"]["target"].to_numpy()
    test_y = splits["test"]["target"].to_numpy()
    models = {}
    for name, values in scores.items():
        threshold = choose_threshold(valid_y, values["validation"])
        models[name] = {
            "threshold": threshold, "validation": ranking_metrics(valid_y, values["validation"]),
            "test": test_metrics(test_y, values["test"], threshold),
            "nonzero_features": features[name],
        }
    selected = max(models, key=lambda key: models[key]["validation"]["average_precision"])
    results = {"cohort_audit": audit, "splits": summaries, "resampling": resampling,
               "selected_on_validation_ap": selected, "models": models}
    write_metrics(args.output, results, test_y, scores)
    print(pd.read_csv(args.output / "test_metrics.csv").loc[
        :, ["model", "roc_auc", "average_precision", "precision", "recall", "f1", "top_decile_lift"]
    ].to_string(index=False))
    print("Selected on validation average precision:", selected)


if __name__ == "__main__":
    main()
