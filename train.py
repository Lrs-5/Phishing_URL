
"""Train and compare URL-only phishing classifiers with validation-based threshold tuning."""
import argparse
import json
from pathlib import Path
from sklearn.metrics import roc_curve

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    ConfusionMatrixDisplay
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.features import feature_frame

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "raw"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

TARGET_FALSE_POSITIVE_RATE = 0.03


def find_column(columns, candidates):
    lower = {str(c).strip().lower(): c for c in columns}

    for candidate in candidates:
        if candidate in lower:
            return lower[candidate]

    for c in columns:
        name = str(c).strip().lower()
        if any(k in name for k in candidates):
            return c

    return None


def normalize_label(value):
    s = str(value).strip().lower()

    if s in {"1", "1.0", "phishing", "phish", "malicious", "bad", "fraud", "yes"}:
        return 1

    if s in {"0", "0.0", "legitimate", "legit", "benign", "good", "safe", "no"}:
        return 0

    return None


def load_dataset(path):
    df = pd.read_csv(path, low_memory=False)

    url_col = find_column(df.columns, ["url", "urls", "website", "link"])
    label_col = find_column(df.columns, ["label", "type", "class", "status", "result"])

    if url_col is None or label_col is None:
        raise ValueError(
            f"Could not identify URL and label columns. Found: {list(df.columns)}"
        )

    clean = df[[url_col, label_col]].dropna().copy()
    clean.columns = ["url", "raw_label"]

    clean["url"] = clean["url"].astype(str).str.strip()
    clean["label"] = clean["raw_label"].map(normalize_label)

    clean = clean.dropna(subset=["label"])
    clean["label"] = clean["label"].astype(int)
    clean = clean[clean["url"].str.len().between(5, 3000)]

    # Remove URLs that have conflicting labels.
    conflicting = clean.groupby("url")["label"].nunique()
    conflicting_urls = conflicting[conflicting > 1].index
    clean = clean[~clean["url"].isin(conflicting_urls)]

    # Keep only one copy of each URL.
    clean = clean.drop_duplicates(subset=["url"])

    if clean["label"].nunique() != 2:
        raise ValueError("Both legitimate and phishing classes must be present.")

    return clean[["url", "label"]].reset_index(drop=True)


def calculate_metrics(y_true, probabilities, threshold=0.50):
    predictions = (probabilities >= threshold).astype(int)

    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
    }



def choose_threshold(y_true, probabilities, target_fpr):
    """
    Select the threshold with the highest phishing recall,
    subject to the validation false-positive rate target.
    Uses ROC curve for efficient threshold selection.
    """
    fpr, tpr, thresholds = roc_curve(y_true, probabilities)

    valid_indices = [
        i for i in range(len(fpr))
        if fpr[i] <= target_fpr
    ]

    if not valid_indices:
        raise ValueError("Could not find a threshold meeting the FPR target.")

    best_index = max(
        valid_indices,
        key=lambda i: (tpr[i], -fpr[i])
    )

    return {
        "threshold": float(thresholds[best_index]),
        "false_positive_rate": float(fpr[best_index]),
        "phishing_recall": float(tpr[best_index])
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        default=None,
        help="Path to Kaggle CSV; defaults to the first CSV in data/raw"
    )
    args = parser.parse_args()

    if args.data:
        data_path = Path(args.data)
    else:
        files = sorted(DATA_DIR.glob("*.csv"))

        if not files:
            raise SystemExit("No CSV found in data/raw.")

        data_path = files[0]

    df = load_dataset(data_path)

    print(f"Loaded {len(df):,} unique URLs")
    print("Class counts (0=legitimate, 1=phishing):")
    print(df.label.value_counts().sort_index())

    X = feature_frame(df.url.tolist())
    y = df.label

    # First: keep 20% completely untouched for final testing.
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Next: divide the remaining 80% into 60% training and 20% validation.
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val,
        test_size=0.25,
        random_state=42,
        stratify=y_train_val
    )

    print("\nDataset split:")
    print(f"Training:   {len(X_train):,}")
    print(f"Validation: {len(X_val):,}")
    print(f"Testing:    {len(X_test):,}")

    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=42
            ))
        ]),

        "Decision Tree": DecisionTreeClassifier(
            max_depth=16,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=22,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=42
        ),
    }

    results = []
    fitted = {}

    for name, model in models.items():
        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        val_probabilities = model.predict_proba(X_val)[:, 1]

        # Compare all models at the original 0.50 threshold.
        metrics = calculate_metrics(
            y_val, val_probabilities, threshold=0.50
        )

        metrics["model"] = name
        results.append(metrics)
        fitted[name] = model

        print(metrics)

    # Select the model with the highest validation F1-score.
    results_df = pd.DataFrame(results).sort_values(
        "f1_score", ascending=False
    )

    best_name = results_df.iloc[0]["model"]
    best_model = fitted[best_name]

    print(f"\nBest model on validation data: {best_name}")

    # Tune threshold using validation data only.
    val_probabilities = best_model.predict_proba(X_val)[:, 1]

    threshold_info = choose_threshold(
        y_val.to_numpy(),
        val_probabilities,
        TARGET_FALSE_POSITIVE_RATE
    )

    best_threshold = threshold_info["threshold"]

    print("\nSelected threshold:")
    print(threshold_info)

    # Final evaluation: untouched test data.
    test_probabilities = best_model.predict_proba(X_test)[:, 1]

    test_metrics = calculate_metrics(
        y_test,
        test_probabilities,
        threshold=best_threshold
    )

    test_predictions = (
        test_probabilities >= best_threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test, test_predictions, labels=[0, 1]
    ).ravel()

    test_fpr = fp / (fp + tn) if (fp + tn) else 0

    print("\nFINAL TEST RESULTS")
    print(f"Selected model: {best_name}")
    print(f"Selected threshold: {best_threshold:.4f}")
    print(f"Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Precision: {test_metrics['precision']:.4f}")
    print(f"Recall: {test_metrics['recall']:.4f}")
    print(f"F1-score: {test_metrics['f1_score']:.4f}")
    print(f"ROC-AUC: {test_metrics['roc_auc']:.4f}")
    print(f"False-positive rate: {test_fpr:.4f}")

    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)

    # Save model and its selected threshold.
    joblib.dump({
        "model": best_model,
        "feature_columns": list(X.columns),
        "model_name": best_name,
        "threshold": best_threshold,
    }, MODEL_DIR / "phishing_detector.joblib")

    # Save validation model comparison.
    results_df.to_csv(
        REPORT_DIR / "model_comparison.csv",
        index=False
    )

    # Save final test metrics and training details.
    summary = {
        "dataset": data_path.name,
        "rows_after_cleaning": len(df),
        "class_counts": {
            str(k): int(v)
            for k, v in df.label.value_counts().items()
        },
        "split": {
            "training": len(X_train),
            "validation": len(X_val),
            "testing": len(X_test)
        },
        "best_model": best_name,
        "threshold_target_false_positive_rate": TARGET_FALSE_POSITIVE_RATE,
        "selected_threshold": best_threshold,
        "validation_threshold_metrics": threshold_info,
        "test_metrics": test_metrics,
        "test_confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
            "false_positive_rate": float(test_fpr)
        },
        "validation_model_comparison": results
    }

    with open(
        REPORT_DIR / "training_summary.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(summary, f, indent=2)

    # Plot validation model comparison.
    fig, ax = plt.subplots(figsize=(9, 5))

    results_df.set_index("model")[
        ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    ].plot(kind="bar", ax=ax)

    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison - Validation Data")
    ax.tick_params(axis="x", rotation=15)

    fig.tight_layout()
    fig.savefig(
        REPORT_DIR / "model_comparison.png",
        dpi=160
    )
    plt.close(fig)

    # Plot final test confusion matrix.
    fig, ax = plt.subplots(figsize=(5, 4))

    ConfusionMatrixDisplay(
        confusion_matrix(y_test, test_predictions, labels=[0, 1]),
        display_labels=["Legitimate", "Phishing"]
    ).plot(
        ax=ax,
        cmap="Blues",
        colorbar=False,
        values_format="d"
    )

    ax.set_title(f"Final Test Confusion Matrix - {best_name}")
    fig.tight_layout()

    fig.savefig(
        REPORT_DIR / "confusion_matrix.png",
        dpi=160
    )
    plt.close(fig)

    # Save final test classification report.
    with open(
        REPORT_DIR / "classification_report.txt",
        "w",
        encoding="utf-8"
    ) as f:
        f.write(f"Selected model: {best_name}\n")
        f.write(f"Selected threshold: {best_threshold:.4f}\n\n")
        f.write(
            classification_report(
                y_test,
                test_predictions,
                labels=[0, 1],
                target_names=["Legitimate", "Phishing"],
                zero_division=0
            )
        )

    print("\nTraining completed successfully!")
    print(f"Saved model: {MODEL_DIR / 'phishing_detector.joblib'}")
    print(f"Reports saved in: {REPORT_DIR}")


if __name__ == "__main__":
    main()
