"""Compare Random Forest with Logistic Regression using chronological splits.

This script does not overwrite the existing trained model or its reports.
It writes only model-comparison outputs to the Reports folder.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    precision_recall_curve,
)


# ==================================================
# 1. PROJECT PATHS AND FEATURES
# ==================================================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "Data"
REPORT_DIR = BASE_DIR / "Reports"
INPUT_FILE = DATA_DIR / "model_ready_orders.csv"
COMPARISON_FILE = REPORT_DIR / "model_comparison.csv"
DETAILS_FILE = REPORT_DIR / "model_comparison_details.txt"
REPORT_DIR.mkdir(exist_ok=True)

NUMERIC_FEATURES = [
    "approval_wait_hours",
    "purchase_to_carrier_hours",
    "expected_delivery_days",
    "total_items",
    "total_price",
    "total_freight",
    "seller_count",
    "total_payment",
    "payment_count",
    "payment_types",
    "product_categories",
    "purchase_month",
    "purchase_weekday",
    "purchase_hour",
    "handover_weekday",
    "handover_hour",
]
CATEGORICAL_FEATURES = ["customer_state", "seller_state"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "is_late_delivery"


# ==================================================
# 2. LOAD AND PREPARE DATA (same eligibility rules)
# ==================================================
print("\nLoading model-ready dataset...")
df = pd.read_csv(INPUT_FILE)

# These five time-based fields are created from the two timestamps below;
# they are not expected to exist in model_ready_orders.csv.
DERIVED_DATE_FEATURES = [
    "purchase_month",
    "purchase_weekday",
    "purchase_hour",
    "handover_weekday",
    "handover_hour",
]

required_columns = [
    column for column in FEATURES if column not in DERIVED_DATE_FEATURES
] + [
    TARGET,
    "order_status",
    "order_id",
    "order_purchase_timestamp",
    "order_delivered_carrier_date",
]
missing = [column for column in required_columns if column not in df.columns]
if missing:
    raise ValueError(f"Missing required source columns in model-ready dataset: {missing}")

for column in ["order_purchase_timestamp", "order_delivered_carrier_date"]:
    df[column] = pd.to_datetime(df[column], errors="coerce")
df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")

df = df[
    (df["order_status"] == "delivered")
    & df[TARGET].notna()
    & df["order_purchase_timestamp"].notna()
    & df["order_delivered_carrier_date"].notna()
].copy()

df[TARGET] = df[TARGET].astype(int)
if not set(df[TARGET].unique()).issubset({0, 1}):
    raise ValueError("Unexpected target values found; expected only 0 and 1.")

purchase_date = df["order_purchase_timestamp"]
handover_date = df["order_delivered_carrier_date"]
df["purchase_month"] = purchase_date.dt.month
df["purchase_weekday"] = purchase_date.dt.day_of_week
df["purchase_hour"] = purchase_date.dt.hour
df["handover_weekday"] = handover_date.dt.day_of_week
df["handover_hour"] = handover_date.dt.hour

# Chronological 70% / 15% / 15% split, matching train_model.py.
df = df.sort_values("order_purchase_timestamp").reset_index(drop=True)
n = len(df)
train_end = int(n * 0.70)
validation_end = int(n * 0.85)
train_df = df.iloc[:train_end].copy()
validation_df = df.iloc[train_end:validation_end].copy()
test_df = df.iloc[validation_end:].copy()

X_train, y_train = train_df[FEATURES], train_df[TARGET]
X_validation, y_validation = validation_df[FEATURES], validation_df[TARGET]
X_test, y_test = test_df[FEATURES], test_df[TARGET]

for split_name, labels in [
    ("training", y_train),
    ("validation", y_validation),
    ("test", y_test),
]:
    if labels.nunique() < 2:
        raise ValueError(f"The {split_name} split does not contain both target classes.")

print("\n========== CHRONOLOGICAL DATA SPLIT ==========")
for name, part in [("Training", train_df), ("Validation", validation_df), ("Test", test_df)]:
    print(f"{name}: {len(part):,} records | late rate: {part[TARGET].mean():.2%}")
    print(
        f"  {part['order_purchase_timestamp'].min()} to "
        f"{part['order_purchase_timestamp'].max()}"
    )


# ==================================================
# 3. PREPROCESSING PIPELINES
# ==================================================
def make_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipeline = Pipeline(steps=numeric_steps)

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


# ==================================================
# 4. MODEL DEFINITIONS
# ==================================================
models = {
    "Random Forest": Pipeline(
        steps=[
            ("preprocessor", make_preprocessor(scale_numeric=False)),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=16,
                    min_samples_leaf=4,
                    max_features="sqrt",
                    class_weight="balanced_subsample",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    ),
    "Logistic Regression": Pipeline(
        steps=[
            ("preprocessor", make_preprocessor(scale_numeric=True)),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=2000,
                    solver="liblinear",
                    random_state=42,
                ),
            ),
        ]
    ),
}


# ==================================================
# 5. TRAIN, SELECT THRESHOLD ON VALIDATION, TEST ONCE
# ==================================================
comparison_rows = []
detail_sections = []

for model_name, model in models.items():
    print(f"\nTraining {model_name}...")
    model.fit(X_train, y_train)

    validation_scores = model.predict_proba(X_validation)[:, 1]
    val_precision_curve, val_recall_curve, candidate_thresholds = precision_recall_curve(
        y_validation, validation_scores
    )
    if len(candidate_thresholds) == 0:
        raise ValueError(f"No threshold candidates produced for {model_name}.")

    val_f1_values = (
        2 * val_precision_curve[:-1] * val_recall_curve[:-1]
        / (val_precision_curve[:-1] + val_recall_curve[:-1] + 1e-12)
    )
    best_index = int(np.argmax(val_f1_values))
    selected_threshold = float(candidate_thresholds[best_index])

    val_predictions = (validation_scores >= selected_threshold).astype(int)
    test_scores = model.predict_proba(X_test)[:, 1]
    test_predictions = (test_scores >= selected_threshold).astype(int)

    test_precision = precision_score(y_test, test_predictions, zero_division=0)
    test_recall = recall_score(y_test, test_predictions, zero_division=0)
    test_f1 = f1_score(y_test, test_predictions, zero_division=0)
    test_confusion = confusion_matrix(y_test, test_predictions, labels=[0, 1])
    test_report = classification_report(
        y_test,
        test_predictions,
        labels=[0, 1],
        target_names=["On Time", "Late Delivery"],
        zero_division=0,
    )

    comparison_rows.append(
        {
            "model": model_name,
            "selected_threshold": selected_threshold,
            "validation_precision": precision_score(
                y_validation, val_predictions, zero_division=0
            ),
            "validation_recall": recall_score(
                y_validation, val_predictions, zero_division=0
            ),
            "validation_f1": f1_score(
                y_validation, val_predictions, zero_division=0
            ),
            "test_accuracy": accuracy_score(y_test, test_predictions),
            "test_precision": test_precision,
            "test_recall": test_recall,
            "test_f1": test_f1,
            "test_roc_auc": roc_auc_score(y_test, test_scores),
            "test_average_precision": average_precision_score(y_test, test_scores),
            "test_true_negatives": int(test_confusion[0, 0]),
            "test_false_positives": int(test_confusion[0, 1]),
            "test_false_negatives": int(test_confusion[1, 0]),
            "test_true_positives": int(test_confusion[1, 1]),
        }
    )

    detail_sections.append(
        f"{model_name}\n"
        + "=" * len(model_name)
        + f"\nSelected validation threshold: {selected_threshold:.6f}\n"
        + f"Validation F1: {f1_score(y_validation, val_predictions, zero_division=0):.4f}\n"
        + f"Test accuracy: {accuracy_score(y_test, test_predictions):.4f}\n"
        + f"Test precision: {test_precision:.4f}\n"
        + f"Test recall: {test_recall:.4f}\n"
        + f"Test F1: {test_f1:.4f}\n"
        + f"Test ROC-AUC: {roc_auc_score(y_test, test_scores):.4f}\n"
        + f"Test Average Precision: {average_precision_score(y_test, test_scores):.4f}\n\n"
        + "Confusion matrix (rows=actual, columns=predicted; labels 0, 1):\n"
        + str(test_confusion)
        + "\n\nClassification report:\n"
        + test_report
    )

    print(
        f"{model_name}: threshold={selected_threshold:.4f}, "
        f"test precision={test_precision:.4f}, "
        f"test recall={test_recall:.4f}, test F1={test_f1:.4f}"
    )


# ==================================================
# 6. SAVE COMPARISON OUTPUTS (does not overwrite RF baseline)
# ==================================================
comparison_df = pd.DataFrame(comparison_rows).sort_values(
    "validation_f1", ascending=False
)
comparison_df.to_csv(COMPARISON_FILE, index=False)

with open(DETAILS_FILE, "w", encoding="utf-8") as file:
    file.write("MODEL COMPARISON: RANDOM FOREST VS LOGISTIC REGRESSION\n")
    file.write("=" * 65 + "\n\n")
    file.write(
        "Both models use the same chronological 70% / 15% / 15% split. "
        "Each threshold is selected using validation data only. "
        "The final test set is not used for threshold selection or model selection; compare candidates using validation F1.\n\n"
    )
    file.write("Split dates:\n")
    file.write(f"Training: {train_df['order_purchase_timestamp'].min()} to {train_df['order_purchase_timestamp'].max()}\n")
    file.write(f"Validation: {validation_df['order_purchase_timestamp'].min()} to {validation_df['order_purchase_timestamp'].max()}\n")
    file.write(f"Test: {test_df['order_purchase_timestamp'].min()} to {test_df['order_purchase_timestamp'].max()}\n\n")
    file.write("COMPARISON TABLE\n")
    file.write("=" * 65 + "\n")
    file.write(comparison_df.to_string(index=False))
    file.write("\n\nDETAILED RESULTS\n")
    file.write("=" * 65 + "\n\n")
    file.write("\n\n".join(detail_sections))

print("\n========== MODEL COMPARISON COMPLETE ==========")
print(comparison_df.to_string(index=False))
print(f"\nComparison CSV: {COMPARISON_FILE}")
print(f"Detailed report: {DETAILS_FILE}")
print("\nThe existing late_delivery_model.joblib and model_evaluation.txt were not changed.")
