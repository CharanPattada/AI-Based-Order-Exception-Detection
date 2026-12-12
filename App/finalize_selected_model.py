"""Train and save the selected Logistic Regression model.

Uses the same chronological 70% / 15% / 15% split and feature
engineering as compare_models_fixed.py. The threshold is selected on
validation data only; the test set is used only for final evaluation.

Outputs are saved separately so the existing Random Forest baseline
artifacts are not overwritten.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ==================================================
# 1. PROJECT PATHS
# ==================================================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "Data"
MODEL_DIR = BASE_DIR / "Models"
REPORT_DIR = BASE_DIR / "Reports"

INPUT_FILE = DATA_DIR / "model_ready_orders.csv"
MODEL_FILE = MODEL_DIR / "late_delivery_logistic_model.joblib"
METRICS_FILE = REPORT_DIR / "logistic_regression_evaluation.txt"
PREDICTIONS_FILE = DATA_DIR / "late_delivery_logistic_test_predictions.csv"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)


# ==================================================
# 2. FEATURES (must match comparison script)
# ==================================================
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

DERIVED_DATE_FEATURES = {
    "purchase_month",
    "purchase_weekday",
    "purchase_hour",
    "handover_weekday",
    "handover_hour",
}


# ==================================================
# 3. LOAD AND PREPARE DATA
# ==================================================
print("\nLoading model-ready dataset...")
df = pd.read_csv(INPUT_FILE)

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
    raise ValueError(f"Missing required columns in model-ready dataset: {missing}")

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

# Use the exact same chronological split as the model comparison.
df = df.sort_values("order_purchase_timestamp").reset_index(drop=True)
n_records = len(df)
train_end = int(n_records * 0.70)
validation_end = int(n_records * 0.85)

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
for name, part in [
    ("Training", train_df),
    ("Validation", validation_df),
    ("Test", test_df),
]:
    print(
        f"{name}: {len(part):,} records | late rate: {part[TARGET].mean():.2%}"
    )
    print(
        f"  {part['order_purchase_timestamp'].min()} to "
        f"{part['order_purchase_timestamp'].max()}"
    )


# ==================================================
# 4. BUILD AND TRAIN LOGISTIC REGRESSION
# ==================================================
numeric_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ]
)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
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
)

print("\nTraining selected Logistic Regression model...")
model.fit(X_train, y_train)
print("Model training completed.")


# ==================================================
# 5. SELECT THRESHOLD USING VALIDATION ONLY
# ==================================================
print("\nSelecting classification threshold using validation data...")
validation_scores = model.predict_proba(X_validation)[:, 1]
val_precision_curve, val_recall_curve, candidate_thresholds = precision_recall_curve(
    y_validation, validation_scores
)
if len(candidate_thresholds) == 0:
    raise ValueError("No threshold candidates were generated.")

val_f1_values = (
    2 * val_precision_curve[:-1] * val_recall_curve[:-1]
    / (val_precision_curve[:-1] + val_recall_curve[:-1] + 1e-12)
)
best_index = int(np.argmax(val_f1_values))
selected_threshold = float(candidate_thresholds[best_index])
validation_predictions = (validation_scores >= selected_threshold).astype(int)

validation_precision = precision_score(
    y_validation, validation_predictions, zero_division=0
)
validation_recall = recall_score(
    y_validation, validation_predictions, zero_division=0
)
validation_f1 = f1_score(y_validation, validation_predictions, zero_division=0)


# ==================================================
# 6. FINAL TEST EVALUATION (threshold is now fixed)
# ==================================================
print("\nEvaluating once on the untouched test split...")
test_scores = model.predict_proba(X_test)[:, 1]
test_predictions = (test_scores >= selected_threshold).astype(int)

accuracy = accuracy_score(y_test, test_predictions)
precision = precision_score(y_test, test_predictions, zero_division=0)
recall = recall_score(y_test, test_predictions, zero_division=0)
f1 = f1_score(y_test, test_predictions, zero_division=0)
roc_auc = roc_auc_score(y_test, test_scores)
average_precision = average_precision_score(y_test, test_scores)
confusion = confusion_matrix(y_test, test_predictions, labels=[0, 1])
report = classification_report(
    y_test,
    test_predictions,
    labels=[0, 1],
    target_names=["On Time", "Late Delivery"],
    zero_division=0,
)


# ==================================================
# 7. SAVE SELECTED MODEL BUNDLE
# ==================================================
model_bundle = {
    "model": model,
    "model_name": "Logistic Regression",
    "features": FEATURES,
    "numeric_features": NUMERIC_FEATURES,
    "categorical_features": CATEGORICAL_FEATURES,
    "target": TARGET,
    "prediction_stage": "Carrier handover",
    "classification_threshold": selected_threshold,
    "risk_score_note": "Raw model score; it is not a calibrated probability.",
    "selection_method": "Maximum F1 on chronological validation split",
    "training_date_start": str(train_df["order_purchase_timestamp"].min()),
    "training_date_end": str(train_df["order_purchase_timestamp"].max()),
}
joblib.dump(model_bundle, MODEL_FILE)


# ==================================================
# 8. SAVE TEST PREDICTIONS
# ==================================================
test_results = pd.DataFrame(
    {
        "order_id": test_df["order_id"].values,
        "order_purchase_timestamp": test_df["order_purchase_timestamp"].values,
        "actual_late": y_test.values,
        "predicted_late": test_predictions,
        "late_delivery_risk_score": (test_scores * 100).round(2),
    }
)
test_results.to_csv(PREDICTIONS_FILE, index=False)


# ==================================================
# 9. SAVE EVALUATION REPORT
# ==================================================
metrics = {
    "model": "Logistic Regression",
    "eligible_records": int(len(df)),
    "training_records": int(len(train_df)),
    "validation_records": int(len(validation_df)),
    "testing_records": int(len(test_df)),
    "selected_threshold": selected_threshold,
    "validation_precision": float(validation_precision),
    "validation_recall": float(validation_recall),
    "validation_f1": float(validation_f1),
    "test_accuracy": float(accuracy),
    "test_precision": float(precision),
    "test_recall": float(recall),
    "test_f1": float(f1),
    "test_roc_auc": float(roc_auc),
    "test_average_precision": float(average_precision),
    "test_confusion_matrix": confusion.tolist(),
    "training_date_start": str(train_df["order_purchase_timestamp"].min()),
    "training_date_end": str(train_df["order_purchase_timestamp"].max()),
    "validation_date_start": str(validation_df["order_purchase_timestamp"].min()),
    "validation_date_end": str(validation_df["order_purchase_timestamp"].max()),
    "test_date_start": str(test_df["order_purchase_timestamp"].min()),
    "test_date_end": str(test_df["order_purchase_timestamp"].max()),
}

with open(METRICS_FILE, "w", encoding="utf-8") as file:
    file.write("SELECTED LOGISTIC REGRESSION MODEL EVALUATION\n")
    file.write("=" * 55 + "\n\n")
    file.write(json.dumps(metrics, indent=4))
    file.write("\n\nFINAL TEST CLASSIFICATION REPORT\n")
    file.write("=" * 55 + "\n")
    file.write(report)


# ==================================================
# 10. DISPLAY SUMMARY
# ==================================================
print("\n========== SELECTED MODEL ==========")
print("Model: Logistic Regression")
print(f"Selected validation threshold: {selected_threshold:.6f}")
print(f"Validation precision: {validation_precision:.4f}")
print(f"Validation recall:    {validation_recall:.4f}")
print(f"Validation F1:         {validation_f1:.4f}")

print("\n========== FINAL TEST EVALUATION ==========")
print(f"Accuracy:          {accuracy:.4f}")
print(f"Precision:         {precision:.4f}")
print(f"Recall:            {recall:.4f}")
print(f"F1 Score:          {f1:.4f}")
print(f"ROC-AUC:           {roc_auc:.4f}")
print(f"Average Precision: {average_precision:.4f}")
print("\nConfusion Matrix (rows=actual, columns=predicted; labels 0, 1):")
print(confusion)
print("\nClassification Report:")
print(report)

print("\n========== SAVED FILES ==========")
print("Model:", MODEL_FILE)
print("Evaluation:", METRICS_FILE)
print("Test predictions:", PREDICTIONS_FILE)
print("\n========== FINAL MODEL TRAINING COMPLETE ==========")
