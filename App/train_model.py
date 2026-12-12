import json
import joblib
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier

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
# 1. PROJECT PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "Data"
MODEL_DIR = BASE_DIR / "Models"
REPORT_DIR = BASE_DIR / "Reports"

INPUT_FILE = DATA_DIR / "model_ready_orders.csv"

MODEL_FILE = MODEL_DIR / "late_delivery_model.joblib"
METRICS_FILE = REPORT_DIR / "model_evaluation.txt"
PREDICTIONS_FILE = DATA_DIR / "late_delivery_test_predictions.csv"
IMPORTANCE_FILE = REPORT_DIR / "feature_importance.csv"
THRESHOLD_FILE = REPORT_DIR / "validation_threshold_analysis.csv"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)


# ==================================================
# 2. DEFINE FEATURES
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

CATEGORICAL_FEATURES = [
    "customer_state",
    "seller_state",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "is_late_delivery"


# ==================================================
# 3. LOAD AND PREPARE DATA
# ==================================================

print("\nLoading model-ready dataset...")

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input dataset not found: {INPUT_FILE}\n"
        "Run App/prepare_features.py before training the model."
    )

df = pd.read_csv(INPUT_FILE)

# Date-derived features are created below, so only validate source columns here.
required_columns = [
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
    "customer_state",
    "seller_state",
    TARGET,
    "order_status",
    "order_id",
    "order_purchase_timestamp",
    "order_delivered_carrier_date",
]

missing_columns = [column for column in required_columns if column not in df.columns]

if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

# Convert timestamps and target safely.
for column in ["order_purchase_timestamp", "order_delivered_carrier_date"]:
    df[column] = pd.to_datetime(df[column], errors="coerce")

df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")

# This model predicts late-delivery risk at carrier handover.
# Only historical delivered orders with a known outcome and handover time
# can be used for supervised training and retrospective evaluation.
df = df[
    (df["order_status"] == "delivered")
    & df[TARGET].notna()
    & df["order_purchase_timestamp"].notna()
    & df["order_delivered_carrier_date"].notna()
].copy()

df[TARGET] = df[TARGET].astype(int)

if not set(df[TARGET].unique()).issubset({0, 1}):
    raise ValueError("Unexpected target values found. Target must contain only 0 and 1.")

if df[TARGET].nunique() < 2:
    raise ValueError("The eligible dataset must contain both on-time and late-delivery records.")

# Create only features available at carrier handover.
purchase_date = df["order_purchase_timestamp"]
handover_date = df["order_delivered_carrier_date"]

df["purchase_month"] = purchase_date.dt.month
df["purchase_weekday"] = purchase_date.dt.day_of_week
df["purchase_hour"] = purchase_date.dt.hour

df["handover_weekday"] = handover_date.dt.day_of_week
df["handover_hour"] = handover_date.dt.hour

# Ensure the selected model features exist.
missing_features = [feature for feature in FEATURES if feature not in df.columns]
if missing_features:
    raise ValueError(f"Model features could not be created or found: {missing_features}")

print("\nDataset preparation completed.")
print("Eligible records:", len(df))
print("\nTarget distribution:")
print(df[TARGET].value_counts().sort_index())
print("\nTarget percentages:")
print((df[TARGET].value_counts(normalize=True) * 100).round(2))


# ==================================================
# 4. CHRONOLOGICAL TRAIN / VALIDATION / TEST SPLIT
# ==================================================

# Keep the newest records completely untouched until final evaluation.
# The validation set is used only to select the classification threshold.
df = df.sort_values("order_purchase_timestamp").reset_index(drop=True)

train_end = int(len(df) * 0.70)
validation_end = int(len(df) * 0.85)

train_df = df.iloc[:train_end].copy()
validation_df = df.iloc[train_end:validation_end].copy()
test_df = df.iloc[validation_end:].copy()

for split_name, split_df in [
    ("training", train_df),
    ("validation", validation_df),
    ("test", test_df),
]:
    if split_df.empty or split_df[TARGET].nunique() < 2:
        raise ValueError(
            f"The {split_name} split must contain records from both target classes."
        )

X_train = train_df[FEATURES]
y_train = train_df[TARGET]

X_validation = validation_df[FEATURES]
y_validation = validation_df[TARGET]

X_test = test_df[FEATURES]
y_test = test_df[TARGET]

print("\n========== CHRONOLOGICAL DATA SPLIT ==========")

for split_name, split_df in [
    ("Training", train_df),
    ("Validation", validation_df),
    ("Test", test_df),
]:
    print(f"\n{split_name} records: {len(split_df):,}")
    print(
        f"{split_name} date range: "
        f"{split_df['order_purchase_timestamp'].min()} to "
        f"{split_df['order_purchase_timestamp'].max()}"
    )
    print(
        f"{split_name} late-delivery rate: "
        f"{split_df[TARGET].mean() * 100:.2f}%"
    )


# ==================================================
# 5. BUILD PREPROCESSING PIPELINE
# ==================================================

numeric_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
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


# ==================================================
# 6. DEFINE AND TRAIN RANDOM FOREST MODEL
# ==================================================

random_forest = RandomForestClassifier(
    n_estimators=300,
    max_depth=16,
    min_samples_leaf=4,
    max_features="sqrt",
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1,
)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", random_forest),
    ]
)

print("\nTraining Random Forest classifier on the training split...")
model.fit(X_train, y_train)
print("Model training completed.")


# ==================================================
# 7. SELECT THRESHOLD USING VALIDATION DATA ONLY
# ==================================================

print("\nSelecting classification threshold using validation data...")

validation_risk_scores = model.predict_proba(X_validation)[:, 1]

# precision_recall_curve returns one more precision/recall point than
# thresholds. The final point has no corresponding threshold, so exclude it.
val_precision, val_recall, candidate_thresholds = precision_recall_curve(
    y_validation,
    validation_risk_scores,
)

if len(candidate_thresholds) == 0:
    raise ValueError("Could not generate validation thresholds.")

validation_f1_scores = (
    2 * val_precision[:-1] * val_recall[:-1]
    / (val_precision[:-1] + val_recall[:-1] + 1e-12)
)

best_index = int(np.nanargmax(validation_f1_scores))
selected_threshold = float(candidate_thresholds[best_index])

threshold_analysis = pd.DataFrame(
    {
        "threshold": candidate_thresholds,
        "precision": val_precision[:-1],
        "recall": val_recall[:-1],
        "f1_score": validation_f1_scores,
    }
).sort_values("f1_score", ascending=False)

threshold_analysis.to_csv(THRESHOLD_FILE, index=False)

validation_predictions = (validation_risk_scores >= selected_threshold).astype(int)

print(f"Selected threshold (validation maximum F1): {selected_threshold:.6f}")
print("Validation precision:", f"{precision_score(y_validation, validation_predictions, zero_division=0):.4f}")
print("Validation recall:   ", f"{recall_score(y_validation, validation_predictions, zero_division=0):.4f}")
print("Validation F1:       ", f"{f1_score(y_validation, validation_predictions, zero_division=0):.4f}")


# ==================================================
# 8. FINAL EVALUATION ON UNTOUCHED TEST DATA
# ==================================================

print("\nGenerating final test predictions...")

test_risk_scores = model.predict_proba(X_test)[:, 1]
test_predictions = (test_risk_scores >= selected_threshold).astype(int)

accuracy = accuracy_score(y_test, test_predictions)
precision = precision_score(y_test, test_predictions, zero_division=0)
recall = recall_score(y_test, test_predictions, zero_division=0)
f1 = f1_score(y_test, test_predictions, zero_division=0)
roc_auc = roc_auc_score(y_test, test_risk_scores)
average_precision = average_precision_score(y_test, test_risk_scores)
confusion = confusion_matrix(y_test, test_predictions, labels=[0, 1])

report = classification_report(
    y_test,
    test_predictions,
    labels=[0, 1],
    target_names=["On Time", "Late Delivery"],
    zero_division=0,
)


# ==================================================
# 9. FEATURE IMPORTANCE
# ==================================================

print("\nCalculating feature importance...")

fitted_preprocessor = model.named_steps["preprocessor"]
fitted_classifier = model.named_steps["classifier"]
feature_names = fitted_preprocessor.get_feature_names_out()

importance_df = pd.DataFrame(
    {
        "feature": feature_names,
        "importance": fitted_classifier.feature_importances_,
    }
).sort_values("importance", ascending=False)

importance_df.to_csv(IMPORTANCE_FILE, index=False)


# ==================================================
# 10. SAVE TEST PREDICTIONS
# ==================================================

test_results = pd.DataFrame(
    {
        "order_id": test_df["order_id"].values,
        "order_purchase_timestamp": test_df["order_purchase_timestamp"].values,
        "actual_late": y_test.values,
        "predicted_late": test_predictions,
        "late_delivery_risk_score": (test_risk_scores * 100).round(2),
        "classification_threshold": selected_threshold,
    }
)

test_results.to_csv(PREDICTIONS_FILE, index=False)


# ==================================================
# 11. SAVE TRAINED MODEL AND METADATA
# ==================================================

model_bundle = {
    "model": model,
    "features": FEATURES,
    "numeric_features": NUMERIC_FEATURES,
    "categorical_features": CATEGORICAL_FEATURES,
    "target": TARGET,
    "prediction_stage": "Carrier handover",
    "classification_threshold": selected_threshold,
    "threshold_selection_method": "Maximum F1 on chronological validation split",
    "training_scope": "Historical delivered orders with known outcomes and carrier handover timestamps",
    "risk_score_note": "Risk score is an uncalibrated model score, not a calibrated probability.",
}

joblib.dump(model_bundle, MODEL_FILE)


# ==================================================
# 12. SAVE EVALUATION REPORT
# ==================================================

metrics = {
    "eligible_records": int(len(df)),
    "training_records": int(len(train_df)),
    "validation_records": int(len(validation_df)),
    "testing_records": int(len(test_df)),
    "threshold_selection_method": "Maximum F1 on validation split",
    "selected_classification_threshold": selected_threshold,
    "validation_precision_at_selected_threshold": float(
        precision_score(y_validation, validation_predictions, zero_division=0)
    ),
    "validation_recall_at_selected_threshold": float(
        recall_score(y_validation, validation_predictions, zero_division=0)
    ),
    "validation_f1_at_selected_threshold": float(
        f1_score(y_validation, validation_predictions, zero_division=0)
    ),
    "test_accuracy": float(accuracy),
    "test_precision": float(precision),
    "test_recall": float(recall),
    "test_f1_score": float(f1),
    "test_roc_auc": float(roc_auc),
    "test_average_precision": float(average_precision),
    "test_confusion_matrix": confusion.tolist(),
    "train_date_start": str(train_df["order_purchase_timestamp"].min()),
    "train_date_end": str(train_df["order_purchase_timestamp"].max()),
    "validation_date_start": str(validation_df["order_purchase_timestamp"].min()),
    "validation_date_end": str(validation_df["order_purchase_timestamp"].max()),
    "test_date_start": str(test_df["order_purchase_timestamp"].min()),
    "test_date_end": str(test_df["order_purchase_timestamp"].max()),
    "evaluation_note": (
        "The model is trained and evaluated retrospectively on historical delivered orders. "
        "The threshold is selected using validation data only; the test split is held out. "
        "Risk scores are not calibrated probabilities."
    ),
}

with open(METRICS_FILE, "w", encoding="utf-8") as file:
    file.write("RANDOM FOREST MODEL EVALUATION\n")
    file.write("=" * 55 + "\n\n")
    file.write(json.dumps(metrics, indent=4))
    file.write("\n\nFINAL TEST CLASSIFICATION REPORT\n")
    file.write("=" * 55 + "\n")
    file.write(report)
    file.write("\n\nTOP 15 IMPORTANT FEATURES\n")
    file.write("=" * 55 + "\n")
    file.write(importance_df.head(15).to_string(index=False))


# ==================================================
# 13. DISPLAY RESULTS
# ==================================================

print("\n========== VALIDATION THRESHOLD ==========")
print(f"Selected threshold: {selected_threshold:.6f}")
print(f"Validation Precision: {precision_score(y_validation, validation_predictions, zero_division=0):.4f}")
print(f"Validation Recall:    {recall_score(y_validation, validation_predictions, zero_division=0):.4f}")
print(f"Validation F1:        {f1_score(y_validation, validation_predictions, zero_division=0):.4f}")

print("\n========== FINAL TEST EVALUATION ==========")
print(f"Accuracy:          {accuracy:.4f}")
print(f"Precision:         {precision:.4f}")
print(f"Recall:            {recall:.4f}")
print(f"F1 Score:          {f1:.4f}")
print(f"ROC-AUC:           {roc_auc:.4f}")
print(f"Average Precision: {average_precision:.4f}")

print("\nConfusion Matrix (rows=actual, columns=predicted; labels 0, 1):")
print(confusion)

print("\nFinal Test Classification Report:")
print(report)

print("\nTop 10 Important Features:")
print(importance_df.head(10).to_string(index=False))

print("\n========== SAVED FILES ==========")
print("Model:", MODEL_FILE)
print("Evaluation:", METRICS_FILE)
print("Test predictions:", PREDICTIONS_FILE)
print("Feature importance:", IMPORTANCE_FILE)
print("Validation threshold analysis:", THRESHOLD_FILE)

print("\n========== TRAINING COMPLETE ==========")
