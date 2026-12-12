"""Rule-based order exception detection for the Olist project.

Input : Data/model_ready_orders.csv
Output: Data/exception_analysis.csv

The engine labels historical orders using fields already present in the
model-ready dataset. It does not claim to know the real operational cause of
an exception when that information is not available in the source data.
"""

from pathlib import Path
import pandas as pd
import numpy as np


# ---------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "Data"
INPUT_FILE = DATA_DIR / "model_ready_orders.csv"
OUTPUT_FILE = DATA_DIR / "exception_analysis.csv"


# ---------------------------------------------------------------------
# Load and validate data
# ---------------------------------------------------------------------
print("\nLoading model-ready orders...")

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input file not found: {INPUT_FILE}\n"
        "Run App/prepare_features.py first."
    )

df = pd.read_csv(INPUT_FILE, low_memory=False)

required_columns = ["order_id", "order_status"]
missing_columns = [column for column in required_columns if column not in df.columns]
if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

if "delivery_delay_days" not in df.columns:
    raise ValueError(
        "Missing 'delivery_delay_days'. Run App/prepare_features.py and check its output."
    )

# Keep a numeric copy for consistent comparisons.
df["delivery_delay_days"] = pd.to_numeric(
    df["delivery_delay_days"], errors="coerce"
)

# Normalise order status values without changing the original column.
status = df["order_status"].fillna("").astype(str).str.strip().str.casefold()
delay = df["delivery_delay_days"]

# ---------------------------------------------------------------------
# Define the order groups
# ---------------------------------------------------------------------
DELIVERED_STATUSES = {"delivered"}
CANCELLED_STATUSES = {"canceled", "cancelled"}
UNAVAILABLE_STATUSES = {"unavailable"}
MONITORING_STATUSES = {"created", "approved", "invoiced", "processing", "shipped"}

is_delivered = status.isin(DELIVERED_STATUSES)
is_cancelled = status.isin(CANCELLED_STATUSES)
is_unavailable = status.isin(UNAVAILABLE_STATUSES)
is_monitoring = status.isin(MONITORING_STATUSES)

# A delivered order with a known positive delay is a late-delivery exception.
is_late = is_delivered & delay.notna() & (delay > 0)

# Delivered records with no delivery-delay value need a data-quality review.
is_data_quality = is_delivered & delay.isna()

# On-time delivered orders have a known delay of zero or less.
is_on_time = is_delivered & delay.notna() & (delay <= 0)

# Unexpected statuses are conservatively placed in data-quality review.
classified = (
    is_late | is_data_quality | is_cancelled | is_unavailable |
    is_monitoring | is_on_time
)
is_other = ~classified
is_data_quality = is_data_quality | is_other

# ---------------------------------------------------------------------
# Assign exception status and category
# ---------------------------------------------------------------------
df["exception_status"] = "Data Quality Review"
df["exception_category"] = "Data Quality Review"

# Start with the non-exception group, then overwrite more specific categories.
df.loc[is_on_time, "exception_status"] = "No Confirmed Exception"
df.loc[is_on_time, "exception_category"] = "No Confirmed Exception"

df.loc[is_monitoring, "exception_status"] = "Monitoring"
df.loc[is_monitoring, "exception_category"] = "Monitoring"

df.loc[is_cancelled, "exception_status"] = "Confirmed Exception"
df.loc[is_cancelled, "exception_category"] = "Cancellation"

df.loc[is_unavailable, "exception_status"] = "Confirmed Exception"
df.loc[is_unavailable, "exception_category"] = "Unavailable"

df.loc[is_late, "exception_status"] = "Confirmed Exception"
df.loc[is_late, "exception_category"] = "Late Delivery"

# ---------------------------------------------------------------------
# Assign priority
# ---------------------------------------------------------------------
# Late-delivery thresholds are derived from positive delays in this dataset.
positive_delays = delay.loc[is_late].dropna()
if not positive_delays.empty:
    median_delay = float(positive_delays.median())
    upper_quartile_delay = float(positive_delays.quantile(0.75))
else:
    median_delay = np.nan
    upper_quartile_delay = np.nan

# Defaults for groups that do not have an operational severity ranking.
df["priority"] = "Not Applicable"
df.loc[is_monitoring | is_data_quality, "priority"] = "Low"

# Cancellation and unavailability are marked High for operational review.
df.loc[is_cancelled | is_unavailable, "priority"] = "High"

# Late deliveries are ranked by delay severity relative to this dataset.
if not positive_delays.empty:
    critical_late = is_late & (delay >= upper_quartile_delay)
    high_late = is_late & (delay >= median_delay) & ~critical_late
    medium_late = is_late & ~critical_late & ~high_late

    df.loc[medium_late, "priority"] = "Medium"
    df.loc[high_late, "priority"] = "High"
    df.loc[critical_late, "priority"] = "Critical"

# Explain how priority was assigned; thresholds are descriptive, not
# externally validated business-severity cutoffs.
df["priority_reason"] = "No confirmed exception; priority not applicable."
df.loc[is_monitoring, "priority_reason"] = (
    "Order is in an active processing status and should be monitored."
)
df.loc[is_data_quality, "priority_reason"] = (
    "Required delivery outcome information is missing or the order status is unclassified."
)
df.loc[is_cancelled | is_unavailable, "priority_reason"] = (
    "Cancellation or product-unavailability status requires operational review."
)
if not positive_delays.empty:
    df.loc[is_late & (delay < median_delay), "priority_reason"] = (
        f"Late delivery below the historical median delay ({median_delay:.2f} days); Medium priority."
    )
    df.loc[is_late & (delay >= median_delay) & (delay < upper_quartile_delay), "priority_reason"] = (
        f"Late delivery at or above the historical median ({median_delay:.2f} days); High priority."
    )
    df.loc[is_late & (delay >= upper_quartile_delay), "priority_reason"] = (
        f"Late delivery at or above the historical 75th percentile ({upper_quartile_delay:.2f} days); Critical priority."
    )

# ---------------------------------------------------------------------
# Add transparent review guidance
# ---------------------------------------------------------------------
df["possible_cause"] = "No specific cause is recorded in the available dataset."
df["immediate_action"] = "Review the order record and verify the current order status."
df["preventive_action"] = "Monitor process performance and improve the completeness of order records."

df.loc[is_late, "possible_cause"] = (
    "The recorded customer-delivery date is later than the estimated delivery date. "
    "The dataset does not identify the exact operational cause."
)
df.loc[is_late, "immediate_action"] = (
    "Review the delivery delay, carrier handover details and customer communication history."
)
df.loc[is_late, "preventive_action"] = (
    "Monitor carrier handover and transit performance; review delivery estimates and escalation rules."
)

df.loc[is_cancelled, "possible_cause"] = (
    "The order is marked canceled. A specific cancellation reason is not available in the dataset."
)
df.loc[is_cancelled, "immediate_action"] = (
    "Review the cancellation record and confirm whether any customer or payment follow-up is required."
)
df.loc[is_cancelled, "preventive_action"] = (
    "Track cancellation reasons in future operational data to identify recurring patterns."
)

df.loc[is_unavailable, "possible_cause"] = (
    "The order is marked unavailable. The precise inventory or fulfilment reason is not available in the dataset."
)
df.loc[is_unavailable, "immediate_action"] = (
    "Check product availability and contact the relevant fulfilment or seller team."
)
df.loc[is_unavailable, "preventive_action"] = (
    "Improve inventory availability updates and stock synchronisation."
)

df.loc[is_monitoring, "possible_cause"] = (
    "The order has an active, non-final status in the historical dataset."
)
df.loc[is_monitoring, "immediate_action"] = (
    "Monitor the next order-processing milestone; this historical record does not represent live status."
)
df.loc[is_monitoring, "preventive_action"] = (
    "Track processing-stage ageing and define escalation rules for overdue milestones."
)

df.loc[is_data_quality, "possible_cause"] = (
    "A delivery outcome value is missing or the order status is outside the recognised rule groups."
)
df.loc[is_data_quality, "immediate_action"] = (
    "Verify the source order record and complete or correct the missing status or delivery information."
)
df.loc[is_data_quality, "preventive_action"] = (
    "Add data-validation checks for order status and delivery timestamps."
)

# Add a simple flag that is convenient for dashboards and filters.
df["exception_detected"] = df["exception_status"].eq("Confirmed Exception")

# ---------------------------------------------------------------------
# Save output and display a reconciliation summary
# ---------------------------------------------------------------------
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_FILE, index=False)

print("\n========== EXCEPTION ANALYSIS COMPLETE ==========")
print(f"Total orders: {len(df):,}")
print("\nDetection status:")
print(df["exception_status"].value_counts(dropna=False).to_string())
print("\nException category:")
print(df["exception_category"].value_counts(dropna=False).to_string())
print("\nPriority:")
print(df["priority"].value_counts(dropna=False).to_string())
print(f"\nSaved exception analysis: {OUTPUT_FILE}")
print("\nNote: Priority thresholds are relative to the historical dataset and are not validated business SLAs.")
