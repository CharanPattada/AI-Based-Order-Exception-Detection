import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "Data"

input_file = DATA_DIR / "consolidated_orders.csv"

print("Loading consolidated dataset...")

df = pd.read_csv(input_file)

# Convert date columns into datetime format
date_columns = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date"
]

for column in date_columns:
    df[column] = pd.to_datetime(df[column], errors="coerce")

print("Creating analytical features...")

# Time taken for order approval
df["approval_wait_hours"] = (
    df["order_approved_at"] -
    df["order_purchase_timestamp"]
).dt.total_seconds() / 3600

# Time taken to hand over order to carrier
df["purchase_to_carrier_hours"] = (
    df["order_delivered_carrier_date"] -
    df["order_purchase_timestamp"]
).dt.total_seconds() / 3600

# Actual delivery duration
df["delivery_days"] = (
    df["order_delivered_customer_date"] -
    df["order_purchase_timestamp"]
).dt.total_seconds() / 86400

# Expected delivery duration
df["expected_delivery_days"] = (
    df["order_estimated_delivery_date"] -
    df["order_purchase_timestamp"]
).dt.total_seconds() / 86400

# Delivery delay in days
df["delivery_delay_days"] = (
    df["order_delivered_customer_date"] -
    df["order_estimated_delivery_date"]
).dt.total_seconds() / 86400

# Identify late deliveries without incorrectly labeling
# records with missing delivery information as on-time.

df["is_late_delivery"] = np.nan

valid_delivery_records = (
    (df["order_status"] == "delivered")
    & df["delivery_delay_days"].notna()
)

df.loc[valid_delivery_records, "is_late_delivery"] = (
    df.loc[valid_delivery_records, "delivery_delay_days"] > 0
).astype(int)

# Categorize current order status
df["exception_category"] = np.select(
    [
        df["order_status"] == "canceled",
        df["order_status"] == "unavailable",
        df["is_late_delivery"] == 1
    ],
    [
        "Cancellation",
        "Unavailable",
        "Late Delivery"
    ],
    default="No Confirmed Exception"
)

# Save the feature dataset
output_file = DATA_DIR / "model_ready_orders.csv"

df.to_csv(output_file, index=False)

print("\n========== FEATURE ENGINEERING RESULTS ==========")

print("Dataset shape:", df.shape)

print("\nLate delivery distribution:")
print(df["is_late_delivery"].value_counts(dropna=False))

print("\nException category distribution:")
print(df["exception_category"].value_counts())

print("\nMissing values in important features:")
print(
    df[
        [
            "approval_wait_hours",
            "purchase_to_carrier_hours",
            "delivery_days",
            "delivery_delay_days"
        ]
    ].isnull().sum()
)

print("\nSaved file:", output_file)

print("\n========== FEATURE ENGINEERING COMPLETE ==========")