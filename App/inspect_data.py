import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "Data"

print("Loading datasets...")

orders = pd.read_csv(DATA_DIR / "olist_orders_dataset.csv")
customers = pd.read_csv(DATA_DIR / "olist_customers_dataset.csv")
items = pd.read_csv(DATA_DIR / "olist_order_items_dataset.csv")
payments = pd.read_csv(DATA_DIR / "olist_order_payments_dataset.csv")
reviews = pd.read_csv(DATA_DIR / "olist_order_reviews_dataset.csv")
products = pd.read_csv(DATA_DIR / "olist_products_dataset.csv")
sellers = pd.read_csv(DATA_DIR / "olist_sellers_dataset.csv")
categories = pd.read_csv(
    DATA_DIR / "product_category_name_translation.csv"
)

print("Aggregating order items...")

item_summary = items.groupby("order_id").agg(
    total_items=("order_item_id", "count"),
    total_price=("price", "sum"),
    total_freight=("freight_value", "sum"),
    seller_count=("seller_id", "nunique")
).reset_index()

print("Aggregating payments...")

payment_summary = payments.groupby("order_id").agg(
    total_payment=("payment_value", "sum"),
    payment_count=("payment_sequential", "count"),
    payment_types=("payment_type", "nunique")
).reset_index()

print("Aggregating reviews...")

review_summary = reviews.groupby("order_id").agg(
    average_review_score=("review_score", "mean")
).reset_index()

print("Preparing product information...")

item_products = items.merge(
    products[["product_id", "product_category_name"]],
    on="product_id",
    how="left"
)

item_products = item_products.merge(
    categories,
    on="product_category_name",
    how="left"
)

product_summary = item_products.groupby("order_id").agg(
    product_categories=("product_category_name_english", "nunique")
).reset_index()

print("Merging all datasets...")

data = orders.merge(customers, on="customer_id", how="left")

data = data.merge(item_summary, on="order_id", how="left")
data = data.merge(payment_summary, on="order_id", how="left")
data = data.merge(review_summary, on="order_id", how="left")
data = data.merge(product_summary, on="order_id", how="left")

data = data.merge(
    item_products[["order_id", "seller_id"]].drop_duplicates("order_id"),
    on="order_id",
    how="left"
)

data = data.merge(
    sellers[["seller_id", "seller_city", "seller_state"]],
    on="seller_id",
    how="left"
)

output_file = DATA_DIR / "consolidated_orders.csv"

data.to_csv(output_file, index=False)

print("\n========== CONSOLIDATION RESULTS ==========")
print("Final dataset shape:", data.shape)
print("Unique orders:", data["order_id"].nunique())
print("Duplicate order IDs:", data["order_id"].duplicated().sum())
print("Saved to:", output_file)

print("\nSample records:")
print(data.head())

print("\n========== COMPLETE ==========")