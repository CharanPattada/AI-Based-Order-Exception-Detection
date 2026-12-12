"""Run local data/model/workflow checks for the Order Exception Detection project.

Run from the project root with the virtual environment activated:
    python App/run_project_checks.py
"""
from pathlib import Path
import sqlite3
import sys

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "Data"
MODEL_DIR = BASE_DIR / "Models"
EXCEPTION_FILE = DATA_DIR / "exception_analysis.csv"
MODEL_READY_FILE = DATA_DIR / "model_ready_orders.csv"
MODEL_FILE = MODEL_DIR / "late_delivery_logistic_model.joblib"
WORKFLOW_DB = DATA_DIR / "order_workflow.db"

checks = []


def check(name: str, passed: bool, detail: str) -> None:
    checks.append((name, bool(passed), detail))


def main() -> int:
    print("\nORDER EXCEPTION DETECTION — PROJECT CHECKS")
    print("=" * 58)

    for name, path in [
        ("Exception analysis CSV", EXCEPTION_FILE),
        ("Model-ready orders CSV", MODEL_READY_FILE),
        ("Logistic Regression model", MODEL_FILE),
    ]:
        check(f"{name} exists", path.exists(), str(path))

    exceptions = None
    orders = None
    if EXCEPTION_FILE.exists():
        try:
            exceptions = pd.read_csv(EXCEPTION_FILE, low_memory=False)
            check("Exception CSV loads", True, f"{len(exceptions):,} rows, {len(exceptions.columns)} columns")
        except Exception as exc:
            check("Exception CSV loads", False, f"{type(exc).__name__}: {exc}")
    else:
        check("Exception CSV loads", False, "File is missing")

    if MODEL_READY_FILE.exists():
        try:
            orders = pd.read_csv(MODEL_READY_FILE, low_memory=False)
            check("Model-ready CSV loads", True, f"{len(orders):,} rows, {len(orders.columns)} columns")
        except Exception as exc:
            check("Model-ready CSV loads", False, f"{type(exc).__name__}: {exc}")
    else:
        check("Model-ready CSV loads", False, "File is missing")

    if exceptions is not None:
        required = {"order_id", "exception_status", "exception_category", "priority"}
        missing = sorted(required - set(exceptions.columns))
        check("Exception CSV required columns", not missing, "All present" if not missing else f"Missing: {missing}")
        if "order_id" in exceptions.columns:
            ids = exceptions["order_id"].astype(str).str.strip()
            dupes = int(ids.duplicated().sum())
            blanks = int(ids.isin(["", "nan", "None"]).sum())
            check("Exception order IDs unique", dupes == 0, f"Duplicates: {dupes:,}")
            check("Exception order IDs populated", blanks == 0, f"Blank/missing: {blanks:,}")
        if "exception_status" in exceptions.columns:
            status_counts = exceptions["exception_status"].fillna("").astype(str).str.strip().value_counts()
            total_labeled = int(status_counts.sum())
            check("Exception status labels cover all rows", total_labeled == len(exceptions), f"Labeled: {total_labeled:,} / {len(exceptions):,}")
            print("\nException status counts:")
            for status, count in status_counts.items():
                print(f"  {status}: {count:,}")

    if orders is not None:
        required = {
            "order_id", "order_purchase_timestamp", "order_delivered_carrier_date",
            "expected_delivery_days", "is_late_delivery",
        }
        missing = sorted(required - set(orders.columns))
        check("Model-ready required columns", not missing, "All present" if not missing else f"Missing: {missing}")
        if "order_id" in orders.columns:
            dupes = int(orders["order_id"].astype(str).duplicated().sum())
            check("Model-ready order IDs unique", dupes == 0, f"Duplicates: {dupes:,}")
        if exceptions is not None and "order_id" in exceptions.columns and "order_id" in orders.columns:
            ex_ids = set(exceptions["order_id"].astype(str).str.strip())
            order_ids = set(orders["order_id"].astype(str).str.strip())
            overlap = len(ex_ids & order_ids)
            check("Dataset order IDs align", overlap == len(ex_ids) == len(order_ids), f"Shared: {overlap:,}; exceptions: {len(ex_ids):,}; model-ready: {len(order_ids):,}")

    bundle = None
    if MODEL_FILE.exists():
        try:
            bundle = joblib.load(MODEL_FILE)
            required_keys = {"model", "features", "numeric_features", "classification_threshold"}
            missing_keys = sorted(required_keys - set(bundle.keys()))
            check("Model bundle loads and has required keys", not missing_keys, "Required keys present" if not missing_keys else f"Missing: {missing_keys}")
        except Exception as exc:
            check("Model bundle loads and has required keys", False, f"{type(exc).__name__}: {exc}")

    if bundle is not None:
        try:
            threshold = float(bundle["classification_threshold"])
            check("Model threshold within [0, 1]", 0 <= threshold <= 1, f"Threshold: {threshold:.6f}")
        except Exception as exc:
            check("Model threshold within [0, 1]", False, f"{type(exc).__name__}: {exc}")

        if orders is not None:
            try:
                sample = orders.copy()
                sample["order_purchase_timestamp"] = pd.to_datetime(sample["order_purchase_timestamp"], errors="coerce")
                sample["order_delivered_carrier_date"] = pd.to_datetime(sample["order_delivered_carrier_date"], errors="coerce")
                sample = sample[
                    sample["order_purchase_timestamp"].notna()
                    & sample["order_delivered_carrier_date"].notna()
                ].head(100).copy()
                purchase = sample["order_purchase_timestamp"]
                handover = sample["order_delivered_carrier_date"]
                sample["purchase_month"] = purchase.dt.month
                sample["purchase_weekday"] = purchase.dt.day_of_week
                sample["purchase_hour"] = purchase.dt.hour
                sample["handover_weekday"] = handover.dt.day_of_week
                sample["handover_hour"] = handover.dt.hour
                features = list(bundle["features"])
                missing_features = [col for col in features if col not in sample.columns]
                if missing_features:
                    raise ValueError(f"Missing model inputs: {missing_features}")
                probabilities = bundle["model"].predict_proba(sample[features])[:, 1]
                valid = len(probabilities) > 0 and bool(((probabilities >= 0) & (probabilities <= 1)).all())
                check("Logistic model inference smoke test", valid, f"Scored {len(probabilities):,} sample orders")
            except Exception as exc:
                check("Logistic model inference smoke test", False, f"{type(exc).__name__}: {exc}")

    if WORKFLOW_DB.exists():
        try:
            with sqlite3.connect(WORKFLOW_DB) as connection:
                result = connection.execute("SELECT COUNT(*) FROM order_workflow").fetchone()
            check("Workflow SQLite table readable", True, f"Saved workflow records: {int(result[0]):,}")
        except Exception as exc:
            check("Workflow SQLite table readable", False, f"{type(exc).__name__}: {exc}")
    else:
        check("Workflow SQLite database exists", False, "Run the Streamlit app once to create it")

    print("\nCHECK RESULTS")
    print("-" * 58)
    for name, passed, detail in checks:
        print(f"{'PASS' if passed else 'FAIL'} | {name} | {detail}")

    passed_count = sum(1 for _, passed, _ in checks if passed)
    failed_count = len(checks) - passed_count
    print("-" * 58)
    print(f"Summary: {passed_count} passed, {failed_count} failed, {len(checks)} total")
    print("Note: ML outputs are retrospective and uncalibrated; these checks are technical validation, not proof of operational effectiveness.")
    return 0 if failed_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
