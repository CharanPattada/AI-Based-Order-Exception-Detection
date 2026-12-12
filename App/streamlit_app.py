from pathlib import Path
from datetime import datetime
import sqlite3
import joblib
import pandas as pd
import streamlit as st

# ------------------------------------------------------------
# Project paths
# ------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "Data"
MODEL_DIR = BASE_DIR / "Models"

EXCEPTION_FILE = DATA_DIR / "exception_analysis.csv"
MODEL_READY_FILE = DATA_DIR / "model_ready_orders.csv"
LOGISTIC_MODEL_FILE = MODEL_DIR / "late_delivery_logistic_model.joblib"
WORKFLOW_DB = DATA_DIR / "order_workflow.db"

st.set_page_config(
    page_title="Order Exception Detection & Prioritization",
    page_icon="📦",
    layout="wide",
)

st.title("📦 AI-Based Order Exception Detection and Prioritization")
st.caption("MCA Major Project | Historical Olist e-commerce dataset")


# ------------------------------------------------------------
# Data-loading helpers
# ------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_csv(path_text: str, modified_ns: int):
    """Load a CSV; file modification time invalidates the cached copy."""
    path = Path(path_text)
    if not path.exists():
        return None, f"File not found: {path}"
    try:
        return pd.read_csv(path, low_memory=False), None
    except Exception as exc:
        return None, f"Could not read {path.name}: {exc}"


def file_mtime_ns(path: Path) -> int:
    return path.stat().st_mtime_ns if path.exists() else 0


def find_column(df: pd.DataFrame, candidates):
    """Find a column using case-insensitive exact-name matching."""
    lookup = {str(col).strip().lower(): col for col in df.columns}
    for candidate in candidates:
        match = lookup.get(candidate.lower())
        if match is not None:
            return match
    return None


def normalized_counts(series: pd.Series):
    return (
        series.dropna().astype(str).str.strip().str.casefold().value_counts().to_dict()
    )


def normalized_text(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip().str.casefold()


def init_workflow_db() -> None:
    """Create the local SQLite table used to retain order-review actions."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(WORKFLOW_DB) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS order_workflow (
                order_id TEXT PRIMARY KEY,
                workflow_status TEXT NOT NULL DEFAULT 'New',
                assigned_to TEXT NOT NULL DEFAULT '',
                action_notes TEXT NOT NULL DEFAULT '',
                resolution_notes TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL
            )
            """
        )


def get_workflow_record(order_id: str) -> dict:
    """Return the saved workflow fields for one order, or sensible defaults."""
    with sqlite3.connect(WORKFLOW_DB) as connection:
        connection.row_factory = sqlite3.Row
        row = connection.execute(
            "SELECT * FROM order_workflow WHERE order_id = ?", (str(order_id),)
        ).fetchone()
    if row is None:
        return {
            "workflow_status": "New",
            "assigned_to": "",
            "action_notes": "",
            "resolution_notes": "",
            "updated_at": "Not saved yet",
        }
    return dict(row)


def save_workflow_record(
    order_id: str,
    workflow_status: str,
    assigned_to: str,
    action_notes: str,
    resolution_notes: str,
) -> None:
    """Insert or update a persistent review record for an order."""
    updated_at = datetime.now().astimezone().isoformat(timespec="seconds")
    with sqlite3.connect(WORKFLOW_DB) as connection:
        connection.execute(
            """
            INSERT INTO order_workflow (
                order_id, workflow_status, assigned_to, action_notes,
                resolution_notes, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(order_id) DO UPDATE SET
                workflow_status = excluded.workflow_status,
                assigned_to = excluded.assigned_to,
                action_notes = excluded.action_notes,
                resolution_notes = excluded.resolution_notes,
                updated_at = excluded.updated_at
            """,
            (str(order_id), workflow_status, assigned_to, action_notes,
             resolution_notes, updated_at),
        )


def load_workflow_log() -> pd.DataFrame:
    """Load all saved workflow actions, most recently updated first."""
    with sqlite3.connect(WORKFLOW_DB) as connection:
        return pd.read_sql_query(
            """
            SELECT order_id, workflow_status, assigned_to, action_notes,
                   resolution_notes, updated_at
            FROM order_workflow
            ORDER BY updated_at DESC
            """,
            connection,
        )


init_workflow_db()


@st.cache_data(show_spinner="Scoring eligible historical orders with Logistic Regression...")
def score_orders_for_handover(
    data_path_text: str,
    data_modified_ns: int,
    model_path_text: str,
    model_modified_ns: int,
):
    """Score orders at carrier handover without using delivery outcomes as features."""
    data = pd.read_csv(data_path_text, low_memory=False)
    bundle = joblib.load(model_path_text)

    required_bundle_keys = {
        "model", "features", "numeric_features", "classification_threshold"
    }
    missing_bundle_keys = required_bundle_keys.difference(bundle.keys())
    if missing_bundle_keys:
        raise ValueError(
            "The saved model bundle is missing keys: "
            + ", ".join(sorted(missing_bundle_keys))
        )

    purchase_col = "order_purchase_timestamp"
    handover_col = "order_delivered_carrier_date"
    if purchase_col not in data.columns or handover_col not in data.columns:
        raise ValueError(
            f"The dataset must contain {purchase_col} and {handover_col}."
        )

    data[purchase_col] = pd.to_datetime(data[purchase_col], errors="coerce")
    data[handover_col] = pd.to_datetime(data[handover_col], errors="coerce")

    # Carrier handover is the prediction point. The later delivery outcome and
    # is_late_delivery target are not used to select rows or create model inputs.
    scorable = data[
        data[purchase_col].notna() & data[handover_col].notna()
    ].copy()

    threshold = float(bundle["classification_threshold"])
    if scorable.empty:
        return pd.DataFrame(), threshold, 0

    purchase_date = scorable[purchase_col]
    handover_date = scorable[handover_col]
    scorable["purchase_month"] = purchase_date.dt.month
    scorable["purchase_weekday"] = purchase_date.dt.day_of_week
    scorable["purchase_hour"] = purchase_date.dt.hour
    scorable["handover_weekday"] = handover_date.dt.day_of_week
    scorable["handover_hour"] = handover_date.dt.hour

    feature_columns = list(bundle["features"])
    missing_features = [col for col in feature_columns if col not in scorable.columns]
    if missing_features:
        raise ValueError(
            "The model requires feature columns not found in model_ready_orders.csv: "
            + ", ".join(missing_features)
        )

    for column in bundle["numeric_features"]:
        scorable[column] = pd.to_numeric(scorable[column], errors="coerce")

    X_score = scorable[feature_columns].copy()
    model = bundle["model"]
    raw_scores = model.predict_proba(X_score)[:, 1]

    results = pd.DataFrame(index=scorable.index)
    if "order_id" in scorable.columns:
        results["order_id"] = scorable["order_id"].astype(str)
    else:
        results["order_id"] = scorable.index.astype(str)

    results["order_status"] = (
        scorable["order_status"].astype(str)
        if "order_status" in scorable.columns else "Unknown"
    )
    results["order_purchase_timestamp"] = scorable[purchase_col]
    results["carrier_handover_timestamp"] = scorable[handover_col]
    if "expected_delivery_days" in scorable.columns:
        results["expected_delivery_days"] = scorable["expected_delivery_days"]

    results["late_delivery_model_score"] = (raw_scores * 100).round(2)
    results["model_flag"] = raw_scores >= threshold
    results["model_result"] = results["model_flag"].map(
        {True: "Flagged for review", False: "Below model threshold"}
    )

    results = results.sort_values(
        "late_delivery_model_score", ascending=False
    ).reset_index(drop=True)
    return results, threshold, len(scorable)


# ------------------------------------------------------------
# Load project data and identify exception fields
# ------------------------------------------------------------
exceptions, exception_error = load_csv(
    str(EXCEPTION_FILE), file_mtime_ns(EXCEPTION_FILE)
)
orders, orders_error = load_csv(
    str(MODEL_READY_FILE), file_mtime_ns(MODEL_READY_FILE)
)

status_col = priority_col = category_col = order_id_col = None
if exceptions is not None:
    status_col = find_column(
        exceptions,
        ["exception_status", "status", "detection_status", "exception_result", "exception_state"],
    )
    priority_col = find_column(
        exceptions, ["priority", "priority_level", "risk_priority"]
    )
    category_col = find_column(
        exceptions, ["exception_category", "category", "exception_type", "issue_type"]
    )
    order_id_col = find_column(exceptions, ["order_id", "orderid", "order id"])


# ------------------------------------------------------------
# Sidebar navigation
# ------------------------------------------------------------
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Choose a page",
    [
        "Overview",
        "Management Dashboard",
        "Exception Records",
        "ML Risk Analysis",
        "Unified Prioritization",
        "Order Workflow",
        "System Health & Testing",
        "Dataset Preview",
        "Project Information",
    ],
)

with st.sidebar.expander("Data and model files", expanded=False):
    st.write("Exception analysis:", "✅ Found" if exceptions is not None else "❌ Missing")
    st.write("Model-ready orders:", "✅ Found" if orders is not None else "❌ Missing")
    st.write("Logistic model:", "✅ Found" if LOGISTIC_MODEL_FILE.exists() else "❌ Missing")
    if exceptions is not None:
        st.caption(f"Detected status column: {status_col or 'Not identified'}")


# ------------------------------------------------------------
# Helper to obtain the combined rule-based and ML view
# ------------------------------------------------------------
def build_unified_queue():
    """Join rule-engine labels and ML scores while keeping their meanings separate."""
    if exceptions is None:
        raise RuntimeError(exception_error or "Exception analysis data is unavailable.")
    if not LOGISTIC_MODEL_FILE.exists():
        raise FileNotFoundError(f"Logistic model not found: {LOGISTIC_MODEL_FILE}")
    if not MODEL_READY_FILE.exists():
        raise FileNotFoundError(f"Model-ready dataset not found: {MODEL_READY_FILE}")
    if order_id_col is None:
        raise ValueError("The exception analysis file does not contain an order ID column.")

    ml_results, threshold, scored_count = score_orders_for_handover(
        str(MODEL_READY_FILE),
        file_mtime_ns(MODEL_READY_FILE),
        str(LOGISTIC_MODEL_FILE),
        file_mtime_ns(LOGISTIC_MODEL_FILE),
    )

    rules = exceptions.copy()
    rules["_join_order_id"] = rules[order_id_col].astype(str).str.strip()
    rules = rules.drop_duplicates(subset=["_join_order_id"], keep="first")

    if ml_results.empty:
        ml = pd.DataFrame(columns=[
            "_join_order_id", "late_delivery_model_score", "model_flag", "model_result"
        ])
    else:
        ml = ml_results[[
            "order_id", "late_delivery_model_score", "model_flag", "model_result"
        ]].copy()
        ml["_join_order_id"] = ml["order_id"].astype(str).str.strip()
        ml = ml.drop(columns=["order_id"]).drop_duplicates(
            subset=["_join_order_id"], keep="first"
        )

    combined = rules.merge(ml, on="_join_order_id", how="left", validate="one_to_one")
    combined["model_flag"] = combined["model_flag"].fillna(False).astype(bool)
    combined["model_result"] = combined["model_result"].fillna("Not scored")

    if status_col:
        status_values = normalized_text(combined[status_col])
    else:
        status_values = pd.Series("", index=combined.index)

    confirmed_mask = status_values.eq("confirmed exception")
    monitoring_mask = status_values.eq("monitoring")
    quality_mask = status_values.eq("data quality review")
    model_mask = combined["model_flag"]

    # A record enters the unified queue if either the rule engine identifies
    # a non-normal state or the ML model flags it for review.
    # Assign the reason by precedence so monitoring/data-quality records that
    # are also ML-flagged are NOT incorrectly counted as "ML-only".
    rule_review_mask = confirmed_mask | monitoring_mask | quality_mask
    queue_mask = rule_review_mask | model_mask
    combined["review_queue_reason"] = "No current review flag"

    combined.loc[confirmed_mask & model_mask, "review_queue_reason"] = (
        "Rule-confirmed exception + ML flagged"
    )
    combined.loc[confirmed_mask & ~model_mask, "review_queue_reason"] = (
        "Rule-confirmed exception"
    )
    combined.loc[monitoring_mask & model_mask, "review_queue_reason"] = (
        "Monitoring + ML flagged"
    )
    combined.loc[monitoring_mask & ~model_mask, "review_queue_reason"] = (
        "Monitoring"
    )
    combined.loc[quality_mask & model_mask, "review_queue_reason"] = (
        "Data quality review + ML flagged"
    )
    combined.loc[quality_mask & ~model_mask, "review_queue_reason"] = (
        "Data quality review"
    )
    combined.loc[~rule_review_mask & model_mask, "review_queue_reason"] = (
        "ML-only review flag"
    )

    combined["in_review_queue"] = queue_mask

    # Keep rule priority separate from ML result. Rule priorities are based on
    # this historical dataset's distribution, not validated business SLAs.
    combined["rule_based_priority"] = (
        combined[priority_col].fillna("Not Applicable").astype(str)
        if priority_col else "Not available"
    )
    combined["rule_based_status"] = (
        combined[status_col].fillna("Not available").astype(str)
        if status_col else "Not available"
    )
    combined["rule_based_category"] = (
        combined[category_col].fillna("Not specified").astype(str)
        if category_col else "Not specified"
    )

    if "order_id" not in combined.columns:
        combined["order_id"] = combined["_join_order_id"]

    return combined, threshold, scored_count


# ------------------------------------------------------------
# Overview
# ------------------------------------------------------------
if page == "Overview":
    st.header("Project Overview")
    st.write(
        "This application combines rule-based order exception analysis with a "
        "historically evaluated machine-learning model to support review and "
        "prioritization of potentially problematic orders."
    )

    if exceptions is None:
        st.error(exception_error)
    else:
        total = len(exceptions)
        counts = normalized_counts(exceptions[status_col]) if status_col else {}
        confirmed = int(counts.get("confirmed exception", 0))
        monitoring = int(counts.get("monitoring", 0))
        data_quality = int(counts.get("data quality review", 0))
        no_exception = int(counts.get("no confirmed exception", 0))

        metric_columns = st.columns(5)
        metric_columns[0].metric("Orders analysed", f"{total:,}")
        metric_columns[1].metric("Confirmed exceptions", f"{confirmed:,}" if status_col else "Not available")
        metric_columns[2].metric("Monitoring", f"{monitoring:,}" if status_col else "Not available")
        metric_columns[3].metric("Data quality reviews", f"{data_quality:,}" if status_col else "Not available")
        metric_columns[4].metric("No confirmed exception", f"{no_exception:,}" if status_col else "Not available")

        confirmed_rows = exceptions.copy()
        if status_col:
            confirmed_rows = confirmed_rows[
                normalized_text(confirmed_rows[status_col]).eq("confirmed exception")
            ]

        st.subheader("Confirmed exception summary")
        left, right = st.columns(2)
        with left:
            if category_col and not confirmed_rows.empty:
                summary = (
                    confirmed_rows[category_col].fillna("Not specified").astype(str)
                    .value_counts().rename_axis("Exception category").to_frame("Orders")
                )
                st.write("Confirmed exceptions by category")
                st.bar_chart(summary)
            else:
                st.info("No confirmed exception category data is available.")
        with right:
            if priority_col and not confirmed_rows.empty:
                summary = confirmed_rows[priority_col].fillna("Not specified").astype(str).value_counts()
                summary = summary[
                    ~summary.index.str.casefold().isin({"not applicable", "n/a", "none", "nan", ""})
                ]
                if not summary.empty:
                    st.write("Confirmed exceptions by rule-based priority")
                    st.bar_chart(summary.rename_axis("Priority").to_frame("Orders"))
                else:
                    st.info("No applicable priority values are available.")
            else:
                st.info("No confirmed exception priority data is available.")

        st.subheader("Latest confirmed exception records")
        st.dataframe(confirmed_rows.head(15), use_container_width=True, hide_index=True)

    if orders is not None:
        st.caption(f"Model-ready dataset available: {len(orders):,} rows and {len(orders.columns)} columns.")
    elif orders_error:
        st.warning(orders_error)


# ------------------------------------------------------------
# Management dashboard: operational summary and workflow analytics
# ------------------------------------------------------------
elif page == "Management Dashboard":
    st.header("Management Dashboard")
    st.write(
        "A management-level view of rule-based exceptions, machine-learning review flags, "
        "and manually recorded workflow activity. These are historical demonstration metrics, "
        "not live service-level or business-performance measures."
    )
    st.info(
        "Interpret rule-based exceptions and ML review flags as separate signals. "
        "ML scores are uncalibrated, and priority bands are relative to the historical dataset."
    )

    try:
        unified, threshold, scored_count = build_unified_queue()
        workflow_log = load_workflow_log()

        status_values = normalized_text(unified[status_col]) if status_col else pd.Series("", index=unified.index)
        confirmed = unified[status_values.eq("confirmed exception")].copy()
        queue = unified[unified["in_review_queue"]].copy()
        ml_flagged_count = int(unified["model_flag"].sum())
        ml_only_count = int((queue["review_queue_reason"] == "ML-only review flag").sum())

        if workflow_log.empty:
            workflow_status_values = pd.Series(dtype="object")
            open_workflows = 0
            closed_workflows = 0
        else:
            workflow_status_values = normalized_text(workflow_log["workflow_status"])
            closed_set = {"resolved", "closed - not actionable"}
            closed_workflows = int(workflow_status_values.isin(closed_set).sum())
            open_workflows = int((~workflow_status_values.isin(closed_set)).sum())

        st.subheader("Management snapshot")
        metrics = st.columns(5)
        metrics[0].metric("Orders analysed", f"{len(unified):,}")
        metrics[1].metric("Rule-confirmed exceptions", f"{len(confirmed):,}")
        metrics[2].metric("ML review flags", f"{ml_flagged_count:,}")
        metrics[3].metric("Combined review queue", f"{len(queue):,}")
        metrics[4].metric("Open workflow cases", f"{open_workflows:,}")
        st.caption(
            f"ML scores available for {scored_count:,} orders. Validation-selected score threshold: "
            f"{threshold:.4f}. ML-only review flags: {ml_only_count:,}."
        )

        st.divider()
        st.subheader("Exception and review composition")
        chart_a, chart_b = st.columns(2)
        with chart_a:
            if category_col and not confirmed.empty:
                category_summary = (
                    confirmed[category_col].fillna("Not specified").astype(str)
                    .value_counts().rename_axis("Confirmed exception category").to_frame("Orders")
                )
                st.write("Confirmed exceptions by category")
                st.bar_chart(category_summary)
            else:
                st.info("No confirmed exception categories are available.")
        with chart_b:
            if priority_col and not confirmed.empty:
                priority_summary = confirmed[priority_col].fillna("Not specified").astype(str).value_counts()
                priority_summary = priority_summary[
                    ~priority_summary.index.astype(str).str.casefold().isin(
                        {"not applicable", "n/a", "none", "nan", ""}
                    )
                ]
                if not priority_summary.empty:
                    st.write("Confirmed exceptions by rule-based priority")
                    st.bar_chart(priority_summary.rename_axis("Priority").to_frame("Orders"))
                else:
                    st.info("No applicable rule-based priority values are available.")
            else:
                st.info("No rule-based priority information is available.")

        st.subheader("Combined review queue")
        left, right = st.columns(2)
        with left:
            reason_summary = (
                queue["review_queue_reason"].value_counts()
                .rename_axis("Review basis").to_frame("Orders")
            )
            st.write("Orders by review basis")
            st.bar_chart(reason_summary)
        with right:
            priority_values = queue["rule_based_priority"].astype(str).value_counts()
            priority_values = priority_values[
                ~priority_values.index.str.casefold().isin(
                    {"not applicable", "n/a", "none", "nan", ""}
                )
            ]
            if not priority_values.empty:
                st.write("Review queue by rule-based priority")
                st.bar_chart(priority_values.rename_axis("Priority").to_frame("Orders"))
            else:
                st.info("No rule-based priorities are present in the review queue.")

        st.divider()
        st.subheader("Historical exception trend")
        date_col = find_column(
            unified,
            ["order_purchase_timestamp", "purchase_timestamp", "order_date"],
        )
        if date_col and not confirmed.empty:
            trend = confirmed[[date_col]].copy()
            trend[date_col] = pd.to_datetime(trend[date_col], errors="coerce")
            trend = trend.dropna(subset=[date_col])
            if not trend.empty:
                trend["Purchase month"] = trend[date_col].dt.to_period("M").astype(str)
                monthly = (
                    trend.groupby("Purchase month").size()
                    .rename("Confirmed exceptions").to_frame()
                )
                st.line_chart(monthly)
                st.caption("Counts are grouped by purchase month for the historical dataset; they are not a forecast.")
            else:
                st.info("Purchase timestamps are unavailable for a monthly trend.")
        else:
            st.info("A purchase timestamp column was not found for the exception trend.")

        st.divider()
        st.subheader("Workflow workload")
        if workflow_log.empty:
            st.info("No workflow records have been saved yet. Use Order Workflow to record assignments and outcomes.")
        else:
            wf_left, wf_right = st.columns(2)
            with wf_left:
                status_summary = (
                    workflow_log["workflow_status"].fillna("Unspecified").astype(str)
                    .value_counts().rename_axis("Workflow status").to_frame("Orders")
                )
                st.write("Cases by workflow status")
                st.bar_chart(status_summary)
            with wf_right:
                assigned = workflow_log["assigned_to"].fillna("").astype(str).str.strip()
                assigned = assigned.replace("", "Unassigned").value_counts()
                st.write("Cases by assigned owner")
                st.bar_chart(assigned.rename_axis("Assigned owner").to_frame("Orders"))
            wf_metrics = st.columns(3)
            wf_metrics[0].metric("Orders with workflow records", f"{len(workflow_log):,}")
            wf_metrics[1].metric("Open / active", f"{open_workflows:,}")
            wf_metrics[2].metric("Resolved / closed", f"{closed_workflows:,}")

        st.divider()
        st.subheader("Management review extract")
        preferred = [
            "order_id", "rule_based_status", "rule_based_category", "rule_based_priority",
            "late_delivery_model_score", "model_result", "review_queue_reason",
        ]
        shown = [column for column in preferred if column in queue.columns]
        st.dataframe(queue[shown].head(100), use_container_width=True, hide_index=True)
        st.download_button(
            "Download management review extract (first 100 rows) as CSV",
            data=queue[shown].head(100).to_csv(index=False).encode("utf-8"),
            file_name="management_review_extract.csv",
            mime="text/csv",
        )
    except Exception as exc:
        st.error("Could not create the management dashboard.")
        st.exception(exc)


# ------------------------------------------------------------
# Exception Records
# ------------------------------------------------------------
elif page == "Exception Records":
    st.header("Exception Records")
    if exceptions is None:
        st.error(exception_error)
    else:
        filtered = exceptions.copy()
        if status_col:
            include_other = st.checkbox(
                "Include monitoring, data-quality and non-exception orders",
                value=False,
                help="By default, this page focuses on orders marked Confirmed Exception.",
            )
            if not include_other:
                filtered = filtered[
                    normalized_text(filtered[status_col]).eq("confirmed exception")
                ]
        else:
            st.warning("Could not identify the exception status field; showing all records.")

        base_view_count = len(filtered)
        f1, f2, f3 = st.columns(3)
        with f1:
            if category_col:
                values = sorted(filtered[category_col].dropna().astype(str).unique().tolist())
                selected = st.multiselect("Exception category", values, default=values)
                filtered = filtered[filtered[category_col].astype(str).isin(selected)]
        with f2:
            if priority_col:
                values = sorted(filtered[priority_col].dropna().astype(str).unique().tolist())
                selected = st.multiselect("Priority", values, default=values)
                filtered = filtered[filtered[priority_col].astype(str).isin(selected)]
        with f3:
            if status_col:
                values = sorted(filtered[status_col].dropna().astype(str).unique().tolist())
                selected = st.multiselect("Detection status", values, default=values)
                filtered = filtered[filtered[status_col].astype(str).isin(selected)]

        search_text = st.text_input("Search by order ID", placeholder="Enter an order ID")
        if search_text.strip() and order_id_col:
            filtered = filtered[
                filtered[order_id_col].astype(str).str.contains(
                    search_text.strip(), case=False, na=False
                )
            ]

        st.write(
            f"Showing **{len(filtered):,}** of **{base_view_count:,}** records "
            "in the selected status scope."
        )
        st.dataframe(filtered, use_container_width=True, hide_index=True)
        st.download_button(
            "Download filtered exceptions as CSV",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="filtered_order_exceptions.csv",
            mime="text/csv",
        )


# ------------------------------------------------------------
# ML Risk Analysis
# ------------------------------------------------------------
elif page == "ML Risk Analysis":
    st.header("Late-Delivery ML Risk Analysis")
    st.write(
        "This page applies the saved Logistic Regression model to historical orders "
        "with a recorded carrier-handover timestamp. The prediction stage is carrier handover."
    )
    st.info(
        "Model scores are uncalibrated model outputs, not guaranteed real-world probabilities. "
        "The model was trained and evaluated retrospectively on Olist historical data (2016–2018)."
    )

    if not LOGISTIC_MODEL_FILE.exists():
        st.error(f"Saved Logistic Regression model not found: {LOGISTIC_MODEL_FILE}")
    elif not MODEL_READY_FILE.exists():
        st.error(f"Model-ready dataset not found: {MODEL_READY_FILE}")
    else:
        try:
            results, threshold, scored_count = score_orders_for_handover(
                str(MODEL_READY_FILE),
                file_mtime_ns(MODEL_READY_FILE),
                str(LOGISTIC_MODEL_FILE),
                file_mtime_ns(LOGISTIC_MODEL_FILE),
            )
            if results.empty:
                st.warning("No orders have both purchase and carrier-handover timestamps.")
            else:
                flagged = results[results["model_flag"]]
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Orders scored", f"{scored_count:,}")
                c2.metric("Flagged for review", f"{len(flagged):,}")
                c3.metric("Below model threshold", f"{scored_count - len(flagged):,}")
                c4.metric("Validation-selected threshold", f"{threshold:.4f}")

                st.caption(
                    "The threshold was selected on the validation split by maximum F1. "
                    "It is applied consistently here; do not interpret the score as a calibrated probability."
                )

                f1, f2 = st.columns([2, 1])
                with f1:
                    search_order = st.text_input(
                        "Search by order ID", key="ml_order_search", placeholder="Enter an order ID"
                    )
                with f2:
                    flag_filter = st.selectbox(
                        "Model result", ["All orders", "Flagged for review", "Below model threshold"]
                    )

                visible = results.copy()
                if flag_filter == "Flagged for review":
                    visible = visible[visible["model_flag"]]
                elif flag_filter == "Below model threshold":
                    visible = visible[~visible["model_flag"]]
                if search_order.strip():
                    visible = visible[
                        visible["order_id"].astype(str).str.contains(
                            search_order.strip(), case=False, na=False
                        )
                    ]

                st.write(f"Showing **{len(visible):,}** of **{scored_count:,}** scored orders.")
                st.dataframe(
                    visible.drop(columns=["model_flag"]),
                    use_container_width=True,
                    hide_index=True,
                )
                st.download_button(
                    "Download ML risk results as CSV",
                    data=visible.drop(columns=["model_flag"]).to_csv(index=False).encode("utf-8"),
                    file_name="late_delivery_ml_risk_results.csv",
                    mime="text/csv",
                )

                if search_order.strip():
                    if visible.empty:
                        st.warning("No scored order matched that search.")
                    else:
                        selected_row = visible.iloc[0]
                        st.subheader("Selected order model assessment")
                        a, b, c = st.columns(3)
                        a.metric("Order ID", str(selected_row["order_id"]))
                        b.metric("Model score", f"{selected_row['late_delivery_model_score']:.2f}/100")
                        c.metric("Model result", selected_row["model_result"])
        except Exception as exc:
            st.error("Could not generate ML risk scores.")
            st.exception(exc)


# ------------------------------------------------------------
# Unified Prioritization: rule-based exceptions + ML risk
# ------------------------------------------------------------
elif page == "Unified Prioritization":
    st.header("Unified Order Prioritization")
    st.write(
        "This view brings together the rule engine's exception labels and the Logistic Regression "
        "model's late-delivery review flags. The two signals remain separate so an ML alert is "
        "not misrepresented as a confirmed exception."
    )
    st.info(
        "Historical demonstration only: model scores are uncalibrated and the rule-based "
        "priority bands are relative to this dataset, not validated operational SLAs."
    )

    try:
        unified, threshold, scored_count = build_unified_queue()
        if unified.empty:
            st.warning("No order records are available for the unified view.")
        else:
            if status_col:
                statuses = normalized_text(unified[status_col])
                confirmed_count = int(statuses.eq("confirmed exception").sum())
                monitoring_count = int(statuses.eq("monitoring").sum())
                quality_count = int(statuses.eq("data quality review").sum())
            else:
                confirmed_count = monitoring_count = quality_count = 0

            model_flag_count = int(unified["model_flag"].sum())
            queue = unified[unified["in_review_queue"]].copy()
            ml_only_count = int(
                (queue["review_queue_reason"] == "ML-only review flag").sum()
            )

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Orders analysed", f"{len(unified):,}")
            m2.metric("Rule-confirmed exceptions", f"{confirmed_count:,}")
            m3.metric("ML flagged for review", f"{model_flag_count:,}")
            m4.metric("ML-only review flags", f"{ml_only_count:,}")
            m5.metric("Combined review queue", f"{len(queue):,}")

            st.caption(
                f"ML scoring covered {scored_count:,} orders with both purchase and carrier-handover "
                f"timestamps. Validation-selected model-score threshold: {threshold:.4f}."
            )

            st.subheader("Review queue")
            st.write(
                "The queue includes rule-confirmed exceptions, monitoring and data-quality records, "
                "plus orders flagged by the ML model. Normal orders below the ML threshold are excluded."
            )

            queue_search = st.text_input(
                "Search unified queue by order ID",
                key="unified_order_search",
                placeholder="Enter an order ID",
            )
            f1, f2, f3 = st.columns(3)
            with f1:
                reason_values = sorted(queue["review_queue_reason"].dropna().astype(str).unique())
                selected_reasons = st.multiselect(
                    "Review basis", reason_values, default=reason_values, key="unified_reasons"
                )
            with f2:
                priority_values = sorted(
                    queue["rule_based_priority"].dropna().astype(str).unique()
                )
                selected_priorities = st.multiselect(
                    "Rule-based priority", priority_values,
                    default=priority_values, key="unified_priorities"
                )
            with f3:
                category_values = sorted(
                    queue["rule_based_category"].dropna().astype(str).unique()
                )
                selected_categories = st.multiselect(
                    "Rule-based category", category_values,
                    default=category_values, key="unified_categories"
                )

            visible_queue = queue[
                queue["review_queue_reason"].astype(str).isin(selected_reasons)
                & queue["rule_based_priority"].astype(str).isin(selected_priorities)
                & queue["rule_based_category"].astype(str).isin(selected_categories)
            ].copy()
            if queue_search.strip():
                visible_queue = visible_queue[
                    visible_queue["order_id"].astype(str).str.contains(
                        queue_search.strip(), case=False, na=False
                    )
                ]

            preferred_columns = [
                "order_id",
                "rule_based_status",
                "rule_based_category",
                "rule_based_priority",
                "priority_reason",
                "late_delivery_model_score",
                "model_result",
                "review_queue_reason",
                "possible_cause",
                "immediate_action",
                "preventive_action",
            ]
            display_columns = [col for col in preferred_columns if col in visible_queue.columns]
            st.write(f"Showing **{len(visible_queue):,}** of **{len(queue):,}** records in the combined review queue.")
            st.dataframe(
                visible_queue[display_columns],
                use_container_width=True,
                hide_index=True,
            )
            st.download_button(
                "Download unified review queue as CSV",
                data=visible_queue[display_columns].to_csv(index=False).encode("utf-8"),
                file_name="unified_order_review_queue.csv",
                mime="text/csv",
            )

            if queue_search.strip():
                if visible_queue.empty:
                    st.warning("No order in the current filtered review queue matched that ID.")
                else:
                    selected = visible_queue.iloc[0]
                    st.subheader("Selected order review")
                    a, b, c = st.columns(3)
                    a.metric("Order ID", str(selected["order_id"]))
                    a2 = selected.get("rule_based_priority", "Not available")
                    b.metric("Rule-based priority", str(a2))
                    score_value = selected.get("late_delivery_model_score")
                    c.metric(
                        "ML model score",
                        f"{float(score_value):.2f}/100" if pd.notna(score_value) else "Not scored",
                    )
                    st.markdown(f"**Rule status:** {selected.get('rule_based_status', 'Not available')}")
                    st.markdown(f"**Exception category:** {selected.get('rule_based_category', 'Not available')}")
                    st.markdown(f"**Review basis:** {selected.get('review_queue_reason', 'Not available')}")
                    if "priority_reason" in selected.index:
                        st.markdown(f"**Priority explanation:** {selected.get('priority_reason', '')}")
                    if "possible_cause" in selected.index:
                        st.markdown(f"**Possible cause (dataset-based):** {selected.get('possible_cause', '')}")
                    if "immediate_action" in selected.index:
                        st.markdown(f"**Suggested review action:** {selected.get('immediate_action', '')}")
                    if "preventive_action" in selected.index:
                        st.markdown(f"**Preventive suggestion:** {selected.get('preventive_action', '')}")

            st.subheader("Queue composition")
            chart_left, chart_right = st.columns(2)
            with chart_left:
                reason_summary = queue["review_queue_reason"].value_counts().rename_axis("Review basis").to_frame("Orders")
                st.write("Orders by review basis")
                st.bar_chart(reason_summary)
            with chart_right:
                priority_summary = queue["rule_based_priority"].value_counts()
                priority_summary = priority_summary[
                    ~priority_summary.index.str.casefold().isin({"not applicable", "n/a", "none", "nan", ""})
                ]
                if not priority_summary.empty:
                    st.write("Orders by rule-based priority")
                    st.bar_chart(priority_summary.rename_axis("Rule-based priority").to_frame("Orders"))
                else:
                    st.info("No applicable rule-based priorities are present in the review queue.")

            st.caption(
                f"Additional context: {monitoring_count:,} monitoring records and "
                f"{quality_count:,} data-quality review records are included when present. "
                "Rule priority and ML flag are separate indicators; do not treat either as a guarantee of outcome."
            )
    except Exception as exc:
        st.error("Could not build the unified prioritization view.")
        st.exception(exc)


# ------------------------------------------------------------
# Order workflow: persist review ownership, actions and resolution notes
# ------------------------------------------------------------
elif page == "Order Workflow":
    st.header("Order Management Workflow")
    st.write(
        "Search an order in the combined review queue, review the rule-based and ML signals, "
        "then record its owner, action, and resolution status. Workflow updates are saved "
        "locally in a SQLite database under the Data folder."
    )
    st.info(
        "This is a project demonstration workflow. It does not connect to a live order-management "
        "system or change the original Olist dataset."
    )

    try:
        unified, threshold, scored_count = build_unified_queue()
        workflow_queue = unified[unified["in_review_queue"]].copy()

        # Place higher rule-based priorities first, then use the ML score as a
        # secondary ordering signal. These bands remain historical indicators.
        priority_rank = {
            "critical": 0,
            "high": 1,
            "medium": 2,
            "low": 3,
            "not applicable": 4,
        }
        workflow_queue["_priority_rank"] = (
            workflow_queue["rule_based_priority"].astype(str).str.casefold()
            .map(priority_rank).fillna(5)
        )
        workflow_queue["_model_score_sort"] = pd.to_numeric(
            workflow_queue.get("late_delivery_model_score", pd.Series(index=workflow_queue.index, dtype=float)),
            errors="coerce"
        ).fillna(-1)
        workflow_queue = workflow_queue.sort_values(
            ["_priority_rank", "_model_score_sort"],
            ascending=[True, False]
        ).drop(columns=["_priority_rank", "_model_score_sort"])

        st.caption(
            f"Review queue: {len(workflow_queue):,} orders | "
            f"ML model threshold: {threshold:.4f} | "
            f"Orders with model scores: {scored_count:,}."
        )

        search_order = st.text_input(
            "Search an order ID from the review queue",
            key="workflow_order_search",
            placeholder="Paste or type an order ID"
        )

        if search_order.strip():
            matches = workflow_queue[
                workflow_queue["order_id"].astype(str).str.contains(
                    search_order.strip(), case=False, na=False
                )
            ].copy()

            if matches.empty:
                st.warning("No order in the combined review queue matched that search.")
            else:
                if len(matches) > 1:
                    order_options = matches["order_id"].astype(str).drop_duplicates().tolist()[:50]
                    selected_order_id = st.selectbox(
                        "Select the order to manage", order_options, key="workflow_selected_order"
                    )
                    selected_row = matches[
                        matches["order_id"].astype(str).eq(selected_order_id)
                    ].iloc[0]
                else:
                    selected_row = matches.iloc[0]
                    selected_order_id = str(selected_row["order_id"])

                st.subheader("Order assessment")
                score_value = selected_row.get("late_delivery_model_score")
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Order ID", selected_order_id[:18] + ("…" if len(selected_order_id) > 18 else ""))
                col2.metric("Rule-based priority", str(selected_row.get("rule_based_priority", "Not available")))
                col3.metric(
                    "ML model score",
                    f"{float(score_value):.2f}/100" if pd.notna(score_value) else "Not scored"
                )
                col4.metric("Review basis", str(selected_row.get("review_queue_reason", "Not available")))

                st.markdown(f"**Rule status:** {selected_row.get('rule_based_status', 'Not available')}")
                st.markdown(f"**Exception category:** {selected_row.get('rule_based_category', 'Not available')}")
                if str(selected_row.get("review_queue_reason", "")) == "ML-only review flag":
                    st.markdown(
                        "**Interpretation:** This order is flagged by the ML model only. "
                        "This is a review signal, not a confirmed late-delivery exception or a known cause."
                    )
                    possible_cause = (
                        "The model identified a pattern associated with late deliveries in historical data. "
                        "The available source data does not establish the operational cause for this order."
                    )
                    immediate_action = (
                        "Review carrier handover details, delivery estimate and subsequent tracking history "
                        "before taking action."
                    )
                    preventive_action = (
                        "Monitor carrier and delivery performance and investigate recurring process delays."
                    )
                else:
                    possible_cause = str(selected_row.get("possible_cause", "No cause information available."))
                    immediate_action = str(selected_row.get("immediate_action", "Review the order record."))
                    preventive_action = str(selected_row.get("preventive_action", "Monitor process performance."))

                with st.expander("Possible cause and recommended actions", expanded=True):
                    st.markdown(f"**Possible cause / evidence:** {possible_cause}")
                    st.markdown(f"**Suggested immediate action:** {immediate_action}")
                    st.markdown(f"**Preventive suggestion:** {preventive_action}")

                saved = get_workflow_record(selected_order_id)
                st.subheader("Review and resolution tracking")
                st.caption(f"Last saved: {saved['updated_at']}")

                status_options = [
                    "New",
                    "In Progress",
                    "Awaiting Seller",
                    "Awaiting Carrier",
                    "Awaiting Customer",
                    "Resolved",
                    "Closed - Not Actionable",
                ]
                with st.form("order_workflow_update_form"):
                    current_status = saved.get("workflow_status", "New")
                    status_index = status_options.index(current_status) if current_status in status_options else 0
                    new_status = st.selectbox(
                        "Workflow status", status_options, index=status_index
                    )
                    assigned_to = st.text_input(
                        "Assigned to", value=saved.get("assigned_to", ""),
                        placeholder="e.g. Order Management Team"
                    )
                    action_notes = st.text_area(
                        "Action notes", value=saved.get("action_notes", ""),
                        placeholder="Record the review performed or follow-up action."
                    )
                    resolution_notes = st.text_area(
                        "Resolution notes", value=saved.get("resolution_notes", ""),
                        placeholder="Record the outcome when the case is resolved or closed."
                    )
                    save_clicked = st.form_submit_button("Save workflow update", type="primary")

                if save_clicked:
                    if new_status == "Resolved" and not resolution_notes.strip():
                        st.warning("Please add resolution notes before marking this order as Resolved.")
                    else:
                        save_workflow_record(
                            selected_order_id, new_status, assigned_to.strip(),
                            action_notes.strip(), resolution_notes.strip()
                        )
                        st.success("Workflow update saved successfully.")
                        st.rerun()
        else:
            st.info("Enter an order ID above to open its review and workflow record.")

        st.divider()
        st.subheader("Saved workflow activity")
        workflow_log = load_workflow_log()
        if workflow_log.empty:
            st.info("No workflow updates have been saved yet. Search for an order above to create the first record.")
        else:
            resolved_statuses = {"resolved", "closed - not actionable"}
            status_values = workflow_log["workflow_status"].astype(str).str.casefold()
            open_count = int((~status_values.isin(resolved_statuses)).sum())
            resolved_count = int(status_values.isin(resolved_statuses).sum())
            log_col1, log_col2, log_col3 = st.columns(3)
            log_col1.metric("Orders with workflow records", f"{len(workflow_log):,}")
            log_col2.metric("Open / active", f"{open_count:,}")
            log_col3.metric("Resolved / closed", f"{resolved_count:,}")
            st.dataframe(
                workflow_log.drop(columns=["action_notes", "resolution_notes"]),
                use_container_width=True, hide_index=True
            )
            st.download_button(
                "Download workflow activity as CSV",
                data=workflow_log.to_csv(index=False).encode("utf-8"),
                file_name="order_workflow_activity.csv",
                mime="text/csv",
            )

    except Exception as exc:
        st.error("Could not load the order workflow.")
        st.exception(exc)


# ------------------------------------------------------------
# System health and project validation checks
# ------------------------------------------------------------
elif page == "System Health & Testing":
    st.header("System Health & Testing")
    st.write(
        "Run repeatable checks on the processed datasets, trained model bundle, "
        "SQLite workflow store, and the application's combined review queue."
    )
    st.info(
        "These checks validate file availability, schema and basic data integrity. "
        "They do not establish live business effectiveness or guarantee model predictions."
    )

    checks = []

    def record_check(name, passed, details, level="PASS"):
        checks.append({
            "Check": name,
            "Result": ("PASS" if passed else level),
            "Details": str(details),
        })

    # File and data loading checks
    record_check("Exception analysis file exists", EXCEPTION_FILE.exists(), EXCEPTION_FILE)
    record_check("Model-ready dataset file exists", MODEL_READY_FILE.exists(), MODEL_READY_FILE)
    record_check("Logistic Regression model file exists", LOGISTIC_MODEL_FILE.exists(), LOGISTIC_MODEL_FILE)
    record_check("Workflow SQLite database exists", WORKFLOW_DB.exists(), WORKFLOW_DB)

    if exceptions is not None:
        record_check("Exception analysis CSV loads", True, f"{len(exceptions):,} rows; {len(exceptions.columns)} columns")
        record_check("Exception order ID column exists", order_id_col is not None, order_id_col or "No order ID column detected")
        if order_id_col:
            exception_ids = exceptions[order_id_col].astype(str).str.strip()
            duplicates = int(exception_ids.duplicated().sum())
            missing_ids = int(exception_ids.isin(["", "nan", "None"]).sum())
            record_check("Exception order IDs are unique", duplicates == 0, f"Duplicate IDs: {duplicates:,}")
            record_check("Exception order IDs are populated", missing_ids == 0, f"Blank/missing IDs: {missing_ids:,}")
        if status_col:
            observed_statuses = set(normalized_text(exceptions[status_col]).unique())
            expected_statuses = {
                "confirmed exception", "monitoring", "data quality review", "no confirmed exception"
            }
            missing_statuses = sorted(expected_statuses - observed_statuses)
            record_check(
                "Expected rule-engine statuses are present",
                len(missing_statuses) == 0,
                "All four statuses present" if not missing_statuses else "Missing: " + ", ".join(missing_statuses),
            )
            counts_total = int(exceptions[status_col].notna().sum())
            record_check(
                "Exception status labels cover all rows",
                counts_total == len(exceptions),
                f"Non-empty status labels: {counts_total:,} / {len(exceptions):,}",
            )
        else:
            record_check("Exception status column detected", False, "No recognised status column found")
    else:
        record_check("Exception analysis CSV loads", False, exception_error or "Load failed")

    if orders is not None:
        record_check("Model-ready CSV loads", True, f"{len(orders):,} rows; {len(orders.columns)} columns")
        required_order_columns = [
            "order_id", "order_purchase_timestamp", "order_delivered_carrier_date",
            "expected_delivery_days", "is_late_delivery",
        ]
        missing_order_columns = [col for col in required_order_columns if col not in orders.columns]
        record_check(
            "Model-ready required columns exist",
            not missing_order_columns,
            "All required columns present" if not missing_order_columns else "Missing: " + ", ".join(missing_order_columns),
        )
        if "order_id" in orders.columns:
            duplicates = int(orders["order_id"].astype(str).duplicated().sum())
            record_check("Model-ready order IDs are unique", duplicates == 0, f"Duplicate IDs: {duplicates:,}")
        if exceptions is not None and order_id_col and "order_id" in orders.columns:
            exception_set = set(exceptions[order_id_col].astype(str).str.strip())
            order_set = set(orders["order_id"].astype(str).str.strip())
            overlap = len(exception_set.intersection(order_set))
            record_check(
                "Exception and model-ready order IDs align",
                overlap == len(exception_set) == len(order_set),
                f"Shared IDs: {overlap:,}; exception IDs: {len(exception_set):,}; model-ready IDs: {len(order_set):,}",
            )
    else:
        record_check("Model-ready CSV loads", False, orders_error or "Load failed")

    # Validate the saved sklearn bundle and threshold.
    if LOGISTIC_MODEL_FILE.exists():
        try:
            bundle = joblib.load(LOGISTIC_MODEL_FILE)
            required_keys = {"model", "features", "numeric_features", "classification_threshold"}
            missing_keys = sorted(required_keys - set(bundle.keys()))
            record_check(
                "Logistic model bundle structure",
                not missing_keys,
                "Required keys present" if not missing_keys else "Missing keys: " + ", ".join(missing_keys),
            )
            if not missing_keys:
                threshold_value = float(bundle["classification_threshold"])
                record_check(
                    "Saved model threshold is valid",
                    0 <= threshold_value <= 1,
                    f"Threshold: {threshold_value:.6f}",
                )
                feature_names = list(bundle["features"])
                derived_features = {
                    "purchase_month", "purchase_weekday", "purchase_hour",
                    "handover_weekday", "handover_hour",
                }
                base_missing = [
                    name for name in feature_names
                    if name not in derived_features and orders is not None and name not in orders.columns
                ]
                record_check(
                    "Model input features are available or derived",
                    not base_missing,
                    "All model inputs can be assembled" if not base_missing else "Missing: " + ", ".join(base_missing),
                )
        except Exception as exc:
            record_check("Logistic model bundle can be loaded", False, f"{type(exc).__name__}: {exc}")
    else:
        record_check("Logistic model bundle can be loaded", False, "Model file is missing")

    # SQLite check
    try:
        workflow_log = load_workflow_log()
        record_check("Workflow SQLite table is readable", True, f"{len(workflow_log):,} saved workflow records")
        if not workflow_log.empty:
            duplicate_workflows = int(workflow_log["order_id"].astype(str).duplicated().sum())
            record_check("Workflow records have unique order IDs", duplicate_workflows == 0, f"Duplicate workflow IDs: {duplicate_workflows:,}")
    except Exception as exc:
        record_check("Workflow SQLite table is readable", False, f"{type(exc).__name__}: {exc}")

    # Full integration check: joins rule records and model flags.
    try:
        unified_check, selected_threshold, scored_total = build_unified_queue()
        record_check(
            "Rule + ML integration builds the unified queue",
            len(unified_check) > 0 and "in_review_queue" in unified_check.columns,
            f"{len(unified_check):,} joined orders; {int(unified_check['in_review_queue'].sum()):,} in review queue; {scored_total:,} scored; threshold {selected_threshold:.6f}",
        )
    except Exception as exc:
        record_check("Rule + ML integration builds the unified queue", False, f"{type(exc).__name__}: {exc}")

    checks_df = pd.DataFrame(checks)
    passed_count = int(checks_df["Result"].eq("PASS").sum())
    failed_count = int(checks_df["Result"].eq("FAIL").sum())
    warning_count = int(checks_df["Result"].eq("WARNING").sum())

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Checks run", f"{len(checks_df):,}")
    k2.metric("Passed", f"{passed_count:,}")
    k3.metric("Failed", f"{failed_count:,}")
    k4.metric("Warnings", f"{warning_count:,}")

    if failed_count == 0:
        st.success("No failed checks were detected in this run.")
    else:
        st.error(f"{failed_count} check(s) need attention. Review the details below.")

    st.dataframe(checks_df, use_container_width=True, hide_index=True)
    st.download_button(
        "Download system test results as CSV",
        data=checks_df.to_csv(index=False).encode("utf-8"),
        file_name="project_system_test_results.csv",
        mime="text/csv",
    )

    st.divider()
    st.subheader("Deployment readiness checklist")
    deploy_items = [
        ("requirements.txt is present", (BASE_DIR / "requirements.txt").exists(), "Python dependency list"),
        ("README.md is present", (BASE_DIR / "README.md").exists(), "Project setup and deployment instructions"),
        (".gitignore is present", (BASE_DIR / ".gitignore").exists(), "Prevents local environment and temporary files from being committed"),
        ("Processed exception data is present", EXCEPTION_FILE.exists(), "Required by the app"),
        ("Model-ready data is present", MODEL_READY_FILE.exists(), "Required for scoring and previews"),
        ("Saved Logistic Regression model is present", LOGISTIC_MODEL_FILE.exists(), "Required for ML risk scoring"),
    ]
    deploy_df = pd.DataFrame([
        {"Deployment item": name, "Status": "Ready" if ready else "Missing", "Purpose": purpose}
        for name, ready, purpose in deploy_items
    ])
    st.dataframe(deploy_df, use_container_width=True, hide_index=True)
    st.warning(
        "Before publishing: confirm the exact local scikit-learn version and pin it in requirements.txt "
        "to match the version used to serialize the model. Streamlit Community Cloud's local filesystem "
        "is not durable storage for workflow updates; use an external database for persistent public use, "
        "or treat the deployed SQLite workflow as demo-only."
    )


# ------------------------------------------------------------
# Dataset Preview
# ------------------------------------------------------------
elif page == "Dataset Preview":
    st.header("Dataset Preview")
    if orders is None:
        st.error(orders_error)
    else:
        st.write(f"**Rows:** {len(orders):,}  |  **Columns:** {len(orders.columns)}")
        search = st.text_input("Search column names")
        columns = orders.columns.tolist()
        if search.strip():
            columns = [col for col in columns if search.lower() in str(col).lower()]
        st.write("Available columns:", ", ".join(map(str, columns)))
        st.dataframe(orders[columns].head(100), use_container_width=True, hide_index=True)


# ------------------------------------------------------------
# Project Information
# ------------------------------------------------------------
elif page == "Project Information":
    st.header("Project Information")
    st.markdown(
        """
        **Project title:** AI-Based Order Exception Detection and Prioritization  
        **Dataset:** Brazilian E-Commerce Public Dataset by Olist  
        **Application framework:** Streamlit  
        **Rule-based analysis:** Order status and delivery-outcome exception rules  
        **Machine-learning experiments:** Random Forest and Logistic Regression  
        **Selected model:** Logistic Regression  
        **Prediction stage:** Carrier handover for the late-delivery model
        """
    )
    st.warning(
        "The machine-learning results are retrospective experiments on historical Olist data "
        "(2016–2018). They should not be interpreted as proof of live operational performance. "
        "Model scores are not calibrated probabilities. Rule-based priority bands are based "
        "on the historical dataset and are not externally validated business SLAs."
    )

st.divider()
st.caption(
    "Academic demonstration prototype. Review detected exceptions before taking operational action."
)
