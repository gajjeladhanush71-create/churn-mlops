"""Streamlit dashboard for the Snowflake churn-mlops deployment.

Run it two ways:

* **Inside Snowflake (Streamlit in Snowflake):** upload this file (plus
  ``scoring_udf.py`` for the local fallback scorer) to
  ``@CHURN_MLOPS.MODELS.STREAMLIT_STAGE`` and create the app — see
  ``deploy/snowflake/README.md``. The active Snowpark session is used.
* **Locally:** ``streamlit run deploy/snowflake/streamlit_app.py`` with
  ``SNOWFLAKE_ACCOUNT / SNOWFLAKE_USER / SNOWFLAKE_PASSWORD`` set.

Pages: Overview (champion + evaluation + churn mix), Score a customer
(CHURN_SCORE UDF), Batch scoring (Snowflake table or CSV upload),
Monitoring (prediction log + drift batch), Data checks (row-count tests).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Churn MLOps · Snowflake", page_icon="❄️", layout="wide")

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

DB = os.environ.get("SNOWFLAKE_DATABASE", "CHURN_MLOPS")
CONTRACTS = ["month_to_month", "one_year", "two_year"]
PAYMENTS = ["electronic_check", "credit_card", "bank_transfer", "mailed_check"]
INTERNET = ["dsl", "fiber_optic", "none"]
YES_NO = ["No", "Yes"]

FEATURE_ORDER = [
    "age", "tenure_months", "monthly_spend", "avg_monthly_usage_hours",
    "support_tickets", "late_payments", "contract_type", "payment_method",
    "internet_service", "has_tech_support", "is_autopay", "num_products",
    "satisfaction_score", "last_login_days",
]


# --------------------------------------------------------------------- session
@st.cache_resource(show_spinner=False)
def get_session():
    """Active Snowflake session (SiS) or an env-based local session; else None."""
    try:
        from snowflake.snowpark.context import get_active_session

        return get_active_session()
    except Exception:
        pass
    if not all(os.environ.get(k) for k in ("SNOWFLAKE_ACCOUNT", "SNOWFLAKE_USER", "SNOWFLAKE_PASSWORD")):
        return None
    try:
        from snowflake.snowpark import Session

        params = {
            "account": os.environ["SNOWFLAKE_ACCOUNT"],
            "user": os.environ["SNOWFLAKE_USER"],
            "password": os.environ["SNOWFLAKE_PASSWORD"],
            "database": DB,
            "warehouse": os.environ.get("SNOWFLAKE_WAREHOUSE", "CHURN_WH"),
            "schema": "MODELS",
        }
        if os.environ.get("SNOWFLAKE_ROLE"):
            params["role"] = os.environ["SNOWFLAKE_ROLE"]
        return Session.builder.configs(params).create()
    except Exception:
        return None


def query(session: Any, sql: str) -> pd.DataFrame:
    return session.sql(sql).to_pandas()


def _lit(value: Any, kind: str) -> str:
    if kind == "str":
        return "'" + str(value).replace("'", "''") + "'"
    if kind == "int":
        return str(int(value))
    return repr(float(value))


def score_sql(row: dict[str, Any]) -> str:
    """CHURN_SCORE call with struct-field extraction for one feature dict."""
    kinds = {
        "age": "float", "tenure_months": "int", "monthly_spend": "float",
        "avg_monthly_usage_hours": "float", "support_tickets": "int",
        "late_payments": "int", "contract_type": "str", "payment_method": "str",
        "internet_service": "str", "has_tech_support": "str", "is_autopay": "str",
        "num_products": "int", "satisfaction_score": "float", "last_login_days": "int",
    }
    args = ", ".join(_lit(row[col], kinds[col]) for col in FEATURE_ORDER)
    udf = f"{DB}.MODELS.CHURN_SCORE({args})"
    return (
        f"SELECT {udf}:churn_probability AS churn_probability, "
        f"{udf}:churn_prediction AS churn_prediction, "
        f"{udf}:risk_band AS risk_band"
    )


def local_score(row: dict[str, Any]) -> dict[str, Any] | None:
    """Fallback scorer (same folder) used when the UDF is not registered yet."""
    try:
        import scoring_udf

        scored = scoring_udf.score_dataframe(pd.DataFrame([row])).iloc[0]
        return {
            "churn_probability": float(scored["churn_probability"]),
            "churn_prediction": int(scored["churn_prediction"]),
            "risk_band": str(scored["risk_band"]),
        }
    except Exception:
        return None


# --------------------------------------------------------------------- pages
def page_overview(session: Any) -> None:
    st.header("Overview — deployed champion in Snowflake")
    latest = query(session, f"SELECT * FROM {DB}.MODELS.VW_LATEST_MODEL")
    if latest.empty:
        st.warning("No production model in MODEL_REGISTRY yet — run load_to_snowflake.py --execute first.")
    else:
        model = latest.iloc[0]
        st.caption(
            f"Version {model['VERSION']} · {model['MODEL_NAME']} · stage {model['STAGE']} · "
            f"threshold {float(model['THRESHOLD']):.2f} · run {model['PIPELINE_RUN_ID']}"
        )
        cols = st.columns(5)
        for col, label, key in zip(
            cols,
            ["ROC AUC", "Probability R²", "F1", "Precision", "Recall"],
            ["TEST_ROC_AUC", "TEST_R2", "TEST_F1", "TEST_PRECISION", "TEST_RECALL"],
        ):
            col.metric(label, f"{float(model[key]):.4f}" if pd.notna(model[key]) else "—")

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Evaluation by split")
        st.dataframe(
            query(session, f"SELECT * FROM {DB}.MODELS.VW_EVALUATION_PIVOT ORDER BY SPLIT"),
            use_container_width=True,
            hide_index=True,
        )
    with right:
        st.subheader("Churn rate by contract type (validated data)")
        mix = query(session, f"SELECT * FROM {DB}.DATA.VW_CHURN_BY_CONTRACT ORDER BY CONTRACT_TYPE")
        st.bar_chart(mix.set_index("CONTRACT_TYPE")["CHURN_RATE"])
        st.dataframe(mix, use_container_width=True, hide_index=True)


def _feature_form(prefix: str) -> dict[str, Any]:
    st.subheader("Customer features")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        age = st.number_input("Age", 18, 85, 29, key=f"{prefix}_age")
        tenure = st.number_input("Tenure (months)", 0, 72, 4, key=f"{prefix}_tenure")
        spend = st.number_input("Monthly spend ($)", 0.0, 500.0, 96.0, key=f"{prefix}_spend")
        usage = st.number_input("Avg usage hours/mo", 0.0, 150.0, 18.5, key=f"{prefix}_usage")
    with c2:
        tickets = st.number_input("Support tickets", 0, 20, 4, key=f"{prefix}_tickets")
        late = st.number_input("Late payments", 0, 20, 3, key=f"{prefix}_late")
        products = st.number_input("Products", 1, 4, 1, key=f"{prefix}_products")
        satisfaction = st.number_input("Satisfaction (1–5)", 1.0, 5.0, 1.4, key=f"{prefix}_satisfaction")
    with c3:
        contract = st.selectbox("Contract", CONTRACTS, index=0, key=f"{prefix}_contract")
        payment = st.selectbox("Payment method", PAYMENTS, index=0, key=f"{prefix}_payment")
        internet = st.selectbox("Internet service", INTERNET, index=1, key=f"{prefix}_internet")
    with c4:
        tech = st.selectbox("Has tech support", YES_NO, index=0, key=f"{prefix}_tech")
        autopay = st.selectbox("Autopay", YES_NO, index=0, key=f"{prefix}_autopay")
        last_login = st.number_input("Days since last login", 0, 365, 35, key=f"{prefix}_login")
    return {
        "age": age, "tenure_months": tenure, "monthly_spend": spend,
        "avg_monthly_usage_hours": usage, "support_tickets": tickets,
        "late_payments": late, "contract_type": contract, "payment_method": payment,
        "internet_service": internet, "has_tech_support": tech, "is_autopay": autopay,
        "num_products": products, "satisfaction_score": satisfaction,
        "last_login_days": last_login,
    }


def page_score(session: Any) -> None:
    st.header("Score a customer — CHURN_SCORE UDF")
    st.caption("Scores through CHURN_MLOPS.MODELS.CHURN_SCORE in Snowflake; falls back to the local exporter scorer if the UDF is not registered yet.")
    with st.form("snowflake_score"):
        row = _feature_form("sf")
        submitted = st.form_submit_button("Predict churn risk", type="primary")
    if not submitted:
        return
    result = None
    source = "Snowflake UDF"
    try:
        result = query(session, score_sql(row)).iloc[0].to_dict()
    except Exception as exc:  # noqa: BLE001 - UDF may not be registered yet
        result = local_score(row)
        source = "local fallback scorer (UDF call failed)"
        st.warning(f"UDF call failed ({exc.__class__.__name__}); used the local fallback scorer.")
    if result is None:
        st.error("No scorer available. Register the UDF with register_scoring.py --execute first.")
        return
    probability = float(result["churn_probability"])
    cols = st.columns(3)
    cols[0].metric("Churn probability", f"{probability:.2%}")
    cols[1].metric("Prediction", str(int(result["churn_prediction"])))
    cols[2].metric("Risk band", str(result["risk_band"]))
    st.caption(f"Scored via {source}.")


def page_batch(session: Any) -> None:
    st.header("Batch scoring")
    tab_table, tab_upload = st.tabs(["Scored from Snowflake table", "Upload CSV (local scorer)"])
    with tab_table:
        limit = st.slider("Rows from CUSTOMERS_VALIDATED", 10, 1000, 200, step=10)
        if st.button("Score batch in Snowflake", type="primary", key="sf_batch"):
            cols_sql = ", ".join(FEATURE_ORDER).upper()
            sql = (
                f"SELECT c.CUSTOMER_ID, c.CHURNED, s.churn_probability, s.churn_prediction, s.risk_band "
                f"FROM {DB}.DATA.CUSTOMERS_VALIDATED c, "
                f"LATERAL TABLE({DB}.MODELS.CHURN_SCORE({cols_sql})) s "
                f"LIMIT {int(limit)}"
            )
            try:
                scored = query(session, sql)
                st.dataframe(scored, use_container_width=True, hide_index=True)
                m1, m2, m3 = st.columns(3)
                m1.metric("Mean probability", f"{scored['CHURN_PROBABILITY'].mean():.4f}")
                m2.metric("Predicted churn rate", f"{scored['CHURN_PREDICTION'].mean():.2%}")
                m3.metric("Actual churn rate", f"{scored['CHURNED'].mean():.2%}")
                st.bar_chart(scored["RISK_BAND"].value_counts())
            except Exception as exc:  # noqa: BLE001
                st.error(f"Batch UDF call failed: {exc}. Is CHURN_SCORE registered?")
    with tab_upload:
        uploaded = st.file_uploader("CSV with the 14 contract features", type=["csv"])
        if uploaded is not None:
            try:
                import scoring_udf

                frame = pd.read_csv(uploaded)
                missing = [c for c in FEATURE_ORDER if c not in frame.columns]
                if missing:
                    st.error(f"Missing columns: {missing}")
                else:
                    scored = scoring_udf.score_dataframe(frame)
                    st.dataframe(scored, use_container_width=True, hide_index=True)
                    st.caption(f"Scored {len(scored):,} rows with the local exporter scorer.")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not score upload: {exc}")


def page_monitoring(session: Any) -> None:
    st.header("Monitoring")
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Prediction log summary")
        try:
            summary = query(session, f"SELECT * FROM {DB}.MONITORING.VW_PREDICTION_SUMMARY")
            if summary.empty:
                st.info("No predictions logged in Snowflake yet — score a customer above.")
            else:
                st.dataframe(summary, use_container_width=True, hide_index=True)
                st.bar_chart(summary.set_index("MODEL_VERSION")["PREDICTIONS"])
        except Exception as exc:  # noqa: BLE001
            st.error(f"Prediction summary unavailable: {exc}")
    with right:
        st.subheader("Drift batch profile (severe demo)")
        drift = query(session, f"SELECT * FROM {DB}.DATA.VW_DRIFT_BATCH_SUMMARY")
        if not drift.empty:
            row = drift.iloc[0]
            cols = st.columns(3)
            cols[0].metric("Rows", f"{int(row['ROWS']):,}")
            cols[1].metric("Churn rate", f"{float(row['CHURN_RATE']):.2%}")
            cols[2].metric("Avg tenure (mo)", f"{float(row['AVG_TENURE_MONTHS']):.1f}")
            st.caption(
                f"Avg satisfaction {float(row['AVG_SATISFACTION']):.2f} · "
                f"avg monthly spend ${float(row['AVG_MONTHLY_SPEND']):.2f}. "
                "Compare with the validated table on the Overview page to see the shift."
            )


def page_checks(session: Any) -> None:
    st.header("Data checks")
    st.caption("Row-count tests over the deployed tables (mirrors verify.sql). Expected values come from the local pipeline run.")
    counts = query(
        session,
        f"""
        SELECT 'CUSTOMERS_RAW' AS TABLE_NAME, COUNT(*) AS ROWS FROM {DB}.DATA.CUSTOMERS_RAW
        UNION ALL SELECT 'CUSTOMERS_VALIDATED', COUNT(*) FROM {DB}.DATA.CUSTOMERS_VALIDATED
        UNION ALL SELECT 'DRIFT_BATCH', COUNT(*) FROM {DB}.DATA.DRIFT_BATCH
        UNION ALL SELECT 'PREDICTION_LOG', COUNT(*) FROM {DB}.MONITORING.PREDICTION_LOG
        UNION ALL SELECT 'MODEL_REGISTRY', COUNT(*) FROM {DB}.MODELS.MODEL_REGISTRY
        UNION ALL SELECT 'EVALUATION_METRICS', COUNT(*) FROM {DB}.MODELS.EVALUATION_METRICS
        """,
    )
    actual = {str(r["TABLE_NAME"]): int(r["ROWS"]) for _, r in counts.iterrows()}
    expected_exact = {"CUSTOMERS_RAW": 12000, "CUSTOMERS_VALIDATED": 12000, "DRIFT_BATCH": 800, "EVALUATION_METRICS": 36}
    rows = []
    for table, exp in expected_exact.items():
        got = actual.get(table, 0)
        rows.append({"Table": table, "Expected": exp, "Actual": got, "Status": "PASS" if got == exp else "FAIL"})
    got = actual.get("MODEL_REGISTRY", 0)
    rows.append({"Table": "MODEL_REGISTRY", "Expected": ">= 1", "Actual": got, "Status": "PASS" if got >= 1 else "FAIL"})
    got = actual.get("PREDICTION_LOG", 0)
    rows.append({"Table": "PREDICTION_LOG", "Expected": ">= 0", "Actual": got, "Status": "PASS"})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    if st.button("Re-run checks", key="sf_recheck"):
        st.rerun()


# --------------------------------------------------------------------- main
def main() -> None:
    st.title("❄️ Churn MLOps — Snowflake control room")
    session = get_session()
    if session is None:
        st.warning("Snowflake connection not configured.")
        st.markdown(
            """
            This app needs a Snowflake session. It is available in two ways:

            1. **Streamlit in Snowflake** — deploy the app into your account
               (see `deploy/snowflake/README.md`); the active session is used
               automatically.
            2. **Local run** — set `SNOWFLAKE_ACCOUNT`, `SNOWFLAKE_USER` and
               `SNOWFLAKE_PASSWORD`, then run:

            ```powershell
            python deploy/snowflake/load_to_snowflake.py --execute
            python deploy/snowflake/register_scoring.py --execute
            streamlit run deploy/snowflake/streamlit_app.py
            ```
            """
        )
        st.stop()

    page = st.sidebar.radio(
        "Page",
        ["Overview", "Score a customer", "Batch scoring", "Monitoring", "Data checks"],
        key="sf_nav",
    )
    st.sidebar.caption("CHURN_MLOPS · served by the Snowflake-resident champion (v1)")
    if st.sidebar.button("Refresh data", key="sf_refresh"):
        st.cache_resource.clear()
        st.rerun()

    if page == "Overview":
        page_overview(session)
    elif page == "Score a customer":
        page_score(session)
    elif page == "Batch scoring":
        page_batch(session)
    elif page == "Monitoring":
        page_monitoring(session)
    else:
        page_checks(session)


main()
