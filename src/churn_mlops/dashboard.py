"""Streamlit control room for predictions, monitoring and the model registry."""

from __future__ import annotations

import html
import io
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

if __package__ in (None, ""):  # allow `streamlit run src/churn_mlops/dashboard.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from churn_mlops.config import ENV_CONFIG, Config, load_config  # noqa: E402
from churn_mlops.data import generate_churn_data  # noqa: E402
from churn_mlops.inference import ModelNotAvailableError, ModelService  # noqa: E402
from churn_mlops.maintenance import (  # noqa: E402
    ResetError,
    collect_project_inventory,
    reset_project,
)
from churn_mlops.monitoring import run_monitoring, save_monitoring_report  # noqa: E402
from churn_mlops.pipeline import retrain_from_batch, run_pipeline  # noqa: E402
from churn_mlops.prediction_log import summarize_prediction_log  # noqa: E402
from churn_mlops.registry import ModelRegistry, RegistryError  # noqa: E402
from churn_mlops.schema import CATEGORY_VALUES  # noqa: E402
from churn_mlops.tracking import LocalTracker  # noqa: E402
from churn_mlops.utils import display_path, read_json, sha256_bytes  # noqa: E402

st.set_page_config(
    page_title="Churn MLOps · Control Room",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGES = ["Overview", "Score a customer", "Monitoring", "Registry", "Test cases", "Data & reset"]
NAV_LABELS = {
    "Overview": "📊  Overview",
    "Score a customer": "🎯  Score a customer",
    "Monitoring": "📡  Monitoring",
    "Registry": "🗂️  Registry",
    "Test cases": "🧪  Test cases",
    "Data & reset": "🧹  Data & reset",
}

MODEL_LABELS = {
    "logistic_regression": "Logistic regression",
    "random_forest": "Random forest",
    "hist_gradient_boosting": "Histogram gradient boosting",
}
GATE_LABELS = {
    "roc_auc": "ROC AUC",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1 score",
    "overfit_gap": "Overfit gap",
}
STAGE_TONES = {
    "production": "good",
    "candidate": "info",
    "archived": "muted",
    "rejected": "bad",
}
PLOT_LABELS = {
    "roc_curve.png": "ROC curve",
    "precision_recall_curve.png": "Precision–recall curve",
    "calibration_curve.png": "Calibration curve",
    "confusion_matrix.png": "Confusion matrix",
    "feature_importance.png": "Feature importance",
}
CHOICE_LABELS = {
    "month_to_month": "Month-to-month",
    "one_year": "One year",
    "two_year": "Two year",
    "electronic_check": "Electronic check",
    "credit_card": "Credit card",
    "bank_transfer": "Bank transfer",
    "mailed_check": "Mailed check",
    "dsl": "DSL",
    "fiber_optic": "Fiber optic",
    "none": "No internet service",
    "Yes": "Yes",
    "No": "No",
}

# Presets for the scoring form. The "average" profile is also the form default.
_PRESETS: dict[str, dict[str, Any]] = {
    "high": {
        "age": 29,
        "tenure_months": 4,
        "monthly_spend": 96.0,
        "avg_monthly_usage_hours": 18.5,
        "support_tickets": 4,
        "late_payments": 3,
        "contract_type": "month_to_month",
        "payment_method": "electronic_check",
        "internet_service": "fiber_optic",
        "has_tech_support": "No",
        "is_autopay": "No",
        "num_products": 1,
        "satisfaction_score": 1.4,
        "last_login_days": 35,
    },
    "average": {
        "age": 34,
        "tenure_months": 8,
        "monthly_spend": 89.5,
        "avg_monthly_usage_hours": 27.4,
        "support_tickets": 2,
        "late_payments": 1,
        "contract_type": "month_to_month",
        "payment_method": "electronic_check",
        "internet_service": "fiber_optic",
        "has_tech_support": "No",
        "is_autopay": "No",
        "num_products": 1,
        "satisfaction_score": 2.0,
        "last_login_days": 21,
    },
    "loyal": {
        "age": 44,
        "tenure_months": 58,
        "monthly_spend": 64.0,
        "avg_monthly_usage_hours": 42.0,
        "support_tickets": 0,
        "late_payments": 0,
        "contract_type": "two_year",
        "payment_method": "credit_card",
        "internet_service": "dsl",
        "has_tech_support": "Yes",
        "is_autopay": "Yes",
        "num_products": 3,
        "satisfaction_score": 4.6,
        "last_login_days": 2,
    },
}

_CSS = """
<style>
:root {
  --cr-bg: #0a1120;
  --cr-panel: #121c31;
  --cr-line: rgba(148, 163, 184, 0.16);
  --cr-text: #e8eefb;
  --cr-muted: #8fa3c4;
  --cr-accent: #2dd4bf;
  --cr-good: #34d399;
  --cr-warn: #fbbf24;
  --cr-bad: #fb7185;
  --cr-info: #38bdf8;
  --cr-violet: #a78bfa;
}
html, body, .stApp, .stApp p, .stApp label, .stApp input, .stApp button, .stApp textarea {
  font-family: "Segoe UI", "Inter", system-ui, -apple-system, sans-serif;
}
.stApp {
  background:
    radial-gradient(1100px 520px at 90% -12%, rgba(45, 212, 191, 0.13), transparent 62%),
    radial-gradient(900px 480px at -5% 0%, rgba(56, 189, 248, 0.09), transparent 55%),
    var(--cr-bg);
}
[data-testid="stHeader"] { background: transparent; height: 2.1rem; }
[data-testid="stToolbar"] { padding-top: 0.35rem; }
[data-testid="stAppDeployButton"], [data-testid="stMainMenu"], #MainMenu, footer { display: none !important; }
.block-container { padding: 1.5rem 2.4rem 3.5rem; max-width: 1480px; }
h1, h2, h3, h4 { letter-spacing: -0.02em; }

/* ------------------------------------------------------------- sidebar */
section[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0c1629 0%, #091120 100%);
  border-right: 1px solid rgba(148, 163, 184, 0.12);
}
section[data-testid="stSidebar"] > div { padding-top: 1.0rem; }
section[data-testid="stSidebar"] .stRadio > label[data-testid="stWidgetLabel"] { display: none; }
section[data-testid="stSidebar"] div[role="radiogroup"] { gap: 4px; width: 100%; }
section[data-testid="stSidebar"] div[role="radiogroup"] > div { display: block; width: 100%; }
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] {
  display: flex !important;
  align-items: center;
  box-sizing: border-box;
  width: 100%;
  margin: 0;
  padding: 9px 12px;
  border-radius: 10px;
  border: 1px solid transparent;
  cursor: pointer;
  transition: background 0.15s ease, border-color 0.15s ease;
}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"]:hover {
  background: rgba(148, 163, 184, 0.08);
}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"],
section[data-testid="stSidebar"] label[data-testid="stRadioOption"]:has(input:checked) {
  background: linear-gradient(90deg, rgba(45, 212, 191, 0.18), rgba(56, 189, 248, 0.05));
  border-color: rgba(45, 212, 191, 0.35);
}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div { width: 100%; }
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child {
  display: none !important;
}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] p {
  color: #a9b8d4;
  font-size: 0.9rem;
  font-weight: 600;
  margin: 0;
}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] p,
section[data-testid="stSidebar"] label[data-testid="stRadioOption"]:has(input:checked) p {
  color: #ecfeff;
  font-weight: 700;
}
.cr-brand { display: flex; align-items: center; gap: 11px; margin: 2px 0 14px; }
.cr-logo {
  width: 40px; height: 40px; border-radius: 12px; flex: none;
  background: linear-gradient(135deg, #2dd4bf, #38bdf8);
  display: flex; align-items: center; justify-content: center;
  color: #04222a; font-weight: 900; font-size: 0.95rem;
  box-shadow: 0 8px 20px rgba(45, 212, 191, 0.28);
}
.cr-brand-name { font-weight: 800; font-size: 1.04rem; color: #f1f5f9; line-height: 1.15; }
.cr-brand-sub { font-size: 0.68rem; color: #7f92b3; letter-spacing: 0.12em; text-transform: uppercase; margin-top: 2px; }
.cr-side-card {
  border: 1px solid rgba(148, 163, 184, 0.14);
  border-radius: 14px;
  padding: 12px 14px;
  background: rgba(18, 28, 49, 0.72);
  margin: 10px 0;
}
.cr-side-row {
  display: flex; justify-content: space-between; align-items: center; gap: 8px;
  font-size: 0.8rem; color: #93a4c3; line-height: 1.7;
}
.cr-side-title { font-weight: 700; color: #eef3fc; font-size: 0.94rem; margin-top: 4px; }

/* --------------------------------------------------------------- atoms */
.cr-hero {
  position: relative; overflow: hidden;
  border: 1px solid var(--cr-line); border-radius: 22px;
  padding: 24px 28px; margin-bottom: 20px;
  background: linear-gradient(135deg, rgba(22, 38, 66, 0.95) 0%, rgba(13, 24, 43, 0.96) 55%, rgba(11, 42, 48, 0.95) 100%);
  box-shadow: 0 20px 50px rgba(2, 6, 23, 0.42);
}
.cr-hero::after {
  content: ""; position: absolute; right: -70px; top: -130px; width: 330px; height: 330px;
  border-radius: 50%; pointer-events: none;
  background: radial-gradient(circle, rgba(45, 212, 191, 0.26), transparent 66%);
}
.cr-kicker { font-size: 0.7rem; letter-spacing: 0.2em; text-transform: uppercase; color: #5eead4; font-weight: 700; margin-bottom: 6px; }
.cr-hero h1 { font-size: 1.9rem; line-height: 1.15; margin: 0 0 6px; color: #f8fafc; letter-spacing: -0.025em; font-weight: 800; }
.cr-hero p { margin: 0; color: #a9b8d4; font-size: 0.95rem; max-width: 820px; line-height: 1.55; }
.cr-chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 15px; }
.cr-chip {
  display: inline-flex; align-items: center; gap: 7px;
  padding: 5px 12px; border-radius: 999px;
  font-size: 0.79rem; font-weight: 600; color: #dbe6f7;
  background: rgba(15, 23, 42, 0.62); border: 1px solid var(--cr-line);
}
.cr-dot { width: 7px; height: 7px; border-radius: 50%; background: #94a3b8; flex: none; }
.cr-chip.good { border-color: rgba(52, 211, 153, 0.34); color: #a7f3d0; background: rgba(16, 185, 129, 0.1); }
.cr-chip.good .cr-dot { background: var(--cr-good); box-shadow: 0 0 0 3px rgba(52, 211, 153, 0.16); }
.cr-chip.bad { border-color: rgba(251, 113, 133, 0.36); color: #fecdd3; background: rgba(244, 63, 94, 0.1); }
.cr-chip.bad .cr-dot { background: var(--cr-bad); box-shadow: 0 0 0 3px rgba(251, 113, 133, 0.16); }
.cr-chip.warn { border-color: rgba(251, 191, 36, 0.36); color: #fde68a; background: rgba(245, 158, 11, 0.1); }
.cr-chip.warn .cr-dot { background: var(--cr-warn); box-shadow: 0 0 0 3px rgba(251, 191, 36, 0.16); }
.cr-chip.info { border-color: rgba(56, 189, 248, 0.34); color: #bae6fd; background: rgba(56, 189, 248, 0.09); }
.cr-chip.info .cr-dot { background: var(--cr-info); }
.cr-chip.violet { border-color: rgba(167, 139, 250, 0.34); color: #ddd6fe; background: rgba(139, 92, 246, 0.1); }
.cr-chip.violet .cr-dot { background: var(--cr-violet); }

.cr-badge {
  display: inline-flex; align-items: center; padding: 2px 9px; border-radius: 999px;
  font-size: 0.68rem; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; white-space: nowrap;
  border: 1px solid transparent;
}
.cr-badge.good { background: rgba(52, 211, 153, 0.13); color: #6ee7b7; border-color: rgba(52, 211, 153, 0.28); }
.cr-badge.ok { background: rgba(45, 212, 191, 0.11); color: #5eead4; border-color: rgba(45, 212, 191, 0.24); }
.cr-badge.bad { background: rgba(251, 113, 133, 0.13); color: #fda4af; border-color: rgba(251, 113, 133, 0.3); }
.cr-badge.warn { background: rgba(251, 191, 36, 0.13); color: #fcd34d; border-color: rgba(251, 191, 36, 0.3); }
.cr-badge.info { background: rgba(56, 189, 248, 0.13); color: #7dd3fc; border-color: rgba(56, 189, 248, 0.3); }
.cr-badge.violet { background: rgba(167, 139, 250, 0.13); color: #c4b5fd; border-color: rgba(167, 139, 250, 0.3); }
.cr-badge.muted { background: rgba(148, 163, 184, 0.11); color: #a8b6cf; border-color: rgba(148, 163, 184, 0.22); }

/* ----------------------------------------------------------- KPI cards */
.cr-kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin: 2px 0 18px; }
.cr-kpi {
  position: relative; overflow: hidden;
  border: 1px solid rgba(148, 163, 184, 0.14); border-radius: 16px;
  padding: 15px 18px 14px;
  background: linear-gradient(180deg, rgba(22, 35, 59, 0.9), rgba(14, 24, 42, 0.9));
  box-shadow: 0 8px 22px rgba(2, 6, 23, 0.25);
}
.cr-kpi::before {
  content: ""; position: absolute; top: 0; left: 0; right: 0; height: 2px;
  background: linear-gradient(90deg, #2dd4bf, #38bdf8); opacity: 0.55;
}
.cr-kpi.good::before { background: linear-gradient(90deg, #34d399, #2dd4bf); opacity: 0.9; }
.cr-kpi.warn::before { background: linear-gradient(90deg, #fbbf24, #fb923c); opacity: 0.9; }
.cr-kpi.bad::before { background: linear-gradient(90deg, #fb7185, #f43f5e); opacity: 0.95; }
.cr-kpi .label, .cr-kpi-label { font-size: 0.7rem; letter-spacing: 0.1em; text-transform: uppercase; color: #8fa3c4; font-weight: 700; }
.cr-kpi .value { font-size: 1.72rem; font-weight: 800; color: #f8fafc; margin-top: 4px; line-height: 1.1; font-variant-numeric: tabular-nums; letter-spacing: -0.02em; }
.cr-kpi .sub { font-size: 0.77rem; color: #8fa3c4; margin-top: 6px; line-height: 1.4; }
.cr-kpi .sub b { color: #c9d6ec; font-weight: 600; }

/* -------------------------------------------------------- panel header */
.cr-panel-head { margin-bottom: 8px; }
.cr-panel-title { font-size: 1.02rem; font-weight: 700; color: #f1f5f9; letter-spacing: -0.01em; }
.cr-panel-sub { font-size: 0.79rem; color: #8fa3c4; margin-top: 2px; line-height: 1.45; }

/* -------------------------------------------------------------- tables */
.cr-table { width: 100%; border-collapse: collapse; font-size: 0.87rem; margin-top: 8px; }
.cr-table th {
  text-align: left; font-size: 0.68rem; text-transform: uppercase; letter-spacing: 0.09em;
  color: #8296b8; font-weight: 700; padding: 8px 10px;
  border-bottom: 1px solid rgba(148, 163, 184, 0.16);
}
.cr-table td { padding: 10px; border-bottom: 1px solid rgba(148, 163, 184, 0.08); color: #dbe5f5; vertical-align: middle; }
.cr-table tr:last-child td { border-bottom: none; }
.cr-table .num { text-align: right; font-variant-numeric: tabular-nums; }
.cr-table .cr-sub { font-size: 0.75rem; color: #8296b8; margin-top: 2px; font-weight: 400; }
.cr-mono { font-family: "Cascadia Code", Consolas, monospace; font-size: 0.79rem; color: #9fb2d1; }
.cr-candidates td { vertical-align: middle; }
.cr-candidates tr.cr-selected td { background: rgba(45, 212, 191, 0.06); }
.cr-candidates tr.cr-selected td:first-child { box-shadow: inset 3px 0 0 #2dd4bf; }
.cr-mini { display: flex; align-items: center; gap: 9px; min-width: 120px; }
.cr-mini-val { font-variant-numeric: tabular-nums; font-weight: 700; color: #dbe5f5; min-width: 44px; }
.cr-mini-track { flex: 1; height: 6px; border-radius: 999px; background: rgba(148, 163, 184, 0.14); overflow: hidden; min-width: 46px; }
.cr-mini-fill { display: block; height: 100%; border-radius: 999px; background: linear-gradient(90deg, #2dd4bf, #38bdf8); }
.cr-params { display: flex; flex-wrap: wrap; gap: 4px 6px; }
.cr-param {
  font-family: "Cascadia Code", Consolas, monospace; font-size: 0.69rem; color: #8fa3c4;
  background: rgba(148, 163, 184, 0.08); border-radius: 6px; padding: 2px 6px; white-space: nowrap;
}
.cr-param b { color: #cfe0f7; font-weight: 600; }

/* ----------------------------------------------------------- fact grid */
.cr-facts { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; margin-top: 12px; }
.cr-fact { border: 1px solid rgba(148, 163, 184, 0.12); border-radius: 12px; padding: 10px 12px; background: rgba(10, 18, 33, 0.42); }
.cr-fact .k { font-size: 0.66rem; letter-spacing: 0.09em; text-transform: uppercase; color: #8296b8; font-weight: 700; }
.cr-fact .v { font-size: 0.96rem; font-weight: 700; color: #eef3fc; margin-top: 3px; line-height: 1.35; }
.cr-sub-inline { font-size: 0.74rem; font-weight: 500; color: #8296b8; }

/* ------------------------------------------------------------ banners */
.cr-banner {
  display: flex; gap: 13px; align-items: flex-start;
  border-radius: 16px; padding: 15px 18px; margin: 4px 0 16px; border: 1px solid transparent;
}
.cr-banner.bad { background: rgba(244, 63, 94, 0.09); border-color: rgba(251, 113, 133, 0.3); }
.cr-banner.good { background: rgba(16, 185, 129, 0.09); border-color: rgba(52, 211, 153, 0.28); }
.cr-banner .icon {
  width: 34px; height: 34px; border-radius: 10px; flex: none;
  display: flex; align-items: center; justify-content: center; font-size: 1rem; font-weight: 800;
}
.cr-banner.bad .icon { background: rgba(251, 113, 133, 0.16); color: #fda4af; }
.cr-banner.good .icon { background: rgba(52, 211, 153, 0.16); color: #6ee7b7; }
.cr-banner .title { font-weight: 800; font-size: 0.98rem; color: #f1f5f9; }
.cr-banner .body { font-size: 0.85rem; color: #a9b8d4; margin-top: 3px; line-height: 1.5; }
.cr-banner ul { margin: 6px 0 0; padding-left: 18px; color: #c3d0e6; font-size: 0.84rem; line-height: 1.55; }

/* --------------------------------------------------------- empty state */
.cr-empty {
  text-align: center; padding: 40px 24px; margin-top: 8px;
  border: 1px dashed rgba(148, 163, 184, 0.28); border-radius: 20px; background: rgba(15, 25, 44, 0.5);
}
.cr-empty .icon { font-size: 2rem; margin-bottom: 8px; }
.cr-empty h3 { margin: 0 0 6px; color: #f1f5f9; font-size: 1.22rem; font-weight: 800; }
.cr-empty p { margin: 0 auto; max-width: 600px; color: #93a4c3; font-size: 0.9rem; line-height: 1.55; }
.cr-steps { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 10px; margin: 20px 0 4px; text-align: left; }
.cr-step { border: 1px solid rgba(148, 163, 184, 0.12); border-radius: 12px; padding: 12px 14px; background: rgba(10, 18, 33, 0.45); }
.cr-step .n { font-size: 0.68rem; font-weight: 800; color: #5eead4; letter-spacing: 0.12em; }
.cr-step .t { font-weight: 700; color: #e2e8f0; font-size: 0.88rem; margin-top: 2px; }
.cr-step .d { color: #8fa3c4; font-size: 0.77rem; margin-top: 3px; line-height: 1.45; }

/* ---------------------------------------------------------- drift rows */
.cr-legend-row { display: flex; flex-wrap: wrap; gap: 14px; margin: 10px 0 2px; }
.cr-legend { display: flex; flex-wrap: wrap; gap: 16px; font-size: 0.75rem; color: #8fa3c4; }
.cr-legend-line {
  display: inline-block; width: 3px; height: 11px; border-radius: 2px;
  background: rgba(226, 232, 240, 0.75); vertical-align: -1px; margin-right: 5px;
}
.cr-drift { display: flex; flex-direction: column; gap: 9px; margin-top: 10px; }
.cr-drift-row {
  border: 1px solid rgba(148, 163, 184, 0.1); border-radius: 12px;
  padding: 10px 13px; background: rgba(10, 18, 33, 0.45);
}
.cr-drift-row.drifted {
  border-color: rgba(251, 113, 133, 0.24);
  background: linear-gradient(90deg, rgba(251, 113, 133, 0.07), rgba(10, 18, 33, 0.45) 55%);
}
.cr-drift-top { display: flex; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 8px; flex-wrap: wrap; }
.cr-drift-name { font-weight: 700; color: #eef3fc; font-size: 0.89rem; }
.cr-drift-name .type { font-weight: 500; color: #7f93b5; font-size: 0.73rem; margin-left: 7px; }
.cr-drift-badges { display: flex; gap: 6px; align-items: center; }
.cr-track { position: relative; height: 8px; border-radius: 999px; background: rgba(148, 163, 184, 0.12); }
.cr-fill { height: 100%; border-radius: 999px; min-width: 3px; background: linear-gradient(90deg, #2dd4bf, #38bdf8); }
.cr-fill.bad { background: linear-gradient(90deg, #fb7185, #f43f5e); }
.cr-fill.warn { background: linear-gradient(90deg, #fbbf24, #fb923c); }
.cr-fill.info { background: linear-gradient(90deg, #38bdf8, #818cf8); }
.cr-fill.ok { background: linear-gradient(90deg, #2dd4bf, #34d399); }
.cr-threshold {
  position: absolute; top: -4px; bottom: -4px; width: 2px; border-radius: 2px;
  background: rgba(226, 232, 240, 0.7);
}
.cr-drift-meta { display: flex; gap: 14px; flex-wrap: wrap; font-size: 0.75rem; color: #8fa3c4; margin-top: 7px; font-variant-numeric: tabular-nums; }
.cr-drift-meta b { color: #dbe5f5; font-weight: 700; }
.cr-triggers { display: flex; flex-direction: column; gap: 8px; margin-top: 8px; }
.cr-trigger {
  display: flex; align-items: center; justify-content: space-between; gap: 10px;
  padding: 10px 12px; border: 1px solid rgba(148, 163, 184, 0.1); border-radius: 11px; background: rgba(10, 18, 33, 0.4);
}
.cr-trigger .t { font-weight: 700; font-size: 0.86rem; color: #e6edf9; }
.cr-trigger .d { font-size: 0.75rem; color: #8fa3c4; margin-top: 2px; line-height: 1.4; }

/* ------------------------------------------------------------ risk card */
.cr-gauge-card {
  border: 1px solid rgba(148, 163, 184, 0.16); border-radius: 18px;
  padding: 20px 22px 18px;
  background: linear-gradient(180deg, rgba(22, 35, 59, 0.92), rgba(12, 22, 40, 0.92));
  box-shadow: 0 14px 34px rgba(2, 6, 23, 0.3);
}
.cr-gauge-card.high { border-color: rgba(251, 113, 133, 0.36); }
.cr-gauge-card.medium { border-color: rgba(251, 191, 36, 0.36); }
.cr-gauge-card.low { border-color: rgba(52, 211, 153, 0.34); }
.cr-gauge-head { display: flex; align-items: flex-start; justify-content: space-between; gap: 10px; }
.cr-gauge-value { font-size: 2.55rem; font-weight: 800; line-height: 1.08; color: #f8fafc; letter-spacing: -0.03em; font-variant-numeric: tabular-nums; margin-top: 2px; }
.cr-gauge-track {
  position: relative; display: flex; height: 12px; border-radius: 999px;
  margin: 20px 0 8px; background: rgba(148, 163, 184, 0.12);
}
.cr-zone { height: 100%; }
.cr-zone.low { background: linear-gradient(90deg, #10b981, #34d399); border-radius: 999px 0 0 999px; }
.cr-zone.med { background: linear-gradient(90deg, #f59e0b, #fbbf24); }
.cr-zone.high { flex: 1; background: linear-gradient(90deg, #fb7185, #e11d48); border-radius: 0 999px 999px 0; }
.cr-marker {
  position: absolute; top: -6px; width: 4px; height: 24px; border-radius: 4px;
  background: #f8fafc; transform: translateX(-50%);
  box-shadow: 0 0 0 3px rgba(248, 250, 252, 0.18), 0 2px 8px rgba(0, 0, 0, 0.5);
}
.cr-gauge-scale { display: flex; justify-content: space-between; gap: 8px; font-size: 0.71rem; color: #8296b8; }

/* ---------------------------------------------------------- model cards */
.cr-models { display: grid; grid-template-columns: repeat(auto-fill, minmax(270px, 1fr)); gap: 12px; margin: 4px 0 18px; }
.cr-model {
  border: 1px solid rgba(148, 163, 184, 0.14); border-radius: 16px; padding: 15px 18px;
  background: linear-gradient(180deg, rgba(22, 35, 59, 0.88), rgba(13, 23, 41, 0.88));
}
.cr-model.production {
  border-color: rgba(45, 212, 191, 0.45);
  box-shadow: 0 0 0 1px rgba(45, 212, 191, 0.12), 0 14px 30px rgba(2, 6, 23, 0.35);
}
.cr-model-head { display: flex; align-items: center; justify-content: space-between; margin-bottom: 4px; }
.cr-model-version { font-size: 1.22rem; font-weight: 800; color: #f8fafc; }
.cr-model-name { font-size: 0.82rem; color: #93a4c3; margin-bottom: 11px; }
.cr-model-metrics {
  display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px;
  padding: 9px 0; border-top: 1px solid rgba(148, 163, 184, 0.1); border-bottom: 1px solid rgba(148, 163, 184, 0.1);
}
.cr-model-metrics b { display: block; font-size: 1.02rem; color: #eef3fc; font-variant-numeric: tabular-nums; }
.cr-model-metrics span { font-size: 0.64rem; color: #8296b8; text-transform: uppercase; letter-spacing: 0.06em; font-weight: 600; }
.cr-model-meta { font-size: 0.72rem; color: #8093b3; margin-top: 9px; line-height: 1.55; word-break: break-word; }

/* -------------------------------------------------------------- flow */
.cr-flow { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-top: 10px; }
.cr-flow-step {
  display: flex; align-items: center; gap: 9px;
  border: 1px solid rgba(148, 163, 184, 0.14); border-radius: 12px;
  padding: 8px 13px; background: rgba(10, 18, 33, 0.45);
}
.cr-flow-step .name { font-weight: 700; font-size: 0.84rem; color: #e2e8f0; }
.cr-flow-step .dur { font-size: 0.73rem; color: #8296b8; }
.cr-flow-arrow { color: #4b5c7c; font-weight: 700; }
.cr-flow-dot { width: 7px; height: 7px; border-radius: 50%; background: var(--cr-good); }
.cr-flow-dot.failed { background: var(--cr-bad); }

/* -------------------------------------------------------- streamlit UI */
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] button { border-radius: 10px; font-weight: 600; }
button[data-testid="stBaseButton-primary"],
button[data-testid="stBaseButton-primaryFormSubmit"] {
  background: linear-gradient(135deg, #2dd4bf, #22d3ee) !important;
  border: none !important;
  color: #04222a !important;
  font-weight: 700 !important;
  box-shadow: 0 8px 20px rgba(45, 212, 191, 0.24);
}
button[data-testid="stBaseButton-primary"] *,
button[data-testid="stBaseButton-primaryFormSubmit"] * { color: #04222a !important; }
button[data-testid="stBaseButton-primary"]:hover,
button[data-testid="stBaseButton-primaryFormSubmit"]:hover {
  filter: brightness(1.07);
  box-shadow: 0 10px 24px rgba(45, 212, 191, 0.32);
}
button[data-testid="stBaseButton-primary"]:disabled,
button[data-testid="stBaseButton-primaryFormSubmit"]:disabled {
  opacity: 0.4;
  box-shadow: none;
  filter: none;
}
[data-testid="stFileUploaderDropzone"] {
  border-radius: 12px; background: rgba(10, 18, 33, 0.45);
  border: 1px dashed rgba(148, 163, 184, 0.3);
}
[data-testid="stExpander"] details {
  border-radius: 12px; border-color: rgba(148, 163, 184, 0.14); background: rgba(13, 23, 41, 0.5);
}
[data-testid="stVerticalBlockBorderWrapper"] {
  background: rgba(15, 25, 44, 0.42);
}
</style>
"""


# --------------------------------------------------------------------- helpers
def _html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _pretty_model(name: Any) -> str:
    key = str(name)
    return MODEL_LABELS.get(key, key.replace("_", " ").capitalize())


def _when(value: Any) -> str:
    if not value:
        return "n/a"
    try:
        stamp = datetime.fromisoformat(str(value))
    except ValueError:
        return str(value)
    return stamp.strftime("%d %b %Y, %H:%M UTC")


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, float)):
        return f"{float(value):.{digits}f}"
    return str(value)


def _pct(value: Any, digits: int = 1) -> str:
    if value is None:
        return "—"
    return f"{float(value):.{digits}%}"


def _fmt_bytes(size: float) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} GB"


def _badge(text: Any, tone: str = "muted") -> str:
    return f'<span class="cr-badge {tone}">{_esc(text)}</span>'


def _panel_title(title: str, subtitle: str | None = None) -> None:
    sub = f'<div class="cr-panel-sub">{_esc(subtitle)}</div>' if subtitle else ""
    _html(f'<div class="cr-panel-head"><div class="cr-panel-title">{_esc(title)}</div>{sub}</div>')


def _hero(
    kicker: str,
    title: str,
    subtitle: str,
    chips: list[tuple[str, str]] | None = None,
) -> None:
    chip_html = "".join(
        f'<span class="cr-chip {tone}"><span class="cr-dot"></span>{_esc(text)}</span>'
        for text, tone in (chips or [])
    )
    chips_block = f'<div class="cr-chips">{chip_html}</div>' if chip_html else ""
    _html(
        f'<div class="cr-hero"><div class="cr-kicker">{_esc(kicker)}</div>'
        f"<h1>{_esc(title)}</h1><p>{_esc(subtitle)}</p>{chips_block}</div>"
    )


def _empty_html(icon: str, title: str, body: str) -> str:
    return (
        f'<div class="cr-empty"><div class="icon">{icon}</div>'
        f"<h3>{_esc(title)}</h3><p>{_esc(body)}</p></div>"
    )


def _kpi_grid(items: list[dict[str, Any]]) -> None:
    cards = []
    for item in items:
        tone = str(item.get("tone", ""))
        sub = f'<div class="sub">{item["sub"]}</div>' if item.get("sub") else ""
        cards.append(
            f'<div class="cr-kpi {tone}"><div class="label">{_esc(item["label"])}</div>'
            f'<div class="value">{_esc(item["value"])}</div>{sub}</div>'
        )
    _html('<div class="cr-kpis">' + "".join(cards) + "</div>")


def _facts_grid(facts: list[tuple[str, Any]]) -> str:
    cells = "".join(
        f'<div class="cr-fact"><div class="k">{_esc(key)}</div><div class="v">{value}</div></div>'
        for key, value in facts
    )
    return f'<div class="cr-facts">{cells}</div>'


def _set_flash(kind: str, message: str) -> None:
    st.session_state.setdefault("dashboard_flashes", []).append((kind, message))


def _render_flashes() -> None:
    for kind, message in st.session_state.pop("dashboard_flashes", []):
        renderer = getattr(st, kind, None)
        if renderer is not None:
            renderer(message)


def _clear_caches() -> None:
    st.cache_resource.clear()
    st.cache_data.clear()


def _read_optional(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = read_json(path)
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


@st.cache_resource(show_spinner=False)
def _get_config(config_path: str | None) -> Config:
    return load_config(config_path)


@st.cache_resource(show_spinner=False)
def _get_service(config_file: str, version: str, fingerprint: str) -> ModelService:
    # Keyed by version + artifact hash so promotions, rollbacks and re-runs after
    # a reset always load the right bundle.
    return ModelService(load_config(config_file))


def _service_for(config: Config, production: dict[str, Any]) -> ModelService:
    fingerprint = str((production.get("artifact") or {}).get("sha256") or "")[:16]
    return _get_service(str(config.source_path), production["version"], fingerprint)


# ---------------------------------------------------------------------- sidebar
def _inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def _render_sidebar(
    config: Config,
    production: dict[str, Any] | None,
    latest_run: dict[str, Any] | None,
    model_count: int,
) -> str:
    with st.sidebar:
        _html(
            '<div class="cr-brand"><div class="cr-logo">CM</div>'
            '<div><div class="cr-brand-name">Churn MLOps</div>'
            '<div class="cr-brand-sub">Control room</div></div></div>'
        )
        page = st.radio(
            "Navigation",
            PAGES,
            key="nav",
            label_visibility="collapsed",
            format_func=lambda value: NAV_LABELS.get(value, value),
        )
        if production:
            test = production["metrics"]["test"]
            _html(
                '<div class="cr-side-card">'
                f'<div class="cr-side-row"><span>Production</span>{_badge("live", "good")}</div>'
                f'<div class="cr-side-title">{_esc(production["version"])} · {_esc(_pretty_model(production["model_name"]))}</div>'
                f'<div class="cr-side-row" style="margin-top:6px;"><span>Threshold</span><b style="color:#dbe5f5;">{float(production["threshold"]):.2f}</b></div>'
                f'<div class="cr-side-row"><span>Test ROC AUC</span><b style="color:#dbe5f5;">{_fmt(test.get("roc_auc"))}</b></div>'
                "</div>"
            )
        else:
            _html(
                '<div class="cr-side-card">'
                f'<div class="cr-side-row"><span>Production</span>{_badge("empty", "muted")}</div>'
                '<div class="cr-side-title">No model trained yet</div>'
                "</div>"
            )
        if latest_run:
            succeeded = latest_run.get("status") == "succeeded"
            tone = "good" if succeeded else "bad"
            _html(
                '<div class="cr-side-card">'
                f'<div class="cr-side-row"><span>Last pipeline run</span>{_badge(str(latest_run.get("status", "unknown")), tone)}</div>'
                f'<div class="cr-side-row" style="margin-top:4px;"><span class="cr-mono">{_esc(str(latest_run.get("run_id", "n/a")))}</span></div>'
                "</div>"
            )
        log = summarize_prediction_log(config)
        _html(
            '<div class="cr-side-card">'
            f'<div class="cr-side-row"><span>Logged predictions</span><b style="color:#dbe5f5;">{log["total_predictions"]:,}</b></div>'
            f'<div class="cr-side-row"><span>Registered versions</span><b style="color:#dbe5f5;">{model_count}</b></div>'
            "</div>"
        )
        st.caption(f"Config · {display_path(config.source_path, config.root)}")
    return page


# --------------------------------------------------------------------- overview
def _gates_table(gates: list[dict[str, Any]]) -> str:
    rows = []
    for gate in gates:
        passed = bool(gate.get("passed"))
        name = GATE_LABELS.get(str(gate.get("name")), str(gate.get("name")).replace("_", " ").title())
        badge = _badge("pass", "good") if passed else _badge("fail", "bad")
        rows.append(
            f"<tr><td><b>{_esc(name)}</b></td>"
            f'<td class="num" style="text-align:left;">{_esc(str(gate.get("op", "")))} {_esc(str(gate.get("threshold", "")))}</td>'
            f'<td class="num" style="text-align:left;">{_fmt(gate.get("value"), 4)}</td>'
            f'<td style="text-align:right;">{badge}</td></tr>'
        )
    return (
        '<table class="cr-table"><thead><tr><th>Gate</th><th>Requirement</th><th>Observed</th>'
        '<th style="text-align:right;">Result</th></tr></thead><tbody>'
        + "".join(rows)
        + "</tbody></table>"
    )


def _candidate_table_html(evaluation: dict[str, Any]) -> str:
    selected_name = (evaluation.get("selected_model") or {}).get("model_name")
    rows: list[str] = []
    for candidate in evaluation.get("candidates") or []:
        name = _pretty_model(candidate.get("model_name"))
        selected = candidate.get("model_name") == selected_name
        validation = candidate.get("validation_roc_auc")
        width = 0.0
        if isinstance(validation, (int, float)):
            width = min(100.0, max(2.0, (float(validation) - 0.5) / 0.5 * 100.0))
        params = "".join(
            f'<span class="cr-param">{_esc(key)}=<b>{_esc(value)}</b></span>'
            for key, value in (candidate.get("best_params") or {}).items()
        )
        rows.append(
            f'<tr class="{"cr-selected" if selected else ""}">'
            f'<td><b>{_esc(name)}</b>'
            + (f'&nbsp; {_badge("selected", "ok")}' if selected else "")
            + f'</td><td class="num">{_fmt(candidate.get("cv_roc_auc_mean"), 4)}</td>'
            f'<td><div class="cr-mini"><span class="cr-mini-val">{_fmt(validation, 4)}</span>'
            f'<span class="cr-mini-track"><span class="cr-mini-fill" style="width:{width:.1f}%"></span></span></div></td>'
            f'<td class="num">{_fmt(candidate.get("validation_r2"), 4)}</td>'
            f'<td class="num">{_fmt(candidate.get("validation_f1_at_tuned_threshold"), 4)}</td>'
            f'<td><div class="cr-params">{params or "<span class=cr-sub-inline>defaults</span>"}</div></td></tr>'
        )
    return (
        '<table class="cr-table cr-candidates"><thead><tr><th>Model</th><th class="num">CV ROC AUC</th>'
        '<th>Validation ROC AUC</th><th class="num">Val R²</th><th class="num">Validation F1</th>'
        '<th>Best params</th></tr></thead><tbody>'
        + "".join(rows)
        + "</tbody></table>"
    )


def _flow_html(stages: list[dict[str, Any]]) -> str:
    parts = []
    for index, stage in enumerate(stages):
        if index:
            parts.append('<span class="cr-flow-arrow">→</span>')
        passed = stage.get("status") == "passed"
        dot = "cr-flow-dot" if passed else "cr-flow-dot failed"
        duration = stage.get("duration_seconds")
        dur_text = f"{float(duration):.2f}s" if isinstance(duration, (int, float)) else ""
        parts.append(
            f'<div class="cr-flow-step"><span class="{dot}"></span>'
            f'<span class="name">{_esc(stage.get("name", "stage"))}</span>'
            f'<span class="dur">{_esc(stage.get("status", ""))} · {dur_text}</span></div>'
        )
    return '<div class="cr-flow">' + "".join(parts) + "</div>"


def _run_full_pipeline(config: Config) -> None:
    with st.spinner("Running pipeline: ingest → validate → train & evaluate → register (~25 seconds)..."):
        try:
            result = run_pipeline(config=config)
        except Exception as exc:  # noqa: BLE001 - shown to the operator
            st.error(f"Pipeline failed to start: {exc}")
            return
    if result.status == "succeeded":
        summary = result.manifest.get("summary") or {}
        _set_flash(
            "success",
            f"Pipeline {result.run_id} finished: {summary.get('candidate_version')} → "
            f"{summary.get('candidate_stage')} ({summary.get('promotion_reason', 'registered')}).",
        )
        _clear_caches()
        st.rerun()
    else:
        st.error(f"Pipeline {result.run_id} failed: {result.error}")


def _page_overview(
    config: Config,
    registry: ModelRegistry,
    production: dict[str, Any] | None,
    models: list[dict[str, Any]],
    latest_run: dict[str, Any] | None,
    reports_dir: Path,
) -> None:
    monitoring_report = _read_optional(reports_dir / "monitoring_report.json")
    chips: list[tuple[str, str]] = []
    if latest_run:
        succeeded = latest_run.get("status") == "succeeded"
        chips.append((f"Last run {latest_run.get('status', 'unknown')}", "good" if succeeded else "bad"))
    if monitoring_report:
        if monitoring_report.get("retrain_recommended"):
            chips.append((f"Drift: retrain recommended ({monitoring_report['model']['version']})", "warn"))
        else:
            chips.append((f"Drift: within thresholds ({monitoring_report['model']['version']})", "good"))

    if production is None:
        _hero(
            "Overview",
            "Your churn control room is ready for its first run",
            "The pipeline generates a reproducible dataset, validates it against the data contract, "
            "trains three candidate models and registers the best one as the first champion.",
            chips,
        )
        _html(
            '<div class="cr-empty"><div class="icon">🚀</div>'
            "<h3>No production model yet</h3>"
            "<p>One click runs the same pipeline as <span class='cr-mono'>churn-mlops run</span>: "
            "ingest, validate, train and evaluate three candidates, then register the winner.</p>"
            '<div class="cr-steps">'
            '<div class="cr-step"><div class="n">01</div><div class="t">Ingest</div>'
            '<div class="d">Generate 12,000 synthetic customers with a fixed seed and snapshot the raw data.</div></div>'
            '<div class="cr-step"><div class="n">02</div><div class="t">Validate</div>'
            '<div class="d">Check schema, ranges, categories, duplicates and target balance.</div></div>'
            '<div class="cr-step"><div class="n">03</div><div class="t">Train &amp; evaluate</div>'
            '<div class="d">Tune three model families, pick a threshold on validation and test against quality gates.</div></div>'
            '<div class="cr-step"><div class="n">04</div><div class="t">Register</div>'
            '<div class="d">Store an immutable model bundle, reference profile, model card and plots.</div></div>'
            "</div></div>"
        )
        if st.button("Run the pipeline now", type="primary", key="run_pipeline_empty"):
            _run_full_pipeline(config)
        return

    test = production["metrics"]["test"]
    train = production["metrics"]["train"]
    threshold = float(production["threshold"])
    rows = int((production.get("dataset") or {}).get("rows") or 0)
    promotion = production.get("promotion") or {}
    chips = [
        (f"Production {production['version']}", "good"),
        (_pretty_model(production["model_name"]), "info"),
        (f"Threshold {threshold:.2f}", ""),
        *chips,
    ]
    _hero(
        "Overview",
        f"Champion {production['version']} is serving churn predictions",
        f"{_pretty_model(production['model_name'])} trained on {rows:,} customers · "
        f"promoted because: {promotion.get('reason', 'it passed all gates')}",
        chips,
    )

    recall = float(test.get("recall") or 0.0)
    _kpi_grid(
        [
            {
                "label": "Test ROC AUC",
                "value": _fmt(test.get("roc_auc")),
                "sub": f"train {_fmt(train.get('roc_auc'))} · overfit gap {_fmt(float(train.get('roc_auc') or 0) - float(test.get('roc_auc') or 0))}",
            },
            {"label": "Test PR AUC", "value": _fmt(test.get("pr_auc")), "sub": "average precision"},
            {
                "label": "Test R²",
                "value": _fmt(test.get("r2")),
                "sub": f"probabilities · train {_fmt(train.get('r2'))}",
            },
            {
                "label": "Test F1",
                "value": _fmt(test.get("f1")),
                "sub": f"at decision threshold <b>{threshold:.2f}</b>",
            },
            {"label": "Test recall", "value": _fmt(test.get("recall")), "sub": f"catches <b>{recall:.0%}</b> of churners"},
            {
                "label": "Test precision",
                "value": _fmt(test.get("precision")),
                "sub": f"predicted positive rate {_pct(test.get('predicted_positive_rate'))}",
            },
        ]
    )

    left, right = st.columns([1.22, 1.0], gap="large")
    with left:
        with st.container(border=True):
            gates = (production.get("quality_gates") or {}).get("gates") or []
            passed_count = sum(1 for gate in gates if gate.get("passed"))
            _panel_title(
                "Champion quality gates",
                f"Version {production['version']} passed {passed_count} of {len(gates)} gates before promotion.",
            )
            _html(_gates_table(gates))
    with right:
        with st.container(border=True):
            _panel_title("Live prediction log", "Every API, CLI and dashboard prediction is appended here.")
            recent = summarize_prediction_log(config)
            accuracy = recent["labeled_accuracy"]
            _html(
                _facts_grid(
                    [
                        ("Logged predictions", f"{recent['total_predictions']:,}"),
                        ("Scoring requests", f"{recent['requests']:,}"),
                        ("Predicted churn rate", _pct(recent["predicted_churn_rate"]) if recent["predicted_churn_rate"] is not None else "—"),
                        ("Labeled accuracy", _fmt(accuracy) if accuracy is not None else "—"),
                    ]
                )
            )
            last_seen = recent.get("last_logged_at")
            st.caption(
                f"Latest prediction {_when(last_seen)} · {recent['labeled_predictions']:,} labeled rows"
                if last_seen
                else "No predictions logged yet. Score a customer or a CSV batch to populate the log."
            )

    evaluation = _read_optional(reports_dir / "evaluation.json")
    if evaluation:
        with st.container(border=True):
            selected_name = (evaluation.get("selected_model") or {}).get("model_name", "n/a")
            _panel_title(
                "Candidate comparison",
                f"Latest evaluation · run {evaluation.get('run_id', 'n/a')} · selected {_pretty_model(selected_name)}",
            )
            _html(_candidate_table_html(evaluation))

    if latest_run and latest_run.get("stages"):
        with st.container(border=True):
            _panel_title(
                "Latest pipeline run",
                f"{latest_run.get('run_id')} · started {_when(latest_run.get('started_at'))} · "
                f"duration {_fmt(latest_run.get('duration_seconds'), 2)}s",
            )
            _html(_flow_html(latest_run["stages"]))
            if latest_run.get("error"):
                st.error(f"Last run error: {latest_run['error']}")
            if st.button("Re-run pipeline", key="rerun_pipeline", help="Regenerate a new training run from the current raw dataset"):
                _run_full_pipeline(config)

    card_path = registry.artifact_path(production, "model_card")
    if card_path.is_file():
        with st.expander("Production model card"):
            st.markdown(card_path.read_text(encoding="utf-8"))


# ------------------------------------------------------------------------ score
def _init_form_state() -> None:
    for field, value in _PRESETS["average"].items():
        st.session_state.setdefault(f"f_{field}", value)


def _apply_preset(preset: str) -> None:
    for field, value in _PRESETS[preset].items():
        st.session_state[f"f_{field}"] = value


def _risk_card(prediction: dict[str, Any]) -> None:
    probability = float(prediction["churn_probability"])
    threshold = float(prediction["threshold"])
    risk = str(prediction["risk_band"])
    churn = int(prediction["churn_prediction"]) == 1
    tone = {"high": "bad", "medium": "warn", "low": "good"}.get(risk, "muted")
    label = {"high": "High risk", "medium": "Medium risk", "low": "Low risk"}.get(risk, risk.title())
    low = max(0.0, min(1.0, 0.5 * threshold))
    med = max(0.0, min(1.0 - low, threshold - low))
    marker = min(98.5, max(1.5, probability * 100.0))
    _html(
        f'<div class="cr-gauge-card {risk}">'
        '<div class="cr-gauge-head">'
        f'<div><div class="cr-kpi-label">Churn probability</div><div class="cr-gauge-value">{probability:.1%}</div></div>'
        f"{_badge(label, tone)}</div>"
        f'<div class="cr-gauge-track"><div class="cr-zone low" style="width:{low * 100:.2f}%"></div>'
        f'<div class="cr-zone med" style="width:{med * 100:.2f}%"></div>'
        f'<div class="cr-zone high"></div><div class="cr-marker" style="left:{marker:.2f}%"></div></div>'
        f'<div class="cr-gauge-scale"><span>Low &lt; {0.5 * threshold:.2f}</span>'
        f"<span>Medium &lt; {threshold:.2f}</span><span>High ≥ {threshold:.2f}</span></div>"
        + _facts_grid(
            [
                ("Decision", "Predicted to churn" if churn else "Predicted to stay"),
                ("Risk band", f"{label}"),
                ("Decision threshold", f"{threshold:.2f}"),
                ("Scored by", _esc(str(prediction["model_version"]))),
            ]
        )
        + "</div>"
    )
    st.caption(
        f"Request {prediction['request_id']} · {_when(prediction['predicted_at'])} · "
        "this prediction was added to the monitoring log."
    )


def _risk_placeholder(production: dict[str, Any]) -> None:
    threshold = float(production["threshold"])
    low = max(0.0, min(1.0, 0.5 * threshold))
    med = max(0.0, min(1.0 - low, threshold - low))
    _html(
        '<div class="cr-gauge-card">'
        '<div class="cr-gauge-head">'
        '<div><div class="cr-kpi-label">Churn probability</div><div class="cr-gauge-value" style="color:#5b6e8f;">—</div></div>'
        f"{_badge('awaiting a profile', 'muted')}</div>"
        f'<div class="cr-gauge-track"><div class="cr-zone low" style="width:{low * 100:.2f}%"></div>'
        f'<div class="cr-zone med" style="width:{med * 100:.2f}%"></div>'
        f'<div class="cr-zone high"></div></div>'
        f'<div class="cr-gauge-scale"><span>Low &lt; {0.5 * threshold:.2f}</span>'
        f"<span>Medium &lt; {threshold:.2f}</span><span>High ≥ {threshold:.2f}</span></div>"
        + _facts_grid(
            [
                ("Production model", f"{_esc(production['version'])} · {_esc(_pretty_model(production['model_name']))}"),
                ("Decision threshold", f"{threshold:.2f}"),
                ("Risk bands", "High ≥ threshold · Medium ≥ ½ threshold"),
                ("Logging", "Every score is logged for drift monitoring"),
            ]
        )
        + "</div>"
    )


def _page_score(config: Config, production: dict[str, Any] | None) -> None:
    _hero(
        "Score a customer",
        "Score one customer against the production model",
        "Pick a quick-fill profile or enter the 14 contract features. The response includes a calibrated "
        "churn probability, a thresholded decision and a low / medium / high risk band.",
        [("Production " + production["version"], "good")] if production else [],
    )
    if production is None:
        _html(
            _empty_html(
                "🎯",
                "No production model to score with",
                "Run the pipeline from the Overview page first. Once a champion is registered you can score "
                "single customers here or CSV batches from the CLI.",
            )
        )
        return

    _init_form_state()
    threshold = float(production["threshold"])
    left, right = st.columns([1.22, 1.0], gap="large")
    error_message: str | None = None
    submitted = False
    with left:
        with st.container(border=True):
            _panel_title("Customer profile", "Quick-fill a profile, adjust the fields, then submit the form.")
            preset_cols = st.columns(3)
            preset_specs = [
                ("high", "High-risk profile", "Few months in, low satisfaction, month-to-month"),
                ("average", "Average profile", "Typical mix of tenure, spend and service"),
                ("loyal", "Loyal profile", "Long tenure, two-year plan, autopay, high satisfaction"),
            ]
            for column, (preset_key, preset_label, preset_help) in zip(preset_cols, preset_specs):
                with column:
                    st.button(
                        preset_label,
                        key=f"preset_{preset_key}",
                        on_click=_apply_preset,
                        args=(preset_key,),
                        help=preset_help,
                        width="stretch",
                    )
            with st.form("score_customer"):
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.markdown("**Account**")
                    age = st.number_input("Age", min_value=18, max_value=85, step=1, key="f_age")
                    tenure = st.number_input("Tenure (months)", min_value=0, max_value=72, step=1, key="f_tenure_months")
                    products = st.number_input("Products held", min_value=1, max_value=10, step=1, key="f_num_products")
                    contract = st.selectbox(
                        "Contract type",
                        CATEGORY_VALUES["contract_type"],
                        key="f_contract_type",
                        format_func=lambda value: CHOICE_LABELS.get(value, value),
                    )
                    payment = st.selectbox(
                        "Payment method",
                        CATEGORY_VALUES["payment_method"],
                        key="f_payment_method",
                        format_func=lambda value: CHOICE_LABELS.get(value, value),
                    )
                with col2:
                    st.markdown("**Usage & billing**")
                    spend = st.number_input("Monthly spend ($)", min_value=0.0, max_value=1000.0, step=5.0, key="f_monthly_spend")
                    usage = st.number_input("Avg monthly usage (h)", min_value=0.0, max_value=200.0, step=1.0, key="f_avg_monthly_usage_hours")
                    tickets = st.number_input("Support tickets", min_value=0, max_value=20, step=1, key="f_support_tickets")
                    late = st.number_input("Late payments", min_value=0, max_value=20, step=1, key="f_late_payments")
                    last_login = st.number_input("Days since last login", min_value=0, max_value=365, step=1, key="f_last_login_days")
                with col3:
                    st.markdown("**Service & satisfaction**")
                    internet = st.selectbox(
                        "Internet service",
                        CATEGORY_VALUES["internet_service"],
                        key="f_internet_service",
                        format_func=lambda value: CHOICE_LABELS.get(value, value),
                    )
                    tech = st.selectbox(
                        "Tech support",
                        CATEGORY_VALUES["has_tech_support"],
                        key="f_has_tech_support",
                        format_func=lambda value: CHOICE_LABELS.get(value, value),
                    )
                    autopay = st.selectbox(
                        "Autopay",
                        CATEGORY_VALUES["is_autopay"],
                        key="f_is_autopay",
                        format_func=lambda value: CHOICE_LABELS.get(value, value),
                    )
                    satisfaction = st.number_input("Satisfaction score (1–5)", min_value=1.0, max_value=5.0, step=0.1, key="f_satisfaction_score")
                    st.caption("Scores use the production model and are written to the prediction log for monitoring.")
                submitted = st.form_submit_button("Predict churn risk", type="primary", width="stretch")

    if submitted:
        features = {
            "age": float(age),
            "tenure_months": int(tenure),
            "monthly_spend": float(spend),
            "avg_monthly_usage_hours": float(usage),
            "support_tickets": int(tickets),
            "late_payments": int(late),
            "contract_type": contract,
            "payment_method": payment,
            "internet_service": internet,
            "has_tech_support": tech,
            "is_autopay": autopay,
            "num_products": int(products),
            "satisfaction_score": float(satisfaction),
            "last_login_days": int(last_login),
        }
        try:
            service = _service_for(config, production)
            st.session_state["last_prediction"] = service.predict_single(features, source="dashboard")
        except (ModelNotAvailableError, ValueError) as exc:
            error_message = str(exc)

    with right:
        if error_message:
            st.error(error_message)
        prediction = st.session_state.get("last_prediction")
        if prediction:
            if prediction.get("model_version") != production["version"]:
                st.info(
                    f"This result was scored by {prediction.get('model_version')}, while production is now "
                    f"{production['version']}. Submit the form again to use the current champion."
                )
            _risk_card(prediction)
        else:
            _risk_placeholder(production)
        st.caption(
            "Risk bands: **high** at or above the decision threshold "
            f"({threshold:.2f}), **medium** from half the threshold ({0.5 * threshold:.2f}) up to it, "
            "and **low** below that."
        )


# -------------------------------------------------------------------- monitoring
def _psi_tone(status: str, drifted: bool) -> str:
    if status == "significant":
        return "bad"
    if drifted:
        return "warn"
    if status == "moderate":
        return "info"
    return "ok"


def _drift_rows_html(
    features: list[dict[str, Any]],
    action_threshold: float,
    missing_delta_threshold: float,
) -> str:
    max_psi = max((float(item.get("psi") or 0.0) for item in features), default=0.0)
    scale = max(max_psi * 1.08, action_threshold * 2.2, 0.05)
    marker = min(97.0, action_threshold / scale * 100.0)
    rows: list[str] = []
    for item in features:
        psi = float(item.get("psi") or 0.0)
        status = str(item.get("status") or "stable")
        drifted = bool(item.get("drifted"))
        tone = _psi_tone(status, drifted)
        width = min(100.0, max(1.0, psi / scale * 100.0)) if psi > 0 else 0.0
        badges = _badge(status, tone)
        if drifted:
            badges += _badge("drifted", "bad" if status == "significant" else "warn")
        missing_delta = float(item.get("missing_rate_delta") or 0.0)
        via_parts = item.get("drifted_by") or []
        via = f" · via {_esc(', '.join(str(part) for part in via_parts))}" if via_parts else ""
        row_class = "cr-drift-row drifted" if drifted else "cr-drift-row"
        rows.append(
            f'<div class="{row_class}">'
            f'<div class="cr-drift-top"><span class="cr-drift-name">{_esc(item.get("feature", ""))}'
            f'<span class="type">{_esc(item.get("type", ""))}</span></span>'
            f'<span class="cr-drift-badges">{badges}</span></div>'
            f'<div class="cr-track"><div class="cr-fill {tone}" style="width:{width:.1f}%"></div>'
            f'<div class="cr-threshold" style="left:{marker:.1f}%"></div></div>'
            f'<div class="cr-drift-meta"><span>PSI <b>{psi:.3f}</b></span>'
            f'<span>missing Δ <b>{missing_delta:+.1%}</b></span>'
            f'<span>drifted: <b>{"yes" if drifted else "no"}</b>{via}</span></div>'
            "</div>"
        )
    legend = (
        '<div class="cr-legend-row"><div class="cr-legend">'
        f'<span><i class="cr-legend-line"></i>action threshold PSI ≥ {action_threshold:.2f}</span>'
        f"<span>missing-rate shift trigger ≥ {missing_delta_threshold:.0%}</span>"
        "<span>bar colour: stable · moderate · drifted</span>"
        "</div></div>"
    )
    return legend + '<div class="cr-drift">' + "".join(rows) + "</div>"


def _triggers_html(report: dict[str, Any]) -> str:
    summary = report["summary"]
    thresholds = report["thresholds"]
    triggers = summary["triggers"]
    perf = summary.get("performance")
    if perf:
        drop = perf.get("roc_auc_drop")
        perf_detail = (
            f"ROC AUC drop {float(drop):+.3f} vs allowed {float(perf['max_allowed_drop']):.2f}"
            if drop is not None
            else "Reference ROC AUC unavailable"
        )
    else:
        perf_detail = "No labels in this batch · not evaluated"
    items = [
        (
            "Feature drift",
            f"{summary['drifted_feature_count']} of {summary['features_evaluated']} features drifted "
            f"(share {summary['feature_drift_share']:.0%}) · trigger ≥ {thresholds['retrain_drift_share']:.0%}",
            bool(triggers["feature_drift"]),
        ),
        (
            "Prediction score drift",
            f"PSI {summary['prediction_drift']['psi']:.3f} · trigger ≥ {thresholds['retrain_prediction_psi']:.2f}",
            bool(triggers["prediction_drift"]),
        ),
        ("Performance drop", perf_detail, bool(triggers["performance_drop"])),
    ]
    rows = "".join(
        f'<div class="cr-trigger"><div><div class="t">{_esc(name)}</div>'
        f'<div class="d">{_esc(detail)}</div></div>'
        f'{_badge("triggered", "bad") if fired else _badge("clear", "good")}</div>'
        for name, detail, fired in items
    )
    return f'<div class="cr-triggers">{rows}</div>'


def _render_monitoring_report(
    config: Config,
    report: dict[str, Any],
    production: dict[str, Any] | None,
) -> None:
    summary = report["summary"]
    current = report["current"]
    thresholds = report["thresholds"]
    prediction = summary["prediction_drift"]
    if production and report["model"]["version"] != production["version"]:
        st.info(
            f"This report was generated against model {report['model']['version']}, while production is now "
            f"{production['version']}. Run monitoring again to evaluate the current champion."
        )
    recommended = bool(summary["retrain_recommended"])
    if recommended:
        reasons = "".join(f"<li>{_esc(str(reason))}</li>" for reason in summary["reasons"])
        _html(
            '<div class="cr-banner bad"><div class="icon">!</div><div>'
            '<div class="title">Retraining recommended</div>'
            f'<div class="body">One or more drift or performance triggers fired for this batch.<ul>{reasons}</ul></div>'
            "</div></div>"
        )
    else:
        _html(
            '<div class="cr-banner good"><div class="icon">✓</div><div>'
            '<div class="title">No retraining needed</div>'
            f'<div class="body">No trigger fired for this batch. Feature drift share must stay below '
            f"{thresholds['retrain_drift_share']:.0%}, prediction-score PSI below "
            f"{thresholds['retrain_prediction_psi']:.2f}, and labeled ROC AUC may drop by at most "
            f"{thresholds['max_performance_drop']:.2f}.</div></div></div>"
        )

    actual = current.get("actual_churn_rate")
    _kpi_grid(
        [
            {
                "label": "Drifted features",
                "value": f"{summary['drifted_feature_count']} / {summary['features_evaluated']}",
                "sub": f"share {summary['feature_drift_share']:.0%} · trigger ≥ {thresholds['retrain_drift_share']:.0%}",
                "tone": "bad" if summary["triggers"]["feature_drift"] else "good",
            },
            {
                "label": "Max feature PSI",
                "value": f"{summary['max_feature_psi']:.3f}",
                "sub": f"<b>{_esc(str(summary.get('max_feature') or 'n/a'))}</b>",
                "tone": "bad" if summary["max_feature_psi"] >= thresholds["drift_action_threshold"] else "",
            },
            {
                "label": "Prediction-score PSI",
                "value": f"{prediction['psi']:.3f}",
                "sub": f"status {_esc(str(prediction['status']))} · trigger ≥ {thresholds['retrain_prediction_psi']:.2f}",
                "tone": "bad" if summary["triggers"]["prediction_drift"] else "good",
            },
            {
                "label": "Predicted churn rate",
                "value": f"{current['predicted_churn_rate']:.1%}",
                "sub": f"mean p {current['mean_churn_probability']:.3f}"
                + (f" · actual {actual:.1%}" if actual is not None else " · no labels"),
            },
        ]
    )

    left, right = st.columns([1.28, 1.0], gap="large")
    with left:
        with st.container(border=True):
            _panel_title(
                "Feature drift by PSI",
                f"{current['rows']:,} scored rows compared with the reference profile of "
                f"{report['model']['version']} · sorted by PSI",
            )
            _html(
                _drift_rows_html(
                    report["features"],
                    float(thresholds["drift_action_threshold"]),
                    float(thresholds["missing_rate_delta_threshold"]),
                )
            )
    with right:
        with st.container(border=True):
            _panel_title("Retrain triggers", "Any single trigger recommends retraining")
            _html(_triggers_html(report))
        performance = summary.get("performance")
        with st.container(border=True):
            _panel_title("Labeled performance", "Scored on batch rows that carry a churn label")
            if performance:
                _html(
                    _facts_grid(
                        [
                            (
                                "ROC AUC",
                                f"{_fmt(performance.get('roc_auc'))} "
                                f"<span class='cr-sub-inline'>vs {_fmt(performance.get('reference_test_roc_auc'))} ref</span>",
                            ),
                            ("ROC AUC drop", _fmt(performance.get("roc_auc_drop"))),
                            ("F1 score", _fmt(performance.get("f1"))),
                            ("Recall", _fmt(performance.get("recall"))),
                            ("Precision", _fmt(performance.get("precision"))),
                            ("Labeled rows", f"{int(performance.get('rows') or 0):,}"),
                        ]
                    )
                )
            else:
                st.caption(
                    "No target labels in this batch, so accuracy metrics were not evaluated. "
                    "Drift checks still ran."
                )
        with st.container(border=True):
            _panel_title("Batch at a glance")
            _html(
                _facts_grid(
                    [
                        ("Rows", f"{current['rows']:,}"),
                        ("Labeled rows", f"{current['labeled_rows']:,}"),
                        ("Mean probability", f"{current['mean_churn_probability']:.3f}"),
                        ("Reference predicted churn", _pct(prediction.get("reference_predicted_churn_rate"))),
                    ]
                )
            )

    feature_frame = pd.DataFrame(
        [
            {
                "feature": item["feature"],
                "type": item["type"],
                "psi": item["psi"],
                "status": item["status"],
                "drifted": item["drifted"],
                "drifted_by": ", ".join(item.get("drifted_by") or []),
                "missing_rate_reference": item.get("missing_rate_reference"),
                "missing_rate_current": item.get("missing_rate_current"),
                "missing_rate_delta": item.get("missing_rate_delta"),
            }
            for item in report["features"]
        ]
    )
    with st.expander("Feature drift table (raw values)"):
        st.dataframe(
            feature_frame,
            width="stretch",
            hide_index=True,
            column_config={
                "feature": st.column_config.TextColumn("Feature"),
                "type": st.column_config.TextColumn("Type"),
                "psi": st.column_config.NumberColumn("PSI", format="%.4f"),
                "status": st.column_config.TextColumn("Status"),
                "drifted": st.column_config.CheckboxColumn("Drifted"),
                "drifted_by": st.column_config.TextColumn("Drifted by"),
                "missing_rate_reference": st.column_config.NumberColumn("Missing (ref)", format="%.4f"),
                "missing_rate_current": st.column_config.NumberColumn("Missing (current)", format="%.4f"),
                "missing_rate_delta": st.column_config.NumberColumn("Missing Δ", format="%.4f"),
            },
        )
    st.download_button(
        "Download monitoring report (JSON)",
        data=json.dumps(report, indent=2),
        file_name=f"monitoring_{report['report_id']}.json",
        mime="application/json",
        key="download_monitoring",
    )
    st.caption(
        f"Report {report['report_id']} · source {report['source'].get('type')} · "
        f"model {report['model']['version']} (threshold {float(report['model']['threshold']):.2f}) · "
        f"generated {_when(report.get('generated_at'))}"
    )


def _page_monitoring(config: Config, production: dict[str, Any] | None) -> None:
    chips = [("Production " + production["version"], "good")] if production else []
    _hero(
        "Monitoring",
        "Catch drift before it hurts predictions",
        "Compare any labeled batch with the production model's reference profile: PSI per feature, "
        "missing-rate shifts, prediction-score drift and labeled performance.",
        chips,
    )
    if production is None:
        _html(
            _empty_html(
                "📡",
                "No production model to monitor",
                "Run the pipeline from Overview first. Monitoring compares incoming batches against "
                "the production model's reference profile.",
            )
        )
        return

    reports_dir = config.path_of("paths.reports")
    display_report: dict[str, Any] | None = st.session_state.get("dashboard_report")
    if display_report is None:
        display_report = _read_optional(reports_dir / "monitoring_report.json")
    error_message: str | None = None

    left, right = st.columns(2, gap="large")
    with left:
        with st.container(border=True):
            _panel_title(
                "Analyse a CSV batch",
                "Upload the 14 feature columns; customer_id and the churned label are optional.",
            )
            uploaded = st.file_uploader(
                "Upload a batch CSV",
                type=["csv"],
                key="monitor_upload",
                label_visibility="collapsed",
            )
            if uploaded is not None:
                payload = uploaded.getvalue()
                upload_hash = sha256_bytes(payload)
                upload_key = f"{uploaded.name}:{upload_hash}"
                if st.session_state.get("dashboard_upload_key") != upload_key:
                    st.session_state["dashboard_upload_key"] = upload_key
                    try:
                        batch = pd.read_csv(io.BytesIO(payload))
                        report = run_monitoring(config, data_frame=batch, source_name="dashboard_upload")
                        save_monitoring_report(config, report)
                        incoming = config.path_of("paths.incoming")
                        incoming.mkdir(parents=True, exist_ok=True)
                        upload_path = incoming / f"upload_{upload_hash[:10]}.csv"
                        upload_path.write_bytes(payload)
                        st.session_state["dashboard_report"] = report
                        st.session_state["dashboard_batch"] = {
                            "report_id": report["report_id"],
                            "path": str(upload_path),
                        }
                        display_report = report
                    except Exception as exc:  # noqa: BLE001 - shown to the operator
                        error_message = str(exc)
            st.caption("Uploads that include the churned label can be used to retrain directly from the report below.")
    with right:
        with st.container(border=True):
            _panel_title(
                "Simulate drift demo",
                "Create 800 synthetic customers with shorter tenure, lower satisfaction and more "
                "month-to-month contracts, then score them with the production model.",
            )
            run_demo = st.button(
                "Generate & analyse drift demo",
                type="primary",
                key="run_drift_demo",
                width="stretch",
            )
            st.caption("Writes data/incoming/churn_drift_batch.csv and saves the latest monitoring report.")
            if run_demo:
                with st.spinner("Generating drifted customers and scoring them..."):
                    try:
                        simulation = config.raw.get("simulation", {}) or {}
                        batch = generate_churn_data(
                            n_rows=int(simulation.get("drift_rows", 800)),
                            seed=int(simulation.get("drift_seed", 2025)),
                            drift_weight=1.0,
                            id_prefix="DRF",
                        )
                        demo_path = config.output_dir("incoming") / "churn_drift_batch.csv"
                        batch.to_csv(demo_path, index=False)
                        report = run_monitoring(config, data_frame=batch, source_name="dashboard_demo")
                        save_monitoring_report(config, report)
                        st.session_state["dashboard_report"] = report
                        st.session_state["dashboard_batch"] = {
                            "report_id": report["report_id"],
                            "path": str(demo_path),
                        }
                        display_report = report
                        error_message = None
                    except Exception as exc:  # noqa: BLE001 - shown to the operator
                        error_message = str(exc)

    if error_message:
        st.error(error_message)
    if display_report is None:
        _html(
            _empty_html(
                "📊",
                "No monitoring report yet",
                "Upload a batch CSV or run the drift demo above to see PSI by feature, retrain triggers "
                "and labeled performance.",
            )
        )
        return

    _render_monitoring_report(config, display_report, production)

    source_info = display_report.get("source") or {}
    batch_info = st.session_state.get("dashboard_batch") or {}
    candidate_paths: list[str] = []
    if batch_info.get("report_id") == display_report.get("report_id") and batch_info.get("path"):
        candidate_paths.append(str(batch_info["path"]))
    if source_info.get("type") == "batch" and source_info.get("path"):
        candidate_paths.append(str(source_info["path"]))
    batch_path = next((path for path in candidate_paths if path and Path(path).is_file()), None)
    labeled_rows = int((display_report.get("current") or {}).get("labeled_rows") or 0)
    if batch_path and labeled_rows > 0:
        with st.container(border=True):
            _panel_title(
                "Close the loop",
                "Retrain on the historical dataset plus this labeled batch. The candidate still has to pass "
                "all quality gates and beat the current champion before it is promoted.",
            )
            if st.button("Retrain on this batch", type="primary", key="retrain_btn"):
                with st.spinner("Building the combined dataset, training candidates and evaluating (~25 seconds)..."):
                    try:
                        result, _info = retrain_from_batch(config, batch_path)
                    except Exception as exc:  # noqa: BLE001 - shown to the operator
                        st.error(f"Could not start retrain: {exc}")
                    else:
                        if result.status == "succeeded":
                            summary = result.manifest.get("summary") or {}
                            metrics = summary.get("test_metrics") or {}
                            _set_flash(
                                "success",
                                f"Retrain run {result.run_id} finished: {_pretty_model(summary.get('selected_model'))} "
                                f"(test ROC AUC {_fmt(metrics.get('roc_auc'))}, F1 {_fmt(metrics.get('f1'))}) "
                                f"registered as {summary.get('candidate_version')} → {summary.get('candidate_stage')}. "
                                f"{summary.get('promotion_reason', '')}",
                            )
                            for key in (
                                "dashboard_report",
                                "dashboard_batch",
                                "dashboard_upload_key",
                                "last_prediction",
                            ):
                                st.session_state.pop(key, None)
                            _clear_caches()
                            st.rerun()
                        else:
                            st.error(f"Retrain pipeline failed: {result.error}")
            st.caption(f"Batch: {display_path(Path(batch_path), config.root)}")


# ---------------------------------------------------------------------- registry
def _model_card_html(model: dict[str, Any], production: dict[str, Any] | None) -> str:
    test = model.get("metrics", {}).get("test", {})
    stage = str(model.get("stage", "candidate"))
    active = " production" if production and model["version"] == production["version"] else ""
    return (
        f'<div class="cr-model{active}">'
        f'<div class="cr-model-head"><span class="cr-model-version">{_esc(model["version"])}</span>'
        f'{_badge(stage, STAGE_TONES.get(stage, "muted"))}</div>'
        f'<div class="cr-model-name">{_esc(_pretty_model(model.get("model_name")))}</div>'
        f'<div class="cr-model-metrics"><div><b>{_fmt(test.get("roc_auc"))}</b><span>Test AUC</span></div>'
        f'<div><b>{_fmt(test.get("f1"))}</b><span>Test F1</span></div>'
        f'<div><b>{float(model.get("threshold") or 0.0):.2f}</b><span>Threshold</span></div></div>'
        f'<div class="cr-model-meta">Run <span class="cr-mono">{_esc(model.get("pipeline_run_id", "n/a"))}</span><br>'
        f'{_esc(_when(model.get("created_at")))}</div>'
        "</div>"
    )


def _page_registry(
    config: Config,
    registry: ModelRegistry,
    production: dict[str, Any] | None,
    models: list[dict[str, Any]],
) -> None:
    chips: list[tuple[str, str]] = [
        (f"Production {production['version']}", "good")
        if production
        else ("No production model", "warn"),
        (f"{len(models)} registered version" + ("s" if len(models) != 1 else ""), "violet"),
    ]
    _hero(
        "Registry",
        "Every model version, its evidence and its stage",
        "A candidate is promoted only when it clears all quality gates and beats the current champion. "
        "Roll back instantly if a promotion disappoints.",
        chips,
    )
    if not models:
        _html(
            _empty_html(
                "🗂️",
                "No models registered yet",
                "Run the pipeline from Overview. Each run registers a new immutable version with its own "
                "metrics, model card, plots and reference profile.",
            )
        )
        return

    _html('<div class="cr-models">' + "".join(_model_card_html(model, production) for model in models) + "</div>")
    by_version = {model["version"]: model for model in models}
    versions = [model["version"] for model in models]
    if st.session_state.get("registry_selected") not in by_version:
        st.session_state.pop("registry_selected", None)

    left, right = st.columns([1.0, 1.15], gap="large")
    with left:
        with st.container(border=True):
            _panel_title(
                "Registry actions",
                "Manual promotion and rollback apply immediately and are recorded in the registry.",
            )
            selected = st.selectbox(
                "Model version",
                versions,
                key="registry_selected",
                format_func=lambda version: (
                    f"{version} · {by_version[version]['stage']} · "
                    f"{_pretty_model(by_version[version]['model_name'])}"
                ),
            )
            record = by_version[selected]
            force = st.checkbox(
                "Force promotion even if quality gates failed",
                value=False,
                key="force_promote",
                help="Only for an explicit exception; the override is recorded in the registry.",
            )
            action_col1, action_col2 = st.columns(2)
            with action_col1:
                promote_clicked = st.button(
                    "Promote to production",
                    key="promote_btn",
                    type="primary",
                    disabled=record.get("stage") == "production",
                    width="stretch",
                )
            with action_col2:
                rollback_clicked = st.button(
                    "Roll back to previous",
                    key="rollback_btn",
                    disabled=production is None,
                    width="stretch",
                )
            if promote_clicked:
                try:
                    registry.promote(selected, force=bool(force), reason="Manual promotion via dashboard")
                except RegistryError as exc:
                    st.error(str(exc))
                else:
                    _set_flash("success", f"{selected} is now the production model.")
                    _clear_caches()
                    st.rerun()
            if rollback_clicked:
                try:
                    restored = registry.rollback()
                except RegistryError as exc:
                    st.error(str(exc))
                else:
                    _set_flash(
                        "success",
                        f"Rolled back to {restored['version']} ({_pretty_model(restored['model_name'])}).",
                    )
                    _clear_caches()
                    st.rerun()
            promotion = record.get("promotion") or {}
            if promotion.get("reason"):
                st.caption(f"Promotion note: {promotion['reason']}")
    with right:
        with st.container(border=True):
            _panel_title(
                f"Selected model · {selected}",
                f"{_pretty_model(record.get('model_name'))} · {record.get('stage')} · "
                f"created {_when(record.get('created_at'))}",
            )
            test = (record.get("metrics") or {}).get("test") or {}
            _html(
                _facts_grid(
                    [
                        ("Test ROC AUC", _fmt(test.get("roc_auc"))),
                        ("Test R²", _fmt(test.get("r2"))),
                        ("Test F1", _fmt(test.get("f1"))),
                        ("Threshold", f"{float(record.get('threshold') or 0.0):.2f}"),
                        ("Training rows", f"{int((record.get('dataset') or {}).get('rows') or 0):,}"),
                    ]
                )
            )
            card_path: Path | None = None
            if record.get("model_card"):
                try:
                    card_path = registry.artifact_path(record, "model_card")
                except RegistryError:
                    card_path = None
            if card_path is not None and card_path.is_file():
                with st.expander("Model card"):
                    st.markdown(card_path.read_text(encoding="utf-8"))
            else:
                st.caption("No model card file was found for this version.")

    plots_dir = config.path_of("registry.dir") / selected / "plots"
    plot_files = [(name, plots_dir / name) for name in PLOT_LABELS if (plots_dir / name).is_file()]
    if plot_files:
        with st.container(border=True):
            _panel_title(f"Evaluation plots · {selected}", "Generated on the held-out test split during training")
            for start in range(0, len(plot_files), 2):
                pair = plot_files[start : start + 2]
                plot_cols = st.columns(2, gap="large")
                for column, (name, path) in zip(plot_cols, pair):
                    with column:
                        st.image(str(path), caption=PLOT_LABELS[name], width="stretch")

    tracking_path = config.path_of("paths.tracking")
    tracking_rows = LocalTracker(tracking_path).summary_rows()
    with st.container(border=True):
        _panel_title(
            "Experiment tracking",
            f"{len(tracking_rows)} local records in {display_path(tracking_path, config.root)} · newest first",
        )
        if tracking_rows:
            tracking_frame = pd.DataFrame(tracking_rows[:25])
            st.dataframe(
                tracking_frame,
                width="stretch",
                hide_index=True,
                column_config={
                    "run_id": st.column_config.TextColumn("Run", width="medium"),
                    "run_name": st.column_config.TextColumn("Name"),
                    "run_type": st.column_config.TextColumn("Type"),
                    "status": st.column_config.TextColumn("Status"),
                    "logged_at": st.column_config.TextColumn("Logged at"),
                    "model_name": st.column_config.TextColumn("Model"),
                    "cv_roc_auc": st.column_config.NumberColumn("CV AUC", format="%.4f"),
                    "validation_roc_auc": st.column_config.NumberColumn("Val AUC", format="%.4f"),
                    "test_roc_auc": st.column_config.NumberColumn("Test AUC", format="%.4f"),
                    "test_f1": st.column_config.NumberColumn("Test F1", format="%.4f"),
                    "test_recall": st.column_config.NumberColumn("Recall", format="%.4f"),
                    "duration_seconds": st.column_config.NumberColumn("Seconds", format="%.2f"),
                },
            )
        else:
            st.caption("No experiment runs have been logged yet.")

    runs_dir = config.path_of("paths.pipeline_runs")
    run_records: list[dict[str, Any]] = []
    if runs_dir.is_dir():
        for path in sorted(runs_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            if path.name == "latest.json":
                continue
            try:
                run = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            summary = run.get("summary") or {}
            run_records.append(
                {
                    "run_id": run.get("run_id"),
                    "status": run.get("status"),
                    "started_at": run.get("started_at"),
                    "duration_seconds": run.get("duration_seconds"),
                    "selected_model": summary.get("selected_model"),
                    "test_roc_auc": (summary.get("test_metrics") or {}).get("roc_auc"),
                    "candidate_stage": summary.get("candidate_stage"),
                    "production_after": summary.get("production_version_after"),
                    "error": run.get("error"),
                }
            )
    with st.container(border=True):
        _panel_title("Pipeline run history", f"{len(run_records)} runs recorded · newest first")
        if run_records:
            st.dataframe(
                pd.DataFrame(run_records[:15]),
                width="stretch",
                hide_index=True,
                column_config={
                    "run_id": st.column_config.TextColumn("Run", width="medium"),
                    "status": st.column_config.TextColumn("Status"),
                    "started_at": st.column_config.TextColumn("Started at"),
                    "duration_seconds": st.column_config.NumberColumn("Seconds", format="%.1f"),
                    "selected_model": st.column_config.TextColumn("Selected model"),
                    "test_roc_auc": st.column_config.NumberColumn("Test AUC", format="%.4f"),
                    "candidate_stage": st.column_config.TextColumn("Stage"),
                    "production_after": st.column_config.TextColumn("Production after"),
                    "error": st.column_config.TextColumn("Error", width="large"),
                },
            )
        else:
            st.caption("No pipeline runs recorded yet.")


# -------------------------------------------------------------------- data reset
def _inventory_html(rows: list[dict[str, Any]]) -> str:
    body = []
    for row in rows:
        exists = bool(row.get("exists"))
        badge = _badge("present", "good") if exists else _badge("not created", "muted")
        files = f"{int(row['files']):,}" if exists else "—"
        size = _fmt_bytes(float(row["size_bytes"])) if exists else "—"
        body.append(
            f'<tr><td><b>{_esc(row["label"])}</b><div class="cr-sub">{_esc(row["description"])}</div></td>'
            f'<td><span class="cr-mono">{_esc(row["path"])}</span></td>'
            f'<td class="num">{files}</td><td class="num">{size}</td>'
            f'<td style="text-align:right;">{badge}</td></tr>'
        )
    return (
        '<table class="cr-table"><thead><tr><th>Location</th><th>Path</th><th class="num">Files</th>'
        '<th class="num">Size</th><th style="text-align:right;">Status</th></tr></thead><tbody>'
        + "".join(body)
        + "</tbody></table>"
    )


def _reset_preview_html(plan: dict[str, Any]) -> str:
    existing = [target for target in plan["targets"] if target.get("exists")]
    if not existing:
        return '<p style="color:#8fa3c4;font-size:.86rem;margin:8px 0 0;">Nothing to remove for this scope: generated files are already absent.</p>'
    rows = "".join(
        f'<tr><td><b>{_esc(target["label"])}</b></td>'
        f'<td><span class="cr-mono">{_esc(target["path"])}</span></td>'
        f'<td class="num">{int(target["files"]):,}</td>'
        f'<td class="num">{_fmt_bytes(float(target["size_bytes"]))}</td></tr>'
        for target in existing
    )
    total_files = sum(int(target["files"]) for target in existing)
    total_bytes = sum(float(target["size_bytes"]) for target in existing)
    return (
        '<table class="cr-table"><thead><tr><th>Will remove</th><th>Path</th><th class="num">Files</th>'
        '<th class="num">Size</th></tr></thead><tbody>'
        + rows
        + f'<tr><td><b>Total</b></td><td></td><td class="num"><b>{total_files:,}</b></td>'
        f'<td class="num"><b>{_fmt_bytes(total_bytes)}</b></td></tr></tbody></table>'
    )


_SCOPE_LABELS = {"full": "everything (data, models, runs, logs and reports)", "data": "data files only"}


# --------------------------------------------------------------------- test cases
_TEST_FILE_NOTES = {
    "test_data.py": "Synthetic data generation, snapshots, retrain dataset building",
    "test_validation.py": "Data-contract checks (schema, ranges, duplicates, target balance)",
    "test_modeling.py": "Metrics incl. probability R², F1 threshold tuning, quality gates",
    "test_registry.py": "Registration, promotion, rollback, bundle integrity",
    "test_pipeline.py": "Full pipeline stages, manifests and failure handling",
    "test_api.py": "Health/info/predict endpoints, validation errors, no-model 503",
    "test_inference.py": "ModelService loading, batch scoring, prediction logging",
    "test_monitoring.py": "PSI drift, retrain triggers, monitoring reports",
    "test_maintenance.py": "Workspace inventory and safe reset scopes (full / data)",
    "test_dashboard.py": "This dashboard: every page renders, scoring, reset flows",
}


def _case_head(case_no: int, title: str, explanation: str, passed: bool | None) -> None:
    status = ""
    if passed is True:
        status = "&nbsp;" + _badge("PASS", "good")
    elif passed is False:
        status = "&nbsp;" + _badge("FAIL", "bad")
    _html(
        f'<div class="cr-panel-head"><div class="cr-panel-title">Case {case_no:02d} · {_esc(title)}{status}</div>'
        f'<div class="cr-panel-sub">{_esc(explanation)}</div></div>'
    )


def _metrics_table_html(evaluation: dict[str, Any]) -> str:
    metrics = evaluation.get("metrics") or {}
    rows_spec = [
        ("ROC AUC", "roc_auc"),
        ("PR AUC", "pr_auc"),
        ("R² (probabilities)", "r2"),
        ("F1", "f1"),
        ("Precision", "precision"),
        ("Recall", "recall"),
        ("Accuracy", "accuracy"),
        ("Brier score", "brier_score"),
        ("Log loss", "log_loss"),
    ]
    body = ""
    for label, key in rows_spec:
        cells = ""
        for split in ("train", "validation", "test"):
            value = ((metrics.get(split) or {}).get(key))
            strong = split == "test" and key in ("r2", "roc_auc")
            text = f"<b>{_fmt(value, 4)}</b>" if strong else _fmt(value, 4)
            cells += f'<td class="num">{text}</td>'
        body += f"<tr><td>{_esc(label)}</td>{cells}</tr>"
    return (
        '<table class="cr-table"><thead><tr><th>Metric</th><th class="num">Train</th>'
        '<th class="num">Validation</th><th class="num">Test (holdout)</th></tr></thead>'
        f"<tbody>{body}</tbody></table>"
    )


def _benchmark_table_html(rows: list[dict[str, Any]], deployed_variant: str | None) -> str:
    body = ""
    for row in rows:
        deployed = deployed_variant is not None and row.get("variant") == deployed_variant
        badge = f'&nbsp; {_badge("deployed best", "ok")}' if deployed else ""
        body += (
            f'<tr class="{"cr-selected" if deployed else ""}">'
            f"<td><b>{_esc(str(row.get('variant', '')))}</b>{badge}</td>"
            f"<td>{_esc(str(row.get('group', '')))}</td>"
            f'<td class="num">{_fmt(row.get("val_r2"), 4)}</td>'
            f'<td class="num"><b>{_fmt(row.get("test_r2"), 4)}</b></td>'
            f'<td class="num">{_fmt(row.get("test_auc"), 4)}</td></tr>'
        )
    return (
        '<table class="cr-table"><thead><tr><th>Variant</th><th>Group</th>'
        '<th class="num">Val R²</th><th class="num">Test R²</th><th class="num">Test ROC AUC</th>'
        f"</tr></thead><tbody>{body}</tbody></table>"
    )


def _sweep_table_html(rows: list[dict[str, Any]]) -> str:
    body = ""
    for row in rows:
        maxed = row.get("test_r2") == max((r.get("test_r2") or 0) for r in rows)
        badge = f'&nbsp; {_badge("ceiling", "info")}' if maxed else ""
        body += (
            f"<tr><td><b>{_esc(str(row.get('variant', '')))}</b>{badge}</td>"
            f'<td class="num">{_fmt(row.get("churn_rate"), 4)}</td>'
            f'<td class="num">{_fmt(row.get("val_r2"), 4)}</td>'
            f'<td class="num"><b>{_fmt(row.get("test_r2"), 4)}</b></td>'
            f'<td class="num">{_fmt(row.get("test_auc"), 4)}</td></tr>'
        )
    return (
        '<table class="cr-table"><thead><tr><th>Generator setting</th><th class="num">Churn rate</th>'
        '<th class="num">Val R²</th><th class="num">Test R²</th><th class="num">Test ROC AUC</th>'
        f"</tr></thead><tbody>{body}</tbody></table>"
    )


def _pytest_inventory(config: Config) -> tuple[list[tuple[str, int]], int]:
    tests_dir = config.root / "tests"
    rows: list[tuple[str, int]] = []
    total = 0
    if tests_dir.is_dir():
        for path in sorted(tests_dir.glob("test_*.py")):
            try:
                count = path.read_text(encoding="utf-8").count("def test_")
            except OSError:
                count = 0
            rows.append((path.name, count))
            total += count
    return rows, total


def _page_test_cases(
    config: Config,
    production: dict[str, Any] | None,
    reports_dir: Path,
) -> None:
    evaluation = _read_optional(reports_dir / "evaluation.json")
    validation = _read_optional(reports_dir / "validation_report.json")
    monitoring = _read_optional(reports_dir / "monitoring_report.json")
    benchmark = _read_optional(config.root / "docs" / "r2_comparison.json")
    test_rows, test_total = _pytest_inventory(config)

    test_metrics = ((production or {}).get("metrics") or {}).get("test") or {}
    gates = ((production or {}).get("quality_gates") or {}).get("gates") or []
    chips: list[tuple[str, str]] = []
    if production:
        chips.append((f"Champion {production['version']}", "good"))
    chips.append((f"Test R² {_fmt(test_metrics.get('r2'), 4)}", "info"))
    if gates:
        passed_gates = sum(1 for g in gates if g.get("passed"))
        chips.append((f"Gates {passed_gates}/{len(gates)} passed", "good" if passed_gates == len(gates) else "bad"))
    chips.append((f"{test_total} pytest cases", ""))
    _hero(
        "Test cases",
        "Every check this project runs, explained",
        "Ten cases walk the full lifecycle — data, selection, holdout test, gates, the R² benchmark that picked "
        "the deployed model, drift monitoring, serving, the automated test suite and reset safety. Each panel "
        "states what is checked, why it matters, and the live result.",
        chips,
    )

    if not evaluation:
        with st.container(border=True):
            _html(
                _empty_html(
                    "🧪",
                    "No pipeline run yet",
                    "Cases 01–06 need a trained champion. Press Overview → Run the pipeline now, then return here.",
                )
            )
    else:
        dataset = evaluation.get("dataset") or {}
        expected_rows = int(((config.raw.get("data") or {}).get("synthetic") or {}).get("n_rows") or 0)
        actual_rows = int(dataset.get("rows") or 0)

        with st.container(border=True):
            _case_head(
                1,
                "Data ingest & reproducibility",
                "Synthetic customers are generated from a fixed seed and snapshotted with a SHA-256 hash, "
                "so every run starts from identical bytes. Pass = row count matches config.",
                expected_rows == 0 or actual_rows == expected_rows,
            )
            _html(
                _facts_grid(
                    [
                        ("Rows", f"{actual_rows:,}"),
                        ("Seed", _esc(str((evaluation.get("split") or {}).get("seed", "n/a")))),
                        ("Dataset", _esc(str(dataset.get("dataset_id", "n/a")))),
                        ("SHA-256 (16)", _esc(str(dataset.get("sha256", "n/a"))[:16] + "…")),
                    ]
                )
            )

        with st.container(border=True):
            checks = (validation or {}).get("checks") or []
            passed_checks = sum(1 for c in checks if c.get("status") == "passed")
            _case_head(
                2,
                "Data contract validation",
                "Schema, range, duplicate and balance rules run before training; a hard failure stops the pipeline "
                "instead of training on garbage. Pass = contract report passed.",
                bool((validation or {}).get("passed")) if validation else None,
            )
            _html(
                _facts_grid(
                    [
                        ("Checks passed", f"{passed_checks} of {len(checks)}"),
                        ("Valid rows", f"{int(dataset.get('validated_rows') or actual_rows):,}"),
                        ("Run", _esc(str((validation or {}).get("run_id", "n/a")))),
                    ]
                )
            )

        with st.container(border=True):
            _case_head(
                3,
                "Candidate selection on validation",
                "All three model families are tuned by cross-validation and ranked on the validation split only — "
                "the test set stays untouched during selection, so its score is an honest forecast.",
                True,
            )
            _html(_candidate_table_html(evaluation))

        with st.container(border=True):
            _case_head(
                4,
                "Holdout test — incl. probability R²",
                "The champion is scored once on unseen test customers. R² here is r2_score(labels, predicted "
                "probabilities) — a Brier skill score: 0 = guessing the average churn rate, 0.50 = the model "
                "explains half the variance in who churns.",
                bool(test_metrics),
            )
            _html(_metrics_table_html(evaluation))
            st.caption(
                "Unlike ROC AUC, R² punishes mis-calibrated probabilities: two models with identical AUC can "
                "differ on R². That is exactly what Cases 06 exposes."
            )

        if production:
            with st.container(border=True):
                gates_obj = production.get("quality_gates") or {}
                _case_head(
                    5,
                    "Quality gates before promotion",
                    "Minimum ROC AUC / precision / recall / F1 and a max train–test overfit gap from config.yaml. "
                    "All gates must pass before a version may serve traffic.",
                    bool(gates_obj.get("passed")),
                )
                _html(_gates_table(gates))

        with st.container(border=True):
            _case_head(
                6,
                "R² benchmark — how the deployed model was chosen",
                "Every candidate and variant re-scored on the same test split (docs/r2_comparison.json). "
                "The deployed row is the pipeline-tuned champion: logistic regression without class weights — "
                "same AUC as the balanced variant, +0.012 test R² from better-calibrated probabilities.",
                True,
            )
            if benchmark:
                results = benchmark.get("results") or []
                main_rows = [r for r in results if r.get("group") != "signal sweep"]
                sweep_rows = [r for r in results if r.get("group") == "signal sweep"]
                deployed_variant = str((production or {}).get("model_name") or "logistic_regression")
                if main_rows:
                    _html(_benchmark_table_html(main_rows, deployed_variant))
                if sweep_rows:
                    st.write("")
                    _panel_title(
                        "Generator-signal ceiling (exploration only)",
                        "Cranking the synthetic signal scale makes the task itself easier (R² up to 0.6784, churn "
                        "rate up to 48%). That changes the dataset, not the model — so it is documented, not deployed.",
                    )
                    _html(_sweep_table_html(sweep_rows))
            else:
                st.caption("No benchmark file found at docs/r2_comparison.json — re-run the benchmark script to populate this case.")

    with st.container(border=True):
        summary = (monitoring or {}).get("summary") or {}
        drifted = summary.get("drifted_feature_count")
        _case_head(
            7,
            "Drift monitoring",
            "Live batches are compared with the training-time reference profile: per-feature PSI, prediction-score "
            "PSI and labeled performance decide whether retraining is recommended.",
            None if monitoring is None else True,
        )
        if monitoring:
            pred_drift = summary.get("prediction_drift") or {}
            _html(
                _facts_grid(
                    [
                        ("Drifted features", f"{drifted} of {summary.get('features_evaluated', 'n/a')}"),
                        ("Max feature PSI", f"{_fmt(summary.get('max_feature_psi'), 3)} · {_esc(str(summary.get('max_feature', 'n/a')))}"),
                        ("Prediction PSI", _fmt(pred_drift.get("psi"), 3)),
                        (
                            "Retrain recommended",
                            _badge("YES", "bad") if monitoring.get("retrain_recommended") else _badge("No", "good"),
                        ),
                    ]
                )
            )
        else:
            st.caption("No monitoring report yet — generate the drift demo on the Monitoring page.")

    with st.container(border=True):
        log_summary = summarize_prediction_log(config)
        _case_head(
            8,
            "Serving & prediction log",
            "Every API, CLI and dashboard prediction is appended to monitoring/predictions.jsonl, creating the "
            "feedback data that monitoring (Case 07) later audits.",
            True,
        )
        _html(
            _facts_grid(
                [
                    ("Logged predictions", f"{log_summary['total_predictions']:,}"),
                    ("Scoring requests", f"{log_summary['requests']:,}"),
                    ("Labeled rows", f"{log_summary['labeled_predictions']:,}"),
                ]
            )
        )

    with st.container(border=True):
        _case_head(
            9,
            "Automated pytest suite",
            "The `tests/` folder is the project's regression net: unit, integration, API, dashboard (headless "
            "AppTest) and reset-safety tests. Run it any time with: python -m pytest -q",
            True,
        )
        if test_rows:
            body = "".join(
                f"<tr><td class='cr-mono'>{_esc(name)}</td><td>{_esc(_TEST_FILE_NOTES.get(name, ''))}</td>"
                f'<td class="num">{count}</td></tr>'
                for name, count in test_rows
            )
            _html(
                '<table class="cr-table"><thead><tr><th>Test file</th><th>What it covers</th>'
                f'<th class="num">Cases</th></tr></thead><tbody>{body}'
                f'<tr><td><b>Total</b></td><td></td><td class="num"><b>{test_total}</b></td></tr></tbody></table>'
            )
        else:
            st.caption("Tests folder not found next to this deployment.")

    with st.container(border=True):
        inventory = collect_project_inventory(config)
        present = sum(1 for row in inventory if row["exists"])
        _case_head(
            10,
            "Workspace reset safety",
            "Reset (Data & reset page / `churn-mlops reset`) may only delete generated folders inside the project "
            "root — source, config, tests and docs are structurally out of scope. Guarded, always on.",
            True,
        )
        _html(
            _facts_grid(
                [
                    ("Generated locations present", f"{present} of {len(inventory)}"),
                    ("Scopes", "full · data"),
                    ("Dry-run preview", _badge("yes", "ok")),
                ]
            )
        )


def _page_data(config: Config) -> None:
    inventory = collect_project_inventory(config)
    total_files = sum(int(row["files"]) for row in inventory)
    total_bytes = sum(float(row["size_bytes"]) for row in inventory)
    present = sum(1 for row in inventory if row["exists"])
    _hero(
        "Data & reset",
        "Inspect generated state and return to a clean slate",
        "Everything the pipeline writes lives in the folders below, all declared in config.yaml. Reset removes "
        "only those generated files — source code, configuration, tests and documentation are never touched.",
        [
            (f"{present} of {len(inventory)} locations present", "info"),
            (f"{total_files:,} files", ""),
            (_fmt_bytes(total_bytes), ""),
        ],
    )

    with st.container(border=True):
        _panel_title(
            "Workspace inventory",
            f"{present} of {len(inventory)} generated locations exist · {total_files:,} files · {_fmt_bytes(total_bytes)}",
        )
        _html(_inventory_html(inventory))

    reset_result = st.session_state.pop("reset_result", None)
    if reset_result:
        with st.container(border=True):
            _panel_title(
                "Last reset completed",
                f"Scope: {_SCOPE_LABELS.get(reset_result.get('scope'), reset_result.get('scope'))} · "
                f"freed {_fmt_bytes(float(reset_result.get('freed_bytes') or 0))} · {_when(reset_result.get('reset_at'))}",
            )
            removed = reset_result.get("removed") or []
            if removed:
                _html(
                    '<div class="cr-drift-meta" style="margin-top:2px;gap:8px;flex-direction:column;">'
                    + "".join(f'<span>removed <b class="cr-mono">{_esc(path)}</b></span>' for path in removed)
                    + "</div>"
                )

    scope = st.radio(
        "What should be removed?",
        ["full", "data"],
        key="reset_scope",
        horizontal=True,
        format_func=lambda value: (
            "Everything · data, models, runs, logs & reports"
            if value == "full"
            else "Data files only · raw, validated & incoming"
        ),
    )
    try:
        plan = reset_project(config, scope=scope, dry_run=True)
        plan_error: str | None = None
    except ResetError as exc:
        plan = {"targets": []}
        plan_error = str(exc)

    with st.container(border=True):
        _panel_title(
            "Reset workspace",
            "This permanently deletes the selected generated files and cannot be undone.",
        )
        if plan_error:
            st.error(plan_error)
        else:
            _html(_reset_preview_html(plan))
            existing = [target for target in plan["targets"] if target.get("exists")]
            st.write("")
            confirmed = st.checkbox(
                "I understand this permanently deletes the selected files.",
                key="reset_confirm",
            )
            clicked = st.button(
                "Reset workspace",
                type="primary",
                key="reset_button",
                disabled=not (confirmed and existing),
            )
            if clicked:
                try:
                    result = reset_project(config, scope=scope)
                except ResetError as exc:
                    st.error(str(exc))
                else:
                    st.session_state["reset_result"] = result
                    for key in (
                        "dashboard_report",
                        "dashboard_batch",
                        "dashboard_upload_key",
                        "last_prediction",
                        "registry_selected",
                        "force_promote",
                        "reset_confirm",
                    ):
                        st.session_state.pop(key, None)
                    _clear_caches()
                    _set_flash(
                        "success",
                        f"Workspace reset ({_SCOPE_LABELS.get(scope, scope)}); freed "
                        f"{_fmt_bytes(float(result['freed_bytes']))}. "
                        + (
                            "Open Overview and run the pipeline to train a fresh champion."
                            if scope == "full"
                            else "Run the pipeline to regenerate the dataset."
                        ),
                    )
                    st.rerun()
            st.caption(
                "Safety checks: every target must resolve inside the project root, and code, config, tests, "
                "docs and .streamlit settings are never part of the reset scope."
            )


# -------------------------------------------------------------------------- main
def main() -> None:
    try:
        config = _get_config(os.environ.get(ENV_CONFIG))
    except Exception as exc:  # noqa: BLE001 - display config problems in the UI
        st.error(f"Could not load configuration: {exc}")
        st.stop()
    _inject_css()

    registry = ModelRegistry(config)
    try:
        production = registry.get_production()
        models = registry.list_models()
    except RegistryError as exc:
        st.error(f"Registry problem: {exc}")
        st.stop()
    latest_run = _read_optional(config.path_of("paths.pipeline_runs") / "latest.json")

    page = _render_sidebar(config, production, latest_run, len(models))
    _render_flashes()

    if page == "Overview":
        _page_overview(config, registry, production, models, latest_run, config.path_of("paths.reports"))
    elif page == "Score a customer":
        _page_score(config, production)
    elif page == "Monitoring":
        _page_monitoring(config, production)
    elif page == "Registry":
        _page_registry(config, registry, production, models)
    elif page == "Test cases":
        _page_test_cases(config, production, config.path_of("paths.reports"))
    else:
        _page_data(config)


main()
