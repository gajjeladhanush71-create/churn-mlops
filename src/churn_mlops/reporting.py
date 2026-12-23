"""Plots and model-card generation for evaluation reports."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

# Dark palette matching the Streamlit control room so the plots sit seamlessly
# inside the dashboard's model panel.
PRIMARY = "#2dd4bf"
ACCENT = "#f59e0b"
GOOD = "#34d399"
DANGER = "#fb7185"
GRID = "#24324d"
SURFACE = "#0e1729"
TEXT = "#e8eefb"
MUTED = "#93a4c3"
BASELINE = "#94a3b8"
CONFUSION_INK = "#04222a"

_CONFUSION_CMAP = LinearSegmentedColormap.from_list(
    "churn_teal", ["#12223a", "#155e63", "#2dd4bf"]
)


def _base_axes(title: str, xlabel: str, ylabel: str) -> tuple[Any, Any]:
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    ax.set_title(title, fontsize=12, fontweight="bold", loc="left", color=TEXT, pad=12)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.grid(True, color=GRID, linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)
    return fig, ax


def _save(fig: Any, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return path


def _save_roc_curve(
    y_true: np.ndarray, probs: np.ndarray, path: Path, auc_value: float | None
) -> Path:
    fpr, tpr, _ = roc_curve(y_true, probs)
    fig, ax = _base_axes("ROC curve - holdout test set", "False positive rate", "True positive rate")
    ax.plot(fpr, tpr, color=PRIMARY, linewidth=2.2, label=f"Model (AUC = {auc_value:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color=BASELINE, linewidth=1.2, label="Random")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.legend(loc="lower right", frameon=False, labelcolor=TEXT)
    return _save(fig, path)


def _save_pr_curve(y_true: np.ndarray, probs: np.ndarray, path: Path) -> Path:
    precision, recall, _ = precision_recall_curve(y_true, probs)
    ap = float(average_precision_score(y_true, probs))
    prevalence = float(np.mean(y_true))
    fig, ax = _base_axes(
        "Precision-recall curve - holdout test set", "Recall", "Precision"
    )
    ax.plot(recall, precision, color=ACCENT, linewidth=2.2, label=f"Model (AP = {ap:.3f})")
    ax.axhline(
        prevalence,
        linestyle="--",
        color=BASELINE,
        linewidth=1.2,
        label=f"Prevalence ({prevalence:.3f})",
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.legend(loc="upper right", frameon=False, labelcolor=TEXT)
    return _save(fig, path)


def _save_confusion_matrix(
    y_true: np.ndarray, preds: np.ndarray, path: Path
) -> Path:
    matrix = confusion_matrix(y_true, preds, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    ax.imshow(matrix, cmap=_CONFUSION_CMAP)
    labels = ["Retained (0)", "Churned (1)"]
    ax.set_xticks([0, 1], labels=labels)
    ax.set_yticks([0, 1], labels=labels)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_xlabel("Predicted label", color=MUTED)
    ax.set_ylabel("True label", color=MUTED)
    ax.set_title(
        "Confusion matrix - holdout test set",
        fontsize=12,
        fontweight="bold",
        loc="left",
        color=TEXT,
        pad=12,
    )
    ink_threshold = matrix.max() * 0.55
    for row in range(2):
        for col in range(2):
            value = int(matrix[row, col])
            ax.text(
                col,
                row,
                f"{value:,}",
                ha="center",
                va="center",
                fontsize=15,
                fontweight="bold",
                color=CONFUSION_INK if value >= ink_threshold else TEXT,
            )
    for spine in ax.spines.values():
        spine.set_visible(False)
    return _save(fig, path)


def _save_feature_importance(
    importance: list[dict[str, Any]], path: Path, model_name: str
) -> Path:
    top = importance[:15]
    top = list(reversed(top))
    names = [row["feature"] for row in top]
    shares = [row.get("share", row.get("importance", 0.0)) * 100.0 for row in top]
    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    ax.barh(names, shares, color=PRIMARY, height=0.68)
    ax.set_title(
        f"Top feature importance ({model_name.replace('_', ' ')})",
        fontsize=12,
        fontweight="bold",
        loc="left",
        color=TEXT,
        pad=12,
    )
    ax.set_xlabel("Share of importance (%)", color=MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, axis="x", color=GRID, linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)
    for index, value in enumerate(shares):
        ax.text(value, index, f" {value:.1f}%", va="center", fontsize=8.5, color="#a9b8d4")
    ax.margins(x=0.14)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    return _save(fig, path)


def _save_calibration_curve(y_true: np.ndarray, probs: np.ndarray, path: Path) -> Path:
    prob_true, prob_pred = calibration_curve(
        y_true, probs, n_bins=10, strategy="quantile"
    )
    fig, ax = _base_axes(
        "Calibration curve - holdout test set", "Mean predicted probability", "Observed churn rate"
    )
    ax.plot([0, 1], [0, 1], linestyle="--", color=BASELINE, linewidth=1.2, label="Perfect calibration")
    ax.plot(
        prob_pred,
        prob_true,
        marker="o",
        markersize=5,
        linewidth=2.0,
        color=GOOD,
        label="Model",
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", frameon=False, labelcolor=TEXT)
    return _save(fig, path)


def save_evaluation_plots(
    plots_dir: str | Path,
    y_test: Any,
    test_probabilities: Any,
    threshold: float,
    importance: list[dict[str, Any]],
    model_name: str,
    test_metrics: dict[str, Any],
) -> list[Path]:
    """Create and save all holdout evaluation plots; returns absolute paths."""
    target_dir = Path(plots_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    y = np.asarray(y_test, dtype=int)
    probs = np.asarray(test_probabilities, dtype=float)
    preds = (probs >= threshold).astype(int)
    paths = [
        _save_roc_curve(y, probs, target_dir / "roc_curve.png", test_metrics.get("roc_auc")),
        _save_pr_curve(y, probs, target_dir / "precision_recall_curve.png"),
        _save_confusion_matrix(y, preds, target_dir / "confusion_matrix.png"),
        _save_feature_importance(importance, target_dir / "feature_importance.png", model_name),
        _save_calibration_curve(y, probs, target_dir / "calibration_curve.png"),
    ]
    return paths


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{digits}f}"
    return str(value)


def build_model_card(
    evaluation: dict[str, Any],
    dataset_manifest: dict[str, Any],
    version: str | None = None,
) -> str:
    """Render a Markdown model card from an evaluation report."""
    test = evaluation["metrics"]["test"]
    validation = evaluation["metrics"]["validation"]
    train = evaluation["metrics"]["train"]
    selected = evaluation["selected_model"]
    gates = evaluation["quality_gates"]
    split = evaluation["split"]
    dataset = dataset_manifest or evaluation.get("dataset") or {}
    top_features = evaluation["feature_importance"]["top_features"]
    params = ", ".join(f"`{k}={v}`" for k, v in selected.get("best_params", {}).items())
    gate_rows = "\n".join(
        f"| {g['name']} | {g['op']} {g['threshold']} | {_fmt(g['value'])} | "
        f"{'PASS' if g['passed'] else 'FAIL'} |"
        for g in gates["gates"]
    )
    feature_rows = "\n".join(
        f"| {row['feature']} | {row['share'] * 100:.2f}% |" for row in top_features[:10]
    )
    version_label = f"`{version}`" if version else "pending registry assignment"
    lines = f"""# Model Card - Customer Churn Classifier

- **Registry version:** {version_label}
- **Pipeline run:** `{evaluation.get('run_id')}`
- **Generated:** {evaluation.get('generated_at')}
- **Selected algorithm:** `{selected['model_name']}`
- **Decision threshold:** `{selected['threshold']}` (tuned on the validation split to maximise {evaluation['selection']['threshold_metric']})
- **Best hyperparameters:** {params or 'defaults'}

## Intended use

Predict the probability that an active subscription customer will churn, so that
retention teams can prioritise outreach. This model is a reference/demo artifact
trained on synthetic data; it must be validated on real business data before
any customer-facing or financial decision.

**Out of scope:** credit decisions, pricing, employment, healthcare, or any use
that could deny service. Do not treat individual predictions as causal effects.

## Data

- **Source:** `{dataset.get('source', 'synthetic')}` ({dataset.get('rows', split['train_rows'] + split['validation_rows'] + split['test_rows'])} rows, snapshot SHA-256 `{str(dataset.get('sha256', 'n/a'))[:16]}...`)
- **Split (rows):** train {split['train_rows']:,} / validation {split['validation_rows']:,} / test {split['test_rows']:,}
- **Split (positive rate):** train {_fmt(split['train_positive_rate'])}, validation {_fmt(split['validation_positive_rate'])}, test {_fmt(split['test_positive_rate'])}
- **Features:** 9 numeric (age, tenure, spend, usage, support tickets, late payments, products, satisfaction, last login) and 5 categorical (contract, payment method, internet service, tech support, autopay). `customer_id` is an identifier and is never a model feature.
- **Missing values:** `age`, `monthly_spend` and `satisfaction_score` may be missing; they are imputed inside the fitted pipeline using training-split statistics.

## Holdout test performance

| Metric | Train | Validation | Test |
|---|---:|---:|---:|
| ROC AUC | {_fmt(train['roc_auc'])} | {_fmt(validation['roc_auc'])} | {_fmt(test['roc_auc'])} |
| PR AUC (average precision) | {_fmt(train['pr_auc'])} | {_fmt(validation['pr_auc'])} | {_fmt(test['pr_auc'])} |
| Precision | {_fmt(train['precision'])} | {_fmt(validation['precision'])} | {_fmt(test['precision'])} |
| Recall | {_fmt(train['recall'])} | {_fmt(validation['recall'])} | {_fmt(test['recall'])} |
| F1 | {_fmt(train['f1'])} | {_fmt(validation['f1'])} | {_fmt(test['f1'])} |
| Accuracy | {_fmt(train['accuracy'])} | {_fmt(validation['accuracy'])} | {_fmt(test['accuracy'])} |
| Log loss | {_fmt(train['log_loss'])} | {_fmt(validation['log_loss'])} | {_fmt(test['log_loss'])} |
| Brier score | {_fmt(train['brier_score'])} | {_fmt(validation['brier_score'])} | {_fmt(test['brier_score'])} |
| R² (probability Brier skill) | {_fmt(train.get('r2'))} | {_fmt(validation.get('r2'))} | {_fmt(test.get('r2'))} |

Test confusion matrix at threshold {selected['threshold']}: TN={test['confusion_matrix']['tn']:,},
FP={test['confusion_matrix']['fp']:,}, FN={test['confusion_matrix']['fn']:,}, TP={test['confusion_matrix']['tp']:,}.
Predicted positive rate on test: {_fmt(test['predicted_positive_rate'])}.

The prior-only baseline scores ROC AUC {_fmt(evaluation['baseline_prior']['metrics']['test']['roc_auc'])}
and F1 {_fmt(evaluation['baseline_prior']['metrics']['test']['f1'])} on the same test set.

## Quality gates

**Overall:** {'PASS' if gates['passed'] else 'FAIL'}

| Gate | Requirement | Observed | Result |
|---|---:|---:|---|
{gate_rows}

## Top global feature importances

| Feature | Share of importance |
|---|---:|
{feature_rows}

Importance kind: `{evaluation['feature_importance']['kind']}`. Importances explain the fitted
model's associations, not causal effects.

## Limitations and risks

- The data is **synthetic**. Relationships, base rates and missingness patterns may
  differ materially from real customers.
- Labels are noisy by construction, so some test errors are irreducible.
- Global feature importance hides individual explanations; use the predicted
  probability and human review rather than the binary flag alone.
- Probabilities can become miscalibrated under distribution shift. Retrain and
  recalibrate after material changes to products, pricing or customer mix.
- The model has only been evaluated on the holdout split from one random seed.
  Use rolling-origin or out-of-time validation before real deployment.

## Monitoring and maintenance

- A reference distribution profile is stored with the model (`reference_profile.json`).
- `churn-mlops monitor --input <batch.csv>` computes per-feature PSI, prediction-score
  PSI and labeled performance against the champion baseline.
- Retraining is recommended when enough features drift, prediction PSI is high, or
  labeled ROC AUC drops by more than the configured tolerance.
- Review the registry lineage, validation report and drift report for every promotion.
"""
    return lines.strip() + "\n"
