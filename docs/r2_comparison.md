# Probability-R² comparison — finding the best deployed model

Churn here is classification (0/1), so this project reports R² as a
**probability goodness-of-fit score**: `r2_score(y_true, predicted_probability)`.
It equals the Brier skill score against the average churn rate:

- **0.0** = no better than always predicting the average churn rate
- **0.50** = the model explains half the variance in who churns
- **1.0** = perfect probabilities

Unlike ROC AUC (pure ranking), probability R² also punishes **mis-calibrated
probabilities** — two models with identical AUC can have different R². All
numbers below use the exact pipeline split (8,399 train / 1,801 validation /
1,800 test, seed 42) and probability outputs. Machine-readable results:
[`r2_comparison.json`](r2_comparison.json); the same tables render on the
dashboard's **Test cases** page (Case 06).

## A. Pipeline-tuned candidates (best_params from the real run)

| Model | Train R² | Val R² | **Test R²** | Test ROC AUC |
|---|---:|---:|---:|---:|
| **Logistic regression (deployed)** | 0.5253 | 0.5286 | **0.5136** | 0.9114 |
| Hist gradient boosting | 0.5888 | 0.5071 | 0.4917 | 0.9041 |
| Random forest | 0.6263 | 0.4624 | 0.4526 | 0.8982 |

Tree models memorize training data (train R² ≫ test R²) and lose on the
holdout. Logistic regression — the true data-generating family — wins.

## B. Logistic-regression variants: the calibration gap

| Variant | Val R² | **Test R²** | Test ROC AUC |
|---|---:|---:|---:|
| C=0.1, class_weight=None | 0.5283 | **0.5136** | 0.9113 |
| C=1.0, class_weight=None | 0.5286 | **0.5136** | 0.9114 |
| C=10.0, class_weight=None | 0.5286 | **0.5136** | 0.9114 |
| C=100.0, class_weight=None | 0.5286 | **0.5136** | 0.9114 |
| C=0.1, class_weight=balanced | 0.5178 | 0.5015 | 0.9114 |
| C=1.0, class_weight=balanced | 0.5185 | 0.5015 | 0.9113 |
| C=10.0, class_weight=balanced (old champion) | 0.5186 | 0.5014 | 0.9113 |
| C=100.0, class_weight=balanced | 0.5186 | 0.5014 | 0.9113 |
| Tuned LR + sigmoid calibration | 0.5287 | 0.5136 | 0.9113 |
| Tuned LR + isotonic calibration | 0.5265 | 0.5138 | 0.9112 |
| Tuned LR refit on train+val | — | 0.5137 | 0.9113 |

**Finding:** `balanced` class weighting shifts every probability upward. That
costs nothing in AUC (ranking is unchanged) but degrades probability quality:
**−0.012 test R²**. Calibration fixes it (0.5136–0.5138), and simply dropping
the class weight achieves the same thing for free.

**Deployed decision:** the logistic-regression search space now fixes
`class_weight=None` (`modeling.candidate_spec`). The retrained champion
(LR, C=30) scores **test R² 0.5136, ROC AUC 0.9113, F1 0.8034** — up from
0.5014 at identical ranking quality. Refitting on train+val adds nothing
(0.5137), so the honest train-only fit is kept.

## C. Generator-signal ceiling (exploration only — not deployed)

Strengthening the synthetic signal (the logit multiplier in `data.py`) makes
the *task itself* easier. Plain logistic regression then reaches:

| Signal scale | Churn rate | Val R² | Test R² | Test ROC AUC |
|---|---:|---:|---:|---:|
| 2.202 (current dataset) | 41.3% | 0.5286 | 0.5136 | 0.9114 |
| 2.6 | 43.9% | 0.5763 | 0.5654 | 0.9310 |
| 3.0 | 45.9% | 0.6332 | 0.6301 | 0.9470 |
| 3.5 | 48.1% | 0.6672 | 0.6784 | 0.9581 |

These higher values are documented as the dataset-difficulty ceiling, **not
deployed**: inflating R² by making synthetic labels more deterministic would
misrepresent model quality. The deployed dataset keeps scale 2.202 and its
realistic label noise; the gain above comes purely from better probabilities.
