"""Train the claim-denial prediction model on Gold ML features.

A plain logistic regression implemented with numpy (gradient descent) —
no sklearn needed, so it runs anywhere the pandas twin runs. The split is
by time, not at random: train on claims serviced before the cut-off date,
test on later claims, the way a production model is actually validated.

Features are the leakage-safe history features from
src.transforms.build_ml_features (member/provider history computed only
from earlier claims), so the test AUC is honest.

    python -m src.train_model --cutoff 2026-11-24

Writes docs/model_metrics.json and docs/model_card.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
LAKE = BASE / "data" / "lakehouse"
DOCS = BASE / "docs"

FEATURES = ["billed_amount", "allowed_amount", "days_to_submit", "units",
            "member_prior_claims", "member_prior_denials",
            "provider_prior_denial_rate", "is_dental", "is_pharmacy",
            "is_inpatient", "is_high_billed"]


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def fit_logistic(X: np.ndarray, y: np.ndarray, lr: float = 0.5,
                 epochs: int = 800, l2: float = 0.01,
                 seed: int = 42) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 0.01, size=X.shape[1])
    b = 0.0
    n = len(y)
    for _ in range(epochs):
        p = _sigmoid(X @ w + b)
        grad_w = X.T @ (p - y) / n + l2 * w
        grad_b = float(np.mean(p - y))
        w -= lr * grad_w
        b -= lr * grad_b
    return w, b


def predict_proba(X: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    return _sigmoid(X @ w + b)


def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Mann-Whitney U formulation of ROC-AUC (no sklearn)."""
    order = np.argsort(scores)
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    # Average ranks for ties.
    _, inverse, counts = np.unique(scores, return_inverse=True,
                                   return_counts=True)
    tie_avg = np.cumsum(counts) - (counts - 1) / 2
    ranks = tie_avg[inverse]
    n_pos = int(y_true.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[y_true == 1].sum() - n_pos * (n_pos + 1) / 2)
                 / (n_pos * n_neg))


def confusion(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def f1_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    cm = confusion(y_true, y_pred)
    denom = 2 * cm["tp"] + cm["fp"] + cm["fn"]
    return 2 * cm["tp"] / denom if denom else 0.0


def best_threshold(y_true: np.ndarray, proba: np.ndarray) -> tuple[float, float]:
    """Pick the decision threshold that maximizes F1 on this set.

    Denials are a minority class (~17%), so 0.5 predicts almost nothing;
    the threshold is tuned on TRAIN only, then applied to test.
    """
    best_t, best_f1 = 0.5, -1.0
    for t in np.arange(0.05, 0.95, 0.05):
        f1 = f1_score(y_true, (proba >= t).astype(int))
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return best_t, best_f1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cutoff", default="2026-11-24")
    parser.add_argument("--epochs", type=int, default=800)
    args = parser.parse_args()

    feats = pd.read_csv(LAKE / "gold" / "ml_features.csv",
                        parse_dates=["service_date"])
    feats = feats.sort_values("service_date").reset_index(drop=True)
    train = feats[feats["service_date"] < args.cutoff]
    test = feats[feats["service_date"] >= args.cutoff]
    X_train_raw = train[FEATURES].to_numpy(dtype=float)
    X_test_raw = test[FEATURES].to_numpy(dtype=float)
    y_train = train["label_denied"].to_numpy(dtype=float)
    y_test = test["label_denied"].to_numpy(dtype=float)

    mean = X_train_raw.mean(axis=0)
    std = X_train_raw.std(axis=0)
    std[std == 0] = 1.0
    X_train = (X_train_raw - mean) / std
    X_test = (X_test_raw - mean) / std

    w, b = fit_logistic(X_train, y_train, epochs=args.epochs)
    train_proba = predict_proba(X_train, w, b)
    threshold, train_f1 = best_threshold(y_train, train_proba)
    proba = predict_proba(X_test, w, b)
    pred = (proba >= threshold).astype(int)
    cm = confusion(y_test, pred)
    auc = roc_auc(y_test, proba)
    accuracy = (cm["tp"] + cm["tn"]) / len(y_test)
    precision = cm["tp"] / (cm["tp"] + cm["fp"]) if cm["tp"] + cm["fp"] else 0.0
    recall = cm["tp"] / (cm["tp"] + cm["fn"]) if cm["tp"] + cm["fn"] else 0.0

    coefficients = {name: round(float(coef), 4)
                    for name, coef in zip(FEATURES, w)}
    metrics = {
        "cutoff": args.cutoff,
        "train_rows": len(train), "test_rows": len(test),
        "train_denial_rate": round(float(y_train.mean()), 4),
        "test_denial_rate": round(float(y_test.mean()), 4),
        "decision_threshold": threshold,
        "train_f1_at_threshold": round(train_f1, 4),
        "roc_auc": round(auc, 4),
        "accuracy": round(float(accuracy), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "confusion_matrix": cm,
        "intercept": round(float(b), 4),
        "coefficients_standardized": coefficients,
    }
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "model_metrics.json").write_text(json.dumps(metrics, indent=2))

    top = sorted(coefficients.items(), key=lambda kv: abs(kv[1]), reverse=True)
    card = f"""# Model card — claim-denial prediction

**Model:** logistic regression (numpy, gradient descent), trained on Gold ML
features from the healthcare-claims lakehouse. **Task:** predict whether a
claim will be denied, at submission time, so the payer can route risky
claims to a human reviewer first.

## Results (time-based split at {args.cutoff})

| Metric | Value |
|---|---|
| Train rows / test rows | {len(train):,} / {len(test):,} |
| Test denial rate | {y_test.mean():.1%} |
| Decision threshold | {threshold:.2f} (tuned on train by F1 — denials are a minority class, so 0.5 predicts almost nothing) |
| ROC-AUC | {auc:.3f} |
| Accuracy | {accuracy:.3f} |
| Precision (denied) | {precision:.3f} |
| Recall (denied) | {recall:.3f} |

Confusion matrix (test): TP {cm["tp"]}, FP {cm["fp"]}, FN {cm["fn"]},
TN {cm["tn"]}.

## What drives denials (standardized coefficients)

| Feature | Coefficient |
|---|---|
{chr(10).join(f"| {name} | {coef:+.4f} |" for name, coef in top)}

## Honest limits

- Trained on **fully synthetic claims** for a fictional payer; the denial
  signal was generated from a known logistic model, so a good AUC here
  proves the pipeline works — it does not prove the model would transfer
  to real claims.
- Features are leakage-safe: member and provider history are computed only
  from claims serviced before each claim.
- The model is a **triage aid**, not an adjudicator: every flagged claim
  still goes to a human reviewer, and denial decisions stay with people.
- No protected attributes (age band, sex, region) are used as features.
"""
    (DOCS / "model_card.md").write_text(card)
    print(f"Train {len(train):,} / test {len(test):,} — "
          f"AUC {auc:.3f}, accuracy {accuracy:.3f}, "
          f"precision {precision:.3f}, recall {recall:.3f}")
    print("Top coefficients:", {k: round(v, 3) for k, v in top[:4]})
    print(f"Wrote {DOCS / 'model_metrics.json'} and {DOCS / 'model_card.md'}")


if __name__ == "__main__":
    main()
