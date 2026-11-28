# Model card — claim-denial prediction

**Model:** logistic regression (numpy, gradient descent), trained on Gold ML
features from the healthcare-claims lakehouse. **Task:** predict whether a
claim will be denied, at submission time, so the payer can route risky
claims to a human reviewer first.

## Results (time-based split at 2026-11-24)

| Metric | Value |
|---|---|
| Train rows / test rows | 8,834 / 2,692 |
| Test denial rate | 16.3% |
| Decision threshold | 0.15 (tuned on train by F1 — denials are a minority class, so 0.5 predicts almost nothing) |
| ROC-AUC | 0.671 |
| Accuracy | 0.562 |
| Precision (denied) | 0.230 |
| Recall (denied) | 0.721 |

Confusion matrix (test): TP 316, FP 1057, FN 122,
TN 1197.

## What drives denials (standardized coefficients)

| Feature | Coefficient |
|---|---|
| provider_prior_denial_rate | +0.2733 |
| days_to_submit | +0.2247 |
| member_prior_denials | +0.1750 |
| is_high_billed | +0.1425 |
| is_dental | +0.1070 |
| is_pharmacy | +0.1060 |
| member_prior_claims | -0.0970 |
| is_inpatient | -0.0963 |
| allowed_amount | -0.0514 |
| billed_amount | +0.0209 |
| units | +0.0190 |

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
