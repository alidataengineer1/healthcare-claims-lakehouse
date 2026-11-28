"""Medallion transforms for the healthcare-claims lakehouse (pandas twin).

Mirrors src/pipeline_spark.py, which is the PySpark + Delta Lake version
for a cluster. All functions are pure over DataFrames so they are easy to
test: Bronze -> Silver (cleaned, deduplicated, partitioned) -> Gold.

Late-arrival rule: the watermark is the newest service_date already
processed. A row whose service_date is older than the watermark but within
LATE_TOLERANCE_HOURS is accepted (late-arriving); older rows are
quarantined, never silently dropped. Rows already seen (claim_id) are
quarantined as duplicates. Invalid rows (negative amounts, service after
submission, null keys, bad status) are quarantined with a reason.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

LATE_TOLERANCE_HOURS = 72
VALID_STATUSES = {"PAID", "DENIED", "PENDING"}
VALID_CATEGORIES = {"Physician Services", "Hospital Inpatient",
                    "Hospital Outpatient", "Pharmacy", "Lab & Diagnostics",
                    "Imaging", "Dental", "Rehab & Physio"}


# --------------------------------------------------------------------------
# State: watermark + partition manifest
# --------------------------------------------------------------------------

def read_watermark(state_dir: Path) -> pd.Timestamp | None:
    f = state_dir / "watermark.json"
    if not f.exists():
        return None
    value = json.loads(f.read_text()).get("watermark")
    return pd.to_datetime(value) if value else None


def write_watermark(state_dir: Path, watermark: datetime) -> None:
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "watermark.json").write_text(
        json.dumps({"watermark": pd.Timestamp(watermark).isoformat()},
                   indent=2))


def write_partitioned(df: pd.DataFrame, base: Path,
                      partition_col: str = "service_date") -> dict[str, int]:
    """Write one CSV per partition value; return {partition: total rows}."""
    manifest: dict[str, int] = {}
    for value, part in df.groupby(df[partition_col].astype(str)):
        folder = base / f"{partition_col}={value}"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "part-0000.csv"
        if path.exists():
            existing = pd.read_csv(path)
            part = pd.concat([existing, part], ignore_index=True)
        # Normalize the date columns to plain YYYY-MM-DD strings so a
        # re-read never sees a mix of "2026-11-01" and "2026-11-01 00:00:00".
        part[partition_col] = pd.to_datetime(part[partition_col]).dt.strftime("%Y-%m-%d")
        if "submitted_date" in part.columns:
            part["submitted_date"] = pd.to_datetime(
                part["submitted_date"]).dt.strftime("%Y-%m-%d")
        part.to_csv(path, index=False)
        manifest[str(value)] = len(part)
    return manifest


# --------------------------------------------------------------------------
# Bronze -> Silver
# --------------------------------------------------------------------------

def load_incremental(bronze: pd.DataFrame, watermark: pd.Timestamp | None,
                     existing_ids: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a Bronze batch into accepted rows and quarantined rows.

    Quarantine reasons: duplicate, too_late, invalid_amount,
    invalid_dates, null_key, invalid_status, invalid_category.
    """
    df = bronze.copy()
    df["submitted_date"] = pd.to_datetime(df["submitted_date"])
    df["service_date"] = pd.to_datetime(df["service_date"])
    reasons = np.full(len(df), None, dtype=object)
    positions = np.arange(len(df))

    def flag(mask: pd.Series, reason: str) -> None:
        idx = positions[mask.to_numpy()]
        for i in idx:
            if reasons[i] is None:
                reasons[i] = reason

    seen: set[str] = set()
    for pos, cid in enumerate(df["claim_id"]):
        if cid in existing_ids or cid in seen:
            if reasons[pos] is None:
                reasons[pos] = "duplicate"
        seen.add(cid)
    if watermark is not None:
        too_late = df["service_date"] < (
            watermark - pd.Timedelta(hours=LATE_TOLERANCE_HOURS))
        flag(too_late, "too_late")
    flag(df["billed_amount"] < 0, "invalid_amount")
    flag(df["service_date"] > df["submitted_date"], "invalid_dates")
    flag(df["member_id"].isna() | df["provider_id"].isna(), "null_key")
    flag(~df["status"].isin(VALID_STATUSES), "invalid_status")
    flag(~df["service_category"].isin(VALID_CATEGORIES), "invalid_category")

    df["quarantine_reason"] = reasons
    quarantined = df[df["quarantine_reason"].notna()].copy()
    accepted = df[df["quarantine_reason"].isna()].copy()
    accepted = accepted.drop(columns=["quarantine_reason"])
    return accepted, quarantined


def clean_silver(accepted: pd.DataFrame) -> pd.DataFrame:
    """Final Silver shaping: types, derived fields, dedupe, sort."""
    df = accepted.copy()
    # Day precision only (days_to_submit is whole days): store both dates as
    # plain YYYY-MM-DD strings so CSV round-trips never mix formats.
    df["service_date"] = pd.to_datetime(df["service_date"]).dt.strftime("%Y-%m-%d")
    df["submitted_date"] = pd.to_datetime(df["submitted_date"]).dt.strftime("%Y-%m-%d")
    df["service_month"] = pd.to_datetime(df["service_date"]).dt.strftime("%Y-%m")
    df["denied_flag"] = (df["status"] == "DENIED").astype(int)
    df["member_cost_share"] = (df["allowed_amount"] - df["paid_amount"]).round(2)
    df = df.drop_duplicates(subset=["claim_id"], keep="first")
    df = df.sort_values(["service_date", "claim_id"]).reset_index(drop=True)
    return df


# --------------------------------------------------------------------------
# SCD Type 2 dimensions
# --------------------------------------------------------------------------

def apply_scd2(existing_dim: pd.DataFrame, snapshot: pd.DataFrame,
               effective_date: str, key: str, tracked: list[str]) -> pd.DataFrame:
    """Merge a new snapshot into an SCD Type 2 dimension.

    A changed value in any tracked column closes the current row
    (valid_to = day before effective_date, is_current = 0) and opens a new
    current row. New keys are inserted; unchanged keys are untouched.
    """
    snapshot = snapshot.copy()
    snapshot["valid_from"] = effective_date
    snapshot["valid_to"] = None
    snapshot["is_current"] = 1
    if existing_dim.empty:
        return snapshot.reset_index(drop=True)
    dim = existing_dim.copy()
    current = dim[dim["is_current"] == 1].copy()
    merged = snapshot.merge(current, on=key, how="left", suffixes=("_new", "_old"))
    changed_keys: list[str] = []
    for _, row in merged.iterrows():
        if pd.isna(row.get(f"{tracked[0]}_old")):
            continue  # brand-new key, no history to close
        if any(str(row[f"{c}_new"]) != str(row[f"{c}_old"]) for c in tracked):
            changed_keys.append(row[key])
    if changed_keys:
        close_mask = dim["is_current"].eq(1) & dim[key].isin(changed_keys)
        dim.loc[close_mask, "valid_to"] = (
            pd.to_datetime(effective_date) - pd.Timedelta(days=1)).date().isoformat()
        dim.loc[close_mask, "is_current"] = 0
    new_rows = snapshot[~snapshot[key].isin(current[key])]
    changed_snap = snapshot[snapshot[key].isin(changed_keys)]
    additions = pd.concat([new_rows, changed_snap], ignore_index=True)
    return pd.concat([dim, additions], ignore_index=True)


# --------------------------------------------------------------------------
# Data-quality gate
# --------------------------------------------------------------------------

def dq_report(silver: pd.DataFrame, dim_members: pd.DataFrame,
              dim_providers: pd.DataFrame) -> list[dict]:
    """Run the DQ checks; each entry is a check with pass/fail and counts.

    Critical checks must have zero violations. The gate in run_local_demo
    fails the load when any critical check fails.
    """
    checks: list[dict] = []

    def check(name: str, violations: int, critical: bool = True,
              passed: bool | None = None) -> None:
        checks.append({
            "check": name, "critical": critical,
            "violations": int(violations), "total": len(silver),
            "passed": violations == 0 if passed is None else passed,
        })

    check("no_null_claim_id", int(silver["claim_id"].isna().sum()))
    check("no_null_member_id", int(silver["member_id"].isna().sum()))
    check("no_null_provider_id", int(silver["provider_id"].isna().sum()))
    check("claim_id_unique", int(len(silver) - silver["claim_id"].nunique()))
    check("billed_amount_non_negative", int((silver["billed_amount"] < 0).sum()))
    check("allowed_le_billed",
          int((silver["allowed_amount"] > silver["billed_amount"]).sum()))
    check("paid_le_allowed",
          int((silver["paid_amount"] > silver["allowed_amount"]).sum()))
    check("service_before_submission",
          int((pd.to_datetime(silver["service_date"])
               > silver["submitted_date"]).sum()))
    check("status_valid", int((~silver["status"].isin(VALID_STATUSES)).sum()))
    check("denial_reason_present_when_denied",
          int(((silver["status"] == "DENIED")
               & silver["denial_reason"].isna()).sum()))
    check("member_in_dimension",
          int((~silver["member_id"].isin(
              dim_members[dim_members["is_current"] == 1]["member_id"])).sum()))
    check("provider_in_dimension",
          int((~silver["provider_id"].isin(
              dim_providers[dim_providers["is_current"] == 1]["provider_id"])).sum()))
    # Warn-level checks: reported, do not fail the gate. The pending-rate
    # check passes while pending claims stay below 20% of the batch.
    pending_rate = int(100 * (silver["status"] == "PENDING").mean()) if len(silver) else 0
    check("pending_rate_below_20pct", pending_rate, critical=False,
          passed=pending_rate < 20)
    return checks


def assert_quality(silver: pd.DataFrame, dim_members: pd.DataFrame,
                   dim_providers: pd.DataFrame) -> list[dict]:
    """Run the DQ gate; raise if any critical check fails."""
    report = dq_report(silver, dim_members, dim_providers)
    failed = [c["check"] for c in report if c["critical"] and not c["passed"]]
    if failed:
        raise ValueError(f"Data-quality gate failed: {failed}")
    return report


# --------------------------------------------------------------------------
# Gold
# --------------------------------------------------------------------------

def gold_monthly_cost_by_category(silver: pd.DataFrame) -> pd.DataFrame:
    g = (silver.groupby(["service_month", "service_category"])
         .agg(claims=("claim_id", "count"),
              billed_amount=("billed_amount", "sum"),
              allowed_amount=("allowed_amount", "sum"),
              paid_amount=("paid_amount", "sum"),
              denied_claims=("denied_flag", "sum"))
         .reset_index())
    g["denial_rate"] = (g["denied_claims"] / g["claims"]).round(4)
    g["avg_billed"] = (g["billed_amount"] / g["claims"]).round(2)
    return g.sort_values(["service_month", "service_category"])


def gold_denial_rate_by_provider_type(silver: pd.DataFrame,
                                      dim_providers: pd.DataFrame) -> pd.DataFrame:
    current = dim_providers[dim_providers["is_current"] == 1][
        ["provider_id", "provider_type"]]
    joined = silver.merge(current, on="provider_id", how="left")
    g = (joined.groupby("provider_type")
         .agg(claims=("claim_id", "count"),
              denied_claims=("denied_flag", "sum"),
              paid_amount=("paid_amount", "sum"),
              avg_days_to_submit=("days_to_submit", "mean"))
         .reset_index())
    g["denial_rate"] = (g["denied_claims"] / g["claims"]).round(4)
    g["avg_days_to_submit"] = g["avg_days_to_submit"].round(2)
    return g.sort_values("denial_rate", ascending=False)


def gold_member_cost_summary(silver: pd.DataFrame,
                             n_months: int = 1) -> pd.DataFrame:
    g = (silver.groupby("member_id")
         .agg(claims=("claim_id", "count"),
              denied_claims=("denied_flag", "sum"),
              billed_amount=("billed_amount", "sum"),
              paid_amount=("paid_amount", "sum"),
              member_cost_share=("member_cost_share", "sum"))
         .reset_index())
    g["pmpm_paid"] = (g["paid_amount"] / n_months).round(2)
    g["denial_rate"] = (g["denied_claims"] / g["claims"]).round(4)
    return g.sort_values("paid_amount", ascending=False)


def gold_provider_performance(silver: pd.DataFrame,
                              dim_providers: pd.DataFrame) -> pd.DataFrame:
    current = dim_providers[dim_providers["is_current"] == 1][
        ["provider_id", "provider_type", "region"]]
    joined = silver.merge(current, on="provider_id", how="left")
    g = (joined.groupby(["provider_id", "provider_type", "region"])
         .agg(claims=("claim_id", "count"),
              denied_claims=("denied_flag", "sum"),
              billed_amount=("billed_amount", "sum"),
              paid_amount=("paid_amount", "sum"),
              avg_days_to_submit=("days_to_submit", "mean"))
         .reset_index())
    g["denial_rate"] = (g["denied_claims"] / g["claims"]).round(4)
    g["avg_days_to_submit"] = g["avg_days_to_submit"].round(2)
    return g.sort_values(["denial_rate", "claims"], ascending=[False, False])


# --------------------------------------------------------------------------
# ML features (leakage-safe history) + feature table
# --------------------------------------------------------------------------

def add_history_features(silver: pd.DataFrame) -> pd.DataFrame:
    """Per-claim history features computed ONLY from earlier claims.

    member_prior_denials: denied claims for this member before this one.
    provider_prior_denial_rate: provider's denial rate before this claim.
    Both use service_date ordering, so no future information leaks in.
    """
    df = silver.sort_values(["service_date", "claim_id"]).copy()
    df["member_prior_denials"] = (
        df.groupby("member_id")["denied_flag"].cumsum()
        - df["denied_flag"])
    df["member_prior_claims"] = df.groupby("member_id").cumcount()
    prov = df.groupby("provider_id")["denied_flag"]
    df["provider_prior_denials"] = prov.cumsum() - df["denied_flag"]
    df["provider_prior_claims"] = df.groupby("provider_id").cumcount()
    df["provider_prior_denial_rate"] = (
        df["provider_prior_denials"]
        / df["provider_prior_claims"].replace(0, pd.NA)).fillna(0.0).round(4)
    return df


def build_ml_features(silver: pd.DataFrame) -> pd.DataFrame:
    df = add_history_features(silver)
    feats = pd.DataFrame({
        "claim_id": df["claim_id"],
        "service_date": df["service_date"],
        "billed_amount": df["billed_amount"],
        "allowed_amount": df["allowed_amount"],
        "days_to_submit": df["days_to_submit"],
        "units": df["units"],
        "member_prior_claims": df["member_prior_claims"],
        "member_prior_denials": df["member_prior_denials"],
        "provider_prior_denial_rate": df["provider_prior_denial_rate"],
        "is_dental": (df["service_category"] == "Dental").astype(int),
        "is_pharmacy": (df["service_category"] == "Pharmacy").astype(int),
        "is_inpatient": (df["service_category"] == "Hospital Inpatient").astype(int),
        "is_high_billed": (df["billed_amount"] > 1500).astype(int),
        "label_denied": df["denied_flag"],
    })
    return feats.sort_values(["service_date", "claim_id"]).reset_index(drop=True)
