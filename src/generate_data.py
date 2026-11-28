"""Synthetic data generator for the healthcare-claims lakehouse.

ALL data is synthetic — invented members, providers and claims for a
fictional payer, "MapleCare Health Plan". No real or scraped personal data.

    python -m src.generate_data --members 1500 --providers 120 --days 21

Denial behaviour is generated from a known logistic model (days to submit,
billed amount, service category, member and provider history), so the
denial-prediction model in src/train_model.py has a real signal to learn.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

REGIONS = ["Toronto", "Ottawa", "Hamilton", "London", "Windsor", "Kitchener"]
PLAN_TYPES = ["Standard", "Plus", "Premium"]
PROVIDER_TYPES = ["Hospital", "Clinic", "Physician", "Pharmacy", "Laboratory",
                  "Imaging", "Rehab & Physio", "Dental"]
CATEGORIES = ["Physician Services", "Hospital Inpatient", "Hospital Outpatient",
              "Pharmacy", "Lab & Diagnostics", "Imaging", "Dental", "Rehab & Physio"]
CATEGORY_BY_PROVIDER = {
    "Hospital": ["Hospital Inpatient", "Hospital Outpatient"],
    "Clinic": ["Physician Services", "Lab & Diagnostics"],
    "Physician": ["Physician Services"],
    "Pharmacy": ["Pharmacy"],
    "Laboratory": ["Lab & Diagnostics"],
    "Imaging": ["Imaging"],
    "Rehab & Physio": ["Rehab & Physio"],
    "Dental": ["Dental"],
}
DENIAL_REASONS = ["Missing documentation", "Not a covered service",
                  "Duplicate claim", "Prior authorization required",
                  "Coding error", "Exceeds benefit limit"]
# Typical billed amounts per category (mean, sd) in CAD.
AMOUNT_PROFILE = {
    "Physician Services": (180, 90),
    "Hospital Inpatient": (4200, 2100),
    "Hospital Outpatient": (950, 480),
    "Pharmacy": (140, 110),
    "Lab & Diagnostics": (220, 130),
    "Imaging": (640, 320),
    "Dental": (380, 260),
    "Rehab & Physio": (160, 80),
}
# Extra denial log-odds per category (Dental and Pharmacy are denied most).
CATEGORY_LOGIT = {
    "Physician Services": -0.2, "Hospital Inpatient": -0.6,
    "Hospital Outpatient": -0.3, "Pharmacy": 0.5, "Lab & Diagnostics": 0.0,
    "Imaging": 0.1, "Dental": 0.9, "Rehab & Physio": -0.1,
}


def generate_members(n_members: int = 1500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "member_id": [f"MBR-{i + 1:05d}" for i in range(n_members)],
        "age_band": rng.choice(["18-34", "35-49", "50-64", "65+"], size=n_members,
                               p=[0.28, 0.30, 0.25, 0.17]),
        "sex": rng.choice(["F", "M", "X"], size=n_members, p=[0.51, 0.47, 0.02]),
        "region": rng.choice(REGIONS, size=n_members),
        "plan_type": rng.choice(PLAN_TYPES, size=n_members, p=[0.45, 0.35, 0.20]),
        "enrolment_date": pd.to_datetime("2026-01-01")
        + pd.to_timedelta(rng.integers(0, 300, size=n_members), unit="D"),
        # Latent per-member denial propensity (drives the denial model).
        "denial_propensity": rng.normal(0.0, 0.7, size=n_members).round(3),
    })


def generate_providers(n_providers: int = 120, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 100)
    types = rng.choice(PROVIDER_TYPES, size=n_providers,
                       p=[0.12, 0.18, 0.25, 0.12, 0.08, 0.08, 0.09, 0.08])
    return pd.DataFrame({
        "provider_id": [f"PRV-{i + 1:04d}" for i in range(n_providers)],
        "provider_type": types,
        "specialty": [f"{t} care" for t in types],
        "region": rng.choice(REGIONS, size=n_providers),
        "fee_schedule_version": rng.choice(["2026-A", "2026-B"], size=n_providers,
                                           p=[0.7, 0.3]),
        # Latent per-provider denial rate (drives the denial model).
        "denial_rate_base": rng.normal(0.0, 0.6, size=n_providers).round(3),
    })


def evolve_members(members: pd.DataFrame, seed: int = 7,
                   change_fraction: float = 0.05) -> pd.DataFrame:
    """New member snapshot: some members change plan (SCD Type 2 trigger)."""
    rng = np.random.default_rng(seed)
    out = members.copy()
    mask = rng.random(len(out)) < change_fraction
    new_plans = rng.choice(PLAN_TYPES, size=int(mask.sum()))
    out.loc[mask, "plan_type"] = new_plans
    return out


def evolve_providers(providers: pd.DataFrame, seed: int = 7,
                     change_fraction: float = 0.08) -> pd.DataFrame:
    """New provider snapshot: fee-schedule upgrades (SCD Type 2 trigger)."""
    rng = np.random.default_rng(seed + 5)
    out = providers.copy()
    mask = rng.random(len(out)) < change_fraction
    out.loc[mask, "fee_schedule_version"] = "2026-C"
    return out


def _denial_logit(row: pd.Series) -> float:
    logit = -2.4
    logit += 0.045 * row["days_to_submit"]            # late submission
    logit += 0.55 if row["billed_amount"] > 1500 else 0.0
    logit += CATEGORY_LOGIT[row["service_category"]]
    logit += row["denial_propensity"]
    logit += row["denial_rate_base"]
    return logit


def generate_claims(members: pd.DataFrame, providers: pd.DataFrame,
                    start: datetime, days: int, seed: int = 42,
                    claims_per_day: int = 380, id_start: int = 0,
                    late_rows: int = 0, dirty: bool = True
                    ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate claims + claim lines for a date window.

    late_rows: extra claims whose submitted_date is up to 10 days before the
    window start — they exercise the watermark / late-arrival logic.
    dirty: inject ~1% duplicates and a handful of invalid rows so the
    cleaning and quarantine paths have something to do.
    """
    rng = np.random.default_rng(seed)
    member_idx = rng.integers(0, len(members), size=days * claims_per_day)
    prov_idx = rng.integers(0, len(providers), size=days * claims_per_day)
    service_dates = np.repeat(
        [start + timedelta(days=d) for d in range(days)], claims_per_day)
    claims = pd.DataFrame({
        "member_id": members["member_id"].values[member_idx],
        "provider_id": providers["provider_id"].values[prov_idx],
        "service_date": service_dates,
    })
    claims["service_category"] = [
        rng.choice(CATEGORY_BY_PROVIDER[t]) for t in
        providers["provider_type"].values[prov_idx]]
    claims["days_to_submit"] = rng.integers(0, 21, size=len(claims))
    claims["submitted_date"] = (claims["service_date"]
                                + pd.to_timedelta(claims["days_to_submit"], unit="D"))
    claims["units"] = rng.integers(1, 5, size=len(claims))
    claims["billed_amount"] = [
        max(10.0, round(float(rng.normal(*AMOUNT_PROFILE[c])), 2))
        for c in claims["service_category"]]
    claims["allowed_amount"] = (claims["billed_amount"]
                                * rng.uniform(0.55, 0.95, size=len(claims))).round(2)
    claims = claims.merge(
        members[["member_id", "denial_propensity"]], on="member_id", how="left")
    claims = claims.merge(
        providers[["provider_id", "denial_rate_base"]], on="provider_id", how="left")
    logit = claims.apply(_denial_logit, axis=1)
    p_deny = 1 / (1 + np.exp(-logit))
    claims["denied"] = rng.random(len(claims)) < p_deny
    pending = (~claims["denied"]) & (rng.random(len(claims)) < 0.06)
    claims["status"] = np.where(claims["denied"], "DENIED",
                                np.where(pending, "PENDING", "PAID"))
    claims["denial_reason"] = np.where(
        claims["denied"],
        rng.choice(DENIAL_REASONS, size=len(claims),
                   p=[0.28, 0.20, 0.08, 0.18, 0.14, 0.12]),
        None)
    claims["paid_amount"] = np.where(
        claims["status"] == "PAID",
        (claims["allowed_amount"] * rng.uniform(0.85, 1.0, size=len(claims))).round(2),
        0.0)
    claims["claim_id"] = [f"CLM-{id_start + i + 1:06d}" for i in range(len(claims))]
    claims = claims.drop(columns=["denial_propensity", "denial_rate_base", "denied"])
    cols = ["claim_id", "member_id", "provider_id", "service_date",
            "submitted_date", "days_to_submit", "service_category", "units",
            "billed_amount", "allowed_amount", "paid_amount", "status",
            "denial_reason"]
    claims = claims[cols]

    # Claim lines (1-4 per claim).
    line_rows = []
    for _, c in claims.iterrows():
        n_lines = int(rng.integers(1, 5))
        shares = rng.dirichlet(np.ones(n_lines))
        for j, share in enumerate(shares):
            line_rows.append({
                "claim_id": c["claim_id"],
                "line_no": j + 1,
                "procedure_code": f"{c['service_category'][:3].upper()}-{rng.integers(100, 999)}",
                "line_units": int(c["units"]),
                "line_charge": round(float(c["billed_amount"] * share), 2),
            })
    lines = pd.DataFrame(line_rows)

    # Late-arriving claims: serviced days before the window, arriving now.
    # Both dates shift together so days_to_submit is preserved.
    if late_rows:
        late = claims.sample(n=min(late_rows, len(claims)),
                             random_state=seed + 999).copy()
        shift = pd.to_timedelta(rng.integers(2, 11, size=len(late)), unit="D")
        late["service_date"] = late["service_date"] - shift
        late["submitted_date"] = late["submitted_date"] - shift
        late["claim_id"] = [f"CLM-L{id_start + i + 1:06d}" for i in range(len(late))]
        claims = pd.concat([claims, late], ignore_index=True)
        # One summary line per late claim (the original lines stay with the
        # original claim id; the late copy is a re-ingested header).
        late_lines = pd.DataFrame([{
            "claim_id": cid, "line_no": 1,
            "procedure_code": "LAT-100",
            "line_units": 1,
            "line_charge": round(float(b), 2),
        } for cid, b in zip(late["claim_id"], late["billed_amount"])])
        lines = pd.concat([lines, late_lines], ignore_index=True)

    if dirty:
        # Duplicated claim_ids (re-ingested rows) + invalid rows.
        dupes = claims.head(60).copy()
        claims = pd.concat([claims, dupes], ignore_index=True)
        bad = claims.head(8).copy()
        bad["billed_amount"] = -25.0
        bad["claim_id"] = [f"CLM-BAD{i:03d}" for i in range(len(bad))]
        claims = pd.concat([claims, bad], ignore_index=True)
        bad2 = claims.head(5).copy()
        bad2["service_date"] = bad2["submitted_date"] + pd.to_timedelta(3, unit="D")
        bad2["claim_id"] = [f"CLM-BAD2-{i:03d}" for i in range(len(bad2))]
        claims = pd.concat([claims, bad2], ignore_index=True)

    return claims.reset_index(drop=True), lines.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--members", type=int, default=1500)
    parser.add_argument("--providers", type=int, default=120)
    parser.add_argument("--days", type=int, default=21)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--start", default="2026-11-01")
    parser.add_argument("--out", default="data/raw")
    args = parser.parse_args()

    from pathlib import Path
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    members = generate_members(args.members, args.seed)
    providers = generate_providers(args.providers, args.seed)
    claims, lines = generate_claims(members, providers,
                                    datetime.fromisoformat(args.start),
                                    args.days, seed=args.seed)
    members.to_csv(out / "members.csv", index=False)
    providers.to_csv(out / "providers.csv", index=False)
    claims.to_csv(out / "claims.csv", index=False)
    lines.to_csv(out / "claim_lines.csv", index=False)
    print(f"members {len(members)}, providers {len(providers)}, "
          f"claims {len(claims)} ({claims['status'].value_counts().to_dict()}), "
          f"lines {len(lines)}")


if __name__ == "__main__":
    main()
