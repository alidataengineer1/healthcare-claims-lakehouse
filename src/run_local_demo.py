"""End-to-end local demo using the pandas twin of the Spark pipeline.

Runs the full medallion flow on a laptop with no Spark/JVM, in three loads
to demonstrate incremental processing:

  Load 1 (full)        Nov 1-21 synthetic claims -> Bronze/Silver/Gold
  Load 2 (incremental) Nov 22-26 + 150 late rows -> watermark filter,
                       late rows inside 72h tolerance accepted, older rows
                       quarantined, SCD Type 2 member-plan + provider
                       fee-schedule updates applied
  Load 3 (incremental) Nov 27-30 + 100 late rows -> second watermark
                       advance and a second SCD2 evolution

Writes CSV at each layer (partitioned by service_date for Silver/Gold),
a partition manifest, the watermark state file and a DQ report per load.

    python -m src.run_local_demo --members 1500 --providers 120
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from src.generate_data import (evolve_members, evolve_providers,
                               generate_claims, generate_members,
                               generate_providers)
from src.transforms import (apply_scd2, assert_quality, build_ml_features,
                            clean_silver, gold_denial_rate_by_provider_type,
                            gold_member_cost_summary,
                            gold_monthly_cost_by_category,
                            gold_provider_performance, load_incremental,
                            read_watermark, write_partitioned,
                            write_watermark)


def _write_csv(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def run_load(base: Path, bronze_df: pd.DataFrame, members_snapshot: pd.DataFrame,
             providers_snapshot: pd.DataFrame, effective_date: str,
             state_dir: Path, label: str) -> dict:
    """Run one load (full or incremental) and return a summary dict."""
    state_dir.mkdir(parents=True, exist_ok=True)
    watermark = read_watermark(state_dir)
    existing_ids: set[str] = set()
    silver_existing = base / "silver"
    if silver_existing.exists():
        for f in silver_existing.glob("service_date=*/part-0000.csv"):
            existing_ids.update(pd.read_csv(f, usecols=["claim_id"])["claim_id"])

    accepted, quarantined = load_incremental(bronze_df, watermark, existing_ids)
    silver_new = clean_silver(accepted)

    # SCD Type 2: merge the new member + provider snapshots.
    dim_m_path = base / "dim" / "members_scd2.csv"
    dim_p_path = base / "dim" / "providers_scd2.csv"
    dim_m = pd.read_csv(dim_m_path) if dim_m_path.exists() else pd.DataFrame()
    dim_p = pd.read_csv(dim_p_path) if dim_p_path.exists() else pd.DataFrame()
    dim_m = apply_scd2(dim_m, members_snapshot, effective_date,
                       key="member_id", tracked=["plan_type", "region"])
    dim_p = apply_scd2(dim_p, providers_snapshot, effective_date,
                       key="provider_id",
                       tracked=["fee_schedule_version", "region"])

    # Quality gate: nothing downstream runs on suspect Silver data.
    dq = assert_quality(silver_new, dim_m, dim_p)
    (state_dir / f"dq_report_{label}.json").write_text(json.dumps(dq, indent=2))

    manifest = write_partitioned(silver_new, silver_existing)
    state_manifest = state_dir / "partitions.json"
    merged = json.loads(state_manifest.read_text()) if state_manifest.exists() else {}
    for k, v in manifest.items():
        merged[k] = v  # manifest holds total rows per partition, not deltas
    state_manifest.write_text(json.dumps(merged, indent=2, sort_keys=True))

    if len(quarantined):
        _write_csv(quarantined, base / "quarantine" / f"quarantine_{label}.csv")

    _write_csv(dim_m, dim_m_path)
    _write_csv(dim_p, dim_p_path)
    new_watermark = pd.to_datetime(silver_new["service_date"]).max()
    if pd.notna(new_watermark):
        write_watermark(state_dir, new_watermark.to_pydatetime())

    return {
        "label": label,
        "bronze_rows": len(bronze_df),
        "accepted_rows": len(accepted),
        "quarantined_rows": len(quarantined),
        "quarantine_reasons": (quarantined["quarantine_reason"]
                               .value_counts().to_dict() if len(quarantined) else {}),
        "silver_new_rows": len(silver_new),
        "silver_partitions": len(manifest),
        "watermark": str(new_watermark),
        "dim_members_rows": len(dim_m),
        "dim_providers_rows": len(dim_p),
        "dq_checks": len(dq),
        "dq_failed": [c["check"] for c in dq if not c["passed"]],
    }


def build_gold(base: Path) -> dict[str, pd.DataFrame]:
    """Rebuild Gold from the full Silver layer (pure functions of Silver)."""
    silver_parts = [pd.read_csv(f) for f in sorted(
        (base / "silver").glob("service_date=*/part-0000.csv"))]
    silver = pd.concat(silver_parts, ignore_index=True)
    silver["submitted_date"] = pd.to_datetime(silver["submitted_date"])
    silver["service_date"] = pd.to_datetime(silver["service_date"]).dt.date
    dim_m = pd.read_csv(base / "dim" / "members_scd2.csv")
    dim_p = pd.read_csv(base / "dim" / "providers_scd2.csv")

    gold = {
        "monthly_cost_by_category": gold_monthly_cost_by_category(silver),
        "denial_rate_by_provider_type": gold_denial_rate_by_provider_type(silver, dim_p),
        "member_cost_summary": gold_member_cost_summary(silver, n_months=1),
        "provider_performance": gold_provider_performance(silver, dim_p),
        "ml_features": build_ml_features(silver),
    }
    for name, table in gold.items():
        _write_csv(table, base / "gold" / f"{name}.csv")
    return gold


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--members", type=int, default=1500)
    parser.add_argument("--providers", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--start", default="2026-11-01")
    parser.add_argument("--base-path", default="data/lakehouse")
    args = parser.parse_args()

    base = Path(args.base_path)
    state_dir = base / "_state"
    start = datetime.fromisoformat(args.start)

    # ---- Load 1: full ---------------------------------------------------
    members_v1 = generate_members(n_members=args.members, seed=args.seed)
    providers_v1 = generate_providers(n_providers=args.providers, seed=args.seed)
    bronze_v1, lines_v1 = generate_claims(members_v1, providers_v1, start, 21,
                                          seed=args.seed)
    _write_csv(bronze_v1, base / "bronze" / "claims_full.csv")
    _write_csv(lines_v1, base / "bronze" / "claim_lines_full.csv")
    summary1 = run_load(base, bronze_v1, members_v1, providers_v1,
                        start.date().isoformat(), state_dir, "full")
    print(f"[full] Bronze {summary1['bronze_rows']:,} -> accepted "
          f"{summary1['accepted_rows']:,} -> Silver +{summary1['silver_new_rows']:,} "
          f"({summary1['silver_partitions']} partitions), "
          f"quarantined {summary1['quarantined_rows']} {summary1['quarantine_reasons']}")

    # ---- Load 2: incremental + SCD2 + late rows -------------------------
    members_v2 = evolve_members(members_v1, seed=7, change_fraction=0.05)
    providers_v2 = evolve_providers(providers_v1, seed=7, change_fraction=0.08)
    start2 = start + timedelta(days=21)
    bronze_v2, lines_v2 = generate_claims(members_v2, providers_v2, start2, 5,
                                          seed=args.seed + 1, late_rows=150,
                                          id_start=len(bronze_v1))
    _write_csv(bronze_v2, base / "bronze" / "claims_incremental_1.csv")
    summary2 = run_load(base, bronze_v2, members_v2, providers_v2,
                        start2.date().isoformat(), state_dir, "incremental_1")
    print(f"[incremental_1] Bronze {summary2['bronze_rows']:,} -> accepted "
          f"{summary2['accepted_rows']:,} -> Silver +{summary2['silver_new_rows']:,} "
          f"({summary2['silver_partitions']} partitions), "
          f"quarantined {summary2['quarantined_rows']} {summary2['quarantine_reasons']}")

    # ---- Load 3: second incremental + second SCD2 evolution -------------
    members_v3 = evolve_members(members_v2, seed=11, change_fraction=0.04)
    providers_v3 = evolve_providers(providers_v2, seed=11, change_fraction=0.06)
    start3 = start + timedelta(days=26)
    bronze_v3, lines_v3 = generate_claims(members_v3, providers_v3, start3, 4,
                                          seed=args.seed + 2, late_rows=100,
                                          id_start=len(bronze_v1) + len(bronze_v2))
    _write_csv(bronze_v3, base / "bronze" / "claims_incremental_2.csv")
    summary3 = run_load(base, bronze_v3, members_v3, providers_v3,
                        start3.date().isoformat(), state_dir, "incremental_2")
    print(f"[incremental_2] Bronze {summary3['bronze_rows']:,} -> accepted "
          f"{summary3['accepted_rows']:,} -> Silver +{summary3['silver_new_rows']:,} "
          f"({summary3['silver_partitions']} partitions), "
          f"quarantined {summary3['quarantined_rows']} {summary3['quarantine_reasons']}")
    print(f"SCD2 members: {summary3['dim_members_rows']} rows, "
          f"providers: {summary3['dim_providers_rows']} rows")

    # ---- Gold (rebuilt from full Silver) --------------------------------
    gold = build_gold(base)
    total_paid = float(gold["monthly_cost_by_category"]["paid_amount"].sum())
    total_billed = float(gold["monthly_cost_by_category"]["billed_amount"].sum())
    denial_rate = float(gold["monthly_cost_by_category"]["denied_claims"].sum()
                        / gold["monthly_cost_by_category"]["claims"].sum())
    print(f"Gold: {len(gold['monthly_cost_by_category'])} category-months, "
          f"{len(gold['ml_features']):,} ML feature rows, "
          f"billed ${total_billed:,.0f}, paid ${total_paid:,.0f}, "
          f"overall denial rate {denial_rate:.1%}")
    print("\nDenial rate by provider type:")
    print(gold["denial_rate_by_provider_type"]
          [["provider_type", "claims", "denial_rate"]]
          .to_string(index=False))
    print("\nTop categories by paid amount:")
    print(gold["monthly_cost_by_category"]
          .groupby("service_category")["paid_amount"].sum()
          .sort_values(ascending=False).round(0).to_string())


if __name__ == "__main__":
    main()
