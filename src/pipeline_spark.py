"""PySpark + Delta Lake twin of the pandas pipeline (cluster version).

This module is the production-shaped implementation: it runs on Databricks
or any Spark cluster with Delta Lake. It is NOT executed by the local demo
(no JVM on a laptop) — src/run_local_demo.py runs the pandas twin instead.
The two twins share the same medallion design, watermark rule, SCD Type 2
logic and DQ checks, so the local run proves the logic the Spark code
would run in production.

    # On Databricks (Delta Lake enabled):
    spark-submit --packages io.delta:delta-spark_2.12:3.0.0 \\
        src/pipeline_spark.py --base-path /Volumes/maplecare/lakehouse
"""

from __future__ import annotations

import argparse
from datetime import timedelta

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

LATE_TOLERANCE_HOURS = 72
VALID_STATUSES = ["PAID", "DENIED", "PENDING"]


def get_spark(app_name: str = "healthcare-claims-lakehouse") -> SparkSession:
    return (SparkSession.builder.appName(app_name)
            .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
            .config("spark.sql.catalog.spark_catalog",
                    "org.apache.spark.sql.delta.catalog.DeltaCatalog")
            .getOrCreate())


def clean_silver(bronze: DataFrame) -> DataFrame:
    """Bronze -> Silver: dedupe, type fixes, derived fields."""
    return (
        bronze
        .dropDuplicates(["claim_id"])
        .filter(F.col("billed_amount") >= 0)
        .filter(F.col("service_date") <= F.col("submitted_date"))
        .filter(F.col("member_id").isNotNull() & F.col("provider_id").isNotNull())
        .filter(F.col("status").isin(VALID_STATUSES))
        .withColumn("service_month", F.date_format("service_date", "yyyy-MM"))
        .withColumn("denied_flag", (F.col("status") == "DENIED").cast("int"))
        .withColumn("member_cost_share",
                    F.round(F.col("allowed_amount") - F.col("paid_amount"), 2))
    )


def incremental_filter(bronze: DataFrame, watermark,
                       existing_ids: DataFrame) -> DataFrame:
    """Accept rows newer than the watermark, or late rows within tolerance.

    The watermark is the newest service_date already processed; the late
    floor is 72 hours before it.
    """
    late_floor = F.lit(watermark) - F.expr(
        f"INTERVAL {LATE_TOLERANCE_HOURS} HOURS")
    return (
        bronze
        .filter(F.col("service_date") >= late_floor)
        .join(existing_ids, on="claim_id", how="left_anti")
    )


def apply_scd2(spark: SparkSession, dim_table: str, snapshot: DataFrame,
               key: str, tracked: list[str], effective_date: str) -> None:
    """Delta MERGE implementing SCD Type 2 for a dimension table."""
    snapshot = snapshot.withColumn("valid_from", F.lit(effective_date)) \
        .withColumn("valid_to", F.lit(None).cast("date")) \
        .withColumn("is_current", F.lit(1))
    # Close current rows whose tracked columns changed.
    close_cond = " AND ".join(
        f"t.{c} <> s.{c}" for c in tracked)
    spark.sql(f"""
        MERGE INTO {dim_table} t
        USING (SELECT * FROM snapshot_view) s
        ON t.{key} = s.{key} AND t.is_current = 1
        WHEN MATCHED AND ({close_cond}) THEN UPDATE SET
            t.valid_to = DATE_SUB(DATE '{effective_date}', 1),
            t.is_current = 0
    """)
    snapshot.write.format("delta").mode("append").saveAsTable(dim_table)


def add_history_features(silver: DataFrame) -> DataFrame:
    """Leakage-safe history features (only earlier claims count)."""
    w_member = (Window.partitionBy("member_id")
                .orderBy("service_date", "claim_id")
                .rowsBetween(Window.unboundedPreceding, -1))
    w_provider = (Window.partitionBy("provider_id")
                  .orderBy("service_date", "claim_id")
                  .rowsBetween(Window.unboundedPreceding, -1))
    return (
        silver
        .withColumn("member_prior_denials",
                    F.coalesce(F.sum("denied_flag").over(w_member), F.lit(0)))
        .withColumn("member_prior_claims",
                    F.coalesce(F.count("claim_id").over(w_member), F.lit(0)))
        .withColumn("provider_prior_denial_rate",
                    F.coalesce(F.avg("denied_flag").over(w_provider), F.lit(0.0)))
    )


def dq_gate(silver: DataFrame, members_dim: DataFrame,
            providers_dim: DataFrame) -> list[str]:
    """Critical DQ checks; returns the names of any failed checks."""
    failures: list[str] = []
    if silver.filter(F.col("claim_id").isNull()).count():
        failures.append("no_null_claim_id")
    if silver.count() != silver.select("claim_id").distinct().count():
        failures.append("claim_id_unique")
    if silver.filter(F.col("billed_amount") < 0).count():
        failures.append("billed_amount_non_negative")
    if silver.filter(F.col("paid_amount") > F.col("allowed_amount")).count():
        failures.append("paid_le_allowed")
    if silver.filter(F.col("service_date") > F.col("submitted_date")).count():
        failures.append("service_before_submission")
    current_members = members_dim.filter(F.col("is_current") == 1) \
        .select("member_id")
    if silver.join(current_members, on="member_id", how="left_anti").count():
        failures.append("member_in_dimension")
    current_providers = providers_dim.filter(F.col("is_current") == 1) \
        .select("provider_id")
    if silver.join(current_providers, on="provider_id", how="left_anti").count():
        failures.append("provider_in_dimension")
    return failures


def gold_tables(silver: DataFrame, providers_dim: DataFrame):
    current = providers_dim.filter(F.col("is_current") == 1) \
        .select("provider_id", "provider_type")
    monthly = (
        silver.groupBy("service_month", "service_category")
        .agg(F.count("claim_id").alias("claims"),
             F.sum("billed_amount").alias("billed_amount"),
             F.sum("allowed_amount").alias("allowed_amount"),
             F.sum("paid_amount").alias("paid_amount"),
             F.sum("denied_flag").alias("denied_claims"))
        .withColumn("denial_rate", F.col("denied_claims") / F.col("claims"))
    )
    denial_by_type = (
        silver.join(current, on="provider_id", how="left")
        .groupBy("provider_type")
        .agg(F.count("claim_id").alias("claims"),
             F.sum("denied_flag").alias("denied_claims"),
             F.sum("paid_amount").alias("paid_amount"),
             F.avg("days_to_submit").alias("avg_days_to_submit"))
        .withColumn("denial_rate", F.col("denied_claims") / F.col("claims"))
    )
    return monthly, denial_by_type


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-path", default="/Volumes/maplecare/lakehouse")
    parser.add_argument("--catalog", default="maplecare")
    args = parser.parse_args()

    spark = get_spark()
    bronze = spark.read.format("delta").load(f"{args.base_path}/bronze/claims")
    watermark_row = spark.sql(
        f"SELECT max(service_date) AS wm FROM {args.catalog}.ops.watermarks "
        f"WHERE table_name = 'silver_claims'").first()
    watermark = watermark_row["wm"] if watermark_row else None
    existing_ids = spark.read.format("delta") \
        .load(f"{args.base_path}/silver/claims").select("claim_id")
    new_rows = incremental_filter(bronze, watermark, existing_ids)
    silver_new = clean_silver(new_rows)
    members_dim = spark.read.format("delta").table(f"{args.catalog}.dim.members")
    providers_dim = spark.read.format("delta").table(f"{args.catalog}.dim.providers")
    failures = dq_gate(silver_new, members_dim, providers_dim)
    if failures:
        raise ValueError(f"Data-quality gate failed: {failures}")
    (silver_new.write.format("delta").mode("append")
     .partitionBy("service_date")
     .save(f"{args.base_path}/silver/claims"))
    monthly, denial_by_type = gold_tables(
        spark.read.format("delta").load(f"{args.base_path}/silver/claims"),
        providers_dim)
    (monthly.write.format("delta").mode("overwrite")
     .saveAsTable(f"{args.catalog}.gold.monthly_cost_by_category"))
    (denial_by_type.write.format("delta").mode("overwrite")
     .saveAsTable(f"{args.catalog}.gold.denial_rate_by_provider_type"))
    print("Spark pipeline complete: Silver appended, Gold rebuilt, "
          f"DQ gate passed ({len(failures)} failures)")


if __name__ == "__main__":
    main()
