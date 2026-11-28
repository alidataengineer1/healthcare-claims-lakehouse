"""Airflow DAG: healthcare-claims lakehouse (daily 06:00).

Orchestrates the medallion pipeline end to end: land the claim feed,
run the Bronze -> Silver incremental loads (full + two incremental loads,
with SCD Type 2 dimensions and the data-quality gate), train the denial
model and publish the outputs.

Scheduling, dependencies, retries and the DQ gate are real Airflow code —
deploy this file under $AIRFLOW_HOME/dags. The operators call the same
src modules the local demo runs; on Databricks they would call the Spark
twin in src/pipeline_spark.py instead. Every command below exists in this
repo and runs locally (see README "How to run").

    Task flow:
    land_bronze >> run_pipeline >> quality_gate >> train_model >> publish
"""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import PythonOperator

PROJECT_DIR = "/opt/projects/healthcare-claims-lakehouse"

default_args = {
    "owner": "data-engineering",
    "depends_on_past": False,
    "email_on_failure": True,
    "email": ["ali@dataengineer.ca"],
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
    "execution_timeout": timedelta(minutes=45),
}

with DAG(
    dag_id="healthcare_claims_lakehouse",
    default_args=default_args,
    description="Daily healthcare-claims medallion pipeline with DQ gate "
                "and denial prediction",
    schedule_interval="0 6 * * *",  # daily 06:00
    start_date=datetime(2026, 11, 28),
    catchup=False,
    tags=["lakehouse", "healthcare", "medallion", "ml"],
) as dag:

    land_bronze = BashOperator(
        task_id="land_bronze",
        bash_command=(
            f"cd {PROJECT_DIR} && "
            "python -m src.generate_data --days 1 "
            "--out data/raw/{{ ds_nodash }} && "
            "python -m src.streaming_sim "
            "--input data/raw/{{ ds_nodash }}/claims.csv --batches 6"
        ),
    )

    # Full + two incremental loads, SCD2 dimensions, DQ gate per load,
    # Gold rebuild and ML features (src/run_local_demo.py).
    run_pipeline = BashOperator(
        task_id="run_pipeline",
        bash_command=f"cd {PROJECT_DIR} && python -m src.run_local_demo",
    )

    def _quality_gate(**context):
        """Fail the run if any critical DQ check failed on any load.

        The pipeline writes one dq_report_<load>.json per load under
        data/lakehouse/_state/; a failed critical check means the run
        must not proceed to publishing.
        """
        import json
        from pathlib import Path

        state_dir = Path(f"{PROJECT_DIR}/data/lakehouse/_state")
        reports = sorted(state_dir.glob("dq_report_*.json"))
        if not reports:
            raise ValueError("Data-quality gate failed: no DQ reports found")
        total = 0
        failed: list[str] = []
        for report_file in reports:
            report = json.loads(report_file.read_text())
            total += len(report)
            failed += [f"{report_file.stem}:{c['check']}" for c in report
                       if c["critical"] and not c["passed"]]
        if failed:
            raise ValueError(f"Data-quality gate failed: {failed}")
        print(f"DQ gate passed: {total} checks across {len(reports)} loads")

    quality_gate = PythonOperator(
        task_id="quality_gate",
        python_callable=_quality_gate,
    )

    train_model = BashOperator(
        task_id="train_model",
        bash_command=f"cd {PROJECT_DIR} && python -m src.train_model",
    )

    publish = BashOperator(
        task_id="publish",
        bash_command=(
            f"cd {PROJECT_DIR} && "
            "python -m src.make_visuals && python -m src.make_summary_pdf && "
            "echo 'Published Gold tables, features, model card and docs/'"
        ),
    )

    land_bronze >> run_pipeline >> quality_gate >> train_model >> publish
