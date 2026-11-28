# Healthcare Claims Lakehouse

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat&logo=python&logoColor=white)
![Apache Spark](https://img.shields.io/badge/Apache%20Spark-3.5-E25A1C?style=flat&logo=apachespark&logoColor=white)
![Delta Lake](https://img.shields.io/badge/Delta%20Lake-3.0-003366?style=flat)
![Snowflake](https://img.shields.io/badge/Snowflake-SQL-29B5E8?style=flat&logo=snowflake&logoColor=white)
![Apache Airflow](https://img.shields.io/badge/Apache%20Airflow-2.8-017CEE?style=flat&logo=apacheairflow&logoColor=white)
![Tests](https://img.shields.io/badge/tests-32%20passing-brightgreen?style=flat)

**Daily Build Series — Day 3.** A personal portfolio project built on fully
synthetic data. MapleCare Health Plan is a fictional payer — nothing here is
employer, client, or production work.

## The story

A health plan adjudicates thousands of claims a day and needs three answers
every morning: *what did we spend, where are denials concentrating, and
which incoming claims are likely to be denied before a reviewer touches
them?* The catch is the feed itself — claims arrive late, duplicated, and
sometimes wrong, and members change plans while providers change fee
schedules mid-month.

This project builds those answers as a medallion lakehouse. Bronze takes
the raw claim feed as-is. Silver cleans, deduplicates and partitions it by
service date, with a watermark that accepts late claims inside a 72-hour
tolerance and quarantines the rest instead of silently dropping them.
Gold models cost, denial rates and per-member-per-month spend. And on top
of Gold sits a denial-prediction model trained on leakage-safe features —
it flags claims for human review before they are adjudicated.

## What it demonstrates

- **Three loads, not one** — a full load plus two incremental loads, each
  advancing the watermark and evolving both SCD Type 2 dimensions
- **Watermark incremental loads** — only claims newer than the watermark
  (or late within 72h) are processed; older rows are quarantined with a
  reason (`too_late`, `duplicate`, `invalid_amount`, `invalid_dates`)
- **SCD Type 2 dimensions** — member plan changes and provider fee-schedule
  changes keep full history (1,597 member rows for 1,500 members)
- **A 13-check data-quality gate** — one report per load, with a pass-rate
  chart; a failed critical check stops the run before Gold is rebuilt
- **A trained ML model, not just features** — logistic regression on
  leakage-safe history features, validated on a time-based split
  (ROC-AUC 0.671; catches 72% of denials at a tuned threshold)
- **Leakage-safe history features** — member/provider denial history
  computed only from earlier claims, via window functions
- **Streaming simulation** — the Bronze feed sliced into 6 ordered
  micro-batches (a local simulation, labelled as such — no real Kafka)
- **Date partitioning** — Silver written one folder per service date, with
  a partition manifest for audit
- **PySpark + Delta Lake twin** — the same pipeline in production Spark
  code (`src/pipeline_spark.py`); the pandas twin runs it on a laptop
- **Snowflake SQL** — DDL, incremental MERGE, SCD Type 2 and a
  leakage-safe feature view

## Architecture

```mermaid
flowchart LR
    A[Generator<br/>synthetic claims] --> B[Bronze<br/>raw, as-is]
    B --> C[Silver<br/>cleaned · deduped · partitioned]
    C --> D[Gold<br/>cost · denial · PMPM]
    D --> E[ML model<br/>denial prediction]
    F[DQ gate<br/>13 checks] -.-> C
    F -.-> D
    G[SCD2 dims<br/>members · providers] -.-> C
    H[Quarantine<br/>late · dupes · invalid] -.-> B
```

![Architecture](docs/architecture.png)

## Results — 30 days of synthetic claims (Nov 2026)

| Measure | Value |
|---|---|
| Silver claims | 11,526 across 30 service-date partitions |
| Total billed / paid | $5,382,854 / $2,940,941 (54.6% of billed) |
| Overall denial rate | 16.7% |
| ML feature rows | 11,526 |
| SCD2 members / providers | 1,597 rows (1,500 current) / 133 rows (120 current) |
| Quarantined rows | 343 (duplicates, late, invalid — parked, not dropped) |
| Tests | 32/32 passing |

### Paid amount by service category

| Service category | Paid |
|---|---|
| Hospital Inpatient | $1,258,049 |
| Physician Services | $387,731 |
| Imaging | $328,507 |
| Hospital Outpatient | $301,761 |
| Lab & Diagnostics | $229,435 |
| Dental | $208,584 |
| Pharmacy | $134,930 |
| Rehab & Physio | $91,944 |

![Paid cost by category](docs/chart_cost_by_category.png)

### Denial rate by provider type

| Provider type | Claims | Denial rate |
|---|---|---|
| Dental | 1,096 | 23.9% |
| Laboratory | 662 | 23.1% |
| Pharmacy | 1,768 | 20.1% |
| Physician | 2,636 | 15.4% |
| Clinic | 2,418 | 14.8% |
| Hospital | 1,136 | 14.8% |
| Rehab & Physio | 936 | 12.0% |
| Imaging | 874 | 11.9% |

![Denial rate by provider type](docs/chart_denial_by_provider_type.png)

![Weekly trend](docs/chart_weekly_trend.png)

![DQ gate pass rate](docs/chart_dq_report.png)

### The denial model

Trained on claims serviced before 2026-11-24, tested on later claims
(a time-based split, the way a production model is validated). The
decision threshold (0.15) was tuned on train by F1 — denials are a
minority class, so 0.5 predicts almost nothing.

| Metric | Value |
|---|---|
| Train / test rows | 8,834 / 2,692 |
| ROC-AUC | 0.671 |
| Precision / recall (denied) | 0.230 / 0.722 |
| Top signals | provider denial history, days to submit, member prior denials, high billed amount |

Full detail: [docs/model_card.md](docs/model_card.md) and
[docs/model_metrics.json](docs/model_metrics.json). The model is a triage
aid — every flagged claim still goes to a human reviewer.

## Data Engineering & Orchestration

The Airflow DAG `healthcare_claims_lakehouse` (daily 06:00) runs the whole
flow with retries (2 attempts, 5-minute delay) and a hard DQ gate:

```
land_bronze >> run_pipeline >> quality_gate >> train_model >> publish
```

- `land_bronze` — generate the day's synthetic feed and slice it into
  6 micro-batches (streaming simulation)
- `run_pipeline` — full + two incremental loads with watermark, SCD2
  dimensions, per-load DQ reports, Gold rebuild and ML features
  (`src/run_local_demo.py`)
- `quality_gate` — reads every `dq_report_<load>.json` and fails the run
  if any critical check failed, before anything is published
- `train_model` — retrain the denial model on the fresh features
- `publish` — regenerate the charts and the PDF summary

See [dags/healthcare_claims_lakehouse_dag.py](dags/healthcare_claims_lakehouse_dag.py).
Snowflake equivalents live in [sql/snowflake/](sql/snowflake/) (DDL,
incremental MERGE + SCD2, Gold rebuild + feature view).

## Project structure

```
healthcare-claims-lakehouse/
├── README.md
├── requirements.txt
├── dags/
│   └── healthcare_claims_lakehouse_dag.py   # Airflow DAG (daily 06:00)
├── sql/snowflake/
│   ├── 01_ddl.sql                          # tables + watermark table
│   ├── 02_incremental_scd2.sql             # MERGE load + SCD2 + quarantine
│   └── 03_gold_and_features.sql            # Gold rebuild + feature view
├── src/
│   ├── generate_data.py        # synthetic members, providers, claims, lines
│   ├── transforms.py           # watermark, SCD2, DQ gate, Gold, features
│   ├── pipeline_spark.py       # PySpark + Delta Lake twin (cluster)
│   ├── run_local_demo.py       # 3 loads: full + 2 incremental, Gold
│   ├── streaming_sim.py        # Bronze feed -> 6 micro-batches (simulated)
│   ├── train_model.py          # logistic regression + model card
│   ├── make_visuals.py         # charts + architecture diagram
│   └── make_summary_pdf.py     # 2-page PDF summary
├── tests/
│   ├── test_transforms.py      # 24 tests: watermark, SCD2, DQ, Gold, features
│   └── test_model.py           # 8 tests: AUC, confusion, logistic fit
├── docs/
│   ├── architecture.png
│   ├── chart_cost_by_category.png
│   ├── chart_denial_by_provider_type.png
│   ├── chart_weekly_trend.png
│   ├── chart_dq_report.png
│   ├── model_card.md
│   ├── model_metrics.json
│   └── project_summary.pdf
└── data/lakehouse/
    ├── bronze/                 # raw claims + claim lines (gitignored)
    ├── silver/service_date=*/  # cleaned, partitioned (gitignored)
    ├── dim/                    # members_scd2.csv, providers_scd2.csv
    ├── gold/                   # monthly cost, denial, PMPM, features
    ├── quarantine/             # parked rows with reasons (gitignored)
    └── _state/                 # watermark, partitions, DQ reports (gitignored)
```

## How to run

```bash
pip install -r requirements.txt

# Full demo: 3 loads (full + 2 incremental), Gold, ML features
python -m src.run_local_demo

# Train the denial model (writes docs/model_metrics.json + model_card.md)
python -m src.train_model

# Tests (stdlib unittest only)
python -m unittest discover -s tests -v

# Streaming simulation (local — no real Kafka)
python -m src.streaming_sim --input data/raw/claims.csv

# Regenerate charts + PDF summary
python -m src.make_visuals && python -m src.make_summary_pdf
```

The pandas twin runs anywhere with no JVM. The Spark twin
(`src/pipeline_spark.py`) needs a cluster with Delta Lake — it mirrors the
same watermark, SCD2, DQ and Gold logic.

## Honest framing

This is a **personal portfolio project built on fully synthetic data**
that demonstrates production patterns. MapleCare Health Plan is fictional;
members, providers, claims and denial behaviour are all invented, and the
denial signal was generated from a known logistic model — so a good AUC
here proves the pipeline works, not that the model would transfer to real
claims. The streaming source is a local simulation, labelled as such in
the code. No protected attributes (age band, sex, region) are used as
model features, and the model is a triage aid, not an adjudicator.

## What Day 3 adds over Day 2

Day 2 (smart-grid) had one incremental load, SCD2 on one dimension, and
an ML *feature table*. Day 3 has **three loads** with **two SCD2
dimensions**, a **trained and evaluated model** (not just features),
**leakage-safe history features** via window functions, and a **DQ report
per load with a pass-rate chart** — the gate's evidence is visible, not
just a green light. 32 tests (Day 2: 18), 4 charts + architecture diagram
(Day 2: 3 charts).
