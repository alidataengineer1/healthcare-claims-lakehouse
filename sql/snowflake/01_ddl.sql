-- 01_ddl.sql — Snowflake DDL for the healthcare-claims lakehouse.
-- Run once per environment (DEV / PROD). Tables are Delta-equivalent
-- Snowflake tables; Bronze is a raw landing table, Silver is the cleaned
-- claims table partitioned by service_date, Gold is modelled output.

USE DATABASE MAPLECARE;
USE SCHEMA CLAIMS;

CREATE TABLE IF NOT EXISTS bronze_claims (
    claim_id         VARCHAR PRIMARY KEY,
    member_id        VARCHAR NOT NULL,
    provider_id      VARCHAR NOT NULL,
    service_date     DATE NOT NULL,
    submitted_date   TIMESTAMP_NTZ NOT NULL,
    days_to_submit   NUMBER,
    service_category VARCHAR,
    units            NUMBER,
    billed_amount    NUMBER(12, 2),
    allowed_amount   NUMBER(12, 2),
    paid_amount      NUMBER(12, 2),
    status           VARCHAR,          -- PAID / DENIED / PENDING
    denial_reason    VARCHAR,
    ingested_at      TIMESTAMP_NTZ DEFAULT CURRENT_TIMESTAMP()
);

CREATE TABLE IF NOT EXISTS bronze_claim_lines (
    claim_id       VARCHAR NOT NULL,
    line_no        NUMBER NOT NULL,
    procedure_code VARCHAR,
    line_units     NUMBER,
    line_charge    NUMBER(12, 2),
    PRIMARY KEY (claim_id, line_no)
);

CREATE TABLE IF NOT EXISTS silver_claims (
    claim_id          VARCHAR PRIMARY KEY,
    member_id         VARCHAR NOT NULL,
    provider_id       VARCHAR NOT NULL,
    service_date      DATE NOT NULL,
    submitted_date    TIMESTAMP_NTZ NOT NULL,
    service_month     VARCHAR,
    days_to_submit    NUMBER,
    service_category  VARCHAR,
    units             NUMBER,
    billed_amount     NUMBER(12, 2),
    allowed_amount    NUMBER(12, 2),
    paid_amount       NUMBER(12, 2),
    member_cost_share NUMBER(12, 2),
    status            VARCHAR,
    denial_reason     VARCHAR,
    denied_flag       NUMBER
) CLUSTER BY (service_date);

CREATE TABLE IF NOT EXISTS dim_members_scd2 (
    member_id    VARCHAR NOT NULL,
    age_band     VARCHAR,
    sex          VARCHAR,
    region       VARCHAR,
    plan_type    VARCHAR,
    valid_from   DATE NOT NULL,
    valid_to     DATE,
    is_current   NUMBER(1) NOT NULL
);

CREATE TABLE IF NOT EXISTS dim_providers_scd2 (
    provider_id          VARCHAR NOT NULL,
    provider_type        VARCHAR,
    specialty            VARCHAR,
    region               VARCHAR,
    fee_schedule_version VARCHAR,
    valid_from           DATE NOT NULL,
    valid_to             DATE,
    is_current           NUMBER(1) NOT NULL
);

CREATE TABLE IF NOT EXISTS gold_monthly_cost_by_category (
    service_month    VARCHAR,
    service_category VARCHAR,
    claims           NUMBER,
    billed_amount    NUMBER(12, 2),
    allowed_amount   NUMBER(12, 2),
    paid_amount      NUMBER(12, 2),
    denied_claims    NUMBER,
    denial_rate      FLOAT,
    avg_billed       NUMBER(12, 2)
);

CREATE TABLE IF NOT EXISTS gold_denial_rate_by_provider_type (
    provider_type      VARCHAR,
    claims             NUMBER,
    denied_claims      NUMBER,
    paid_amount        NUMBER(12, 2),
    avg_days_to_submit FLOAT,
    denial_rate        FLOAT
);

CREATE TABLE IF NOT EXISTS gold_member_cost_summary (
    member_id         VARCHAR,
    claims            NUMBER,
    denied_claims     NUMBER,
    billed_amount     NUMBER(12, 2),
    paid_amount       NUMBER(12, 2),
    member_cost_share NUMBER(12, 2),
    pmpm_paid         NUMBER(12, 2),
    denial_rate       FLOAT
);

CREATE TABLE IF NOT EXISTS gold_ml_features (
    claim_id                   VARCHAR,
    service_date               DATE,
    billed_amount              NUMBER(12, 2),
    allowed_amount             NUMBER(12, 2),
    days_to_submit             NUMBER,
    units                      NUMBER,
    member_prior_claims        NUMBER,
    member_prior_denials       NUMBER,
    provider_prior_denial_rate FLOAT,
    is_dental                  NUMBER(1),
    is_pharmacy                NUMBER(1),
    is_inpatient               NUMBER(1),
    is_high_billed             NUMBER(1),
    label_denied               NUMBER(1)
);

-- Watermark table: one row per target table, advanced after each load.
CREATE TABLE IF NOT EXISTS ops_watermarks (
    table_name   VARCHAR PRIMARY KEY,
    watermark    TIMESTAMP_NTZ NOT NULL,
    updated_at   TIMESTAMP_NTZ DEFAULT CURRENT_TIMESTAMP()
);
